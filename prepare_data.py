"""Build audited GSM8K/GSM-Hard pairs. Never execute dataset solution code."""
import argparse
import ast
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

# Allow punctuation commas after numbers while preserving thousands groups.
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d|,\d{3})")
GOLD = re.compile(r"####\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*$")


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'}))
    return " ".join(text.split())


def original_question(code):
    """Read the source question from solution()'s docstring, without execution."""
    try:
        tree = ast.parse(code)
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solution"]
        return ast.get_docstring(funcs[0], clean=False) if len(funcs) == 1 else None
    except (SyntaxError, ValueError, TypeError):
        return None


def decimal_text(value):
    x = Decimal(str(value).replace(",", ""))
    if not x.is_finite():
        raise ValueError("Non-finite answer")
    return format(x, "f")


def max_abs_number(text):
    # This rule only uses Arabic digit literals, not spelled-out numbers.
    values = [abs(Decimal(x.replace(",", ""))) for x in NUMBER.findall(text)]
    return max(values, default=Decimal(0))


def build_pairs(gsm, hard, threshold):
    index = defaultdict(list)
    for i, row in enumerate(gsm):
        index[normalize(row["question"])].append(i)
    candidates, audit = [], []
    for j, row in enumerate(hard):
        doc = original_question(row["code"])
        hits = index.get(normalize(doc), []) if doc else []
        record = {"hard_id": j, "gsm8k_id": hits[0] if len(hits) == 1 else "",
                  "status": "", "source_docstring": doc or "", "hard_question": row["input"]}
        audit.append(record)
        if len(hits) != 1:
            record["status"] = "missing_docstring" if not doc else "no_match" if not hits else "ambiguous"
            continue
        i = hits[0]
        g = gsm[i]
        if normalize(g["question"]) == normalize(row["input"]):
            record["status"] = "unchanged_question"
            continue
        match = GOLD.search(g["answer"])
        if not match:
            record["status"] = "bad_gsm8k_gold"
            continue
        try:
            a, b = decimal_text(match.group(1)), decimal_text(row["target"])
        except (ValueError, ArithmeticError):
            record["status"] = "bad_gold"
            continue
        record["status"] = "candidate"
        maximum_a = max_abs_number(g["question"])
        maximum_b = max_abs_number(row["input"])
        # Each candidate original is proven by exact normalized docstring equality.
        pair = {
            "pair_id": f"gsm8k_{i:04d}_hard_{j:04d}", "gsm8k_id": i, "hard_id": j,
            "match_method": "exact_normalized_source_docstring",
            "gsm8k_question": g["question"], "gsm8k_gold": a,
            "hard_question": row["input"], "hard_gold": b,
            "gsm8k_max_abs_number": str(maximum_a), "hard_max_abs_number": str(maximum_b),
            "gsm8k_route_open": int(maximum_a >= threshold), "hard_route_open": int(maximum_b >= threshold),
        }
        candidates.append((pair, record))
    counts = Counter(p["gsm8k_id"] for p, _ in candidates)
    verified = []
    for pair, record in candidates:
        if counts[pair["gsm8k_id"]] != 1:
            record["status"] = "duplicate_hard_for_original"
        else:
            record["status"] = "matched"
            verified.append(pair)
    return sorted(verified, key=lambda p: p["pair_id"]), audit


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pilot", type=int, default=20)
    p.add_argument("--formal", type=int, default=100)
    p.add_argument("--threshold", type=Decimal, default=Decimal(1000))
    p.add_argument("--gsm8k-revision", default="main")
    p.add_argument("--hard-revision", default="main")
    p.add_argument("--output", type=Path, default=Path("data"))
    args = p.parse_args()
    if args.pilot < 1 or args.formal < 1 or not args.threshold.is_finite() or args.threshold <= 0:
        p.error("pilot/formal counts and threshold must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Output folder is not empty. Use a new --output folder to avoid overwriting samples.")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    api = HfApi()
    print("Resolving exact dataset revisions...", flush=True)
    rev_a = api.dataset_info("openai/gsm8k", revision=args.gsm8k_revision).sha
    rev_b = api.dataset_info("reasoning-machines/gsm-hard", revision=args.hard_revision).sha
    if not rev_a or not rev_b:
        raise RuntimeError("Cannot resolve immutable dataset revisions.")
    print("Downloading datasets...", flush=True)
    gsm = load_dataset("openai/gsm8k", "main", split="test", revision=rev_a)
    hard = load_dataset("reasoning-machines/gsm-hard", split="train", revision=rev_b)
    pairs, audit = build_pairs(gsm, hard, args.threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "pairing_audit.csv", audit)
    print("Pair status:", dict(Counter(r["status"] for r in audit)))
    print(f"Verified unique pairs: {len(pairs)}")
    if len(pairs) < args.pilot + args.formal:
        raise RuntimeError("Not enough unique matches. Inspect pairing_audit.csv; never fall back to row order.")
    write_jsonl(args.output / "all_verified_pairs.jsonl", pairs)
    sample = random.Random(args.seed).sample(pairs, args.pilot + args.formal)
    pilot = [dict(x, split="pilot") for x in sample[:args.pilot]]
    formal = [dict(x, split="formal") for x in sample[args.pilot:]]
    for name, rows in [("pilot", pilot), ("formal", formal)]:
        write_jsonl(args.output / f"{name}_pairs.jsonl", rows)
        write_csv(args.output / f"{name}_review.csv", rows)
        for version in ("gsm8k", "hard"):
            opened = sum(x[f"{version}_route_open"] for x in rows)
            print(f"{name} {version}: threshold opens {opened}/{len(rows)} ({opened/len(rows):.1%})")
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(args.output.iterdir()) if f.is_file()}
    manifest = {
        "gsm8k": {"repo": "openai/gsm8k", "config": "main", "split": "test", "revision": rev_a, "rows": len(gsm)},
        "gsm_hard": {"repo": "reasoning-machines/gsm-hard", "split": "train", "revision": rev_b, "rows": len(hard)},
        "matching": "Unique normalized GSM-Hard solution() source docstring matched to unique GSM8K question; reject unchanged and unmatched rows.",
        "matching_status_counts": dict(Counter(r["status"] for r in audit)),
        "seed": args.seed, "pilot_pairs": len(pilot), "formal_pairs": len(formal),
        "threshold": str(args.threshold), "verified_pairs": len(pairs),
        "sha256": files,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved data to {args.output.resolve()}. Review pilot_review.csv before running full experiments.")


if __name__ == "__main__":
    main()
