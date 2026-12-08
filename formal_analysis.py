"""Rebuild the formal V4 analysis from saved results, without model calls."""
import argparse
import csv
import json
from collections import Counter
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from fractions import Fraction
from importlib.metadata import version as package_version
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from analysis_figures import ERROR_LABELS, METHOD_LABELS, make_figures, write_latex_tables
from experiment_v4 import METHODS, VERSIONS, atomic_json, atomic_text, jsonl_read, score, sha

ROOT = Path(__file__).resolve().parent
CONTRASTS = tuple(combinations(METHODS, 2))
DATASETS = (*VERSIONS, "pooled")


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_run(run):
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8-sig"))
    pairs = config["pair_ids"]
    raw = jsonl_read(run / "results.jsonl")
    expected = {(pair, version, method) for pair in pairs for version in VERSIONS for method in METHODS}
    rows = {(r["pair_id"], r["version"], r["method"]): r for r in raw}
    if config["split"] != "formal" or len(set(pairs)) != 100 or len(pairs) != 100:
        raise ValueError("Expected the complete 100-pair formal run.")
    if len(raw) != len(rows) or rows.keys() != expected:
        raise ValueError("Results must contain exactly one row for each pair, dataset and method.")
    if "routing_number_pattern" not in config:
        raise ValueError("Expected a V4 run configuration.")
    for pair, version in ((p, v) for p in pairs for v in VERSIONS):
        question = rows[pair, version, "no_tool"]["question"]
        gold = config["gold"][pair][version]
        for method in METHODS:
            r = rows[pair, version, method]
            if r["question"] != question or Decimal(str(r["gold"])) != Decimal(str(gold)):
                raise ValueError(f"Question or answer key differs within {pair}, {version}.")
            if r["correct"] != score(r["prediction"], gold):
                raise ValueError(f"Recorded correctness differs from V4 scoring for {pair}, {version}, {method}.")
    return pairs, rows


def selected_versions(dataset):
    return VERSIONS if dataset == "pooled" else (dataset,)


def scope_rows(pairs, rows, dataset, method):
    return [rows[pair, version, method] for pair in pairs for version in selected_versions(dataset)]


def summary_table(pairs, rows):
    report = []
    for dataset in DATASETS:
        for method in METHODS:
            group = scope_rows(pairs, rows, dataset, method)
            n = len(group)
            correct = sum(r["correct"] for r in group)
            report.append({
                "dataset": dataset, "method": method, "n_pairs": len(pairs), "n_questions": n,
                "correct": correct, "accuracy_pct": 100 * correct / n,
                "avg_total_tokens": sum(r["total_tokens"] for r in group) / n,
                "tool_open_n": sum(r["tool_open"] for r in group),
                "tool_open_pct": 100 * sum(r["tool_open"] for r in group) / n,
                "tool_called_n": sum(r["tool_calls"] > 0 for r in group),
                "tool_called_pct": 100 * sum(r["tool_calls"] > 0 for r in group) / n,
            })
    return report


def bootstrap_table(pairs, rows, iterations, seed):
    # One draw of pair IDs is shared by all six observations belonging to each pair.
    indices = np.random.default_rng(seed).integers(len(pairs), size=(iterations, len(pairs)))
    report = []
    for dataset in DATASETS:
        versions = selected_versions(dataset)
        for metric, field, scale in (("accuracy_pct", "correct", 100), ("avg_total_tokens", "total_tokens", 1)):
            by_method = {
                method: np.array([
                    sum(rows[pair, version, method][field] for version in versions) * scale / len(versions)
                    for pair in pairs
                ])
                for method in METHODS
            }
            means = {method: values[indices].mean(axis=1) for method, values in by_method.items()}
            arms = [(method, "", by_method[method].mean(), means[method]) for method in METHODS]
            effects = [
                (b, a, (by_method[b] - by_method[a]).mean(), means[b] - means[a])
                for a, b in CONTRASTS
            ]
            for method, reference, point, samples in arms + effects:
                lo, hi = np.quantile(samples, [0.025, 0.975])
                report.append({
                    "dataset": dataset, "metric": metric, "method": method, "reference": reference,
                    "estimate": round(float(point), 6), "ci_low": round(float(lo), 6),
                    "ci_high": round(float(hi), 6), "n_pairs": len(pairs),
                    "n_questions": len(pairs) * len(versions),
                })

    # RQ1: subtract the GSM8K tool gain from the GSM-Hard gain within each pair.
    tool_gains = {
        version: np.array([
            rows[pair, version, "always_tool"]["correct"] - rows[pair, version, "no_tool"]["correct"]
            for pair in pairs
        ])
        for version in VERSIONS
    }
    interaction = 100 * (tool_gains["hard"] - tool_gains["gsm8k"])
    lo, hi = np.quantile(interaction[indices].mean(axis=1), [0.025, 0.975])
    report.append({
        "dataset": "hard_minus_gsm8k", "metric": "accuracy_gain_interaction_pp",
        "method": "always_tool", "reference": "no_tool",
        "estimate": round(float(interaction.mean()), 6), "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6), "n_pairs": len(pairs),
        "n_questions": len(pairs) * len(VERSIONS),
    })
    return report


def accuracy_tests(pairs, rows):
    report = []
    for dataset in DATASETS:
        versions = selected_versions(dataset)
        for a, b in CONTRASTS:
            outcomes = [
                [(rows[pair, version, a]["correct"], rows[pair, version, b]["correct"]) for version in versions]
                for pair in pairs
            ]
            cells = Counter(outcome for block in outcomes for outcome in block)
            gains, losses = cells[0, 1], cells[1, 0]
            if dataset == "pooled":
                differences = [sum(after - before for before, after in block) for block in outcomes]
                # Exact distribution under a common label swap for both variants of a pair.
                distribution = Counter({0: 1})
                for delta in filter(None, differences):
                    updated = Counter()
                    for total, ways in distribution.items():
                        updated[total + delta] += ways
                        updated[total - delta] += ways
                    distribution = updated
                p = Fraction(sum(n for total, n in distribution.items() if abs(total) >= abs(gains - losses)),
                             sum(distribution.values()))
                test = "exact_pair_block_sign_flip"
            else:
                discordant = gains + losses
                p = min(1, Fraction(2 * sum(comb(discordant, k) for k in range(min(gains, losses) + 1)),
                                    2 ** discordant))
                test = "exact_mcnemar"
            report.append({
                "dataset": dataset, "reference": a, "method": b, "test": test,
                "n_pairs": len(pairs), "n_questions": len(pairs) * len(versions),
                "wrong_to_wrong": cells[0, 0], "wrong_to_correct": gains, "correct_to_wrong": losses,
                "correct_to_correct": cells[1, 1], "p_two_sided": float(p),
            })
    return report


def random_accuracy_distribution(closed, opened, k):
    """Count all fixed-k assignments by correct count via three outcome-change classes."""
    n = len(closed)
    base = sum(r["correct"] for r in closed)
    delta = Counter(b["correct"] - a["correct"] for a, b in zip(closed, opened, strict=True))
    distribution = Counter()
    for gains in range(min(k, delta[1]) + 1):
        for losses in range(min(k - gains, delta[-1]) + 1):
            ties = k - gains - losses
            if ties <= delta[0]:
                ways = comb(delta[1], gains) * comb(delta[-1], losses) * comb(delta[0], ties)
                distribution[base + gains - losses] += ways
    return distribution


def discrete_quantile(distribution, probability):
    total = sum(distribution.values())
    cumulative = 0
    for value, count in sorted(distribution.items()):
        cumulative += count
        if cumulative >= probability * total:
            return value
    raise ValueError("Empty distribution or invalid quantile.")


def routing_table(pairs, rows):
    report, diagnostics = [], []
    strata = {}
    for dataset in VERSIONS:
        closed, opened, actual = [scope_rows(pairs, rows, dataset, method) for method in METHODS]
        replay = [b if r["tool_open"] else a for a, b, r in zip(closed, opened, actual, strict=True)]
        k = sum(r["tool_open"] for r in actual)
        distribution = random_accuracy_distribution(closed, opened, k)
        assert sum(distribution.values()) == comb(len(actual), k)
        expected_tokens = sum(r["total_tokens"] for r in closed) + Fraction(k, len(actual)) * sum(
            b["total_tokens"] - a["total_tokens"] for a, b in zip(closed, opened, strict=True)
        )
        strata[dataset] = (actual, replay, k, distribution, expected_tokens)
    left, right = (strata[v] for v in VERSIONS)
    pooled = Counter()
    for a, count_a in left[3].items():
        for b, count_b in right[3].items():
            pooled[a + b] += count_a * count_b
    strata["pooled"] = (left[0] + right[0], left[1] + right[1], left[2] + right[2], pooled, left[4] + right[4])
    for dataset, (actual, replay, k, distribution, expected_tokens) in strata.items():
        n = len(actual)
        ways = sum(distribution.values())
        expected_correct = Fraction(sum(value * count for value, count in distribution.items()), ways)
        replay_correct = sum(r["correct"] for r in replay)
        tail = Fraction(sum(count for value, count in distribution.items() if value >= replay_correct), ways)
        entries = [
            ("random_fixed_k_expected", expected_correct, expected_tokens,
             100 * discrete_quantile(distribution, Fraction(1, 40)) / n,
             100 * discrete_quantile(distribution, Fraction(39, 40)) / n, ""),
            ("adaptive_offline_replay", replay_correct, sum(r["total_tokens"] for r in replay), "", "", float(tail)),
            ("adaptive_actual", sum(r["correct"] for r in actual), sum(r["total_tokens"] for r in actual), "", "", ""),
        ]
        for policy, correct, tokens, lo, hi, p in entries:
            report.append({
                "dataset": dataset, "policy": policy, "n_questions": n, "tool_open_n": k,
                "tool_open_pct": 100 * k / n, "accuracy_pct": float(100 * correct / n),
                "avg_total_tokens": float(tokens / n), "random_accuracy_q025_pct": lo,
                "random_accuracy_q975_pct": hi, "random_p_at_least_adaptive_replay": p,
            })
        diagnostics.append({
            "dataset": dataset, "matched_questions": n,
            "initial_request_mismatches": sum(a["calls"][0]["request"] != b["calls"][0]["request"]
                                              for a, b in zip(actual, replay, strict=True)),
            "prediction_mismatches": sum(a["prediction"] != b["prediction"]
                                         for a, b in zip(actual, replay, strict=True)),
            "correctness_mismatches": sum(a["correct"] != b["correct"] for a, b in zip(actual, replay, strict=True)),
        })
    return report, diagnostics


def error_evidence(row):
    events = [e for e in row["events"] if e["event"] == "calculator"]
    gold_events = [e for e in events if e["ok"] and score(e["result"], row["gold"])]
    prediction = row["prediction"]
    rounded = False
    if prediction is not None:
        pred = Decimal(prediction)
        for event in gold_events:
            result = Decimal(event["result"])
            rounded |= result != result.to_integral_value() and pred in (
                result.to_integral_value(rounding=ROUND_HALF_UP), result.to_integral_value(rounding=ROUND_DOWN)
            )
    flags = {
        "gold_observed": bool(gold_events),
        "last_turn_length": row["calls"][-1]["finish_reason"] == "length",
        "missing_final": row["outcome"] != "final",
        "calculator_error": any(not e["ok"] for e in events),
    }
    return {
        "primary_error": next((kind for kind, present in flags.items() if present), "other_incorrect"),
        **{key: int(value) for key, value in flags.items()},
        "integer_rounding_or_truncation_candidate": int(rounded),
        "expression_review_candidate": int(bool(events) and all(e["ok"] for e in events) and not gold_events
                                           and prediction is not None and score(events[-1]["result"], prediction)),
        "any_turn_length": int(any(call["finish_reason"] == "length" for call in row["calls"])),
        "calculator_trace": json.dumps(events, ensure_ascii=False),
    }


def case_tables(pairs, rows):
    errors, transitions = [], []
    for row in rows.values():
        if not row["correct"]:
            errors.append({
                **{k: row[k] for k in ("pair_id", "version", "method", "question", "gold", "prediction",
                                        "outcome", "tool_open", "total_tokens", "final_text")},
                **error_evidence(row),
            })
    for version in VERSIONS:
        for a, b in CONTRASTS:
            for pair in pairs:
                ref, method = rows[pair, version, a], rows[pair, version, b]
                if ref["correct"] != method["correct"]:
                    wrong = method if ref["correct"] else ref
                    evidence = error_evidence(wrong)
                    transitions.append({
                        "pair_id": pair, "version": version, "reference": a, "method": b,
                        "direction": "wrong_to_correct" if method["correct"] else "correct_to_wrong",
                        "question": wrong["question"], "gold": wrong["gold"],
                        "reference_prediction": ref["prediction"], "method_prediction": method["prediction"],
                        "reference_tokens": ref["total_tokens"], "method_tokens": method["total_tokens"],
                        "reference_final_text": ref["final_text"], "method_final_text": method["final_text"],
                        "wrong_answer_category": evidence["primary_error"],
                        "wrong_answer_calculator_trace": evidence["calculator_trace"],
                    })
    counts = Counter((r["version"], r["method"], r["primary_error"]) for r in errors)
    breakdown = [{"dataset": v, "method": m, "category": category, "count": counts[v, m, category]}
                 for v in VERSIONS for m in METHODS for category in ERROR_LABELS]
    return errors, transitions, breakdown


def markdown_cell(value):
    return str(value if value is not None else "—").replace("|", r"\|").replace("\r", "").replace("\n", " ")


def write_case_examples(path, errors, transitions):
    lines = ["# Formal V4 case examples", "",
             "These automatically selected examples are for manual trace review. Intermediate calculations may validly differ from the gold answer.", ""]
    columns = ("Case", "Dataset", "Method", "Gold", "Prediction", "Trace evidence")
    header = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    selections = [
        ("Integer conversion candidates", "integer_rounding_or_truncation_candidate"),
        ("Expressions to review", "expression_review_candidate"),
        ("Last-turn token limit", "last_turn_length"),
    ]
    for title, flag in selections:
        lines += [f"## {title}", "", *header]
        candidates = [r for r in errors if r[flag]]
        seen_pairs = set()
        for r in candidates:
            if r["pair_id"] in seen_pairs:
                continue
            seen_pairs.add(r["pair_id"])
            calc = json.loads(r["calculator_trace"])
            evidence = " · ".join(f'{e["expression"]} = {e["result"]}' for e in calc) or "finish_reason=length"
            lines.append("| " + " | ".join(map(markdown_cell, (
                r["pair_id"], r["version"], r["method"], r["gold"], r["prediction"], evidence
            ))) + " |")
            if len(seen_pairs) == 3:
                break
        if not candidates:
            lines += ["", "No matching trace was observed."]
        lines += [""]
    lines += ["## Paired transitions against Adaptive Tool", "",
              "| Dataset | Comparison | Transition | Case | Gold | Reference | Adaptive |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    seen = set()
    for r in transitions:
        key = (r["version"], r["reference"], r["direction"])
        if r["method"] == "adaptive_tool" and key not in seen:
            seen.add(key)
            values = (r["version"], METHOD_LABELS[r["reference"]], r["direction"], r["pair_id"],
                      r["gold"], r["reference_prediction"], r["method_prediction"])
            lines.append("| " + " | ".join(map(markdown_cell, values)) + " |")
    lines += ["", "Full responses and all transitions are in the companion CSV files.", ""]
    atomic_text(path, "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs" / "formal_v4")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "formal_v4_analysis")
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.seed < 0:
        parser.error("Bootstrap draws must be positive and the seed must be nonnegative.")
    if args.out.resolve().is_relative_to(args.run_dir.resolve()) or (args.out / "run_config.json").exists():
        parser.error("Select an analysis output directory outside the input run directory.")
    pairs, rows = load_run(args.run_dir)
    summary = summary_table(pairs, rows)
    bootstrap = bootstrap_table(pairs, rows, args.bootstrap, args.seed)
    tests = accuracy_tests(pairs, rows)
    routing, matching = routing_table(pairs, rows)
    errors, transitions, breakdown = case_tables(pairs, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {
        "summary": summary, "pooled_summary": [row for row in summary if row["dataset"] == "pooled"],
        "paired_bootstrap": bootstrap, "mcnemar": tests, "random_routing": routing,
        "matched_tool_condition": matching, "error_cases": errors, "paired_transitions": transitions,
        "error_breakdown": breakdown,
    }
    for name, table in tables.items():
        write_table(args.out / f"{name}.csv", table)
    write_case_examples(args.out / "case_examples.md", errors, transitions)
    make_figures(args.out / "figures", bootstrap, tests, breakdown, len(pairs))
    write_latex_tables(args.out, summary, bootstrap, tests, routing, breakdown, args.bootstrap)
    atomic_json(args.out / "analysis_config.json", {
        "results_sha256": sha(args.run_dir / "results.jsonl"),
        "run_config_sha256": sha(args.run_dir / "run_config.json"),
        "analysis_sha256": sha(Path(__file__)),
        "plot_source_sha256": sha(ROOT / "analysis_figures.py"),
        "bootstrap_draws": args.bootstrap, "seed": args.seed, "bootstrap_confidence": 0.95,
        "bootstrap_unit": "pair_id", "random_routing": "exact_fixed_k_per_dataset",
        "numpy": np.__version__, "matplotlib": package_version("matplotlib"),
    })
    print(f"Rebuilt tables, cases and figures from {len(rows)} saved results in {args.out.resolve()}")


if __name__ == "__main__":
    main()
