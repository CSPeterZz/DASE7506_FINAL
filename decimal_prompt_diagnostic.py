"""Run or analyze the paired GSM-Hard decimal-prompt diagnostic."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parent
ARMS = ("control", "decimal_prompt")
INSTRUCTION = "Preserve exact decimal values returned by the calculator in the final answer; do not round or truncate unless the question asks you to."
DRAW_SEED = 42


def solve_case(client, question, arm):
    extra = "\n" + INSTRUCTION if arm == "decimal_prompt" else ""
    with patch.multiple(v4, TOOL=v4.TOOL + extra, FINAL_AFTER_TOOL=v4.FINAL_AFTER_TOOL + extra):
        return v4.solve(client, question, open_tool=True, max_tool_calls=2)


def audit_trace(row, config):
    prompts = config["system_prompts"][row["arm"]]
    paid_calls = 0
    for event in row["events"]:
        if event["event"] == "calculator":
            paid_calls += 1
        if event["event"] != "model":
            continue
        call = row["calls"][event["round"] - 1]["request"]
        expected = prompts["after_two_calls" if paid_calls == 2 else "tool_available"]
        assert call["messages"][0] == {"role": "system", "content": expected}, row["pair_id"]
        assert call["messages"][1] == {"role": "user", "content": row["question"] + "\n/no_think"}
        assert call["temperature"] == config["temperature"] and call["seed"] == config["generation_seed"]
        assert call["max_tokens"] == config["max_tokens_per_call"] and call["model"] == config["model"]
    assert paid_calls == row["tool_calls"] <= 2


def self_check(config):
    class Stub:
        def __init__(self):
            self.index = 0

        def __call__(self, messages):
            text = ("CALC: 2/5", "CALC: 3/5", "FINAL: 0.6")[self.index]
            self.index += 1
            return {"content": text, "finish_reason": "stop",
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    "request": {"messages": messages, "temperature": config["temperature"],
                                "seed": config["generation_seed"], "max_tokens": config["max_tokens_per_call"],
                                "model": config["model"]}}
    traces = []
    for arm in ARMS:
        row = {"pair_id": "test", "arm": arm, "question": "Example question",
               **solve_case(Stub(), "Example question", arm)}
        audit_trace(row, config)
        assert row["prediction"] == "0.6" and row["tool_calls"] == 2
        traces.append(row)
    for before, after in zip(traces[0]["calls"], traces[1]["calls"], strict=True):
        old, new = before["request"], after["request"]
        assert new["messages"][0]["content"] == old["messages"][0]["content"] + "\n" + INSTRUCTION
        assert new["messages"][1:] == old["messages"][1:]
        assert all(new[key] == old[key] for key in old if key != "messages")


def build_config(project):
    run = project / "outputs/formal_v4"
    logged = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    sample = project / "data/formal_pairs.jsonl"
    pairs = v4.jsonl_read(sample)
    assert len(pairs) == len({p["pair_id"] for p in pairs}) == 100
    assert [p["pair_id"] for p in pairs] == logged["pair_ids"]
    assert all(p["hard_gold"] == logged["gold"][p["pair_id"]]["hard"] for p in pairs)
    assert v4.sha(sample) == logged["sample_sha256"]
    assert v4.sha(project / "experiment_v4.py") == logged["runner_sha256"]
    assert (v4.BASE, v4.TOOL, v4.FINAL_AFTER_TOOL) == (
        logged["prompts"]["base"], logged["prompts"]["tool"], logged["prompts"]["final_after_tool"])
    assert logged["max_tool_calls"] == 2
    rng = Random(DRAW_SEED)
    rng.shuffle(pairs)
    first = list(ARMS) * 50
    rng.shuffle(first)
    schedule = [[p["pair_id"], arm] for p, lead in zip(pairs, first, strict=True)
                for arm in (lead, ARMS[1 - ARMS.index(lead)])]
    system = {arm: {"tool_available": v4.BASE + "\n" + v4.TOOL,
                    "after_two_calls": v4.BASE + "\n" + v4.FINAL_AFTER_TOOL}
              for arm in ARMS}
    for phase in system["decimal_prompt"]:
        system["decimal_prompt"][phase] += "\n" + INSTRUCTION
    return pairs, {
        "dataset": "GSM-Hard", "sample_sha256": logged["sample_sha256"],
        "v4_runner_sha256": logged["runner_sha256"], "diagnostic_sha256": v4.sha(Path(__file__)),
        "v4_analysis_sha256": v4.sha(project / "formal_analysis.py"),
        "v4_run_config_sha256": v4.sha(run / "run_config.json"),
        "model": logged["model"], "base_url": logged["base_url"],
        "temperature": logged["temperature"], "generation_seed": logged["seed"],
        "max_tokens_per_call": logged["max_tokens_per_call"], "max_tool_calls": logged["max_tool_calls"],
        "format_repair_budget": logged["format_repair_budget"], "schedule_seed": DRAW_SEED,
        "bootstrap_draws": 20000, "bootstrap_seed": DRAW_SEED,
        "instruction": INSTRUCTION, "system_prompts": system, "schedule": schedule,
        "v4_runtime": json.loads((run / "runtime.json").read_text(encoding="utf-8")),
        "rounding_error_definition": "V4 error_evidence flag on incorrect answers: a gold-matching calculator observation was non-integer and the wrong prediction was that observation rounded half up or truncated toward zero.",
    }


def paired_effect(pairs, before, after, field):
    transitions = Counter(zip(before[field], after[field], strict=True))
    down, up = transitions[1, 0], transitions[0, 1]
    n = down + up
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(down, up) + 1)) / 2**n)
    delta = after[field].astype(int) - before[field].astype(int)
    lo, hi = np.quantile(100 * delta[pairs].mean(axis=1), [0.025, 0.975])
    return {"control": int(before[field].sum()), "decimal_prompt": int(after[field].sum()),
            "control_0_treatment_0": transitions[0, 0], "control_0_treatment_1": up,
            "control_1_treatment_0": down, "control_1_treatment_1": transitions[1, 1],
            "difference_pp": float(100 * delta.sum() / len(delta)),
            "paired_bootstrap_95_ci_pp": [float(lo), float(hi)], "mcnemar_exact_two_sided_p": p}


def analyze(out, pairs, records, config):
    rows = [[records[p["pair_id"], arm] for arm in ARMS] for p in pairs]
    flat = [r for arms in rows for r in arms]
    for row in flat:
        audit_trace(row, config)
        flags = evidence(row) if not row["correct"] else {}
        row["rounding_error"] = flags.get("integer_rounding_or_truncation_candidate", 0)
        row["gold_observed_in_wrong_answer"] = flags.get("gold_observed", 0)
    keys = ("correct", "rounding_error")
    arrays = [{key: np.array([pair[i][key] for pair in rows], dtype=int) for key in keys}
              for i in range(len(ARMS))]
    indices = np.random.default_rng(config["bootstrap_seed"]).integers(
        len(rows), size=(config["bootstrap_draws"], len(rows)))
    summary = {
        "n_pairs": len(pairs), "n_solutions": len(flat),
        "analysis_source_sha256": v4.sha(Path(__file__)),
        "accuracy": paired_effect(indices, *arrays, "correct"),
        "rounding_errors": paired_effect(indices, *arrays, "rounding_error"),
        "control_rounding_errors_now_correct": sum(a["rounding_error"] and b["correct"] for a, b in rows),
        "control_rounding_errors_still_wrong_without_rounding": sum(
            a["rounding_error"] and not b["correct"] and not b["rounding_error"] for a, b in rows),
        "arms": {},
    }
    for i, arm in enumerate(ARMS):
        arm_rows = [pair[i] for pair in rows]
        summary["arms"][arm] = {
            "correct": sum(r["correct"] for r in arm_rows),
            "avg_total_tokens": sum(r["total_tokens"] for r in arm_rows) / len(arm_rows),
            "calculator_calls": sum(r["tool_calls"] for r in arm_rows),
            "reached_two_calls": sum(r["tool_calls"] == 2 for r in arm_rows),
            "wrong_with_gold_observation": sum(r["gold_observed_in_wrong_answer"] for r in arm_rows),
            "parseable_finals": sum(r["outcome"] == "final" for r in arm_rows),
        }
    paired = []
    for a, b in rows:
        paired.append({"pair_id": a["pair_id"], "gold": a["gold"],
                       **{f"{r['arm']}_{key}": r[key] for r in (a,b)
                          for key in ("prediction", "correct", "rounding_error", "gold_observed_in_wrong_answer",
                                      "tool_calls", "total_tokens")}})
    v4.csv_write(out / "paired_cases.csv", paired)
    v4.atomic_text(out / "results.jsonl", "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in flat))
    v4.atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    default_run = "decimal_prompt_diagnostic" if args.analyze_only else "reproduced_decimal_prompt_diagnostic"
    out = (args.out or project / "outputs" / default_run).resolve()
    assert out != (project / "outputs/formal_v4").resolve()
    sys.path.insert(0, str(project))
    global v4, evidence, np
    import experiment_v4 as v4
    from formal_analysis import error_evidence as evidence
    import numpy as np
    pairs, config = build_config(project)
    self_check(config)
    if args.check:
        print("Frozen sample and prompts validated, including final prompt after two real calculator calls.")
        return
    path = out / "run_config.json"
    if path.exists():
        recorded = json.loads(path.read_text(encoding="utf-8"))
        expected = dict(config)
        if args.analyze_only:
            # Keep the original launcher's hash as run provenance during offline reanalysis.
            expected["diagnostic_sha256"] = recorded["diagnostic_sha256"]
        if recorded != expected:
            raise ValueError("Incompatible run configuration")
        config = recorded
    elif args.analyze_only or (out.exists() and any(out.iterdir())):
        raise ValueError("Missing or unrecognized run configuration")
    else:
        v4.atomic_json(path, config)
    pairs_by_id = {p["pair_id"]: p for p in pairs}
    records = {}
    merged = out / "results.jsonl"
    if args.analyze_only and merged.is_file():
        saved_rows = v4.jsonl_read(merged)
    else:
        saved_rows = [json.loads(file.read_text(encoding="utf-8"))
                      for file in sorted((out / "records").glob("*.json"))]
    for row in saved_rows:
        key = row["pair_id"], row["arm"]
        assert key not in records and key[0] in pairs_by_id and key[1] in ARMS
        item = pairs_by_id[key[0]]
        assert row["question"] == item["hard_question"] and row["gold"] == item["hard_gold"]
        assert row["correct"] == v4.score(row["prediction"], row["gold"])
        audit_trace(row, config)
        records[key] = row
    if not args.analyze_only and len(records) < 2 * len(pairs):
        client = v4.ModelClient(config["base_url"], config["model"], config["temperature"],
                                config["max_tokens_per_call"], config["generation_seed"], 180)
        for pair_id, arm in config["schedule"]:
            if (pair_id, arm) in records:
                continue
            pair = pairs_by_id[pair_id]
            question, gold = pair["hard_question"], pair["hard_gold"]
            result = solve_case(client, question, arm)
            row = {"pair_id": pair_id, "version": "hard", "arm": arm, "question": question,
                   "gold": gold, "correct": v4.score(result["prediction"], gold), **result}
            audit_trace(row, config)
            v4.atomic_json(out / "records" / f"{pair_id}__{arm}.json", row)
            records[pair_id, arm] = row
            print(f"[{len(records)}/{len(config['schedule'])}] {pair_id} {arm} correct={row['correct']}", flush=True)
    assert len(records) == 2 * len(pairs), "Paired analysis requires all 200 outcomes"
    analyze(out, pairs, records, config)


if __name__ == "__main__":
    main()
