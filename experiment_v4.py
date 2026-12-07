"""DASE7506: run paired math experiments using a local OpenAI-compatible server."""
import argparse
import ast
import csv
import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path

METHODS = ("no_tool", "always_tool", "adaptive_tool")
VERSIONS = ("gsm8k", "hard")
BASE = "Solve the math word problem step by step. Give brief calculations."
# Preserve the v1 no-tool prompt verbatim to isolate the tool-protocol correction.
NO_TOOL = """Your last line must be FINAL: <number>. Use a plain number, without a unit.
If a calculator is available, you may use it. Otherwise calculate yourself.
No external calculator is available. Calculate yourself."""
TOOL = """You may use an external calculator at most twice. This is a turn-based dialogue.
At the end of THIS turn choose exactly ONE action:
- CALC: <arithmetic expression> requests a calculator result. STOP immediately after that line.
- FINAL: <number> submits your final answer and ends the task.
Never write both actions in the same response. Do not write an Observation yourself or guess a tool result.
For a CALC action, use only numbers, +, -, *, / and parentheses, without commas or variables.
The program will return the actual result in the next user message. Use only that result as the Observation.
For a FINAL action, use a plain number without units. Use the calculator when it would help with arithmetic."""
FINAL_AFTER_TOOL = """The calculator budget is exhausted. Do not output CALC or another Observation.
Use the real calculator results already supplied in user messages and finish with exactly one last line:
FINAL: <number>
Use a plain number without units."""
# Allow punctuation commas after numbers while preserving thousands groups.
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d|,\d{3})")
ANSWER = re.compile(r"^\s*\$?\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d{1,3})?|[-+]?\.\d+)\s*\$?\s*\.?\s*$")
MARKER = re.compile(r"^\s*(FINAL(?:\s+ANSWER)?|CALC)\s*:\s*(.*?)\s*$", re.I)
ABS_TOL = Decimal("0.000001")
REL_TOL = Decimal("1e-15")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(value)
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def jsonl_read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def max_abs_number(question):
    return max((abs(Decimal(n.replace(",", ""))) for n in NUMBER.findall(question)), default=Decimal(0))


def route(method, question, threshold):
    if method == "no_tool":
        return False
    if method == "always_tool":
        return True
    if method == "adaptive_tool":
        return max_abs_number(question) >= threshold
    raise ValueError("Unknown method")


def decimal_value(text):
    text = text.strip().replace("**", "").replace("__", "").replace("`", "").strip()
    if text.startswith("\\(") and text.endswith("\\)"):
        text = text[2:-2].strip()
    if text.startswith("\\boxed{") and text.endswith("}"):
        text = text[7:-1].strip()
    match = ANSWER.fullmatch(text)
    if not match:
        return None
    try:
        value = Decimal(match.group(1).replace(",", ""))
        if not value.is_finite() or abs(value) > Decimal("1e30"):
            return None
        return value
    except DecimalException:
        return None


def scan_actions(text):
    """Read explicit action boundaries, not arbitrary numbers or ordinary prose.

    Canonical CALC/FINAL, the observed CAL alias and colon-less numeric CAL are
    accepted. Inline colon-bearing actions must begin after a sentence boundary,
    or follow an already recognized action. Every expression still goes through
    the existing restricted arithmetic calculator.
    """
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    if "<think>" in clean.lower():
        return None, []
    lines = clean.splitlines()
    actions = []
    explicit = re.compile(r"(?<![\w])(CALC|CAL|FINAL(?:[ \t]+ANSWER)?|OBSERVATION)[ \t]*:[ \t]*", re.I)
    bare_calc = re.compile(r"^\s*(CALC|CAL)\s+([0-9eE+*/().\-×÷−\s]+)\s*$", re.I)
    for index, raw in enumerate(lines):
        plain = raw.replace("**", "").replace("__", "").replace("`", "")
        plain = re.sub(r"^\s*#{1,6}\s+", "", plain)
        matched = []
        for m in explicit.finditer(plain):
            before = plain[:m.start()]
            boundary = not before.strip() or bool(re.search(r"[.!?;]\s+$", before))
            if not boundary and matched:
                boundary = bool(before and before[-1].isspace())
            if boundary:
                matched.append(m)
        for k, m in enumerate(matched):
            label = m.group(1).upper()
            end = matched[k+1].start() if k+1 < len(matched) else len(plain)
            kind = "calc" if label in ("CALC","CAL") else "observation" if label == "OBSERVATION" else "final"
            style = []
            if label == "CAL":
                style.append("CAL_alias")
            if plain[:m.start()].strip():
                style.append("inline")
            actions.append({"line":index,"start":m.start(),"end":end,"plain":plain,
                            "kind":kind,"value":plain[m.end():end].strip(),
                            "style":style})
        if not matched:
            m = bare_calc.fullmatch(plain)
            if m and re.search(r"\d",m.group(2)):
                style = ["missing_colon"]
                if m.group(1).upper()=="CAL":
                    style.append("CAL_alias")
                actions.append({"line":index,"start":0,"end":len(plain),"plain":plain,
                                "kind":"calc","value":m.group(2).strip(),"style":style})
    return lines,actions


def parse_action(text):
    # One explicitly marked action, ending the response. No fallback extraction.
    lines, actions = scan_actions(text)
    if lines is None or len(actions)!=1:
        return "invalid",None
    a=actions[0]
    if any(line.strip() for line in lines[a["line"]+1:]) or a["kind"]=="observation":
        return "invalid",None
    if a["kind"]=="calc":
        return ("calc",a["value"]) if a["value"] else ("invalid",None)
    number=decimal_value(a["value"])
    return ("final",str(number)) if number is not None else ("invalid",None)


def parse_turn(text, allow_calc):
    """CALC is a hard turn boundary; only the first actual action is executed."""
    lines,actions=scan_actions(text)
    if lines is None:
        return "invalid",None,text,"",[]
    if allow_calc and actions and actions[0]["kind"]=="calc":
        a=actions[0]
        expression=a["value"]
        styles=list(a["style"])
        # An explicitly labeled arithmetic request may also contain a guessed
        # result (e.g. 6*7 = 42). Ignore that result and calculate the left side.
        guessed=""
        if expression.count("=")==1:
            left,right=(part.strip() for part in expression.split("=",1))
            if re.fullmatch(r"[0-9eE+*/().\-×÷−\s]+",left) and re.search(r"\d",left) and decimal_value(right) is not None:
                expression,guessed=left,"= "+right
                styles.append("guessed_equation_result_discarded")
        if not expression:
            return "invalid",None,text,"",[]
        i=a["line"]
        prefix_lines=lines[:i]
        before=a["plain"][:a["start"]].strip()
        if before:
            prefix_lines=prefix_lines+[before]
        assistant_text="\n".join(prefix_lines+["CALC: "+expression]).strip()
        ignored="\n".join([guessed,a["plain"][a["end"]:]]+lines[i+1:]).strip()
        return "calc",expression,assistant_text,ignored,styles
    if any(a["kind"]=="observation" for a in actions):
        return "invalid",None,text,"",[]
    kind,value=parse_action(text)
    styles=actions[0]["style"] if kind!="invalid" and actions else []
    return kind,value,text,"",styles


def score(prediction, gold):
    if prediction is None:
        return 0
    try:
        p, g = Decimal(prediction), Decimal(str(gold))
        if not p.is_finite() or not g.is_finite():
            return 0
        return int(abs(p-g) <= max(ABS_TOL, REL_TOL*abs(g)))
    except (DecimalException, ValueError, TypeError):
        return 0


def calculator(expression):
    """Decimal arithmetic via an AST allowlist. No eval/exec or arbitrary code."""
    if not isinstance(expression, str) or not 1 <= len(expression) <= 160:
        raise ValueError("Expression must contain 1-160 characters.")
    expr = expression.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
    if not re.fullmatch(r"[0-9eE+*/().\-\s]+", expr):
        raise ValueError("Use only numbers, +, -, *, / and parentheses; no commas.")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError) as e:
        raise ValueError("Malformed arithmetic expression.") from e
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Expression too complex.")
    def bounded(value):
        if not value.is_finite() or abs(value) > Decimal("1e30"):
            raise ValueError("Number exceeds calculator bounds.")
        return value
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(expr, node)
            if not literal or not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d{1,2})?", literal):
                raise ValueError("Invalid numeric literal.")
            return bounded(Decimal(literal))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return bounded(-value if isinstance(node.op, ast.USub) else value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                result = a+b
            elif isinstance(node.op, ast.Sub):
                result = a-b
            elif isinstance(node.op, ast.Mult):
                result = a*b
            else:
                result = a/b
            return bounded(result)
        raise ValueError("Unsupported expression.")
    try:
        with localcontext() as ctx:
            ctx.prec = 40
            v = visit(tree)
            if v == 0:
                return "0"
            return format(v.normalize(), "f") if v.adjusted() >= -40 else str(v.normalize())
    except DecimalException as exc:
        raise ValueError("Arithmetic error (e.g., division by zero).") from exc


class ModelClient:
    def __init__(self, base_url, model, temperature, max_tokens, seed, timeout):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        ids = [item["id"] for item in self.request("/models")["data"]]
        if not ids or (model and model not in ids) or (not model and len(ids) != 1):
            raise RuntimeError(f"Choose a valid --model from {ids}")
        self.model = model or ids[0]

    def request(self, path, payload=None):
        request = urllib.request.Request(
            self.base_url + path,
            data=None if payload is None else json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {exc.code}: {details}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Cannot reach model server: {exc}") from exc

    def __call__(self, messages):
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens, "seed": self.seed, "stream": False}
        start = time.perf_counter()
        result = self.request("/chat/completions", payload)
        elapsed = time.perf_counter() - start
        choice = result["choices"][0]
        usage = result.get("usage")
        fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        if not usage or any(not isinstance(usage.get(x), int) or usage[x] < 0 for x in fields):
            raise RuntimeError("Token usage unavailable or invalid. Stop before official evaluation.")
        if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
            raise RuntimeError("Token usage total is inconsistent with prompt + completion.")
        return {"request": payload, "content": choice["message"].get("content") or "",
                "reasoning_content": choice["message"].get("reasoning_content"),
                "finish_reason": choice.get("finish_reason"), "usage": usage,
                "latency_sec": elapsed}


class IncompleteSolve(RuntimeError):
    def __init__(self, cause, calls, events):
        super().__init__(str(cause))
        self.calls = calls
        self.events = events


def solve(client, question, open_tool, max_tool_calls=2):
    """Common solver for all methods; only tool availability is varied."""
    system = BASE + "\n" + (TOOL if open_tool else NO_TOOL)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": question + "\n/no_think"}]
    calls, events = [], []
    tool_calls = repairs = recovered_turns = normalized_actions = 0
    prediction, status, final_text = None, "unparseable", ""
    start = time.perf_counter()
    # 1 final turn + up to two real tool calls + one format/illegal-action repair.
    max_turns = 1 + (max_tool_calls if open_tool else 0) + 1
    for _ in range(max_turns):
        try:
            call = client([dict(m) for m in messages])
        except Exception as exc:
            raise IncompleteSolve(exc, calls, events) from exc
        calls.append(call)
        text = call["content"]
        final_text = text
        allowed = open_tool and tool_calls < max_tool_calls
        if call.get("finish_reason") == "length":
            kind, value, assistant_text, discarded, styles = "invalid", None, text, "", []
        else:
            kind, value, assistant_text, discarded, styles = parse_turn(text, allowed)
        events.append({"event": "model", "kind": kind, "round": len(calls), "content": text})
        if styles:
            normalized_actions += 1
            events.append({"event":"action_normalization","round":len(calls),"styles":styles,
                           "kind":kind,"canonical_value":value})
        if discarded:
            recovered_turns += 1
            events.append({"event": "protocol_recovery", "round": len(calls),
                           "reason": "first CALC ends the turn; ignore premature suffix",
                           "assistant_prefix": assistant_text, "discarded_suffix": discarded})
        if kind == "final":
            prediction, status = value, "final"
            break
        messages.append({"role": "assistant", "content": assistant_text})
        if kind == "calc" and open_tool and tool_calls < max_tool_calls:
            tool_calls += 1
            try:
                result = calculator(value)
                ok = True
            except ValueError as exc:
                result, ok = "ERROR: " + str(exc), False
            left = max_tool_calls - tool_calls
            events.append({"event": "calculator", "expression": value, "result": result, "ok": ok})
            if left == 0:
                # Remove the CALC option explicitly in the next turn's system instruction.
                messages[0] = {"role": "system", "content": BASE + "\n" + FINAL_AFTER_TOOL}
                instruction = "Calculator closed. Use the real results above. Return FINAL: <number> now."
            else:
                instruction = f"Remaining calculator calls: {left}. Choose one action: CALC or FINAL. Never both."
            messages.append({"role": "user", "content": f"Observation: {result}\n{instruction}\n/no_think"})
            continue
        if repairs >= 1:
            status = "tool_budget_exceeded" if kind == "calc" and open_tool else "unparseable"
            break
        repairs += 1
        hint = ("Calculator is unavailable. End with FINAL: <number> only." if kind == "calc" and not allowed else
                "Choose one action for this turn. If CALC, stop after the expression and wait for a real Observation; otherwise FINAL: <number>." if allowed
                else "End with exactly one FINAL: <number> line. Do not request a calculator.")
        events.append({"event": "format_repair", "feedback": hint})
        messages.append({"role": "user", "content": hint + "\n/no_think"})
    usage = {key: sum(c["usage"][key] for c in calls) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return {"prediction": prediction, "outcome": status, "final_text": final_text,
            "tool_calls": tool_calls, "calculator_errors": sum(not e["ok"] for e in events if e["event"] == "calculator"),
            "format_repairs": repairs, "protocol_recoveries": recovered_turns, "action_normalizations": normalized_actions, "llm_calls": len(calls), "latency_sec": time.perf_counter()-start,
            **usage, "calls": calls, "events": events}


def record_key(row):
    return (row["pair_id"], row["version"], row["method"])


def expected_tasks(pairs, seed):
    tasks = [(p, v, m) for p in pairs for v in VERSIONS for m in METHODS]
    random.Random(seed).shuffle(tasks)
    return tasks


def record_path(out, key):
    pair_id, version, method = key
    if not re.fullmatch(r"gsm8k_\d+_hard_\d+", pair_id) or version not in VERSIONS or method not in METHODS:
        raise ValueError(f"Invalid record key: {key}")
    return out / "records" / f"{pair_id}__{version}__{method}.json"


def read_records(out):
    files = sorted((out / "records").glob("*.json"))
    if files:
        rows = [json.loads(file.read_text(encoding="utf-8")) for file in files]
    elif (out / "results.jsonl").exists():
        rows = jsonl_read(out / "results.jsonl")
    else:
        rows = []
    result = {}
    for row in rows:
        key = record_key(row)
        if key in result:
            raise ValueError(f"Duplicate result: {key}")
        result[key] = row
    return result


def csv_write(path, rows, header=None):
    if rows:
        header = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header or ["status"])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(out, config, records):
    pairs = config["pair_ids"]
    expected = {(p,v,m) for p in pairs for v in VERSIONS for m in METHODS}
    if not set(records).issubset(expected):
        raise ValueError("Results contain keys outside the frozen sample.")
    rows = []
    for k in sorted(records):
        r = dict(records[k])
        # Rescore from the stored final message, not the precomputed correct field.
        kind, prediction = parse_action(r["final_text"])
        pred = prediction if kind == "final" and r["outcome"] == "final" else None
        if r["prediction"] != pred:
            raise ValueError(f"Saved prediction disagrees with parsed final answer: {k}")
        gold = config["gold"][r["pair_id"]][r["version"]]
        if Decimal(str(gold)) != Decimal(str(r["gold"])):
            raise ValueError(f"Saved gold disagrees with run configuration: {k}")
        r["correct"] = score(pred, gold)
        rows.append(r)
    n = len(pairs)
    def average(group, key):
        return round(sum(r[key] for r in group)/len(group), 6) if group else ""
    summary = []
    for v in VERSIONS:
        for m in METHODS:
            group = [r for r in rows if r["version"] == v and r["method"] == m]
            correct = sum(r["correct"] for r in group)
            summary.append({"version": v, "method": m, "planned": n, "completed": len(group),
                            "status": "complete" if len(group) == n else "incomplete",
                            "correct": correct, "accuracy_pct": round(100*correct/n, 6),
                            "avg_total_tokens": average(group, "total_tokens"),
                            "avg_prompt_tokens": average(group, "prompt_tokens"),
                            "avg_completion_tokens": average(group, "completion_tokens"),
                            "tool_call_rate_pct": round(100*sum(r["tool_calls"] > 0 for r in group)/len(group), 6) if group else "",
                            "tool_open_rate_pct": round(100*sum(r["tool_open"] for r in group)/len(group), 6) if group else "",
                            "avg_tool_calls": average(group, "tool_calls"), "avg_llm_calls": average(group, "llm_calls"),
                            "avg_latency_sec": average(group, "latency_sec"),
                            "unparseable_or_other_failure": sum(r["outcome"] != "final" for r in group),
                            "calculator_errors": sum(r["calculator_errors"] for r in group),
                            "protocol_recoveries": sum(r.get("protocol_recoveries", 0) for r in group),
                            "action_normalizations": sum(r.get("action_normalizations", 0) for r in group)})
    csv_write(out / "summary.csv", summary)
    flat = [{k: v for k,v in r.items() if k not in ("calls", "events", "final_text")} for r in rows]
    csv_write(out / "results.csv", flat)
    atomic_text(out / "results.jsonl", "".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in rows))
    comparisons = []
    if len(rows) == len(expected):
        lookup = {record_key(r): r for r in rows}
        deltas = {}
        for v in VERSIONS:
            for a,b in [("no_tool","always_tool"), ("always_tool","adaptive_tool")]:
                changes = [(lookup[(p,v,a)], lookup[(p,v,b)]) for p in pairs]
                gain = 100*sum(y["correct"]-x["correct"] for x,y in changes)/n
                deltas[(v,a,b)] = gain
                comparisons.append({"version": v,"contrast": f"{b} minus {a}","accuracy_delta_pp": round(gain,6),
                                    "avg_total_token_delta": round(sum(y["total_tokens"]-x["total_tokens"] for x,y in changes)/n,6),
                                    "wrong_to_correct": sum(x["correct"]==0 and y["correct"]==1 for x,y in changes),
                                    "correct_to_wrong": sum(x["correct"]==1 and y["correct"]==0 for x,y in changes)})
        comparisons.append({"version": "hard_minus_gsm8k", "contrast": "difference_in_calculator_accuracy_gain",
                            "accuracy_delta_pp": round(deltas[("hard","no_tool","always_tool")]-deltas[("gsm8k","no_tool","always_tool")],6),
                            "avg_total_token_delta": "", "wrong_to_correct": "", "correct_to_wrong": ""})
    csv_write(out / "comparisons.csv", comparisons, ["version","contrast","accuracy_delta_pp","avg_total_token_delta","wrong_to_correct","correct_to_wrong"])
    total_latency = sum(r["latency_sec"] for r in rows)
    timing = {"completed":len(rows), "planned":len(expected), "summed_solve_latency_sec":round(total_latency,3),
              "avg_solve_latency_sec":round(total_latency/len(rows),3) if rows else None,
              "estimated_600_solve_hours":round(total_latency/len(rows)*600/3600,3) if rows else None}
    atomic_json(out / "timing.json", timing)
    print(f"Summary: {len(rows)}/{len(expected)} completed; results in {out.resolve()}")
    for r in summary:
        print(f'{r["version"]:6} {r["method"]:13} {r["correct"]}/{r["planned"]} planned correct | '
              f'{r["avg_total_tokens"]} tokens/question | {r["completed"]} completed')
    return summary, comparisons


def run(args):
    if args.limit is not None and (args.limit < 1 or args.split == "formal"):
        raise ValueError("--limit is a positive pilot-only smoke-test option")
    if not args.threshold.is_finite() or args.threshold <= 0:
        raise ValueError("Threshold must be positive")
    if args.max_tokens < 64 or args.max_tokens > 2048 or not 0 <= args.temperature <= 2:
        raise ValueError("Invalid generation parameters")
    data = args.data / f"{args.split}_pairs.jsonl"
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("sha256", {}).get(data.name) != sha(data):
        raise ValueError("Sample checksum differs from the stage 1 manifest. Do not alter samples.")
    pairs = jsonl_read(data)
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs or len({p["pair_id"] for p in pairs}) != len(pairs):
        raise ValueError("Empty sample or duplicate pair IDs")
    if any(p["split"] != args.split for p in pairs):
        raise ValueError("Sample split mismatch")
    client = ModelClient(args.base_url,args.model,args.temperature,args.max_tokens,args.seed,args.timeout)
    config = {"split":args.split,"limit":args.limit,"pair_ids":[p["pair_id"] for p in pairs],
              "sample_sha256":sha(data),"dataset_manifest":manifest,
              "gold":{p["pair_id"]:{v:p[v+"_gold"] for v in VERSIONS} for p in pairs},
              "model":client.model,"base_url":args.base_url,"seed":args.seed,"temperature":args.temperature,
              "max_tokens_per_call":args.max_tokens,"max_tool_calls":2,"format_repair_budget":1,
              "thinking_mode":"Qwen /no_think every user turn", "threshold":str(args.threshold),
              "absolute_tolerance":str(ABS_TOL),"relative_tolerance":str(REL_TOL),
              "prompts":{"base":BASE,"tool":TOOL,"no_tool":NO_TOOL,"final_after_tool":FINAL_AFTER_TOOL},
              "protocol":"v3 canonical or CAL alias, numeric colon-less CAL, explicit inline action after sentence boundary, discard guessed equation RHS; first CALC is a hard boundary; strict final numeric scoring",
              "routing_number_pattern":NUMBER.pattern,
              "runner_sha256":sha(Path(__file__))}
    out = args.output or Path("outputs") / (args.split if not args.limit else "smoke")
    cfg_path = out / "run_config.json"
    if cfg_path.exists():
        if json.loads(cfg_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing output configuration differs; choose a NEW --output folder. Never mix runs.")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Output folder is nonempty without run_config.json")
        atomic_json(cfg_path,config)
    records = read_records(out)
    tasks = expected_tasks(pairs,args.seed)
    expected = {(p["pair_id"],v,m) for p,v,m in tasks}
    if not set(records).issubset(expected):
        raise ValueError("Unexpected saved record key")
    # If a repository was restored from JSONL only, persist records before appending.
    for key,row in records.items():
        path = record_path(out,key)
        if not path.exists():
            atomic_json(path,row)
    print(f"Model {client.model}; {len(pairs)} paired questions; {len(records)}/{len(tasks)} already complete.")
    error = None
    try:
        for pair,v,m in tasks:
            key = pair["pair_id"],v,m
            if key in records:
                continue
            question, gold = pair[v+"_question"],pair[v+"_gold"]
            tool_open = route(m,question,args.threshold)
            print(f"[{len(records)+1}/{len(tasks)}] {key[0]} {v} {m} | tool={tool_open}",flush=True)
            result = solve(client,question,tool_open)
            row = {"pair_id":key[0],"gsm8k_id":pair["gsm8k_id"],"hard_id":pair["hard_id"],
                   "version":v,"method":m,"question":question,"gold":gold,
                   "tool_open":int(tool_open),"max_abs_number":str(max_abs_number(question)),
                   "correct":score(result["prediction"],gold),**result}
            atomic_json(record_path(out,key),row)
            records[key]=row
            print(f'  answer={row["prediction"]} correct={row["correct"]} tokens={row["total_tokens"]} '
                  f'calculator={row["tool_calls"]} time={row["latency_sec"]:.2f}s',flush=True)
    except KeyboardInterrupt:
        print("Paused. Completed solves are saved; rerun the same command to resume.")
        error = "interrupted"
    except Exception as exc:
        # Do not count infrastructure failures as mathematical answer failures.
        error = str(exc)
        print("Run stopped on an infrastructure/runtime error:",error)
        # Keep successful rounds of failed solves separate from the primary metrics.
        failure = {"error":error,"completed":len(records),"planned":len(tasks),"task":list(key),"time_epoch":time.time()}
        if isinstance(exc, IncompleteSolve):
            failure.update({"partial_calls":exc.calls,"partial_events":exc.events})
        atomic_json(out / "errors" / f"failure_{time.time_ns()}.json",failure)
        atomic_json(out / "last_error.json",failure)
    finally:
        summarize(out,config,records)
    if error and error != "interrupted":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    p = sub.add_parser("run",help="run or resume the experiment")
    p.add_argument("--split",choices=["pilot","formal"],default="pilot")
    p.add_argument("--limit",type=int,help="only run first N pilot pairs, for smoke tests")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--output",type=Path)
    p.add_argument("--base-url",default="http://127.0.0.1:8080/v1")
    p.add_argument("--model",default="")
    p.add_argument("--threshold",type=Decimal,default=Decimal(1000))
    p.add_argument("--temperature",type=float,default=0.0)
    p.add_argument("--max-tokens",type=int,default=512)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--timeout",type=int,default=180)
    b = sub.add_parser("rebuild",help="reconstruct tables from saved records without model calls")
    b.add_argument("--run-dir",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="run":
        run(args)
    else:
        config=json.loads((args.run_dir/"run_config.json").read_text(encoding="utf-8"))
        if config.get("runner_sha256") != sha(Path(__file__)):
            raise ValueError("Runner code differs from the recorded version; use the recorded V4 runner to rebuild.")
        summarize(args.run_dir,config,read_records(args.run_dir))


if __name__=="__main__":
    main()
