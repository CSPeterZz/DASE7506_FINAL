"""Smoke test the local OpenAI-compatible llama.cpp server, no API credits needed."""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

def call(url, payload=None, timeout=180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, default=Path("smoke_test.json"))
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    if args.output.exists():
        parser.error("Output already exists; choose --output for a different test.")
    try:
        models = call(base + "/models", timeout=args.timeout)
        ids = [entry["id"] for entry in models["data"]]
        print("Available models:", ids)
        if not ids:
            raise ValueError("No model available")
        model = args.model or ids[0]
        if model not in ids:
            raise ValueError("Requested model not listed by server")
        request = {"model": model, "messages": [
            {"role": "system", "content": "Solve the math word problem step by step. End with FINAL: <number>."},
            {"role": "user", "content": "There are 7 boxes of 12 pencils each. 9 pencils are removed. How many remain? /no_think"}
        ], "temperature": 0, "max_tokens": 384, "stream": False}
        start = time.perf_counter()
        result = call(base + "/chat/completions", request, timeout=args.timeout)
        latency = round(time.perf_counter() - start, 3)
        choice = result["choices"][0]
        content = choice["message"].get("content") or ""
        usage = result.get("usage")
        print("Response:", content)
        print("Usage:", usage, "Latency (s):", latency, "Finish:", choice.get("finish_reason"))
        report = {"request": request, "latency_sec": latency, "response": result, "expected_answer": "75"}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if not content or not usage or any(usage.get(key) is None for key in ("prompt_tokens", "completion_tokens", "total_tokens")):
            raise ValueError("Missing response text or complete token usage; inspect saved response.")
        print("Server connection and usage reporting passed. Check whether the answer is 75.")
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP error {exc.code}: {exc.read().decode('utf-8', errors='replace')}")
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
        raise SystemExit(f"Smoke test failed: {exc}. Verify server window, address and loaded model.")


if __name__ == "__main__":
    main()
