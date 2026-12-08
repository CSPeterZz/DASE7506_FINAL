# When Does Calculator Access Help?
## A Paired Study on GSM8K and GSM-Hard

DASE7506 course project, The University of Hong Kong. The study compares three calculator-access policies for a locally hosted Qwen3-4B model on 100 matched GSM8K and GSM-Hard question pairs. **V4 is the formal evaluation.** It corrects a number-extraction bug found after V3 and uses the same 100 pairs, question text and reference answers.

[Project repository](https://github.com/CSPeterZz/DASE7506_FINAL)

## Reproduce the paper analysis offline

Use Python 3.14 from the repository root. Install the analysis dependencies once if needed.

```powershell
python -m pip install -r requirements-analysis.txt
```

Rebuild the result tables, statistical tests, error cases and paper figures with one command.

```powershell
python -B formal_analysis.py
```

The analysis reads the saved V4 JSONL and run configuration in `outputs/formal_v4/` and writes to `outputs/formal_v4_analysis/`. The analysis command works offline with the dependencies installed. It requires neither model weights nor a model server. Pass `--out <directory>` to generate a separate copy.

| Output | Contents |
|---|---|
| `summary.csv`, `pooled_summary.csv` | Accuracy, total tokens and calculator usage |
| `paired_bootstrap.csv` | Exploratory 95% percentile intervals from 20,000 resamples of the original pair IDs, with seed 42 |
| `mcnemar.csv` | Two-sided exact McNemar tests by dataset and exact pair-block sign-flip tests for pooled scores |
| `random_routing.csv` | Exact fixed-count random routing and Adaptive replay from saved baseline responses, alongside observed Adaptive results |
| `matched_tool_condition.csv` | First-request, prediction and correctness differences under matched access |
| `case_examples.md`, `error_cases.csv`, `paired_transitions.csv`, `error_breakdown.csv` | Trace evidence, all paired outcome changes and primary error counts |
| `figures/`, `table_*.tex` | Vector PDFs, 300-dpi PNGs, LaTeX figure includes and tables |

Each bootstrap draw keeps both question variants and all three methods together. The RQ1 `hard_minus_gsm8k` row in `paired_bootstrap.csv` subtracts the GSM8K Always Tool minus No Tool accuracy gain from the corresponding GSM-Hard gain. The V4 estimate is +6 percentage points with a 95% interval of [−5, +17]. Reported p-values are exploratory and unadjusted. Random routing matches Adaptive access counts within each dataset. On GSM-Hard the budget is 100/100, which fixes every replay assignment to Always Tool.

## Formal V4 results

Each dataset row uses 100 questions per policy. The pooled rows use 200 questions per policy, for 600 completed solves overall.

| Dataset | Policy | Accuracy | Mean total tokens | Calculator access | Actual invocation |
|---|---|---:|---:|---:|---:|
| GSM8K | No Tool | 90% | 277.46 | 0% | 0% |
| GSM8K | Always Tool | 85% | 526.94 | 100% | 50% |
| GSM8K | Adaptive Tool | 89% | 301.59 | 7% | 6% |
| GSM-Hard | No Tool | 37% | 490.21 | 0% | 0% |
| GSM-Hard | Always Tool | 38% | 738.50 | 100% | 82% |
| GSM-Hard | Adaptive Tool | 36% | 734.15 | 100% | 82% |
| Pooled | No Tool | 63.5% | 383.84 | 0% | 0% |
| Pooled | Always Tool | 61.5% | 632.72 | 100% | 66% |
| Pooled | Adaptive Tool | 62.5% | 517.87 | 53.5% | 44% |

Adaptive Tool used 114.85 fewer tokens per question than Always Tool (paired 95% CI 96.27 to 133.25). Its observed pooled accuracy difference was +1.0 percentage point (95% CI −2.5 to +4.5). Fixed-count random replay had 63.83% expected pooled accuracy versus 64.00% for Adaptive replay. This comparison gives limited evidence of question-selection gains at the same budget.

V4 correctly recognizes numbers followed by punctuation commas while retaining grouped thousands. This reopens tool access for five GSM-Hard questions that V3 missed. In V4, the matched same-access solutions had identical initial requests, but 5/200 predictions and 3/200 correctness labels differed. The traces do not establish a backend cause.

## Decimal-preservation diagnostic on GSM-Hard

We reran Always Tool on the same 100 GSM-Hard questions under two prompts, for 200 new solutions. The control used the V4 prompt. The treatment added one instruction to preserve exact decimals returned by the calculator and avoid rounding or truncation unless requested. The instruction stays active after the second calculator call. Both arms use the same model, scoring, generation settings and two-call budget. The order is randomized within pairs, with each arm first for 50 questions. These results are reported separately from the formal V4 run.

| Diagnostic measure | Control | Decimal prompt | Paired difference (95% bootstrap CI) |
|---|---:|---:|---:|
| Accuracy | 39/100 | 40/100 | +1 pp [−6, +8] |
| Flagged integer-rounding or truncation errors | 7/100 | 3/100 | −4 pp [−9, +1] |

A rounding or truncation error is flagged when a non-integer calculator observation matches the reference within the V4 scoring tolerance and the incorrect final answer equals that observation rounded half up or truncated toward zero. Seven questions changed from wrong to correct and six changed from correct to wrong (two-sided exact McNemar p = 1.00). The targeted error count fell in this run. The overall accuracy effect remains uncertain.

With the analysis dependencies installed, recompute the diagnostic from the saved records without a model server.

```powershell
python -B decimal_prompt_diagnostic.py --analyze-only
```

To generate a fresh pair of diagnostic runs, start the same local model server described below and run the following command. The default destination is `outputs/reproduced_decimal_prompt_diagnostic/`. Use the same command to resume that destination.

```powershell
python -B decimal_prompt_diagnostic.py
```

The saved [diagnostic results](outputs/decimal_prompt_diagnostic/) include the [paired predictions and flags](outputs/decimal_prompt_diagnostic/paired_cases.csv), [statistics](outputs/decimal_prompt_diagnostic/summary.json), merged traces, run configuration and recorded runtime metadata. The run configuration retains the original launcher's hash. The summary records the hash of the portable analysis script used to rebuild it.

## Run a new formal evaluation

The included `data/` directory already contains the checksummed 100 formal pairs. Use it directly for a matched rerun. The inference runner uses the Python standard library. The separate `requirements-lock.txt` records the Python package versions from dataset preparation.

The recorded backend is llama.cpp [build b13024](https://github.com/ggml-org/llama.cpp/releases/tag/b13024) (`b13024-2ed8d0971`) on Windows with Vulkan and an NVIDIA GeForce RTX 5070 Ti Laptop GPU. The model is [Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF), quantization Q4_K_M, snapshot `bc640142c66e1fdd12af0bd68f40445458f3869b`. Verify the GGUF file against the SHA-256 in [the V4 runtime manifest](outputs/formal_v4/runtime.json).

Start the matching local server from the directory holding the verified model. `Vulkan0` is the recorded GPU device identifier. Use `llama-server.exe --list-devices` to identify the equivalent device on another machine.

```powershell
llama-server.exe --model Qwen3-4B-Q4_K_M.gguf --alias Qwen/Qwen3-4B-GGUF:Q4_K_M --host 127.0.0.1 --port 8080 --ctx-size 4096 --cors-origins localhost --device Vulkan0
```

From the project root on the same machine, start the runner in a new output directory.

```powershell
python -B experiment_v4.py run --split formal --output outputs/reproduced_formal_v4 --model Qwen/Qwen3-4B-GGUF:Q4_K_M --threshold 1000 --seed 42 --temperature 0 --max-tokens 512
```

Rerun the same command to resume that run. The tool budget is two calls, with one format repair. Repeated generation can vary even with the saved settings.

## Repository layout

```text
experiment_v4.py                Formal runner and evaluator
formal_analysis.py              Offline analysis entry point
decimal_prompt_diagnostic.py    Paired GSM-Hard prompt diagnostic and offline replay
analysis_figures.py              Figure and LaTeX table generators
prepare_data.py                  Dataset pairing and sample generation
test_experiment_v4.py            Routing regression tests
test_prepare_data.py             Pairing and number extraction tests
data/                           Frozen inputs, matching audit and manifest
outputs/formal_v4/               Main V4 run and runtime manifests
outputs/formal_v4_analysis/      Paper tables, figures and case evidence
outputs/decimal_prompt_diagnostic/  Paired diagnostic traces, outcomes and configuration
archive/v3/                     Historical V3 runner, tests and formal results
archive/development/             Earlier runners, smoke tests and pilot results
```

The formal directories retain the merged JSONL with all raw responses, tool events and scoring. A copy of the merged JSONL and run configuration is sufficient for rebuilding the runner outputs without a model server. The original per-solve files duplicate the merged records.

Run the main tests with `python -B -m unittest discover -v`. See [the archive guide](archive/README.md) for the V3 audit path.
