# Development and V3 archive

The current formal results are in the root `outputs/formal_v4/` directory.

- `v3/` contains the original V3 runner and tests. `v3/formal/` contains the historical 600-solution run before the numeric routing fix.
- `development/` contains the V1 and V2 runners and tests, the model connectivity smoke report, and the saved pilot and smoke results.

Use the archived V3 executable to audit its saved results. For a read-only comparison, copy `v3/formal/` to a separate directory first and pass that directory to the rebuild command. Run commands from the repository root.

```powershell
python -B archive/v3/experiment_v3.py rebuild --run-dir archive/v3/formal
```

The archived runs retain merged JSONL where available. Duplicate per-solve JSON files are excluded from this package.
