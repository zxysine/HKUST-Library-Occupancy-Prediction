# Historical replay

The source in src/history/ retains the original models and split dates. Later modules use prefixed names in source control. prepare.py restores operational filenames and creates output directories in the isolated run tree. The Round 3 calendar parser reads a local configuration extracted safely from the archived hand-transcribed constants without executing that archived file.

Use the modern [environment](requirements.txt) for the verified complete numerical replay. The older [A3 environment](requirements-a3.txt) documents the separate numerical and plotting setup used at that stage. The numerical checks were also passed for A3 in the modern environment. OpenMP may require the platform runtime that matches your XGBoost build. The runner sets one BLAS thread and two OpenMP threads. It does not refresh any URL.

| Stage ID | Authorized local inputs and dependencies | Important numerical checks |
|---|---|---|
| round1 | work/gate_hourly_aggregated.json, headcount_audit_response.json and headcount_datestring.json | Gate, occupancy and early baselines |
| round2 | Round 1 outputs and the round2 gate_updates.json / headcount_updates.json snapshots | Rolling predictions and 15 ridge configurations |
| round3 | Round 2 outputs and the archived round3 academic_dates.py constants | Calendar models, fitted departure parameters, alignment sensitivity |
| a3_20261117 | Annual 2023–2026 Gate and Headcount JSON, context, holidays, calendar periods, area schema and population provenance under data/ | A0–A3d, D0/D1, ablations, candidate tuning and historical predictions |
| departure_20261215 | A3 results and annual aggregate five-floor JSON | D1–D3b and alternate screening |
| factorial_20261215 | Earlier verified stages, with the original A4 and departure settings | A4, D4–D7, actual Gate reconstruction, sixteen crossed forecasts and controls |
| floor_20261215 | Verified factorial outputs and existing public snapshots | Twenty-one variants, holdout hours, frozen predictions, decomposition and floor metrics |

The runner compares shapes, numeric values, category labels, missingness and timestamps with archived outputs. It writes settings, checksums, per-table results and logs under the run directory. Passes are reused only if their inputs, environment, checked outputs and code hashes match. A partial legacy run restarts only the affected stage because its original scripts write many products after completing their loops. An update requires a fresh destination if a generated copy of the source changed.

    python scripts/replay.py --archive /path/to/authorized/project --run-dir .local/history
    python scripts/replay.py --archive /path/to/authorized/project --run-dir .local/history --verify-only
    python scripts/model.py D5g --run-dir .local/history
    python scripts/model.py F6d --archive /path/to/authorized/project --run-dir .local/history
    python scripts/model.py observed_academic --stage round3 --run-dir .local/history

The last two commands illustrate current and legacy IDs. A model selection runs its original experiment and prerequisite stages if necessary, then reports that model's rows. Models originally evaluated in a common comparison are fitted and scored on that same shared stage. The floor predictor can also call a single frozen F model with a supplied date and total. The detailed stage CSVs remain local.

In the history, occupancy coverage changed between the earlier composite counts and the later screened five-floor definition. The comparisons preserve the archived scope. The common-snapshot table derives the modern figures from aligned predictions. See [Historical Results](docs/HISTORICAL_RESULTS.md).
