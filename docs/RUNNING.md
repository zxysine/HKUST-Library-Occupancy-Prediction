# Running the project

Run commands from the repository root. The quick checks use synthetic inputs. Prediction and historical replay require local research files.

## Quick check

Use Python 3.13 and install the [pinned dependencies](../requirements.txt).

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python prepare.py --check
    python -m unittest discover -s tests
    python scripts/final_test.py --synthetic

The quick checks and CI exercise the model contracts using synthetic values. They need no observations, network access or fitted weights.

## Predict one hour

Run `python predict.py` and enter a date and a whole hour in Hong Kong time. The program prints the frozen primary forecast for 1F, G/F, LG1, LG3, LG4 and the total. Whole-person floor counts add up to the displayed total.

The project maintainer sets up `.local/predict.toml` once. Paths are relative to that file or absolute.

```toml
run_dir = "history"
freeze = "frozen.json"
gate_vintages = "gate-vintages.csv"
# opening_scopes = "opening-scopes.csv"
```

Point `run_dir` and `freeze` to the matching private model run and freeze manifest. Keep `gate_vintages` supplied with verified Gate snapshots in the [documented CSV format](DATA_DICTIONARY.md). The CLI reads this local feed automatically. A fresh Gate snapshot must already have been available by midnight of the target date. The CLI reports missing coverage when it cannot produce a valid forecast.

The CLI assumes all five floors are open. To apply confirmed closures without prompting the user, set `opening_scopes` to a CSV with `target_hkt,scope` columns. Use `lg1_only_confirmed` at hours when only LG1 is open and the other four floors are confirmed clear.

## Reproduce the history

Give the runner the local, authorized archive root containing the historical outputs/ and work/ directories.

    python scripts/replay.py --archive "$HKUST_ARCHIVE" --run-dir .local/history
    python scripts/model.py A4+D4+F6d --run-dir .local/history

The runner preserves the archive, stages inputs using a fixed allowlist and resumes from individually verified checkpoints. The [reproduction guide](../REPRODUCIBILITY.md) lists all seven stages and explains how to target one model. [Verified results](HISTORICAL_RESULTS.md) summarize the numerical comparison.
