# HKUST Library Occupancy Prediction

The project forecasts HKUST Library occupancy at a given Hong Kong local hour. It predicts arrivals, models departures and allocates the result across **1F, G/F, LG1, LG3 and LG4**. A person is the unit of occupancy. Belongings alone add zero people.

[**Open Library Outlook**](https://hkust-library-forecast.benttide9.chatgpt.site) · [Website maintenance](backend/README.md)

The site shows reference averages where no approved hourly forecast exists. [Independent field evaluation](docs/FINAL_TEST.md) is complete for allocation given the observed total. End-to-end scoring still lacks eligible input vintages. The archived records, course materials, fitted weights and manual observations stay in the local research workspace.

## Quick check

Use Python 3.13 and install the [pinned dependencies](requirements.txt).

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python prepare.py --check
    python -m unittest discover -s tests
    python scripts/final_test.py --synthetic

The quick checks and CI exercise the model contracts using synthetic values. They need no observations, network access or fitted weights.

## Reproduce the history

Give the runner the local, authorized archive root containing the historical outputs/ and work/ directories.

    python scripts/replay.py --archive "$HKUST_ARCHIVE" --run-dir .local/history
    python scripts/model.py A4+D4+F6d --run-dir .local/history

The runner preserves the archive, stages inputs using a fixed allowlist and resumes from individually verified checkpoints. The [reproduction guide](REPRODUCIBILITY.md) lists all seven stages and explains how to target one model. [Verified results](docs/HISTORICAL_RESULTS.md) summarize the numerical comparison.

## What the errors mean

| 2026 historical normal-opening evaluation on the same 309 snapshots | MAE |
|---|---:|
| A4+D4 predicts the five-floor total | 154.83 people per snapshot |
| F1a allocates the observed total | 40.44 people per floor |
| F6d allocates the observed total | 16.17 people per floor |
| A4+D4+F6d predicts the total and then allocates it | 34.85 people per floor |

F6d was selected using the 2025 rolling validation. F6b remains a simpler allocation comparator. The 16.17 score measures allocation when the total is known. The 34.85 score measures the full forecast on the same observations.

[Models](MODEL_GUIDE.md) · [Iteration log](ITERATION_LOG.md) · [Data dictionary](docs/DATA_DICTIONARY.md) · [References](docs/REFERENCES.md) · [Final-test protocol](docs/FINAL_TEST.md)
