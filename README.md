# HKUST Library Occupancy Prediction

How many people will be in the library at a given hour, and how will they be distributed across five floors?

This student research project forecasts hourly gate entries, estimates how long visitors stay and allocates the predicted total across **1F, G/F, LG1, LG3 and LG4**. Times use Hong Kong local time. The unit of occupancy is people. Belongings left on seats do not count as people.

**Current release** · Source snapshot with synthetic checks. The historical data, trained weights and independent manual counts are excluded. A full historical replay requires additional inputs.

## Try the checks

Use a Python 3.13 environment with the dependencies in [requirements.txt](requirements.txt).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py --check
```

On Windows, activate the environment with `.venv\Scripts\activate`. The checks exercise error metrics, hourly conservation across time bins, survival calculations, floor closures and integer allocation. They use synthetic examples only. Running `python prepare.py` without flags restores the original folder layout using only the standard library.

## Explore the experiments

| Question | Source | Main comparison |
|---|---|---|
| How many visits begin each hour? | [Arrival baselines](a3_run.py) · [Boosted trees](factorial_arrival.py) | A0–A4 |
| How many visitors remain? | [Early departure study](departure_run.py) · [Extended models](factorial_departure.py) | D1–D7, with D3a and D3b evaluated separately |
| How do errors combine? | [Crossed experiment](factorial_run.py) · [Diagnostics](factorial_diagnostics.py) | Two arrival models × eight departure specifications |
| Which floors do visitors use? | [Screening](floor_data.py) · [Models](floor_models.py) · [Evaluation](floor_run.py) | 21 variants from F1a to F7c |

The source files retain the original logic. Prefixes distinguish files that shared the same name in separate experiments. **Use the generated folders for execution** so local imports and relative paths resolve correctly. See the [model guide](MODEL_GUIDE.md) and [input checklist](REPRODUCIBILITY.md).

## Reading the historical results

| Evaluation on 309 regular opening reference rounds in 2026 | MAE | Unit |
|---|---:|---|
| A4 + D4 predicts the building total | 154.83 | people per round |
| F1a allocates the observed total | 40.44 | people per floor |
| F6d allocates the observed total | 16.17 | people per floor |
| A4 + D4 + F6d predicts all five floors | 34.85 | people per floor |

These values were transcribed from the historical experiment logs. The 2025 forward validation selected F6d. The 2026 backtest runs through 16 November. The 16.17 figure isolates allocation quality by supplying the true total. **34.85 people per floor** measures the full forecast in this comparison. Independent field evaluation remains separate.

## Data sources

The [HKUST Library analytics dashboards](https://library.hkust.edu.hk/about-us/statistics/library-data-analytics-dashboards) provide the historical entry and headcount series. Academic calendars, enrollment snapshots and reference class times supply context. Live dashboards can change over time.
