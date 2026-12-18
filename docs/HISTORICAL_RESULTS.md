# Verified historical results

The original scripts ran in an isolated workspace. Comparisons require identical table shapes, column order, categorical fields, timestamp order and missingness. Numeric comparisons use absolute tolerance 5e-6 and relative tolerance 2e-8 to accommodate cross-runtime arithmetic. Parameter JSON is checked recursively where listed by the runner. This report contains aggregate errors only.

| Stage | Checks | Byte-identical files | Largest absolute CSV difference |
|---|---:|---:|---:|
| round1 | 4 | 0 | 2.46e-11 |
| round2 | 6 | 0 | 9.82e-11 |
| round3 | 8 | 2 | 1.01e-10 |
| a3_20261117 | 11 | 0 | 2.42e-09 |
| departure_20261215 | 11 | 2 | 6.35e-09 |
| factorial_20261215 | 14 | 6 | 2.04e-07 |
| floor_20261215 | 15 | 7 | 2.24e-09 |

## Matched 2026 normal-opening comparison

All four rows use the exact same 309 dates and clock times, including the same observed total. The total-forecast row scores one value per round. All floor rows score five values per round.

| Setup | MAE | RMSE | Bias |
|---|---:|---:|---:|
| A4+D4, five-floor total | 154.83 | 199.61 | -54.11 |
| F1a, observed total | 40.44 | 65.38 | +0.00 |
| F6d, observed total | 16.17 | 22.85 | +0.00 |
| A4+D4+F6d, end to end | 34.85 | 52.61 | -10.82 |

The F6d allocation result conditions on an observed total. The end-to-end result uses the predicted total. See the [independent allocation test](FINAL_TEST.md) for the separate field results.

![Matched floor error aggregates](verified-floor-mae.svg)
