# HKUST Library Occupancy Prediction

**[Open Library Outlook](https://hkust-library-forecast.benttide9.chatgpt.site)** · [Review the mathematics](docs/MATH.md) · [Run the project](docs/RUNNING.md) · [View the field test](docs/FINAL_TEST.md)

How many people might be in the library when you arrive? This student project estimates occupancy at each hour in Hong Kong time across **1F, G/F, LG1, LG3 and LG4**.

## Planning a visit

Pick a date and hour on [Library Outlook](https://hkust-library-forecast.benttide9.chatgpt.site). Select a bar to compare hours. Floor percentages show where visitors are distributed. They cannot tell you how many seats are free.

- **Reference estimate** averages archived model projections for a similar academic period, hour and day type. The current release contains these estimates only.
- **Midnight forecast** requires a date-specific model run with recent gate data available by 00:00 HKT. The site can display these when supplied.
- Check [official opening hours](https://library.hkust.edu.hk/open-hours) for closures and exam arrangements.

## Reviewing the coursework

| Question | Start here |
|---|---|
| What assumptions connect entries, exits and floors? | [Equations](docs/MATH.md) · [Variables and data](docs/DATA_DICTIONARY.md) |
| Why choose A4 + D4 + F6d? | [Model guide](MODEL_GUIDE.md) · [Iteration log](ITERATION_LOG.md) · [Source](src/history/) |
| How well did it work? | [Historical results](docs/HISTORICAL_RESULTS.md) · [Independent evaluation](docs/FINAL_TEST.md) |
| Can I reproduce it? | [Setup and CLI](docs/RUNNING.md) · [Seven-stage replay](REPRODUCIBILITY.md) · [Sources](docs/REFERENCES.md) |

### Try an example offline

From a downloaded copy, run the following with Python 3.9 or newer. It requires no packages or private inputs.

```sh
python3 examples/outlook.py 2027-02-22 16
```

The bundled reference for 16:00 averages 115 teaching weekdays and gives **1,434 people**. To run the fitted models, follow the [Python 3.13 instructions](docs/RUNNING.md). Raw observations and fitted artifacts stay with the research team.

## What the errors mean

| Evaluation | Rounds | Mean absolute error |
|---|---:|---:|
| Historical · predict the building total | 309 | 154.83 people |
| Historical · split an observed total across floors | 309 | 16.17 people per floor |
| Historical · predict the total and split it across floors | 309 | 34.85 people per floor |
| Independent field test · split an observed total | 27 | 22.51 people per floor |

The 2025 forward validation selected the models. The 2026 historical rows use matched regular-opening observations. Supplying the correct total reduces floor error considerably. The manual test covered 12 dates with no eligible archived midnight forecasts, so it measures allocation only. Website reference averages have no independent accuracy score.

![Building occupancy MAE for sixteen combinations. A4 with D4 had the lowest error at 154.83 people.](docs/comparison.svg)

[Compare the floor models](docs/HISTORICAL_RESULTS.md) · [Browse the website code](website/) · [Update the estimates](backend/README.md)

## Project collaborators

[@zxysine](https://github.com/zxysine) · [@jtianap](https://github.com/jtianap)

Independent student project. Consult HKUST Library for official information.
