# Model guide

## 1. Arrivals

Gate observations labelled 17:00 cover the interval from 17:00 to 18:00. The day-ahead simulation issues a forecast at local midnight. Observations from the forecast day cannot serve as its inputs.

| Version | Design |
|---|---|
| A0, A1 | Same hour one week earlier and the recent four-week average |
| A2 | Linear baseline with clock, weekday, historical traffic and missingness |
| A3a–c | Ridge regression adding the academic calendar, enrollment and class windows in sequence |
| A3d | Tuned ridge with eight lag weeks, 24 fit months, penalty 100 and a 90-minute post-class window |
| A4 | XGBoost with forward validation and early stopping |

A0 and A1 fall back to A2 when history is unavailable. Separate variants assess sensitivity to enrollment information.

## 2. Departures

For current occupancy $N_t$, arrivals $A_t$ and hourly exit probability $p_t$, the balance equation is

$$N_{t+1} = (1-p_t)N_t + A_t.$$

The model adds arrivals at the end of the interval. A same-hour arrival and exit cannot be distinguished using hourly totals. The extended comparison starts each 168-hour reconstruction at zero and continues across midnight without resetting the count.

| Version | Specification |
|---|---|
| D1 | One probability for all hours |
| D2 | Weekday and weekend probabilities |
| D3a, D3b | Three and six daily intervals |
| D4 | Six intervals crossed with day type, including a shrinkage comparison |
| D5 | Calendar effects on the log odds of departure |
| D6 | A mixture of short and long geometric stays |
| D7 | Weibull survival as a function of elapsed visit time |

The initial arrival experiment also contains a fixed-duration D0 benchmark. The extended models use aggregate observations. Individual visit durations are unobserved. Feeding observed entries into this stage measures reconstruction accuracy. Feeding forecast entries into it measures end-to-end accuracy.

## 3. Five-floor allocation

Floor predictions equal a supplied or predicted total multiplied by five nonnegative shares that sum to one. The two LG1 components are combined, as are the G/F components. LG5 and outdoor observations are excluded. The main historical screen excludes 144 questionable 11:00 rounds in 2026. Unknown floor availability does not imply closure.

| Versions | Allocation rule |
|---|---|
| F1a–b | Fixed shares with equal-round or occupancy weighting |
| F2a–b | Time groups with shrinkage |
| F3a–b | Crowd-size groups, with an optional time split |
| F4a–c | Grouped models with day type or calendar stage, or both |
| F5a–e | Joint softmax regression, progressively adding predictors and interactions |
| F6a–d | Penalized cubic splines with increasingly rich context and interactions |
| F7a–c | Boosted log ratios relative to LG1, converted back to shares |

A confirmed closure removes that floor from allocation. Largest-remainder rounding preserves the rounded building total. Model selection used four chronological validation windows in 2025. Continuous hourly outputs are estimates between sparse observations.

## 4. Running archived variants

Use the model command in [the reproduction guide](REPRODUCIBILITY.md) to name a current or legacy version. Current selectors include:

- A1_calendar, A3d_lagged_population and A3d_opening_reference for the archived A3 alternatives.
- A4 and A4_no_enrollment for the boosted arrival and matched vintage sensitivity.
- D0, D1_previous, D1, D2, D3a, D3b, D4, D4a, D4b, D5, D5g, D6 and D7. D4a removes shrinkage, D4b retains it, and D5g removes the calendar offset while keeping the same logit design.
- A3d+D4 or A4+D4 for a fixed crossed arrival–departure comparison. The selected D parameters are identical for both arrival inputs within an evaluation fold.
- F1a through F7c for true-total or end-to-end allocation. Use a full ID such as A4+D4+F6d to select one upstream total and floor variant.

The early experiment IDs remain accessible with the explicit round stage. For example, the Round 3 observed_academic model fits separate departure probabilities across academic contexts in the earlier data vintage. The historical score named independent in the early scripts is a previously reviewed historical window, not the later manual field test.

An elapsed-time model may add accuracy without identifying individual study durations. D6 and D7 were calibrated on aggregate occupancy and did not improve the main historical reconstruction over the simpler alternatives. F6d uses penalized cubic basis terms; the smoother F6b is retained because the gain from calendar and tensor interactions was small.
