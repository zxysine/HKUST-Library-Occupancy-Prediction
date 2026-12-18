# From gate entries to five floors

The target is the number of people present on the hour. A bag left at an empty seat contributes zero people. An entry count records visits and can include repeat visits.

```mermaid
flowchart LR
  A[Prior gate counts and calendar] --> B[A4 hourly entries]
  B --> C[D4 occupancy balance]
  C --> D[F6d floor shares]
  D --> E[Five floor counts]
```

## Forecast entries

A4 fits boosted regression trees to historical gate counts, calendar phase, enrollment and class timing. A3d uses ridge regression on the same inputs. The midnight forecast uses information available at issue time. Across 5,974 historical hourly observations, A4 and A3d had MAEs of 42.08 and 53.11 entries respectively.

## Carry occupancy across midnight

For the hour beginning at $t$, let $N_t$ be current occupancy, $A_t$ arrivals and $p_t$ the effective probability that a current visitor leaves. Entries labelled 17:00 cover 17:00–18:00.

$$D_t=p_tN_t, \qquad N_{t+1}=(1-p_t)N_t+A_t.$$

D4 estimates six time bands for weekdays and weekends. The selected model shrinks estimates toward the pooled D3b probability for that band. Parameters are fitted by penalized least squares using actual entries. Each 168-hour reconstruction starts at zero and carries occupancy through midnight. Adding arrivals at the end of each interval leaves same-hour exits unobserved.

## Allocate the total

F6d uses penalized cubic splines and interactions to score each floor. Let $s_f$ denote its score and $O_f$ the availability indicator. A confirmed closure sets $O_f=0$. With at least one available floor,

$$q_f=\frac{O_f\exp(s_f)}{\sum_j O_j\exp(s_j)}, \qquad \hat N_f=Mq_f, \qquad \sum_f q_f=1.$$

Use the observed total for $M$ to isolate allocation error. Use the forecast total for the end-to-end task. Integer rounding distributes remaining people by largest fractional remainder.

## Evaluate on common timestamps

$$\mathrm{MAE}=\frac{1}{n}\sum_i |\hat y_i-y_i|.$$

A building score compares one total per round. A floor score averages five absolute errors per complete round. D4 led the normal-opening validation, while D5 with A4 performed best across all historical hours. F6b scored slightly better than F6d on the small independent sample. We retained the preselected F6d to keep that sample independent.

[Model variants](../MODEL_GUIDE.md) · [Results](HISTORICAL_RESULTS.md) · [Independent test](FINAL_TEST.md)
