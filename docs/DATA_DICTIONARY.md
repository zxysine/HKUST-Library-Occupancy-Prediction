# Data dictionary

| Item | Meaning and units |
|---|---|
| Gate date and hour | Hong Kong local start of an hourly interval. 17:00 represents 17:00–18:00. |
| Gate entries | Number of entries during the bucket. Missing observations differ from observed zero. |
| Headcount timestamp | Nominal snapshot time. A historical label at 16:00 can represent a patrol between 15:50 and 16:10. |
| 1F, GF, LG1, LG3 and LG4 | People physically present. GF combines its IC and other ground-floor areas. LG1 combines LC and Media. LG5 and outdoor areas are excluded from five-floor totals. |
| Actual total | Sum of eligible five-floor headcounts at a snapshot. |
| Predicted total | Occupancy model output on the scope and forecast issue time of its experiment. |
| Floor share | Conditional allocation fraction; fractions sum to one on a positive total. |
| Opening scope | Historical schedules can be references. An unknown opening state differs from a confirmed cleared floor. |
| Academic features | Teaching, revision, examinations, breaks, public holidays, class-time proxies and enrollment by year. Publish dates for earlier enrollment snapshots are uncertain. |
| Model metrics | MAE, RMSE and signed bias, with a common valid sample count and explicit scope. |

Historical training and comparisons stop on 2026-11-16 HKT. The main five-floor screening excludes the 144 questioned 11:00 snapshots. Only credible measured zeros are retained as zero. Earlier vintage comparisons retain their original scope.

For post-cutoff inference, an authorized Gate vintage file has only bucket_hkt, available_hkt and entries. The available_hkt timestamp is the earliest time this version of the completed bucket could actually be used. A currently exportable record alone does not establish that time.

No source observations, school materials, replayed individual predictions, fitted weights or manual observations are packaged here.
