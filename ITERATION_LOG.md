# Iteration log

The stages below are reconstructed source archives of prior experiments. Git commits record the later packaging work, not when the original analyses occurred.

| Stage | Change | Contribution and caveats |
|---|---|---|
| Round 1 | Established same-hour baselines and simple retention | Replayed the original opening and historical scope. |
| Round 2 | Compared time-of-day and ridge settings for midnight-issue forecasts | Replayed the complete 15-configuration sweep and rolling comparisons. |
| Round 3 | Added calendar and grouped departure settings | Replayed historical variants using the same date rules from local inputs. |
| A3d | Ridge with matched hour, calendar, class and enrollment features | Replayed the chosen alpha, weekly history, fitting window and feature variants. Enrollment timing remains uncertain. |
| D1–D3b | Refitted constant, weekday/weekend and time-band departure models | Replayed both five-floor screening regimes and hourly sensitivity. |
| A4 / D4–D7 | Replaced ridge with boosted trees and compared richer departure structures | A4+D4 led the normal-opening validation. A4+D5 led the broader historical aggregate. |
| F1–F7 | Compared 21 allocation methods using rolling 2025 validation | F6d was selected before the 2026 backtest. The portfolio retains F6b and F1a. |
| Reproduction release | Mapped the original file layout to an isolated runner and verified published comparisons | The verified aggregate tables do not expose input records. |
| Field test preparation | Defined frozen candidates, a midnight-only forecast interface and a separate opt-in scorer | Synthetic checks passed. [Known-total evaluation](docs/FINAL_TEST.md) covered 27 independent rounds. End-to-end scoring awaits eligible forecasts. |
