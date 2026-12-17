# Frozen candidate and independent field test

The known-total allocation test ran on 16 December 2026. The independent set contained 27 five-floor rounds across 12 dates. Four previously reviewed rounds were kept separate. Times were nominal.

| Allocation given the observed total | MAE per floor (people) |
|---|---:|
| F6d (frozen primary) | 22.51 |
| F6b | 22.07 |
| F1a | 44.00 |

No model was reselected. No forecasts with verifiable midnight inputs were available for these rounds. Building-total and end-to-end errors remain unscored. These results do not validate the website reference averages.

## Freeze the comparison

The [frozen configuration](../configs/final_test.toml) fixes A4+D4+F6d as primary. The controls keep the F6b and F1a allocation alternatives, the A4+D5 and A3d+D3b upstream comparisons, and A3d+D1+F1a as a simple full-chain reference. Freeze binds the verified code commit and dependent artifacts by SHA-256. Keep that manifest with the local replay, never in the repository.

    python scripts/freeze.py --run-dir .local/history --out .local/frozen.json

Historical A4 fits end before July 2025, the final departure fit ends after 16 November 2026 and F fits end before January 2026. Changing those fits or the candidate list after seeing any field results would change the protocol.

## Set up predictions independently

Use predeclared clock-hour appointments and separately verifiable historical Gate publication vintages. The 00:00 HKT issue rule admits only completed buckets actually available by midnight. The archived retrieval note places the initial snapshot at 02:31 HKT on 17 November 2026, so the preceding midnight forecast cannot use it. One recent Gate anchor is required within 24 hours of issuance to avoid applying a stale November snapshot to later dates. The original A2 missing-history policy can fill the remaining gaps. The A4 booster, archived A3d coefficients and fixed departure and floor parameters stay frozen. Produce and preserve the predictions before examining manual values.

The appointments schema is target_hkt and scope only. Scope is five, or lg1_only_confirmed where the other floors are confirmed cleared. The Gate vintage schema is bucket_hkt, available_hkt and entries. The current dashboard shows hourly record presence during the later collection window, but historical exports lack release timestamps. Obtain that vintage evidence or verifiable saved forecasts before evaluating the end-to-end field task. If unavailable, report the holdout scope as conditional allocation only and do not back-fill it with actual totals.

## Adjudicate rounds after approval

Pool the planned 14 validation and 17 test rounds only if they were unused for model choice and tuning. Trials and re-collections are not primary. Mark any round previously seen in a counting-definition diagnosis as prior_diagnostic, including cases with an incomplete floor count. That subset is supplemental. Other 16:00 rounds use the ordinary rules. The final n is determined from the authorized records.

Supply a local standardized CSV with one row per round. Columns are round_id, nominal_hkt, actual_start_hkt, actual_end_hkt, source_group (validation/test/trial), status, scope, prior_diagnostic (true/false), 1F, GF, LG1, LG3 and LG4. Preserve the original for audit. The nominal hour is used for matching. Explicit clocks that place the midpoint over 30 minutes away are excluded, as are invalid clock order, duplicates, incomplete/ambiguous rounds, and unknown floor scope. Nominal-only rounds receive a separate flag; a logged-clock sensitivity excludes them. Blank counts are not zero except for floors independently confirmed cleared in the LG1-only scenario. Verify the schedule separately at closing times. Keep absent upstream predictions as missing, and publish matching denominators.

Score three tasks separately: five-floor total, floor allocation conditional on true total, and end-to-end floor prediction. Report per-floor and mean-over-floors MAE, RMSE, signed bias, sample counts, distinct dates and small-sample flags. Normal five-floor and confirmed LG1-only rounds are separate scopes. Use the matched-all-candidates rows when comparing models fairly. Keep the pointwise outputs and timestamps local. Preserve one independent result without tuning from it.

## Synthetic launch

    python scripts/final_test.py --synthetic

The actual evaluation executable rejects any observation path before opening it unless explicit authorization is present. There is no manual evaluation target in the replay or CI.
