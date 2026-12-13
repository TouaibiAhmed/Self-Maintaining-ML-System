# Drift threshold calibration

Calibration date: 2026-12-13

## Method

The monitor compares 19 input features with the fixed reference sample. A feature counts as
drifted when its Evidently distance score reaches 0.1. `drift_share` is the fraction of those
19 features that drifted, and the configured threshold raises an alert when
`drift_share >= DRIFT_SHARE_THRESHOLD`.

The first calibration used 500-row windows. Its baseline range was 0.000–0.105 and its
feature-drift range was 0.105–0.105, so the ranges touched and no threshold was justified. The
window was increased to 1,000 rows and each scenario was replayed in its own 1,000-row window.
The minimum accepted sample count was 800.

## Measured runs

All replays sent 1,000 rows with zero failures, and all monitoring runs completed with status
`ok`. Baseline traffic used seeds 11–18; synthetic feature drift used seeds 111–113. The feature
drift scenario increases `MonthlyCharges` by 30% and shifts some longer contracts to
`Month-to-month`; it does not change labels.

| Scenario | Seed | Monitoring run ID | Drifted features | Drift share |
| --- | ---: | --- | --- | ---: |
| Baseline | 11 | `8511f6b4-3583-4687-8d5b-1b9e633f498a` | 0/19 | 0.000 |
| Baseline | 12 | `459ba761-914c-4ae4-bcdf-21d7726091d8` | 0/19 | 0.000 |
| Baseline | 13 | `4b1c2b9e-0ac1-4663-b882-d6bb908f68b7` | 0/19 | 0.000 |
| Baseline | 14 | `6dd79add-f86d-48f5-bf78-4b7a084052c4` | 0/19 | 0.000 |
| Baseline | 15 | `7fb37347-9d34-4fe3-b743-26712f44ef9c` | 0/19 | 0.000 |
| Baseline | 16 | `13ecbeb5-f4d4-4936-b80d-fba0125064dc` | 0/19 | 0.000 |
| Baseline | 17 | `c653d6f4-5476-40a1-9f61-9bfff43ce354` | 0/19 | 0.000 |
| Baseline | 18 | `19e5d983-1fa8-42f4-9708-a3a627839fda` | 0/19 | 0.000 |
| Feature drift | 111 | `0b16eeaf-0deb-4d2d-9a73-4f8b16bd761d` | Contract, MonthlyCharges | 0.105 |
| Feature drift | 112 | `306d168e-1dd5-4c5e-a03a-ad24cb4b5ab2` | Contract, MonthlyCharges | 0.105 |
| Feature drift | 113 | `46fe4248-e2b4-4994-bb7c-5481790e6ed1` | Contract, MonthlyCharges | 0.105 |

## Selected setting

Set `MONITOR_WINDOW_SIZE=1000`, `MONITOR_MIN_ROWS=800`, and
`DRIFT_SHARE_THRESHOLD=0.05`. The threshold is strictly above the largest observed baseline
share (0.000) and below the smallest observed feature-drift share (2/19, approximately 0.105).
Because the monitor alerts on `>=`, this value separates the measured baseline and feature-drift
windows.

## Labeled concept-drift check

After feature-drift calibration, a separate 1,000-row synthetic `concept_drift` replay (seed 211)
was delivered ground-truth labels and monitored. The run (`26059d66-429d-4a2a-813d-7562accd4596`)
had 1,000 labeled rows, F1 0.501, precision 0.508, recall 0.494, and label coverage 1.0. Its
feature drift share was 0.000 and prediction drift score was 0.022. This is expected for this
simulator scenario: features stay unchanged while labels are flipped for part of one segment.
The labeled metrics measure model performance on those labeled rows; this synthetic run is not
evidence about real customer behavior.

## Limitations

This calibration is based on eight baseline and three synthetic feature-drift windows drawn from
the public Telco dataset. It provides a starting threshold, not a production guarantee. Re-run
calibration if the reference data, distance tests, feature set, or monitoring window changes, and
review the threshold against real labeled production data before relying on it operationally.
