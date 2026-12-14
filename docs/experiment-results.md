# Experiment results

> **SYNTHETIC DATA WARNING:** Drift scenarios and delivered labels are synthetic. No real-business improvement is claimed.

Result JSON files read: 0. Only their measured values are reported. Missing values are `not measured`, never estimated.

## Summary

| Measure | Observed result |
| --- | --- |
| Baseline false-alert rate | not measured |
| Bad-candidate rejection rate | not measured |
| Promotion error count | not measured (expected 0) |

Promotion errors are candidates promoted despite a failed required gate; expected count is zero. Missing evidence is not treated as zero.

## Scenario results

| Scenario | Run ID | Drift detection | Labeled performance | Decision | Outcome |
| --- | --- | --- | --- | --- | --- |
| A: Baseline stability | not measured | not measured | not measured | not measured | not measured |
| B: Feature drift only | not measured | not measured | not measured | not measured | not measured |
| C: Concept drift and degradation | not measured | not measured | not measured | not measured | not measured |
| D: Retraining and recovery | not measured | not measured | not measured | not measured | not measured |
| E: Bad-candidate rejection | not measured | not measured | not measured | not measured | not measured |
| F: Failure injection | not measured | not measured | not measured | not measured | not measured |
| G: Operational incident | not measured | not measured | not measured | not measured | not measured |

## Coverage, latency, and retraining failures

| Scenario | Run ID | Label coverage | API p50 | API p95 | Retraining failure rate by reason |
| --- | --- | --- | --- | --- | --- |
| A: Baseline stability | not measured | not measured | not measured | not measured | not measured |
| B: Feature drift only | not measured | not measured | not measured | not measured | not measured |
| C: Concept drift and degradation | not measured | not measured | not measured | not measured | not measured |
| D: Retraining and recovery | not measured | not measured | not measured | not measured | not measured |
| E: Bad-candidate rejection | not measured | not measured | not measured | not measured | not measured |
| F: Failure injection | not measured | not measured | not measured | not measured | not measured |
| G: Operational incident | not measured | not measured | not measured | not measured | not measured |

Failure rates count `FAILED_TRAINING` runs over non-skipped attempts. Reason groups use the recorded injection mode or failure reason; no attempts is `not measured`.

## Timing

| Scenario | Run ID | Time to detect drift | Time to enough labels / metrics | Time to serving recovery |
| --- | --- | --- | --- | --- |
| A: Baseline stability | not measured | not measured | not measured | not measured |
| B: Feature drift only | not measured | not measured | not measured | not measured |
| C: Concept drift and degradation | not measured | not measured | not measured | not measured |
| D: Retraining and recovery | not measured | not measured | not measured | not measured |
| E: Bad-candidate rejection | not measured | not measured | not measured | not measured |
| F: Failure injection | not measured | not measured | not measured | not measured |
| G: Operational incident | not measured | not measured | not measured | not measured |

Time to labeled metrics uses the recorded threshold of sufficient ground-truth labels. Labels are delivered immediately in this simulator; this is not a real-world delay estimate.

## Labeled F1 and sample counts

| Scenario | Run ID | Before-shift F1 | During-shift F1 | After-shift approved candidate F1 |
| --- | --- | --- | --- | --- |
| A: Baseline stability | not measured | not measured | not measured |
| B: Feature drift only | not measured | not measured | not measured |
| C: Concept drift and degradation | not measured | not measured | not measured |
| D: Retraining and recovery | not measured | not measured | not measured |
| E: Bad-candidate rejection | not measured | not measured | not measured |
| F: Failure injection | not measured | not measured | not measured |
| G: Operational incident | not measured | not measured | not measured |

Before/during values use comparable labeled samples. After-shift F1 is the approved candidate's recorded time-aware holdout score, not a new post-promotion sample. If no candidate was approved, after-shift F1 is `not measured`.

## Figures

![Labeled F1 by scenario](figures/f1-by-scenario.png)

![Experiment timings](figures/timings-by-scenario.png)

![Label coverage and API latency](figures/coverage-and-latency.png)

![Safety rates](figures/safety-rates.png)

## Input provenance

| Input file | SHA-256 |
| --- | --- |
| No result JSON files found. | not measured |

Regenerate with `python scripts/make_report.py` from the repository root.
