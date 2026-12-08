# E12: was the EKF twin held back by the evaluation limit? (D58, 2026-12-03)

**Verdict: hypothesis not supported** under the rule logged before running (median validation CRPS improvement of 2 % or more).

## What was done
The E01 v3 EKF identification (same data, objective, priors, trust region) was restarted from the saved parameters in rounds of up to 2000 evaluations. The saved objective values were reproduced first. All 12 patients stopped by the rule (a round gaining < 0.001): 5 after one round, 7 after two. None reached the 10-round limit.

## Fit objective
It fell by 0.000 to 0.093 per patient (median about 0.004). Largest: 570 (0.093) and 544 (0.069).

## CRPS, median over 12 patients (mg/dL)
| split | horizon | EKF old | EKF new | LSTM-Gauss | Deep ensemble |
|---|---|---|---|---|---|
| validation | 30 min | 11.82 | 11.80 | 10.46 | 10.27 |
| validation | 60 min | 20.94 | 20.97 | 18.19 | 17.96 |
| test | 30 min | 10.81 | 10.69 | 9.27 | 9.16 |
| test | 60 min | 19.34 | 19.08 | 15.73 | 15.45 |

**Decision quantity** (median of per-patient relative improvement, validation): 0.18 % at 30 min (better in 9/12), 0.24 % at 60 min (8/12). Threshold 2 %.

**Test (descriptive):** median relative improvement 0.62 % (30 min), 0.40 % (60 min). The new twin beats the deep ensemble in 0/12 and the LSTM in 0/12 at both horizons. Median per-patient excess CRPS of the new twin over the ensemble: 14.6 % (30 min), 17.4 % (60 min).

95 % coverage (test medians, old to new): all targets 0.960 to 0.960 (30 min), 0.966 to 0.962 (60 min); targets < 70 mg/dL 0.984 to 0.993 (30 min), 1.000 to 1.000 (60 min).

## The median hides individual patients (exploratory)
* 544, 559, 563, 570 and 575 improved by 2.2 to 5.7 % (validation, 30 min) and 2.9 to 7.3 % (60 min). The other seven changed by about 1 % or less, a few slightly for the worse.
* 570 improved most on test: 10.03 to 8.53 (30 min) and 18.96 to 15.36 (60 min), 15 to 19 %. It was still above the deep ensemble (7.90, 13.83).

So the early stop did cost some patients accuracy. It does not explain the typical gap between twin and networks.

## Limits
* Only restarted from the saved parameters: a much better optimum elsewhere is not excluded.
* A round that gains nothing is not a proof of convergence; some stopping rounds (e.g. 575 round 2, 596 round 1) used all 2000 evaluations.
* EKF on OhioT1DM only. The UKF and the twin fits in E05, E09 and E11, which also often hit their limits, were not re-checked.
* Not blind (E01 test results were known). The 0.001 and 2 % thresholds are our choices.
* Other possible handicaps are untested: no time-of-day input, high fitted basal glucose in several patients, model structure. A simulated-data recovery test was run afterwards as E13.

## Consequence
Existing results are kept unchanged. Under D58 nothing is redone.

## Files
`12_fit.csv`, `12_per_patient.csv`, `12_summary_median.csv`, `12_verdict.csv`, `twin/{pid}.json`; logs at git tag `full-history`. Code: `code/run_e12.py`.

