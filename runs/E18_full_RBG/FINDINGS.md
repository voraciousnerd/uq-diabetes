# E18 arm RBG on all 12 patients (findings)

Run **locally** (AMD Ryzen 7 5700U, 8 workers) 2026-12-30, 48 minutes wall-clock. Code: `code/run_e18_twins.py`, then named `run_e18c.py`, at
`b1f52fd`. Definition: `runs/E18_richer_twins/DEFINITION.md` (D67), frozen before the pilot; marks unchanged.
**All 12 OhioT1DM patients**, extending the 4-patient pilot. **Not blind** — E18 was designed after test results
for earlier experiments had been seen.

## Headline
**RBG is the best twin this project has built, and it misses the accuracy mark by 0.21 %.** It beats the previous
best twin in 10 of 12 patients at every split and horizon, produces no impossible forecasts anywhere, and keeps
physiological parameters. It remains about 9 % behind the deep ensemble. The pilot's apparent pass at 60 min does
not survive the full cohort.

## The mark is relative, and it moved
The frozen accuracy mark is **not a fixed number**: an arm passes if its median validation CRPS at 60 min is at or
below the **midpoint of the E12 continued twin and the deep ensemble**. Both references change with the cohort, so
the threshold does too. The pilot's "11.26 / 19.81" were simply that midpoint on four patients.

| Validation CRPS | EKF-new | DeepEns | midpoint = mark | **EKF-RBG** | verdict |
|---|---|---|---|---|---|
| 30 min | 11.798 | 10.271 | 11.034 | **11.220** | miss by 1.68 % |
| **60 min** (the mark) | 20.974 | 17.956 | **19.465** | **19.505** | **miss by 0.21 %** |

RBG itself *improved* from the pilot (19.58 → 19.505). The midpoint improved faster, because EKF-new improved more
(21.668 → 20.974). **The pilot's pass was substantially an artefact of which four patients it ran on**, which is the
clearest argument in this project so far for running the full cohort before believing a mark.

A 0.040 mg/dL difference on 12 patients should not be read as a meaningful failure any more than the pilot's
0.23 mg/dL margin was a meaningful success. Both lie inside the range where cohort choice dominates.

## Accuracy, median over 12 patients (mg/dL)

| Model | val 30 | val 60 | test 30 | test 60 |
|---|---|---|---|---|
| Deep ensemble | **10.271** | **17.956** | **9.160** | **15.454** |
| LSTM-Gauss | 10.459 | 18.193 | 9.274 | 15.729 |
| **EKF-RBG** | 11.220 | 19.505 | 10.290 | 17.841 |
| EKF-new (E12) | 11.798 | 20.974 | 10.686 | 19.082 |
| EKF-old | 11.819 | 20.944 | 10.806 | 19.343 |

Against the project's previous best twin, the improvement is consistent rather than marginal:

| | better in | median relative change |
|---|---|---|
| val 30 | 10 of 12 | −2.73 % |
| val 60 | 10 of 12 | −6.28 % |
| test 30 | 10 of 12 | −3.07 % |
| test 60 | 10 of 12 | −5.55 % |

The gap to the networks is unchanged by the larger cohort: **about 9 % at 30 min and 8 % at 60 min**.

## Stability: passes
Share of impossible 60-minute forecasts is **0 in fit, validation and test, for all 12 patients**
(`18_RBG_parameters.csv`, columns `bad_fit`, `bad_val`, `bad_test`). No exceptions.

## Parameters
`Gb` lands between **90.5 and 131.9 mg/dL** across all twelve — physiological throughout, and the only arm in E18
for which that is true.

**`R_eff = 1.0 (mg/dL)^2` for every one of the 12 patients.** The fitted CGM noise variance sits on its floor
universally, not just in the pilot. This is Defect 1 of `docs/METHODOLOGY_AUDIT.md` confirmed at full cohort scale,
and it is what E21 measures the cost of. `qG` runs 28.0 to 116.9, a much narrower band than the pilot's 62–1868.

## An unplanned reproducibility check
Patient 559's R-free initial fit returned `obj 7.9997` here. The Colab run returned **7.9997** — identical to four
decimals on a different operating system, a different CPU, and 8 workers instead of 2. This is the same number whose
earlier recurrence exposed the joblib bug (D73 addendum), so it doubles as confirmation that the fix did not perturb
the R-free path.

## Limits
Twelve patients, one data set, not blind. The fitting procedure is ours, not the authors' of any published model.
Body weight is still a placeholder. No significance test is claimed; per-patient direction counts only. The
comparison against EKF-new reuses E12's fits, which were produced under the same unregularised noise specification.
