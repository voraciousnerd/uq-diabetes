# E22: significance tests and confidence intervals for E18 (12 patients) and E21 (definition, frozen before any test was run)

Written 2026-12-30. No test in this experiment had been computed when this file was frozen. Decision D75.

## Why this exists
Twelve of the project's runs carry patient-level bootstrap CIs and paired Wilcoxon tests (D22, D45). **E18's full 12-patient run and E21 carry
none.** The 12-patient comparison is the project's headline result and its only statement so far is a count of per-patient wins with no interval
and no p-value. E22 supplies the missing statistics for E18 and states plainly what cannot be supplied for E21.

## Honesty about when the family was chosen
E18's frozen definition declared a **pass mark** (midpoint of EKF-new and the deep ensemble on validation CRPS at 60 min) but it declared **no
significance-test family**, because the pilot was four patients and the definition said "with four patients no significance test is claimed".
The two comparisons below follow directly from E18's stated Questions 1 and 2 and from the arms it fitted, so they are not selected from a
larger menu. But the per-patient win counts were already seen before this file was written. **These are therefore post hoc tests of
pre-specified comparisons, not pre-registered tests, and must be described that way wherever they appear.** Freezing the family here is what
stops a second family being tried if the first is unwelcome; it does not convert the result into a pre-registered one.

## Primary family: E18, 12 patients, VALIDATION CRPS
E18's definition decides on validation CRPS and reports test "afterwards". That ordering is kept, so the primary family is validation only.

| # | comparison | horizon | question |
|---|---|---|---|
| 1 | EKF-RBG vs EKF-new | 30 min | does the ReplayBG physiology beat the previous twin? (E18 Q1) |
| 2 | EKF-RBG vs EKF-new | 60 min | as above |
| 3 | EKF-RBG vs DeepEnsemble | 30 min | does the best twin close the gap to the best network? (E18 Q2) |
| 4 | EKF-RBG vs DeepEnsemble | 60 min | as above |

Four tests. Two-sided paired Wilcoxon signed-rank over the 12 patients (`uqgluc.evaluate.paired_wilcoxon`, Demsar 2006), Holm correction over
these four and these four only (Holm 1979), exactly as E11 and E14 do it. Patient-level bootstrap CI of the paired difference, B = 10000,
seed 0 (`uqgluc.evaluate.bootstrap_mean_ci`, D22). Significance threshold 0.05 on the Holm-adjusted p.

**Secondary family: the same four comparisons on the TEST split**, Holm-corrected within their own block and reported as secondary, in keeping
with E18's "test reported afterwards". Any other split, model pair, metric or subgroup is exploratory and gets no p-value.

## E21: no significance test, and why no amount of care would fix it
E21 fitted four patients, and its own definition already said "with four patients no significance test is claimed; per-patient direction counts
only". That was correct, and E22 does not overturn it. Checked before freezing this file: with n = 4 the **smallest two-sided Wilcoxon p that can
occur at all** is 0.125, reached only when all four patients move the same way; Holm over four tests makes it 0.50. For E21's insulin-response
analysis, which has three patients after the pre-registered 10-moment exclusion, the floor is 0.25. No test on these samples can return a
significant result regardless of effect size, so reporting one would be theatre.

E21 therefore gets, as description only: the paired per-patient difference (R fixed at 225 minus R free) on the four shared patients, a
patient-level bootstrap CI of that difference, and the direction count. **No p-value is computed for E21.** The pre-registered 5 % materiality
threshold stays the decision rule for E21, as frozen.

## Pass marks
None. E22 computes statistics for results that already exist and introduces no new model, fit or data. The only thing that could "fail" is the
primary family itself, and either outcome is reported: if Holm-adjusted p exceeds 0.05 for the EKF-new comparison, the claim that the ReplayBG
physiology helps is withdrawn to "consistent in direction, not established".

## Inputs (no refitting)
* `runs/E18_full_RBG/18_RBG_per_patient.csv` - EKF-RBG, 12 patients, R free.
* `runs/E12_twin_convergence/12_per_patient.csv` - EKF-old, EKF-new, LSTM-Gauss, DeepEnsemble on the same patients, splits and origins.
* `runs/E21_sensor_noise_prior/18_RBG_per_patient.csv` - EKF-RBG, 4 patients, R fixed at 225.

Paired on (pid, split, horizon_min). Origins are identical by construction (D22, same `D.origins` call), which is what makes the pairing valid.

## Limits
Not blind: E01-E21 were seen. Twelve patients is a small sample and the Wilcoxon floor of 0.000488 is near the resolution of the test. A
significant result here means the ordering is consistent across these twelve people, not that it holds in the population. The tests say nothing
about the 0.21 % pass-mark miss, which D74 already records as deciding nothing.
