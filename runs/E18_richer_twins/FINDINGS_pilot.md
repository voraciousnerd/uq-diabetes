# E18 pilot: findings (interim: S, B, MVP done; H04 and RBG running)

**This is a pilot on 4 real OhioT1DM patients (584, 588, 570, 559; the two with the largest bias state and two controls). Four patients allow direction counts only: no significance claims. "Not blind": the arms were designed after E13b.**
Numbers below were printed on Colab from the saved CSVs/logs; parameter CSVs in this folder were re-written locally and their sha256 matches Colab (S a5d22f6c, B 8fd893ab, MVP 21ec047c). Summary-median tables are quoted from the same Colab printout (sha256 prefixes S e57c6b3e, B c0d26e0b, MVP 412be043). Per-patient CSVs and fitted JSONs are on Drive (`MyDrive/uq-diabetes/E18/`), not in the repo.
Note on the run: the first launch was believed lost when Colab recycled the runtime; in fact S, B and MVP had finished and been copied to Drive before the reset. Only H04 had to be restarted (restarted 2026-12-29 ~12:00 local, copies to Drive every 5 min).
Second reset, 2026-12-29 ~16:22 UTC, during the RBG fit. Nothing was lost: all four RBG parameter files had been copied to Drive two minutes earlier, so patients 559 and 570 were already finished (objectives 7.9973 and 7.4183) and 588 and 584 resumed from their saved state. Recovery was simpler than the first time because the twin modules and fitting scripts are now committed, so a clone of the repository supplied them instead of hand-written cells.
**Provenance detail for RBG:** the fits of 559 and 570, and the initial fits of 588 and 584, were produced by the copy of `run_e18c.py` generated on Colab by text transformation; the resumed rounds and the evaluation use the committed copy. The two were checked before the run and produced identical `check`-stage output, but they were never compared byte for byte.

## What was run
- **S**: current twin (E12 continued) + projection of glucose into [20, 600] and of the bias state into ±40 mg/dL after every filter update.
- **B**: S + prior on resting glucose Gb ~ N(119.13, 7.11) on [70, 180] (from the ReplayBG code, not the paper).
- **MVP**: Kanderian 2009 model implemented from the paper (7 states), sensor lag 10 min, no bias state. Run twice: **v1** with SciPy's default Nelder-Mead simplex, which froze three coordinates, and **v2** after the optimiser fix (D66). Both are reported; v2 is the valid one.
- **H04**: Hovorka 2004 (11 states): still running (v2 only; v1 was stopped once the defect was found).
- **RBG**: ReplayBG (9 states, D67): queued behind H04.

## Results (median over the 4 patients; CRPS in mg/dL, lower is better)
| split | horizon | EKF-old | EKF-new (E12 continued) | S | B | MVP v1 | **MVP v2** | **H04** | LSTM-Gauss | Deep ensemble |
|---|---|---|---|---|---|---|---|---|---|---|
| val | 30 | 12.35 | 12.11 | 11.81 | 11.79 | 13.56 | **11.99** | **12.44** | 10.56 | 10.41 |
| val | 60 | 22.16 | 21.67 | 20.46 | 20.48 | 23.48 | **20.33** | **21.59** | 18.13 | 17.95 |
| test | 30 | 11.15 | 10.97 | 10.76 | 10.77 | 11.80 | **10.15** | **10.09** | 9.13 | 8.96 |
| test | 60 | 19.81 | 19.45 | 18.65 | 18.95 | 19.59 | **17.09** | **17.73** | 15.73 | 15.45 |

Direction counts against EKF-new (patients where the new arm has lower CRPS, out of 4; median relative change):
| arm | val 30 | val 60 | test 30 | test 60 |
|---|---|---|---|---|
| S | 4/4 (-3.6 %) | 4/4 (-7.8 %) | 3/4 (-2.2 %) | 4/4 (-3.7 %) |
| B | 4/4 (-3.4 %) | 4/4 (-7.1 %) | 3/4 (-1.6 %) | 3/4 (-1.8 %) |
| MVP v1 | 1/4 (+12.1 %) | 1/4 (+5.9 %) | 2/4 (+1.0 %) | 3/4 (-3.6 %) |
| **MVP v2** | **4/4 (-1.6 %)** | **4/4 (-6.9 %)** | **4/4 (-4.4 %)** | **4/4 (-9.9 %)** |
| **H04** | **2/4 (+2.8 %)** | **2/4 (-0.2 %)** | **2/4 (-2.1 %)** | **2/4 (-2.7 %)** |

The optimiser fix (D66) changed the Kanderian verdict completely: v1 was worse than the continued twin, v2 is better on
every patient at every horizon on both splits, and at 60 min it is the best twin number in the project so far.

Ridge (E11) was not recomputed for these 4 patients here; the 12-patient comparison with Ridge is in E11/E17.

## Verdicts against the pass marks in DEFINITION.md (validation CRPS decides)
- **Stability (0 impossible forecasts in fit/val/test): passed by S, B and MVP**, on all 4 patients including 584 and 588 (bad shares 0.0 everywhere). Caveat: the E13b failure was in the *simulated* patients 584/588; on the real data the E12 twin also had no impossible forecasts, so this pass shows the repair does no harm, not that it fixes a real-data failure.
- **Accuracy mark (at most the midpoint between EKF-new and the deep ensemble on validation CRPS)**: 30 min midpoint 11.26 — S 11.81, B 11.79, MVP v1 13.56, MVP v2 11.99, H04 12.44; 60 min midpoint 19.81 — S 20.46, B 20.48, MVP v1 23.48, MVP v2 20.33, H04 21.59. **No arm reached the mark.** MVP v2 comes closest at 60 min (20.33 against 19.81) and is the only arm that beats the continued twin on all 4 patients at every horizon, but it still misses, and on test at 60 min it remains about 11 % behind the deep ensemble.
- **H04 is the clearest negative result of the pilot.** The most complex model tried (11 states) is **worse than the original twin on validation at 30 min** (12.44 against 12.11) and essentially tied at 60 min, with only 2 of 4 patients improving at any horizon — a coin flip. It looks good on **test** (10.09 and 17.73, better than EKF-new at both horizons), which is exactly why this project judges pass marks on validation: reporting the test column alone would have made H04 look like a success. Its validation RMSE is far worse than its CRPS suggests (27.91 against EKF-new's 22.79 at 30 min; 44.62 against 40.95 at 60) and its coverage is the lowest of any twin arm (PICP95 0.928 and 0.926), so it makes occasional large validation errors while remaining reasonable on average.

## What the fitted parameters show
- S: resting glucose Gb fitted 180 to 218 mg/dL (no prior in S); bias variance q_b ~0 for 3 of 4 patients: with the bias state bounded, the filter stops using it.
- B: Gb 176 to 180; for 570 and 584 it sits on the upper edge (180) of the prior support, so the data push against the ReplayBG-style prior (mean 119). q_b 0.05 to 0.18 for 588 and 584.
- MVP v1: several parameters look unphysical, so v1's weak result should not be read as "Kanderian's model is bad": p2 fitted 0.05 to 1.5 per minute (published median 0.0102), the meal time constant 1057 min for 584, process noise q_G ~110 for 584 and 588, q_D 1090 for 584, and the sensor noise R at its floor (1.0) for two patients. The column labels in 18_MVP_parameters.csv say "log_" but the values are already exponentiated (and the first "R" column duplicates the last). Cause found: the optimiser defect (D66).
- H04: the same pattern as MVP v2, and if anything stronger. The insulin peak time tmaxI is 30, 227, 43 and 49 min, and 227 min (patient 570) is not physiological against a published ~55. Insulin sensitivity for disposal SID is essentially zero for 570. Process noise on glucose q_G runs 173 to 1868, q_D from 0.00002 to 2544, and **R_eff is at its floor (1.0) for all four patients**, exactly as in MVP v2. Four extra states bought nothing and the parameters are no more identifiable.
- MVP v2: **p2 is now plausible** (0.0044 to 0.0256 per minute against the published 0.0102, within a factor of about 2.5), but the rest is still not identifiable: the meal time constant runs 62, 197, 483 and 2132 min (35 h for patient 559 is not physiological), q_G 86 to 157, q_D from ~0 to 1342, and q_X ~0 for all four. **R_eff is at its floor (1.0) for all four patients.** Read together, a low sensor noise and a very high glucose process noise mean the filter trusts the CGM almost completely and its own model hardly at all. That is consistent with a twin that forecasts by tracking the sensor rather than by physiology, and it is the reason E18b (D68) was defined. The v2 fits predict well but we make no physiological claim from these parameter values.

## What the pilot can and cannot show
Can: the repaired twins are stable on these 4 patients; bounding the bias state costs nothing and gives a small consistent gain in validation; the ReplayBG-style resting-glucose prior does not help here; the Kanderian twin, once fitted properly, beats the continued twin on all 4 patients but still does not reach the deep ensemble.
Cannot: any claim of significance (4 patients), any claim about all 12 patients or AZT1D, any statement about whether the bias state is "cheating", any conclusion about H04 or RBG (pending), and any physiological reading of the fitted parameters.

## Open
H04 and RBG results will be appended when their evals finish. Not done: MI-OMM, AZT1D run of the new twins, 12-patient run (to be proposed to the user, not started), E18b response-size test (defined as D68, not run).
