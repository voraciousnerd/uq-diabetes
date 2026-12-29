# E18 pilot: findings (complete — all five arms run)

**This is a pilot on 4 real OhioT1DM patients (584, 588, 570, 559; the two with the largest bias state and two controls). Four patients allow direction counts only: no significance claims. "Not blind": the arms were designed after E13b.**
Numbers below were printed on Colab from the saved CSVs/logs; parameter CSVs in this folder were re-written locally and their sha256 matches Colab (S a5d22f6c, B 8fd893ab, MVP 21ec047c). Summary-median tables are quoted from the same Colab printout (sha256 prefixes S e57c6b3e, B c0d26e0b, MVP 412be043). Per-patient CSVs and fitted JSONs are on Drive (`MyDrive/uq-diabetes/E18/`), not in the repo.
Note on the run: the first launch was believed lost when Colab recycled the runtime; in fact S, B and MVP had finished and been copied to Drive before the reset. Only H04 had to be restarted (restarted 2026-12-29 ~12:00 local, copies to Drive every 5 min).
Second reset, 2026-12-29 ~16:22 UTC, during the RBG fit. Nothing was lost: all four RBG parameter files had been copied to Drive two minutes earlier, so patients 559 and 570 were already finished (objectives 7.9973 and 7.4183) and 588 and 584 resumed from their saved state. Recovery was simpler than the first time because the twin modules and fitting scripts are now committed, so a clone of the repository supplied them instead of hand-written cells.
**Provenance detail for RBG:** the fits of 559 and 570, and the initial fits of 588 and 584, were produced by the copy of `run_e18c.py` generated on Colab by text transformation; the resumed rounds and the evaluation use the committed copy. The two were checked before the run and produced identical `check`-stage output, but they were never compared byte for byte.

## What was run
- **S**: current twin (E12 continued) + projection of glucose into [20, 600] and of the bias state into ±40 mg/dL after every filter update.
- **B**: S + prior on resting glucose Gb ~ N(119.13, 7.11) on [70, 180] (from the ReplayBG code, not the paper).
- **MVP**: Kanderian 2009 model implemented from the paper (7 states), sensor lag 10 min, no bias state. Run twice: **v1** with SciPy's default Nelder-Mead simplex, which froze three coordinates, and **v2** after the optimiser fix (D66). Both are reported; v2 is the valid one.
- **H04**: Hovorka 2004 (11 states), v2 only; v1 was stopped once the optimiser defect was found.
- **RBG**: ReplayBG (9 states, D67), the last arm to finish.

## Results (median over the 4 patients; CRPS in mg/dL, lower is better)
| split | horizon | EKF-old | EKF-new (E12 continued) | S | B | MVP v1 | MVP v2 | H04 | **RBG** | LSTM-Gauss | Deep ensemble |
|---|---|---|---|---|---|---|---|---|---|---|---|
| val | 30 | 12.35 | 12.11 | 11.81 | 11.79 | 13.56 | 11.99 | 12.44 | **11.47** | 10.56 | 10.41 |
| val | 60 | 22.16 | 21.67 | 20.46 | 20.48 | 23.48 | 20.33 | 21.59 | **19.58** | 18.13 | 17.95 |
| test | 30 | 11.15 | 10.97 | 10.76 | 10.77 | 11.80 | 10.15 | 10.09 | **10.19** | 9.13 | 8.96 |
| test | 60 | 19.81 | 19.45 | 18.65 | 18.95 | 19.59 | 17.09 | 17.73 | **17.49** | 15.73 | 15.45 |

Direction counts against EKF-new (patients where the new arm has lower CRPS, out of 4; median relative change):
| arm | val 30 | val 60 | test 30 | test 60 |
|---|---|---|---|---|
| S | 4/4 (-3.6 %) | 4/4 (-7.8 %) | 3/4 (-2.2 %) | 4/4 (-3.7 %) |
| B | 4/4 (-3.4 %) | 4/4 (-7.1 %) | 3/4 (-1.6 %) | 3/4 (-1.8 %) |
| MVP v1 | 1/4 (+12.1 %) | 1/4 (+5.9 %) | 2/4 (+1.0 %) | 3/4 (-3.6 %) |
| **MVP v2** | **4/4 (-1.6 %)** | **4/4 (-6.9 %)** | **4/4 (-4.4 %)** | **4/4 (-9.9 %)** |
| H04 | 2/4 (+2.8 %) | 2/4 (-0.2 %) | 2/4 (-2.1 %) | 2/4 (-2.7 %) |
| **RBG** | **4/4 (-5.3 %)** | **4/4 (-9.1 %)** | **4/4 (-3.4 %)** | **4/4 (-7.1 %)** |

The optimiser fix (D66) changed the Kanderian verdict completely: v1 was worse than the continued twin, v2 is better on
every patient at every horizon on both splits, and at 60 min it is the best twin number in the project so far.

Ridge (E11) was not recomputed for these 4 patients here; the 12-patient comparison with Ridge is in E11/E17.

## Verdicts against the pass marks in DEFINITION.md (validation CRPS decides)
- **Stability (0 impossible forecasts in fit/val/test): passed by S, B and MVP**, on all 4 patients including 584 and 588 (bad shares 0.0 everywhere). Caveat: the E13b failure was in the *simulated* patients 584/588; on the real data the E12 twin also had no impossible forecasts, so this pass shows the repair does no harm, not that it fixes a real-data failure.
- **Accuracy mark (at most the midpoint between EKF-new and the deep ensemble on validation CRPS)**: 30 min midpoint 11.26 — S 11.81, B 11.79, MVP v1 13.56, MVP v2 11.99, H04 12.44; 60 min midpoint 19.81 — S 20.46, B 20.48, MVP v1 23.48, MVP v2 20.33, H04 21.59. **No arm reached the mark.** MVP v2 comes closest at 60 min (20.33 against 19.81) and is the only arm that beats the continued twin on all 4 patients at every horizon, but it still misses, and on test at 60 min it remains about 11 % behind the deep ensemble.
- **RBG is the first arm to pass an accuracy mark, and the best twin in the project.** At 60 min its validation CRPS is **19.58 against the mark of 19.81 — it passes**. At 30 min it reaches 11.47 against a mark of 11.26, missing by about 2 %. Because D65 requires both horizons, the arm as a whole does not pass, but this is the only time any arm has come under a mark. It also beats the continued twin on **4 of 4 patients at every horizon on both splits** (−5.3 % and −9.1 % on validation), and it is better than Kanderian v2 on every one of the four numbers. Nine states, therefore, do help — but eleven (H04) do not, so this is not a complexity effect.
- **H04 is the clearest negative result of the pilot.** The most complex model tried (11 states) is **worse than the original twin on validation at 30 min** (12.44 against 12.11) and essentially tied at 60 min, with only 2 of 4 patients improving at any horizon — a coin flip. It looks good on **test** (10.09 and 17.73, better than EKF-new at both horizons), which is exactly why this project judges pass marks on validation: reporting the test column alone would have made H04 look like a success. Its validation RMSE is far worse than its CRPS suggests (27.91 against EKF-new's 22.79 at 30 min; 44.62 against 40.95 at 60) and its coverage is the lowest of any twin arm (PICP95 0.928 and 0.926), so it makes occasional large validation errors while remaining reasonable on average.

## What the fitted parameters show
- S: resting glucose Gb fitted 180 to 218 mg/dL (no prior in S); bias variance q_b ~0 for 3 of 4 patients: with the bias state bounded, the filter stops using it.
- B: Gb 176 to 180; for 570 and 584 it sits on the upper edge (180) of the prior support, so the data push against the ReplayBG-style prior (mean 119). q_b 0.05 to 0.18 for 588 and 584.
- MVP v1: several parameters look unphysical, so v1's weak result should not be read as "Kanderian's model is bad": p2 fitted 0.05 to 1.5 per minute (published median 0.0102), the meal time constant 1057 min for 584, process noise q_G ~110 for 584 and 588, q_D 1090 for 584, and the sensor noise R at its floor (1.0) for two patients. The column labels in 18_MVP_parameters.csv say "log_" but the values are already exponentiated (and the first "R" column duplicates the last). Cause found: the optimiser defect (D66).
- **RBG: the first arm whose physiological parameters are believable, which complicates the story.** Resting glucose Gb comes out at **107.3, 128.3, 131.9 and 120.6 mg/dL** — physiological, against 180–218 for arm S and 174–293 for the original twin. SG 0.0199–0.0234 (prior 0.025), p2 0.0040–0.0153 (prior 0.012), kd 0.0177–0.0276 (prior 0.026) and ka2 0.0113–0.0151 (prior 0.014) all sit close to their priors; kabs is low (0.0009–0.0042 against 0.012) and kempt is high for 559 (1.29 against 0.18). So the resting-glucose prior, which bought nothing in arm B, works when it is embedded in a model whose other parameters are also well-priored from published code.
  **But the noise terms behave exactly as in every other arm: q_G runs 61.7–117.6, q_X is 0 for all four, and R_eff is at its floor (1.0) for all four.** Plausible physiology and sensor-tracking therefore coexist here, which means our reading — that the filter leans on the sensor rather than on its equations — is *not* refuted by implausible parameters alone, and equally is not confirmed by plausible ones. **E18b, which measures how much insulin response survives fitting, is now the test that decides it**, and RBG is the arm where it matters most: if the best twin in the project also turns out to have no insulin response worth the name, the reading holds across the board.
- H04: the same pattern as MVP v2, and if anything stronger. The insulin peak time tmaxI is 30, 227, 43 and 49 min, and 227 min (patient 570) is not physiological against a published ~55. Insulin sensitivity for disposal SID is essentially zero for 570. Process noise on glucose q_G runs 173 to 1868, q_D from 0.00002 to 2544, and **R_eff is at its floor (1.0) for all four patients**, exactly as in MVP v2. Four extra states bought nothing and the parameters are no more identifiable.
- MVP v2: **p2 is now plausible** (0.0044 to 0.0256 per minute against the published 0.0102, within a factor of about 2.5), but the rest is still not identifiable: the meal time constant runs 62, 197, 483 and 2132 min (35 h for patient 559 is not physiological), q_G 86 to 157, q_D from ~0 to 1342, and q_X ~0 for all four. **R_eff is at its floor (1.0) for all four patients.** Read together, a low sensor noise and a very high glucose process noise mean the filter trusts the CGM almost completely and its own model hardly at all. That is consistent with a twin that forecasts by tracking the sensor rather than by physiology, and it is the reason E18b (D68) was defined. The v2 fits predict well but we make no physiological claim from these parameter values.

## What the pilot can and cannot show
Can: every arm is stable on these 4 patients, so the numerical fragility of E13b is repairable and repairing it costs nothing; the ReplayBG-style resting-glucose prior does nothing on its own (arm B) but works inside a fully-priored model (RBG); **ReplayBG is the best twin in the project and the only arm to pass an accuracy mark at either horizon**; the Kanderian twin, fitted properly, also beats the continued twin on all 4 patients; and more states do not help by themselves, since the 11-state Hovorka model is the worst of the three published twins while the 9-state ReplayBG is the best.
Cannot: any claim of significance (4 patients), any claim about all 12 patients or AZT1D, any statement about whether the bias state is "cheating", and — for every arm except RBG — any physiological reading of the fitted parameters.

## Open
All five arms are finished. Not done: MI-OMM, AZT1D run of the new twins, the 12-patient run (to be proposed to the user, not started), and **E18b, the response-size test (D68), which is now the experiment that decides whether these twins forecast by physiology or by tracking the sensor**.
