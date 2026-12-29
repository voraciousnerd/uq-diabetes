# E13b: why do the fitted twins of simulated patients 584 and 588 diverge? (findings)

Post-hoc diagnosis, defined in `DEFINITION.md` before it was run. Run on Colab on 2026-12-29 (about 2 minutes). Code: `code/run_e13b_divergence.py`.
Inputs: the saved E13 parameters; the simulated CGM is rebuilt from the saved seed. EKF only. Aggregates only (no patient data). Nothing in E13 is changed.
Daily summaries (`13b_daily.csv`) and the run log are on Drive in `uq-diabetes/E13b_divergence/`.

## Answer in plain words
The twin's CGM "bias" state `b` (a random walk) and its glucose state `G` are only seen through their sum (the sensor reads G + b), so the data cannot tell them apart.
In the diverging fits the filter slowly lets them drift in opposite directions: G climbs to 840-1200 mg/dL and b falls to about -610 mg/dL, so G + b still matches the sensor.
When the model forecasts, it clips the glucose state at 600 mg/dL but not the bias, so the forecast mean becomes 600 - 610 = -10 mg/dL, an impossible value.
The fit part never shows it (0 % impossible forecasts there), so the optimiser cannot see the problem. The drift starts on day 43-45, at the start of the validation part.

## Evidence
| Simulated patient, parameters | Impossible 60-min forecasts: fit / validation / test | Largest abs. bias state b | State at the first impossible forecast (G, b) |
|---|---|---|---|
| 584, true | 0 / 0 / 0 % | 109 | none |
| 584, E01 v3 fit | 0 / 9 / 100 % | 68 784 | 994, -608 (day 45.3) |
| 584, continued fit | 0 / 8 / 100 % | 77 178 | 843, -633 (day 45.4) |
| 588, true | 0 / 0 / 0 % | 187 | none |
| 588, E01 v3 fit | 0 / 0 / 0 % | 107 | none |
| 588, continued fit | 0 / 24 / 100 % | 375 851 | 1206, -611 (day 43.3) |
| 559 (control), all three | 0 / 0 / 0 % | 9-17 | none |

- **A high fitted resting glucose is the trigger.** Putting the TRUE value of only the resting glucose Gb into a diverging fit removes the divergence in all three diverging fits (584 v3, 584 continued, 588 continued; 0 % in validation and test).
  The fitted Gb is 329, 330 and 286 mg/dL against true 286, 286 and 259 (28-43 mg/dL too high). No other single parameter does this in all three:
  the CGM noise R removes it in one (584 v3) and the glucose-action noise qX in one (584 continued; for 584 v3 only in validation, not in test); the others never remove it.
- **Large bias noise is the enabling condition.** The v3 fit of 588 does not diverge (its q_b is about 0), but putting the true q_b (about 12 mg2/dL2 per step) into it makes 24 % of validation and 100 % of test forecasts impossible.
  The twins with true parameters also come close (588: bias up to 187 mg/dL, variance of b up to 2329) without crossing the limit.
- **The same state behaviour exists on real data.** With the E12 EKF parameters, no real patient has an impossible forecast, but the bias state reaches 300 mg/dL (patient 588, q_b = 11.7) and 209 (patient 584), and exceeds 100 mg/dL in 4 of 12 patients (588, 584, 540, 591) (`13b_real_data_states.csv`).
  A sensor bias of this size is not plausible; the state absorbs model misfit. 588 and 584 are the two real patients where it is largest.

## Hypotheses written in advance
- H1 (bias state drifts): **supported**, in the specific form above (opposite drift of G and b).
- H2 (insulin-action parameter or glucose clipping): **partly**. The clipping at 600 is what turns the drift into an impossible forecast; the sensitive parameter is the resting glucose Gb, not p3.
- H3 (zero-clipping of the gut states): **no evidence**. The gut states are in the normal range at the first impossible forecast (Q1, Q2 0-129 g); not tested directly.

## What this suggests (not tested, needs its own definition: see the E18 draft, D65)
1. Bound the bias (a decaying or hard-limited b, at a few tens of mg/dL) and keep the glucose state inside its physical range after each filter update, not only inside the forecast step.
2. Accept a fit only if its validation forecasts contain no impossible values and the bias state stays small; the fit part alone cannot show this.
3. A physiological resting-glucose prior (about 119 mg/dL, as in the published models) addresses the trigger directly; it is already part of the planned arms.

## Limits
Simulated data from the twin's own equations, one replicate per patient, EKF only. Which of the three conditions (high Gb, large q_b, unbounded b) is necessary is not isolated: only one-parameter swaps were run, not all combinations.
Post-hoc and descriptive; no test statistics.
