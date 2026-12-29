# E18: repaired and richer physiological twins (definition, version 2, pilot stage frozen before any pilot result)

Version 1 (draft, 2026-12-29 early) listed the ladder only. Version 2 below was written the same night, **before any pilot fit had finished**:
the S/B pilot was started first (the bound B_MAX = 40 mg/dL is in `code/uqgluc/twin_s.py` before the first S result existed), the two new models were
implemented and checked for plausibility (steady state, meal and bolus response) but not fitted when this was written. Decisions D65. Not blind: E01-E17 were seen.
A **pilot** on four patients (584, 588 = the two with the largest bias states, 570 and 559 = controls) comes first; the full 12 follow only if the pilot is informative.

## Questions
1. Is the current twin's weakness numerical (instability, implausible resting glucose) or structural (missing physiology, model family)?
2. How much of the CRPS gap to the deep ensemble (60 min, test: twin 19.3, ensemble 16.1; Ridge 18.0 for reference) does each change close?

## Protocol (as E01, unchanged)
Same people, splits, forecast origins (complete 3-h window, `D.origins(p, split, 36)`), metrics; extended Kalman filter; fit on the fit split only; MAP identification with
the E01 budget (adaptive Nelder-Mead) followed by the E12 continuation (rounds of 2000 evaluations until the objective gains less than 1e-3; at most 4 rounds for S and B, 3 for
H04 and MVP in the pilot). Comparison table: E12 (`runs/E12_twin_convergence/12_per_patient.csv`: EKF old = E01 fit, EKF new = continued, LSTM-Gauss, DeepEnsemble).

## Arms
| Arm | Model | Source and verification | Prior and start |
|---|---|---|---|
| A | current twin (Bergman minimal model with Hovorka insulin and gut chains, bias state) | E01-E12 | v3 priors (median Gb 202) |
| S | A + stability repair: after every measurement update the glucose state is projected into 20-600 mg/dL and the bias state into +/-40 mg/dL | own design from E13b; **40 mg/dL is our choice** (CGM error is about 10-15 % of the reading) | as A |
| B | S + resting glucose Gb ~ N(119.13, 7.11), support 70-180 mg/dL, exact Bayesian weight | ReplayBG code `definePriorPDF.m` (verified); Dalla Man 2014 gives about 120 (read) | other priors as A |
| MVP | Medtronic Virtual Patient: insulin PK (2 compartments), insulin effect, Bergman-type glucose, 2-compartment meal chain, sensor lag | **Kanderian et al. 2009, eq. (1)-(5), (10), Table 1 (primary paper read)** | free: S_I, GEZI, EGP, p2, tau_m; fixed to the Table 1 medians: tau1 64, tau2 46.5 min, C_I 1295 ml/min, V_G 201.5 dl; log-normal priors at the Table 1 medians, widths ours (0.7, 1.0, 0.4, 0.25, 0.35) |
| H04 | Hovorka 2004: two glucose compartments, three insulin actions (transport, disposal, EGP), 2-compartment insulin PK, gut chain, renal clearance, F01 non-insulin flux | **Hovorka et al. 2004, eq. (1)-(7), Tables 1-2 (primary paper read)** | free: SIT, SID, SIE, EGP0, F01, tmaxI; constants of Table 1; log-normal priors at the Table 2 means, widths ours (0.7, 0.7, 0.7, 0.3, 0.3, 0.2) |

Additions that are ours and apply to MVP and H04: sensor reads interstitial glucose through a first-order lag of 10 min (Kanderian eq. 10, also used for H04); no bias state;
states kept in physical ranges; EGP floored at 0; body weight assumed 70 kg for H04 (OhioT1DM weights are a placeholder, 99 for everyone); the model starts at an approximate equilibrium with the first
day's insulin; **the starting point (not the prior) has its insulin sensitivities scaled by one common factor so that the steady state with the patient's mean insulin equals the patient's median glucose**,
because with the unscaled published values and typical OhioT1DM doses H04 collapses to the glucose floor (equilibrium check). Priors enter with exact Bayesian weight (divided by the number of observations).
Process noise terms (glucose, insulin action, gut) and the sensor noise R are fitted without prior, as in E01.

## Pass marks (decided on VALIDATION CRPS; test reported afterwards)
- **Stability:** share of impossible 60-minute forecasts (below 0, above 700 mg/dL or not finite) equals 0 in fit, validation and test, for every fitted patient. Reported per arm, no exceptions.
- **Accuracy:** an arm "closes at least half the gap" if its median validation CRPS at 60 min is at or below the midpoint of the E12 continued twin and the deep ensemble in the same four patients. Reported with Ridge as a second reference.
- All other comparisons exploratory. With four patients no significance test is claimed; per-patient direction counts only.

## Not yet in the first run
ReplayBG-style 9-state model (main paper and code read, supplement not yet read), MI-OMM (equations read, parameter tables not yet read), time-varying insulin sensitivity (random-walk state, as in the
extended MVP of Reenberg et al., a secondary source), AZT1D at 0 and 3 days, the E16 direction check. Each needs its own definition after the pilot.

## Limits known in advance
Same fitting procedure for all arms, which is not the authors' for any of the published models. Body weight is a placeholder. One data set at this stage, four patients. The priors' widths and B_MAX are our choices.
Priors for MVP are our summary of a ten-subject table fitted with measured plasma insulin; with CGM and pump data alone several parameters may not be identifiable (Kanderian et al. needed plasma insulin for the PK parameters).


## Addendum 2026-12-30 (D66, D67)
- D66: explicit Nelder-Mead simplex for the Kanderian and Hovorka arms (v2); v1 results kept as record.
- D67: arm RBG (ReplayBG model) added on the same 4 pilot patients and the same pass marks; see docs/DECISIONS.md D67 for equations, sources, deviations and the plausibility check.
