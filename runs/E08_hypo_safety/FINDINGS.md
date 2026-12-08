# Findings — E08_hypo_safety (alarms, selective prediction, situations; decisions D40–D47)

*Written 2026-12-02 from `08_*.csv`. Post-hoc on the E01 predictions, no retraining. 12 patients; targets 57 (30 min) / 58 (60 min) scorable test episodes < 70 mg/dL. Not blind: E01 test AUROC, Brier and sensitivity at p ≥ 0.5 had been seen. Definitions were logged before the run. Everything below that is not one of the 6 primary tests is exploratory and not corrected for multiple comparisons.*

## 0. Main message
For **raising an alarm before an episode**, none of the forecasters is clearly better than a simple threshold on the **current CGM value** at the same false-alarm burden, as the alarm was defined here (any warning time counts). For **flagging unreliable forecasts**, the deep-learning predictive SD is useful and the twin SD is not better than the recent rate of change.

**Update from E08b (§7, exploratory):** once only warnings at least 15 min ahead count, the deep-learning forecasters detect more episodes than the current-CGM rule. Read §0 together with §7.

## 1. Primary tests (budget 1 false alarm/day on validation, lockout 30 min)
| horizon | comparison | sensitivity A vs B | difference [95 % CI] | test FA/day A vs B | p (sign-flip) | p (Holm) |
|---|---|---|---|---|---|---|
| 30 | ensemble vs UKF (probability) | 0.947 vs 0.807 | +0.14 [0.05, 0.24] | 1.16 vs 0.83 | 0.062 | 0.31 |
| 30 | ensemble: probability vs mean | 0.947 vs 0.772 | +0.18 [0.11, 0.25] | 1.16 vs 1.21 | 0.016 | 0.094 |
| 30 | UKF: probability vs mean | 0.807 vs 0.825 | −0.02 [−0.06, 0.00] | 0.83 vs 0.92 | 1.0 | 1.0 |
| 60 | ensemble vs UKF (probability) | 0.621 vs 0.345 | +0.28 [0.02, 0.45] | 1.09 vs 0.48 | 0.089 | 0.36 |
| 60 | ensemble: probability vs mean | 0.621 vs 0.569 | +0.05 [−0.03, 0.14] | 1.09 vs 1.37 | 0.50 | 1.0 |
| 60 | UKF: probability vs mean | 0.345 vs 0.362 | −0.02 [−0.05, 0.00] | 0.48 vs 0.55 | 1.0 | 1.0 |

* **No primary difference is significant after Holm correction.** With about 57 episodes concentrated in few patients, only large differences could be detected; this is not evidence of equality.
* **Validation thresholds did not transfer equally:** all were chosen at ≤ 1 false alarm/day, but realised test rates range from 0.48 to 1.37. The ensemble-vs-UKF gaps are therefore confounded with the false-alarm rate. At a matched *test* rate (exploratory, read from the operating curves) the gap largely disappears: at 1 FA/day, 30 min: ensemble 0.81 vs UKF 0.84; 60 min: 0.60 vs 0.59; at 0.5 FA/day: 0.60 vs 0.47 and 0.40 vs 0.35.

## 2. Alarms against the current-CGM baseline
| budget 1 FA/day | 30 min: sens / FA/day / median warning | 60 min: sens / FA/day / median warning |
|---|---|---|
| current CGM < 76 mg/dL | 0.91 / 1.10 / 10 min | 0.91 / 0.99 / 10 min |
| Transformer-MDN (prob) | 0.91 / 0.94 / 15 min | 0.86 / 1.14 / 30 min |
| deep ensemble (prob) | 0.95 / 1.16 / 15 min | 0.62 / 1.09 / 35 min |
| EKF (prob) | 0.81 / 0.85 / 10 min | 0.28 / 0.44 / 12.5 min |
| UKF (prob) | 0.81 / 0.83 / 10 min | 0.35 / 0.48 / 20 min |

* The persistence model gives exactly the same alarms as the current-CGM rule.
* The models warn **earlier** (at 60 min, median 30–35 min for the DL models vs 10 min) but at 60 min detect **fewer** episodes. D42 counts any warning inside the window, however short, so it rewards late alarms; a clinically more useful comparison would require a minimum warning time. That analysis was **not** pre-defined; it was run afterwards as E08b (§7).
* The alarm score uses the forecast at exactly t+H (D43). An episode "somewhere within 60 min" is a different quantity from "low at t+60"; this probably handicaps all forecasters at 60 min (interpretation, not tested).
* Fixed p ≥ 0.5 is far too conservative (sensitivity 0.14–0.54). p ≥ 0.2 gives sensitivity ≥ 0.86 at about 1–3 FA/day for the forecasters other than persistence.
* Lockout 0 or 60 min changes the numbers but not the picture (`08_alarms.csv`).
* **< 54 mg/dL (11 scorable episodes, descriptive only):** current CGM detects 11/11 at both horizons; at 60 min models detect 5–9.

## 3. Selective prediction (D46)
Share of RMSE remaining after discarding the 20 % most uncertain forecasts (within patient), and AUSE (lower is better):

| | 30 min: rel. RMSE / AUSE: model SD vs rate of change | 60 min |
|---|---|---|
| DL models | 0.84–0.86 / 0.16–0.17 vs 0.19; SD better in 11–12 of 12 patients | 0.89 / 0.16–0.17 vs 0.19; 11–12 of 12 |
| EKF / UKF | 0.90 / 0.20 vs 0.18; SD better in only 2–3 | 0.90–0.91 / 0.17–0.18 vs 0.18; 6–8 of 12 |

The DL uncertainty carries information beyond "glucose is changing fast" (Wilcoxon p ≤ 0.005 per model, uncorrected). The twin uncertainty does not show this. All models remain far from the oracle ordering.

## 4. Situations known at forecast time (D47), 95 % coverage
| situation (30 / 60 min) | DL range | EKF, UKF | persistence |
|---|---|---|---|
| all | 0.94–0.96 / 0.94–0.95 | 0.96 / 0.96 | 0.95 / 0.95 |
| after a meal | 0.93–0.95 / 0.93–0.94 | 0.93–0.94 / 0.94–0.95 | 0.92 / 0.92 |
| overnight | 0.96–0.97 / 0.95–0.96 | 0.98 / 0.99 | 0.99 / 0.99 |
| current CGM < 70 (n = 755) | 0.96–0.97 / 0.96–0.97 | 0.91 / 0.91 | 0.95 / 0.93 |
| falling fast (n = 470) | 0.84–0.93 / 0.88–0.95 | 0.75–0.76 / 0.80 | 0.69 / 0.80 |

* When glucose is **falling fast**, the twins under-cover clearly (patient-bootstrap CIs exclude 0.95); the deep ensemble, MC-dropout and LSTM are closer to nominal, the Transformer-MDN and BNN in between. This points against "the twin is safer".
* Overnight the twins are over-wide (coverage 0.98–0.99).
* The falling-fast cut-off (−2 mg/dL/min) is not yet verified against its source (D47).

## 5. Limitations
Few episodes, concentrated in patients 591, 540, 575, 596; thresholds chosen on validation data already used for early stopping; primary models picked with E01 test results in view; episodes without an eligible forecast are excluded (12 of 69 at 30 min); an alarm followed by a short dip (< 15 min) below 70 counts as false; alarms cannot account for treatment taken after the warning.

## 6. Bug found and fixed during the run
The first version of the exploratory operating curves kept only every 10th threshold, far too coarse for integer-valued scores (current CGM and persistence). Fixed and the whole script re-run; the alarm tables and primary tests are numerically identical (only the label `mean<70` → `mean<54` on the < 54 rows differs).

## 7. E08b: minimum warning time (D48; exploratory, defined AFTER seeing §1–§4)
From `08b_alarms.csv`, `08b_vs_current.csv`, `08b_operating_curves.csv`. An episode counts only if the alarm came at least W minutes before onset; thresholds re-chosen on validation. W = 0 reproduces E08 exactly (68 rows checked). Scorable test episodes: 55–58. No significance claims; many comparisons.

Episode sensitivity at the 1 false alarm/day validation budget (probability rule); test FA/day in brackets:

| H / W (min) | current CGM | Transformer | MC-dropout | ensemble | LSTM | BNN | EKF | UKF |
|---|---|---|---|---|---|---|---|---|
| 30 / 15 | 0.25 (1.24) | 0.50 (0.98) | 0.43 (0.92) | 0.48 (1.09) | 0.46 (0.88) | 0.34 (0.76) | 0.27 (0.78) | 0.25 (0.86) |
| 60 / 15 | 0.40 (1.13) | 0.70 (1.09) | 0.65 (1.23) | 0.51 (1.09) | 0.54 (1.04) | 0.53 (1.06) | 0.14 (0.44) | 0.26 (0.48) |
| 60 / 30 | 0.24 (1.13) | 0.53 (1.10) | 0.45 (1.23) | 0.38 (1.09) | 0.33 (0.99) | 0.38 (1.06) | 0.07 (0.42) | 0.15 (0.48) |

* **The E08 alarm result depends on the warning-time definition.** With W ≥ 15 min the DL models are above the current-CGM rule. Patient-bootstrap CIs of the difference exclude 0 for: Transformer-MDN and MC-dropout in all three settings; ensemble and LSTM at 30/15 and 60/30; BNN at 60/30.
* **The twins' low values at H = 60 are mostly a threshold-transfer effect** (their test FA rate is less than half of the others'). At a matched test rate of 1 FA/day (operating curves): 30/15 EKF 0.43, UKF 0.38, ensemble 0.43, Transformer 0.55, current CGM 0.25; 60/15: 0.49, 0.37, 0.49, 0.68, 0.37; 60/30: 0.27, 0.24, 0.36, 0.51, 0.22. So the EKF is comparable with most DL models, the UKF is similar or lower, and the Transformer-MDN is highest.
* **The absolute level is modest:** at 1 FA/day and ≥ 15 min warning, only about half of the episodes (30 min) and at best about 70 % (60 min, Transformer-MDN) are caught.
* At 2 FA/day and W = 15 the differences from current CGM are small (current 0.64–0.70, models 0.64–0.82); at W = 30 current CGM falls to 0.33 and models reach 0.53–0.71.
* Limitation: this definition was introduced because of what E08 showed and favours earlier warners by construction; a confirmation on other data would be needed.

