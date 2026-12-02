# Findings — E10_difficult_conditions (damaged test inputs; decisions D54–D55)

*Written 2026-12-02 (PROVISIONAL until reviewed). 12 patients, E01 test origins, targets unchanged, no retraining or refitting. EKF = E01 v3 parameters; networks = E03 saved weights; each model compared with ITS OWN clean-input results. From `10_*.csv`.*

**Rule change:** the pre-set check "saved weights reproduce E01 within 0.15 mg/dL" failed (single LSTM and Transformer up to 0.39; ensemble 0.04; EKF and persistence exact). The user approved continuing with own-clean baselines, before any damaged condition was run (D54 update 2).

## 1. Primary tests: relative increase of CRPS, EKF vs deep ensemble
| condition | horizon | EKF | ensemble | EKF degrades less in | p (Holm) |
|---|---|---|---|---|---|
| all meals unlogged | 30 | +2.4 % | +4.0 % | 8/12 | 0.13 |
| all meals unlogged | 60 | +3.2 % | +5.4 % | 8/12 | 0.13 |
| noise SD 10 | 30 | +58 % | +47 % | 3/12 | 0.11 |
| noise SD 10 | 60 | +30 % | +21 % | 5/12 | 0.35 |
| bias −20 | 30 | +51 % | +61 % | 9/12 | **0.041** |
| bias −20 | 60 | +17 % | +17 % | 3/12 | 0.35 |

Only one of six is significant after correction: at 30 min the twin degrades less than the ensemble under a −20 mg/dL bias. Its **absolute** CRPS there is still worse (16.5 vs 15.1), because it starts worse.

## 2. Exploratory readings (no correction)
* **Unlogged meals matter little on average** (+2–5 % CRPS with every meal removed), consistent with E02: meals fall in a small share of windows. A post-meal subset was not analysed.
* **Sensor errors matter far more than missing meal logs.** A 20 mg/dL bias raises 30-min CRPS by 32–74 %.
* **Noise hurts the twin's uncertainty most:** its 30-min 95 % coverage falls from 0.96 to 0.77 (ensemble 0.91, Transformer 0.93). Likely reason (not tested): its measurement-noise variance sits at the floor of about 1 (D35), so it trusts every reading.
* **Positive bias hurts the networks' coverage most:** at 30 min their coverage falls to 0.79, the twin stays at 0.95, and there the twin also has the lower absolute CRPS (14.4 vs 15.4).
* **Persistence** is unaffected by meal removal (a sanity check) and degrades least under noise.
* Drift of up to 20 mg/dL per day has a modest effect (≤ 19 % at 30 min, ≤ 6 % at 60 min).

## 3. Reading
No model family is more robust overall: the twin is more affected by noise, the networks by a positive bias. This does not support a general claim that physiology gives robustness.

## 4. Limitations
Simple simulated faults, not a validated sensor-error model; the AR(1) coefficient 0.7 is recalled from Breton & Kovatchev (2008) and not re-checked; faults start abruptly at the beginning of the test period; no recalibration or retraining on damaged data (so this is not what an adapted system could do); network weights are not exactly those of E01.
