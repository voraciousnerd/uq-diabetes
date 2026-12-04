# E15: point-forecast LSTM against the Gaussian LSTM (findings)

Run on Colab (GPU) on 2026-12-04, about 4 minutes. Definition: `DEFINITION.md`, written before the run.
**Provisional** (awaiting review) and **not blind**. Code: `code/run_e15.py`.

**Change during the run:** the first attempt stopped at its own check, before any training, because the script ordered
the patients differently from E01. It was changed to E01's order. No result had been produced.

## Answer
**Asking the LSTM for uncertainty did not cost accuracy. It helped slightly.**

## Primary tests (mean per-patient RMSE, mg/dL; Holm over 4)
| Comparison | Horizon | Point | Gauss | Point is worse by | Point better in | Holm p |
|---|---|---|---|---|---|---|
| Single network (5-seed average) | 30 | 18.90 | 18.66 | 1.3 % | 2 of 12 | 0.020 |
| Single network | 60 | 31.22 | 30.89 | 1.1 % | 4 of 12 | 0.15 |
| 5-network ensemble | 30 | 18.62 | 18.42 | 1.1 % | 2 of 12 | 0.048 |
| 5-network ensemble | 60 | 30.82 | 30.54 | 0.9 % | 4 of 12 | 0.15 |

By the rule set beforehand (difference under 1 %), only the 60-min ensembles are "about as accurate".
The differences are small: 0.2-0.35 mg/dL, similar in size to the spread between seeds (SD 0.06-0.28 pooled).

## Uncertainty (exploratory; pooled, native, mean over seeds)
| | CRPS 30 | CRPS 60 | 95 % width 30 | 95 % width 60 | coverage 30 / 60 |
|---|---|---|---|---|---|
| Gauss (learned spread) | 9.57 | 16.31 | 69.7 | 115.7 | 0.946 / 0.945 |
| Point (constant spread) | 10.22 | 17.12 | 84.7 | 136.1 | 0.960 / 0.955 |

The learned spread gives a 5-6 % lower CRPS and intervals 15-18 % narrower at similar coverage.
The exception is below 54 mg/dL at 60 min (81 readings), where the point ensemble's wide constant interval covers more
(0.94 against 0.85).

## Signed error: do models forecast too low or too high? (exploratory)
Mean of forecast minus truth at 60 min (mg/dL), grouped by the observed value:

| Model | <54 | 54-70 | 70-180 | 180-250 | >250 | all |
|---|---|---|---|---|---|---|
| Point ensemble | +39.8 | +28.2 | +7.6 | -11.8 | -31.1 | -0.4 |
| Gauss ensemble | +39.4 | +28.1 | +7.0 | -13.1 | -34.0 | -1.4 |
| E01 deep ensemble | +40.2 | +28.3 | +7.5 | -12.1 | -32.0 | -0.7 |
| E01 Transformer | +39.6 | +26.0 | +7.6 | -11.7 | -33.1 | -0.6 |

All these networks are on average **too high when glucose turned out low and too low when it turned out high**, by similar
amounts. The Transformer is not special here. Grouping by the observed value produces this pattern for any forecaster
that cannot predict perfectly, so it is not by itself a fault. It still matters in practice: lows are under-warned.
The twin and linear models were not included.

## Limits
OhioT1DM only; one architecture (LSTM); the point arm keeps unused output weights; constant spread is only one way to
give a point forecast an uncertainty.
