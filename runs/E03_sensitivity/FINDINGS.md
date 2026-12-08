# Findings — E03_sensitivity (robustness of the DL uncertainty estimates to M, T, K; decision D31)

*Written 2026-12-02 from `06_metrics_overall.csv` (native distributions, 12 patients, identical origins as E01; one training run per setting — E06 measured the seed standard deviation of the 60-min RMSE at 0.06–0.14 mg/dL, so differences of ≈ 0.1–0.2 mg/dL between neighbouring settings are within seed noise, while e.g. M = 1 vs M = 10 (0.48 mg/dL) is not).*

## Ensemble size M (Gaussian LSTM members)
| M | RMSE 60 | NLL 60 | CRPS 60 | 95 % coverage 60 | mean 95 % width 60 |
|---|---|---|---|---|---|
| 1 | 31.10 | 4.768 | 16.35 | 0.941 | 113 |
| 2 | 30.78 | 4.749 | 16.19 | 0.949 | 117 |
| 3 | 30.73 | 4.743 | 16.15 | 0.950 | 117 |
| 5 | 30.63 | 4.737 | 16.10 | 0.952 | 118 |
| 10 | 30.62 | 4.736 | 16.09 | 0.952 | 118 |

Accuracy and proper scores improve quickly up to M ≈ 3–5 and then saturate (M = 5 vs 10: identical to two decimals in NLL/CRPS). Coverage rises from 0.941 (a single network, aleatoric only) to the nominal 0.95 at M ≥ 3 because the intervals widen by ~4 % (epistemic spread). **M = 5 (D31) is on the plateau.** (30 min: same pattern, RMSE 18.86 → 18.55.)

## MC-dropout passes T
T = 10 / 50 / 200 give RMSE 31.09 / 31.06 / 31.06 and NLL 4.750 / 4.748 / 4.747 at 60 min (30 min: RMSE 18.77 for all three) — the estimates are converged at **T = 10**; the default T = 50 needs five times as many forward passes for no measurable gain (latency in E07).

## Mixture components K (Transformer-MDN)
| K | NLL 60 | CRPS 60 | 80 % / 95 % coverage 60 |
|---|---|---|---|
| 1 (Gaussian) | 4.772 | 16.57 | 0.824 / 0.946 |
| 3 | 4.706 | 16.28 | 0.823 / 0.957 |
| 5 | 4.705 | 16.32 | 0.789 / 0.942 |

A single Gaussian is clearly worse in likelihood (ΔNLL = 0.066) than a mixture; K = 3 and K = 5 are equal in NLL, K = 5 under-covers at the 80 % level (0.789). **K = 3 (D31) is supported**; more components buy nothing here. All K values keep the Transformer's point accuracy (RMSE 31.2–31.5 at 60 min) slightly below the LSTM-based models (30.6–31.1).

## Take-aways
* D31's defaults (M = 5, T = 50, K = 3) are not fragile: M ≥ 3, T ≥ 10 and K = 3 already give the final quality.
* The cheapest configurations with essentially full quality are M = 3 ensemble members or MC-dropout with T = 10.
* The variability between neighbouring settings is small compared with the gap to the twins (≈ 4–5 mg/dL RMSE), so conclusions of E01 do not depend on these hyper-parameters.

