# Findings — E02_future_inputs (oracle information set: logged future insulin / carbs)

*Written 2026-12-02 from `06_metrics_*.csv`, `06h_*.csv` and `02_meal_subset.csv` (script `code/run_e02_subset.py`). Twins = v3 parameters from E01, re-filtered with the logged future inputs (no refit). DL = retrained with the future inputs as extra channels (single seed, see E06 for seed variability). Same 12 patients and identical test origins as E01.*

**Question (RQ3, decision D6):** how much of the predictive uncertainty is due to *unknown future meals/boluses*?

## 1. Overall effect is small
60-min RMSE E01 → E02: deep ensemble 30.6 → 30.2, LSTM 30.8 → 30.7, BNN 31.5 → 31.2, MC-dropout 30.8 → 30.9, Transformer-MDN 30.8 → 31.1, EKF 35.7 → 35.3, UKF 35.1 → 34.8. At 30 min the DL models are slightly *worse* with future inputs (ensemble 18.5 → 19.3, LSTM 18.7 → 19.6, BNN 19.2 → 19.8), the twins are unchanged. Averaged over all origins, knowing the future changes accuracy by at most about 1–4 %. E06 measured the training-seed standard deviation of the 60-min RMSE at 0.06–0.14 mg/dL (30 min: 0.04–0.10): the 60-min changes (−0.4 to +0.3 mg/dL) are therefore only 0–4 seed SDs (BNN −0.3 and ensemble −0.4 are likely real but tiny), whereas the **30-min degradation of the DL models (+0.7 to +0.9 mg/dL for ensemble, LSTM, BNN) is 7–20 seed SDs and real**: the extra future-input channels make the DL models slightly worse at 30 min, they do not merely change them.

## 2. The effect is concentrated where a meal actually happens
Origins split by whether a carbohydrate entry occurs in (t, t+h] (60 min: 3 419 of 28 126 origins = 12 %; 30 min: 1 719 = 6 %):

| 60 min, **meal in horizon** | RMSE E01 (past only) | RMSE E02 (future inputs) | CRPS E01 → E02 |
|---|---|---|---|
| Deep ensemble | 31.7 | 29.5 (−7 %) | 17.6 → 16.3 |
| LSTM | 32.1 | 29.4 (−8 %) | 17.8 → 16.3 |
| BNN | 32.4 | 30.2 (−7 %) | 18.0 → 16.7 |
| MC-dropout | 32.5 | 29.8 (−8 %) | 18.0 → 16.6 |
| Transformer-MDN | 32.2 | 31.9 (−1 %) | 18.1 → 17.7 |
| EKF twin | 36.2 | 33.1 (−8 %) | 20.1 → 18.6 |
| UKF twin | 35.4 | 32.8 (−7 %) | 19.8 → 18.5 |
| Persistence | 39.5 | 39.5 | 22.0 |

In 60-min origins **without** a future meal the twins are identical (EKF 35.59 → 35.58, as expected: no future input differs from the primary setting) and the DL models do not improve (ensemble 30.4 → 30.3, BNN unchanged, LSTM / MC-dropout / Transformer 0.3–0.4 mg/dL worse). At 30 min a meal in the horizon barely matters (the effect of ingested carbohydrate on CGM is delayed; EKF 20.72 → 20.71) and the DL models are 0.1–0.9 mg/dL worse with the extra input channels in both subsets.

## 3. Reading
* Knowing a meal in the next hour removes roughly 7–9 % of the 60-min RMSE for the LSTM-family models and for both twins — a similar *relative* benefit for the physiological and the data-driven models. The Transformer-MDN profits least (−1 %).
* The **predictive spread does not shrink** when the future is revealed (mean predictive SD in meal windows 31.7 → 31.6 for the ensemble; EKF 37.9 → 38.4); the models use the information to move the mean, not to claim more certainty. Coverage in meal windows rises from 0.93–0.95 to 0.96 for all models except the Transformer-MDN (0.93 → 0.93), i.e. most E02 intervals become slightly conservative.
* Since meals fall in only 12 % of 60-min windows (and meal logging is incomplete for patients 567 and 540 — data audit), unknown future meals are an important but *localised* source of error at horizons ≤ 60 min; they do not explain the bulk of the remaining ~30 mg/dL RMSE.
* Limitations: only carbohydrate entries define the subset (future boluses are not isolated); one training seed per DL model; self-reported meals are noisy.

