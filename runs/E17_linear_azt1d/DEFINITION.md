# E17: linear models on AZT1D (definition)

Written 2026-12-29, **before any E17 computation**. Code: `code/classical/run_e17_azt1d.py`.
**Not blind:** the E11 and E14 results had already been seen.

## Question
E14 compared linear models with the twin and the networks on OhioT1DM only. E11 repeated twin vs networks on AZT1D (23 people).
Does the E14 result (a linear model beats the twin and stays behind the networks) also hold on AZT1D?

## Setup (everything else as E11, D56 and D57)
- AZT1D loading, cleaning, exclusions and the 23 people exactly as E11. The last 10 days of each person are the test.
- Linear models are trained on **OhioT1DM only** (pooled fit split of the 12 patients), as the networks and twin priors were.
  Features and scaler are those of the networks; the scaler is fitted on OhioT1DM and applied unchanged to AZT1D.
- History L = 12 steps (as E09 and E11). A separate model per horizon (30 and 60 min). Target: change from the current CGM.
- Models: AR (CGM), ARX (CGM, insulin, carbs), Ridge (the 7 network features). Ridge strength chosen on the OhioT1DM validation split.
  Forecast = Gaussian, constant variance = OhioT1DM validation residual variance.
- Little data (k = 3, 7, 14 days ending where the AZT1D test starts):
  **RLS-frozen** replays the k days from the Ridge weights (forgetting and delta chosen on OhioT1DM validation) and then stops learning.
  This is the arm comparable with E11's fine-tuned networks and twin.
  **RLS-online** also keeps learning during the test (exploratory: it sees more information than the other models).
- Same forecast origins as E11. Metrics from `uqgluc.evaluate`. The EKF, LSTM, Transformer and persistence values are taken from
  `runs/E11_azt1d/11_per_patient.csv`, not recomputed.

## Primary tests (CRPS per person, 30 and 60 min, two-sided Wilcoxon over 23 people, Holm over these 8)
1. Ridge (k = 0) vs EKF twin (k = 0)
2. Ridge (k = 0) vs LSTM-pop (k = 0)
3. RLS-frozen (k = 3) vs EKF twin (k = 3)
4. RLS-frozen (k = 3) vs LSTM-ft (k = 3)

Repeated without the three high-dose people (A01, A03, A11) as in E11. Everything else is exploratory.

## What counts as the same finding as E14
The linear model beats the EKF in the median at both horizons (primary tests 1 and 3) and the network beats the linear model (tests 2 and 4).
No pass mark beyond the direction was set; sizes are reported.

## Limits known in advance
Constant variance cannot widen intervals in difficult moments. AZT1D basal insulin is hourly and was read by character recognition (D57).
The linear models use the same inputs as the networks, so the comparison is about model type, not information.
