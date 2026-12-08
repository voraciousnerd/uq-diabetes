# E15: point-forecast LSTM against the Gaussian LSTM (definition)

Written 2026-12-04, **before any E15 computation**. **Not blind:** the E01 test results had been seen.

## Question
Does training a network to output uncertainty cost accuracy, or help it?

## Arms (trained in the same run, so that hardware and library versions are identical)
- **Point:** the E01 LSTM, squared-error loss on the predicted change, one output per horizon.
- **Gauss:** the E01 Gaussian LSTM, likelihood loss (retrained).

Shared: inputs, L = 1 h, splits, origins, Adam 1e-3, batch 512, gradient clipping 1.0, early stopping on the arm's own
validation loss (patience 10, max 100 epochs). Seeds 0-4; for each seed both arms start from identical weights.
The point network keeps the same output layer; its unused outputs are not trained.

Also scored: the 5-seed ensemble of each arm (point: average of the five forecasts).

## Uncertainty for the point arm
Gaussian with constant spread = validation residual variance per horizon, pooled over patients. Split conformal and ACI
as in E01.

## Primary tests (4)
Per-patient RMSE, two-sided Wilcoxon signed-rank, Holm correction, at 30 and 60 min:
1. Point vs Gauss, each patient's RMSE averaged over the 5 seeds.
2. Point ensemble vs Gauss ensemble.

**"About as accurate"** means the mean per-patient RMSE differs by less than 1 %. The margin is our own choice.

## Exploratory
- CRPS, coverage and width (the point arm's constant spread against the learned spread), also by glycaemic range.
- Mean signed error (forecast minus truth) by glycaemic range, for both arms and the saved E01 networks. This addresses
  whether any model forecasts too low or too high. Ranges are defined by the observed value, so some bias towards the
  middle is expected from any forecaster and does not by itself show a fault.

