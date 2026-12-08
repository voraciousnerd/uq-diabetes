# E14: linear baselines and RLS (definition)

Written 2026-12-04, **before any E14 computation**. Kept here, separate from `docs/DECISIONS.md` and `docs/EXPERIMENTS.md`.
**Not blind:** the E01 and E09 test results had already been seen.

## Questions
1. Does a linear model match the networks and the EKF twin on OhioT1DM?
2. Does online adaptation (RLS) improve on the fixed linear model?
3. With little data from a new patient, how does RLS compare with the E09 models? (exploratory)

## Shared with E01 (unchanged)
OhioT1DM, 12 patients; data cleaning, splits and test origins of E01 (checked in the code against E01's `index.npz`);
past inputs only (D6); horizons 30 and 60 min; metrics, split conformal and ACI (D19, D33).
The target is the change from the last CGM value, as for the networks. Features are scaled on the fit split.

## Models (a separate linear model per horizon, Gaussian with constant variance = validation residual variance)
| Name | Inputs (last L samples) | Fit | Chosen on validation |
|---|---|---|---|
| AR | CGM | pooled least squares (sample Wiener filter), ridge 1e-6 | L |
| ARX | CGM, insulin, carbs | same | L |
| Ridge | the networks' 7 features | pooled ridge | L, λ |
| Ridge-patient | same | per patient | L, λ per patient |
| RLS | same | starts at the pooled Ridge weights, updates per patient | forgetting factor, initial P = δI |

L ∈ {12, 24, 36}; λ ∈ 10^{-4, ..., 4}; forgetting ∈ {1, 0.999, 0.998, 0.995, 0.99}; δ ∈ {1e-4, 1e-3, 1e-2, 1e-1}.
Selection by validation mean squared error, per horizon.

**RLS rules.** A target is used only once it has been observed (origin s updates the weights from time s+h on).
The trace of P is capped at its initial value, so that forgetting cannot make it grow without limit.
RLS keeps learning during the test period from past test samples. **This is more information than the fixed E01 models get**,
and every table must say so.

## Little data (as D49: leave one patient out, k ∈ {0, 3, 7, 14, full} days ending where the fit split ends)
Pooled Ridge on the other 11 (L = 12 as in D51; λ on their validation split), then RLS on the patient's k days.
- **RLS-frozen:** no updates during test. Comparable with E09.
- **RLS-online:** keeps updating during test. Not comparable with E09 on equal terms.

Forgetting factor, δ and the residual variance come from the other 11 patients' validation split.
The held-out patient's validation split is not used.

## Primary tests
Per-patient CRPS, native distributions, 30 and 60 min; two-sided Wilcoxon signed-rank, Holm over these 6:
Ridge vs DeepEnsemble; Ridge vs EKF; RLS vs Ridge.

**"Close to deep learning"** means: Ridge's mean per-patient CRPS is at most 5 % above DeepEnsemble's.
The 5 % margin is our own choice, not taken from a source.
Everything else is exploratory.

## Limits known in advance
Constant variance cannot widen intervals in difficult situations. Linear coefficients are not physiological effects
(boluses and meals are confounded).

