# E17: linear models on AZT1D (findings)

Run on Google Colab (2 CPU, no GPU) on 2026-12-29, about 3 minutes. Definition: `DEFINITION.md`, written before the run. Code: `code/classical/run_e17_azt1d.py`.
Not blind (E11 and E14 were known). 23 people, the same as E11 (subjects 10 and 23 excluded for invalid basal data, `17_loader_audit.csv`).
Linear models were trained on OhioT1DM only. EKF, LSTM, Transformer and persistence values are those of E11, not recomputed.

## Result in one line
**The E14 finding repeats on the second data set:** a linear model beats the EKF twin, and the networks beat the linear model.
The one exception is the 30-minute comparison with 3 days of own data, where linear and twin are not separable.

## Primary tests (CRPS per person, 23 people, Wilcoxon, Holm over 8 tests; `17_primary_tests.csv`)
| Comparison | Horizon | Median CRPS linear | Median CRPS other | Linear better in | Holm p |
|---|---|---|---|---|---|
| Ridge vs EKF, 0 days | 30 | 10.97 | 11.80 | 16 of 23 | 0.013 |
| Ridge vs EKF, 0 days | 60 | 17.59 | 19.53 | 16 of 23 | 0.0075 |
| Ridge vs LSTM, 0 days | 30 | 10.97 | 10.33 | 1 of 23 | 2e-5 |
| Ridge vs LSTM, 0 days | 60 | 17.59 | 16.60 | 4 of 23 | 0.0017 |
| RLS-frozen vs EKF, 3 days | 30 | 10.74 | 11.51 | 12 of 23 | 0.45 (not significant) |
| RLS-frozen vs EKF, 3 days | 60 | 17.34 | 17.98 | 17 of 23 | 0.025 |
| RLS-frozen vs LSTM-ft, 3 days | 30 | 10.74 | 10.16 | 1 of 23 | 4e-6 |
| RLS-frozen vs LSTM-ft, 3 days | 60 | 17.34 | 16.30 | 3 of 23 | 0.0013 |

Without the three high-dose people (A01, A03, A11) the directions and conclusions are the same (largest Holm p among the significant ones: 0.048).

## What it means
- Ridge is about 6 % behind the LSTM trained on OhioT1DM at both horizons (10.97 against 10.33, 17.59 against 16.60). It is about 7 % (30 min) and 10 % (60 min) ahead of the EKF twin with no own data.
- With 3 days of own data the gap to the twin shrinks at 30 minutes (not significant) and stays at 60.
- With 14 days the twin at 30 minutes (10.97) equals Ridge without own data (10.97). Exploratory.
- Intervals: Ridge covers 0.952 and 0.962 (95 % nominal) and the EKF with no own data 0.887 and 0.910, so the twin is too narrow here without fitting. The networks cover 0.922 and 0.934.
- RLS-online (keeps learning during the test) is only slightly better than RLS-frozen (60 min, 3 days: 17.06 against 17.34). Exploratory, not comparable on equal information.

## Limits
Constant-variance Gaussian forecasts. Not blind. One data set added, two in total. AZT1D basal insulin is hourly and was read by character recognition (D57).
The networks were trained once (single seeds, E03 weights), the twin parameters are those of E11.
The per-person file `17_per_patient.csv` and `17_combined_per_patient.csv` (with E11's rows) are on Drive in `uq-diabetes/E17_linear_azt1d/`; they are not copied here.
