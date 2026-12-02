# Findings — E09_little_data (little data and new patients; decisions D49–D52)

*Written 2026-12-02 (overnight run, PROVISIONAL until reviewed). Leave-one-patient-out over 12 patients, official test files, same origins as E01. From `09_*.csv`. Not blind: E01 results had been seen. Only the 4 tests in §1 are primary.*

## 1. Primary tests (CRPS, Wilcoxon over 12 patients, Holm)
| k (days of own data) | horizon | comparison | median difference EKF − DL | EKF better in | p (Holm) |
|---|---|---|---|---|---|
| 0 | 30 | EKF vs LSTM-pop | +1.10 | 0/12 | 0.002 |
| 0 | 60 | EKF vs LSTM-pop | +2.11 | 0/12 | 0.002 |
| 3 | 30 | EKF vs LSTM-ft | +1.40 | 0/12 | 0.002 |
| 3 | 60 | EKF vs LSTM-ft | +3.64 | 0/12 | 0.002 |

**With no or little data from a patient, the population-trained LSTM is better than the twin in every patient.** (The mean CRPS columns of `09_primary_tests.csv` at k = 3 are meaningless because of the divergent fits in §3; the rank test and the median difference are not affected.)

## 2. Median CRPS over patients, 60 min (30 min in brackets)
| arm | k=0 | 3 | 7 | 14 | full |
|---|---|---|---|---|---|
| EKF twin | 19.6 (10.9) | 20.9 (12.0) | 21.5 (12.1) | 20.0 (11.5) | 19.7 (10.8) |
| LSTM population → fine-tuned | 16.5 (9.7) | 16.4 (9.9) | 16.3 (9.6) | 15.9 (9.4) | 15.7 (9.2) |
| LSTM own data only | – | 20.2 (12.1) | 20.2 (12.0) | 18.6 (11.4) | 17.4 (10.6) |
| Transformer population → fine-tuned | 16.8 (9.9) | 17.1 (9.8) | 16.8 (9.8) | 15.9 (9.2) | 15.6 (9.2) |
| Persistence (k=0) | 20.9 (12.4) | | | | |

Medians are used (not the pre-defined means) because of §3; this change was made after seeing the results.

Exploratory readings (no multiplicity correction):
* **Pooling data from other people matters more than the model family.** The population LSTM with zero own data already beats every twin and every own-data network.
* Fine-tuning adds little: the full-data fine-tuned LSTM beats the population LSTM in 12/12 patients, but by under 1 CRPS point at the median.
* **Where the twin is competitive:** against a network that sees only the patient's own data. With 3 days it is better than the own-data LSTM in 11/12 patients at 30 min (6/12 at 60 min); the advantage disappears as data grow (1/12 at 60 min with all data).
* **Fitting the twin to the patient barely helps.** Priors-only (k = 0) is close to the fully fitted twin; the full fit is better in only 5/12 (30 min) and 7/12 (60 min) patients.
* Own-data networks under-cover with 3 days (median 95 % coverage 0.86–0.88 at 60 min); the twin stays near nominal (0.94).

## 3. Divergent twin fits (a failure of the method with short data)
4 of the 48 fitted twins (k > 0) produced unusable forecasts on **all** test origins: patient 570 with k = 3, 7, 14 and patient 584 with k = 7 (predictions up to about 10^6 mg/dL). 3 more produced a single out-of-range forecast (`09_twin_divergence.csv`). Full-data fits and priors-only twins are unaffected. These are kept in the results as they are. Possible cause (hypothesis, not tested): a small p1 together with a reference basal taken from a short window lets the effective glucose clearance p1 + X become negative, so the model grows without bound.

## 4. Twin check (D53)
At 60 min the EKF with k = 14 is worse than with k = 0 in **6 of 12** patients. The trigger was "more than 6", so the diagnosis step is **not triggered**. This is a borderline outcome, and §3 and the weak benefit of fitting (§2) are reasons to look anyway; that is left to the user to decide.

## 5. Deviations and limitations
* D51 (update) was added during the run: one k-day window (patient 596, k = 3) had an empty hold-out; its fine-tuned LSTM was regenerated. To be confirmed by the user.
* Network hyper-parameters and history length were chosen earlier with all 12 patients; single training seed per arm; EKF only (no UKF).
* k days end where the fit split ends, so about 9 days separate them from the test period.
