# Findings — E11_azt1d (external test on a second dataset; decisions D56–D57)

*Written 2026-12-03 (PROVISIONAL until reviewed). AZT1D: 25 subjects, 23 kept (10 and 23 excluded by D57). Test = last 10 days of each person (2240–2848 forecast origins). From `11_*.csv`. Not blind: all OhioT1DM results had been seen, and subject A02 was scored alone as a sanity check before the full run. Only the tests in §1 are primary.*

## 1. Primary tests (CRPS, Wilcoxon over subjects, Holm within each set)
Median difference = median over subjects of (EKF − network); positive means the network is better.

| k (days of own data) | horizon | comparison | median difference, 23 subjects | EKF better in | p (Holm) | median difference, 20 subjects | EKF better in | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 0 | 30 | EKF vs LSTM-pop | +1.04 | 0/23 | 1e-6 | +1.00 | 0/20 | 8e-6 |
| 0 | 60 | EKF vs LSTM-pop | +1.82 | 2/23 | 3e-5 | +1.77 | 1/20 | 2e-5 |
| 3 | 30 | EKF vs LSTM-ft | +0.84 | 3/23 | 2e-5 | +0.87 | 3/20 | 5e-5 |
| 3 | 60 | EKF vs LSTM-ft | +2.23 | 2/23 | 3e-5 | +2.47 | 2/20 | 6e-5 |

("20 subjects" = without the very-high-dose subjects 1, 3 and 11.)

**The main OhioT1DM result carries over:** with 0 or 3 days of a person's data, the population-trained LSTM has lower CRPS than the twin in most people. Removing the high-dose subjects does not change this.

## 2. Median over 23 subjects: CRPS (95 % interval coverage)
| arm | k=0, 30 min | k=3 | k=7 | k=14 | k=0, 60 min | k=3 | k=7 | k=14 |
|---|---|---|---|---|---|---|---|---|
| EKF twin | 11.8 (0.89) | 11.5 (0.93) | 10.9 (0.95) | 11.0 (0.95) | 19.5 (0.91) | 18.0 (0.93) | 18.8 (0.95) | 19.0 (0.95) |
| LSTM population → fine-tuned | 10.3 (0.92) | 10.2 (0.92) | 9.9 (0.93) | 9.7 (0.93) | 16.6 (0.93) | 16.3 (0.92) | 16.0 (0.93) | 16.0 (0.93) |
| Transformer population → fine-tuned | 10.5 (0.94) | 10.5 (0.92) | 9.7 (0.92) | 9.6 (0.93) | 17.2 (0.95) | 16.5 (0.93) | 15.8 (0.93) | 15.8 (0.93) |
| Persistence | 12.4 (0.96) | | | | 19.4 (0.96) | | | |

## 3. Exploratory readings (counts of subjects, no multiplicity correction)
* **Without any data from the person**, both networks beat persistence in 23/23 at both horizons. The twin does so in 18/23 (30 min) and 17/23 (60 min). At 60 min the twin's median CRPS (19.5) is about the same as persistence (19.4), although the paired median difference favours the twin (−1.4).
* **With more data the gap stays.** At k = 14 the EKF is better than the fine-tuned LSTM in 0/23 at both horizons (median difference +1.14 and +2.35).
* **Fitting the twin to the person helps more here than on OhioT1DM.** EKF at k = 14 beats priors-only in 18/23 (30 min) and 16/23 (60 min). On OhioT1DM the full fit won in only 5/12 and 7/12 (E09). The reason is not known; the priors come from a different population with different devices, which is one untested explanation.
* **Fine-tuning the networks helps a little:** LSTM at k = 14 beats the population LSTM in 20/23 at both horizons (median −0.50 and −1.24).
* **Twin coverage without own data varies a lot between people** (60 min, 95 % interval): 0.62–0.98, against 0.83–0.97 for the LSTM and 0.90–0.98 for the Transformer.
* **Calibration error** (60 min, median) is higher for the twin (0.059–0.096) than for the networks (0.028–0.041).

## 4. Next to OhioT1DM (E09), median CRPS at 60 min, k = 0
| | EKF | LSTM-pop | Persistence |
|---|---|---|---|
| OhioT1DM (12 people) | 19.6 | 16.5 | 20.9 |
| AZT1D (23 people) | 19.5 | 16.6 | 19.4 |

The two datasets differ in people, sensor, pump and logging, so this is a side-by-side description, not a test.

## 5. Twin stability
One forecast origin in one file (A03, k = 0) fell outside 0–600 mg/dL. None of the fitted twins diverged on all origins, unlike 4 of 48 in E09. This does not show that the E09 problem is solved; its cause has not been diagnosed.

## 6. Limitations
* Usable records are about 28 days, because they start at the first basal entry. There is no "full data" arm, and k = 14 uses most of what precedes the test period.
* Basal rate is hourly and was extracted from PDF reports by OCR (D57). This is coarse for a closed-loop pump (Control-IQ) and probably affects the twin, which depends on insulin input, and the networks differently. Neither effect was measured.
* The 15 U/h ceiling for invalid basal values is not verified (D57, ⚠️); the exclusion threshold is our choice (D56).
* Networks are single E03 models (`lstm_s0`, `tfm_K3_s300`) with the OhioT1DM scaler: one seed, no ensemble, no own-data-only arm, EKF only.
* Persistence variance comes from the OhioT1DM validation split.

## 7. Run notes
The Colab runtime was recycled during the twin fits, and Drive disappeared while a result was being written (the three tracebacks in `logs/run_e11_twin.log`, git tag `full-history`). The job is resumable: saved files were kept and the rest were computed after remounting, partly on a CPU runtime. A first restart command failed to launch because its process check matched itself; this delayed the run and did not affect results. All 276 result files were scored.
