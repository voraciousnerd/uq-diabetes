# Report — E01_baseline

Generated from the artefacts in `runs/E01_baseline/`. Decisions referenced as Dxx are in `DECISIONS.md`.

**Environment (runtime of the twin fits and evaluation):** GPU None, 2 vCPU (Intel(R) Xeon(R) CPU @ 2.20GHz), 13.6 GB RAM, Python 3.13.18, torch 2.14.1+cpu. The DL models were trained earlier on a GPU runtime (see the execution log at the end).

# Findings — E01_baseline (twin v3 = MAP identification, D38–D39)

*Written 2026-12-02 after inspecting `06_*.csv` and `06h_*.csv`. All numbers: 12 patients, official test files, identical forecast origins for all models. Uncertainty statements use patient-level bootstrap CIs and Wilcoxon signed-rank tests over the 12 patients (minimum attainable p = 0.0005).*

## 0. Validity of the twin results
The first twin identification (v2, unconstrained ML) was audited and found non-identifiable for several patients (insulin sensitivity ≈ 0 for 544/570/596, carb effect ≈ 0 for 570/584, p1 ≈ 0 and Gb = 40 for 567, exploding gut noise for 570 that broke the UKF). It was replaced by **v3: MAP estimation with population priors (D38) and a trust region (D39)**. v2 outputs are kept in `archive_twin_v2/` and compared in REPORT §10. In v3 all patients except **544** have physiological parameters; for 544 the data reject an insulin effect even with the prior (SI ≈ 7·10⁻⁶ vs prior median 6.7·10⁻⁴), i.e. a model-misspecification finding, not a numerical artefact. The deep-learning rows are identical to the pre-refactor evaluation (equivalence check passed).

**v2 vs v3 (REPORT §10):** imposing physiological priors does not cost accuracy: the EKF's 60-min RMSE is 35.8 (v2) vs 35.7 (v3), CRPS 19.3 vs 19.3; the UKF improves from 44.0 to 35.1 (the v2 UKF failed on patient 570). In other words, the unconstrained fit did not gain accuracy by abandoning the physiology, so the physiologically meaningful v3 twin is the better scientific object at equal predictive performance.

## 1. Accuracy (RQ1)
| model | RMSE 30 min | RMSE 60 min | CRPS 60 min |
|---|---|---|---|
| Persistence | 23.4 | 38.3 | 21.0 |
| EKF twin | 20.9 | 35.7 | 19.3 |
| UKF twin | 20.7 | 35.1 | 19.0 |
| Deep ensemble (best DL on RMSE) | 18.5 | 30.6 | 16.1 |
| Transformer-MDN | 18.8 | 30.8 | 16.1 |

* The five DL models lie within 1 mg/dL of each other (60 min: 30.6–31.5); the deep ensemble beats both twins in **12/12 patients** at both horizons (deep ensemble vs EKF/UKF: p = 0.0005 for RMSE, CRPS, NLL).
* Both twins beat persistence (60 min: RMSE 35.1–35.7 vs 38.3) but not the DL models. **H1 is only partly supported**: DL is better at 60 min, and also at 30 min (18.5 vs 20.8), i.e. the twin is *not* "comparable at 30 min" in this data.
* Context: participant papers of the BGLP-2020 challenge report RMSE of the order of 18 mg/dL (30 min) and 32 mg/dL (60 min) on the 6 challenge patients ([BGLP results page](https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/bglp/bglp-results.html); individual paper values were not re-verified here). Our DL accuracy (18.5 / 30.6) is of the same order; our setting uses all 12 patients and past-only information, so the numbers are not directly comparable.

## 2. Uncertainty quality (RQ2)
* **Native coverage (95 %, 60 min):** Persistence 0.950, EKF 0.964, UKF 0.960, DL 0.936–0.953. Twins are slightly *over*-covering (intervals wider than needed): EKF mean interval width 158 vs 109–120 mg/dL for DL.
* **Calibration error (MAE of the reliability curve, 60 min):** Transformer-MDN 0.004 < LSTM 0.018 < BNN 0.020 < MC-dropout 0.021 < ensemble 0.025 < UKF 0.041 < EKF 0.060.
* **Sharpness / proper scores:** DL intervals are about 25–30 % narrower than the twins' at equal coverage; CRPS and NLL are better for all DL models (Wilcoxon p ≤ 0.0005 vs twins for the ensemble and the Transformer).
* **H2 (UKF better calibrated than EKF): weakly supported.** At 60 min the UKF has lower RMSE (35.1 vs 35.7; better in 10/12 patients, p = 0.003), CRPS (p = 0.027) and calibration error (0.041 vs 0.060); at 30 min differences are not significant (p = 0.06–0.15). Effect sizes are small.
* **H3 (MC-dropout poorly calibrated, ensembles best): not supported.** MC-dropout reaches 0.953 coverage and calibration error 0.021, similar to the ensemble (0.952, 0.025). The ensemble is better than MC-dropout on RMSE at 30 min (10/12 patients, p = 0.034) and CRPS at 30 min (p = 0.005), but not at 60 min (p = 0.06–0.11) and not on NLL. The mixture-density Transformer has the best NLL (patient-level 4.69 vs 4.74 for the ensemble, p = 0.005) and the lowest calibration error.
* **Conformal (RQ4, E01 defaults):** pooled split-CP and ACI bring all models to 0.95–0.96 marginal coverage at both horizons (ACI: 0.950–0.952). The point forecasts are unchanged. E04 compares calibration schemes.
* **Twin filter health:** standardised innovations are not white for any patient (Ljung–Box p < 0.02 at lag 12; mean lag-1 autocorrelation 0.10 EKF / 0.13 UKF); innovation SD is below 1 for 9 of 12 patients (mean 0.96 EKF / 0.93 UKF) and 1.65 for patient 563. The physiological model misses dynamics (consistent with unannounced meals/exercise), which the filter's covariance only partly absorbs.

## 3. Hypoglycaemia (clinical-safety view; `06h_*`)
Pooled over 765 test targets below 70 mg/dL from all 12 patients at 60 min (four patients — 567, 575, 591, 540 — contribute most; per-patient table in REPORT §5h). Only 81 targets are below 54 mg/dL, so statements about <54 are low-powered.

| 60 min, targets < 70 | 95 % coverage [CI] | Brier of P(G<70) [CI] | AUROC | sensitivity at p ≥ 0.5 | PPV at p ≥ 0.5 |
|---|---|---|---|---|---|
| Persistence | 0.95 [0.93, 0.98] | 0.0350 [0.0253, 0.0451] | 0.910 | 0.376 | 0.36 |
| EKF | 0.98 [0.96, 1.00] | 0.0235 [0.0145, 0.0332] | 0.943 | 0.055 | 0.33 |
| UKF | 0.96 [0.92, 0.99] | 0.0234 [0.0145, 0.0329] | 0.934 | 0.035 | 0.26 |
| Deep ensemble | 0.94 [0.89, 0.98] | 0.0207 [0.0133, 0.0287] | 0.948 | 0.108 | 0.60 |
| MC-dropout | 0.94 [0.89, 0.98] | 0.0206 [0.0132, 0.0288] | 0.948 | 0.093 | 0.63 |
| Transformer-MDN | **0.81 [0.70, 0.90]** | **0.0194** [0.0124, 0.0273] | 0.952 | 0.252 | 0.58 |

* The **Transformer-MDN is the only model whose hypoglycaemia coverage is clearly below nominal** (CI excludes 0.95); it also has the best Brier score and the highest sensitivity among the probabilistic models: over-confident intervals, good discrimination. (Persistence alarms more often, 0.376, but with 0.019 false-alarm rate vs 0.005.)
* The other DL models are statistically indistinguishable from nominal coverage (CIs include 0.95). The **hypo-event forecasts of the twins are not better than those of the DL models**: Brier CIs overlap, DL has the higher AUROC and, at p ≥ 0.5, higher sensitivity and PPV. The earlier impression that the twin is "safer" in hypoglycaemia came from the v2 twins and from the 81-sample <54 stratum; it is **not** supported by the pooled <70 data with v3 twins.
* The EKF has a lower point error *given* that the true value is < 70 (RMSE 32.3 vs 34.9–35.8 at 60 min). This conditions on the outcome and therefore favours forecasts that are low on average (interpretation); the clinically relevant evaluation conditions on the forecast (the alarm metrics above), where DL is at least as good.
* At 30 min the picture is the same: Brier EKF 0.0153, UKF 0.0157, DL 0.0132–0.0149; sensitivity at p ≥ 0.5 EKF 0.44 vs Transformer 0.58 at the same false-alarm rate (0.7 %).
* **H4 (conformal fixes marginal but not hypo coverage): not supported for the broad hypoglycaemic range, inconclusive for the deepest range.** In the stratified table (60 min, targets < 54 mg/dL, n = 81) split-CP leaves DL at 0.83–0.91. With the pooled < 70 mg/dL targets (n = 765), however, E04 shows that split conformal restores nominal coverage (Transformer-MDN 0.809 → 0.945, ensemble 0.939 → 0.953) and per-patient calibration gives 0.952–0.969; the adaptive variant (ACI) lowers hypo coverage (0.89–0.94) while equalising patients. See `E04_conformal/FINDINGS.md`.
* Persistence also shows ≈ nominal hypo coverage, but only through very wide intervals (mean width 162 mg/dL vs 96–114 for the others): coverage alone is not a safety measure; sharpness and discrimination must be read together.

## 4. Limitations
12 patients (wide CIs, low power for small differences); hypoglycaemia events are few and concentrated in four patients; CGM values are censored at 40/400 mg/dL (≈0.3 % of samples), which the Gaussian likelihood ignores; DL results come from single training seeds in E01 (E06 quantifies seed variability); twin priors were derived from the same 12 patients' fit splits (not test data), so a population prior from outside OhioT1DM would be a stricter test; patient 544 shows the Bergman/Hovorka structure is misspecified for some individuals.


## 1. Data audit

|   pid |   cohort |   train_days |   test_days |   train_cgm |   paper_train |   test_cgm |   paper_test |   scored_test |   cgm_missing_pct |   gaps_gt30min |   jumps_gt40 |   mean |   cv_pct |   tbr54 |   tbr70 |   tir |   tdd_U |   meals_per_day |
|------:|---------:|-------------:|------------:|------------:|--------------:|-----------:|-------------:|--------------:|------------------:|---------------:|-------------:|-------:|---------:|--------:|--------:|------:|--------:|----------------:|
| 559.0 |   2018.0 |         41.9 |        10.0 |     10796.0 |       10796.0 |     2514.0 |       2514.0 |        2502.0 |              11.0 |           45.0 |         20.0 |  167.2 |     41.8 |     0.8 |     2.8 |  56.7 |    36.5 |             3.6 |
| 563.0 |   2018.0 |         45.5 |         9.3 |     12124.0 |       12124.0 |     2570.0 |       2570.0 |        2558.0 |               6.9 |           12.0 |          8.0 |  149.8 |     33.2 |     0.2 |     1.8 |  71.8 |    77.7 |             2.8 |
| 570.0 |   2018.0 |         40.3 |        10.0 |     10982.0 |       10982.0 |     2745.0 |       2745.0 |        2733.0 |               5.3 |           25.0 |          5.0 |  192.9 |     33.2 |     0.1 |     1.4 |  40.5 |    73.2 |             3.4 |
| 575.0 |   2018.0 |         45.5 |         9.4 |     11866.0 |       11866.0 |     2590.0 |       2590.0 |        2578.0 |               8.6 |           46.0 |         19.0 |  143.3 |     42.1 |     2.0 |     5.6 |  68.2 |    38.7 |             5.3 |
| 588.0 |   2018.0 |         45.5 |        10.0 |     12640.0 |       12640.0 |     2791.0 |       2791.0 |        2779.0 |               3.5 |           12.0 |         13.0 |  166.8 |     30.2 |     0.2 |     0.6 |  62.0 |    45.3 |             4.8 |
| 591.0 |   2018.0 |         44.3 |         9.9 |     10847.0 |       10847.0 |     2760.0 |       2760.0 |        2748.0 |              12.8 |           20.0 |         20.0 |  153.8 |     37.0 |     1.0 |     3.0 |  64.9 |    41.6 |             4.8 |
| 540.0 |   2020.0 |         45.5 |        10.6 |     11947.0 |       11947.0 |     2896.0 |       2884.0 |        2884.0 |               8.2 |           25.0 |          1.0 |  141.3 |     41.2 |     1.1 |     4.9 |  71.0 |    38.1 |             1.6 |
| 544.0 |   2020.0 |         44.0 |        10.9 |     10623.0 |       10623.0 |     2716.0 |       2704.0 |        2704.0 |              15.6 |           24.0 |          5.0 |  163.4 |     36.0 |     0.1 |     1.2 |  64.7 |    65.2 |             3.6 |
| 552.0 |   2020.0 |         38.5 |        13.7 |      9080.0 |        9080.0 |     2364.0 |       2352.0 |        2352.0 |              24.0 |           32.0 |          3.0 |  145.5 |     37.3 |     0.4 |     2.9 |  73.6 |    63.7 |             2.0 |
| 567.0 |   2020.0 |         47.0 |        10.0 |     10858.0 |       10858.0 |     2389.0 |       2377.0 |        2377.0 |              19.3 |           57.0 |          6.0 |  152.5 |     39.3 |     2.0 |     4.7 |  64.7 |   104.7 |             0.7 |
| 584.0 |   2020.0 |         46.0 |        10.4 |     12149.0 |       12150.0 |     2665.0 |       2653.0 |        2653.0 |               8.8 |           46.0 |         47.0 |  188.5 |     34.6 |     0.3 |     0.6 |  50.0 |    81.2 |             2.1 |
| 596.0 |   2020.0 |         47.3 |        10.4 |     10877.0 |       10877.0 |     2743.0 |       2731.0 |        2731.0 |              18.1 |           24.0 |         11.0 |  147.3 |     33.6 |     0.2 |     1.8 |  74.3 |    23.1 |             5.3 |

![](figures/01_example_days.png)

## 2.1 Results, 30-min horizon (all test origins pooled, n = 28126)

Native predictive distributions:

| model           |   RMSE |   MAE |   MARD |   EGA_A |   EGA_DE |   NLL |   CRPS |   CalErr_MAE |   PICP50 |   PICP80 |   PICP95 |   MPIW95 |   IS95 |
|:----------------|-------:|------:|-------:|--------:|---------:|------:|-------:|-------------:|---------:|---------:|---------:|---------:|-------:|
| Persistence     |   23.4 |  16.8 |  11.2  |    84   |    0.896 |  4.58 |  12.7  |      0.0474  |    0.645 |    0.86  |    0.953 |    101   |  130   |
| EKF             |   20.9 |  14.5 |   9.55 |    89.3 |    1.11  |  4.45 |  11    |      0.0557  |    0.662 |    0.887 |    0.962 |     91.6 |  118   |
| UKF             |   20.7 |  14.6 |   9.65 |    89   |    1.3   |  4.45 |  10.9  |      0.0474  |    0.64  |    0.878 |    0.958 |     88.6 |  116   |
| BNN-BBB         |   19.2 |  13.4 |   8.94 |    89.8 |    1.19  |  4.26 |   9.81 |      0.0315  |    0.593 |    0.848 |    0.95  |     73   |   99.1 |
| DeepEnsemble    |   18.5 |  12.9 |   8.76 |    90.4 |    1.24  |  4.19 |   9.43 |      0.032   |    0.592 |    0.857 |    0.955 |     71.6 |   93   |
| LSTM-Gauss      |   18.7 |  13   |   8.78 |    90.3 |    1.28  |  4.22 |   9.52 |      0.0271  |    0.582 |    0.847 |    0.947 |     70   |   95.7 |
| MC-Dropout      |   18.6 |  13.1 |   8.81 |    90.3 |    1.23  |  4.2  |   9.54 |      0.0325  |    0.595 |    0.862 |    0.958 |     74.4 |   93   |
| Transformer-MDN |   18.8 |  13.1 |   8.87 |    89.9 |    1.03  |  4.16 |   9.51 |      0.00987 |    0.487 |    0.779 |    0.936 |     66   |   94.2 |

Interval-only metrics after conformal recalibration (split CP / ACI):

| model               |   PICP50 |   PICP80 |   PICP95 |   MPIW80 |   MPIW95 |   IS80 |   IS95 |
|:--------------------|---------:|---------:|---------:|---------:|---------:|-------:|-------:|
| Persistence+CP      |    0.517 |    0.821 |    0.958 |     56   |    104   |   86   |  130   |
| Persistence+ACI     |    0.5   |    0.802 |    0.951 |     54   |    102   |   85.3 |  132   |
| EKF+CP              |    0.524 |    0.828 |    0.96  |     48.5 |     90   |   73.2 |  117   |
| EKF+ACI             |    0.5   |    0.802 |    0.952 |     46.2 |     87.4 |   71.7 |  112   |
| UKF+CP              |    0.523 |    0.825 |    0.959 |     48.3 |     89.1 |   72.7 |  116   |
| UKF+ACI             |    0.501 |    0.802 |    0.951 |     46.2 |     88.2 |   71.4 |  112   |
| BNN-BBB+CP          |    0.526 |    0.818 |    0.96  |     43.5 |     78.4 |   65.1 |   99.8 |
| BNN-BBB+ACI         |    0.5   |    0.8   |    0.95  |     42.5 |     76.3 |   64.7 |   99.5 |
| DeepEnsemble+CP     |    0.522 |    0.823 |    0.96  |     42   |     74.2 |   61.9 |   93.5 |
| DeepEnsemble+ACI    |    0.501 |    0.801 |    0.951 |     40.7 |     72.5 |   61.6 |   94   |
| LSTM-Gauss+CP       |    0.523 |    0.823 |    0.958 |     42.6 |     75.8 |   63   |   96.2 |
| LSTM-Gauss+ACI      |    0.501 |    0.801 |    0.95  |     41.3 |     75.5 |   62.8 |   97.5 |
| MC-Dropout+CP       |    0.52  |    0.821 |    0.959 |     42.7 |     74.6 |   62.2 |   93.2 |
| MC-Dropout+ACI      |    0.5   |    0.801 |    0.95  |     41.4 |     73.5 |   62.2 |   94.2 |
| Transformer-MDN+CP  |    0.521 |    0.821 |    0.958 |     42.8 |     76   |   63.4 |   96.8 |
| Transformer-MDN+ACI |    0.5   |    0.801 |    0.95  |     41.6 |     75.2 |   63   |   97.1 |

## 2.2 Results, 60-min horizon (all test origins pooled, n = 28126)

Native predictive distributions:

| model           |   RMSE |   MAE |   MARD |   EGA_A |   EGA_DE |   NLL |   CRPS |   CalErr_MAE |   PICP50 |   PICP80 |   PICP95 |   MPIW95 |   IS95 |
|:----------------|-------:|------:|-------:|--------:|---------:|------:|-------:|-------------:|---------:|---------:|---------:|---------:|-------:|
| Persistence     |   38.3 |  28.2 |   19   |    65.5 |     2.42 |  5.07 |   21   |      0.0378  |    0.61  |    0.847 |    0.95  |      162 |    206 |
| EKF             |   35.7 |  26.5 |   17.1 |    68.5 |     3.73 |  4.99 |   19.3 |      0.0602  |    0.618 |    0.881 |    0.964 |      158 |    189 |
| UKF             |   35.1 |  26.2 |   17.4 |    68.3 |     3.78 |  4.98 |   19   |      0.0413  |    0.589 |    0.866 |    0.96  |      150 |    186 |
| BNN-BBB         |   31.5 |  22.9 |   15.5 |    73.6 |     3.05 |  4.79 |   16.6 |      0.0203  |    0.55  |    0.827 |    0.944 |      117 |    161 |
| DeepEnsemble    |   30.6 |  22.3 |   15.4 |    74   |     2.94 |  4.74 |   16.1 |      0.0248  |    0.556 |    0.842 |    0.952 |      118 |    153 |
| LSTM-Gauss      |   30.8 |  22.4 |   15.3 |    74   |     2.87 |  4.76 |   16.2 |      0.0179  |    0.545 |    0.831 |    0.943 |      115 |    157 |
| MC-Dropout      |   30.8 |  22.5 |   15.4 |    74.1 |     2.99 |  4.74 |   16.2 |      0.0212  |    0.56  |    0.843 |    0.953 |      120 |    154 |
| Transformer-MDN |   30.8 |  22.3 |   15.3 |    74.2 |     2.79 |  4.7  |   16.1 |      0.00354 |    0.498 |    0.785 |    0.936 |      109 |    151 |

Interval-only metrics after conformal recalibration (split CP / ACI):

| model               |   PICP50 |   PICP80 |   PICP95 |   MPIW80 |   MPIW95 |   IS80 |   IS95 |
|:--------------------|---------:|---------:|---------:|---------:|---------:|-------:|-------:|
| Persistence+CP      |    0.515 |    0.816 |    0.956 |     94   |      166 |    141 |    207 |
| Persistence+ACI     |    0.498 |    0.801 |    0.95  |     92.4 |      177 |    142 |    221 |
| EKF+CP              |    0.515 |    0.821 |    0.957 |     85.9 |      149 |    125 |    187 |
| EKF+ACI             |    0.5   |    0.801 |    0.951 |     84.3 |      155 |    125 |    194 |
| UKF+CP              |    0.519 |    0.819 |    0.957 |     85.7 |      147 |    123 |    185 |
| UKF+ACI             |    0.502 |    0.802 |    0.951 |     84.1 |      157 |    123 |    196 |
| BNN-BBB+CP          |    0.521 |    0.819 |    0.96  |     74.6 |      131 |    108 |    163 |
| BNN-BBB+ACI         |    0.5   |    0.8   |    0.95  |     72.2 |      131 |    109 |    169 |
| DeepEnsemble+CP     |    0.522 |    0.821 |    0.96  |     72.4 |      125 |    104 |    154 |
| DeepEnsemble+ACI    |    0.501 |    0.802 |    0.95  |     70.3 |      125 |    104 |    160 |
| LSTM-Gauss+CP       |    0.524 |    0.824 |    0.958 |     73.7 |      126 |    105 |    158 |
| LSTM-Gauss+ACI      |    0.501 |    0.802 |    0.95  |     71.2 |      128 |    106 |    165 |
| MC-Dropout+CP       |    0.52  |    0.821 |    0.959 |     73.2 |      126 |    105 |    155 |
| MC-Dropout+ACI      |    0.501 |    0.801 |    0.95  |     71.1 |      126 |    105 |    162 |
| Transformer-MDN+CP  |    0.522 |    0.817 |    0.959 |     72.2 |      126 |    106 |    156 |
| Transformer-MDN+ACI |    0.501 |    0.802 |    0.95  |     70.2 |      126 |    106 |    163 |

![](figures/06_reliability.png)

![](figures/06_coverage_width.png)

## 3. Patient-level means with 95% bootstrap CI, 30 min (D22)

| model           | CRPS              | CalErr_MAE              | IS95              | MAE               | MPIW95            | NLL               | PICP95               | RMSE              |
|:----------------|:------------------|:------------------------|:------------------|:------------------|:------------------|:------------------|:---------------------|:------------------|
| BNN-BBB         | 9.81 [9.24, 10.4] | 0.0458 [0.0373, 0.0552] | 99.4 [92.4, 107]  | 13.4 [12.6, 14.2] | 73 [71, 75.2]     | 4.26 [4.19, 4.32] | 0.949 [0.941, 0.958] | 19.1 [17.8, 20.5] |
| DeepEnsemble    | 9.43 [8.85, 10]   | 0.043 [0.0356, 0.0517]  | 93.2 [87.2, 99.4] | 12.9 [12.1, 13.8] | 71.6 [69.3, 74.1] | 4.19 [4.13, 4.25] | 0.955 [0.948, 0.963] | 18.4 [17.1, 19.8] |
| EKF             | 11 [10.3, 11.6]   | 0.0636 [0.0546, 0.0742] | 118 [108, 129]    | 14.5 [13.6, 15.4] | 91.8 [85.5, 99.1] | 4.45 [4.38, 4.53] | 0.963 [0.954, 0.971] | 20.7 [19.1, 22.4] |
| LSTM-Gauss      | 9.52 [8.98, 10.1] | 0.0392 [0.0319, 0.0479] | 95.9 [89.6, 102]  | 13 [12.2, 13.8]   | 70 [67.7, 72.5]   | 4.22 [4.16, 4.28] | 0.947 [0.94, 0.955]  | 18.6 [17.3, 19.9] |
| MC-Dropout      | 9.54 [9, 10.1]    | 0.0445 [0.0354, 0.0558] | 93.2 [87.9, 98.8] | 13.1 [12.3, 13.9] | 74.4 [72, 77]     | 4.2 [4.15, 4.26]  | 0.958 [0.952, 0.965] | 18.5 [17.3, 19.8] |
| Persistence     | 12.7 [12, 13.5]   | 0.0502 [0.0425, 0.0581] | 130 [122, 139]    | 16.8 [15.8, 17.9] | 101 [101, 101]    | 4.58 [4.52, 4.64] | 0.952 [0.941, 0.963] | 23.2 [21.7, 24.8] |
| Transformer-MDN | 9.52 [8.87, 10.2] | 0.028 [0.0212, 0.035]   | 94.4 [87.2, 102]  | 13.1 [12.2, 14]   | 66 [64.1, 68.1]   | 4.15 [4.08, 4.23] | 0.936 [0.928, 0.944] | 18.7 [17.4, 20.2] |
| UKF             | 10.9 [10.2, 11.6] | 0.0559 [0.0462, 0.0663] | 116 [107, 126]    | 14.6 [13.7, 15.5] | 89 [82.1, 96.5]   | 4.45 [4.37, 4.52] | 0.959 [0.95, 0.968]  | 20.5 [19, 22.2]   |

## 3. Patient-level means with 95% bootstrap CI, 60 min (D22)

| model           | CRPS              | CalErr_MAE              | IS95           | MAE               | MPIW95         | NLL               | PICP95               | RMSE              |
|:----------------|:------------------|:------------------------|:---------------|:------------------|:---------------|:------------------|:---------------------|:------------------|
| BNN-BBB         | 16.6 [15.7, 17.6] | 0.0518 [0.0404, 0.0655] | 162 [150, 175] | 22.9 [21.6, 24.3] | 117 [114, 120] | 4.79 [4.72, 4.86] | 0.943 [0.934, 0.953] | 31.4 [29.6, 33.3] |
| DeepEnsemble    | 16.1 [15.2, 17.1] | 0.049 [0.041, 0.0579]   | 153 [144, 164] | 22.3 [21, 23.8]   | 118 [115, 121] | 4.74 [4.68, 4.8]  | 0.952 [0.946, 0.959] | 30.5 [28.7, 32.3] |
| EKF             | 19.3 [18.2, 20.6] | 0.0721 [0.0581, 0.087]  | 190 [179, 201] | 26.5 [24.9, 28.3] | 159 [149, 171] | 4.99 [4.93, 5.04] | 0.965 [0.956, 0.974] | 35.5 [33.2, 37.8] |
| LSTM-Gauss      | 16.2 [15.3, 17.2] | 0.0467 [0.0378, 0.0579] | 158 [147, 168] | 22.4 [21.1, 23.8] | 115 [112, 118] | 4.76 [4.7, 4.83]  | 0.943 [0.936, 0.95]  | 30.7 [28.9, 32.5] |
| MC-Dropout      | 16.3 [15.4, 17.2] | 0.05 [0.0392, 0.0647]   | 155 [145, 165] | 22.5 [21.3, 23.9] | 120 [117, 123] | 4.75 [4.69, 4.81] | 0.953 [0.946, 0.96]  | 30.7 [29.1, 32.6] |
| Persistence     | 21 [19.8, 22.4]   | 0.0421 [0.0351, 0.0492] | 207 [193, 223] | 28.2 [26.4, 30.1] | 162 [162, 162] | 5.07 [5.01, 5.13] | 0.949 [0.935, 0.961] | 38.1 [35.6, 40.7] |
| Transformer-MDN | 16.1 [15.1, 17.2] | 0.0364 [0.0269, 0.0476] | 151 [141, 162] | 22.4 [20.9, 23.9] | 109 [107, 112] | 4.69 [4.63, 4.77] | 0.936 [0.926, 0.946] | 30.7 [28.8, 32.7] |
| UKF             | 19.1 [17.9, 20.3] | 0.0585 [0.0445, 0.072]  | 186 [177, 195] | 26.3 [24.6, 28.1] | 151 [139, 163] | 4.98 [4.92, 5.04] | 0.961 [0.951, 0.97]  | 34.9 [32.8, 37.2] |

## 4. Paired Wilcoxon signed-rank tests over the 12 patients (selected pairs, D22)

|   horizon_min | metric   | model_a      | model_b         |   median_diff |   a_better_in |   p_value |
|--------------:|:---------|:-------------|:----------------|--------------:|--------------:|----------:|
|            30 | CRPS     | Persistence  | EKF             |         1.29  |             0 |  0.000488 |
|            30 | CRPS     | Persistence  | UKF             |         1.4   |             0 |  0.000488 |
|            30 | CRPS     | Persistence  | BNN-BBB         |         2.75  |             0 |  0.000488 |
|            30 | CRPS     | Persistence  | DeepEnsemble    |         3.1   |             0 |  0.000488 |
|            30 | CRPS     | Persistence  | LSTM-Gauss      |         3.02  |             0 |  0.000488 |
|            30 | CRPS     | Persistence  | MC-Dropout      |         3.1   |             0 |  0.000488 |
|            30 | CRPS     | Persistence  | Transformer-MDN |         3.04  |             0 |  0.000488 |
|            30 | CRPS     | EKF          | BNN-BBB         |         1.21  |             0 |  0.000488 |
|            30 | CRPS     | EKF          | DeepEnsemble    |         1.56  |             0 |  0.000488 |
|            30 | CRPS     | EKF          | LSTM-Gauss      |         1.49  |             0 |  0.000488 |
|            30 | CRPS     | EKF          | MC-Dropout      |         1.42  |             0 |  0.000488 |
|            30 | CRPS     | EKF          | Transformer-MDN |         1.48  |             0 |  0.000488 |
|            30 | CRPS     | UKF          | BNN-BBB         |         1.06  |             0 |  0.000488 |
|            30 | CRPS     | UKF          | DeepEnsemble    |         1.46  |             0 |  0.000488 |
|            30 | CRPS     | UKF          | LSTM-Gauss      |         1.4   |             0 |  0.000488 |
|            30 | CRPS     | UKF          | MC-Dropout      |         1.37  |             0 |  0.000488 |
|            30 | CRPS     | UKF          | Transformer-MDN |         1.38  |             0 |  0.000488 |
|            30 | CRPS     | BNN-BBB      | DeepEnsemble    |         0.364 |             0 |  0.000488 |
|            30 | CRPS     | BNN-BBB      | MC-Dropout      |         0.225 |             0 |  0.000488 |
|            30 | CRPS     | BNN-BBB      | LSTM-Gauss      |         0.313 |             1 |  0.000977 |
|            30 | CRPS     | BNN-BBB      | Transformer-MDN |         0.295 |             1 |  0.00146  |
|            30 | CRPS     | DeepEnsemble | MC-Dropout      |        -0.059 |            11 |  0.00488  |
|            30 | CRPS     | DeepEnsemble | LSTM-Gauss      |        -0.101 |            10 |  0.00684  |
|            30 | IS95     | Persistence  | BNN-BBB         |        34.3   |             0 |  0.000488 |
|            30 | IS95     | Persistence  | DeepEnsemble    |        36.8   |             0 |  0.000488 |
|            30 | IS95     | Persistence  | LSTM-Gauss      |        33.9   |             0 |  0.000488 |
|            30 | IS95     | Persistence  | MC-Dropout      |        36.9   |             0 |  0.000488 |
|            30 | IS95     | Persistence  | Transformer-MDN |        38.9   |             0 |  0.000488 |
|            30 | IS95     | EKF          | BNN-BBB         |        17.6   |             0 |  0.000488 |
|            30 | IS95     | EKF          | DeepEnsemble    |        20.3   |             0 |  0.000488 |
|            30 | IS95     | EKF          | LSTM-Gauss      |        18.8   |             0 |  0.000488 |
|            30 | IS95     | EKF          | MC-Dropout      |        20.4   |             0 |  0.000488 |
|            30 | IS95     | EKF          | Transformer-MDN |        21     |             0 |  0.000488 |
|            30 | IS95     | UKF          | BNN-BBB         |        16.2   |             0 |  0.000488 |
|            30 | IS95     | UKF          | DeepEnsemble    |        18.9   |             0 |  0.000488 |
|            30 | IS95     | UKF          | LSTM-Gauss      |        16.9   |             0 |  0.000488 |
|            30 | IS95     | UKF          | MC-Dropout      |        18.5   |             0 |  0.000488 |
|            30 | IS95     | UKF          | Transformer-MDN |        20.4   |             0 |  0.000488 |
|            30 | IS95     | BNN-BBB      | DeepEnsemble    |         6.26  |             0 |  0.000488 |
|            30 | IS95     | BNN-BBB      | MC-Dropout      |         5.29  |             0 |  0.000488 |
|            30 | IS95     | BNN-BBB      | Transformer-MDN |         4.03  |             0 |  0.000488 |
|            30 | IS95     | DeepEnsemble | LSTM-Gauss      |        -2.39  |            12 |  0.000488 |
|            30 | IS95     | LSTM-Gauss   | MC-Dropout      |         2.83  |             2 |  0.00244  |
|            30 | IS95     | BNN-BBB      | LSTM-Gauss      |         3.77  |             2 |  0.00488  |
|            30 | IS95     | Persistence  | UKF             |        16.4   |             2 |  0.0161   |
|            30 | IS95     | EKF          | UKF             |         1.26  |             3 |  0.021    |
|            30 | IS95     | Persistence  | EKF             |        15     |             3 |  0.0342   |
|            30 | NLL      | Persistence  | BNN-BBB         |         0.339 |             0 |  0.000488 |
|            30 | NLL      | Persistence  | DeepEnsemble    |         0.389 |             0 |  0.000488 |
|            30 | NLL      | Persistence  | LSTM-Gauss      |         0.357 |             0 |  0.000488 |
|            30 | NLL      | Persistence  | MC-Dropout      |         0.383 |             0 |  0.000488 |
|            30 | NLL      | Persistence  | Transformer-MDN |         0.443 |             0 |  0.000488 |
|            30 | NLL      | EKF          | BNN-BBB         |         0.172 |             0 |  0.000488 |
|            30 | NLL      | EKF          | DeepEnsemble    |         0.224 |             0 |  0.000488 |
|            30 | NLL      | EKF          | LSTM-Gauss      |         0.192 |             0 |  0.000488 |
|            30 | NLL      | EKF          | MC-Dropout      |         0.215 |             0 |  0.000488 |
|            30 | NLL      | EKF          | Transformer-MDN |         0.243 |             0 |  0.000488 |
|            30 | NLL      | UKF          | BNN-BBB         |         0.16  |             0 |  0.000488 |
|            30 | NLL      | UKF          | DeepEnsemble    |         0.218 |             0 |  0.000488 |
|            30 | NLL      | UKF          | LSTM-Gauss      |         0.193 |             0 |  0.000488 |

(`a_better_in` = number of patients for which model_a has the lower value; full table in 06_wilcoxon.csv)

## 5. By glycaemic range (D10), 30 min — RMSE / PICP95 / n

| model           |   180-250 |   54-70 |   70-180 |   <54 |   >250 |
|:----------------|----------:|--------:|---------:|------:|-------:|
| BNN-BBB         |      21.1 |    15.7 |     16.5 |  23.5 |   28.4 |
| DeepEnsemble    |      20.1 |    16.2 |     16.3 |  24.4 |   26.9 |
| EKF             |      22.8 |    14.4 |     17.4 |  21.1 |   34.2 |
| LSTM-Gauss      |      20.3 |    16.3 |     16.2 |  23.8 |   27.8 |
| MC-Dropout      |      20.1 |    15.9 |     16.3 |  24.0 |   27.7 |
| Persistence     |      25.8 |    15.4 |     21.4 |  18.0 |   29.5 |
| Transformer-MDN |      20.2 |    15.1 |     16.8 |  22.2 |   27.0 |
| UKF             |      22.5 |    15.4 |     17.2 |  22.6 |   34.2 |

| model           |   180-250 |   54-70 |   70-180 |   <54 |   >250 |
|:----------------|----------:|--------:|---------:|------:|-------:|
| BNN-BBB         |      0.94 |    0.97 |     0.96 |  0.94 |   0.91 |
| DeepEnsemble    |      0.95 |    0.98 |     0.96 |  0.92 |   0.93 |
| EKF             |      0.96 |    0.97 |     0.97 |  0.91 |   0.95 |
| LSTM-Gauss      |      0.94 |    0.97 |     0.95 |  0.90 |   0.92 |
| MC-Dropout      |      0.95 |    0.98 |     0.96 |  0.93 |   0.93 |
| Persistence     |      0.93 |    0.99 |     0.96 |  0.99 |   0.92 |
| Transformer-MDN |      0.94 |    0.85 |     0.94 |  0.70 |   0.91 |
| UKF             |      0.96 |    0.97 |     0.96 |  0.87 |   0.94 |

| model           |   180-250 |   54-70 |   70-180 |   <54 |   >250 |
|:----------------|----------:|--------:|---------:|------:|-------:|
| BNN-BBB         |      7514 |     666 |    17344 |    87 |   2515 |
| DeepEnsemble    |      7514 |     666 |    17344 |    87 |   2515 |
| EKF             |      7514 |     666 |    17344 |    87 |   2515 |
| LSTM-Gauss      |      7514 |     666 |    17344 |    87 |   2515 |
| MC-Dropout      |      7514 |     666 |    17344 |    87 |   2515 |
| Persistence     |      7514 |     666 |    17344 |    87 |   2515 |
| Transformer-MDN |      7514 |     666 |    17344 |    87 |   2515 |
| UKF             |      7514 |     666 |    17344 |    87 |   2515 |

## 5. By glycaemic range (D10), 60 min — RMSE / PICP95 / n

| model           |   180-250 |   54-70 |   70-180 |   <54 |   >250 |
|:----------------|----------:|--------:|---------:|------:|-------:|
| BNN-BBB         |      33.6 |    34.9 |     26.0 |  42.6 |   51.6 |
| DeepEnsemble    |      32.1 |    34.3 |     26.0 |  44.4 |   48.5 |
| EKF             |      39.0 |    31.3 |     26.1 |  39.1 |   68.4 |
| LSTM-Gauss      |      32.6 |    33.6 |     25.7 |  44.4 |   50.0 |
| MC-Dropout      |      32.6 |    34.3 |     25.6 |  43.0 |   50.7 |
| Persistence     |      41.4 |    34.5 |     34.8 |  40.4 |   50.1 |
| Transformer-MDN |      31.9 |    32.3 |     26.5 |  44.2 |   49.1 |
| UKF             |      37.1 |    35.5 |     26.4 |  44.8 |   66.9 |

| model           |   180-250 |   54-70 |   70-180 |   <54 |   >250 |
|:----------------|----------:|--------:|---------:|------:|-------:|
| BNN-BBB         |      0.92 |    0.95 |     0.97 |  0.88 |   0.84 |
| DeepEnsemble    |      0.94 |    0.95 |     0.97 |  0.86 |   0.88 |
| EKF             |      0.95 |    0.99 |     0.98 |  0.94 |   0.88 |
| LSTM-Gauss      |      0.93 |    0.93 |     0.96 |  0.83 |   0.86 |
| MC-Dropout      |      0.93 |    0.95 |     0.97 |  0.84 |   0.87 |
| Persistence     |      0.93 |    0.95 |     0.97 |  0.95 |   0.88 |
| Transformer-MDN |      0.93 |    0.84 |     0.96 |  0.54 |   0.84 |
| UKF             |      0.94 |    0.97 |     0.98 |  0.83 |   0.87 |

| model           |   180-250 |   54-70 |   70-180 |   <54 |   >250 |
|:----------------|----------:|--------:|---------:|------:|-------:|
| BNN-BBB         |      7508 |     684 |    17340 |    81 |   2513 |
| DeepEnsemble    |      7508 |     684 |    17340 |    81 |   2513 |
| EKF             |      7508 |     684 |    17340 |    81 |   2513 |
| LSTM-Gauss      |      7508 |     684 |    17340 |    81 |   2513 |
| MC-Dropout      |      7508 |     684 |    17340 |    81 |   2513 |
| Persistence     |      7508 |     684 |    17340 |    81 |   2513 |
| Transformer-MDN |      7508 |     684 |    17340 |    81 |   2513 |
| UKF             |      7508 |     684 |    17340 |    81 |   2513 |

![](figures/06_coverage_by_stratum.png)

## 5h. Hypoglycaemia (targets < 70 mg/dL) and hypo-risk forecasting

Coverage/RMSE among targets < 70 mg/dL; hypo risk p = P(G(t+h) < 70) from each predictive distribution, scored with the Brier score (proper), AUROC, and sensitivity / false-alarm rate / PPV of an alarm at p ≥ 0.5. CIs: patient-level bootstrap (D22).

**30 min** (n = 753 hypo targets from 12 patients)

| model           | PICP95 (<70) [95% CI]   |   RMSE_lt70 | Brier [95% CI]          |   AUROC |   sens_at_p50 |   false_alarm_rate_at_p50 |   PPV_at_p50 |
|:----------------|:------------------------|------------:|:------------------------|--------:|--------------:|--------------------------:|-------------:|
| Persistence     | 0.99 [0.98, 1.00]       |        15.8 | 0.0214 [0.0152, 0.0278] |   0.975 |         0.604 |                   0.0129  |        0.563 |
| EKF             | 0.97 [0.94, 0.99]       |        15.3 | 0.0153 [0.0100, 0.0208] |   0.983 |         0.444 |                   0.0065  |        0.652 |
| UKF             | 0.96 [0.93, 0.98]       |        16.4 | 0.0157 [0.0103, 0.0212] |   0.983 |         0.376 |                   0.00566 |        0.646 |
| BNN-BBB         | 0.97 [0.95, 0.98]       |        16.8 | 0.0149 [0.0100, 0.0199] |   0.985 |         0.394 |                   0.00504 |        0.683 |
| DeepEnsemble    | 0.97 [0.96, 0.99]       |        17.3 | 0.0146 [0.0096, 0.0198] |   0.985 |         0.376 |                   0.00468 |        0.689 |
| LSTM-Gauss      | 0.96 [0.94, 0.98]       |        17.4 | 0.0147 [0.0096, 0.0201] |   0.985 |         0.364 |                   0.00457 |        0.687 |
| MC-Dropout      | 0.97 [0.95, 0.99]       |        17.1 | 0.0146 [0.0096, 0.0198] |   0.985 |         0.38  |                   0.00413 |        0.717 |
| Transformer-MDN | 0.84 [0.76, 0.91]       |        16   | 0.0132 [0.0088, 0.0180] |   0.986 |         0.583 |                   0.0069  |        0.699 |

**60 min** (n = 765 hypo targets from 12 patients)

| model           | PICP95 (<70) [95% CI]   |   RMSE_lt70 | Brier [95% CI]          |   AUROC |   sens_at_p50 |   false_alarm_rate_at_p50 |   PPV_at_p50 |
|:----------------|:------------------------|------------:|:------------------------|--------:|--------------:|--------------------------:|-------------:|
| Persistence     | 0.95 [0.93, 0.98]       |        35.2 | 0.0350 [0.0253, 0.0451] |   0.91  |        0.376  |                   0.019   |        0.356 |
| EKF             | 0.98 [0.96, 1.00]       |        32.3 | 0.0235 [0.0145, 0.0332] |   0.943 |        0.0549 |                   0.00314 |        0.328 |
| UKF             | 0.96 [0.92, 0.99]       |        36.6 | 0.0234 [0.0145, 0.0329] |   0.934 |        0.0353 |                   0.00285 |        0.257 |
| BNN-BBB         | 0.95 [0.91, 0.98]       |        35.8 | 0.0217 [0.0144, 0.0295] |   0.943 |        0.107  |                   0.00318 |        0.485 |
| DeepEnsemble    | 0.94 [0.89, 0.98]       |        35.5 | 0.0207 [0.0133, 0.0287] |   0.948 |        0.108  |                   0.00201 |        0.601 |
| LSTM-Gauss      | 0.92 [0.85, 0.97]       |        34.9 | 0.0207 [0.0133, 0.0291] |   0.947 |        0.129  |                   0.00205 |        0.639 |
| MC-Dropout      | 0.94 [0.89, 0.98]       |        35.3 | 0.0206 [0.0132, 0.0288] |   0.948 |        0.0928 |                   0.00154 |        0.628 |
| Transformer-MDN | 0.81 [0.70, 0.90]       |        33.8 | 0.0194 [0.0124, 0.0273] |   0.952 |        0.252  |                   0.00512 |        0.58  |

Per patient, 60 min: number of hypo targets and 95% coverage among them

|   pid |    n |   n_lt54 |   n_lt70 |
|------:|-----:|---------:|---------:|
|   540 | 2615 |        7 |      114 |
|   544 | 2537 |        0 |       28 |
|   552 | 1980 |        8 |       63 |
|   559 | 2063 |       13 |       52 |
|   563 | 2497 |        0 |       13 |
|   567 | 1930 |        6 |      177 |
|   570 | 2386 |        0 |        9 |
|   575 | 2293 |       32 |      124 |
|   584 | 2065 |        0 |       12 |
|   588 | 2679 |        0 |        3 |
|   591 | 2638 |       14 |      122 |
|   596 | 2443 |        1 |       48 |

|    pid |   BNN-BBB |   DeepEnsemble |   EKF |   LSTM-Gauss |   MC-Dropout |   Persistence |   Transformer-MDN |   UKF |
|-------:|----------:|---------------:|------:|-------------:|-------------:|--------------:|------------------:|------:|
| 540.00 |      0.96 |           0.97 |  1.00 |         0.95 |         0.99 |          0.95 |              0.82 |  1.00 |
| 544.00 |      0.93 |           0.93 |  0.93 |         0.93 |         0.93 |          1.00 |              0.93 |  0.93 |
| 552.00 |      0.90 |           0.94 |  0.97 |         0.94 |         0.90 |          0.90 |              0.68 |  0.97 |
| 559.00 |      1.00 |           0.94 |  1.00 |         0.90 |         0.96 |          1.00 |              0.90 |  1.00 |
| 563.00 |      1.00 |           1.00 |  1.00 |         1.00 |         1.00 |          1.00 |              0.92 |  0.85 |
| 567.00 |      0.99 |           0.99 |  1.00 |         1.00 |         0.99 |          1.00 |              0.97 |  1.00 |
| 570.00 |      1.00 |           1.00 |  1.00 |         0.78 |         0.89 |          1.00 |              0.78 |  0.89 |
| 575.00 |      0.94 |           0.93 |  0.95 |         0.91 |         0.94 |          0.91 |              0.82 |  0.88 |
| 584.00 |      0.92 |           1.00 |  1.00 |         1.00 |         1.00 |          1.00 |              0.33 |  1.00 |
| 588.00 |      1.00 |           1.00 |  1.00 |         1.00 |         1.00 |          1.00 |              0.67 |  1.00 |
| 591.00 |      0.87 |           0.83 |  1.00 |         0.77 |         0.83 |          0.93 |              0.60 |  0.95 |
| 596.00 |      0.94 |           0.92 |  0.92 |         0.88 |         0.92 |          0.90 |              0.79 |  0.92 |

## 6. Per patient, 30 min — RMSE and CRPS

|   pid |   BNN-BBB |   DeepEnsemble |   EKF |   LSTM-Gauss |   MC-Dropout |   Persistence |   Transformer-MDN |   UKF |
|------:|----------:|---------------:|------:|-------------:|-------------:|--------------:|------------------:|------:|
| 540.0 |      20.5 |           20.0 |  22.6 |         20.0 |         20.3 |          27.8 |              20.4 |  22.5 |
| 544.0 |      17.2 |           16.7 |  17.0 |         17.1 |         16.8 |          22.3 |              16.7 |  16.8 |
| 552.0 |      16.9 |           16.2 |  17.3 |         16.3 |         16.2 |          20.8 |              16.6 |  17.3 |
| 559.0 |      17.6 |           17.3 |  21.0 |         17.7 |         17.4 |          23.2 |              17.4 |  21.1 |
| 563.0 |      19.0 |           18.1 |  22.1 |         18.2 |         18.2 |          20.9 |              18.2 |  22.3 |
| 567.0 |      20.1 |           19.4 |  20.6 |         19.7 |         19.8 |          27.5 |              20.7 |  20.5 |
| 570.0 |      16.1 |           15.1 |  17.7 |         15.5 |         15.7 |          18.1 |              15.2 |  17.7 |
| 575.0 |      23.7 |           22.9 |  26.7 |         23.1 |         22.3 |          25.6 |              23.1 |  26.3 |
| 584.0 |      22.9 |           22.0 |  22.8 |         21.9 |         22.0 |          24.9 |              22.8 |  22.6 |
| 588.0 |      17.6 |           17.2 |  19.0 |         17.5 |         17.5 |          21.9 |              17.3 |  19.0 |
| 591.0 |      20.8 |           20.3 |  23.4 |         20.3 |         20.4 |          24.7 |              20.5 |  23.0 |
| 596.0 |      16.2 |           15.5 |  17.6 |         15.5 |         15.6 |          21.3 |              15.8 |  17.4 |

|   pid |   BNN-BBB |   DeepEnsemble |   EKF |   LSTM-Gauss |   MC-Dropout |   Persistence |   Transformer-MDN |   UKF |
|------:|----------:|---------------:|------:|-------------:|-------------:|--------------:|------------------:|------:|
| 540.0 |      11.0 |           10.7 |  12.3 |         10.7 |         10.8 |          15.2 |              10.7 |  12.2 |
| 544.0 |       8.8 |            8.6 |   9.2 |          8.8 |          8.7 |          12.3 |               8.6 |   8.9 |
| 552.0 |       9.1 |            8.6 |   9.6 |          8.7 |          8.7 |          11.6 |               8.7 |   9.6 |
| 559.0 |       9.0 |            8.8 |  11.7 |          9.1 |          8.9 |          12.6 |               8.6 |  11.7 |
| 563.0 |       9.8 |            9.2 |  10.9 |          9.3 |          9.3 |          11.6 |               9.3 |  10.8 |
| 567.0 |      10.1 |            9.7 |  10.7 |          9.9 |          9.9 |          14.8 |              10.3 |  10.7 |
| 570.0 |       8.5 |            7.9 |  10.0 |          8.1 |          8.4 |          10.4 |               7.8 |  10.0 |
| 575.0 |      10.8 |           10.4 |  12.5 |         10.5 |         10.3 |          13.6 |              10.4 |  12.7 |
| 584.0 |      11.8 |           11.3 |  12.3 |         11.2 |         11.3 |          13.4 |              11.7 |  12.1 |
| 588.0 |       9.3 |            9.1 |  10.6 |          9.2 |          9.2 |          12.0 |               9.2 |  10.7 |
| 591.0 |      11.0 |           10.7 |  12.3 |         10.7 |         10.7 |          13.5 |              10.8 |  12.0 |
| 596.0 |       8.4 |            8.1 |   9.3 |          8.1 |          8.1 |          11.8 |               8.1 |   9.3 |

## 6. Per patient, 60 min — RMSE and CRPS

|   pid |   BNN-BBB |   DeepEnsemble |   EKF |   LSTM-Gauss |   MC-Dropout |   Persistence |   Transformer-MDN |   UKF |
|------:|----------:|---------------:|------:|-------------:|-------------:|--------------:|------------------:|------:|
| 540.0 |      36.4 |           36.1 |  43.7 |         36.0 |         36.0 |          46.8 |              36.4 |  42.9 |
| 544.0 |      28.4 |           28.1 |  28.5 |         28.5 |         28.0 |          37.6 |              28.4 |  28.7 |
| 552.0 |      29.4 |           28.4 |  31.9 |         28.3 |         28.6 |          34.3 |              28.8 |  31.5 |
| 559.0 |      29.4 |           29.3 |  38.3 |         30.1 |         29.7 |          39.5 |              29.3 |  37.6 |
| 563.0 |      31.2 |           29.1 |  34.9 |         29.3 |         29.7 |          34.0 |              29.0 |  33.9 |
| 567.0 |      34.1 |           33.2 |  37.3 |         33.4 |         33.4 |          45.5 |              34.3 |  36.8 |
| 570.0 |      27.8 |           26.0 |  33.5 |         26.8 |         27.9 |          29.9 |              25.7 |  32.8 |
| 575.0 |      34.1 |           33.1 |  39.7 |         33.7 |         32.7 |          38.5 |              33.0 |  39.7 |
| 584.0 |      37.2 |           35.8 |  38.0 |         35.5 |         36.3 |          40.1 |              36.3 |  37.4 |
| 588.0 |      29.7 |           29.2 |  33.3 |         29.5 |         29.4 |          35.8 |              29.7 |  33.1 |
| 591.0 |      32.3 |           31.6 |  36.6 |         31.3 |         31.5 |          38.9 |              31.8 |  34.9 |
| 596.0 |      26.6 |           25.7 |  29.7 |         25.6 |         25.8 |          35.9 |              25.9 |  29.6 |

|   pid |   BNN-BBB |   DeepEnsemble |   EKF |   LSTM-Gauss |   MC-Dropout |   Persistence |   Transformer-MDN |   UKF |
|------:|----------:|---------------:|------:|-------------:|-------------:|--------------:|------------------:|------:|
| 540.0 |      19.8 |           19.5 |  23.8 |         19.6 |         19.4 |          25.9 |              19.5 |  23.4 |
| 544.0 |      14.9 |           14.8 |  16.1 |         15.0 |         14.7 |          20.9 |              14.8 |  15.6 |
| 552.0 |      15.9 |           15.4 |  17.7 |         15.4 |         15.5 |          19.1 |              15.3 |  17.6 |
| 559.0 |      15.4 |           15.4 |  21.1 |         15.8 |         15.5 |          21.5 |              15.1 |  20.7 |
| 563.0 |      16.3 |           15.3 |  18.5 |         15.3 |         15.6 |          19.0 |              15.2 |  17.9 |
| 567.0 |      17.5 |           17.1 |  19.7 |         17.2 |         17.2 |          24.8 |              17.5 |  19.6 |
| 570.0 |      15.0 |           13.8 |  19.0 |         14.3 |         15.0 |          17.1 |              13.5 |  18.6 |
| 575.0 |      17.0 |           16.5 |  20.7 |         16.7 |         16.4 |          21.0 |              16.3 |  21.3 |
| 584.0 |      19.6 |           18.6 |  20.7 |         18.5 |         19.0 |          21.7 |              19.1 |  20.3 |
| 588.0 |      15.8 |           15.5 |  18.5 |         15.7 |         15.7 |          19.8 |              15.9 |  18.4 |
| 591.0 |      17.7 |           17.4 |  20.4 |         17.3 |         17.2 |          21.6 |              17.5 |  19.6 |
| 596.0 |      14.1 |           13.7 |  16.1 |         13.6 |         13.7 |          19.8 |              13.5 |  15.8 |

## 7. Computational cost (D23)

| model           |   n_params |    train_s |   step_ms |   forecast_ms |   lat_cpu_ms |   lat_gpu_ms |
|:----------------|-----------:|-----------:|----------:|--------------:|-------------:|-------------:|
| BNN-BBB         |   3.79e+04 | 286        |  nan      |       nan     |       152    |       382    |
| DeepEnsemble    |   2.62e+05 | 324        |  nan      |       nan     |        10.8  |         8.89 |
| EKF             |   9        |   1.2e+03  |    0.0193 |         0.301 |       nan    |       nan    |
| LSTM-Gauss      |   5.24e+04 |  58        |  nan      |       nan     |         1.6  |         1.35 |
| MC-Dropout      |   5.24e+04 |  79.9      |  nan      |       nan     |       126    |        50.5  |
| Transformer-MDN |   1.02e+05 |  64.5      |  nan      |       nan     |         2.09 |         1.39 |
| UKF             |   9        |   1.53e+03 |    0.0614 |         0.677 |       nan    |       nan    |

Twin: `train_s` = per-patient identification time (2 vCPU shared by two parallel fits); `step_ms` = one filter predict+update; `forecast_ms` = one 12-step forecast. DL: `train_s` on the GPU runtime for the global model; latency = batch-1, all stochastic passes/members. Clean idle-runtime latencies are in E07.

## 8. Digital-twin parameters and filter health

|   pid | model   | version   |   obj_end |   penalty |   nfev |      p1 |       SI |     c |   Gb |    R |        qG |        qQ |        qb |
|------:|:--------|:----------|----------:|----------:|-------:|--------:|---------:|------:|-----:|-----:|----------:|----------:|----------:|
|   540 | EKF     | v3        |      7.47 |  7.69e-05 |   3000 | 0.0147  | 0.00112  | 1.56  |  260 | 1    |  0.00146  |  9.09     |  1.35e-06 |
|   540 | UKF     | v3        |      7.46 |  8.16e-05 |    900 | 0.0152  | 0.00119  | 1.58  |  259 | 1    |  0.00123  |  8.03     |  1.18e-06 |
|   544 | EKF     | v3        |      7.58 |  0.00147  |   3000 | 0.0137  | 6.85e-06 | 2.19  |  195 | 1.42 |  1.32     |  1.02e-05 |  2.46e-05 |
|   544 | UKF     | v3        |      7.52 |  0.00134  |    900 | 0.00597 | 1.42e-05 | 1.79  |  122 | 1    | 11.4      |  6.39     |  2.88e-07 |
|   552 | EKF     | v3        |      7.39 |  3.99e-05 |   3000 | 0.0126  | 0.00136  | 1.64  |  195 | 1    |  1.14     | 82.8      |  0.00182  |
|   552 | UKF     | v3        |      7.4  |  4.94e-05 |    900 | 0.0143  | 0.00104  | 1.23  |  181 | 1    |  1.17     | 59.8      |  0.0111   |
|   559 | EKF     | v3        |      8.01 |  0.000268 |   3000 | 0.017   | 0.00355  | 2.82  |  204 | 1.08 |  1.16     | 42.1      |  0.00632  |
|   559 | UKF     | v3        |      8.02 |  0.000259 |    900 | 0.0201  | 0.0033   | 2.57  |  201 | 1.08 |  1.18     | 34.4      |  0.0137   |
|   563 | EKF     | v3        |      7.12 |  2.8e-05  |   3000 | 0.0114  | 0.000474 | 1.84  |  174 | 1    |  1.03     | 17.7      |  4.87e-08 |
|   563 | UKF     | v3        |      7.13 |  2.7e-05  |    900 | 0.0118  | 0.000576 | 1.79  |  167 | 1    |  1.03     | 17.8      |  6.75e-08 |
|   567 | EKF     | v3        |      7.4  |  0.000163 |   3000 | 0.00949 | 0.000171 | 1.42  |  227 | 1    |  0.000842 | 41.1      |  3.92e-06 |
|   567 | UKF     | v3        |      7.41 |  9.5e-05  |    900 | 0.00959 | 0.000265 | 1.43  |  227 | 1    |  0.000502 | 26.7      |  2.37e-06 |
|   570 | EKF     | v3        |      7.65 |  0.000466 |   3000 | 0.0137  | 0.000229 | 0.516 |  274 | 1.08 |  1.66     | 22.9      |  0.000204 |
|   570 | UKF     | v3        |      7.65 |  0.000491 |    900 | 0.0147  | 0.00021  | 0.499 |  271 | 1.08 |  1.75     | 20        |  0.00018  |
|   575 | EKF     | v3        |      7.59 |  9.83e-05 |   3000 | 0.0169  | 0.00202  | 2.03  |  193 | 1    |  1.05     | 41.3      |  0.00909  |
|   575 | UKF     | v3        |      7.63 |  0.000163 |    900 | 0.0235  | 0.00201  | 2.12  |  187 | 1    |  1.05     | 47.8      |  0.0158   |
|   584 | EKF     | v3        |      8.03 |  0.000372 |   3000 | 0.0164  | 0.000613 | 0.581 |  293 | 1    |  6.47     | 11        |  0.603    |
|   584 | UKF     | v3        |      8.04 |  0.000505 |    900 | 0.018   | 0.000731 | 0.369 |  257 | 1    |  8.64     | 13        |  0.967    |
|   588 | EKF     | v3        |      7.91 |  0.000281 |   3000 | 0.0254  | 0.00119  | 3.65  |  256 | 1    |  0.941    |  2.06     | 10.6      |
|   588 | UKF     | v3        |      7.9  |  0.000268 |    900 | 0.0263  | 0.0012   | 3.68  |  241 | 1    |  0.894    |  0.262    |  8.8      |
|   591 | EKF     | v3        |      7.71 |  0.000105 |   3000 | 0.0178  | 0.00117  | 2.65  |  221 | 1    |  1.05     | 60.3      |  0.00485  |
|   591 | UKF     | v3        |      7.72 |  9.76e-05 |    900 | 0.0179  | 0.00118  | 2.53  |  222 | 1    |  1.06     | 59.8      |  0.0355   |
|   596 | EKF     | v3        |      7.46 |  2.21e-05 |   3000 | 0.0115  | 0.00073  | 2.08  |  186 | 1    |  7.11     |  1.02e-05 |  5.4e-08  |
|   596 | UKF     | v3        |      7.59 |  0.000175 |    900 | 0.00665 | 0.000865 | 1.77  |  147 | 1    | 24.8      |  0.246    |  1.4e-07  |

Standardised innovations on the test split (ideal: mean 0, sd 1, white):

| model   |   pid |   innov_mean |   innov_sd |   lag1_acf |   ljungbox_p_lag12 |
|:--------|------:|-------------:|-----------:|-----------:|-------------------:|
| EKF     |   559 |      0.0344  |      0.759 |    -0.0891 |          5.05e-09  |
| UKF     |   559 |      0.0442  |      0.751 |    -0.078  |          6.77e-09  |
| EKF     |   563 |      0.095   |      1.65  |     0.0213 |          4.74e-138 |
| UKF     |   563 |      0.101   |      1.66  |     0.0217 |          5.9e-137  |
| EKF     |   570 |      0.0805  |      0.742 |     0.0483 |          2.22e-21  |
| UKF     |   570 |      0.0913  |      0.744 |     0.0569 |          3.65e-22  |
| EKF     |   575 |      0.0079  |      1.16  |     0.0957 |          9.46e-44  |
| UKF     |   575 |      0.0198  |      1.11  |     0.101  |          7.74e-37  |
| EKF     |   588 |      0.0372  |      0.735 |     0.187  |          4.61e-27  |
| UKF     |   588 |      0.0397  |      0.741 |     0.17   |          8.56e-25  |
| EKF     |   591 |      0.019   |      1.13  |     0.0217 |          1.22e-30  |
| UKF     |   591 |     -0.00424 |      1.15  |     0.0316 |          3.27e-29  |
| EKF     |   540 |      0.072   |      0.886 |     0.0222 |          0.0164    |
| UKF     |   540 |      0.0804  |      0.896 |     0.0265 |          0.01      |
| EKF     |   544 |     -0.0416  |      0.863 |     0.122  |          1.33e-30  |
| UKF     |   544 |      0.00344 |      0.773 |     0.287  |          6.39e-52  |
| EKF     |   552 |     -0.0121  |      0.818 |     0.117  |          6.44e-13  |
| UKF     |   552 |      0.0195  |      0.788 |     0.109  |          9.46e-12  |
| EKF     |   567 |      0.0153  |      0.887 |     0.169  |          1.61e-20  |
| UKF     |   567 |      0.00891 |      0.889 |     0.173  |          1.56e-20  |
| EKF     |   584 |      0.0284  |      0.937 |     0.164  |          4.94e-58  |
| UKF     |   584 |      0.0378  |      0.9   |     0.202  |          4.78e-59  |
| EKF     |   596 |      0.0158  |      0.915 |     0.281  |          4.21e-108 |
| UKF     |   596 |      0.0659  |      0.749 |     0.445  |          1.11e-137 |

## 9. Deep-learning training summary

History length selection (val NLL, D30): {'12': 1.0468863149483998, '24': 1.0763691465059917, '36': 1.1081554591655731} → **L = 12 steps**.

| model           | epochs               | best_val_nll                                                |   n_params |   train_s |
|:----------------|:---------------------|:------------------------------------------------------------|-----------:|----------:|
| LSTM-Gauss      | 23                   | 1.027088314294815                                           |      52358 |      58   |
| DeepEnsemble    | [23, 21, 28, 28, 24] | [1.027088314294815, 1.0271880825360615, 1.0300042728583019, |     261790 |     324   |
| MC-Dropout      | 29                   | 0.9991213381290436                                          |      52358 |      79.9 |
| BNN-BBB         | 30                   | 1.0815258026123047                                          |      37896 |     286   |
| Transformer-MDN | 16                   | 0.8643953800201416                                          |     102418 |      64.5 |

![](figures/06_example_forecasts.png)

## 10. Twin identification: unconstrained ML (v2) vs MAP with population priors (v3, D38–D39)

Same filters, data and origins; only the identification differs. v2 outputs are kept in `archive_twin_v2/`.

| twin     | model   |   horizon_min |   RMSE |   CRPS |   NLL |   PICP95 |   MPIW95 |   PICP95_lt54 |   RMSE_lt54 |
|:---------|:--------|--------------:|-------:|-------:|------:|---------:|---------:|--------------:|------------:|
| v2 (ML)  | EKF     |            30 |   20.8 |   10.9 |  4.44 |    0.959 |     89   |         0.908 |        19.1 |
| v2 (ML)  | EKF     |            60 |   35.8 |   19.3 |  4.98 |    0.959 |    155   |         0.951 |        34.6 |
| v2 (ML)  | UKF     |            30 |   32.5 |   15.4 |  4.86 |    0.958 |    150   |         0.908 |        19.6 |
| v2 (ML)  | UKF     |            60 |   44   |   23.3 |  5.21 |    0.96  |    211   |         0.926 |        36.9 |
| v3 (MAP) | EKF     |            30 |   20.9 |   11   |  4.45 |    0.962 |     91.6 |         0.908 |        21.1 |
| v3 (MAP) | EKF     |            60 |   35.7 |   19.3 |  4.99 |    0.964 |    158   |         0.938 |        39.1 |
| v3 (MAP) | UKF     |            30 |   20.7 |   10.9 |  4.45 |    0.958 |     88.6 |         0.874 |        22.6 |
| v3 (MAP) | UKF     |            60 |   35.1 |   19   |  4.98 |    0.96  |    150   |         0.827 |        44.8 |

## Execution log (E01_baseline) — what happened during the run and whether it affects results

All times = Colab runtime clock (UTC), 2026-12-01.

| Time | Event | Effect on results |
|---|---|---|
| 01:04 | Session start. The first version of cell 0 created a timestamped run folder; it was removed and replaced by the fixed `runs/E01_baseline` (single-copy policy). | None. |
| 01:05 | Data audit; the parser was validated against Marling & Bunescu 2020, Table 2. | — |
| ~01:07 | Compile and timing check (cell 4a) evaluated the twin objective on the **whole** series. It was used only to time numba compilation; its value is not used anywhere. Real fitting uses the fit split only (`fit_twins.py`). | None. |
| 01:10–01:14 | The twin job was launched twice by mistake (a cell was re-run). Both copies were stopped and their partial outputs deleted. The relaunch was then stopped again by a maintenance cell; the final, single job started at about 01:14. Six orphaned joblib workers from the stopped jobs were killed by explicit PID at about 01:17; none had written results (`twin/` was empty). Launch cells now refuse to start a second copy. | None on values. CPU time was wasted. |
| 01:14–01:34 | E01 DL training ran on the GPU **while** the twin fitting used both vCPUs. | DL **training times and CPU latencies in E01 are inflated by CPU contention**. A clean latency benchmark (E07) is run on an idle runtime and is the one reported. |
| 01:25–01:36 | One wait cell exceeded the 120 s Colab-MCP call limit and later cells queued behind it. | None. |
| 01:34 | E01 DL done: L = 12 steps (1 h) selected by val NLL (1.047 vs 1.076 at 2 h vs 1.108 at 3 h). | — |
| 01:37 | Follow-up DL chain E02 → E03 → E06 launched (GPU) while the twins continue (CPU). | Same caveat for their training times. |
| 01:52 | DL chain paused (pids [11734, 15409]) to give the twin identification both vCPUs (measured: EKF objective 0.94 s/eval under contention vs 0.12 s idle). | None on values; scheduling only. |
| 01:52 | DL chain: lowprio (pids [11734, 15409]) so the twin identification keeps both vCPUs (EKF objective 0.94 s/eval with the DL chain at normal priority vs 0.34 s without). | None on values; scheduling only. |
| 05:05 | **Bug found in twin v1** while inspecting the first E01 evaluation: `twin.unpack` clipped *all* parameters to [-40, 40], including the raw basal-glucose parameter Gb (mg/dL) → Gb ≤ 40 for every subject; and R could collapse to 0, which with the standard covariance update made P indefinite → EKF divergence for subjects 575 and 584 (RMSE > 10⁴ mg/dL). | **All twin results computed with v1 (E01 EKF/UKF, E02 twin, partial E05) were deleted and recomputed with v2.** v1 per-patient RMSE kept below for the record. |
| 05:15 | Twin v2: Gb mapped smoothly to [40, 400] mg/dL (D37), R ≥ 1 (mg/dL)² (D35), Joseph-form update (D36). E01 twin identification relaunched from scratch with v2; E02 twin forecasts and E05 to be recomputed after it. | — |
| 05:31–08:07 | **Colab runtime recycled** (free tier) at 05:31 → new CPU-only VM (2 vCPU Xeon 2.20 GHz, no GPU), Drive unmounted, all background jobs killed (E01 twin v2 fit just started, E05 queued, E06 partial). Drive re-mounted by the user at 08:07; dataset re-unzipped. Cell 0 overwrote `environment.json` with the new CPU-only runtime; the E01–E03 DL models were trained earlier on the GPU runtime, so **their training times refer to that GPU runtime**, while all twin fits and all later jobs run on the CPU runtime described in `environment.json`. | No effect on values. E06 completes on CPU. |
| 16:30 | **Twin v2 identifiability finding** (E01 evaluation + parameter audit): ML estimates collapsed to non-physiological values (SI≈0 for 544/570/596; c≈0 for 570/584; p1≈0 with Gb=40 for 567), raw parameters drifted far beyond the ±40 overflow clip (flat objective), and for 570 the gut process noise exploded (qQ≈2e17), which broke the UKF (RMSE 87 vs 17 mg/dL). R sat at its 1 (mg/dL)² floor for all subjects, which the data support (difference-based CGM noise SD 1.2–2.5 mg/dL). For 544 the likelihood actively rejects a typical SI (objective 7.51→7.63), i.e. model misspecification rather than a flat likelihood. | v2 outputs of E01/E02/E05 moved to `runs/<exp>/archive_twin_v2/` (kept as the unconstrained-ML ablation, not deleted). Twin v3 = MAP with population priors (D38) + trust region (D39); E01, E02, E05 twins recomputed with v3. |
| 20:00–20:10 (UTC, 2026-12-01) | **Second Colab runtime recycle** (the free runtime reached its ≈ 12 h session limit). Twin-v3 fit and pipeline killed; 4 of 12 v3 twins were already on Drive, the fit was resumed for the remaining 8 after the user re-mounted Drive. | None on values (resumable per patient; the two patients in progress were recomputed from scratch). |
| 23:21–23:35 | E01 v3 evaluation, E01 hypoglycaemia analysis and the E02 twin forecasts (oracle) finished; E01 DL rows were identical to the pre-refactor evaluation. | Equivalence check passed. |
| 23:37–00:35 | `run_e02_subset.py` was launched three times by re-running its launch cell; two duplicates were stopped after ≈ 9 min and the launch cell now refuses to start a second copy. | None (same deterministic script; output written once by the surviving copy). |
| 02:09–02:11 | **E07 first pass** ran while two light notebook cells executed on the same 2-vCPU runtime; its latencies are provisional. The final E07 is re-run on an idle runtime at the end of `pipeline_e06`. | Provisional until E07_final. |
| 02:11 | **E06 failed** in `run_exp_dl.py`: the GPU-latency call had no CUDA device on the CPU-only runtime (the same guard existed in `run_dl.py`). The guard was added; the 4 E06 weights trained earlier on the GPU runtime are re-used, the remaining E06 seeds train on CPU (`pipeline_e06.sh`). The partial E06 evaluation produced in between (`E06_eval` at 02:14) is overwritten by the final one. | E06 seeds are mixed-device (some GPU, some CPU); float non-determinism between devices is small compared with seed variability. |

v1 (invalid) per-patient RMSE of the twins, for the record:

|   pid |   ('EKF', 30) |   ('EKF', 60) |   ('UKF', 30) |   ('UKF', 60) |
|------:|--------------:|--------------:|--------------:|--------------:|
|   540 |          22.7 |          44.4 |          23.2 |          44   |
|   544 |          18.4 |          32.8 |          17.8 |          30.5 |
|   552 |          18.2 |          35.5 |          17.3 |          31.7 |
|   559 |          21.6 |          38.4 |          20.8 |          35.3 |
|   563 |          21.4 |          35.6 |          21.4 |          35.3 |
|   567 |          21.9 |          42.1 |          21.5 |          40.7 |
|   570 |          16.9 |          29.1 |          18.2 |          34   |
|   575 |      129420   |      129420   |          27.6 |          42.8 |
|   584 |       31205.9 |       31206.1 |          26.2 |          43.1 |
|   588 |          20.1 |          35.4 |          20.5 |          34.8 |
|   591 |          25.1 |          41.3 |          25   |          40.6 |
|   596 |          19   |          34.7 |          19.1 |          34   |

