# Findings — E01_baseline (twin v3 = MAP identification, D38–D39)

*Written 2026-12-02 after inspecting `06_*.csv` and `06h_*.csv`. All numbers: 12 patients, official test files, identical forecast origins for all models. Uncertainty statements use patient-level bootstrap CIs and Wilcoxon signed-rank tests over the 12 patients (minimum attainable p = 0.0005).*

## 0. Validity of the twin results
The first twin identification (v2, unconstrained ML) was audited and found non-identifiable for several patients (insulin sensitivity ≈ 0 for 544/570/596, carb effect ≈ 0 for 570/584, p1 ≈ 0 and Gb = 40 for 567, exploding gut noise for 570 that broke the UKF). It was replaced by **v3: MAP estimation with population priors (D38) and a trust region (D39)**. v2 fitted parameters are kept in `archive_twin_v2/` and compared in the report (section on identifiability). In v3 all patients except **544** have physiological parameters; for 544 the data reject an insulin effect even with the prior (SI ≈ 7·10⁻⁶ vs prior median 6.7·10⁻⁴), i.e. a model-misspecification finding, not a numerical artefact. The deep-learning rows are identical to the pre-refactor evaluation (equivalence check passed).

**v2 vs v3:** imposing physiological priors does not cost accuracy: the EKF's 60-min RMSE is 35.8 (v2) vs 35.7 (v3), CRPS 19.3 vs 19.3; the UKF improves from 44.0 to 35.1 (the v2 UKF failed on patient 570). In other words, the unconstrained fit did not gain accuracy by abandoning the physiology, so the physiologically meaningful v3 twin is the better scientific object at equal predictive performance.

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
* **Sharpness / proper scores:** DL intervals are about 20–30 % narrower than the twins' at equal coverage; CRPS and NLL are better for all DL models (Wilcoxon p ≤ 0.0005 vs twins for the ensemble and the Transformer).
* **H2 (UKF better calibrated than EKF): weakly supported.** At 60 min the UKF has lower RMSE (35.1 vs 35.7; better in 10/12 patients, p = 0.003), CRPS (p = 0.027) and calibration error (0.041 vs 0.060); at 30 min differences are not significant (p = 0.06–0.15). Effect sizes are small.
* **H3 (MC-dropout poorly calibrated, ensembles best): not supported.** MC-dropout reaches 0.953 coverage and calibration error 0.021, similar to the ensemble (0.952, 0.025). The ensemble is better than MC-dropout on RMSE at 30 min (10/12 patients, p = 0.034) and CRPS at 30 min (p = 0.005), but not at 60 min (p = 0.06–0.11) and not on NLL. The mixture-density Transformer has the best NLL (patient-level 4.69 vs 4.74 for the ensemble, p = 0.005) and the lowest calibration error.
* **Conformal (RQ4, E01 defaults):** pooled split-CP and ACI bring all models to 0.95–0.96 marginal coverage at both horizons (ACI: 0.950–0.952). The point forecasts are unchanged. E04 compares calibration schemes.
* **Twin filter health:** standardised innovations are not white for any patient (Ljung–Box p < 0.02 at lag 12; mean lag-1 autocorrelation 0.10 EKF / 0.13 UKF); innovation SD is below 1 for 9 of 12 patients (mean 0.96 EKF / 0.93 UKF) and 1.65 for patient 563. The physiological model misses dynamics (consistent with unannounced meals/exercise), which the filter's covariance only partly absorbs.

## 3. Hypoglycaemia (clinical-safety view; `06h_*`)
Pooled over 765 test targets below 70 mg/dL from all 12 patients at 60 min (four patients — 567, 575, 591, 540 — contribute most; per-patient values in `06h_hypo_per_patient.csv`). Only 81 targets are below 54 mg/dL, so statements about <54 are low-powered.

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
* The EKF has a lower point error *given* that the true value is < 70 (RMSE 32.3 vs 33.8–35.8 for the networks at 60 min). This conditions on the outcome and therefore favours forecasts that are low on average (interpretation); the clinically relevant evaluation conditions on the forecast (the alarm metrics above), where DL is at least as good.
* At 30 min the picture is the same: Brier EKF 0.0153, UKF 0.0157, DL 0.0132–0.0149; sensitivity at p ≥ 0.5 EKF 0.44 vs Transformer 0.58 at the same false-alarm rate (0.7 %).
* **H4 (conformal fixes marginal but not hypo coverage): not supported for the broad hypoglycaemic range, inconclusive for the deepest range.** In the stratified table (60 min, targets < 54 mg/dL, n = 81) split-CP leaves DL at 0.83–0.91. With the pooled < 70 mg/dL targets (n = 765), however, E04 shows that split conformal restores nominal coverage (Transformer-MDN 0.809 → 0.945, ensemble 0.939 → 0.953) and per-patient calibration gives 0.952–0.969; the adaptive variant (ACI) lowers hypo coverage (0.89–0.94) while equalising patients. See `E04_conformal/FINDINGS.md`.
* Persistence also shows ≈ nominal hypo coverage, but only through very wide intervals (mean width 162 mg/dL vs 96–114 for the others): coverage alone is not a safety measure; sharpness and discrimination must be read together.

## 4. Limitations
12 patients (wide CIs, low power for small differences); hypoglycaemia events are few and concentrated in four patients; CGM values are censored at 40/400 mg/dL (≈0.3 % of samples), which the Gaussian likelihood ignores; DL results come from single training seeds in E01 (E06 quantifies seed variability); twin priors were derived from the same 12 patients' fit splits (not test data), so a population prior from outside OhioT1DM would be a stricter test; patient 544 shows the Bergman/Hovorka structure is misspecified for some individuals.

