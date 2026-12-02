# Findings — E04_conformal (which conformal calibration scheme? RQ4, decisions D19/D33)

*Written 2026-12-02 from `04_conformal.csv` (95 % intervals; E01 predictions incl. twin v3; hypoglycaemia = targets < 70 mg/dL, n = 753 at 30 min and 765 at 60 min, all 12 patients; "patient min" = lowest coverage among the 12 patients). Evaluation only — no retraining.*

Variants: **native** (the model's own intervals); **CP-pooled** (split conformal, normalised scores from the validation splits of all patients); **CP-patient** (same, scores only from the same patient's validation split); **ACI γ** (adaptive conformal inference, pooled initial scores, delayed feedback; γ = 0.001 / 0.005 / 0.02).

## 60 min, 95 % level — coverage of targets < 70 mg/dL
| model | native | CP-pooled | CP-patient | ACI γ=0.005 | ACI γ=0.02 |
|---|---|---|---|---|---|
| LSTM-Gauss | 0.916 | 0.945 | 0.952 | 0.919 | 0.910 |
| Deep ensemble | 0.939 | 0.953 | 0.954 | 0.925 | 0.910 |
| MC-dropout | 0.939 | 0.948 | 0.959 | 0.915 | 0.915 |
| BNN | 0.945 | 0.966 | 0.959 | 0.941 | 0.916 |
| Transformer-MDN | **0.809** | 0.945 | 0.957 | 0.937 | 0.935 |
| EKF twin | 0.982 | 0.974 | 0.969 | 0.953 | 0.912 |
| UKF twin | 0.958 | 0.952 | 0.967 | **0.888** | 0.903 |

Worst-patient coverage and interval width (60 min, 95 %):

| model | patient-min coverage: native | CP-pooled | CP-patient | ACI γ=0.005 | mean width (mg/dL): native → CP-pooled → ACI 0.005 → ACI 0.02 |
|---|---|---|---|---|---|
| Deep ensemble | 0.931 | 0.941 | 0.932 | 0.946 | 118 → 125 → 125 → 170 |
| EKF | 0.934 | 0.922 | 0.904 | 0.944 | 158 → 149 → 155 → 212 |

## Reading
* **Marginal coverage:** every variant reaches 0.95–0.96 (ACI 0.950–0.953), as theory promises; the Transformer-MDN's native 0.936 becomes 0.959 (CP) / 0.950 (ACI).
* **Hypoglycaemia (< 70 mg/dL):** with the larger pooled sample, **split conformal restores nominal hypo coverage** for the DL models (60 min: Transformer-MDN 0.809 → 0.945, LSTM 0.916 → 0.945, ensemble 0.939 → 0.953) and **per-patient calibration (CP-patient) gives the highest hypo coverage (0.952–0.969)**. This **corrects the earlier reading of H4 from the < 54 mg/dL stratum alone (n = 81)**, where CP left DL at 0.83–0.91: for the broader hypoglycaemic range the conformal guarantee *does* carry over approximately; for the deepest range (< 54) there are too few samples to conclude.
* **ACI trades hypoglycaemia coverage for patient-level coverage:** with γ = 0.005 / 0.02 the hypo coverage of most models falls *below* that of split CP (e.g. ensemble 0.953 → 0.925 / 0.910; UKF 0.888), although the marginal coverage is exactly 0.95. Interpretation (not tested here): ACI tightens the interval after runs of small errors and hypoglycaemic targets are rare, so they are under-covered while normal periods are over-covered. In exchange ACI gives the best **worst-patient coverage** (0.944–0.946 vs 0.91–0.94 for CP-pooled and 0.89–0.93 for CP-patient).
* **CP-patient is not uniformly better:** it raises hypo coverage but *lowers* worst-patient coverage (e.g. EKF 0.904, ensemble 0.932) — the per-patient validation split (last 20 % of the training file) is smaller and temporally shifted relative to the test file.
* **γ matters for width:** γ = 0.02 makes intervals 35–50 % wider than CP (ensemble 170 vs 125 mg/dL) without hypo benefit; γ ≤ 0.005 keeps widths close to CP.
* **Twins vs DL after calibration:** after CP the twin and DL hypo coverages are equal within noise; the EKF's native hypo over-coverage (0.982) reflects its wider native intervals (158 vs 118 mg/dL for the ensemble), not better uncertainty.
* **30 min:** hypo coverage is ≥ 0.92 for all variants (lowest: ACI γ=0.005 with the UKF, 0.923); the only native deficit is the Transformer-MDN (0.837 → 0.952–0.965 after CP or ACI).

## Recommendation (for the thesis discussion)
Use **pooled split conformal** as the default post-hoc calibration; add **ACI with γ ≤ 0.005** when worst-patient (individual) coverage is the objective, accepting lower coverage in rare hypoglycaemia; do not use γ = 0.02 here. Neither scheme replaces model-specific hypoglycaemia validation.
