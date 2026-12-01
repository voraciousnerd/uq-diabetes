# Χάρτης βιβλιογραφίας

Πηγή: `references/digital-twins-uq-ref.csv` (Zotero export). Η στήλη *Ρόλος* λέει πού χρησιμοποιείται κάθε εργασία στη διπλωματική.


## Δεδομένα & benchmarks

| Έτος | Συγγραφείς | Τίτλος | Ρόλος |
|---|---|---|---|
| 2020 | Marling et al. | [The OhioT1DM Dataset for Blood Glucose Level Prediction: Update 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7881904/) | Το βασικό dataset· πρωτόκολλο train/test. |
| 2024 | Sergazinov et al. | [GlucoBench: Curated List of Continuous Glucose Monitoring Datasets with Prediction Benchmarks](https://doi.org/10.48550/arXiv.2410.05780) | Τυποποιημένα benchmarks/splits — για σύγκριση με δημοσιευμένα αποτελέσματα. |

## Πιθανοτική βαθιά μάθηση για γλυκόζη

| Έτος | Συγγραφείς | Τίτλος | Ρόλος |
|---|---|---|---|
| 2023 | Sergazinov et al. | [Gluformer: Transformer-based Personalized glucose Forecasting with uncertainty quantification](https://doi.org/10.1109/ICASSP49357.2023.10096419) | Transformer με mixture έξοδο για πολυτροπική αβεβαιότητα → μοντέλο Φ3. |
| 2025 | Ghimire et al. | [Bayesian Neural Network for Uncertainty-Aware Blood Glucose Prediction for Type 1 Diabetes](https://doi.org/10.1109/CBMS65348.2025.00071) | BNN σε OhioT1DM → άμεσο σημείο αναφοράς για το BNN μας (Φ3). |
| 2025 | Rodriguez-Almeida et al. | [Incorporating Uncertainty Estimation and Interpretability in Personalized Glucose Prediction Using the Temporal Fusion Transformer](https://doi.org/10.3390/s25154647) | TFT με UQ και ερμηνευσιμότητα → εναλλακτικός Transformer. |
| 2025 | Huang et al. | [Improving Long-Term Glucose Prediction Accuracy with Uncertainty-Estimated ProbSparse-Transformer](https://doi.org/10.1002/aisy.202500235) | Μακροπρόθεσμη πρόβλεψη με εκτίμηση αβεβαιότητας. |

## Ψηφιακά δίδυμα & Bayesian φιλτράρισμα

| Έτος | Συγγραφείς | Τίτλος | Ρόλος |
|---|---|---|---|
| 2022 | Murata et al. | [The Unscented Kalman Filter as a Real-Time Algorithm to Simultaneously Estimate Insulin and Model Parameters](https://doi.org/10.1109/CDC51059.2022.9992731) | UKF πραγματικού χρόνου για ινσουλίνη + παραμέτρους → joint state–parameter (Φ2). |
| 2021 | Deichmann et al. | [Estimating insulin sensitivity after exercise using an Unscented Kalman Filter](https://doi.org/10.1016/j.ifacol.2021.10.301) | UKF πραγματικού χρόνου για ινσουλίνη + παραμέτρους → joint state–parameter (Φ2). |
| 2021 | Wang et al. | [An OGI model for personalized estimation of glucose and insulin concentration in plasma](https://doi.org/10.3934/mbe.2021420) | Εξατομικευμένο μοντέλο γλυκόζης–ινσουλίνης· εναλλακτική δομή ψηφιακού διδύμου. |
| 2021 | Sala-Mira et al. | [Effect of Model, Observer and Their Interaction on State and Disturbance Estimation in Artificial Pancreas: An In-Silico Study](https://doi.org/10.1109/ACCESS.2021.3120880) | Επίδραση μοντέλου/παρατηρητή στην εκτίμηση κατάστασης στο AP (in-silico). |
| 2026 | Dehkordi et al. | [Joint State-Parameter Inference Enhances Estimation Performance in Model-Based Digital Therapeutics for Type 1 Diabetes](https://doi.org/10.48550/arXiv.2607.26790) | Joint state–parameter inference σε DT για T1D → κίνητρο για Φ2. |

## Μεθοδολογία UQ (μετρικές, conformal)

| Έτος | Συγγραφείς | Τίτλος | Ρόλος |
|---|---|---|---|
| 2024 | Kristoffersson Lind et al. | [Uncertainty quantification metrics for deep regression](https://doi.org/10.1016/j.patrec.2024.09.011) | Ποιες μετρικές UQ να αναφέρουμε (AUSE, calibration, NLL, interval score). |
| 2026 | Gillis et al. | [Uncertainty quantification for trustworthy deep learning: Methods and measures](https://doi.org/10.48550/arXiv.2607.28248) | Επισκόπηση μεθόδων UQ (BNN, ensembles, MC-dropout, evidential). |
| 2025 | Lops et al. | [Evaluating Probabilistic Deep Learning Methods for Uncertainty Quantification of Precipitation Bias Correction](https://doi.org/10.1175/AIES-D-24-0095.1) | Πρότυπο σύγκρισης πιθανοτικών DL μεθόδων σε άλλο πεδίο. |
| 2025 | Stocker et al. | [A Gentle Introduction to Conformal Time Series Forecasting](https://doi.org/10.48550/arXiv.2511.13608) | Conformal για χρονοσειρές (ACI κ.λπ.) → Φ4. |

## Προς ανάγνωση (προτεινόμενα)

- Hovorka et al. 2004 — μοντέλο Hovorka (εναλλακτικό DT, πιο πλούσιο από Bergman).
- Dalla Man et al. 2007/2014 — UVA/Padova simulator (in-silico αξιολόγηση).
- Lakshminarayanan et al. 2017 — Deep Ensembles.
- Gal & Ghahramani 2016 — MC-dropout.
- Blundell et al. 2015 — Bayes by Backprop.
- Gibbs & Candès 2021 — Adaptive Conformal Inference.
- Gneiting & Raftery 2007 — proper scoring rules (CRPS).
