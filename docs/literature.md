# Χάρτης βιβλιογραφίας

Πηγή: `docs/references.csv` (Zotero export). Η στήλη *Ρόλος* λέει πού χρησιμοποιείται κάθε εργασία στην εργασία.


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

## Added 2026-12-04: short targeted reading (not a systematic review)

| Work | What we took from it | How far it was read |
|---|---|---|
| Dalla Man et al. 2014, UVA/Padova simulator S2013, doi:10.1177/1932296813514502 | Basal glucose should match the glucose target (about 120 mg/dL in virtual patients); lists physiology our twin lacks | Text read |
| [Tran et al. 2026, PhysioSeq2Seq](https://arxiv.org/abs/2605.16860) (preprint) | Twin alone worse than repeating the last value; as input to a network it helps a little | Results read |
| [Blampey & Rahim 2021, HAD-Net](https://arxiv.org/abs/2111.07455) | Physiological model no better than repeating the last value (type 2 diabetes) | Results read |
| [Bunescu et al. 2013](https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/pubs/ICMLA-2013.pdf) | Generic physiological model alone no better than baseline; helps as features for SVR | Results read |
| [McShinsky & Marshall 2020](https://ceur-ws.org/Vol-2675/paper2.pdf) | Ridge RMSE close to ours (sanity check) | Results read |
| Panta & Papaloukas 2026, Diagnostics 16:3908, doi:10.3390/diagnostics16233908 | Linear regression as good as or better than LSTM across data sets, glucose only | Text and main table read |
| Maqsood et al. 2026, IEEE Access, doi:10.1109/ACCESS.2026.3672553 | Ideas (conformal risk control, physiology as penalty). Numbers **not** used as benchmark: reported p-values are impossible for 12 patients | Text and tables read; code not seen |
| [Padova: individualised black-box vs white-box models](https://www.research.unipd.it/retrieve/ce76c399-14f4-4963-bc64-cf76392e0578/Individualized_Models_for_Glucose_Prediction_in_Type_1_Diabetes_Comparing_Black-box_Approaches_To_a_Physiological_White-box_One.pdf) | Closest comparison to ours | **Not read** (access refused): obtain |
| [Zou et al. 2024, Hybrid2 neural ODE](https://arxiv.org/abs/2402.17233) | Possible route for a hybrid | **Not read** |
| [Tan & McBeth 2026](https://arxiv.org/abs/2603.04955) (preprint, workshop track) | Evidential regression; HUPA-UCM data set. No persistence baseline, no RMSE or CRPS in the tables; very low errors that need explaining | Text and tables read |
| [Ghimire et al. 2026](https://doi.org/10.3390/make8060145), Mach. Learn. Knowl. Extr. 8:145 | Horizon chosen by predicted uncertainty (OhioT1DM, glucose only). Gain at equal average horizon is small (about 3 %, our interpolation); no significance test | Text and main table read |
| [HUPA-UCM data set](https://data.mendeley.com/datasets/3hbcscwz44) | 25 people with type 1 diabetes, CC BY 4.0, FreeStyle Libre 2; how 5-min values were obtained is not stated on the page | Description page only; data not downloaded |
| [Namazi & Shakeri 2026](https://arxiv.org/abs/2605.00645) | Forecasters can respond wrongly to changed insulin plans (simulator) | Parts of the text read |
| [Ibrahim et al. 2026](https://doi.org/10.3389/fendo.2026.1958918) | Direction audit on real data; soft monotonicity penalty | Automated summary only |
| [Rubin-Falcone et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11426357) | Training for control-ready forecasters | Automated summary only |

