# Decision log — UQ for T1D glucose forecasting (Thesis 4.3)

Every methodological choice is listed here with its justification.
**Status:** ✅ = verified by reading the source in this project · 📘 = standard textbook/peer-reviewed result (cited, not re-read here) · ⚠️ = to be verified / revisited with data.

## A. Data & protocol
| ID | Decision | Justification | Status |
|---|---|---|---|
| D1 | Use all 12 OhioT1DM subjects (2018 + 2020 cohorts). | Dataset contains 8 weeks of CGM, insulin and self-reported meals per subject; Medtronic 530G/630G pumps, Enlite CGM sensors, CGM every 5 min (Marling & Bunescu 2020, §1, §3, Table 1). | ✅ |
| D2 | Evaluation = official test file of each subject; training file only for fitting/calibration. | One training and one test XML per subject (Marling & Bunescu 2020, §3, Table 2). | ✅ |
| D3 | The first hour of every test file is excluded from scoring, and the end of the training file may be used as history (BGLP-2020 rule), applied to **both** cohorts. | "the first hour of data in each XML testing file is excluded … to allow unbiased comparison of prediction models using all training data" (Marling & Bunescu 2020, §3). Applying it to 2018 too gives one consistent protocol for all 12. | ✅ |
| D4 | Validation/calibration = last 20 % of each training file, chronological. | Time-series hold-out must respect time order; GlucoBench splits each subject chronologically (Sergazinov et al. 2024, §3.2). | ✅ |
| D5 | Horizons 30 and 60 min (6 and 12 steps). | 60-min prediction length used by Gluformer (Sergazinov et al. 2023, §4) and GlucoBench; 30/60 min are the BGLP challenge horizons: "Results should be reported for 30 and 60-minute prediction horizons" (BGLP Challenge Rules, webpages.charlotte.edu/rbunescu/data/ohiot1dm/bglp/bglp-rules.html, read 2026-12-01). The same rules start scoring "60 minutes after the start of each 10-day test dataset" (supports D3) and forbid predictions "contaminated by using data from the future" (supports D6 as primary setting). | ✅ |
| D6 | Primary information set: **past** CGM, insulin and carbs only; future meals/boluses unknown. A "known future inputs" ablation comes later. | A real-time forecaster or AP cannot observe unannounced future meals. GlucoBench separates no-covariate and covariate settings (Sergazinov et al. 2024). | ✅ (setting) |
| D7 | Input gaps ≤ 30 min are linearly interpolated (inputs only); longer gaps break the history. **Targets are never interpolated.** | GlucoBench interpolates gaps below a 30–45 min threshold and segments longer ones (Sergazinov et al. 2024, §3.2, Table 3). Gluformer uses no interpolation (2023, §4.1). Scoring only real samples keeps evaluation honest. | ✅ |
| D8 | Physiologically implausible jumps (> 40 mg/dL in 5 min) are **counted and reported**, not removed, so the official test points stay intact. | GlucoBench uses this artifact criterion (2024, §3.1). | ✅ |
| D9 | Insulin channel = basal schedule, overridden by temp_basal (0 = suspension). Normal boluses are instantaneous; extended boluses are spread uniformly over [ts_begin, ts_end]. | Field semantics in Marling & Bunescu 2020, §3 (items 4–6). | ✅ |
| D10 | Glycaemic strata: <54, 54–70, 70–180, 180–250, >250 mg/dL. | International Consensus on Time in Range (Battelino et al., Diabetes Care 2019;42:1593). | 📘 |

## B. Models
| ID | Decision | Justification | Status |
|---|---|---|---|
| D11 | Digital twin = Bergman minimal model + 2-compartment subcutaneous insulin and 2-compartment gut absorption, plus a CGM bias state. | Bergman et al., Am J Physiol 1979 (minimal model); Hovorka et al., Physiol Meas 2004 (sc insulin and gut compartments). It is the simplest physiological model with an explicit insulin–glucose interaction. | 📘 |
| D12 | Personalisation: a subset of twin parameters plus noise variances, estimated per subject by maximum likelihood (prediction-error decomposition) on the fit split. | Standard parameter estimation in state-space models (Särkkä 2013, *Bayesian Filtering and Smoothing*, ch. 12; Harvey 1989). | 📘 |
| D13 | EKF and UKF on the same twin. UKF uses α=1, β=2, κ=0. | EKF linearises the bilinear X·G term; UKF propagates sigma points (Julier & Uhlmann, Proc IEEE 2004). β=2 is optimal for Gaussian priors (Wan & van der Merwe 2000). α=1 keeps all weights non-negative. | 📘 |
| D14 | Deep models are trained **globally** on all subjects' fit splits and evaluated per subject. | The per-subject series are short (~10k points). GlucoBench trains models across subjects (2024, §3.2). Per-subject fine-tuning is a later ablation. | ✅ (practice) |
| D15 | Gaussian heteroscedastic head trained with NLL. | Nix & Weigend 1994; Kendall & Gal 2017 (aleatoric). | 📘 |
| D16 | MC-dropout and Deep ensembles (M=5) for epistemic uncertainty; predictive variance = E[σ²] + Var[μ]. | Gal & Ghahramani 2016; Lakshminarayanan et al. 2017. | 📘 |
| D17 | Bayesian NN with Bayes-by-Backprop. | Blundell et al. 2015. The topic's reference: Ghimire et al. 2025 (BNN on T1D). | 📘 / ⚠️ Ghimire et al. 2025 could not be located by web search on 2026-12-01 (needs exact title/DOI); the method itself rests on Blundell et al. 2015 and Fortunato et al. 2017 (Bayesian RNNs) |
| D18 | Probabilistic Transformer with a mixture output. | Gluformer models the future as a mixture of basis distributions (Sergazinov et al. 2023, abstract, §3). It was best by likelihood on all GlucoBench datasets (2024, §4.4). | ✅ |
| D19 | Post-hoc split conformal with normalised scores \|y−μ\|/σ; adaptive conformal (ACI) online on test. | Lei et al. 2018 (split CP); Gibbs & Candès 2021 (ACI under distribution shift). | 📘 |

## C. Evaluation
| ID | Decision | Justification | Status |
|---|---|---|---|
| D20 | Accuracy: RMSE, MAE, MARD; clinical: Clarke error grid. | RMSE/MAE are the BGLP and GlucoBench metrics (GlucoBench 2024, §4.1). Clarke et al., Diabetes Care 1987. | ✅ / 📘 |
| D21 | UQ: Gaussian NLL, CRPS, interval (Winkler) score, PICP/MPIW at 50/80/95 %, regression calibration error. | Likelihood and Kuleshov calibration are the UQ metrics of GlucoBench and Gluformer (verified). CRPS and interval score are strictly proper (Gneiting & Raftery, JASA 2007). | ✅ / 📘 |
| D22 | Subject = unit of replication: patient-level bootstrap CIs; paired Wilcoxon signed-rank across the 12 subjects. | Demšar, JMLR 2006 (comparisons over multiple datasets). | 📘 |
| D23 | Cost: parameters, training time, batch-1 latency on the documented Colab hardware (environment.json). | A real-time AP must forecast within the 5-min CGM cycle (D1). | ✅ (cycle) |

## D. Digital-twin identification
| ID | Decision | Justification | Status |
|---|---|---|---|
| D24 | Objective = one-step NLL (prediction-error decomposition) + 30/60-min multi-step predictive NLL, evaluated on the **fit split only**. | The one-step likelihood alone does not constrain long-horizon behaviour. Identification with k-step-ahead predictors is standard (Ljung 1999, *System Identification*, ch. 7). Restricting to the fit split prevents leakage. | 📘 |
| D25 | Fixed: p2 = 0.025 /min, t_maxI = 55 min, t_maxG = 40 min. Estimated per patient: p1, SI = p3/p2, c, Gb and the noise variances. | t_maxI = 55 and t_maxG = 40 min are the Hovorka et al. 2004 values. CGM plus logged insulin cannot identify all time constants, so minimal-model practice estimates sensitivity indices only (Bergman 1979). | 📘 |
| D26 | Initial values: ISF ≈ 40 mg/dL/U → p3 = ISF·p2/(G·t_maxI); carb effect c ≈ 4 mg/dL per g. | Clinical correction-factor and carb-factor rules of thumb (Walsh & Roberts, *Pumping Insulin*). Used **only** for initialisation; final values are ML estimates. | 📘 |
| D27 | Insulin input = deviation from the reference basal (median fit-split basal rate). | In the minimal model, insulin action depends on I − I_b (Bergman 1979). | 📘 |
| D28 | Nelder–Mead (adaptive) with one restart. UKF initialised at the EKF optimum, then re-optimised on its own likelihood. | Derivative-free optimiser for a non-smooth (clipped) likelihood. Restarts are the standard remedy for NM stagnation (Gao & Han 2012, adaptive NM). Each filter's final parameters maximise its own likelihood. | 📘 |

## E. Deep-learning design
| ID | Decision | Justification | Status |
|---|---|---|---|
| D29 | Inputs: past CGM, insulin and carbs (lagged one bin, so strictly causal); insulin- and carbs-on-board from the **same** Hovorka two-compartment kernels as the twin; time of day as sin/cos. | Insulin action (4–6 h) outlasts the input window, so on-board summaries are needed (IOB is the bolus-calculator standard). Insulin sensitivity varies diurnally (Hinshaw et al., Diabetes 2013). | 📘 |
| D30 | History length L ∈ {1, 2, 3} h selected by **validation NLL**. All models score the same origins, which require a complete 3-h window. | Model selection on held-out data. Identical origin sets are needed for paired comparison (D22). | ✅ (selection logged in dl/L_selection.json) |
| D31 | Adam, lr 1e-3, batch 512, gradient clipping 1.0, early stopping on val NLL (patience 10, max 100 epochs). Hidden 64, 2 layers, dropout 0.2, MC passes T = 50, ensemble M = 5, mixture K = 3. | Kingma & Ba 2015. M = 5 as in Lakshminarayanan et al. 2017. Other values are conventional defaults, fixed a priori; sensitivity to M, T, K is measured in E03. | 📘 / ⚠️ until E03 is evaluated |
| D32 | Each model's predictive distribution is kept as a full Gaussian mixture (ensemble/MC/BNN samples = components). CRPS uses the closed form for mixtures. | Avoids a Gaussian approximation of multimodal predictives. Grimit et al., QJRMS 2006 (CRPS for mixtures). | 📘 |
| D33 | Conformal calibration is pooled over patients on the val split. ACI uses γ = 0.005 with **delayed feedback** (a miss is only known at t+h). | γ = 0.005 is the value used by Gibbs & Candès 2021. The delay respects causality. | 📘 |
| D34 | Persistence baseline (last CGM value), with Gaussian variance = val residual variance per horizon. | The standard naive baseline in BGLP-style evaluations. | 📘 |

## F. Numerical safeguards added after the v1 bug (see runs/E01_baseline/EXECUTION_LOG.md)
| ID | Decision | Justification | Status |
|---|---|---|---|
| D35 | CGM measurement-noise variance R ≥ 1 (mg/dL)² (SD ≥ 1 mg/dL). | A numerical floor only: real CGM noise is several mg/dL (CGM error models, e.g. Facchinetti et al., J Diabetes Sci Technol 2010). R → 0 makes the innovation covariance singular, which triggered the v1 divergence. | 📘 / ⚠️ (noise magnitude to cite precisely) |
| D36 | Joseph-form covariance update P = (I−Kh)P(I−Kh)ᵀ + R KKᵀ. | Keeps P symmetric positive semi-definite under round-off and linearisation error (Bucy & Joseph 1968; Grewal & Andrews, *Kalman Filtering: Theory and Practice*). | 📘 |
| D37 | Basal glucose Gb = 40 + 360·sigmoid(u), i.e. confined to [40, 400] mg/dL. | The equilibrium glucose must lie in the range the CGM can report. **Verified on the data:** all 166,533 CGM values in the 24 OhioT1DM files lie in [40, 400] mg/dL, with pile-ups exactly at 40 (n=206) and 400 (n=335), i.e. the device output is censored at 40/400 (0.32% of samples; a limitation of the Gaussian likelihood, noted for the discussion). A smooth map keeps Nelder–Mead free of flat regions; the v1 hard clip produced one (Gb pinned at 40). | ✅ (range verified on the data) |

## G. Twin identification v3 (added 2026-12-01 after the E01-v2 parameter audit)
| ID | Decision | Justification | Status |
|---|---|---|---|
| D38 | Personalised twin parameters are estimated by **MAP**: the v2 objective + negative log-prior / N_obs, with independent Gaussian priors on (log p1, log p3, log c, logit Gb). Prior location/scale = robust standard two-stage (STS) estimate over the 12 E01-v2 fit-split ML estimates (median, 1.4826·MAD, SD floor 0.5): p1 0.0130 /min, SI 6.7e-4, c 1.63, Gb 202 mg/dL. | Minimal-model parameters are often numerically non-identifiable from single-subject data; Bayesian (MAP) estimation with population priors resolves the non-identifiability regions (Pillonetto, Sparacino & Cobelli, Math Biosci 2003). STS: Steimer et al. 1984; Sheiner & Beal 1981 — it over-estimates between-subject variance, so the prior is conservative. Robust scale: Hampel 1974. Prior built from fit-split data only (no val/test leakage). Exact Bayesian weighting (prior/N) → the prior only decides directions in which the data are uninformative. | 📘 / ✅ (v2 audit) |
| D39 | Trust region: every raw (log/logit) parameter is kept within ±10 of its starting value θ0 by a quadratic barrier. | v2 audit showed Nelder–Mead drifting to |v| ≫ 40, where the overflow clip makes the objective flat (non-informative), and an exploding gut noise (qQ≈2e17) that broke the UKF's sigma-point propagation through the non-negativity constraint on Q1, Q2. ±10 = a factor e^10 ≈ 2·10⁴ around θ0, far wider than any physiological range. | ✅ (v2 audit) |
| D35 (update) | R ≥ 1 (mg/dL)² kept. | **Verified on the data:** difference-based pseudo-residuals (Gasser, Sroka & Jennen-Steinmetz, Biometrika 1986) on the fit split give a white-noise SD of 1.2–2.5 mg/dL per subject (an upper bound), i.e. R ≈ 1–6 (mg/dL)²; the Enlite output is a smoothed signal, so a small R is realistic. All v2 fits sat at R=1. | ✅ |
