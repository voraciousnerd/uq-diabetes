# Summary — Uncertainty estimation for T1D glucose prediction: digital twins vs probabilistic deep learning (OhioT1DM, AZT1D)

Auto-generated tables (this section) + interpretation (`SUMMARY_TEXT.md`, written by hand from the per-experiment `FINDINGS.md`). Every number below is read from a CSV in `runs/`. Unless stated otherwise: OhioT1DM, 12 patients, official test files, identical forecast origins for all models.

## Main conclusions (details and caveats in each `runs/<exp>/FINDINGS.md`)

**Setting.** OhioT1DM, 12 patients, official test files, horizons 30 and 60 min, identical forecast origins for all models (28 126 origins), past-only information (D6). Models: physiological digital twin (Bergman minimal model + Hovorka insulin/gut compartments + CGM bias; EKF and UKF; personalised per patient by MAP estimation) vs probabilistic deep learning (Gaussian LSTM, MC-dropout, deep ensemble, Bayes-by-Backprop LSTM, Transformer with mixture-density head), plus split-conformal and adaptive conformal calibration.

### Answers to the research questions
* **RQ1 — accuracy.** Deep learning is more accurate than the twins; the deep ensemble beats both twins in **all 12 patients at both horizons** (Wilcoxon p = 0.0005): RMSE 18.5–19.2 vs 20.7–20.9 mg/dL at 30 min and 30.6–31.5 vs 35.1–35.7 at 60 min (persistence: 23.4 / 38.3). The five DL models are within 1 mg/dL of each other; the BNN is systematically ≈ 0.5–0.9 mg/dL behind the others (E06: seed SD ≤ 0.14 mg/dL). Both twins beat persistence.
* **RQ2 — quality of the uncertainty.** All probabilistic models are close to nominal 95 % coverage (DL 0.936–0.953; twins 0.960–0.964, i.e. slightly over-covering with ≈ 30–45 % wider intervals). The mixture-density Transformer has the best likelihood and the lowest calibration error (0.004) but **under-covers hypoglycaemia (0.81 [0.70, 0.90] for targets < 70 mg/dL at 60 min)**; the other DL models and the twins are consistent with, or above, nominal hypoglycaemia coverage. For *hypoglycaemia-event forecasting* (P(G < 70), Brier / AUROC / sensitivity) the DL models are at least as good as the twins; **we found no evidence that the physiological twin is safer than the neural networks in hypoglycaemia** (the first impression from a flawed twin and from 81 samples below 54 mg/dL did not survive the corrected analysis).
* **RQ3 — sources of uncertainty.** (i) Unknown future meals: when a meal occurs inside the horizon (12 % of 60-min origins) knowing it reduces RMSE by 7–9 % for the LSTM-type models and both twins, nothing otherwise (E02). (ii) Epistemic part: going from one network to an ensemble of ≥ 3 widens the 95 % interval by ≈ 4 % and brings coverage from 0.941 to 0.950 — the epistemic share of the spread is small relative to the aleatoric one (E03). (iii) Twin model error: innovations are not white in any patient, i.e. the physiological model misses dynamics; EKF vs UKF differs little (UKF slightly better at 60 min, p = 0.003 for RMSE).
* **RQ4 — conformal prediction.** Pooled split conformal reaches 0.95–0.96 marginal coverage for every model and **restores nominal coverage for targets < 70 mg/dL** (Transformer 0.809 → 0.945); per-patient calibration gives the highest hypoglycaemia coverage but lowers worst-patient coverage; **ACI equalises patients (worst-patient 0.944–0.946) at the price of lower hypoglycaemia coverage** (0.89–0.94) (E04). Under-coverage in the deepest range (< 54 mg/dL, 81 targets) cannot be resolved with the available data.
* **RQ5 — cost.** One forecast on one CPU thread: EKF twin 0.07 ms (filter update + 12-step forecast), UKF 0.34 ms, LSTM 0.50 ms, Transformer 0.53 ms, deep ensemble (M = 5) 2.6 ms, MC-dropout (T = 50) 31.6 ms, BNN (S = 50) 63.5 ms — all ≥ 4 orders of magnitude below the 5-min CGM cycle (E07). The twin has **9 parameters per patient** vs 38 k–262 k for the DL models, but needs **per-patient identification (≈ 17–22 min EKF + 22–30 min UKF on CPU per patient)** whereas the DL models train once for all patients (1–5 min on a GPU, 8–21 min per model on the 2-vCPU CPU runtime).

### Hypotheses
| | Verdict | Evidence |
|---|---|---|
| H1 DL slightly more accurate at 60 min, twins comparable at 30 min with far fewer parameters | **Partly** | DL better at both horizons (also at 30 min: 18.5 vs 20.8); 9 vs ≥ 38 k parameters and lower latency hold |
| H2 UKF better calibrated than EKF | **Weakly supported** | 60 min: RMSE −0.6 (10/12 patients, p = 0.003), CRPS p = 0.027, calibration error 0.041 vs 0.060; 30 min n.s. |
| H3 MC-dropout badly calibrated, ensembles best | **Not supported** | MC-dropout 0.953 coverage, calibration error 0.021 ≈ ensemble (0.952, 0.025); Transformer-MDN best calibrated |
| H4 conformal gives marginal but not hypoglycaemia coverage | **Not supported for < 70 mg/dL; inconclusive for < 54** | E04: split CP restores 0.945–0.966 for DL; ACI lowers it |

### Follow-up experiments (E08–E11)
Added 2026-12-03. E09–E11 are **provisional** until reviewed. None of E08–E11 was blind: earlier test results had been seen. Only the pre-defined primary tests carry a multiplicity correction; the rest is exploratory.

* **Hypoglycaemia alarms (E08; 57–58 scorable test episodes < 70 mg/dL).** No primary test is significant after Holm correction. When a warning of any length counts, no forecaster is clearly better than a threshold on the current CGM value. Alarm thresholds chosen on validation did not transfer evenly (test false alarms 0.48–1.37 per day). The DL predictive SD flags unreliable forecasts better than the recent rate of change does; the twin SD does not. When glucose is falling fast the twins under-cover (0.75–0.80).
* **Minimum warning time (E08b; defined after seeing E08).** Counting only warnings at least 15 min ahead, the DL models are above the current-CGM rule (60 min, 1 false alarm/day budget on validation: Transformer 0.70 vs 0.40). The EKF's low sensitivity at 60 min is mostly a threshold-transfer effect: at a matched test false-alarm rate it is comparable with most DL models.
* **Little data or a new patient (E09; leave-one-patient-out).** With 0 or 3 days of the patient's data, the population-trained LSTM has lower CRPS than the EKF twin in 12/12 patients at both horizons (Holm p = 0.002). Median 60-min CRPS with no own data: twin 19.6, LSTM 16.5, persistence 20.9. The twin is competitive only against a network that sees the patient's own data alone (3 days, 30 min: twin better in 11/12). Fitting the twin to the patient barely helped, and 4 of 48 short-data fits diverged (cause not diagnosed).
* **Difficult conditions (E10; damaged test inputs, no retraining).** No family is more robust overall. 1 of 6 primary tests is significant: at 30 min under a −20 mg/dL bias the twin degrades less than the deep ensemble (its absolute CRPS is still worse). Sensor noise hurts the twin's coverage most (0.96 → 0.77); a positive bias hurts the networks' coverage most (down to 0.79). Removing all meal logs raises CRPS by only 2–5 %.
* **Second dataset (E11; AZT1D, 23 of 25 subjects, about 28 days each).** The main result carries over: with 0 or 3 days of own data the LSTM has lower CRPS than the twin in all 4 primary tests (twin better in 0–3 of 23). Median 60-min CRPS with no own data: twin 19.5, LSTM 16.6, persistence 19.4. Unlike on OhioT1DM, fitting the twin did help (14 days beats priors only in 16–18 of 23), but it did not catch the fine-tuned LSTM. Basal insulin there is hourly and read from PDF reports by OCR, which may affect the two families differently (not measured).

### The trade-off so far
* **Accuracy and uncertainty quality** favour deep learning, on both datasets and with little data from a new person.
* **Per-forecast cost and parameter count** favour the twin (EKF 0.07 ms, 9 parameters), but its per-patient fitting costs more than adapting a population network.
* **Interpretability** is the twin's intended advantage, but weak identifiability (below) limits what individual parameters can be taken to mean.
* **Robustness** is mixed: it depends on the kind of fault.

### Methodological findings worth reporting
1. **The Bergman/Hovorka twin is weakly identifiable from free-living data.** Plain maximum likelihood produced non-physiological parameters for several patients and a failing UKF (patient 570); MAP estimation with population priors (D38) fixed this without changing the EKF's accuracy (60-min RMSE 35.8 → 35.7); two different identification objectives give similar accuracy with different parameters (E05). Parameters should therefore not be interpreted individually; patient 544's data reject an insulin effect altogether.
2. **Information from the future helps only locally and can hurt**: with future inputs the DL models get 0.7–0.9 mg/dL *worse* at 30 min (E02; a real effect, ≈ 7–20 seed SDs).
3. **The DL design is robust**: M ≥ 3, T ≥ 10, K = 3 reach full quality (E03); seed SD ≤ 0.14 mg/dL (E06).

### Limitations and open points
12 patients (wide patient-level CIs; hypoglycaemia events concentrated in 4 patients and only 81 below 54 mg/dL); CGM censored at 40/400 mg/dL; meal logging incomplete for patients 567 and 540; twin priors estimated from the same patients' training splits; E06 seeds are partly GPU- and partly CPU-trained; the Ghimire et al. 2025 BNN reference (decision D17) could not be located. Open: review of E09–E11, diagnosis of the divergent twin fits, the unverified (⚠️) items in `DECISIONS.md`, and a hybrid twin + neural residual model (optional, not started).


## E01 — headline (native distributions; twin v3)

| model           |   RMSE 30 |   CRPS 30 |   NLL 30 |   PICP95 30 |   CalErr 30 |   RMSE 60 |   CRPS 60 |   NLL 60 |   PICP95 60 |   CalErr 60 |
|:----------------|----------:|----------:|---------:|------------:|------------:|----------:|----------:|---------:|------------:|------------:|
| Persistence     |      23.4 |     12.7  |     4.58 |       0.953 |     0.0474  |      38.3 |      21   |     5.07 |       0.95  |     0.0378  |
| EKF             |      20.9 |     11    |     4.45 |       0.962 |     0.0557  |      35.7 |      19.3 |     4.99 |       0.964 |     0.0602  |
| UKF             |      20.7 |     10.9  |     4.45 |       0.958 |     0.0474  |      35.1 |      19   |     4.98 |       0.96  |     0.0413  |
| LSTM-Gauss      |      18.7 |      9.52 |     4.22 |       0.947 |     0.0271  |      30.8 |      16.2 |     4.76 |       0.943 |     0.0179  |
| MC-Dropout      |      18.6 |      9.54 |     4.2  |       0.958 |     0.0325  |      30.8 |      16.2 |     4.74 |       0.953 |     0.0212  |
| DeepEnsemble    |      18.5 |      9.43 |     4.19 |       0.955 |     0.032   |      30.6 |      16.1 |     4.74 |       0.952 |     0.0248  |
| BNN-BBB         |      19.2 |      9.81 |     4.26 |       0.95  |     0.0315  |      31.5 |      16.6 |     4.79 |       0.944 |     0.0203  |
| Transformer-MDN |      18.8 |      9.51 |     4.16 |       0.936 |     0.00987 |      30.8 |      16.1 |     4.7  |       0.936 |     0.00354 |

## E01 — hypoglycaemia (targets < 70 mg/dL, 60 min; patient-level bootstrap CIs)

| model           |   n_lt70 | PICP95<70 [CI]   |   RMSE_lt70 | Brier [CI]             |   AUROC |   sens_at_p50 |   false_alarm_rate_at_p50 |   PPV_at_p50 |
|:----------------|---------:|:-----------------|------------:|:-----------------------|--------:|--------------:|--------------------------:|-------------:|
| Persistence     |      765 | 0.95 [0.93,0.98] |        35.2 | 0.0350 [0.0253,0.0451] |   0.91  |        0.376  |                   0.019   |        0.356 |
| EKF             |      765 | 0.98 [0.96,1.00] |        32.3 | 0.0235 [0.0145,0.0332] |   0.943 |        0.0549 |                   0.00314 |        0.328 |
| UKF             |      765 | 0.96 [0.92,0.99] |        36.6 | 0.0234 [0.0145,0.0329] |   0.934 |        0.0353 |                   0.00285 |        0.257 |
| BNN-BBB         |      765 | 0.95 [0.91,0.98] |        35.8 | 0.0217 [0.0144,0.0295] |   0.943 |        0.107  |                   0.00318 |        0.485 |
| DeepEnsemble    |      765 | 0.94 [0.89,0.98] |        35.5 | 0.0207 [0.0133,0.0287] |   0.948 |        0.108  |                   0.00201 |        0.601 |
| LSTM-Gauss      |      765 | 0.92 [0.85,0.97] |        34.9 | 0.0207 [0.0133,0.0291] |   0.947 |        0.129  |                   0.00205 |        0.639 |
| MC-Dropout      |      765 | 0.94 [0.89,0.98] |        35.3 | 0.0206 [0.0132,0.0288] |   0.948 |        0.0928 |                   0.00154 |        0.628 |
| Transformer-MDN |      765 | 0.81 [0.70,0.90] |        33.8 | 0.0194 [0.0124,0.0273] |   0.952 |        0.252  |                   0.00512 |        0.58  |

## E06 — training-seed variability of the DL models (E01 seed + E06 seeds)

| model           |   horizon |   n seeds (incl. E01) |   RMSE mean |   RMSE sd | RMSE range   |   CRPS sd |   NLL sd | PICP95 range   |
|:----------------|----------:|----------------------:|------------:|----------:|:-------------|----------:|---------:|:---------------|
| LSTM-Gauss      |        30 |                     4 |      18.698 |     0.042 | 18.65–18.74  |     0.041 |    0.009 | 0.942–0.952    |
| LSTM-Gauss      |        60 |                     4 |      30.878 |     0.083 | 30.78–30.96  |     0.040 |    0.004 | 0.943–0.946    |
| MC-Dropout      |        30 |                     4 |      18.640 |     0.041 | 18.58–18.68  |     0.017 |    0.002 | 0.953–0.960    |
| MC-Dropout      |        60 |                     4 |      30.836 |     0.080 | 30.76–30.94  |     0.034 |    0.003 | 0.945–0.953    |
| BNN-BBB         |        30 |                     4 |      19.179 |     0.044 | 19.15–19.24  |     0.055 |    0.009 | 0.948–0.957    |
| BNN-BBB         |        60 |                     4 |      31.431 |     0.062 | 31.35–31.50  |     0.040 |    0.005 | 0.944–0.952    |
| Transformer-MDN |        30 |                     4 |      18.966 |     0.099 | 18.84–19.08  |     0.053 |    0.008 | 0.936–0.956    |
| Transformer-MDN |        60 |                     4 |      31.018 |     0.144 | 30.83–31.17  |     0.089 |    0.009 | 0.936–0.956    |

## E07 — real-time cost (batch-1, one forecast = all passes/members; idle 2-vCPU Colab CPU, single torch thread)

| model                 |   n_params |   cpu_ms |   step_ms |   forecast_ms |
|:----------------------|-----------:|---------:|----------:|--------------:|
| LSTM-Gauss            |      52358 |   0.497  | nan       |      nan      |
| DeepEnsemble (M=5)    |     261790 |   2.57   | nan       |      nan      |
| MC-Dropout (T=50)     |      52358 |  31.6    | nan       |      nan      |
| Transformer-MDN (K=3) |     102418 |   0.528  | nan       |      nan      |
| BNN-BBB (S=50)        |      37896 |  63.5    | nan       |      nan      |
| EKF (twin)            |          9 |   0.0695 |   0.00816 |        0.0616 |
| UKF (twin)            |          9 |   0.343  |   0.0289  |        0.315  |

The CGM cycle is 5 min = 300 000 ms; all models are several orders of magnitude below it. Twin: `step_ms` = one filter predict+update, `forecast_ms` = one 12-step forecast.

## Where everything is

| experiment        | main_file                             | exists   |
|:------------------|:--------------------------------------|:---------|
| E01_baseline      | runs/E01_baseline/REPORT.md           | True     |
| E02_future_inputs | runs/E02_future_inputs/FINDINGS.md    | True     |
| E03_sensitivity   | runs/E03_sensitivity/FINDINGS.md      | True     |
| E04_conformal     | runs/E04_conformal/FINDINGS.md        | True     |
| E05_twin_onestep  | runs/E05_twin_onestep/FINDINGS.md     | True     |
| E06_seeds         | runs/E06_seeds/06_metrics_overall.csv | True     |
| E07_latency       | runs/E07_latency/07_latency.csv       | True     |
| E08_hypo_safety   | runs/E08_hypo_safety/FINDINGS.md      | True     |
| E09_little_data   | runs/E09_little_data/FINDINGS.md      | True     |
| E10_difficult_conditions| runs/E10_difficult_conditions/FINDINGS.md| True     |
| E11_azt1d         | runs/E11_azt1d/FINDINGS.md            | True     |

Top level: `DECISIONS.md` (D1–D57, each with its justification and verification status), `EXPERIMENTS.md` (registry), `uq_t1d_pipeline.ipynb` (the run notebook), `code/` (single copy of all code), `runs/PIPELINE_v3.log` (timestamps of every automated step), `HANDOFF.md` (state after the first runtime loss; superseded by this summary).
