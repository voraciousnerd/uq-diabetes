# uq-diabetes — Uncertainty estimation for T1D glucose prediction with digital twins

*Εκτίμηση αβεβαιότητας στην πρόβλεψη γλυκόζης για ΣΔ1 με Ψηφιακά Δίδυμα* (thesis topic 4.3)

Comparison of **physiological digital twins with Bayesian filtering** (Bergman minimal model + Hovorka insulin/gut compartments, EKF and UKF, personalised per patient by MAP estimation) and **probabilistic deep learning** (Gaussian LSTM, MC-dropout, deep ensemble, Bayes-by-Backprop LSTM, Transformer with mixture-density head, each with split-conformal and adaptive-conformal calibration) on **OhioT1DM**, in terms of accuracy, quality of the uncertainty (calibration, coverage, hypoglycaemia) and real-time cost.

**Start here:** [`docs/SUMMARY.md`](docs/SUMMARY.md) (results and answers to the research questions) · [`docs/DECISIONS.md`](docs/DECISIONS.md) (39 methodological decisions, each with its justification and verification status) · [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Layout
```
code/                 all code that produced the results (single source of truth)
  uqgluc/             data.py (OhioT1DM parser, protocol), twin.py (EKF/UKF, numba), dl.py (models), evaluate.py, assemble.py
  fit_twins.py        per-patient twin identification (MAP, resumable)      run_dl.py / run_exp_dl.py   DL training (E01–E03, E06)
  run_eval.py         accuracy, UQ, conformal, strata, bootstrap, Wilcoxon  run_hypo.py                hypoglycaemia analysis
  run_e02_subset.py · run_e04.py · run_e07.py · make_report.py · make_summary.py · pipeline_v3.sh · pipeline_e06.sh
runs/<experiment>/    results of E01–E07: CSVs, figures, logs, FINDINGS.md (E01 also REPORT.md and EXECUTION_LOG.md)
notebooks/            uq_t1d_pipeline.ipynb — the Colab notebook that drove everything (image outputs stripped)
docs/                 summary, decisions, experiment registry, research plan (historical), literature
archive/              earlier local prototypes (superseded)
```

## Experiments
| ID | Question | Where |
|---|---|---|
| E01 | Twins vs probabilistic DL: accuracy, UQ quality, hypoglycaemia, cost | `runs/E01_baseline/REPORT.md`, `FINDINGS.md` |
| E02 | Value of known future meals/insulin | `runs/E02_future_inputs/FINDINGS.md` |
| E03 | Sensitivity to ensemble size, MC passes, mixture components | `runs/E03_sensitivity/FINDINGS.md` |
| E04 | Conformal calibration variants | `runs/E04_conformal/FINDINGS.md` |
| E05 | One-step vs multi-step identification objective of the twin | `runs/E05_twin_onestep/FINDINGS.md` |
| E06 | Training-seed variability | `runs/E06_seeds/FINDINGS.md` |
| E07 | Real-time latency | `runs/E07_latency/FINDINGS.md` |

## Data — not in this repository
OhioT1DM is distributed under a **Data Use Agreement** and must not be redistributed. This repository contains **no raw data**: no XML/zip files, no per-sample predictions (`*.npz` hold the true test glucose values and are git-ignored), and no figures of raw CGM traces. Only aggregate metrics, per-patient summary statistics and fitted twin parameters are included. To reproduce, obtain OhioT1DM from the dataset authors (Marling & Bunescu 2020) and place the XML files as expected by `code/uqgluc/data.py` (the notebook unzips `OhioT1DM_2018.zip`, `OhioT1DM_2020_train.zip`, `OhioT1DM_2020_test.zip` into one folder).

## Reproducing
The runs were executed on Google Colab (2 vCPU CPU runtime; DL models of E01–E03 on a GPU runtime). Follow `notebooks/uq_t1d_pipeline.ipynb`: set up the environment (`requirements.txt`), unzip the data, run the twin identification (`fit_twins.py`), DL training (`run_dl.py`, `run_exp_dl.py`), then `pipeline_v3.sh` / `pipeline_e06.sh` for evaluations. Trained weights (`*.pt`) and per-sample predictions are not versioned.

## Caveats
12 patients (wide confidence intervals; hypoglycaemic events concentrated in four patients); CGM censored at 40/400 mg/dL; E06 seeds partly GPU- and partly CPU-trained; the Ghimire et al. 2025 reference (decision D17) could not be located. See `docs/SUMMARY.md` and `runs/E01_baseline/EXECUTION_LOG.md` for all incidents, including the discarded first twin results (bug found and fixed) and the twin-v2 → v3 redesign.
