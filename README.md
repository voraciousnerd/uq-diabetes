# uq-diabetes: uncertainty estimation in glucose forecasting for type 1 diabetes

*Εκτίμηση αβεβαιότητας στην πρόβλεψη γλυκόζης για ΣΔ1 με Ψηφιακά Δίδυμα* (project 4.3)

Compares **physiological digital twins with Bayesian filtering** (Bergman + Hovorka model, EKF and UKF, fitted per patient) with **probabilistic deep learning** (Gaussian LSTM, MC-dropout, deep ensemble, Bayesian LSTM, Transformer-MDN, with conformal calibration) on accuracy, quality of the uncertainty and cost.

## Where to start
| You want | Read |
|---|---|
| The whole project, explained for a newcomer | [`report/paper.pdf`](report/paper.pdf) |
| Why each choice was made | [`docs/DECISIONS.md`](docs/DECISIONS.md) |
| The list of experiments | [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) |
| The details of one experiment | `runs/<experiment>/FINDINGS.md` |
| Related literature | [`docs/literature.md`](docs/literature.md), `references/` |

## Layout
```
report/      the report (paper.tex, paper.pdf) and make_figs.py, which builds the E01-E07 figures and tables
docs/        decision log, experiment registry, literature map
code/        all code that produced the results; shared modules in code/uqgluc/
runs/        results per experiment: CSVs, fitted parameters, logs, findings
notebooks/   Colab notebook that drove E01-E07
references/  reference list (Zotero export)
```

## Data are not in this repository
OhioT1DM is distributed under a **Data Use Agreement** and must not be redistributed. There is no raw data here, no per-sample predictions (`*.npz`) and no figures of raw glucose traces. Request OhioT1DM from its authors (Marling and Bunescu, 2020). AZT1D (second data set) is on Mendeley Data, doi:10.17632/gk9m674wcx.1, CC BY 4.0.

## Reproducing
Runs were done on Google Colab (2-CPU runtime; some network training on a GPU). Package versions are in `requirements.txt`. Unzip the three OhioT1DM archives into one folder (`<data>`). Each script states its usage at the top.

| Experiment | Scripts, in order |
|---|---|
| E01-E07 | the notebook; `fit_twins.py`, `run_dl.py`, `run_exp_dl.py`, then `pipeline_v3.sh`, `pipeline_e06.sh` |
| E08 | `run_e08_counts.py`, `run_e08.py`, `run_e08b.py` |
| E09 | `run_e09_twin.py`, `run_e09_dl.py`, `run_e09_eval.py` |
| E10 | `run_e10.py` |
| E11 | `run_e11.py` (`audit`, `twin`, `dl`, `eval`) |
| E12 | `run_e12.py` (`fit`, `eval`) |
| E13 | `run_e13.py` (`fit`, `eval`), then `run_e13_diag.py`; needs the E12 parameters |

The notebook is a historical record: its cells that build `SUMMARY.md` or `REPORT.md` refer to files since removed (the report replaces them) and can be skipped.

Trained weights and per-sample predictions are not versioned, so later experiments that reuse them need E01-E03 to be run first. The plain maximum-likelihood fits in `runs/E01_baseline/archive_twin_v2/` are **needed**: the twin priors and E09 are built from them.

## Main caveats
12 patients on OhioT1DM; follow-up experiments (E08 onwards) are not blind and E09-E11 still await team review; one particular, simple twin was tested.
