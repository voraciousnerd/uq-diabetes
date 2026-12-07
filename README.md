# uq-diabetes: uncertainty estimation in glucose forecasting for type 1 diabetes

*Εκτίμηση αβεβαιότητας στην πρόβλεψη γλυκόζης για ΣΔ1 με Ψηφιακά Δίδυμα* (project 4.3)

Compares **physiological digital twins with Bayesian filtering** (Bergman + Hovorka model, EKF and UKF, fitted per patient) with **probabilistic deep learning** (Gaussian LSTM, MC-dropout, deep ensemble, Bayesian LSTM, Transformer-MDN, with conformal calibration), and with linear baselines, on accuracy, quality of the uncertainty and cost.

## Main result so far
On OhioT1DM, probabilistic deep learning forecasts more accurately than this twin, with narrower intervals at similar
coverage. A linear model also beats the twin and stays about 11-12 % behind the best network. This concerns one simple
twin; it is not a verdict on physiological models in general. Forecasting better is not the same as being safe
for dosing: the data-driven models often predict higher glucose after more insulin (E16).

## Where to start
| You want | Read |
|---|---|
| The whole project, explained for a newcomer, with future work | [`report/report.pdf`](report/report.pdf) |
| A short technical summary of every step | [`report/summary.pdf`](report/summary.pdf) |
| The experiments grouped by goal | [`runs/README.md`](runs/README.md) |
| The list of experiments | [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) |
| Why each choice was made | [`docs/DECISIONS.md`](docs/DECISIONS.md) |
| The details of one experiment | `runs/<experiment>/FINDINGS.md` |
| Related literature | [`docs/literature.md`](docs/literature.md) |
| What each script does | [`code/README.md`](code/README.md) |

## Layout
```
report/      report.pdf (full) and summary.pdf (short); LaTeX sources, figures, tables and figure scripts in report/src/
docs/        experiment registry, decision log, literature, reference list
code/        all code that produced the results; shared modules in code/uqgluc/
runs/        results per experiment: findings, CSV tables, fitted parameters
notebooks/   Colab notebook that drove E01-E07 (historical record)
```
Run logs, per-fit outputs and other intermediate files were removed from the main branch on 2026-12-04.
They remain at the git tag `full-history`.

## Data are not in this repository
OhioT1DM is distributed under a **Data Use Agreement** and must not be redistributed. There is no raw data here, no per-sample predictions (`*.npz`) and no figures of raw glucose traces. Request OhioT1DM from its authors (Marling and Bunescu, 2020). AZT1D (second data set) is on Mendeley Data, doi:10.17632/gk9m674wcx.1, CC BY 4.0.

## Reproducing
Runs were done on Google Colab (2-CPU runtime; some network training on a GPU). Package versions are in
`requirements.txt`. Unzip the three OhioT1DM archives into one folder (`<data>`). The order of scripts per experiment
is in [`code/README.md`](code/README.md).

The notebook's cells that build `SUMMARY.md` or `REPORT.md` refer to files since removed and can be skipped.

Trained weights and per-sample predictions are not versioned, so later experiments that reuse them need E01-E03 to be
run first. The plain maximum-likelihood fits in `runs/E01_baseline/archive_twin_v2/` are **needed**: the twin priors
and E09 are built from them.

## Limitations
- **Small sample:** the main results come from 12 people (OhioT1DM).
- **Follow-up experiments are exploratory:** from E08 onwards, they were designed after some earlier results had been seen.
- **One twin:** a single, simple physiological model was tested, so the results do not apply to physiological models in general.
