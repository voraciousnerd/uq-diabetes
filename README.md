# Uncertainty Estimation in Glucose Prediction for T1DM

Compares **physiological digital twins with Bayesian filtering** (Bergman + Hovorka model, EKF and UKF, fitted per patient) with **probabilistic deep learning** (Gaussian LSTM, MC-dropout, deep ensemble, Bayesian LSTM, Transformer-MDN, with conformal calibration), and with linear baselines, on accuracy, quality of the uncertainty and cost.

## Results (so far)
On OhioT1DM, probabilistic deep learning forecasts more accurately than the twin, with narrower intervals at similar
coverage. A linear model also beats the twin and stays about 11-12 % behind the best network; that ordering is confirmed
on a second data set (AZT1D, 23 people, E17). Forecasting better is not the same as being safe for dosing: the
data-driven models often predict higher glucose after more insulin, and their uncertainty does not warn (E16).

Three further physiological twins, built from their primary papers (Kanderian 2009, Hovorka 2004, ReplayBG), were added
to answer the obvious objection that only one simple twin had been tried (E18). On a 4-patient pilot all of them are
numerically stable, none reaches the accuracy pass mark, and the most complex of the three is the worst. In every arm the
fitted sensor noise sits at its floor while the glucose process noise is very large, which suggests these twins forecast
by tracking the sensor rather than by simulating the body. **So the caveat is now narrower but still stands: this is not
a verdict on physiological models in general.**


## Layout
```
report/      report.pdf (full) and summary.pdf (short); LaTeX sources, figures, tables and figure scripts in report/src/
docs/        experiment registry, decision log, supervisor feedback, literature, reference list
code/        all code that produced the results; shared modules in code/uqgluc/
runs/        results per experiment: findings, CSV tables, fitted parameters
notebooks/   Colab notebook that drove E01-E07 (historical record)
```
Run logs, per-fit outputs and other intermediate files were removed from the main branch on 2026-12-04.
They remain at the git tag `full-history`.

## Data NOT available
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
