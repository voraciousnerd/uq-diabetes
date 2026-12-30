# Uncertainty estimation in glucose prediction for type 1 diabetes

Do physiological digital twins or probabilistic neural networks give the more trustworthy 30- and
60-minute glucose forecast? Twenty-two experiments on OhioT1DM (12 people) and AZT1D (23 people).

**Start at section 2 of [`report/report.pdf`](report/report.pdf).** It states the argument in four
pages; the rest of the report supports it. [`report/summary.pdf`](report/summary.pdf) is shorter still.

## What we found

- On accuracy the data-driven models win — and **so does ridge regression**, so the axis is
  data-driven against physiological, not deep against shallow.
- Six explanations for the twin's deficit were tested; none stands. Three further published twins,
  up to eleven states, do not close the gap.
- Change the question to *what if I take this dose* and the ranking **inverts**: the twins cannot
  answer in the wrong direction, the data-driven models often do, and their own uncertainty does
  not warn. This is the contribution.
- Combining the two fails: the hybrid keeps the accuracy and discards the physiology.

## Layout

```
report/   report.pdf, summary.pdf; LaTeX sources and figure scripts in report/src/
docs/     experiment registry, decision log, prior work, bibliography
code/     everything that produced the results; shared modules in code/uqgluc/
runs/     one folder per experiment: definition, findings, CSV results
```

Run logs and intermediate files live at the git tag `full-history`, not on `main`.

## The data is not here

OhioT1DM is under a **Data Use Agreement**: no raw data, no per-sample predictions and no trained
weights are in this repository. Request it from Marling and Bunescu (2020). AZT1D is on Mendeley
Data, doi:10.17632/gk9m674wcx.1, CC BY 4.0.

## Running it

Versions are in `requirements.txt`; the order of scripts per experiment is in
[`code/README.md`](code/README.md). Before any commit that touches the report:

```
python -I code/verify_report.py
```

It recomputes every figure the report quotes by hand from the CSVs and exits 1 on a mismatch.

## Limits

- 12 people in the development cohort, 23 in the external one.
- From E08 onward, experiments were designed after earlier results had been seen. Not blind.
- The twins are the ones we built, under our protocol. This is not a verdict on physiological
  modelling in general.
