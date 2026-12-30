# E16: response to insulin, and whether uncertainty warns of wrong responses (findings)

Run on Colab (GPU) on 2026-12-04. Definition: `DEFINITION.md`, frozen before the run. Code: `code/run_e16.py`.
OhioT1DM is **not blind**; AZT1D had not been probed; the uncertainty questions were new.

**Change during the run.** The first OhioT1DM run stopped at its twin check: UKF forecasts differed from the saved E01 ones
by up to 0.07 mg/dL. The unchanged E01 filter, rerun on the same machine, differed by up to 0.23, so the cause is the
machine. The check was changed to compare the shortcut with a full run on the same machine (difference 0.0000), and both
data sets were rerun.

## Main results
1. **No data-driven model passed.** After a correction bolus, networks often forecast a higher glucose for 1.5x the dose than
   for 0.5x. This holds on both data sets. The twins never do, **by construction**.
2. **The wrong answers are confident.** Of the moments where the 10-seed LSTM mean was wrong, 88-98 % had at least 9 of
   10 seeds agreeing on the rise.
3. **Disagreement between ensemble members does not warn.** AUROC 0.43-0.56 (0.5 is guessing; "useful" was set at 0.70).

## Q1. Share of wrong responses (primary: correction bolus, 5 min after, 0.5x vs 1.5x, rise > 2.5 mg/dL)
Per-patient shares averaged. Pass mark: at most 5 % at both horizons.

| Model | OhioT1DM 30 | OhioT1DM 60 | AZT1D 30 | AZT1D 60 |
|---|---|---|---|---|
| Deep ensemble | 38 % | 27 % | 28 % | 14 % |
| Gaussian LSTM | 42 % | 28 % | 32 % | 15 % |
| MC-dropout | 36 % | 23 % | 29 % | 13 % |
| Bayesian LSTM | 46 % | 27 % | 39 % | 16 % |
| Transformer-MDN | 60 % | 46 % | 45 % | 31 % |
| Point LSTM (no uncertainty) | 45 % | 33 % | 25 % | 13 % |
| Ridge | 41 % | 0 % | 9 % | 0 % |
| ARX | 43 % | 0 % | 10 % | 0 % |
| EKF and UKF twins | 0 % | 0 % | 0 % | 0 % |

OhioT1DM: 280 moments, 12 people. AZT1D: 456 moments, 18 people. Confidence intervals and seed ranges:
`*/16_response.csv` (deep ensemble, 30 min: 21-56 % and 18-39 %).

## Q2. Does uncertainty warn? (correction bolus, 5 min after; 30 / 60 min)
| | OhioT1DM | AZT1D |
|---|---|---|
| Q2a: wrong moments with at least 9/10 LSTM seeds rising | 95 % / 88 % | 98 % / 90 % |
| Q2b: AUROC of ensemble disagreement (primary) | 0.45 / 0.56 | 0.43 / 0.49 |
| Q2b: AUROC of Transformer total spread (exploratory) | 0.64 / 0.67 | 0.65 / 0.71 |
| Q2c: disagreement when the dose is doubled, median ratio | 1.12 / 1.06 | 1.16 / 1.07 |

MC-dropout and Bayesian LSTM disagreement: AUROC 0.40-0.63. The one exploratory value above 0.70 is one of many
comparisons and should not be relied on.

## Exploratory
- **Time:** 35 min after the bolus the wrong share is much lower (deep ensemble: about 10 % on OhioT1DM, 2-3 % on AZT1D).
- **Meal boluses** also show wrong responses 5 min after.
- **Glucose trend:** 5 min after a correction bolus, wrong responses are more frequent when glucose was **not** already
  rising (ensemble, 30 min: 68 % vs 34 % on OhioT1DM; 51 % vs 24 % on AZT1D). One possible reading is that the models
  learned that a bolus announces a meal. Not tested.
- **Basal insulin** (previous hour, 0.5x vs 1.5x): few wrong responses (0-3 %), except the Transformer (6-17 %).
- **Training data:** the simple association between bolus and later glucose change is **weak** (correlation +0.06 at
  30 min, -0.02 at 60; mean change +3 mg/dL after a bolus at 30 min against -0.4 otherwise). It points the same way as
  the errors at 30 min but does **not** establish confounding as the cause.
- **Size:** responses are small for every model, including the twins (about 1 mg/dL per unit or less within 60 min).
- **Accuracy on the same moments** is similar across models (OhioT1DM RMSE 24-26 at 30 min; repeat-last-value 32).

## Not run
Part 2 of the definition (repairing the response) was not run, although its condition was met; it is listed as
future work in the report. Part 3 was future work by definition.

## What this does not show
The true effect of a different dose, which is never observed. That any model is safe: a correct direction says nothing about
size or about dose choice. The cause. AZT1D is an automated-delivery cohort with different logging, and some boluses
without a logged meal may have covered food. Twelve and eighteen people.


## Defect found 2026-12-30 (no published claim affected)

`azt1d/16_training_association.csv` contains **OhioT1DM** numbers, not AZT1D ones: the block that computes it in
`code/run_e16.py` always iterates the Ohio patients regardless of the cohort the run was for, so the two cohort copies
of the file are byte-identical. Found by scanning the repository for files with identical content.

**Blast radius: none.** The file is an exploratory side-output; a search of the whole repository shows it is written and
never read - no table, figure, finding or report sentence rests on it. The experiments are closed, so the code was not
changed and E16 was not re-run; the defect is recorded in a comment at the point it occurs. The AZT1D copy should be
read as Ohio or deleted, not quoted as AZT1D.
