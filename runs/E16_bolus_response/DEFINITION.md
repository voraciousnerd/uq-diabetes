# E16: do accurate forecasters respond sensibly to insulin? (definition)

Frozen 2026-12-04, **before any run under it** (revised to ask whether uncertainty warns of wrong responses).

## What is already known to us (so this is not blind)
An unofficial probe on the **OhioT1DM test** boluses (no dose vs double dose; one saved version of most networks) showed
networks and Ridge often forecasting higher glucose after more insulin, worst 5 min after a bolus. The criteria below
were written after seeing that. AZT1D has not been probed and serves as the confirmation set.

## Prior work (the problem is known; we do not claim to have found it)
| Work | What it reports | How far read |
|---|---|---|
| [Namazi & Shakeri 2026](https://arxiv.org/abs/2605.00645) | In the UVA/Padova simulator several forecasters, including a linear one, predict the wrong direction when basal insulin changes; bolus responses are better but dose choice is still poor. Treatment confounding proposed | Parts of the text |
| [Ibrahim et al. 2026](https://doi.org/10.3389/fendo.2026.1958918) | Direction-of-response audit on real data incl. OhioT1DM; a soft monotonicity penalty reduces wrong directions | Automated summary only |
| [Rubin-Falcone et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11426357) | Two-stage training using well-timed bolus-meal pairs to obtain "control-ready" forecasters | Automated summary only |
| [PhyNet](https://pubmed.ncbi.nlm.nih.gov/42685163/) | Monotonic network for physiological consistency | Search summary only |

These must be read properly before any claim of novelty. What this study can add: the comparison of our uncertainty-aware
networks, linear models and a Kalman-filter twin on one protocol, and the link between forecast accuracy and response.

**Read properly on 2026-12-29 (D71). The table above is superseded by `docs/PRIOR_WORK_RESPONSE.md`.** In short: Ibrahim
et al. 2026 performs this same direction audit on OhioT1DM's own 12 participants and implements the monotonicity remedy;
Namazi & Shakeri 2026 does it on 643 subjects across four cohorts and tests the confounding explanation further than we
did; PhyNet does it on 848. **Our Q1 is therefore a replication, not a discovery, and the report must say so.** Every one
of those papers is point-forecast only, and the two read in full list uncertainty quantification as future work, so
**Q2 --- whether a model's own uncertainty warns that its response is wrong --- is what this experiment contributes.**
The Rubin-Falcone entry above could not be verified at all and should not be cited until someone reads it.

## Part 1: audit (no retraining of the saved models)
**Moments.** Every test bolus of at least 1 U with a valid E01 forecast origin. Forecast made 5 min after it (primary) or
35 min after (secondary).
- **Correction bolus (primary group):** no meal logged within 30 min before or after.
- **Meal bolus:** a meal logged in the 30 min before the forecast.
- Secondary subset: no other bolus of at least 1 U in the previous 3 h.

**Change.** Only that bolus is changed, and insulin on board is recomputed. Primary: 0.5x vs 1.5x the logged dose.
Secondary: 0 vs 2x. Exploratory: basal insulin in the previous hour at 0.5x vs 1.5x.

**Wrong response.** The forecast rises by more than 2.5 mg/dL from 0.5x to 1.5x. Also reported: any rise, the median change
per unit of insulin, and agreement between seeds. (The 2.5 mg/dL margin is our own choice.)

**Models.** Deep ensemble, Gaussian LSTM (10 seeds), MC-dropout, Bayesian LSTM and Transformer-MDN (all saved seeds),
point LSTM (retrained as in E15), ARX, Ridge, EKF and UKF twins.

**Primary measure.** Share of wrong responses per patient, averaged over patients, with a bootstrap 95 % interval,
at 30 and 60 min.

**Pass mark.** A model "responds acceptably in direction" if that share is at most **5 %** at both horizons.
(Our own choice, not a clinical standard.) Passing does **not** show that the size of the response is correct.
The twins pass by construction; for them only the size is informative.

**Uncertainty questions (not probed beforehand).** On correction boluses, 5 min after:
- **Q2a, confidently wrong (primary).** Among moments where the mean of the 10 Gaussian-LSTM seeds responds wrongly, the
  share where at least 9 of the 10 seeds raise the forecast.
- **Q2b, warning signal (primary).** Can uncertainty **at the logged dose** tell wrong from acceptable responses of the
  deep ensemble (seeds 0-4)? AUROC of the disagreement between members, per patient (patients with at least 5 of each
  kind), then averaged. A warning is called useful if AUROC is at least **0.70** (our own choice). Total predictive spread,
  and MC-dropout, Bayesian LSTM and Transformer-MDN spread, are exploratory.
- **Q2c (exploratory).** Does predictive spread or disagreement grow when the dose is doubled?

Neither search done before freezing found a study of Q2; this is not a systematic review. Models trained on the same
records may agree on the same error, so a negative answer to Q2b would not be surprising.

**Data sets.** OhioT1DM (not blind) and AZT1D with the OhioT1DM-trained models (confirmation). Before any AZT1D model run:
count the moments; AZT1D is usable if at least 10 subjects together give at least 100 correction moments. Twins on AZT1D are the zero-data twins of E11 (population prior values; the same for everyone), EKF and UKF.

**Why it happens (exploratory).** Association in the training data between bolus size and the following glucose change;
wrong-response share split by whether glucose was rising before the bolus, and by time since the bolus.

## Part 2: can it be fixed? (only if some network fails Part 1)
- **A.** The same LSTM with a training penalty on forecasts that rise when insulin is increased.
- **B.** The twin's forecast, or its insulin-effect term, combined with a data-driven model.

Settings are chosen on validation data only. A remedy **succeeds** if it meets the 5 % mark **and** its mean per-patient
RMSE is no more than 1 % worse than the unchanged model (the margin used in E15). Details are to be fixed in writing
before Part 2 runs.

## Part 3: future work, not part of this run
A simulator study (known true response), varying how tightly insulin is tied to meals and high glucose in the training data,
to test whether that tie causes the wrong responses and to measure their size.

## What this study cannot show
- The true effect of a different dose: it is never observed. Magnitudes would need a simulator (as in Namazi & Shakeri).
- That any model is safe for dosing. A model can respond in the right direction and still choose a dangerous dose.
- Clinical benefit or harm.
