# E19: can the two families be combined? (findings)

Run on Colab (Tesla T4) 2026-12-29. Definition: `DEFINITION.md`, frozen before the run (D69). Code: `code/run_e19.py`.
**All 12 OhioT1DM patients**, not a pilot. Not blind. Pass marks taken unchanged from E16 Part 2.

## Headline
**The hybrid fails both marks, and it fails them in the way we wrote down in advance.** It keeps most of the networks'
accuracy, loses a little, and — the important part — **throws away the twin's correct insulin response**. The base it
is built on is right 100 % of the time; the hybrid is wrong a quarter of the time.

## Accuracy: fails (mark: RMSE no more than 1 % worse than the plain network)
Median CRPS over 12 patients, mg/dL:

| Model | val 30 | val 60 | test 30 | test 60 |
|---|---|---|---|---|
| Deep ensemble | **10.27** | **17.96** | **9.16** | **15.45** |
| LSTM-Gauss | 10.46 | 18.19 | 9.27 | 15.73 |
| **Hybrid-Ensemble** | 10.71 | 18.80 | 9.64 | 16.59 |
| **Hybrid-LSTM** | 10.85 | 19.02 | 9.70 | 16.75 |
| EKF twin (E12) | 11.80 | 20.97 | 10.69 | 19.08 |

The hybrid lands **between** the plain networks and the twin, and much closer to the networks. Against the pre-set
mark, mean per-patient validation RMSE is 3.3–4.3 % worse than the corresponding plain network — four clear failures:

| Comparison | val 30 | val 60 |
|---|---|---|
| Hybrid-LSTM vs LSTM-Gauss | 21.51 vs 20.82 (+3.3 %) | 35.54 vs 34.07 (+4.3 %) |
| Hybrid-Ensemble vs DeepEnsemble | 21.36 vs 20.61 (+3.6 %) | 35.19 vs 33.79 (+4.2 %) |

So **giving a network the twin's forecast makes it slightly worse, not better.** Whatever the twin knows about this
patient, the network had already extracted from the same inputs.

## Data recovered 2026-12-30

Until this date this directory held only `DEFINITION.md` and `FINDINGS.md`, and the figures below were quoted from
nowhere a reader could check. The run's outputs had in fact been produced on Colab and saved to Drive, but never copied
into the repository. They were copied in on 2026-12-30 (`19_per_patient.csv`, `19_response_per_patient.csv`,
`19_response_summary.csv`, `19_summary_median.csv`, `19_train.json` and the three stage logs) and **every number in
this file reproduces from them exactly**. Nothing here was changed. The trained weights and the per-sample prediction
archives stay out of the repository, as the data agreement requires. The figures are now registered in
`code/verify_report.py`.

## Consistency: fails badly (mark: at most 5 % wrong directions)
E16's protocol, test correction boluses, forecast 5 min after the dose:

| Model | 30 min wrong | 60 min wrong | mg/dL per unit (30 / 60) |
|---|---|---|---|
| EKF twin alone | **0.0 %** | **0.0 %** | −0.42 / −1.58 |
| Hybrid-Ensemble | **24.6 %** | 10.1 % | −0.25 / −2.43 |
| Hybrid-LSTM | **25.1 %** | 13.4 % | −0.15 / −2.51 |

**The base forecast is correct on every single moment. The hybrid, built on top of it, is wrong on a quarter of them.**
The network's learned correction does not merely dilute the twin's insulin response — it reverses it often enough to
fail the mark five times over.

Two qualifications, both real. The hybrid is **better than a plain network**: E16 measured 38 % wrong at 30 min for the
deep ensemble on this data set, against 24.6 % here, so some of the twin's correctness does survive. And the hybrid's
*magnitude* of response at 60 min (−2.4 to −2.5 mg/dL per unit) is larger than the twin's own (−1.58), so the
correction adds variance in both directions rather than systematically cancelling the physiology.

## The prediction we recorded before running
From `DEFINITION.md` and D69, written before any training:

> We do **not** expect the residual hybrid to guarantee a correct insulin response. The twin's response is present in
> the base forecast, but nothing prevents the network's correction from cancelling it… Should the cancellation happen,
> that is a result rather than a failure: it would show that the wrong responses come from the data rather than from a
> missing physiological prior, and would argue for a model *constrained* to be monotonic in insulin instead of merely
> informed by physiology.

That is what happened. **Physiology supplied as an input is not enough; it has to be enforced as a constraint.**

This is worth more than the null itself, because it independently supports the design choice of the published remedies
from the opposite direction. Ibrahim et al. 2026 add a monotonicity *penalty* and PhyNet constrains the *architecture*;
both chose to constrain rather than to inform. E19 shows what happens if you only inform: you inherit a perfect base
and the learned correction throws the correctness away.

## What this does not show
That no hybrid can work — only that this one, the minimal residual form, does not. A hybrid that constrains the
correction to be monotone in insulin is untested and is the obvious next design. Nothing about statistical
significance: 12 patients, not blind, and the test split has been seen throughout this project. The response audit
uses E16's 5-minute origin, which E18b showed is an early place to measure magnitudes — the *direction* counts are
unaffected, but the per-unit figures should be read with that in mind.
