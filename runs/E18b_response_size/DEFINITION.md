# E18b: how much of the insulin response survives fitting? (definition)

Frozen 2026-12-29, **before any run under it**. Decision: D68. Code: `code/run_e18_response.py`.

## Question
The E18 twins are fitted by MAP inside an EKF. Do their forecasts still respond to a change of insulin dose by a
physiologically meaningful **amount**, or does fitting leave a filter that tracks the CGM and ignores the insulin pathway?

## Why this and not the direction test
E16 already audited the **direction** of the response for the networks, the linear models and the EKF/UKF twin v3, on both
data sets (`runs/E16_bolus_response/FINDINGS.md`). Its definition states: *"The twins pass by construction; for them only
the size is informative."* Every E18 arm is a physiological model in which insulin lowers glucose by construction, so a
direction audit of them would return zeros and add nothing. E16 also found that the response **size** is about
1 mg/dL per unit or less within 60 min for every model, twins included, which is the open question it left.

Two E18 results point the same way: the fitted Kanderian parameters are not identifiable (q_G 86-157, SI 1.2e-4 to 5.7e-4,
q_D from ~0 to 1342), and the richer physiology of H04/RBG buys little accuracy. Both are consistent with the filter
forecasting by tracking rather than by physiology. This experiment tests that reading directly.

## Protocol
**Moments.** As E16 Part 1: every **test**-split bolus of at least 1 U with a valid E01 forecast origin, correction boluses
only (no carbohydrate logged within 30 min before or after), forecast origin 5 min (1 step) after the bolus.
Report the moment count per patient before any metric; a patient with fewer than 10 moments is reported but excluded
from the medians.

**Change.** That bolus only, at 0.5x and 1.5x the logged dose, as E16's primary comparison. Insulin on board follows from
the filter's own integration. The filter is re-run from the start of the record for each dose, so the CGM correction
before the origin is applied exactly as in a real forecast.

**Measure (primary).** Forecast change per unit of insulin:
`(mu[1.5x] - mu[0.5x]) / (1.0 * dose)` in mg/dL per unit, at 30 and 60 min. Median over moments within a patient,
then median over patients. A physiological response is **negative**.

**Arms.** MVP (Kanderian), H04 (Hovorka 2004), RBG (ReplayBG), each twice:
- at the **fitted** parameters from the E18 pilot (`<arm>/twin/<pid>.json`);
- at the **published population values** (`start_vector`, the same vector the fit starts from) — the reference.

Both use the same moments, the same code path and the same patients, so the only difference is the parameter vector.
Arms S and B are not included: they are the E12 twin v3 plus repairs, and E16 already measured twin v3's response.

**Pass mark.** An arm **keeps its insulin response** if the fitted median response per unit is at least **50 %** of the
same model's response at published values, at both horizons. 50 % is our own choice, not a clinical standard. The
reference is the same model rather than a literature figure, so the mark does not depend on an external simulator.

**Also reported (not pass marks).** Share of wrong directions (expected 0 %, confirmatory); the response at 0 vs 2x dose;
the per-patient spread; the E16 EKF twin v3 figure for context.

## What this cannot show
The true effect of a different dose: it is never observed, so there is no ground truth for the size. 60 min is early in
insulin action, so the absolute numbers are small for any correct model; this is why the comparison is against the same
model at published values rather than against an absolute threshold. The Kalman correction damps the response, and that
damping is part of what is measured, not a confound to remove. Four patients, OhioT1DM only, test split already seen
elsewhere in the project, so **not blind**. A null or bad result is reported as is.
