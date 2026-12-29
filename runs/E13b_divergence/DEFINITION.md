# E13b: why do the fitted twins of simulated patients 584 and 588 diverge? (definition)

Written 2026-12-29, **before the diagnosis was run**. Post-hoc: E13 (D59) had already shown that the fitted twins of simulated patients 584 and 588 produce impossible forecasts
(below 0 or above 700 mg/dL, or not a number) while the true-parameter twin does not, and the cause was left open. No existing result is changed.
Code: `code/run_e13b_divergence.py`. Input: the saved E13 parameters (`runs/E13_simulated_recovery/twin/*.json`); the simulated CGM is rebuilt from the saved seed.

## Questions
1. When, and in which part (fit, validation, test), do the forecasts first become impossible? Which state or parameter drives it?
2. Is it a **parameter** problem (which fitted parameter, replaced by its true value, removes the divergence?) or a **filter** problem (the filter diverges even with plausible parameters)?

## What is computed (EKF only, patients 584 and 588; 559 as a healthy control)
- For the true, E01-v3 and continued parameters: the share of impossible 60-minute forecast means per part, the largest absolute CGM-bias state b and insulin-action state X,
  the lowest and highest glucose state, the share of time the glucose state sits at its clipping limits (20 and 600 mg/dL), the largest state variances, and the state vector at the first impossible forecast.
- Daily summaries of the same quantities (aggregates, no patient data).
- **One-at-a-time swap:** for each of the 9 fitted parameters, put the TRUE value into the v3 and continued fit and recompute the share of impossible forecasts.
  A parameter whose swap removes the divergence is a cause; if no single swap does, the cause is a combination.

## Hypotheses written down in advance (from reading `uqgluc/twin.py` and the E13 findings)
- H1: the CGM-bias state b (a random walk with process noise q_b) drifts far from zero in the forecast period and adds to a clipped glucose state, so the mean forecast G + b leaves 0-700.
- H2: a fitted insulin-action parameter (p3) or the glucose clipping at 20 and 600 mg/dL makes the twin hit its limits when the true twin does not.
- H3 (listed in E13, untested there): the zero-clipping of the gut states creates a positive drift when the gut noise is large.
These are not exclusive. The result decides; no pass mark, descriptive only.

## Limits
Simulated data come from the same equations (E13 limits apply). One replicate per patient. The diagnosis does not fix anything; a fix (a stability check or a bounded bias state) needs its own definition (see the E18 draft, D65).
