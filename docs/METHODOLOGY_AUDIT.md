# Methodology audit, 2026-12-29

Written after a session in which two mechanistic claims were made and withdrawn. The question behind it: is this
project's methodology sound, or has it become a pile of experiments with conclusions attached afterwards? I read the
code rather than the documentation wherever a claim could be checked: `uqgluc/data.py` (splits, origins),
`uqgluc/evaluate.py` (metrics, conformal), `uqgluc/twin.py`, `twin2.py`, `twin3.py` (priors, objectives, filters),
`run_dl.py` (network training) and my own `run_e18_response.py` and `run_e19.py`.

## The foundation is sound
This is the part that matters most, and it holds up.

- **No leakage into the forecast origins.** `origins()` requires a *real, never-interpolated* CGM sample at the origin
  **and** at every target. Short-gap interpolation (≤ 30 min, D7) fills the input window only, and because the origin
  itself must be observed, every interpolated point inside the window is bracketed by two observations at or before the
  origin. Nothing from after the origin can reach the inputs. This is exactly the trap HUPA-UCM falls into (D70), and
  it is handled correctly here.
- **Honest temporal splits.** fit / val / test are chronological, with the official OhioT1DM train–test boundary kept
  and a `gap` region between them; test scoring starts an hour after the first test sample (D3) so the filter is not
  judged while warming up.
- **Proper scoring rules.** CRPS is the closed-form Gaussian-mixture expression (Grimit et al. 2006), not a sampled
  approximation; the interval score is Gneiting & Raftery 2007 eq. 43; calibration is measured from the PIT.
- **Conformal done correctly.** Split conformal uses the finite-sample level `ceil((n+1)(1-α))/n` (Lei et al. 2018)
  with the conservative "higher" quantile rule, not the naive empirical quantile.
- **Identical origin sets across model families.** The twins, the networks and the linear models are all evaluated at
  the origins `origins()` returns for the same `L_REQ`, so the comparison is like-for-like.

A project with these four properties is not producing random results. Whatever else is wrong, the measurements mean
what they say.

## Defect 1: the priors are on the wrong parameters
**This is the real finding of the audit.** In every twin module, priors are placed on the *physiological* parameters
and **none at all on the filter's noise parameters**:

| Module | Prior on | No prior on |
|---|---|---|
| `twin.py` | a subset of the physiological parameters, plus a trust region | — |
| `twin2.py` | first `NPAR` physiological parameters (6 for H04, 5 for MVP) | `qG, qX, qD, R` |
| `twin3.py` | all 8 physiological parameters | `qG, qX, qD, R` |

So we regularised the quantities we know **least** about — this patient's insulin sensitivity, with prior widths that
`twin2.py` itself marks as "OUR choice" — and left completely free the one quantity we know **most** about: how noisy a
CGM sensor is. Published accuracy figures for these sensors exist; we used none of them.

The consequence is visible in every result. `R` is the CGM noise **variance** in (mg/dL)², floored at `R_MIN = 1.0`,
and **every arm sits at or beside that floor** — exactly at it in S, B and in all twelve of the ReplayBG run, and at
4.82 and 6.13 in two of the four Kanderian fits. *(Corrected 2026-12-30: this said "every arm and every patient sits
exactly on that floor", which the committed parameter files do not support; Hovorka's fitted parameters were never
kept, so that arm cannot be checked here at all.)* The fits
therefore assert that the sensor is accurate to about **±1 mg/dL**. No CGM is. The optimiser pushed against the floor,
so it wanted to go lower still. Meanwhile `qG`, the process noise that expresses distrust of the model's own equations,
runs unconstrained: 28 to 117 on the twelve-patient ReplayBG run, with the meal-absorption term `qD` reaching 1792.
*(Corrected 2026-12-30: this said `qG` runs "from 62 to 1868". No committed parameter file reproduces that range for
`qG`; the thousands belong to `qD`.)*

This is a defect in the prior specification, not an interpretation of one. It is also the honest, defensible version of
the "the twin tracks the sensor" story that was twice over-claimed and withdrawn this session: we do not know that the
forecasts come from tracking, but we do know the fit assigns the sensor an impossible accuracy, and that the trust
allocation between model and sensor was decided purely by likelihood with no prior at all.

It also explains the difference from Cappon et al. 2023 (D72), who identify physiological parameters only and keep the
filter's noise **fixed**. Two studies, the same data, the same kind of model, and opposite treatment of exactly this
choice.

## Defect 2: E18b's reference is not comparable across arms
`twin2.start_vector` rescales the insulin sensitivities so the model reproduces each patient's median glucose;
`twin3.start_vector` ignores the data and returns published values. E18b's "percentage kept" therefore measures against
a patient-tuned reference for Kanderian and Hovorka and an untuned one for ReplayBG. Already recorded in D68's status,
and the reason the trade-off claim was withdrawn.

**Correction, same day: this cannot be fixed by making the two match, and the reason is structural.** The scaling
exists in `twin2` because the Hovorka and Kanderian steady states depend on the insulin sensitivities, and at OhioT1DM
doses the unscaled published values drive the model to the glucose floor. In the ReplayBG model the steady state at
constant basal is $G_b$ *by construction* — it falls straight out of the glucose equation — and $G_b$ is itself a
fitted parameter with a prior. Scaling its insulin sensitivity would not move its resting glucose at all, so there is
no equivalent operation to apply.

The conclusion is therefore about the metric, not the code: **"percentage of the published response kept" is not
well defined across models whose published parameterisations are anchored differently.** E18b should report the
**absolute** fitted response as its primary measure, which needs no reference, and keep the ratio as a secondary,
caveated figure. The within-arm analysis that sank the trade-off claim already used absolute responses and is
unaffected.

## Asymmetries that are not defects, but must be disclosed
- **Pooled networks against per-patient twins.** Every network is trained on all 12 patients pooled; every twin is
  fitted to one patient alone. These are different paradigms, and the report says so descriptively (§1) but does not
  name it in "Why might the twin lose?", where it belongs. Note it cuts *in the twin's favour* — the twin is
  personalised and still loses — which makes the result stronger, not weaker.
- **Prior widths: ours against published.** ReplayBG's priors come from its authors' code; Kanderian's and Hovorka's
  are our choices. RBG being the best arm may reflect better priors rather than better equations. The report already
  says this; keep it.
- **Free-parameter counts differ** (MVP 9, H04 10, RBG 12). Not monotone with performance — H04 has more than MVP and
  does worse — but it is a difference between arms.
- **Networks see the time of day; twins do not.** Already in the report's "Other possible handicaps".

## Errors of mine, this session
Two mechanistic claims were made from suggestive numbers and withdrawn within hours: "fitting switches the physiology
off" (refuted by E18b) and "accuracy and physiology trade off across arms" (refuted by a within-arm correlation of
−0.02 over 12 paired points). Both were built on patterns across 3–4 points before any test. The pattern to correct is
mine, not the project's: **the experiments have been pre-registered and the tests have worked; the narration ran ahead
of them.** Mechanistic stories from me should be treated as hypotheses until a pre-registered test has run.

## What the next experiment should be, and why
Not "override the noise and see what happens" — that was framed around a narrative. The audit gives a better reason:
**the prior specification is inverted, and fixing it is a methodological correction we would have to make even if no
interesting result came of it.** That is the right basis for E21, and whatever it shows is reportable.
Full definition to be frozen before any run, as always.

Still out of budget and unchanged: the 12-patient run, and an external blind confirmation (D70).
