# E21: what did leaving the sensor noise unregularised cost? (definition)

Frozen 2026-12-29, **before any run under it**. Decision: D73. Motivated by `docs/METHODOLOGY_AUDIT.md`, Defect 1.

## Why this experiment exists
Not because of a hypothesis about what the twins are doing — two such hypotheses were made and withdrawn on
2026-12-29, and this definition is deliberately not built on a third. It exists because the audit found a **defect in
our own prior specification** that we would have to correct regardless of what it reveals:

> Every twin in this project puts priors on its physiological parameters and **none on the filter's noise parameters**.
> We regularised what we know least about and left free what we know most about. The result is that the fitted CGM
> noise variance `R` sits on its floor of 1.0 (mg/dL)² — a sensor accurate to ±1 mg/dL — for **every arm and every
> patient**, while the process noise `qG` runs from 62 to 1868 with nothing restraining it.

Cappon et al. 2023 (D72), on the same data set with a comparable model, hold the filter's noise **fixed** and identify
physiological parameters only. The two studies differ on exactly this choice and reach different failure modes. E21
asks what that choice is worth.

## Question
If the filter's measurement noise is set to a defensible sensor accuracy instead of being fitted, what happens to
(a) forecast accuracy, (b) the fitted physiological parameters, and (c) the insulin response measured by E18b?

## Design
**Arm.** RBG (ReplayBG) only, on the four pilot patients. It is the best twin in the project (E18), the only one whose
priors come from its authors rather than from us, and the only one whose parameters currently look physiological — so
it is the arm where a change is hardest to dismiss as an artefact of our own prior choices. Extending to MVP is
optional and would follow the same recipe.

**Stage 1, diagnostic sweep (cheap, explicitly not a fair test).** Take the E18 fitted parameters unchanged, override
`R` with each of {1 (the current floor), 25, 100, 225, 400} (mg/dL)² — sensor SD 1, 5, 10, 15, 20 — and re-run the
filter. No refitting: minutes of compute. **This overstates the damage**, because the other parameters were fitted
under `R = 1` and are not given the chance to adapt. It is reported as a sensitivity curve, never as the result.

**Stage 2, the actual test.** Refit the arm with `R` **held fixed** at one value, chosen as the sweep point closest to
the published accuracy of the Medtronic Enlite sensor used in OhioT1DM. Everything else is unchanged from E18:
same priors, same origins, same optimiser budget (explicit simplex, D66), same metrics. One fit, four patients.

**On the value of R.** We do not yet have a citable accuracy figure for the Enlite in hand, and will not invent one.
The sweep in stage 1 exists so that the conclusion does not hinge on a single number, and stage 2's chosen value must
be justified by a cited source in the findings. If no source is obtained, stage 2 runs at SD = 15 mg/dL with the choice
flagged as ours.

## Measures
Primary: **validation CRPS at 30 and 60 min**, as everywhere else in this project. Also reported: the fitted
physiological parameters against their priors; `qG` and `qD`; the impossible-forecast shares; and the **E18b insulin
response at the 35-minute origin**, so that accuracy and physiology are read off the same fit.

## Declared before running
We expect accuracy to get **worse** when the sensor is no longer assumed perfect, and we expect the insulin response to
get **larger**. We are recording this because the same expectation, stated less carefully, has already been wrong twice
this session.

**The correction is material** if, at the stage-2 value, validation CRPS worsens by more than **5 %** against E18's
RBG result. Below that, leaving the noise free cost little and the defect is one of principle rather than of effect.
Either outcome is reported. 5 % is our own choice.

## What this cannot show
Whether the twins forecast "by tracking the sensor" — that phrasing is retired. Causality: fixing `R` changes one thing
in a fitted system and the rest adapts around it. Anything with statistical weight: 4 patients, not blind. Nor does it
transfer to the other arms, whose priors we chose ourselves.

## Cost
Stage 1: minutes. Stage 2: one RBG fit, about 2–3 hours on the Colab CPU runtime, resumable per patient. Code change:
a `--fix_r` argument to the E18 fitting script and the same to `run_e18_response.py`. Roughly an hour of work.
