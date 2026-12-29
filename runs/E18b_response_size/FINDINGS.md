# E18b: how much of the insulin response survives fitting? (findings)

Run on Colab 2026-12-29. Definition: `DEFINITION.md`, frozen before the run (D68). Code: `code/run_e18_response.py`.
Not blind: OhioT1DM test split, 4 pilot patients, of which **588 is excluded from every median** by the pre-registered
rule that a patient needs at least 10 qualifying moments (it has 7). All medians are therefore over 3 patients.

Run at **two forecast origins**. E16's primary origin is 5 minutes after the bolus; its secondary is 35 minutes. The
first run used only the primary and had to be repeated, for the reason in the next section.

## The 5-minute origin is the wrong place to measure this
At 5 minutes after a bolus the measured responses are tiny for every model — and tiny **at the models' published
population values too**, not only at our fitted ones (MVP −0.11, H04 −2.48 mg/dL per unit at 60 min). Insulin has barely
begun to act. **ReplayBG returned exactly 0.000 at this origin**, at fitted and published parameters alike, with a
wrong-direction share of 0.39--0.60, which is random signs around a null rather than a model defect: it applies an
8-minute insulin delay, so a bolus at bin *t* enters its input only at *t+1* and *t+2*, which is after the origin, and
the forecast step uses the basal rate (D6) rather than logged insulin. The scaled dose never reached the model.

This also explains E16's observation that every model's response is "about 1 mg/dL per unit or less": E16 measured at
the same 5-minute origin. **That figure is a property of the measurement point, not of the models.** At 35 minutes the
published-parameter responses are three to five times larger.

## The primary measure is the absolute response, not the percentage kept
Corrected 2026-12-29 after the methodology audit. "Percentage of the published response kept" is **not well defined
across these models**, because their published parameterisations are anchored differently: `twin2.start_vector`
rescales the insulin sensitivities so Hovorka and Kanderian reproduce each patient's median glucose, while the
ReplayBG model's steady state at constant basal is $G_b$ *by construction*, so there is no equivalent operation to
apply to it. This is structural and cannot be fixed by matching the code. The ratios below are kept because the pass
mark was written in those terms, but the **absolute fitted response is the measure to read** (median mg/dL per unit,
35-minute origin, 3 patients):

| Arm | 30 min | 60 min |
|---|---|---|
| Hovorka | −1.67 | −3.75 |
| Kanderian | −0.36 | −1.06 |
| ReplayBG | −0.30 | −0.87 |

## Result, at the 35-minute origin
Median mg/dL per unit of insulin over 3 patients; negative means glucose falls. Pass mark, set in advance: the fitted
response retains at least **50 %** of the same model's response at its published parameters, at both horizons.

| Arm | 30 min fitted | published | kept | 60 min fitted | published | kept | Verdict |
|---|---|---|---|---|---|---|---|
| H04 (Hovorka) | −1.669 | −2.074 | **81 %** | −3.750 | −5.123 | **73 %** | **KEEPS** |
| MVP (Kanderian) | −0.360 | −0.646 | **56 %** | −1.061 | −1.819 | **58 %** | **KEEPS** |
| RBG (ReplayBG) | −0.297 | −2.055 | **14 %** | −0.867 | −5.113 | **17 %** | **LOSES** |

For the record, the same table at the 5-minute origin: MVP keeps 69 % and 60 %, H04 keeps 124 % and 92 %, RBG is
unmeasurable. H04's response at 30 minutes was *stronger* after fitting than at its published values.

## What this says
**Fitting does not switch the physiology off.** Two of the three arms keep most of their insulin response, so the
hypothesis this experiment was built to test — that MAP identification turns these twins into sensor trackers — is
**not supported**. Anything written before this run that implies otherwise is too strong and has been corrected.

### A trade-off was claimed here and then withdrawn the same day
The arm medians suggest an ordering — the better a twin forecasts, the less response it keeps (RBG best and keeps
17 %, MVP 58 %, H04 worst and keeps 73 %) — and this file first reported it as a finding. **Three checks sank it.**

**1. Three arms is one chance in six.** A perfectly monotone ordering of three items on two measures arises by chance
with probability 1/6. On its own the ordering is not evidence.

**2. The reference is not built the same way for every arm.** `twin2.start_vector`, used for Kanderian and Hovorka,
*rescales the insulin sensitivities* so the model reproduces each patient's median glucose; `twin3.start_vector`, used
for ReplayBG, ignores the data and returns the published values unchanged. "Percentage kept" is therefore not
comparable across arms, and the comparison that makes ReplayBG look extreme is exactly the one the asymmetry affects.

**3. The ordering has no support within arms, where there are four times as many points.** If accuracy were bought by
giving up insulin response, then within a single model the patients whose fits kept more response should forecast
worse. They do not:

| Arm | Pearson r (response against validation CRPS, 4 patients) |
|---|---|
| H04 | −0.03 |
| MVP | +0.06 |
| RBG | −0.11 |
| **Pooled, each arm centred on its own mean (12 paired points)** | **−0.02**, 6 of 12 concordant — exactly chance |

And the **within-arm spread dwarfs the between-arm differences**: the fitted 60-minute response ranges 0.72 to 12.99
for Hovorka (18-fold), 1.01 to 6.01 for Kanderian and 0.57 to 3.14 for ReplayBG, against arm medians of 6.89, 2.46 and
1.81. Three noisy medians drawn from distributions that overlap this heavily will order themselves any number of ways.

**The trade-off claim is withdrawn.** It should not appear in the report or be repeated to the team.

## What survives
1. **Fitting does not destroy the insulin response.** Hovorka keeps 73 % and Kanderian 58 %, both over the 50 % mark
   set in advance. (The exact percentages inherit the reference asymmetry above; the qualitative conclusion does not,
   since both are far from zero.)
2. **E16's "about 1 mg/dL per unit or less" is a property of its measurement point, not of the models.** At 5 minutes
   after a bolus every response is tiny *at published parameters too*; at 35 minutes they are three to five times
   larger. This is the most useful thing the experiment produced and it does not depend on any of the above.
3. **Insulin response is wildly patient-specific** in these fits — up to 18-fold within a single model. That is worth
   reporting on its own, and it is why arm-level medians were never going to settle anything.

## What this does not show
Whether ReplayBG's lower retention is real or an artefact of the unscaled reference: the clean test is to give
`twin3.start_vector` the same patient scaling as `twin2` and re-run. Whether the filter's accuracy comes from tracking
the sensor, which remains untested; the noise-override experiment is still the way to find out. Anything with
statistical weight: 3–4 patients, 92–107 moments, not blind.

## Files
`18b_moments.csv`, `18b_per_patient.csv`, `18b_summary.csv` in the 5-minute run; the same three under `E18b_lag7` for
the 35-minute run. Per-moment forecasts are never written, as OhioT1DM per-sample predictions may not leave the runtime.
