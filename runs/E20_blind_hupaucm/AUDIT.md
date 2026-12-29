# HUPA-UCM data audit, before any model run

Written 2026-12-29. **No model has been run on this data set and no file of it has been downloaded.** This audit is from
the data paper only. It exists to decide whether HUPA-UCM can serve as the project's one genuinely blind confirmation.

Source: Hidalgo et al., "HUPA-UCM Diabetes Dataset", *Data in Brief* 55 (2024) 110559, doi 10.1016/j.dib.2024.110559,
read as open-access full text through the Europe PMC REST service (`PMC11214197/fullTextXML`), plus the Mendeley record
(doi 10.17632/3hbcscwz44.1, CC BY 4.0, published 2024-04-25). The PMC web page is behind a bot check and was not used.
**The paper was read by a web-fetch subagent and quoted back to me; I have not re-read it myself, and I have not seen a
single row of the data.** Every quantitative claim below is therefore the paper's, not an observation.

## Verdict
**The published 5-minute glucose series is linearly interpolated from readings taken every 15 minutes.** The leak is real
but it is confined to a predictable pattern, so the data set is **usable for a blind check if forecast origins are
restricted to the real readings**. It must not be used as published at 5-minute resolution.

## What the paper says
On the sensor (§4.1): *"Glucose data were collected using Abbott FreeStyle Libre GCMs every 15 min."* The Limitations
section repeats it: *"CGM data was collected every 15 min, while Fitbit data was preprocessed at five-minute intervals."*
On the published grid (§3): *"A 5-min interval has been used for the records."*
On how the one became the other (§4.2), the decisive passage: glucose *"data were rounded to the nearest 5 min because
recordings do not occur at exact times. The data were then subsampled to convert the time series with a frequency to
15-min intervals. Finally, linear interpolation was applied to fill the data gaps and obtain records every 5 min."*

## Why that leaks, and exactly where
Write the real readings at times `… T−15, T, T+15 …`. Linear interpolation puts
`g(T+5) = ⅔·g(T) + ⅓·g(T+15)` and `g(T+10) = ⅓·g(T) + ⅔·g(T+15)`.

- **An origin on a real reading is clean.** Every interpolated value *before* `T` is bracketed by two readings at or
  before `T` — for instance `g(T−5) = ⅓·g(T−15) + ⅔·g(T)` — so nothing in the history window comes from the future. And
  because 30 and 60 minutes are both multiples of 15, the targets at `T+30` and `T+60` are **real readings**, not
  interpolated ones.
- **An origin on an interpolated point leaks.** At origin `T+5` the model's own most recent input already contains
  `g(T+15)`, a value from **10 minutes after the forecast is made**. Its 30-minute target at `T+35` is itself
  interpolated and carries `g(T+45)`.

So two origins in every three are contaminated, and the contamination sits in the most informative input of all, the
current glucose. Used as published, this would inflate 30-minute accuracy for every model, and most for the models that
lean hardest on the last CGM value.

## The fix
Keep only the origins that fall on real readings. That costs two thirds of the origins and changes nothing else: the
horizons stay at 30 and 60 minutes, `DT` stays at 5, and the existing pipeline, feature chains and twin integration are
untouched. With 25 people and at least 14 days each, a third of the origins is still ample.

The real readings have to be **found in the data**, because the paper gives no flag for interpolated rows and no phase:
on a linearly interpolated series each run of three consecutive points is exactly collinear, so the real grid can be
recovered by testing collinearity. Two cautions for whoever implements it: a collinear run **longer** than three points
means interpolation across a genuine sensor gap, and those stretches must be dropped rather than mined for a "real"
endpoint; and the paper states **no maximum gap length** for interpolation, so long gaps may have been bridged silently.

## Other things to settle before a run (not yet checked)
These need the same treatment as the AZT1D insulin audit that stopped E11 until D57 resolved it:
- **Carbohydrates are in servings, not grams** (§3: 1 serving = 10 g). Our loaders expect grams.
- **Basal is pre-divided**: the paper describes each infusion being divided by 288 (24 h × 12 bins) with overlapping
  intervals summed. The units and semantics differ from OhioT1DM and AZT1D and must be checked against a known total.
- **Zeros are ambiguous.** For every variable except glucose, *"the empty or invalid values were set to 0 to fill the
  gaps"*. A zero bolus may mean no bolus or a missing record, and nothing distinguishes them.
- **Records are trimmed to where glucose and heart rate overlap**: the paper selected *"the continuous range of records
  that the patients had both glucose and heart rate values"*, so coverage is governed partly by a Fitbit, not the CGM.
- Columns (semicolon-separated CSV, one per patient): `time`, `glucose`, `calories`, `heart_rate`, `steps`,
  `basal_rate`, `bolus_volume_delivered`, `carb_input`. 25 participants, IDs `HUPA0001P`–`HUPA0028P` with gaps.
- The paper does not say whether the Mendeley record holds the preprocessed files, the raw files, or both. If the **raw**
  15-minute readings are included, use those and skip the collinearity recovery entirely.

## Consequence for the blind check
The audit does **not** disqualify HUPA-UCM, but it does mean the blind confirmation cannot be a drop-in run of the
existing scripts. Before it can go ahead: download the files (to be asked for separately), confirm from the data that the
real grid is recoverable, resolve the carbohydrate, basal and zero questions, and only then freeze the pre-registration.
None of that touches model performance, so it can all be done now without spending the blindness.

The pre-registration itself stays unwritten until E18 and E19 settle, because a blind check is only worth running on a
comparison that is final.

## Addendum, 2026-12-29: the data was downloaded and audited
The whole record (77.7 MB, CC BY 4.0, `Download All` from the Mendeley page) was fetched to Colab and backed up to
Drive as `HUPA_UCM.zip`. It holds two trees: `Preprocessed/` with 25 per-patient CSVs, and `Raw_Data/` with
per-patient folders for the sensor, the pump and Fitbit. **The claims above, made from the paper, are now confirmed or
corrected from the files themselves.**

### Confirmed: the 5-minute glucose really is interpolated
A series interpolated from 15 minutes onto a 5-minute grid has two of every three consecutive triples exactly
collinear. Measured across the 25 preprocessed files, the median collinear fraction is **69.9 %**, against the
predicted 66.7 %. The interpolation is real and the restriction-to-real-readings fix in this audit is necessary.

The same test doubles as a data-quality screen, as hoped. Two patients come out far above the rest — **HUPA0009P at
98.2 % and HUPA0010P at 92.4 %** — meaning their series is almost entirely straight lines through very few real
points. The raw tree explains why: both have **zero** historic sensor rows, and HUPA0009P's file is a placeholder
whose contents read *"HUPA0009P está vacío · Este fichero es para evitar errores en el preprocesado"*. One patient,
**HUPA0001P, is anomalous in the other direction at 13 %**, so its preprocessed glucose does not appear to come from a
15-minute source at all; it is the only such case and the reason is not established.

### Confirmed: the raw sensor data is genuinely 15-minute, and usable
The FreeStyle exports carry a record-type column — **type 0 is the automatic historic reading, type 1 a manual scan**.
Filtering to type 0 gives a clean **modal 15-minute interval for all 19 patients whose files parse**, with 728 to 5,949
readings each. So the raw tree does allow the interpolation to be avoided entirely rather than worked around.

### Corrected: the cost is a multi-device ETL, not "a loader"
This is the part the paper does not prepare you for:
- **Delimiters differ between patients** — some files are semicolon-separated, others tab-separated.
- **Encoding is latin-1 with Spanish headers** (`Hora`, `Tipo de registro`, `Histórico glucosa (mg/dL)`).
- **Four patients' sensor exports do not match that header layout at all** (HUPA0025P, 0026P, 0027P, 0028P) and need
  separate handling; they are probably a newer export format rather than broken.
- **One patient is on Dexcom G6** (HUPA0027P), a completely different quoted-CSV format — and natively 5-minute, so it
  would not need the restriction the others do.
- **Insulin comes from two different pump exports**, Medtronic and Roche, and **several patients have no pump folder
  at all**.

### The usable cohort is smaller than 25
From the preprocessed files: **HUPA0011P, HUPA0015P and HUPA0018P have no insulin whatsoever** (0 % of rows), and
HUPA0014P has 1.1 %. HUPA0011P's raw pump file is even named `..._no_insulin.csv`. Three patients have no carbohydrate
entries either. Counting both failure modes, **roughly 17 to 19 of the 25 are usable for an insulin-aware model**, not
25.

### One more trap: the record lengths are wildly unequal
Preprocessed rows per patient run from **2,290 to 165,306**. Three patients (HUPA0026P, 0027P, 0028P) hold 40k–165k
rows against 2–4k for everyone else, because their collection spans months or years rather than the advertised two
weeks. Any pooled training would be dominated by three people. Per-patient weighting or truncation is mandatory, and
this is not mentioned in the data paper.

## Alternatives considered (2026-12-29, from search summaries only — primary pages not yet read)
HUPA-UCM has a second weakness beyond the interpolation: at 15-minute native resolution it is a different sensor regime
from OhioT1DM's 5 minutes, so a difference in results could come from the sensor rather than from the cohort.

| Candidate | Size | Why it might be better | Why it might not |
|---|---|---|---|
| **DiaTrend** (Sci Data, doi 10.1038/s41597-023-02469-5) | 54 people with T1D | CGM reported as about every 5 min, with pump basal, bolus and carbohydrate logs; roughly open-loop era, so closest to OhioT1DM's regime; well documented | "On average every 5 minutes" over Dexcom, Abbott **and** Medtronic devices, so some subjects are probably 15-minute Abbott and need exactly the audit done above; Excel files; access by data-use agreement |
| **DCLP3** (JAEB, `public.jaeb.org/dataset/573`) | 112 subjects, ~48.5 patient-years | Large, and openly downloadable under a click-through agreement, so the fastest real access | Closed-loop (t:slim X2 with Control-IQ), so insulin is algorithm-driven — the same confound AZT1D already carries, and one source says the release has only limited decision logging |
| **T1DEXI** | 493 subjects | Largest well-curated single cohort | Access via a Vivli request, too slow for a semester; an exercise-focused cohort |
| **MetaboNet** (2026, `metabo-net.org`) / **DiaData** | 1,895 subjects public | Public download, with a forecasting benchmark attached | **Probably disqualifying: these are consolidations of 15+ existing datasets and very likely include OhioT1DM and AZT1D.** Using one would silently destroy the blindness it was meant to provide. Its component list must be checked before any use |

**The remaining 8 OhioT1DM patients are NOT a blind alternative** (corrected 2026-12-29, same day; the first version of
this section wrongly called them "unseen" and "honestly blind"). The E18 pilot used 4 of the 12 (584, 588, 570, 559) and
no E18 arm has been fitted or scored on the other 8, so the arms' own CRPS there is genuinely unknown. That makes a
12-patient run an **out-of-sample** test, but not a blind one, for three reasons:

1. **The 8 were inspected.** `runs/E13b_divergence/13b_real_data_states.csv` holds `share_bad_fit/val/test`, `max_abs_b`
   and `qb` for **all 12** real patients — that is, the impossible-forecast shares that E18's stability mark tests, and
   the bias-state magnitude that the S and B arms were built to control.
2. **The pilot selection was informed by that inspection.** The 4 were chosen as "the two with the largest bias state and
   two controls". The remaining 8 are therefore a biased remainder — systematically the *easier* cases on exactly the
   property the repairs target.
3. **The bar is already known.** `runs/E12_twin_convergence/12_per_patient.csv` carries EKF-new, DeepEnsemble and
   LSTM-Gauss for every one of the 12, and the accuracy mark is the midpoint between the first two. The threshold for
   each of the 8 can be read off before the run.

Point 2 even lets the likely direction be predicted: S and B gained by bounding a bias state, the pilot deliberately
picked the two worst bias cases, so their advantage should **shrink** on the easier 8. Being able to predict the
direction is itself proof that the test is not blind.

A 12-patient run is still worth doing — it checks whether the pilot's gains generalise, which 4 patients cannot settle —
but it must be reported as a generalisation check, never as the project's blind confirmation.

**Recommendation.** Genuine blindness requires a cohort this project has never touched, so it has to be an external data
set, with the loader and audit cost that implies. Read DiaTrend's paper and access terms first: it is the only candidate
that matches OhioT1DM's sensor regime without a closed-loop confound. Keep HUPA-UCM as the fallback now that its
interpolation is understood and fixable. Run the remaining 8 OhioT1DM patients as well, but label it for what it is.
