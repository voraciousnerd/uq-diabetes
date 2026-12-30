# E21: what did leaving the sensor noise unregularised cost? (findings)

Run on Colab (CPU) 2026-12-29. Definition: `DEFINITION.md`, frozen **before any run under it** (D73). Code:
`code/run_e18c.py --fix_r` and `code/run_e18_response.py --fix_r` at `b1f52fd`. Arm RBG, the four pilot patients.
**Not blind.** Stage 1 (the override sweep) is a sensitivity curve, not a result.

## Headline
**Both predictions written down in advance held: accuracy got worse, the physiological response got larger.** By the
pre-registered 5 % threshold the correction is **material** — leaving the sensor noise free was buying real accuracy,
not merely offending principle. This is the first declared expectation in this project's session log to survive its
own test; two earlier ones were withdrawn.

## Accuracy: the correction is material (threshold: >5 % worse validation CRPS)
Median over the same four patients. Both runs are fair refits; only `R` differs.

| | R free (E18) | R = 225, SD 15 (E21) | change |
|---|---|---|---|
| **val 30** | 11.489 | **13.177** | **+14.70 %** |
| **val 60** | 19.581 | **20.648** | **+5.45 %** |
| test 30 | 10.19 | 11.487 | +12.7 % |
| test 60 | 17.49 | 18.103 | +3.5 % |

Both validation horizons cross the 5 % mark, the 30-minute one by a wide margin. The 60-minute horizon is far less
sensitive (+5.45 %) than the 30-minute one (+14.70 %) — consistent with a sensor assumption mattering most where the
forecast is still dominated by the current reading.

## Calibration improves, and the cheap sweep got it wrong
Validation PICP95 at 30 min is **0.948** against a nominal 0.95. Stage 1, which overrode `R` on the E18 fits without
refitting, predicted 0.964 at the same value. Letting the other parameters adapt pulls coverage almost exactly onto
nominal, and the gap between 0.964 and 0.948 is a direct measure of how much stage 1 overstates the damage — the
reason it was labelled "explicitly not a fair test" before it was run.

## Physiology: the response roughly doubles — in the median
Insulin response at the 35-minute origin, mg/dL per unit, against the published `start_vector` as reference:

| | 30 min | 60 min | kept |
|---|---|---|---|
| R free (E18b) | −0.30 | −0.87 | 14 % / 17 % |
| **R = 225** | **−0.551** | **−1.393** | **27 % / 28 %** |

**The median hides a 16-fold spread, and the spread is the more honest finding:**

| pid | moments | kept 30 min | kept 60 min |
|---|---|---|---|
| 559 | 19 | **104.2 %** | **102.0 %** |
| 588 | 7 (excluded) | 36.4 % | 49.0 % |
| 584 | 34 | 27.1 % | 28.1 % |
| 570 | 54 | **6.5 %** | 9.0 % |

Patient 559 comes through fitting with its insulin response **fully intact**; patient 570, which has the most
moments of the four, keeps almost none. A median of three patients spanning 6.5 % to 104 % is a weak summary of a
strong disagreement, and nothing here establishes which case is typical. Note also that 588, excluded by the
pre-set 10-moment minimum, would have *raised* the median had it been included.

Wrong-direction shares stay low under fitting (1.9 % at 30 min, 1.2 % at 60) and are zero at published values.

## Parameters
`R_eff` is held at 225.0 by construction for all four. `Gb` stays physiological — 99.9, 113.0, 115.3, 125.4 mg/dL —
so constraining the sensor did not push the steady state anywhere implausible. No impossible forecasts in fit,
validation or test for any patient.

## The value of R is ours, not a citation
The definition required that stage 2's value "be justified by a cited source in the findings", failing which it runs
at SD = 15 mg/dL "with the choice flagged as ours". **No accuracy figure for the Medtronic Enlite was obtained, so
the flag applies: 225 (mg/dL)^2 is our choice.** The stage-1 sweep over {1, 25, 100, 225, 400} exists precisely so
the direction of the conclusion does not rest on this number, and the direction is monotone across it. Obtaining a
citable Enlite accuracy figure remains open.

## Limits
Four patients for accuracy, **three for the response**, one arm, one data set, not blind. Fixing `R` changes one
thing in a fitted system and everything else adapts around it, so nothing causal is claimed. The result does not
transfer to the MVP and H04 arms, whose priors are our own rather than their authors'. E21 ran on Colab while the
12-patient E18 run ran locally; patient 559's R-free objective matched to four decimals across the two machines,
which is the only cross-platform check performed.

## Correction 2026-12-30 (from E22)

The `R free` baseline at **val 30** was written here as **11.47**. It is **11.4888**. E22 recomputed all four cells from
`runs/E18_full_RBG/18_RBG_per_patient.csv` restricted to these same four patients, and the other three reproduce this
table exactly (19.5812, 10.1919, 17.4843), so the four pilot fits and the twelve-patient run's fits for those patients
are the same numbers and 11.47 was a transcription slip, not a different fit. The change at val 30 is therefore
**+14.70 %**, not +14.9 %, and at val 60 **+5.45 %**, not +5.5 %.

**Nothing about the conclusion moves**: the pre-registered threshold is 5 %, and both validation horizons still cross it.
The corrected figures were propagated to `report/src/report.tex` (six places), `report/src/summary.tex`,
`docs/EXPERIMENTS.md` and `docs/DECISIONS.md`. The pilot's 30-minute value against its mark of 11.26 also becomes
11.489 rather than 11.47; it was a miss before and remains one.
