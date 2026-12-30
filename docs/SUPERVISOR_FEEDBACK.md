# Supervisor feedback and what is still open

Extracted on 2026-12-30 from `docs/HANDOFF.md` before that file was deleted. The handoff was a prompt for starting a
new AI conversation, referenced by nothing and stale (it predated E22 and still called the twelve-patient run "not
done"). These two sections were the only content in it that exists nowhere else, so they are kept here. Statuses below
were re-checked against the repository on the day of extraction, not copied from the handoff.

## What the supervisor asked (translated from Greek)

**1. "Examine more complex non-AI physiological models in the experimental part."**
**Addressed.** E18 built five twin arms, three of them implemented from their primary papers: Kanderian et al. 2009
(MVP, 7 states), Hovorka et al. 2004 (11 states) and ReplayBG / Cappon et al. 2023 (9 states). All five passed the
stability mark; all missed the accuracy mark. ReplayBG was extended to all twelve OhioT1DM patients and is the best
twin the project built - significantly better than the previous twin (E22: $p_{\text{Holm}} = 0.0068$ at both horizons,
better in 10 of 12 patients) and still significantly worse than the deep ensemble ($p_{\text{Holm}} = 0.0020$).
Complexity itself did not help: the 11-state Hovorka model is the worst of the three, the 9-state ReplayBG the best.
**Not done:** arm RBG has never been run on AZT1D, so "the ordering holds on a second cohort" is established for the
old EKF (E11) but not for the best twin.

**2. "Test on an additional dataset for comparative evaluation and generalisability."**
**Addressed.** AZT1D, 23 usable subjects (E11 for the main comparison, E17 for the linear models). The central ordering
repeats there, with Holm-corrected p-values from 1e-6 to 3e-5. A third set, HUPA-UCM (25 people, CC BY 4.0), was
audited before any model was run (D70, `runs/E20_blind_hupaucm/AUDIT.md`): its published 5-minute glucose is exactly
linear interpolation of a 15-minute series, so naive use would put ten minutes of a forecast's own future into its most
recent input. It stays usable with origins restricted to the real 15-minute readings, which is what `code/blind/`
implements - verified over 3,217 rebuilt windows with no leakage. **Not done:** the pre-registration is not written and
no model has been run on it.

## Still open, verified 2026-12-30

* `TEAM_PLAN.md` - one page of plain language plus a results table for the team. Not written.
* E20 pre-registration. Must be frozen **before** the first run or the blind property is gone. The cohort after
  data-dictated exclusions is 15 patients, and the missing carbohydrate logs (only 2 of 25 patients could have complete
  meal logs) must be declared in it, because they handicap the twin arms relative to OhioT1DM.
* Arm RBG on AZT1D - the single run that would most strengthen the main conclusion.
* A citable Medtronic Enlite accuracy figure to replace E21's $R = 225$, which stands as our own choice (D73).
* MI-OMM: the parameter tables in `literature_pdfs/faggionato2024_miomm.pdf` (pages 10+) are unread and the model is
  not built. Listed as future work, not a gap in the current results.
