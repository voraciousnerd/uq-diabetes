> **Verification note, added 2026-12-30 by a separate pass.** Every claim in this review was checked against the
> repository before anything was acted on. **19 claims verified, 4 wrong, 2 imprecise.** The wrong ones are flagged
> inline below as `[WRONG]` / `[IMPRECISE]`; do not act on them. The verified blocking items (B1, B2, B3) and the
> disclosure items (S1, S3, S4, S5, S6) **have been fixed** in `report.tex`, `summary.tex` and
> `docs/PRIOR_WORK_RESPONSE.md` as of this date; this document is kept as the record of how they were found, not as a
> list of outstanding work. See `docs/REVIEW_VERIFICATION.md` for the evidence behind each verdict.

# Supervisor review, 2026-12-30: are we ready to stop experimenting and start writing?

Written as a project supervisor would write it, after reading the code, the CSVs, the decision log and both documents,
and after re-deriving the headline statistics independently rather than trusting `verify_report.py`.

**Verdict: yes, the experimental phase can close — but not with the report in its current state.** The measurements are
sound and the statistics hold up under independent recomputation. The defects are in the *narrative layer*: one
withdrawn mechanism is still asserted as fact in `report.tex`, the project's single claimed contribution is carried by a
weaker number than the text implies, and the bibliography is not under control. All three are fixable in writing, none
needs a new run.

---

## 1. What I verified myself (not via the project's own verifier)

| Check | Result |
|---|---|
| E01 pooled 60-min RMSE recomputed from `06_metrics_overall.csv` | ensemble 30.59, LSTM 30.78, Transformer 30.83, MC 30.84, BNN 31.50, UKF 35.09, EKF 35.66, persistence 38.25 — matches the abstract exactly |
| E01 deep ensemble vs EKF, paired Wilcoxon over 12 patients, my own code | p = 0.000488, wins 12/12 — matches |
| E22's eight tests, recomputed from `18_RBG_per_patient.csv` + `12_per_patient.csv` with my own script | all eight p-values and all eight win counts reproduce to the digit (val: 0.00342, 0.00049, 0.00488, 0.00098; test: 0.02686, 0.00049, 0.01221, 0.00049) |
| `python -I code/verify_report.py` | 119/119 registered figures pass |
| Leakage audit of `origins()` in `uqgluc/data.py` | correct: a real CGM sample is required at the origin *and* at every target, so short-gap interpolation can never reach forward past the origin |
| Scoring rules | CRPS is the exact Grimit mixture form; interval score is Gneiting–Raftery eq. 43; split conformal uses the finite-sample level with the conservative quantile rule. All correct |

**Conclusion of this section: the numbers in the documents are the numbers in the data, and the measurement machinery is
honest.** That is the precondition for writing, and it is met. What follows is about what those numbers are allowed to
mean.

---

## 2. Blocking defects — fix before any section is drafted

### B1. `report.tex` still asserts a mechanism the project withdrew (§"What published work says", lines ~985–999)

The text reads: *"the filter has learned to distrust its own equations and follow the sensor"*, *"ours bought some of
that accuracy back by quietly ceasing to be physiological"*, and *"E21 … tests that explanation directly … and the
result supports it on both counts."*

This is the claim that `docs/METHODOLOGY_AUDIT.md` and D68 **refuted and withdrew** (Hovorka keeps 73 % of its
published insulin response through fitting, Kanderian 58 %), and that D73 explicitly reframed: E21 exists because the
*prior specification* is inverted, **not** because it tests the tracking mechanism. `summary.tex` (line 327) states the
withdrawal correctly. So the two documents currently contradict each other, and the report is on the wrong side.

This is the most serious item in the review. It is exactly the failure mode the project has been disciplined about
everywhere else, surviving in the one section a reader is most likely to quote.

**Fix:** rewrite that paragraph to say what is actually established — the fit assigns the sensor an impossible accuracy
(R at its floor in every arm and all 12 patients), the trust allocation between model and sensor was decided by
likelihood with no prior at all, Cappon et al. fix their noise and we did not, and E21 measures the cost of correcting
*our specification defect*. Drop "follow the sensor", "ceasing to be physiological" and "supports it on both counts".
Same edit in `docs/PRIOR_WORK_RESPONSE.md` lines 40, 49, 108, which carry the same withdrawn wording.

### B2. The bibliography is not under reference management

`docs/references.csv` (the Zotero export) holds **15 entries**; `report.tex` has **34 `\bibitem`s**. The overlap is
partial and in the wrong direction: Bergman 1979, Hovorka 2004, Cappon 2023, Lakshminarayanan 2017,
Gal & Ghahramani 2016, Blundell 2015, Lei 2018, Gibbs & Candès 2021, Gneiting & Raftery 2007, Holm 1979, Battelino 2019,
AZT1D, Namazi 2026 and Ibrahim 2026 are **cited but absent from the export**, while **[IMPRECISE: eleven, not nine]** entries in the export
(Rodriguez-Almeida, Huang, Lops, Gillis, Murata, Wang, Deichmann, Sala-Mira, Dehkordi) are **cited nowhere**.

Two concrete errors follow from this: the bibliography's footnote marks **Cappon 2023 and Ibrahim 2026 with ‡ "seen
only through its database record or a search summary"**, which D72 contradicts — both were read in full, Cappon from
the PDF. And **Rubin-Falcone et al. 2024 is discussed in `PRIOR_WORK_RESPONSE.md` as the earliest and strongest of the
remedy papers but does not appear in the bibliography at all.**

**Fix:** rebuild the Zotero library from the report's `\bibitem` list, export it, and generate the bibliography from it
instead of maintaining it by hand. Then re-mark every entry's read-status from `PRIOR_WORK_RESPONSE.md`, which is the
authoritative record.

### B3. Stale future-work items contradict completed experiments

Future-work item 7 proposes "a second physiological model… ReplayBG is a candidate" — that is E18, done and reported
three sections earlier. **[WRONG: E19's secondary appended the twin's deltas as features to a *network*; Ridge is never mentioned in E19, and that item was not done.]** Item 3 proposes the twin's forecast as an extra input — that is E19's secondary variant.
Item 4's "fitted values of 174–293 mg/dL are suspicious" refers to the old twin, while §e18full reports RBG keeping
`Gb` at 90.5–131.9 across all twelve. `summary.tex` is dated **8 December 2026** but contains E18–E22 material.

**Fix:** a single consistency pass over Future Work and both document dates, marking each item done / superseded /
open with the experiment that settled it.

---

## 3. Where the science is weaker than the writing suggests

### S1. The project's one claimed contribution rests on 5 patients and has no interval

The novelty claim, after D71/D72, is Q2: *a model's own uncertainty does not warn that its insulin response is wrong.*
Reading `runs/E16_bolus_response/ohio/16_uncertainty.csv`, the primary measure — per-patient AUROC of ensemble
disagreement — is averaged over **`subjects` = 5.0 patients at 30 min and 6.0 at 60 min**, because only patients with at
least 5 wrong and 5 acceptable moments qualify. There is **no confidence interval anywhere on this number**, in the CSV,
the findings or the report, while every other result in the project carries a patient bootstrap CI and a corrected
p-value (D22, D75's own general rule: *"any comparison the report presents as a result carries a CI"*). The report then
states the null as a finding: *"separates wrong from acceptable responses no better than chance"*.

This is accepting a null hypothesis on n = 5 with no power statement, in the one place where the project claims
priority. It is also inconsistent with the standard the project set for itself one day earlier in D75.

**Fix (cheap, no refitting):** `16_response.csv` and the saved AUROCs permit a patient-level bootstrap CI and a
seed-range; add both. State the detectable effect size at n = 5–6 explicitly, as E22 did so well for n = 4. Then phrase
the result as *"no warning signal was detectable in 5–6 patients; an AUROC of 0.70 would have been"* rather than *"no
better than chance"*. The honest version is still the contribution.

### S2. Q2a is close to tautological as currently defined

"Wrong" = the 10-seed **mean** response exceeds +2.5 mg/dL. "Confident" = **at least 9 of 10 seeds** respond above
**0**. Given that the median rise among wrong moments is 6.2 mg/dL at 30 min (`16_wrong_size.csv`), the two events
nearly coincide by construction, so "95 % of wrong responses are confident" partly measures the thresholds, not the
models. What makes it informative is the **complement**, which is nowhere computed: the share of *acceptable* responses
that also have ≥ 9/10 agreement. Without it the figure has no base rate.

**Fix:** compute the complement from the saved predictions (one line; `pred/*.npz` is on Drive) or, if those are gone,
state the limitation explicitly and let Q2b carry the claim.

### S3. The primary measurement point was chosen because it maximised the effect

`runs/E16_bolus_response/DEFINITION.md` says it plainly: an unofficial probe showed wrong responses *"worst 5 min after
a bolus"*, and *"the criteria below were written after seeing that"*. The primary origin is 5 min; at 35 min the wrong
share falls to about 10 % for the ensemble and 2–3 % on AZT1D. So the headline 38 % is measured at the point selected
for being worst, which the report currently discloses only as "after an informal look at OhioT1DM, so only AZT1D is a
fresh test".

**Fix:** state in §bolus that the *measurement point itself*, not only the thresholds, came from that probe, and report
the 5-min and 35-min shares side by side in the headline table rather than relegating 35 min to a figure. AZT1D's
numbers at both points are the fresh evidence and should carry the claim.

### S4. The E18/E22 primary family is validation CRPS, the split the networks were tuned on

`run_dl.py` early-stops every network on validation NLL and selects the history length `L` on validation NLL; the twins
are fitted on the fit split alone and never touch validation. E18's pass mark and E22's **primary** family are
validation CRPS. The comparison "RBG vs DeepEnsemble" therefore runs on the one split that is optimistic for the
networks and neutral for the twin — a bias in the direction of the conclusion being drawn.

It is mitigated, and the project has the answer already: the **test** split agrees in direction and significance in all
four cells, and the gap is *larger* there (+11.4 % / +12.3 % against +9.1 % / +9.2 %). But the asymmetry is never named.

**Fix:** one sentence in §eval and one in §e18full: the networks selected their stopping point and history length on
validation, the twins did not, so the validation family favours the networks; the held-out split, which favours no one,
shows the same ordering more strongly. This *strengthens* the result once stated.

### S5. Conformal calibration reuses the split that early stopping consumed

Split conformal and ACI calibrate on the validation split (D33), which is also the early-stopping and `L`-selection
split. Exchangeability between calibration and test is already strained by the temporal ordering; reuse adds optimism
to the coverage claims of E01/E04. The effect is probably small — coverage lands at 0.95–0.96 — but it belongs in
Limitations, which currently does not mention it.

### S6. Multiplicity is controlled within families, not across the project

Every experiment Holm-corrects inside its own family, which is correct practice, but **[IMPRECISE: seven or eight such families exist, not twenty]**
and no statement is made about the project-wide error rate. The headline results sit at the attainable floor
(p = 0.0005) and are safe; the many secondary and exploratory findings are not, and a few of them are quoted in prose
as if they were. **Fix:** a single paragraph in §eval saying that corrections are within-family, that exploratory
findings carry no family-wise guarantee, and that only the pre-specified primary families are to be read as tested.

### S7. For linear models, "share of wrong responses" conflates sign with dose size

Ridge and ARX are linear in the inputs, so the sign of their insulin response is a **property of one coefficient**, not
of the moment: the 41 % vs 0 % split between 30 and 60 min means the 30-min coefficient has the wrong sign and the
60-min one the right sign, with the share then determined by whether `coefficient × dose change` clears the 2.5 mg/dL
threshold. Reporting a *share* for a model whose answer is a single sign understates how categorical the defect is.
**Fix:** for the linear arms report the sign and magnitude of the insulin coefficient per horizon — a one-line
computation from the fitted weights — alongside the share.

### S8. E19's two headline percentages cannot be verified — **[WRONG]**

**This was disproved on the same day.** E19's outputs were on the user's Drive all along and have been copied into
the repository; every figure reproduces exactly, and they are now registered in the verifier. The text below is kept
as written. ~~D76 is honest about it: E19 produced no CSV~~, so 100 % / 24.6 % live only in prose, outside the verifier's reach. With
the experiments closed this cannot be repaired. **Fix:** keep the disclosure, and treat those two figures as the one
place in the report where a transcription error would not be caught.

---

## 4. On the contribution itself

The hard question the team must settle before writing: **is there enough here?** My assessment:

**What is genuinely ours, and defensible:**
1. **Q2 — whether a forecaster's own uncertainty warns that its insulin response is wrong.** Verified absent from all
   five prior works, three of them read in full. This is the contribution, it is squarely the project's subject, and no
   one else has asked it. It needs S1–S3 fixed to be presented safely, but the question and the answer are ours.
2. **Breadth on one protocol:** five uncertainty-aware networks with conformal calibration, four linear models, five
   filter-based twins, identical splits, origins and metrics, two cohorts. No other paper puts a filter-based twin and
   uncertainty-aware networks side by side. Weaker than (1), but real and hard to assemble.
3. **A methodological result with teeth: E21.** "We regularised what we knew least and left free what published
   instrument data could have pinned down, and here is what that was worth (+14.7 % CRPS at 30 min)." Four patients, so
   no inference — but as a *cautionary methodological finding* about noise-parameter identification in filter-based
   twins it is transferable, and it is the one place where this project explains a difference from a published study
   (Cappon et al. fix their noise; we fitted it).
4. **E19's negative result, predicted in advance.** "Physiology as an input is not enough; it has to be enforced as a
   constraint" is a clean, pre-registered negative with a mechanism, and the literature's monotonicity remedies are the
   positive counterpart. Negative results predicted in writing before the run are worth more than they look.

**What is not ours, and the report already concedes:** the wrong-direction finding, the confounding explanation, the
monotonicity remedy, the "accuracy is not enough" framing, and a physiological model losing to black boxes on
OhioT1DM. Keep conceding it; the honesty is an asset with an examiner.

**The standing weaknesses, which writing cannot repair:** 12 and 23 subjects against the literature's 643 and 848;
nothing blind from E08 onwards; E20 never run. These must appear in the abstract's own voice, not only in Limitations.

**My judgement:** this is sufficient for the thesis, and (1) + (3) together are the seed of a short paper — but only if
the framing moves from *"twins versus deep learning"*, where the project is corroborating Cappon et al., to
**"prediction versus intervention, and what uncertainty does and does not tell you about the difference"**, where it is
first. `TEAM_PLAN.md` already identified this and is right. Reorganise the report around that axis before writing
prose; the current per-experiment order buries the contribution in §bolus, two thirds of the way in.

---

## 5. Ordered work list for the writing phase

1. **B1** — remove the withdrawn mechanism from `report.tex` and `PRIOR_WORK_RESPONSE.md`. *(Blocking, one hour.)*
2. **S1** — bootstrap CI, seed range and a detectable-effect statement for the Q2b AUROC. *(Blocking for the novelty
   claim.)*
3. **B2** — rebuild the bibliography from a Zotero library; correct the ‡ marks; add Rubin-Falcone 2024. *(Blocking for
   submission.)*
4. **S3, S2** — disclose the 5-min selection; add Q2a's complement or drop the claim to a secondary.
5. **S4, S5, S6** — three disclosure sentences that cost nothing and remove three grounds for objection.
6. **B3** — consistency pass over Future Work, both dates, and stale cross-references.
7. **S7** — insulin coefficient sign for the linear arms.
8. Then, and only then, restructure around prediction-versus-intervention and write prose.
9. Claims–evidence table (`TEAM_PLAN.md` already asks for it), grading every conclusion strong / supported / indicative.
   §"How firm is each conclusion?" is most of it already.
10. Leave E20 unrun and say so: an unregistered blind check is worth less than an honest statement that no blind check
    exists.

Not recommended: any further experiment before the report is written. The marginal value of run 23 is far below the
marginal value of the first honest draft.
