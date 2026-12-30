# Verification of `SUPERVISOR_REVIEW.md`, 2026-12-30

Every claim in that review was checked against the repository before any of it was acted on, because the review
arrived from outside the project and was published to the public repository before it had been read. **19 claims
verified, 4 wrong, 2 imprecise.** Each verdict below names what was checked.

## Verified (19)

| # | Claim | How it was checked |
|---|---|---|
| 1 | The eight pooled 60-min RMSE values | recomputed from `06_metrics_overall.csv`: 30.59 / 30.78 / 30.83 / 30.84 / 31.50 / 35.09 / 35.66 / 38.25 — all exact |
| 2 | Ensemble vs EKF, p = 0.000488, 12/12 | paired Wilcoxon on `06_metrics_per_patient.csv`, both horizons |
| 3 | E22's eight p-values reproduce | matched against `22_e18_tests.csv` (the review lists them in a different order; same values) |
| 4 | `verify_report.py` passed 119/119 | true at the time; now 127/127 |
| 5 | `origins()` cannot leak | read `uqgluc/data.py:140-153`: a real CGM sample is required at the origin **and** at every target |
| 6 | CRPS is the Grimit mixture form | `evaluate.py:35` |
| 7 | Interval score is Gneiting–Raftery eq. 43 | `evaluate.py:59-61`, formula matches |
| 8 | Split conformal uses the finite-sample level | `evaluate.py:113-117`, `ceil((n+1)(1-a))/n` with the conservative quantile |
| 9 | **B1** the withdrawn mechanism is still asserted | found at `report.tex` 987, 992, 995 and `PRIOR_WORK_RESPONSE.md` 40, 49, while `summary.tex` 327 states the withdrawal correctly. D68: *"must not appear in the report"* |
| 10 | **B2** `references.csv` has 15 entries, report has 34 `\bibitem`s | counted |
| 11 | **B2** Cappon 2023 wrongly marked ‡ | `literature_pdfs/cappon2023_whitebox.pdf` exists and D72 records it as read in full |
| 12 | **B2** Ibrahim 2026 wrongly marked ‡ | `PRIOR_WORK_RESPONSE.md:14` — "Full text via a subagent" |
| 13 | **B2** Rubin-Falcone 2024 absent from the bibliography | no `\bibitem` existed for it at all, though it is read and discussed |
| 14 | **B3** `summary.tex` dated 8 December with E18–E22 material | `\date{}` line |
| 15 | **B3** future-work item 7 is stale | it proposes ReplayBG as a candidate; E18 built and fitted it |
| 16 | **B3** future-work item 4 is stale | it calls $G_b$ of 174–293 suspicious; RBG holds 90.5–131.9 in all twelve |
| 17 | **S1** the novelty claim averages 5–6 patients and has no interval | `16_uncertainty.csv` gives `subjects` = 5.000000 at 30 min and 6.000000 at 60; the file has no CI column, and `run_e16.py:367-371` computes per-patient AUROCs then keeps only their mean |
| 18 | **S3** the 5-minute origin was chosen because it maximised the effect | `runs/E16_bolus_response/DEFINITION.md:6-8` says so in as many words |
| 19 | **S4, S5, S6** the three asymmetries | `run_dl.py:1,34` (early stopping and `L` on validation); D33 (conformal calibrates on the same split); 0 occurrences of any project-wide family-wise statement in `report.tex` |

## Wrong (4) — do not act on these

| Claim | Why it is wrong |
|---|---|
| **S8** "E19 produced no CSV… cannot be repaired without retraining" | E19's outputs were on Drive the whole time. They were copied in on the same day and every figure reproduces exactly. No retraining, no GPU |
| **B3** "item 3 is E19's secondary variant" | E19's secondary appended the twin's deltas as features to a **network**. Ridge appears nowhere in E19's definition or findings. That item was **not** done |
| **B2** "Marling 2020 is cited but absent from the export" | Marling **is** in `references.csv`. The other fourteen names on that list are correctly absent |
| (implied) that the review's own figures need no checking | see the two imprecise items below |

## Imprecise (2)

* **B2** says nine export entries are cited nowhere. It is **eleven** — the review missed Kristoffersson Lind and Stocker.
* **S6** says "roughly twenty" Holm families exist. It is **seven or eight**. The substantive point — that no project-wide
  family-wise statement is made — is correct; `report.tex` contains none.

## One claim I first judged wrong and was wrong about

During the first pass I reported that **S2 cites a non-existent file**, `16_wrong_size.csv`. It exists, at
`runs/E16_bolus_response/16_wrong_size.csv` — I had looked only in the `ohio/` subfolder. Its `median_rise` for Ohio at
30 min is **6.202484**, so the review's "6.2 mg/dL" is exact. S2's substantive point also stands: the file holds no
complement, i.e. the share of *acceptable* responses that also have ≥ 9/10 seed agreement is nowhere computed, so Q2a
has no base rate. What the review overstates is "nowhere computed" for any base rate: `16_uncertainty.csv` does carry a
"Q2a context" row, the share of all moments wrong (0.46 at 30 min), which is a different and weaker base rate.

## What was fixed as a result

`report.tex`: B1 rewritten, S1 restated with its n and pooled value, S3's measurement-point selection disclosed, a new
paragraph covering S4–S6, future-work items 4 and 7 marked done/settled, two ‡ marks corrected, Rubin-Falcone 2024
added (title read from the PDF, not guessed). `summary.tex`: date corrected to 30 December, Q2b restated.
`PRIOR_WORK_RESPONSE.md`: the withdrawn mechanism replaced by what survives it.
