# What is already published, and what is left for us to claim

Written 2026-12-29, after reading the prior work that E16's and E18's claims depend on. **Revised the same day**, after
the user supplied the two paywalled papers that mattered. The first version of this file, written from abstracts, said
"most of what we thought we had found is already published" and treated Cappon 2023 as a duplicate of our accuracy
result. **With the full texts in hand that judgement was too harsh and partly wrong**, and the corrected position is
below.

## How each source was read
| Source | How far read | Confidence |
|---|---|---|
| **Cappon et al. 2023**, IEEE TBME 70(11):3105--3115 | **Full text**, read by me from the PDF | High |
| **Rubin-Falcone et al. 2024**, *Comput. Biol. Med.* 180:108995 | **Full text**, read by me from the PDF | High |
| Ibrahim et al. 2026, *Front. Endocrinol.* 17:1958918 | Full text via a subagent, minus equations and supplement | High |
| Namazi & Shakeri 2026, arXiv:2605.00645 **v2** | About 40k characters verbatim via a subagent, rest summarised | Medium |
| Calzavara et al. 2026 ("PhyNet"), IEEE TBME | **Abstract only** — paywalled | Low |
| Kushner et al. 2020, *Diabetes Technol. Ther.* 22(12) | **Abstract only** — paywalled | Low |

PDFs of the first two are in `literature_pdfs/` (git-ignored): `cappon2023_whitebox.pdf`, `rubinfalcone2024.pdf`.

## Cappon et al. 2023 --- the same data set, and a *different* explanation
Two corrections to the earlier abstract-only reading. First, the cohort is **not** a private one: *"The dataset used in
this study is the Ohio Type 1 Diabetes Mellitus dataset updated on the 2020 release"* --- the **same 12 patients we
use**, and its illustrative figure is subject 570, one of our four pilot patients. Second, the paper does investigate
why its white-box lost, and **its explanation is not ours**.

Their white-box is a UVA/Padova-derived model, individualised by MCMC and run in a particle filter. Median RMSE
(mg/dL) at 30/45/60 min: PHY 24.00 / 33.03 / 41.14 against the best black-box (non-parametric) 18.99 / 25.72 / 31.60 ---
*"a performance deterioration of about 25 %"*.

Their explanation is **structural rigidity**. They show one day where two near-identical meals with near-identical
boluses produce completely different glucose responses, and conclude: *"The (unavoidably simplified) physiological model
structure has not the flexibility to cover both types of responses and the model imposes a similar shape to the two
postprandial glucose excursions."* They attribute it to unmodelled factors --- meal composition, stress, illness,
activity, carbohydrate-counting error. Their proposed fix is **more** flexibility: time-varying parameters tracked by
the particle filter.

**Withdrawn 2026-12-30.** This section used to argue that our explanation was different and unpublished: *"the
identification procedure abandons the physiology"*, with sensor noise pinned at its floor and glucose process noise of
86--1868 (a range later found not to be reproducible from any committed parameter file; see
`docs/METHODOLOGY_AUDIT.md`) taken to mean the filter had learned to distrust its own equations and follow the sensor. **E18b tested that
and refuted it** (D68): Hovorka keeps 73 % of its published insulin response through MAP identification and Kanderian
58 %, both clear of the 50 % mark fixed beforehand. The argument rested on the fitted noise terms alone and was too
strong. It is withdrawn here and in `report/src/report.tex`, and must not be repeated to the team.

**What survives is a precise methodological difference, and it is a defect in our own specification.** Cappon identifies
`θ_phy = [SG, SI_B, SI_L, SI_D, G_b, p2, k_a2, k_d, k_empt, k_abs]` --- **physiological parameters only**. Their
measurement noise is *"the constant standard deviation of the error"* and their process noise `Σ_v` is likewise fixed,
not estimated. **We fit the noise terms as free parameters, with priors on every physiological parameter and none on the
noise.** The division of trust between model and sensor was therefore settled by likelihood alone, and the fit gave the
CGM an accuracy of about ±1 mg/dL, which no sensor has. That is an inverted prior specification (D73) and it is ours,
not a property of filter-based twins.

So the contrast between the two studies is about **where each placed its priors**, not about whether either twin stopped
being physiological:
- **Cappon fixed the noise** and reports a white-box about 25 % worse than the best black-box.
- **We left it free**, and E21 measures what correcting that was worth: +14.7 % validation CRPS at 30 min on four
  patients, with the surviving insulin response roughly doubling in the median. Four patients, so nothing is inferred.

The comparison between the two percentage figures is suggestive only --- different splits, preprocessing and models ---
but it is the one place where this project can explain a difference from a published study by naming a choice we made.

## Rubin-Falcone et al. 2024 --- the earliest and strongest of the remedy papers
E16's description of this paper was accurate after all. It formalises the problem as **treatment confounding** with a
causal diagram: under a basal-bolus regimen, bolus size is a deterministic function of carbohydrates and current
glucose, so the two are entangled and a forecaster cannot learn their independent effects. The remedy is a two-stage
training scheme that exploits **correction boluses** (identifiable, independent of carbohydrates) together with the
**monotonic effect of insulin**. It evaluates on an FDA-approved simulator with real control performance --- 81.1 % time
in range against 53.6 % for standard training --- plus proxy metrics on three real cohorts including **OhioT1DM**.

This predates Namazi 2026 on the confounding explanation and is a stronger evaluation than any direction audit, because
it closes the loop and measures control. It is point-forecast throughout: rMSE, time in range, bolus agreement. **No
predictive uncertainty anywhere.**

## The other three
- **Ibrahim et al. 2026** --- the direction audit on OhioT1DM's own 12 participants, with a soft monotonicity penalty
  (sign-correctness 0.56 to 0.93, at a large accuracy cost). Title: *"Forecasting accuracy is not enough"*. Explicitly
  states it does not propagate predictive uncertainty and lists UQ as future work.
- **Namazi & Shakeri 2026** --- 643 subjects across four cohorts plus a simulator; wrong direction in over 90 % of basal
  cases. Point-forecast only; lists probabilistic forecasting as future work.
- **PhyNet 2026** --- a constrained monotonic architecture, 0 % unsafe recommendations against up to 64.3 %, on 848
  subjects. Abstract only; no mention of uncertainty.

## What we cannot claim
1. That data-driven forecasters respond wrongly to more insulin is ours --- Ibrahim, Namazi and PhyNet.
2. That treatment confounding explains it is ours --- Rubin-Falcone 2024 formalised it, Namazi tested it further.
3. That a monotonicity constraint is the untried remedy --- three separate implementations exist.
4. That "forecasting accuracy is not enough" is our framing --- it is Ibrahim's title.
5. That a physiological model losing to black-box models on OhioT1DM is new --- Cappon 2023, same data set.

## What is ours
1. **Uncertainty.** All five papers are point-forecast. Two state explicitly that they do not propagate predictive
   uncertainty and list UQ as future work. **No one has asked whether a model's own uncertainty warns that its response
   is wrong.** We have the answer: among moments where the ensemble mean responds wrongly, 88--98 % have at least 9 of
   10 members agreeing, and disagreement separates wrong from acceptable responses at AUROC 0.43--0.56 against a 0.70
   mark set in advance. A forecaster that is *confidently* wrong about insulin is a sharper statement than one that is
   merely wrong, and uncertainty is this project's entire subject.
2. **~~Why the physiological model loses.~~ Withdrawn — we do not have this.** Cappon explains their white-box's
   failure by structural rigidity. We proposed that *our* identification abandons the physiology instead, and **E18b
   refuted it** (Hovorka keeps 73 % of its insulin response, Kanderian 58 %). A replacement claim — an
   accuracy-versus-physiology trade-off across the three arms — was then written up and **withdrawn the same day**,
   because it has no support within arms (pooled r = −0.02 over 12 paired points), the reference is not comparable
   across arms, and three arms order monotonically by chance one time in six.
   So on the question Cappon leaves open we currently have **no answer of our own**. The methodological difference
   between the studies — they fix the filter's noise, we fit it — is still the most promising lead, and the
   noise-override experiment is still the test. It has not been run, and until it is, this is a hypothesis and not a
   contribution. Claim 1 above is unaffected and remains the project's result.
3. **Breadth on one protocol.** Five uncertainty-aware networks with conformal calibration, four linear models and five
   filter-based twins on identical splits, origins and metrics, across two cohorts. No other paper here has a
   filter-based twin and uncertainty-aware networks side by side.

## What this says to do next
- **The noise-override experiment is now the most valuable remaining work.** Forcing the sensor noise to a published CGM
  value and re-evaluating, without refitting, moves our twin into Cappon's regime. If accuracy collapses, we have shown
  directly that our twin's accuracy came from tracking rather than from physiology --- and we have explained the gap
  between our result and theirs.
- Frame E16 around Q2. The direction result is a replication on a different model class; the uncertainty result is the
  contribution.
- Scale stays a stated weakness: 12 and 23 subjects against 643 and 848.
- Still unread: PhyNet and Kushner, both paywalled, both low priority now. The Kushner description in E16's table is
  probably wrong and should simply be deleted rather than chased.
