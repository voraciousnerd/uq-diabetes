# What is already published, and what is left for us to claim

Written 2026-12-29, after reading the prior work that E16's and E18's claims depend on. This is the reading the project
has been deferring: E16's definition listed four prior works, three of which had been seen only as automated summaries,
and `docs/FETCH_LIST.md` listed a fifth as unread. **The conclusion is uncomfortable and is stated plainly below: most of
what we thought we had found is already published, and one paper from 2023 reports our central result.**

## How each source was read — read this before quoting anything here
| Source | How far read | Confidence |
|---|---|---|
| Ibrahim et al. 2026, *Front. Endocrinol.* 17:1958918 | **Full text** (open access, Frontiers), minus the equation bodies and the supplement | High |
| Namazi & Shakeri 2026, arXiv:2605.00645 **v2** | About the first 40k characters verbatim, the remainder as a model summary. v1 and v2 differ materially: v2 replaced the simulator policy | Medium; appendices not read |
| Calzavara et al. 2026 ("PhyNet"), IEEE TBME, doi 10.1109/TBME.2026.3730324 | **Abstract only** — IEEE paywall | Low |
| Kushner et al. 2020, *Diabetes Technol. Ther.* 22(12):883--891 | **Abstract only** — paywall | Low |
| Cappon et al. 2023, IEEE TBME 70(11):3105--3115, doi 10.1109/tbme.2023.3276193 | **Abstract only** — the Unpaywall OA copy returned HTTP 418 | Low, but the abstract states the conclusion directly |
| Rubin-Falcone et al. 2024 (PMC11426357) | **Not read at all.** Europe PMC timed out twice, the article page returned 403, and a search could not confirm that a paper matching E16's description of it exists | None |

All of the above was fetched by web-fetch subagents and quoted back to me; I did not re-read any of it myself. Three of
the six are abstract-only, so statements of the form "paper X does not measure uncertainty" below mean **its abstract
does not mention uncertainty**, not that the full text contains none.

## The five papers

**Cappon et al. 2023 --- this is our result, published, with a better twin.** The paper FETCH_LIST called
`padova_whitebox_vs_blackbox.pdf` is now identified. On 12 people with T1D in free-living, open-loop conditions over 10
weeks, it compares black-box forecasters against a personalised nonlinear white-box model inspired by the UVA/Padova
simulator, identified by Bayesian MCMC and run inside a **particle filter**. Its conclusion, verbatim from the abstract:
*"Black-box strategies remain preferable for glucose prediction even when compared to a white-box model with sound
physiological structure and individualized parameters."* A non-parametric Gaussian regression wins (RMSE 18.99, 25.72,
31.60 mg/dL), significantly beating LSTM, GRU, TCN, rARX **and the physiological model**.
That is E01, E12, E13 and E18 in one sentence, from 2023, on a comparable cohort size, with a more sophisticated twin
than any of ours and a better inference method. Note also that its authors --- Cappon, Prendin, Facchinetti, Sparacino,
Del Favero --- are the ReplayBG group, whose model we implemented as arm RBG. **Our E18 result corroborates a published
finding by the model's own authors.** The abstract does not say *why* the white-box model lost; that is in the full text,
which we could not reach and which is now the single most valuable thing to obtain.

**Ibrahim et al. 2026 --- our E16, on the same data set.** A directional insulin dose-response audit of patient-specific
LSTMs on **OhioT1DM's 12 participants** (as a held-back confirmation cohort) plus a Manchester cohort of 13. It perturbs
the insulin-on-board input channel by +2 to +15 U, rolls out 2 h, and reports the per-participant dose-response slope,
sign-correctness and a monotonicity score. Without its penalty, 5 of 12 Ohio participants have a wrong-signed slope and
sign-correctness is 0.56. Its title is *"Forecasting accuracy is not enough"*, and its central claim is that *"Accuracy
and treatment-response plausibility are separable properties"*. It also implements the remedy: a soft double-monotonicity
training penalty, which lifts Ohio sign-correctness from 0.56 to 0.93 at a large accuracy cost (one-step RMSE 12.29
against 5.02). **It explicitly does not measure predictive uncertainty** --- its Limitation 7 says *"the current
architecture does not propagate prediction uncertainty, so all dose-response and rollout outputs are point estimates"*,
and it lists conformal prediction, MC-dropout and Bayesian RNNs as future work.

**Namazi & Shakeri 2026 --- the same audit at much larger scale.** Four clinical cohorts (DCLP3, DCLP5, PEDAP, IOBP2;
114, 100, 99 and 330 subjects) plus a UVA/Padova cohort, with eight forecasters. Abstract, verbatim: *"Several
forecasters predict the wrong direction of glucose change in more than 90% of cases when background insulin delivery
changes."* It proposes treatment confounding as the cause --- *"When controllers deliver more insulin in response to
high or rising glucose, a forecaster may learn a spurious association"* --- and partially tests it by contrasting an
observational correlation of about +0.45 with a perturbation correlation of about −0.93, while stating this does not
establish a unique cause. It is point-forecast only and lists probabilistic forecasting as future work. Its
insulin-response evaluation is **simulated**, not real-world, which it gives as a limitation.

**Calzavara et al. 2026 (PhyNet) --- the architectural remedy, at 848 subjects.** Abstract only. A monotonic network with
a multi-branch structure and weight constraints, on T1DEXI and MetaboNet, reporting *"0% unsafe recommendations versus up
to 64.3% for baselines"* with comparable 30-min accuracy (RMSE 19.39--21.00). Its conclusion: *"Standard DL models can
achieve state-of-the-art performance while failing to respect physiology."* No uncertainty is mentioned in the abstract.

**Kushner et al. 2020 --- probably mis-described in our notes.** The only matching 2020 paper is a patient-specific
shallow-network multi-hour forecaster on 24 subjects whose abstract says physiological knowledge is *"incorporated into
model structure"*. It does **not** state that insulin weights are constrained so that more insulin cannot raise predicted
glucose. E16's characterisation of it is unverified and should not be repeated without reading the paper.

## What we can no longer claim
1. **That a physiological twin losing to data-driven models is our finding.** Cappon 2023 published it, with a stronger
   white-box and a particle filter, on 12 free-living subjects.
2. **That data-driven forecasters responding in the wrong direction to more insulin is our finding.** Ibrahim 2026 shows
   it on OhioT1DM itself; Namazi 2026 shows it on 643 subjects across four cohorts; PhyNet shows it on 848.
3. **That treatment confounding is our proposed explanation.** Namazi proposes it and tests it further than we did.
4. **That a monotonicity constraint is the obvious untried remedy.** Ibrahim implemented it as a loss penalty on
   OhioT1DM and PhyNet as an architecture on 848 subjects; both report what it costs.
5. **That "forecasting accuracy is not enough" is our framing.** It is the title of Ibrahim 2026.

## What is still ours
**One thing, and it is the project's actual subject.** Every one of these papers evaluates *point* forecasts. None asks
whether a model's **own predictive uncertainty warns when its response is wrong** --- and the two we read properly say so
explicitly and list uncertainty quantification as future work. E16's Q2 is therefore, as far as this reading goes,
unaddressed in the literature:
- among moments where the ensemble mean responds wrongly, 88--98 % have at least 9 of 10 seeds agreeing on the rise;
- ensemble disagreement separates wrong from acceptable responses at AUROC 0.43--0.56, against a 0.70 mark set in
  advance --- that is, **no better than guessing**.

A model that is confidently wrong about insulin is a sharper statement than a model that is wrong about insulin, and it
is the one our project is equipped to make, because uncertainty is what the whole study is about.

Two weaker but real additions:
- **Breadth on a single protocol.** Five uncertainty-aware networks (Gaussian LSTM, MC-dropout, Bayesian LSTM,
  Transformer-MDN, deep ensemble) with conformal calibration, four linear models, and five physiological twins inside
  Kalman filters, all on identical splits, origins and metrics, across two cohorts. Ibrahim has LSTMs, Ridge and
  persistence; Namazi has eight data-driven models and no mechanistic forecaster; neither has a filter-based twin.
- **Response size rather than direction** (E18b). Ibrahim perturbs an input channel and states this is *"not a simulated
  PK/PD bolus"* and that magnitude and kinetics are unvalidated; Namazi's insulin evaluation is simulated. Measuring how
  much of a twin's insulin response survives fitting, against the same model at published parameters, on real logged
  boluses, appears not to be covered --- though with three abstract-only sources this is the least safe of our claims.

## Consequences for the project
- **Reframe E16 around Q2, not Q1.** The direction result becomes a replication --- a useful one, on a different model
  class --- and the uncertainty result becomes the contribution. The report must cite Ibrahim, Namazi and PhyNet at the
  point where it currently implies the direction finding is ours.
- **E19's accuracy mark is strict in context.** Our pass mark allows a 1 % RMSE loss; Ibrahim's published penalty cost
  far more than that on OhioT1DM. If E19 fails on accuracy, that is consistent with the literature rather than a
  surprise, and should be reported that way.
- **Scale is now a stated weakness.** 12 and 23 subjects against Namazi's 643 and PhyNet's 848. We cannot compete on
  scale and should not pretend to; what we have is a wider range of model families and the uncertainty axis.
- **Still to obtain** (all paywalled): Cappon 2023 full text, above all, to learn why their white-box lost; PhyNet, to
  see whether its constraint is architectural or a penalty and whether it touches uncertainty; Kushner 2020, to correct
  or remove our description of it; and Rubin-Falcone 2024, whose very existence as described needs checking.
