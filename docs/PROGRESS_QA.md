# Meeting preparation: where the project stands

For team members and for answering the supervisor's questions. Details and sources are in [`report/paper.pdf`](../report/paper.pdf).

## 1. The two-minute summary
> We compare two ways of forecasting glucose 30 and 60 minutes ahead in type 1 diabetes, with uncertainty: a
> physiological digital twin (Bergman–Hovorka model with a Kalman filter, fitted per person) and probabilistic
> deep learning. On OhioT1DM (12 people) the networks were more accurate and gave narrower intervals at similar
> coverage. The accuracy result repeated on AZT1D. A linear model also beats our twin, and stays about 11–12 %
> behind the best network. So the open question is no longer only "twins or deep learning" but why this twin is
> weak, and whether physiology adds information to a data-driven model. A final check shows that forecasting better
> is not the same as being safe for dosing: data-driven models often predict higher glucose after more insulin.

## 2. The story, step by step
| Step | In plain words | If asked "so what?" |
|---|---|---|
| Data and protocol | Learn on the earlier part, choose settings on the next part, report on the test file. A forecast only uses the past. Every model is scored at the same moments | The comparison is fair on inputs and test points |
| Twin | Equations for how insulin lowers and food raises glucose; 9 numbers fitted per person; a Kalman filter corrects the state with each sensor reading | Physiology built in |
| Twin fitting, 3 versions | v1 had a bug and was deleted. v2 gave implausible values. v3 adds priors (what values are plausible, taken from the group) | We fixed problems openly |
| Networks | Five ways of letting a network say how unsure it is | Standard modern methods |
| Conformal calibration | Widen or narrow intervals afterwards using held-out errors | A repair that needs no retraining |
| E01 | Main comparison | Networks win on accuracy and uncertainty |
| E02 | Give models the future meals and insulin | Matters only when a meal is coming |
| E03, E06 | Change settings and random seeds | The result is not luck |
| E04 | Compare calibration schemes | Coverage below 70 mg/dL can be restored |
| E05 | Simpler fitting objective for the twin | Forecasts similar; some parameters change a lot |
| E07 | Cost | All fast enough; the twin is smallest |
| E08 | Hypoglycaemia alarms | Too few episodes for a firm answer |
| E09 | New person with little data | Networks trained on others still win |
| E10 | Faulty inputs | Neither family is clearly more robust |
| E11 | Second data set | Accuracy result repeats |
| E12 | Was the twin's fitting stopped too early? | Not for the typical person |
| E13 | Fit data the twin itself produced | Mostly recovers; 2 of 12 diverge, cause unknown |
| E14 | Linear models | They beat the twin; networks beat them |
| E15 | Same network without uncertainty output | Slightly less accurate, so uncertainty costs no accuracy |
| E16 | Change the insulin dose and see how forecasts move | Data-driven models often move the wrong way, confidently |
| Literature and twin check | What others report; compare with the UVA/Padova model | Weak physiological forecasting is not unusual; our resting glucose is suspicious |

## 3. Numbers worth remembering
| | 30 min | 60 min |
|---|---|---|
| RMSE, repeat last value (mg/dL) | 23.4 | 38.3 |
| RMSE, EKF twin | 20.9 | 35.7 |
| RMSE, deep ensemble | 18.5 | 30.6 |
| Mean per-patient CRPS: twin / Ridge / ensemble | 10.96 / 10.50 / 9.43 | 19.35 / 18.01 / 16.09 |

Lower is better. RMSE is the typical size of the error. CRPS scores the whole forecast distribution.
The RMSE rows pool all forecasts; the CRPS row averages the 12 patients, so do not mix the two.

## 4. Likely questions
**Why did you expect the twin to do better?** It starts with knowledge of physiology and has a principled way to carry uncertainty. The expectation was not met.

**So are digital twins bad?** We cannot say that. We tested one simple model. We can say *this* twin forecasts less accurately than linear and neural models on these data.

**Why does the twin lose?** We do not know. Candidates: a rigid model, parameters the data cannot determine, an implausible resting glucose, missing physiology (such as the sensor delay). We ruled out one thing: early stopping of the fit does not explain it for the typical patient (E12).

**Is there a bug?** There was one (version 1), found and fixed. E13 argues against a gross error in the typical case, but two fits diverged. We cannot exclude further problems.

**Isn't the model based on published work?** The ingredients are. Our combination had not been validated for forecasting before we tested it.

**Is the comparison fair?** Same inputs and test points. But networks also see time of day and learn from all patients pooled, while the twin is fitted per person.

**What is a Kalman filter?** A loop: predict the state with the model, then correct it towards the new measurement, trusting whichever is less uncertain.

**EKF or UKF?** Two ways of handling the non-linear model. UKF was slightly better at 60 minutes.

**Did you try a network without uncertainty?** Yes (E15). A point-forecast LSTM was about 1 % worse in RMSE than the Gaussian LSTM. The difference is small, similar to the variation between random seeds.

**Do the models forecast too low at high glucose?** On average yes, and too high at low glucose; all networks checked behave alike. This is expected when cases are grouped by what actually happened, but it means lows are under-warned.

**So are the networks safe for dosing?** We cannot say they are; the evidence points the other way. After a correction bolus, 14-38 % of the deep ensemble's responses to more insulin went the wrong way (two data sets), and ensemble disagreement did not warn (E16). This has been reported by others too.

**Then are the twins safe?** Not shown. Their direction is fixed by their equations; the size of their response is unverified.

**What is coverage?** The share of true values falling inside the stated interval. A 95 % interval should contain about 95 %. It must be read with the width.

**Which model is safest for low glucose?** Not settled. There are too few low episodes. There is no evidence that the twin is safer.

**What is RLS, and why is it not directly comparable?** A linear model that updates as data arrive. It learns from past test data, which the other models do not.

**Did you decide how to judge things before seeing results?** For the main protocol and from E08 on, definitions were written first. The later experiments are not blind, and some changes after seeing results are marked in the report.

**Is any of this new?** We make no claim of novelty. No systematic literature review has been done.

**What do you want to do next?** First, a hybrid test (twin forecast as an input to Ridge) and a check of the resting glucose. Both address the main open question at low cost.

## 5. Do not say
- "Digital twins are worse than machine learning."
- "Deep learning is safer for hypoglycaemia."
- "The twin's parameters describe the patient's physiology."
- "We discovered that networks get insulin wrong" (others reported it first), or "we showed it is caused by confounding".
- "We proved that ..." about E09–E11 or E14–E16: they are provisional.

## 6. Open items to state openly
- E09–E11 and E14–E16 have not been reviewed by the team.
- Several choices in `DECISIONS.md` are marked as unverified.
- Some references in the report were not re-read (marked in its bibliography).
- The work so far was done by one team member with an AI assistant. Be ready to say what you checked yourself, and check what your course requires you to declare.

## 7. A short preparation plan (about 4–5 hours in total)
1. **Day 1 (about 2 h):** this page, then report sections 1–4. Explain the twin and one network aloud.
2. **Day 2 (about 2 h):** report sections 8–11 and the main results table. Answer section 4 without looking.
3. **Day 3 (about 30 min):** rehearse the two-minute summary and the three next steps.
