# E14: linear baselines and RLS (findings)

Run on Colab (2 CPUs) on 2026-12-04, about 51 minutes. Definition: `DEFINITION.md`, written before the run.
**Provisional** (awaiting review) and **not blind**. Code: `code/classical/run_e14.py`.

## 1. Full data (mean per-patient values, native distributions, mg/dL)
| Model | CRPS 30 | CRPS 60 | RMSE 30 | RMSE 60 | 95 % width 60 | 95 % coverage 60 |
|---|---|---|---|---|---|---|
| Persistence | 12.72 | 21.02 | 23.24 | 38.06 | 161.7 | 0.949 |
| EKF twin | 10.96 | 19.35 | 20.66 | 35.46 | 159.1 | 0.965 |
| AR (CGM only) | 10.83 | 18.62 | 20.03 | 33.81 | 143.1 | 0.952 |
| ARX | 10.50 | 18.01 | 19.39 | 32.69 | 142.9 | 0.956 |
| Ridge | 10.50 | 18.01 | 19.38 | 32.67 | 142.7 | 0.956 |
| Ridge-patient | 10.34 | 17.52 | 19.09 | 31.81 | 135.0 | 0.945 |
| RLS (learns during test) | 10.23 | 17.38 | 18.85 | 31.46 | 139.8 | 0.959 |
| Deep ensemble | 9.43 | 16.09 | 18.39 | 30.47 | 117.8 | 0.952 |

## 2. Primary tests (CRPS, Holm over 6)
| Comparison | Horizon | Difference in mean CRPS | First better in | Holm p |
|---|---|---|---|---|
| Ridge vs DeepEnsemble | 30 | +11.4 % | 0 of 12 | 0.003 |
| Ridge vs DeepEnsemble | 60 | +11.9 % | 0 of 12 | 0.003 |
| Ridge vs EKF | 30 | −4.2 % | 8 of 12 | 0.021 |
| Ridge vs EKF | 60 | −6.9 % | 10 of 12 | 0.007 |
| RLS vs Ridge | 30 | −2.6 % | 12 of 12 | 0.003 |
| RLS vs Ridge | 60 | −3.5 % | 11 of 12 | 0.003 |

- **Ridge is not "close to deep learning"** by the rule set beforehand (more than 5 % above). RLS is about 8 % above (exploratory).
- **Linear models beat this EKF twin.** Even AR, which sees only CGM, has a lower mean CRPS (not tested).
- **Part of the networks' advantage over persistence is available linearly.** Of the CRPS reduction from persistence to the
  deep ensemble, Ridge obtains about 67 % (30 min) and 61 % (60 min), the EKF about 54 % and 34 %.
- **Insulin and carbs add little to a linear model:** ARX is about 3 % better than AR.
- The networks' main visible advantage in uncertainty is **narrower intervals at similar coverage**.

## 3. Little data (leave one patient out; median per-patient CRPS)
| Model | 30: k=0 | 3 | 7 | 14 | full | 60: k=0 | 3 | 7 | 14 | full |
|---|---|---|---|---|---|---|---|---|---|---|
| EKF | 10.91 | 12.00 | 12.06 | 11.50 | 10.78 | 19.62 | 20.91 | 21.54 | 19.95 | 19.72 |
| RLS-frozen | 10.16 | 10.29 | 10.25 | 10.21 | 10.12 | 17.47 | 17.75 | 17.78 | 17.66 | 17.22 |
| LSTM (pop at 0, then fine-tuned) | 9.65 | 9.88 | 9.60 | 9.35 | 9.21 | 16.54 | 16.42 | 16.25 | 15.93 | 15.70 |
| LSTM (own data only) | – | 12.06 | 11.96 | 11.35 | 10.61 | – | 20.22 | 20.22 | 18.62 | 17.42 |
| RLS-online (not comparable) | 10.07 | 10.10 | 10.11 | 10.11 | 10.06 | 17.13 | 17.23 | 17.32 | 17.30 | 17.07 |

Medians are used because 4 EKF fits in E09 diverged, which makes its means meaningless at k = 3, 7, 14.

- RLS-frozen is better than the EKF in 9–12 of 12 patients at every k.
- Population-trained and fine-tuned networks are better than RLS-frozen: it wins in only 0–3 of 12 patients.
- RLS-frozen with other patients' data is better than a network trained on only a few of the patient's own days.
  The two differ in what data they may use, so this is about the value of population data as much as about the model.

## 4. Things to be careful about
- **RLS uses more information** than the fixed models in §1: it learns from past test samples.
- **RLS barely wants to adapt.** The initial δ chosen in the full-data run is the smallest in the grid (1e-4), with forgetting
  1.0 (30 min) and 0.999 (60 min). The best value may lie outside the grid. The grid was not extended after seeing results.
- **Constant variance:** the linear models cannot widen intervals in difficult situations.
- **Exploratory:** below 54 mg/dL, Ridge has a lower CRPS than the deep ensemble (11.1 vs 13.9 at 30 min, 24.6 vs 27.3 at
  60 min). This range is rare, and grouping by the observed value can mislead. Not a safety claim (see E08).
- **Scope:** OhioT1DM only, 12 patients. AZT1D was not run. Coefficients are not physiological effects.
