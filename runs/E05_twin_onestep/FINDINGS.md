# Findings — E05_twin_onestep (identification by one-step likelihood only, w_ms = 0; EKF; twin v3 priors)

*Written 2026-12-02 from `06_*.csv` of this run and of E01 (same origins, same baselines; EKF only). Ablation of decision D24 (multi-step prediction-error objective).*

| EKF | RMSE 30 | RMSE 60 | CRPS 60 | NLL 60 | calibration error 60 | mean 95 % width 60 |
|---|---|---|---|---|---|---|
| E01: one-step + multi-step objective | 20.86 | 35.66 | 19.34 | 4.987 | 0.060 | 158 |
| E05: one-step objective only | 21.24 | 36.78 | 20.13 | 5.027 | 0.068 | 171 |

* The multi-step objective gives a modest improvement: 60-min RMSE −1.1 mg/dL (−3 %), CRPS −0.8, narrower intervals (−8 %) at comparable coverage (0.964 vs 0.968).
* **Not statistically distinguishable with 12 patients:** E01 is better in 8/12 (RMSE) and 9/12 (CRPS, NLL) patients at 60 min; Wilcoxon p = 0.15 (RMSE), 0.077 (CRPS), 0.077 (NLL); at 30 min p = 0.34 / 0.11 / 0.47. D24 is therefore supported in direction, not conclusively.
* The two objectives lead to **noticeably different parameters for several patients** (Gb of patient 584: 293 vs 140 mg/dL; carb gain c of 559: 2.8 vs 1.6, of 588: 3.6 vs 1.2; SI of 584: 6·10⁻⁴ vs 2.3·10⁻³) while giving similar accuracy: further evidence that the Bergman/Hovorka parameters are only weakly identified from free-living CGM data, even with the v3 priors (see FINDINGS of E01 §0 and DECISIONS D38).
* Because the forecast metrics are almost insensitive to these parameter differences, parameter values should not be interpreted physiologically at the individual level without additional information (e.g. clinical ISF / carb ratio).

