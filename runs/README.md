# Experiments by goal

Numbers are permanent IDs in the order the work was done, not a ranking. Each folder holds that experiment's results.
Full definitions and status: [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md). Experiments from E08 onwards are not blind.

## 1. Core comparison: digital twins vs deep learning
| Experiment | Question |
|---|---|
| [E01 baseline](E01_baseline/FINDINGS.md) | Which is more accurate, with better uncertainty, and at what cost? |
| [E04 conformal](E04_conformal/FINDINGS.md) | Which way of calibrating the uncertainty ranges works best? |
| [E07 latency](E07_latency/FINDINGS.md) | How long does one forecast take? |

## 2. Safety
| Experiment | Question |
|---|---|
| [E08 hypoglycaemia alarms](E08_hypo_safety/FINDINGS.md) | Does uncertainty give better low-glucose alarms? |
| [E16 insulin response](E16_bolus_response/FINDINGS.md) | Do forecasts respond sensibly when the insulin dose changes? |

## 3. Robustness of the results
| Experiment | Question |
|---|---|
| [E02 future inputs](E02_future_inputs/FINDINGS.md) | How much uncertainty comes from unknown future meals and boluses? |
| [E03 settings](E03_sensitivity/FINDINGS.md) | Do the network results depend on their settings? |
| [E06 seeds](E06_seeds/FINDINGS.md) | How much do results vary between training runs? |
| [E10 faulty inputs](E10_difficult_conditions/FINDINGS.md) | What happens with unlogged meals or sensor errors? |
| [E15 point forecast](E15_point_lstm/FINDINGS.md) | Does asking a network for uncertainty cost accuracy? |

## 4. Checks on the twin
| Experiment | Question |
|---|---|
| [E05 one-step fit](E05_twin_onestep/FINDINGS.md) | Does the multi-step fitting objective matter? |
| [E12 convergence](E12_twin_convergence/FINDINGS.md) | Was the twin's fitting stopped too early? |
| [E13 simulated recovery](E13_simulated_recovery/FINDINGS.md) | Can the fitting recover a twin from data the twin generated? |

## 5. Other settings and simpler models
| Experiment | Question |
|---|---|
| [E09 little data](E09_little_data/FINDINGS.md) | Does the twin catch up when a new patient has little data? |
| [E11 second data set](E11_azt1d/FINDINGS.md) | Do the results carry over to AZT1D? |
| [E14 linear models](E14_linear/FINDINGS.md) | Do linear models match the networks and the twin? |
