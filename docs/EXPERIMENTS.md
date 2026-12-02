# Experiment registry

Each experiment answers one research question (RQ) and ablates one decision (Dxx in DECISIONS.md).
Every run lives in `runs/<id>/` with `environment.json`, `logs/`, CSV results, `figures/` and `REPORT.md`.

| ID | Question | What changes vs E01 | Decision tested | Status |
|---|---|---|---|---|
| E01_baseline | RQ1, RQ2, RQ5: accuracy, UQ quality and cost of the digital twins (EKF, UKF) vs probabilistic DL (Gaussian LSTM, MC-dropout, Deep ensemble, BNN, Transformer-MDN), each with split-CP and ACI | — (reference protocol D1–D39) | — | **Done** (twin v3): `runs/E01_baseline/REPORT.md`, `FINDINGS.md` |
| E02_future_inputs | RQ3: how much predictive uncertainty is due to **unknown future meals/boluses**? | Every model sees the logged future insulin/carbs (oracle information set). Twins reuse the E01 parameters. | D6 | **Done**: `runs/E02_future_inputs/FINDINGS.md` (+ meal-subset analysis) |
| E03_sensitivity | Robustness of the DL UQ to its hyper-parameters | Ensemble size M ∈ {1,2,3,5,10}; MC passes T ∈ {10,50,200}; mixture components K ∈ {1,3,5} | D31 | **Done**: `runs/E03_sensitivity/FINDINGS.md` |
| E04_conformal | RQ4: which calibration scheme for conformal? | Pooled vs per-patient calibration set; ACI γ ∈ {0.001, 0.005, 0.02}. Evaluation only, on E01 predictions. | D19, D33 | **Done**: `runs/E04_conformal/FINDINGS.md` |
| E05_twin_onestep | Does the multi-step identification objective matter? | Twin parameters estimated by one-step likelihood only (w_ms = 0) | D24 | **Done**: `runs/E05_twin_onestep/FINDINGS.md` |
| E06_seeds | Training variability of the DL results | 3 extra seeds for each DL model | D31 | **Done**: seed SD of 60-min RMSE 0.06–0.14 mg/dL (`SUMMARY.md`, `runs/E06_seeds/`) |
| E07_latency | RQ5: clean real-time cost | Latency of every model on an idle runtime (E01 timings were measured under CPU contention) | D23 | **Done** (final pass on an idle runtime, `runs/E07_latency/07_latency.csv`) |
| E08_hypo_safety | RQ2, clinical view: does predictive uncertainty lead to better hypoglycaemia alarms and flag large errors, and do twins and DL differ? | Post-hoc on the E01 predictions (no retraining): event-level alarms, thresholds chosen on validation, sparsification, calibration in situations known at forecast time. **Not blind**: E01 test AUROC, Brier and sensitivity at p ≥ 0.5 had already been seen. | D40–D47 | **Defined** 2026-12-02 (before any E08 computation). Episode count done (`runs/E08_hypo_safety/08_episode_counts.csv`): test 69 episodes < 70 (57 / 58 scorable at 30 / 60 min), 16 < 54 (11 scorable) → < 54 is descriptive only (D45). **Done** (2026-12-02): `runs/E08_hypo_safety/FINDINGS.md` |
| E08b_min_warning | Do the forecasting models beat the current-CGM rule when only warnings at least W minutes ahead count? | E08 with a minimum warning time; **exploratory, defined after seeing E08** | D48 | **Done** (2026-12-02): `runs/E08_hypo_safety/FINDINGS.md` §7 |
| E09_little_data | With little or no data from a patient, does the twin catch up with or overtake deep learning? | Leave-one-patient-out; k ∈ {0, 3, 7, 14, full} days of the held-out patient; EKF twin (leave-one-out priors) vs LSTM and Transformer (population, fine-tuned, own data only) | D49–D52 | **Done, provisional** (2026-12-02): `runs/E09_little_data/FINDINGS.md`. D53 check not triggered (6 of 12) |
| E10_difficult_conditions | Which models degrade least with unlogged meals or sensor errors? | Damaged test inputs, no retraining | D54–D55 | Defined 2026-12-02 |
| E11_azt1d | Do the results carry over to a second dataset? | External test on AZT1D with 0 and few days of the person's data | D56 | **Stopped at the data audit** (2026-12-02): insulin fields ambiguous, needs the user's decision; `runs/E11_azt1d/11_data_audit.csv` |

**Twin versions.** v1 invalid (bug, deleted). v2 = unconstrained ML; its outputs are kept in `runs/<exp>/archive_twin_v2/` as the "no prior" ablation of D38. v3 = MAP with population priors + trust region (current). Progress of all remaining steps: `runs/PIPELINE_v3.log`.
