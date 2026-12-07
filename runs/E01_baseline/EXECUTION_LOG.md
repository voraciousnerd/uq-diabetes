## Execution log (E01_baseline) — what happened during the run and whether it affects results

All times = Colab runtime clock (UTC), 2026-12-01.

| Time | Event | Effect on results |
|---|---|---|
| 01:04 | Session start. The first version of cell 0 created a timestamped run folder; it was removed and replaced by the fixed `runs/E01_baseline` (single-copy policy). | None. |
| 01:05 | Data audit; the parser was validated against Marling & Bunescu 2020, Table 2. | — |
| ~01:07 | Compile and timing check (cell 4a) evaluated the twin objective on the **whole** series. It was used only to time numba compilation; its value is not used anywhere. Real fitting uses the fit split only (`fit_twins.py`). | None. |
| 01:10–01:14 | The twin job was launched twice by mistake (a cell was re-run). Both copies were stopped and their partial outputs deleted. The relaunch was then stopped again by a maintenance cell; the final, single job started at about 01:14. Six orphaned joblib workers from the stopped jobs were killed by explicit PID at about 01:17; none had written results (`twin/` was empty). Launch cells now refuse to start a second copy. | None on values. CPU time was wasted. |
| 01:14–01:34 | E01 DL training ran on the GPU **while** the twin fitting used both vCPUs. | DL **training times and CPU latencies in E01 are inflated by CPU contention**. A clean latency benchmark (E07) is run on an idle runtime and is the one reported. |
| 01:25–01:36 | One wait cell exceeded the 120 s Colab-MCP call limit and later cells queued behind it. | None. |
| 01:34 | E01 DL done: L = 12 steps (1 h) selected by val NLL (1.047 vs 1.076 at 2 h vs 1.108 at 3 h). | — |
| 01:37 | Follow-up DL chain E02 → E03 → E06 launched (GPU) while the twins continue (CPU). | Same caveat for their training times. |
| 01:52 | DL chain paused (pids [11734, 15409]) to give the twin identification both vCPUs (measured: EKF objective 0.94 s/eval under contention vs 0.12 s idle). | None on values; scheduling only. |
| 01:52 | DL chain: lowprio (pids [11734, 15409]) so the twin identification keeps both vCPUs (EKF objective 0.94 s/eval with the DL chain at normal priority vs 0.34 s without). | None on values; scheduling only. |
| 05:05 | **Bug found in twin v1** while inspecting the first E01 evaluation: `twin.unpack` clipped *all* parameters to [-40, 40], including the raw basal-glucose parameter Gb (mg/dL) → Gb ≤ 40 for every subject; and R could collapse to 0, which with the standard covariance update made P indefinite → EKF divergence for subjects 575 and 584 (RMSE > 10⁴ mg/dL). | **All twin results computed with v1 (E01 EKF/UKF, E02 twin, partial E05) were deleted and recomputed with v2.** v1 per-patient RMSE kept below for the record. |
| 05:15 | Twin v2: Gb mapped smoothly to [40, 400] mg/dL (D37), R ≥ 1 (mg/dL)² (D35), Joseph-form update (D36). E01 twin identification relaunched from scratch with v2; E02 twin forecasts and E05 to be recomputed after it. | — |
| 05:31–08:07 | **Colab runtime recycled** (free tier) at 05:31 → new CPU-only VM (2 vCPU Xeon 2.20 GHz, no GPU), Drive unmounted, all background jobs killed (E01 twin v2 fit just started, E05 queued, E06 partial). Drive re-mounted manually at 08:07; dataset re-unzipped. Cell 0 overwrote `environment.json` with the new CPU-only runtime; the E01–E03 DL models were trained earlier on the GPU runtime, so **their training times refer to that GPU runtime**, while all twin fits and all later jobs run on the CPU runtime described in `environment.json`. | No effect on values. E06 completes on CPU. |
| 16:30 | **Twin v2 identifiability finding** (E01 evaluation + parameter audit): ML estimates collapsed to non-physiological values (SI≈0 for 544/570/596; c≈0 for 570/584; p1≈0 with Gb=40 for 567), raw parameters drifted far beyond the ±40 overflow clip (flat objective), and for 570 the gut process noise exploded (qQ≈2e17), which broke the UKF (RMSE 87 vs 17 mg/dL). R sat at its 1 (mg/dL)² floor for all subjects, which the data support (difference-based CGM noise SD 1.2–2.5 mg/dL). For 544 the likelihood actively rejects a typical SI (objective 7.51→7.63), i.e. model misspecification rather than a flat likelihood. | v2 outputs of E01/E02/E05 moved to `runs/<exp>/archive_twin_v2/` (kept as the unconstrained-ML ablation, not deleted). Twin v3 = MAP with population priors (D38) + trust region (D39); E01, E02, E05 twins recomputed with v3. |
| 20:00–20:10 (UTC, 2026-12-01) | **Second Colab runtime recycle** (the free runtime reached its ≈ 12 h session limit). Twin-v3 fit and pipeline killed; 4 of 12 v3 twins were already on Drive, the fit was resumed for the remaining 8 after Drive was re-mounted manually. | None on values (resumable per patient; the two patients in progress were recomputed from scratch). |
| 23:21–23:35 | E01 v3 evaluation, E01 hypoglycaemia analysis and the E02 twin forecasts (oracle) finished; E01 DL rows were identical to the pre-refactor evaluation. | Equivalence check passed. |
| 23:37–00:35 | `run_e02_subset.py` was launched three times by re-running its launch cell; two duplicates were stopped after ≈ 9 min and the launch cell now refuses to start a second copy. | None (same deterministic script; output written once by the surviving copy). |
| 02:09–02:11 | **E07 first pass** ran while two light notebook cells executed on the same 2-vCPU runtime; its latencies are provisional. The final E07 is re-run on an idle runtime at the end of `pipeline_e06`. | Provisional until E07_final. |
| 02:11 | **E06 failed** in `run_exp_dl.py`: the GPU-latency call had no CUDA device on the CPU-only runtime (the same guard existed in `run_dl.py`). The guard was added; the 4 E06 weights trained earlier on the GPU runtime are re-used, the remaining E06 seeds train on CPU (`pipeline_e06.sh`). The partial E06 evaluation produced in between (`E06_eval` at 02:14) is overwritten by the final one. | E06 seeds are mixed-device (some GPU, some CPU); float non-determinism between devices is small compared with seed variability. |

v1 (invalid) per-patient RMSE of the twins, for the record:

|   pid |   ('EKF', 30) |   ('EKF', 60) |   ('UKF', 30) |   ('UKF', 60) |
|------:|--------------:|--------------:|--------------:|--------------:|
|   540 |          22.7 |          44.4 |          23.2 |          44   |
|   544 |          18.4 |          32.8 |          17.8 |          30.5 |
|   552 |          18.2 |          35.5 |          17.3 |          31.7 |
|   559 |          21.6 |          38.4 |          20.8 |          35.3 |
|   563 |          21.4 |          35.6 |          21.4 |          35.3 |
|   567 |          21.9 |          42.1 |          21.5 |          40.7 |
|   570 |          16.9 |          29.1 |          18.2 |          34   |
|   575 |      129420   |      129420   |          27.6 |          42.8 |
|   584 |       31205.9 |       31206.1 |          26.2 |          43.1 |
|   588 |          20.1 |          35.4 |          20.5 |          34.8 |
|   591 |          25.1 |          41.3 |          25   |          40.6 |
|   596 |          19   |          34.7 |          19.1 |          34   |

