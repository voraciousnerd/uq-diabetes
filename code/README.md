# Code

Each script states its usage at the top. Script names follow the experiment numbers.

## Shared modules (`uqgluc/`)
| File | Contents |
|---|---|
| `data.py` | OhioT1DM loading, 5-min grid, splits, forecast origins |
| `azt1d.py` | AZT1D loading and cleaning |
| `twin.py` | Bergman–Hovorka model (twin v3), EKF, UKF, fitting objective, priors |
| `twin_s.py` | twin v3 plus the E18 stability repair (arm S) and the resting-glucose prior (arm B) |
| `twin2.py` | Hovorka 2004 (`H04`, 11 states) and Kanderian 2009 (`MVP`, 7 states), EKF with a finite-difference Jacobian |
| `twin3.py` | ReplayBG (`RBG`, 9 states): delayed subcutaneous insulin, gut chain, hypoglycaemia risk term, interstitial lag |
| `dl.py` | features, the five probabilistic networks, training |
| `assemble.py` | loads every model's forecasts at identical origins |
| `evaluate.py` | metrics, conformal calibration, statistics |
| `events.py` | hypoglycaemia episodes and alarms |

## Scripts
| Experiment | Scripts, in order |
|---|---|
| E01 | `fit_twins.py`, `run_dl.py`, `run_eval.py`, `run_hypo.py` |
| E02, E03, E06 | `run_exp_dl.py`, then evaluation; `run_e02_subset.py` |
| E04 | `run_e04.py` |
| E05 | `fit_twins.py` with `--w_ms 0` |
| E02–E06 exact commands | `pipeline_v3.sh`, `pipeline_e06.sh` |
| E07 | `run_e07.py` |
| E08 | `run_e08_counts.py`, `run_e08.py`, `run_e08b.py` |
| E09 | `run_e09_twin.py`, `run_e09_dl.py`, `run_e09_eval.py` |
| E10 | `run_e10.py` |
| E11 | `run_e11.py` (`audit`, `twin`, `dl`, `eval`) |
| E12 | `run_e12.py` (`fit`, `eval`) |
| E13 | `run_e13.py` (`fit`, `eval`), `run_e13_diag.py`; needs the E12 parameters |
| E14 | `classical/run_e14.py`; needs the E01 predictions and E09 results |
| E15 | `run_e15.py`; needs the E01 predictions |
| E16 | `run_e16.py` (`ohio`, `azt1d`); needs E01, E03, E06 and E11 outputs; figures: `report/src/make_figs_e16.py` |
| E13b | `run_e13b_divergence.py`; needs the E13 fits |
| E17 | `classical/run_e17_azt1d.py`; needs the E11 twin and network results |
| E18 | `run_e18.py` (arms S, B; stages `fit`, `eval`, flag `--arm`), `run_e18_twins.py` (`H04`, `MVP`, `RBG`; stages `check`, `fit`, `eval`, flag `--model`); both need the E12 parameters |
| E18b | `run_e18_response.py`; needs the E18 fits |
| E19 | `run_e19.py` (`train`, `eval`, `response`); needs the E01 scaler and the E12 parameters; training needs a GPU |
| E21 | `run_e18_twins.py --fix_r`, then `run_e18_response.py` |
| E22 | `run_stats.py`; reads the E18, E12 and E21 per-patient CSVs and refits nothing; seconds to run |
| — | `verify_report.py`; recomputes every registered report figure from the CSVs and flags mismatches, across `report.tex`, `summary.tex` and `TEAM_PLAN.md`. `--self-test` proves the checks can fail. Not an experiment; run it before any commit that touches the report |
| — | `make_figs_late.py`; builds the six figures of E18--E22 (`fig12`--`fig17` in `report/src/figs/`) straight from the run CSVs. The late experiments had no figures at all. Not an experiment; re-run it after any change to those CSVs |

## Merge history
`run_e18b.py` (H04, MVP) and `run_e18c.py` (RBG) were produced from one another by text replacement and were merged
into `run_e18_twins.py` on 2026-12-30. `nm`, `problem`, `run_all` and `share_bad` had been byte-identical between
them; the arms genuinely differ only in the twin module, in how the insulin input is built, in the parameter table
`eval` writes, and in `check`. Equivalence was proved before the originals were deleted:

- the `check` output of all three arms is byte-identical to the originals';
- the start vector and objective of `problem()` are bit-for-bit equal for all three arms on patient 559;
- re-running `eval` on the 12-patient RBG fits reproduces all three CSVs **and** the stdout byte-for-byte.

The originals remain in git history at `b1f52fd`, which is the commit the E18 and E21 findings cite as their
provenance. Those findings have deliberately **not** been rewritten to name the merged script: the results were
produced by the originals, and saying otherwise would be false.

`run_e18.py` (arms S and B) was **not** merged in. It has no `check` stage and takes `--arm` rather than `--model`,
so the equivalence method above cannot be applied to it, and its arms use a different twin module (`twin_s.py`).
Merging it would need a different and weaker argument; it is left alone deliberately.
