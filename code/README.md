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
| E18 | `run_e18.py` (arms S, B), `run_e18b.py` (`H04`, `MVP`), `run_e18c.py` (`RBG`); each takes `check`, `fit`, `eval`; needs the E12 parameters. **The three are near-identical and should become one script with a model flag — see the note below** |
| E18b | `run_e18_response.py`; needs the E18 fits |
| E19 | `run_e19.py` (`train`, `eval`, `response`); needs the E01 scaler and the E12 parameters; training needs a GPU |

## Known duplication
`run_e18.py`, `run_e18b.py` and `run_e18c.py` differ only in which twin module they import and, for `RBG`, in how the
insulin input is built. `b` and `c` were produced from the first by text replacement. They should be merged into one
script taking `--model S|B|MVP|H04|RBG`. This has **not** been done yet, for two reasons: the merge cannot be verified
without the data, which is not held locally; and the E18 results were produced by these exact files, whose state is
preserved at commit `23740dc`. Merge after the E18 runs finish, and prove equivalence by re-running the `check` stage of
each model against the current output before deleting anything.

