# Code

Each script states its usage at the top. Script names follow the experiment numbers.

## Shared modules (`uqgluc/`)
| File | Contents |
|---|---|
| `data.py` | OhioT1DM loading, 5-min grid, splits, forecast origins |
| `azt1d.py` | AZT1D loading and cleaning |
| `twin.py` | Bergman–Hovorka model, EKF, UKF, fitting objective, priors |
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

