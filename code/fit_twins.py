"""Personalise the digital twin per patient (EKF and UKF) by maximum a-posteriori predictive likelihood (v3, D38-D39) on
the FIT split only, then filter the whole series causally and store 1..12-step forecasts at every observed CGM time.
Usage:
  python fit_twins.py <data_dir> <run_dir> [n_jobs] [--w_ms 1.0] [--kinds EKF,UKF] [--params_from DIR] [--oracle] [--no_prior]
  --params_from DIR : do not fit; reuse the parameters in DIR/<pid>.json and only re-run the filters (e.g. E02 oracle forecasts)
  --oracle          : forecasts use the logged future insulin/carbs (E02 ablation of D6)
  --w_ms 0          : identification by one-step likelihood only (E05 ablation of D24)
  --no_prior        : plain ML without the v3 population prior / trust region (D38-D39 ablation)"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.twin as T

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("run"); ap.add_argument("n_jobs", nargs="?", type=int, default=2)
ap.add_argument("--w_ms", type=float, default=1.0); ap.add_argument("--kinds", default="EKF,UKF")
ap.add_argument("--params_from", default=None); ap.add_argument("--oracle", action="store_true")
ap.add_argument("--no_prior", action="store_true")
A = ap.parse_args()
DATA, RUN = Path(A.data), Path(A.run)
OUT = RUN / "twin"; OUT.mkdir(parents=True, exist_ok=True)
HMAX = max(D.HORIZONS); KIND = {"EKF": 0, "UKF": 1}; NAMES = A.kinds.split(",")


def inputs(p):
    d = p.df
    u_ref = float(np.median(d.basal_rate[d.part == "fit"]))
    return (d.cgm.values.astype(float), d.insulin.values - u_ref * D.DT / 60.0, d.carbs.values.astype(float),
            (d.basal_rate.values - u_ref) * D.DT / 60.0, u_ref)


def nm(f, v0, maxfev):
    """Nelder-Mead (adaptive) with one restart from the optimum (D28)."""
    r = minimize(f, v0, method="Nelder-Mead", options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-4, adaptive=True))
    r2 = minimize(f, r.x, method="Nelder-Mead", options=dict(maxfev=maxfev // 2, xatol=1e-3, fatol=1e-4, adaptive=True))
    return (r2 if r2.fun <= r.fun else r), r.nfev + r2.nfev


def one(p):
    z, ui, uc, bd, u_ref = inputs(p)
    n_fit = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
    zf, uif, ucf, bdf = z[:n_fit], ui[:n_fit], uc[:n_fit], bd[:n_fit]     # FIT split only: no val/test leakage
    o_fit = D.origins(p, "fit", 1)
    o_fit = o_fit[o_fit < n_fit - HMAX][::6]
    all_o = np.flatnonzero(~np.isnan(z) & (np.arange(len(z)) < len(z) - HMAX))
    src = json.load(open(Path(A.params_from) / f"{p.pid}.json")) if A.params_from else None
    res = dict(pid=p.pid, twin_version="v3", prior=not A.no_prior, u_ref=u_ref, n_fit=n_fit, n_obj_origins=int(len(o_fit)),
               w_ms=A.w_ms, oracle=A.oracle, params_from=A.params_from)
    v_start = T.theta0(np.nanmean(zf)); v_anchor = v_start.copy()
    if not A.no_prior:
        v_start[T.PRIOR_IDX] = T.PRIOR_MEAN                  # D38: MAP search starts at the prior mode (population medians)
    arrays = {}
    for name in NAMES:
        kind = KIND[name]
        if src:                                              # reuse identified parameters, no fitting
            r_x = np.array(src[name]["theta"]); res[name] = dict(src[name]); fit_s = src[name]["fit_s"]
        else:
            f = lambda v: T.objective(v, kind, zf, uif, ucf, bdf, o_fit, D.HORIZONS, A.w_ms, not A.no_prior, v_anchor)
            f0 = f(v_start)
            t0 = time.time(); r, nfev = nm(f, v_start, 2000 if kind == 0 else 600); fit_s = time.time() - t0
            r_x = r.x; res[name] = dict(theta=r.x.tolist(), obj_start=float(f0), obj_end=float(r.fun), nfev=int(nfev),
                                        penalty=float(T.penalty(r.x, int(np.sum(~np.isnan(zf))), v_anchor)) if not A.no_prior else 0.0)
        th, Q, R = T.unpack(r_x); x0, P0 = T.init_state(z)
        t0 = time.time()
        nll1, mu, var, inn = T.run_filter(kind, z, ui, uc, bd, th, Q, R, x0, P0, all_o, HMAX, True, A.oracle)
        run_s = time.time() - t0
        t0 = time.time(); T.run_filter(kind, z, ui, uc, bd, th, Q, R, x0, P0, all_o[:0], HMAX, False, False); step_s = time.time() - t0
        res[name].update(fit_s=fit_s, p1=th[0], SI=th[2] / th[1], p3=th[2], c=th[5], Gb=th[6], R=R, qG=Q[0, 0], qX=Q[1, 1],
                         qQ=Q[4, 4], qb=Q[6, 6], step_ms=1e3 * step_s / len(z), forecast_ms=1e3 * max(run_s - step_s, 0) / max(len(all_o), 1))
        arrays.update({f"{name}_mu": mu.astype(np.float32), f"{name}_var": var.astype(np.float32), f"{name}_innov": inn.astype(np.float32)})
        if kind == 0 and not src:
            v_start = r_x                                    # UKF initialised at the EKF optimum (initialisation only, D28)
    np.savez_compressed(OUT / f"{p.pid}.npz", origins=all_o, **arrays)
    json.dump(res, open(OUT / f"{p.pid}.json", "w"), indent=1, default=float)
    print(f"{p.pid}: " + " | ".join(f"{n} obj {res[n].get('obj_end', float('nan')):.3f} ({res[n]['fit_s']:.0f}s) "
                                     f"p1={res[n]['p1']:.3g} SI={res[n]['SI']:.3g} c={res[n]['c']:.3g} Gb={res[n]['Gb']:.0f} qQ={res[n]['qQ']:.3g}"
                                     for n in NAMES), flush=True)
    return res


if __name__ == "__main__":
    P = D.load_all(DATA)
    todo = [p for p in P if not (OUT / f"{p.pid}.json").exists()]      # resumable, no duplicate work
    print(f"{len(todo)} patients to process; args={vars(A)}", flush=True)
    Parallel(n_jobs=A.n_jobs, verbose=0)(delayed(one)(p) for p in todo)
    print("DONE", flush=True)

