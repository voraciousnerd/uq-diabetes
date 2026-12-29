"""E18 richer twins H04 (Hovorka 2004) and MVP (Kanderian 2009): fit, evaluate. Resumable per patient. Definition: runs/E18_richer_twins/DEFINITION.md.
Usage: python run_e18b.py <check|fit|eval> <ohio_dir> <runs_root> <out_dir> --model H04|MVP [--pids 584,588] [--jobs 2] [--max_rounds 3]
check: equilibrium and meal/bolus sanity of the equations with the published population values (no fitting).
Fitting = adaptive Nelder-Mead (3000 + 1500 evaluations) from the published population values, then E12-style continuation rounds (2000 evaluations
until the objective gains less than 1e-3, at most --max_rounds). Evaluation at the E01 origins against the E12 table (EKF old/new, networks)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.twin2 as W

HMAX = max(D.HORIZONS); MODEL = {"H04": 0, "MVP": 1}
ROUND_EVALS, TOL_ROUND, L_REQ = 2000, 1e-3, 36


def inputs(p):
    d = p.df
    return (d.cgm.values.astype(float), d.insulin.values.astype(float), d.carbs.values.astype(float), d.basal_rate.values * D.DT / 60.0)


def problem(p, model):
    z, ui, uc, fut = inputs(p)
    n = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
    o = D.origins(p, "fit", 1); o = o[o < n - HMAX][::6]
    f = lambda v: W.objective(v, model, z[:n], ui[:n], uc[:n], fut[:n], o, D.HORIZONS)
    return f, W.start_vector(model, z[:n], ui[:n])


def nm(f, v0, maxfev, scale=1.0):
    """Nelder-Mead with an explicit initial simplex (v2, D66). SciPy's default simplex moves a coordinate whose value is exactly 0 by only
    0.00025 and others by 5 % of their value; in log-space that left q_G, q_D, EGP (start log 1 = 0) practically frozen in the first
    pilot (E18 v1). Here every coordinate gets a step in log units: 0.3 for physiological parameters, 1.0 for the four noise terms
    (times `scale`, 0.3 for restarts from a found optimum)."""
    v0 = np.asarray(v0, float); n = len(v0)
    step = np.r_[np.full(n - 4, 0.3), np.full(4, 1.0)] * scale
    sim = np.vstack([v0] + [v0 + np.eye(n)[i] * step[i] for i in range(n)])
    return minimize(f, v0, method="Nelder-Mead", options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-4, adaptive=True, initial_simplex=sim))


def save(path, state):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(state, indent=1)); os.replace(tmp, path)


def run_all(p, model, theta):
    z, ui, uc, fut = inputs(p)
    th, Q, R = W.unpack(model, np.array(theta)); x0, P0 = W.init_state(model, z, ui)
    all_o = np.flatnonzero(~np.isnan(z) & (np.arange(len(z)) < len(z) - HMAX)).astype(np.int64)
    _, mu, var = W.run_filter2(model, z, ui, uc, fut, th, Q, R, x0, P0, all_o, HMAX, False)
    return all_o, mu, var, th, Q, R


def share_bad(p, model, theta):
    all_o, mu, _, _, _, _ = run_all(p, model, theta)
    m = mu[:, HMAX - 1]; bad = ~np.isfinite(m) | (m < 0) | (m > 700)
    out = {}
    for split in ("fit", "val", "test"):
        o = D.origins(p, split, 1); o = o[o < len(p.df) - HMAX]
        out[split] = float(bad[np.searchsorted(all_o, o)].mean())
    return out


def one(p, name, OUT, max_rounds):
    model = MODEL[name]; path = OUT / "twin" / f"{p.pid}.json"
    f, start = problem(p, model)
    if path.exists():
        s = json.loads(path.read_text())
    else:
        t0 = time.time()
        r = nm(f, start, 3000); r2 = nm(f, r.x, 1500, 0.3)
        best = r2 if r2.fun <= r.fun else r
        s = dict(pid=p.pid, model=name, theta=best.x.tolist(), obj=float(best.fun), obj_start=float(f(start)), nfev0=int(r.nfev + r2.nfev),
                 rounds=[], done=False, seconds=time.time() - t0)
        save(path, s)
        print(f"{p.pid} [{name}] initial fit: obj {s['obj']:.4f} (start {s['obj_start']:.4f}) {s['seconds']:.0f}s", flush=True)
    while not s["done"]:
        t0 = time.time()
        r = nm(f, np.array(s["theta"]), ROUND_EVALS, 0.3)
        gain = s["obj"] - float(r.fun)
        if gain > 0:
            s["theta"], s["obj"] = r.x.tolist(), float(r.fun)
        s["rounds"].append(dict(nfev=int(r.nfev), gain=gain, obj=s["obj"], seconds=time.time() - t0))
        s["done"] = bool(gain < TOL_ROUND or len(s["rounds"]) >= max_rounds)
        save(path, s)
        print(f"{p.pid} [{name}] round {len(s['rounds'])}: obj {s['obj']:.4f} gain {gain:.4f} {time.time() - t0:.0f}s{' DONE' if s['done'] else ''}", flush=True)
    s["share_bad"] = share_bad(p, model, s["theta"]); save(path, s)


def stage_eval(P, runs, OUT, name):
    import uqgluc.evaluate as E
    model = MODEL[name]
    base = pd.read_csv(runs / "E12_twin_convergence" / "12_per_patient.csv", dtype={"pid": str})
    rows, par = [], []
    for p in P:
        s = json.loads((OUT / "twin" / f"{p.pid}.json").read_text())
        assert s["done"], f"{p.pid} not finished"
        all_o, mu, var, th, Q, R = run_all(p, model, s["theta"])
        par.append(dict(pid=p.pid, model=name, obj=s["obj"], rounds=len(s["rounds"]), R_eff=R, **{n: float(np.exp(v)) for n, v in zip(W.NAMES[model], s["theta"])},
                        bad_fit=s["share_bad"]["fit"], bad_val=s["share_bad"]["val"], bad_test=s["share_bad"]["test"]))
        for split in ("val", "test"):
            o = D.origins(p, split, L_REQ)
            pos = np.searchsorted(all_o, o); assert np.all(all_o[pos] == o)
            for j, h in enumerate(D.HORIZONS):
                y = p.df.cgm.values[o + h]
                ps = E.per_sample(y, np.ones((len(o), 1)), mu[pos, h - 1][:, None], np.sqrt(np.maximum(var[pos, h - 1], 1e-6))[:, None])
                a = E.aggregate(ps)
                rows.append(dict(pid=p.pid, split=split, model=f"EKF-{name}", horizon_min=h * D.DT, n=len(o), CRPS=a["CRPS"], RMSE=a["RMSE"], PICP95=a["PICP95"]))
    res = pd.DataFrame(rows); par = pd.DataFrame(par)
    keep = base[base.model.isin(["EKF-old", "EKF-new", "LSTM-Gauss", "DeepEnsemble"])][["pid", "split", "model", "horizon_min", "n", "CRPS", "RMSE", "PICP95"]]
    sub = pd.concat([keep, res], ignore_index=True); sub = sub[sub.pid.isin(sorted(res.pid.unique()))]
    res.to_csv(OUT / f"18_{name}_per_patient.csv", index=False); par.to_csv(OUT / f"18_{name}_parameters.csv", index=False)
    med = sub.groupby(["split", "horizon_min", "model"])[["CRPS", "RMSE", "PICP95"]].median().reset_index()
    med.to_csv(OUT / f"18_{name}_summary_median.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(par.round(5).to_string(index=False)); print(med.round(3).to_string(index=False))
    for split in ("val", "test"):
        for hm in (30, 60):
            g = sub[(sub.split == split) & (sub.horizon_min == hm)].pivot(index="pid", columns="model", values="CRPS")
            print(split, hm, f"EKF-{name} vs EKF-new (E12 continued): better in %d of %d; median rel. change %.2f %%" %
                  (int((g[f"EKF-{name}"] < g["EKF-new"]).sum()), len(g), 100 * float(((g[f"EKF-{name}"] - g["EKF-new"]) / g["EKF-new"]).median())))
    print("EVAL DONE", flush=True)


def stage_check(name):
    """Equations with the published values, insulin sensitivities scaled as in the fit start (patient: 30 U/day, median glucose 150 mg/dL):
    equilibrium with a constant basal, response to a 50 g meal and to a 4 U bolus."""
    model = MODEL[name]
    z = np.full(288, 150.0); ui30 = np.full(288, 30.0 / 288.0)
    v = W.start_vector(model, z, ui30); th = np.exp(v[:W.NPAR[model]])
    print(f"{name} scaled start: " + ", ".join(f"{n}={t:.4g}" for n, t in zip(W.NAMES[model], th)))
    for basal_u_day in (20.0, 30.0, 40.0):
        print(f"{name} constant insulin {basal_u_day:.0f} U/day: steady-state sensor glucose {W.equilibrium_glucose(model, th, basal_u_day / 288.0):.1f} mg/dL")
    for label, ins, carb in (("50 g meal, no extra insulin", 0.0, 50.0), ("4 U bolus, no meal", 4.0, 0.0), ("50 g meal with 5 U bolus", 5.0, 50.0)):
        x, _ = W.init_state(model, z, ui30)
        for t in range(288):                                      # settle 24 h
            for _ in range(5):
                x = W._sub(model, x, ui30[0] / 5.0, 0.0, th)
        g0 = x[-1]; tr = []
        for t in range(60):                                       # 5 h
            u = ui30[0] + (ins if t == 0 else 0.0); c = carb if t == 0 else 0.0
            for _ in range(5):
                x = W._sub(model, x, u / 5.0, c / 5.0, th)
            tr.append(x[-1])
        tr = np.array(tr)
        print(f"{name} {label}: start {g0:.0f}, peak {tr.max():.0f} at {5 * (int(tr.argmax()) + 1)} min, minimum {tr.min():.0f} at {5 * (int(tr.argmin()) + 1)} min, after 5 h {tr[-1]:.0f} mg/dL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("check", "fit", "eval")); ap.add_argument("ohio", nargs="?"); ap.add_argument("runs", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--model", required=True, choices=("H04", "MVP")); ap.add_argument("--pids", default=None)
    ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--max_rounds", type=int, default=3)
    A = ap.parse_args()
    if A.stage == "check":
        stage_check(A.model); sys.exit()
    OUT = Path(A.out); (OUT / "twin").mkdir(parents=True, exist_ok=True)
    P = D.load_all(A.ohio)
    assert len(P) == 12
    if A.pids:
        P = [p for p in P if p.pid in set(A.pids.split(","))]
    if A.stage == "fit":
        Parallel(n_jobs=A.jobs)(delayed(one)(p, A.model, OUT, A.max_rounds) for p in P)
        print("ALL FITS DONE", flush=True)
    else:
        stage_eval(P, Path(A.runs), OUT, A.model)
