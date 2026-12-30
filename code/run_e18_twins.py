"""E18 published twins H04 (Hovorka 2004), MVP (Kanderian 2009) and RBG (ReplayBG, Cappon 2023): check, fit, evaluate.
Resumable per patient. Definition: runs/E18_richer_twins/DEFINITION.md (D67).
Usage: python run_e18_twins.py <check|fit|eval> <ohio_dir> <runs_root> <out_dir> --model H04|MVP|RBG [--pids 584,588] [--jobs 2] [--max_rounds 3] [--fix_r 225.0]
check: equilibrium and meal/bolus sanity of the equations with the published population values (no fitting).
Fitting = adaptive Nelder-Mead (3000 + 1500 evaluations) from the published population values, then E12-style continuation rounds (2000 evaluations
until the objective gains less than 1e-3, at most --max_rounds). Evaluation at the E01 origins against the E12 table (EKF old/new, networks).

Merged 2026-12-30 from run_e18b.py (H04, MVP) and run_e18c.py (RBG), which were produced from one another by text
replacement. `nm`, `problem`, `run_all` and `share_bad` were byte-identical across the two; the arms differ only in
the twin module, in how the insulin input is built, in the parameter table written by `eval`, and in `check`.
Equivalence was proved before the originals were deleted: the `check` output of all three arms and the three `eval`
CSVs of the 12-patient RBG run are byte-identical to those of the originals.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, time, argparse, importlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D

# arm -> (twin module, model index within that module)
ARMS = {"H04": ("uqgluc.twin2", 0), "MVP": ("uqgluc.twin2", 1), "RBG": ("uqgluc.twin3", 0)}
HMAX = max(D.HORIZONS)
ROUND_EVALS, TOL_ROUND, L_REQ = 2000, 1e-3, 36


def arm(name):
    """Twin module and model index for an arm. importlib caches, so this is cheap and is safe to call inside a
    joblib worker - which is the point: workers are separate processes that re-import this module, so anything the
    parent set as a module global would not reach them (the E21 --fix_r bug, D73)."""
    mod, model = ARMS[name]
    return importlib.import_module(mod), model


def inputs(p, name):
    """CGM, insulin, carbohydrates, basal per bin. For RBG the insulin is delayed by 8 min (linear interpolation
    between 5-min bins: u_d[t] = 0.4 u[t-1] + 0.6 u[t-2], paper eq. 1) and W.IPB is set to the steady-state plasma
    insulin of the mean basal rate of the fitting part, mU/l."""
    W, _ = arm(name)
    d = p.df
    ui0 = d.insulin.values.astype(float); fut = d.basal_rate.values * D.DT / 60.0
    if name == "RBG":
        ui = np.zeros_like(ui0); ui[1:] += 0.4 * ui0[:-1]; ui[2:] += 0.6 * ui0[:-2]
        n = int(np.flatnonzero(d.part.values == "fit")[-1]) + 1
        W.IPB[0] = W.ipb_from_basal(fut[:n])
        return d.cgm.values.astype(float), ui, d.carbs.values.astype(float), fut
    return (d.cgm.values.astype(float), ui0, d.carbs.values.astype(float), fut)


def problem(p, name):
    W, model = arm(name)
    z, ui, uc, fut = inputs(p, name)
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


def run_all(p, name, theta):
    W, model = arm(name)
    z, ui, uc, fut = inputs(p, name)
    th, Q, R = W.unpack(model, np.array(theta)); x0, P0 = W.init_state(model, z, ui)
    all_o = np.flatnonzero(~np.isnan(z) & (np.arange(len(z)) < len(z) - HMAX)).astype(np.int64)
    _, mu, var = W.run_filter2(model, z, ui, uc, fut, th, Q, R, x0, P0, all_o, HMAX, False)
    return all_o, mu, var, th, Q, R


def share_bad(p, name, theta):
    all_o, mu, _, _, _, _ = run_all(p, name, theta)
    m = mu[:, HMAX - 1]; bad = ~np.isfinite(m) | (m < 0) | (m > 700)
    out = {}
    for split in ("fit", "val", "test"):
        o = D.origins(p, split, 1); o = o[o < len(p.df) - HMAX]
        out[split] = float(bad[np.searchsorted(all_o, o)].mean())
    return out


def one(p, name, OUT, max_rounds, fix_r=None):
    W, _ = arm(name)
    if fix_r is not None:                      # set inside the worker, not in the parent: see arm() above
        W.R_FIX[0] = fix_r
    path = OUT / "twin" / f"{p.pid}.json"
    f, start = problem(p, name)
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
    s["share_bad"] = share_bad(p, name, s["theta"]); save(path, s)


def parameter_row(name, p, s, th, Q, R):
    """The arms report different parameter tables: twin2's vector is all log-parameters, twin3's is already in
    natural units with Gb on a logit and the noise terms held separately."""
    W, model = arm(name)
    common = dict(pid=p.pid, model=name, obj=s["obj"], rounds=len(s["rounds"]), R_eff=R)
    tail = dict(bad_fit=s["share_bad"]["fit"], bad_val=s["share_bad"]["val"], bad_test=s["share_bad"]["test"])
    if name == "RBG":
        named = {n: float(t) for n, t in zip(["SG", "SI", "p2", "Gb", "kd", "ka2", "kabs", "kempt"], th[:8])}
        return dict(**common, **named, Ipb=float(th[8]), qG=float(Q[0, 0]), qX=float(Q[1, 1]),
                    qD=float(Q[5, 5] / (1000.0 / W.BW) ** 2), **tail)
    return dict(**common, **{n: float(np.exp(v)) for n, v in zip(W.NAMES[model], s["theta"])}, **tail)


def stage_eval(P, runs, OUT, name):
    import uqgluc.evaluate as E
    base = pd.read_csv(runs / "E12_twin_convergence" / "12_per_patient.csv", dtype={"pid": str})
    rows, par = [], []
    for p in P:
        s = json.loads((OUT / "twin" / f"{p.pid}.json").read_text())
        assert s["done"], f"{p.pid} not finished"
        all_o, mu, var, th, Q, R = run_all(p, name, s["theta"])
        par.append(parameter_row(name, p, s, th, Q, R))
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


def check_twin2(name):
    """Equations with the published values, insulin sensitivities scaled as in the fit start (patient: 30 U/day, median glucose 150 mg/dL):
    equilibrium with a constant basal, response to a 50 g meal and to a 4 U bolus."""
    W, model = arm(name)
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
        for t in range(60):
            u = ui30[0] + (ins if t == 0 else 0.0); c = carb if t == 0 else 0.0
            for _ in range(5):
                x = W._sub(model, x, u / 5.0, c / 5.0, th)
            tr.append(x[-1])
        tr = np.array(tr)
        print(f"{name} {label}: start {g0:.0f}, peak {tr.max():.0f} at {5 * (int(tr.argmax()) + 1)} min, minimum {tr.min():.0f} at {5 * (int(tr.argmin()) + 1)} min, after 5 h {tr[-1]:.0f} mg/dL")


def check_rbg(name):
    """Equations with the prior means: steady state at the basal rate (must equal Gb), steady state with 20 % more / less insulin, meal and bolus responses."""
    W, _ = arm(name)
    z = np.full(288, 150.0); ufut = np.full(288, 30.0 / 288.0)
    W.IPB[0] = W.ipb_from_basal(ufut)
    th, Q, R = W.unpack(0, W.start_vector())
    print(f"RBG prior means: " + ", ".join(f"{n}={t:.4g}" for n, t in zip(W.NAMES[0][:8], th[:8])) + f", Ipb={th[8]:.2f} mU/l")
    def settle(u_bin, hours=72):
        x, _ = W.init_state(0, z, ufut)
        for _ in range(hours * 12):
            for _ in range(5):
                x = W._sub_rbg(x, u_bin / 5.0, 0.0, th)
        return x
    for fac in (0.8, 1.0, 1.2):
        x = settle(fac * 30.0 / 288.0)
        print(f"RBG constant insulin {fac:.1f} x basal: steady-state glucose {x[0]:.1f} mg/dL (Gb {th[3]:.1f})")
    for label, ins, carb in (("50 g meal, no extra insulin", 0.0, 50.0), ("4 U bolus, no meal", 4.0, 0.0), ("50 g meal with 5 U bolus", 5.0, 50.0)):
        x = settle(30.0 / 288.0); g0 = x[8]; tr = []
        ud = np.zeros(60); ud[1] += 0.4 * ins; ud[2] += 0.6 * ins
        for t in range(60):
            u = 30.0 / 288.0 + ud[t]; c = carb if t == 0 else 0.0
            for _ in range(5):
                x = W._sub_rbg(x, u / 5.0, c / 5.0, th)
            tr.append(x[8])
        tr = np.array(tr)
        print(f"RBG {label}: start {g0:.0f}, peak {tr.max():.0f} at {5 * (int(tr.argmax()) + 1)} min, minimum {tr.min():.0f} at {5 * (int(tr.argmin()) + 1)} min, after 5 h {tr[-1]:.0f} mg/dL")


def stage_check(name):
    (check_rbg if name == "RBG" else check_twin2)(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("check", "fit", "eval")); ap.add_argument("ohio", nargs="?"); ap.add_argument("runs", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--model", required=True, choices=tuple(ARMS)); ap.add_argument("--pids", default=None)
    ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--max_rounds", type=int, default=3)
    ap.add_argument("--fix_r", type=float, default=None,
                    help="E21 (D73): hold the CGM noise variance at this value, (mg/dL)^2, instead of fitting it")
    A = ap.parse_args()
    if A.fix_r is not None:
        W, _ = arm(A.model)
        W.R_FIX[0] = A.fix_r
        print(f"E21: CGM noise variance held at R = {A.fix_r:g} (mg/dL)^2, i.e. SD {A.fix_r ** 0.5:.1f} mg/dL", flush=True)
    if A.stage == "check":
        stage_check(A.model); sys.exit()
    OUT = Path(A.out); (OUT / "twin").mkdir(parents=True, exist_ok=True)
    P = D.load_all(A.ohio)
    assert len(P) == 12
    if A.pids:
        P = [p for p in P if p.pid in set(A.pids.split(","))]
    if A.stage == "fit":
        Parallel(n_jobs=A.jobs)(delayed(one)(p, A.model, OUT, A.max_rounds, A.fix_r) for p in P)
        print("ALL FITS DONE", flush=True)
    else:
        stage_eval(P, Path(A.runs), OUT, A.model)
