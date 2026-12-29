"""E18 arms S and B (D65): fit and evaluate the repaired twin. Resumable per patient. Definition: runs/E18_richer_twins/DEFINITION.md.
Usage: python run_e18.py <fit|eval> <ohio_dir> <runs_root> <out_dir> --arm S|B [--pids 584,588] [--jobs 2] [--max_rounds 4]
Procedure = E01 v3 (adaptive Nelder-Mead 2000 + 1000 evaluations, D28) followed by the E12 continuation (rounds of 2000 evaluations until the
objective gains less than 1e-3), so that the comparison with the E12 continued twin is on equal fitting effort. Outputs: parameters and aggregates."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.twin as T, uqgluc.twin_s as S

HMAX = max(D.HORIZONS)
ROUND_EVALS, TOL_ROUND = 2000, 1e-3
L_REQ = 36                                            # origins as E01 (checked in run_e14.py against E01's index)


def inputs(p):
    d = p.df
    u_ref = float(np.median(d.basal_rate[d.part == "fit"]))
    return (d.cgm.values.astype(float), d.insulin.values - u_ref * D.DT / 60.0, d.carbs.values.astype(float),
            (d.basal_rate.values - u_ref) * D.DT / 60.0)


def problem(p, arm):
    z, ui, uc, bd = inputs(p)
    n = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
    o = D.origins(p, "fit", 1); o = o[o < n - HMAX][::6]
    anchor = T.theta0(np.nanmean(z[:n]))
    start = anchor.copy(); start[T.PRIOR_IDX] = T.PRIOR_MEAN
    if arm == "B":
        start[3] = S.gb_logit(S.GB_MEAN)
    f = lambda v: S.objective_s(v, z[:n], ui[:n], uc[:n], bd[:n], o, D.HORIZONS, arm, anchor)
    return f, start


def nm(f, v0, maxfev):
    return minimize(f, v0, method="Nelder-Mead", options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-4, adaptive=True))


def save(path, state):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(state, indent=1)); os.replace(tmp, path)


def share_bad(p, theta):
    z, ui, uc, bd = inputs(p)
    th, Q, R = T.unpack(np.array(theta)); x0, P0 = T.init_state(z)
    all_o = np.flatnonzero(~np.isnan(z) & (np.arange(len(z)) < len(z) - HMAX)).astype(np.int64)
    _, mu, var, _ = S.run_filter_s(0, z, ui, uc, bd, th, Q, R, x0, P0, all_o, HMAX, False, False, S.B_MAX)
    m = mu[:, HMAX - 1]; bad = ~np.isfinite(m) | (m < 0) | (m > 700)
    out = {}
    for split in ("fit", "val", "test"):
        o = D.origins(p, split, 1); o = o[o < len(z) - HMAX]
        out[split] = float(bad[np.searchsorted(all_o, o)].mean())
    return out


def one(p, arm, OUT, max_rounds):
    path = OUT / "twin" / f"{p.pid}.json"
    f, start = problem(p, arm)
    if path.exists():
        s = json.loads(path.read_text())
    else:
        t0 = time.time()
        r = nm(f, start, 2000); r2 = nm(f, r.x, 1000)
        best = r2 if r2.fun <= r.fun else r
        s = dict(pid=p.pid, arm=arm, theta=best.x.tolist(), obj=float(best.fun), obj_start=float(f(start)), nfev0=int(r.nfev + r2.nfev),
                 rounds=[], done=False, seconds=time.time() - t0)
        save(path, s)
        print(f"{p.pid} [{arm}] initial fit: obj {s['obj']:.4f} {s['seconds']:.0f}s", flush=True)
    while not s["done"]:
        t0 = time.time()
        r = nm(f, np.array(s["theta"]), ROUND_EVALS)
        gain = s["obj"] - float(r.fun)
        if gain > 0:
            s["theta"], s["obj"] = r.x.tolist(), float(r.fun)
        s["rounds"].append(dict(nfev=int(r.nfev), gain=gain, obj=s["obj"], seconds=time.time() - t0))
        s["done"] = bool(gain < TOL_ROUND or len(s["rounds"]) >= max_rounds)
        save(path, s)
        print(f"{p.pid} [{arm}] round {len(s['rounds'])}: obj {s['obj']:.4f} gain {gain:.4f} {time.time() - t0:.0f}s{' DONE' if s['done'] else ''}", flush=True)
    s["share_bad"] = share_bad(p, s["theta"]); save(path, s)


def stage_eval(P, runs, OUT, arm):
    import uqgluc.evaluate as E
    base = pd.read_csv(runs / "E12_twin_convergence" / "12_per_patient.csv", dtype={"pid": str})
    rows, par = [], []
    for p in P:
        s = json.loads((OUT / "twin" / f"{p.pid}.json").read_text())
        assert s["done"], f"{p.pid} not finished"
        z, ui, uc, bd = inputs(p)
        th, Q, R = T.unpack(np.array(s["theta"])); x0, P0 = T.init_state(z)
        all_o = np.flatnonzero(~np.isnan(z) & (np.arange(len(z)) < len(z) - HMAX)).astype(np.int64)
        _, mu, var, _ = S.run_filter_s(0, z, ui, uc, bd, th, Q, R, x0, P0, all_o, HMAX, False, False, S.B_MAX)
        par.append(dict(pid=p.pid, arm=arm, obj=s["obj"], rounds=len(s["rounds"]), p1=th[0], SI=th[2] / th[1], c=th[5], Gb=th[6], R=R,
                        qb=Q[6, 6], bad_fit=s["share_bad"]["fit"], bad_val=s["share_bad"]["val"], bad_test=s["share_bad"]["test"]))
        for split in ("val", "test"):
            o = D.origins(p, split, L_REQ)
            pos = np.searchsorted(all_o, o); assert np.all(all_o[pos] == o)
            for j, h in enumerate(D.HORIZONS):
                y = p.df.cgm.values[o + h]
                ps = E.per_sample(y, np.ones((len(o), 1)), mu[pos, h - 1][:, None], np.sqrt(np.maximum(var[pos, h - 1], 1e-6))[:, None])
                a = E.aggregate(ps)
                rows.append(dict(pid=p.pid, split=split, model=f"EKF-{arm}", horizon_min=h * D.DT, n=len(o), CRPS=a["CRPS"], RMSE=a["RMSE"], PICP95=a["PICP95"]))
    res = pd.DataFrame(rows); par = pd.DataFrame(par)
    keep = base[base.model.isin(["EKF-old", "EKF-new", "LSTM-Gauss", "DeepEnsemble"])][["pid", "split", "model", "horizon_min", "n", "CRPS", "RMSE", "PICP95"]]
    both = pd.concat([keep, res], ignore_index=True)
    pids = sorted(res.pid.unique())
    res.to_csv(OUT / f"18_{arm}_per_patient.csv", index=False); par.to_csv(OUT / f"18_{arm}_parameters.csv", index=False)
    sub = both[both.pid.isin(pids)]
    med = sub.groupby(["split", "horizon_min", "model"])[["CRPS", "RMSE", "PICP95"]].median().reset_index()
    med.to_csv(OUT / f"18_{arm}_summary_median.csv", index=False)
    pd.set_option("display.width", 220)
    print(par.round(3).to_string(index=False)); print(med.round(3).to_string(index=False))
    for split in ("val", "test"):
        for hm in (30, 60):
            g = sub[(sub.split == split) & (sub.horizon_min == hm)].pivot(index="pid", columns="model", values="CRPS")
            print(split, hm, "EKF-%s vs EKF-new (E12 continued): better in %d of %d; median rel. change %.2f %%" %
                  (arm, int((g[f"EKF-{arm}"] < g["EKF-new"]).sum()), len(g), 100 * float(((g[f"EKF-{arm}"] - g["EKF-new"]) / g["EKF-new"]).median())))
    print("EVAL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fit", "eval")); ap.add_argument("ohio"); ap.add_argument("runs"); ap.add_argument("out")
    ap.add_argument("--arm", required=True, choices=("S", "B")); ap.add_argument("--pids", default=None)
    ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--max_rounds", type=int, default=4)
    A = ap.parse_args()
    OUT = Path(A.out); (OUT / "twin").mkdir(parents=True, exist_ok=True)
    P = D.load_all(A.ohio)
    assert len(P) == 12
    if A.pids:
        P = [p for p in P if p.pid in set(A.pids.split(","))]
    if A.stage == "fit":
        Parallel(n_jobs=A.jobs)(delayed(one)(p, A.arm, OUT, A.max_rounds) for p in P)
        print("ALL FITS DONE", flush=True)
    else:
        stage_eval(P, Path(A.runs), OUT, A.arm)
