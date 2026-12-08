"""E12 twin convergence check (D58): continue the E01 v3 EKF identification from the saved parameters. Resumable.
Usage: python run_e12.py <fit|eval> <ohio_dir> <runs_root> <out_dir> [--jobs 2]
  Outputs are parameters and aggregates only (no per-sample predictions)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.twin as T

ROUND_EVALS, MAX_ROUNDS, TOL_ROUND, TOL_REPRO, SUPPORT = 2000, 10, 1e-3, 1e-3, 0.02


def inputs(p):                                      # same as fit_twins.inputs
    d = p.df
    u_ref = float(np.median(d.basal_rate[d.part == "fit"]))
    return (d.cgm.values.astype(float), d.insulin.values - u_ref * D.DT / 60.0, d.carbs.values.astype(float),
            (d.basal_rate.values - u_ref) * D.DT / 60.0)


def objective_for(p):                               # same data, origins and anchor as fit_twins.one
    z, ui, uc, bd = inputs(p)
    n = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
    o = D.origins(p, "fit", 1)
    o = o[o < n - max(D.HORIZONS)][::6]
    anchor = T.theta0(np.nanmean(z[:n]))
    return lambda v: T.objective(v, 0, z[:n], ui[:n], uc[:n], bd[:n], o, D.HORIZONS, 1.0, True, anchor)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, path)


def one_round(p, runs, OUT):
    path = OUT / "twin" / f"{p.pid}.json"
    f = objective_for(p)
    if path.exists():
        s = json.loads(path.read_text())
    else:
        old = json.load(open(runs / "E01_baseline" / "twin" / f"{p.pid}.json"))["EKF"]
        now = float(f(np.array(old["theta"])))
        assert abs(now - old["obj_end"]) < TOL_REPRO, f"{p.pid}: objective {now} does not reproduce saved {old['obj_end']}"
        s = dict(pid=p.pid, theta0=old["theta"], theta=old["theta"], obj0=now, obj_saved=old["obj_end"], obj=now, rounds=[], done=False)
        save(path, s)
    if s["done"]:
        return
    t0 = time.time()
    r = minimize(f, np.array(s["theta"]), method="Nelder-Mead", options=dict(maxfev=ROUND_EVALS, xatol=1e-3, fatol=1e-4, adaptive=True))
    gain = s["obj"] - float(r.fun)
    if gain > 0:
        s["theta"], s["obj"] = r.x.tolist(), float(r.fun)
    s["rounds"].append(dict(nfev=int(r.nfev), gain=gain, obj=s["obj"], seconds=time.time() - t0))
    s["done"] = bool(gain < TOL_ROUND or len(s["rounds"]) >= MAX_ROUNDS)
    save(path, s)
    print(f"{p.pid} round {len(s['rounds'])}: obj {s['obj']:.4f} gain {gain:.4f} total {s['obj0'] - s['obj']:.4f} "
          f"nfev {r.nfev} {time.time() - t0:.0f}s{' DONE' if s['done'] else ''}", flush=True)


def stage_fit(P, runs, OUT, jobs):
    (OUT / "twin").mkdir(parents=True, exist_ok=True)
    for _ in range(MAX_ROUNDS):
        todo = [p for p in P if not ((OUT / "twin" / f"{p.pid}.json").exists()
                                     and json.loads((OUT / "twin" / f"{p.pid}.json").read_text())["done"])]
        if not todo:
            break
        Parallel(n_jobs=jobs)(delayed(one_round)(p, runs, OUT) for p in todo)
    print("ALL FITS DONE", flush=True)


def stage_eval(P, runs, OUT):
    import uqgluc.evaluate as E
    dl = runs / "E01_baseline" / "dl"
    idx = np.load(dl / "index.npz", allow_pickle=True)
    nets = {n: {s: np.load(dl / f"{n}_{s}.npz") for s in ("val", "test")} for n in ("LSTM-Gauss", "DeepEnsemble")}
    rows, fit = [], []
    for p in P:
        s = json.loads((OUT / "twin" / f"{p.pid}.json").read_text())
        assert s["done"], f"{p.pid} not finished"
        row = dict(pid=p.pid, obj_old=s["obj0"], obj_new=s["obj"], rounds=len(s["rounds"]), last_gain=s["rounds"][-1]["gain"],
                   hit_round_limit=len(s["rounds"]) >= MAX_ROUNDS and s["rounds"][-1]["gain"] >= TOL_ROUND)
        for w, key in (("old", "theta0"), ("new", "theta")):
            th, _, R = T.unpack(np.array(s[key]))
            row.update({f"p1_{w}": th[0], f"SI_{w}": th[2] / th[1], f"c_{w}": th[5], f"Gb_{w}": th[6], f"R_{w}": R})
        fit.append(row)
        z, ui, uc, bd = inputs(p)
        all_o = np.flatnonzero(~np.isnan(z) & (np.arange(len(z)) < len(z) - max(D.HORIZONS)))
        for split in ("val", "test"):
            m = idx[f"{split}_pid"].astype(str) == p.pid
            org, y = idx[f"{split}_origin"][m], idx[f"{split}_y"][m]
            assert m.any()
            pos = np.searchsorted(all_o, org); assert np.all(all_o[pos] == org)
            preds = {}
            for name, key in (("EKF-old", "theta0"), ("EKF-new", "theta")):
                th, Q, R = T.unpack(np.array(s[key])); x0, P0 = T.init_state(z)
                _, mu, var, _ = T.run_filter(0, z, ui, uc, bd, th, Q, R, x0, P0, all_o, max(D.HORIZONS), False, False)
                preds[name] = [(np.ones((len(org), 1)), mu[pos, h - 1][:, None], np.sqrt(np.maximum(var[pos, h - 1], 1e-6))[:, None])
                               for h in D.HORIZONS]
            for n, a in nets.items():
                preds[n] = [tuple(a[split][k][m][:, j] for k in ("w", "mu", "sd")) for j in range(len(D.HORIZONS))]
            for name, per_h in preds.items():
                for j, h in enumerate(D.HORIZONS):
                    ps = E.per_sample(y[:, j], *per_h[j])
                    a = E.aggregate(ps)
                    low = y[:, j] < 70
                    rows.append(dict(pid=p.pid, split=split, model=name, horizon_min=h * D.DT, n=len(org), CRPS=a["CRPS"], RMSE=a["RMSE"],
                                     PICP95=a["PICP95"], n_lt70=int(low.sum()),
                                     PICP95_lt70=E.aggregate(ps, low)["PICP95"] if low.any() else np.nan))
    fit = pd.DataFrame(fit); fit.to_csv(OUT / "12_fit.csv", index=False)
    res = pd.DataFrame(rows); res.to_csv(OUT / "12_per_patient.csv", index=False)
    med = res.groupby(["split", "horizon_min", "model"])[["CRPS", "RMSE", "PICP95", "PICP95_lt70"]].median()
    med.reset_index().to_csv(OUT / "12_summary_median.csv", index=False)
    pd.set_option("display.width", 200)
    print(fit.round(4).to_string(index=False)); print(med.round(3).to_string())
    verdict = []
    for hm in (30, 60):
        g = res[(res.split == "val") & (res.horizon_min == hm)].pivot(index="pid", columns="model", values="CRPS")
        rel = (g["EKF-old"] - g["EKF-new"]) / g["EKF-old"]
        t = res[(res.split == "test") & (res.horizon_min == hm)].pivot(index="pid", columns="model", values="CRPS")
        verdict.append(dict(horizon_min=hm, median_rel_improvement_val=float(rel.median()), improved_in=int((rel > 0).sum()),
                            supported=bool(rel.median() >= SUPPORT),
                            median_rel_improvement_test=float(((t["EKF-old"] - t["EKF-new"]) / t["EKF-old"]).median()),
                            new_beats_ensemble_test=int((t["EKF-new"] < t["DeepEnsemble"]).sum()),
                            new_beats_lstm_test=int((t["EKF-new"] < t["LSTM-Gauss"]).sum())))
    v = pd.DataFrame(verdict); v.to_csv(OUT / "12_verdict.csv", index=False)
    print(v.round(4).to_string(index=False)); print("EVAL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fit", "eval")); ap.add_argument("ohio"); ap.add_argument("runs"); ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=2)
    A = ap.parse_args()
    OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
    P = D.load_all(A.ohio)
    assert len(P) == 12
    if A.stage == "fit":
        stage_fit(P, Path(A.runs), OUT, A.jobs)
    else:
        stage_eval(P, Path(A.runs), OUT)

