"""E09 digital twin (EKF) with k days of the held-out patient and leave-one-out priors (D49, D50). Resumable per (patient, k).
Usage: python run_e09_twin.py <data_dir> <E01_run_dir> <out_dir> [--patients 559,563] [--n_jobs 2]
  -> <out_dir>/pred/<pid>_EKF_k<k>.npz (per-sample predictions: Drive only, never GitHub) and <out_dir>/twin/<pid>_k<k>.json"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.twin as T

KS = ("0", "3", "7", "14", "full")
HMAX = max(D.HORIZONS)
DAY = 24 * 60 // D.DT
ALL_PRIOR = (T.PRIOR_MEAN.copy(), T.PRIOR_SD.copy())


def v2_theta(run, pid):
    return np.array(json.load(open(run / "archive_twin_v2" / "twin" / f"{pid}.json"))["EKF"]["theta"])


def sts(thetas):
    """D38 two-stage estimate: median, 1.4826*MAD with SD floor 0.5, for the 4 prior parameters; median of the noise ones."""
    med = np.median(thetas, 0)
    sd = np.maximum(1.4826 * np.median(np.abs(thetas - med), 0), 0.5)
    return med[:4], sd[:4], med[4:]


def window(p, k):
    n_fit = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
    if k == "full":
        return 0, n_fit
    return max(0, n_fit - (int(k) or 1) * DAY), n_fit              # k = 0 uses 1 day only to read the basal setting (D50)


def nm(f, v0, maxfev):
    """Nelder-Mead (adaptive) with one restart, as in fit_twins.py (D28)."""
    r = minimize(f, v0, method="Nelder-Mead", options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-4, adaptive=True))
    r2 = minimize(f, r.x, method="Nelder-Mead", options=dict(maxfev=maxfev // 2, xatol=1e-3, fatol=1e-4, adaptive=True))
    return (r2 if r2.fun <= r.fun else r), r.nfev + r2.nfev


def one(p, k, others, test_o, OUT):
    pred = OUT / "pred" / f"{p.pid}_EKF_k{k}.npz"
    if pred.exists():
        return
    d = p.df; start, n_fit = window(p, k)
    med, sd, noise = sts(others)
    u_ref = float(np.median(d.basal_rate.values[start:n_fit]))
    z = d.cgm.values.astype(float)
    ui, uc = d.insulin.values - u_ref * D.DT / 60.0, d.carbs.values.astype(float)
    bd = (d.basal_rate.values - u_ref) * D.DT / 60.0
    info = dict(pid=p.pid, k=k, u_ref=u_ref, prior_mean=med.tolist(), prior_sd=sd.tolist())
    if k == "0":
        v = np.r_[med, noise]
    else:
        T.PRIOR_MEAN, T.PRIOR_SD = med, sd                          # leave-one-out priors (module globals read by T.penalty)
        zw = z[start:n_fit]
        o = D.origins(p, "fit", 1)
        o = o[(o >= start) & (o < n_fit - HMAX)][::6] - start
        v0 = T.theta0(np.nanmean(zw)); v_start = v0.copy(); v_start[T.PRIOR_IDX] = med
        f = lambda x: T.objective(x, 0, zw, ui[start:n_fit], uc[start:n_fit], bd[start:n_fit], o, D.HORIZONS, 1.0, True, v0)
        t0 = time.time(); r, nfev = nm(f, v_start, 2000); v = r.x
        info.update(fit_s=time.time() - t0, nfev=int(nfev), obj_end=float(r.fun), n_obj_origins=int(len(o)),
                    cgm_coverage=float(np.mean(~np.isnan(zw))), window_samples=int(n_fit - start))
    th, Q, R = T.unpack(v); x0, P0 = T.init_state(z)
    _, mu, var, _ = T.run_filter(0, z, ui, uc, bd, th, Q, R, x0, P0, test_o, HMAX, False, False)
    cols = [h - 1 for h in D.HORIZONS]
    assert np.isfinite(mu[:, cols]).all() and np.all(var[:, cols] > 0), f"bad forecasts {p.pid} k={k}"
    np.savez_compressed(pred, origin=test_o, w=np.ones((len(test_o), len(cols), 1), np.float32),
                        mu=mu[:, cols, None].astype(np.float32), sd=np.sqrt(var[:, cols, None]).astype(np.float32))
    info.update(theta=v.tolist(), p1=th[0], SI=th[2] / th[1], c=th[5], Gb=th[6], R=R)
    json.dump(info, open(OUT / "twin" / f"{p.pid}_k{k}.json", "w"), indent=1, default=float)
    print(f"{p.pid} k={k}: " + (f"fit {info['fit_s']:.0f}s obj {info['obj_end']:.3f} " if k != "0" else "priors only ")
          + f"p1={th[0]:.3g} SI={th[2] / th[1]:.3g} c={th[5]:.3g} Gb={th[6]:.0f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("e01"); ap.add_argument("out")
    ap.add_argument("--patients", default=None); ap.add_argument("--n_jobs", type=int, default=2)
    A = ap.parse_args()
    RUN, OUT = Path(A.e01), Path(A.out)
    for s in ("pred", "twin"):
        (OUT / s).mkdir(parents=True, exist_ok=True)
    P = {p.pid: p for p in D.load_all(A.data)}
    V2 = {q: v2_theta(RUN, q) for q in P}
    # check: the two-stage estimate from all 12 reproduces the E01 priors of D38
    med, sd, _ = sts(np.array(list(V2.values())))
    print("all-12 prior mean", med.round(4), "vs D38", ALL_PRIOR[0], "| sd", sd.round(4), "vs", ALL_PRIOR[1], flush=True)
    assert np.allclose(med, ALL_PRIOR[0], atol=2e-3) and np.allclose(sd, ALL_PRIOR[1], atol=2e-3)
    idx = np.load(RUN / "dl" / "index.npz", allow_pickle=True)
    who = A.patients.split(",") if A.patients else sorted(P)
    jobs = []
    for k in KS:
        for q in who:
            test_o = np.sort(idx["test_origin"][idx["test_pid"] == q]).astype(np.int64)
            jobs.append(delayed(one)(P[q], k, np.array([V2[r] for r in sorted(P) if r != q]), test_o, OUT))
    Parallel(n_jobs=A.n_jobs)(jobs)
    print("DONE", flush=True)

