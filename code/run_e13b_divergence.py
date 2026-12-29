"""E13b: why do the fitted twins of simulated patients 584 and 588 diverge? (post-hoc diagnosis, defined in
runs/E13b_divergence/DEFINITION.md). Reads the saved E13 parameters; rebuilds the simulated CGM from the seed.
Usage: python run_e13b_divergence.py <ohio_dir> <e13_dir> <out_dir> [--pids 584,588,559]
Writes aggregates only: 13b_first_bad.csv, 13b_daily.csv, 13b_param_swap.csv. "Impossible" = 60-min forecast mean below 0,
above 700 mg/dL or not finite (as run_e13_diag.py)."""
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.twin as T
import run_e13 as R13

H = max(D.HORIZONS)
NAMES = T.FREE


@njit(cache=False)
def trace(kind, z, ui, uc, basal_dev, th, Q, R, x0, P0, origins, Hmax):
    """run_filter with the state and the state variances stored at every step (forecast logic unchanged)."""
    N = z.shape[0]; x = x0.copy(); P = P0.copy()
    h = np.zeros(T.NX); h[0] = 1.0; h[6] = 1.0
    I = np.eye(T.NX)
    xs = np.empty((N, T.NX)); pv = np.empty((N, T.NX))
    mu = np.full((origins.shape[0], Hmax), np.nan)
    k = 0
    for t in range(N):
        if t > 0:
            x, P = T._predict(kind, x, P, ui[t - 1], uc[t - 1], th, Q)
        if not np.isnan(z[t]):
            Ph = P @ h; S = h @ Ph + R; y = z[t] - (x[0] + x[6]); K = Ph / S
            x = x + K * y
            A = I - np.outer(K, h)
            P = A @ P @ A.T + R * np.outer(K, K)
            P = 0.5 * (P + P.T)
        for i in range(T.NX):
            xs[t, i] = x[i]; pv[t, i] = P[i, i]
        while k < origins.shape[0] and origins[k] == t:
            xf = x.copy(); Pf = P.copy()
            for hh in range(Hmax):
                xf, Pf = T._predict(kind, xf, Pf, basal_dev[t], 0.0, th, Q)
                mu[k, hh] = xf[0] + xf[6]
            k += 1
    return xs, pv, mu


def run(v, zs, ui, uc, bd, origins):
    th, Q, R = T.unpack(np.asarray(v, float))
    x0, P0 = T.init_state(zs)
    xs, pv, mu = trace(0, zs, ui, uc, bd, th, Q, R, x0, P0, origins, H)
    m = mu[:, H - 1]
    bad = ~np.isfinite(m) | (m < 0) | (m > 700)
    return xs, pv, m, bad


def share_by_split(p, bad, origins):
    out = {}
    for split in ("fit", "val", "test"):
        o = D.origins(p, split, 1); o = o[o < origins.max() + 1]
        out[split] = float(bad[np.searchsorted(origins, o)].mean()) if len(o) else float("nan")
    return out


def main(ohio, e13, out, pids):
    out.mkdir(parents=True, exist_ok=True)
    first, daily, swap = [], [], []
    DAY = 288
    for p in D.load_all(ohio):
        if p.pid not in pids:
            continue
        s = json.loads((e13 / "twin" / f"{p.pid}.json").read_text())
        zs, ui, uc, bd = R13.simulate(p, np.array(s["theta_true"]), s["seed"])
        origins = np.flatnonzero(~np.isnan(zs) & (np.arange(len(zs)) < len(zs) - H)).astype(np.int64)
        part = p.df.part.values
        for w, key in (("true", "theta_true"), ("v3", "theta_v3"), ("cont", "theta")):
            xs, pv, m, bad = run(np.array(s[key]), zs, ui, uc, bd, origins)
            sh = share_by_split(p, bad, origins)
            row = dict(pid=p.pid, params=w, n_origins=len(origins), share_bad_fit=sh["fit"], share_bad_val=sh["val"],
                       share_bad_test=sh["test"], max_abs_b=float(np.nanmax(np.abs(xs[:, 6]))), max_abs_X=float(np.nanmax(np.abs(xs[:, 1]))),
                       min_G=float(np.nanmin(xs[:, 0])), max_G=float(np.nanmax(xs[:, 0])),
                       share_G_at_clip=float(np.mean((xs[:, 0] <= 20.5) | (xs[:, 0] >= 599.5))),
                       max_P_b=float(np.nanmax(pv[:, 6])), max_P_X=float(np.nanmax(pv[:, 1])))
            if bad.any():
                i = int(np.flatnonzero(bad)[0]); t = int(origins[i]); x = xs[t]
                row.update(first_bad_step=t, first_bad_day=round(t / DAY, 2), first_bad_part=str(part[t]),
                           m60=float(m[i]), **{f"x_{n}": float(v) for n, v in zip(("G", "X", "I1", "I2", "Q1", "Q2", "b"), x)},
                           mu_minus_b=float(m[i] - x[6]))
            first.append(row)
            for d in range(int(np.ceil(len(zs) / DAY))):
                a, b = d * DAY, min((d + 1) * DAY, len(zs))
                k = (origins >= a) & (origins < b)
                if not k.any():
                    continue
                daily.append(dict(pid=p.pid, params=w, day=d, part=str(part[a]), share_bad=float(bad[k].mean()),
                                  med_m60=float(np.nanmedian(m[k])), max_abs_b=float(np.nanmax(np.abs(xs[a:b, 6]))),
                                  max_abs_X=float(np.nanmax(np.abs(xs[a:b, 1]))), min_G=float(np.nanmin(xs[a:b, 0])),
                                  max_G=float(np.nanmax(xs[a:b, 0])), max_P_b=float(np.nanmax(pv[a:b, 6]))))
            print(p.pid, w, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k.startswith(("share", "max_abs", "first_bad_day"))}, flush=True)
        # one parameter at a time: put the TRUE value into the v3 and the continued fit
        for w, key in (("v3", "theta_v3"), ("cont", "theta")):
            vt, vf = np.array(s["theta_true"]), np.array(s[key])
            for j, n in enumerate(NAMES):
                v = vf.copy(); v[j] = vt[j]
                _, _, _, bad = run(v, zs, ui, uc, bd, origins)
                sh = share_by_split(p, bad, origins)
                swap.append(dict(pid=p.pid, fit=w, truth_put_in=n, fitted_value=float(vf[j]), true_value=float(vt[j]),
                                 share_bad_val=sh["val"], share_bad_test=sh["test"]))
            _, _, _, bad = run(vf, zs, ui, uc, bd, origins)
            sh = share_by_split(p, bad, origins)
            swap.append(dict(pid=p.pid, fit=w, truth_put_in="(none: fitted as is)", share_bad_val=sh["val"], share_bad_test=sh["test"]))
    pd.DataFrame(first).to_csv(out / "13b_first_bad.csv", index=False)
    pd.DataFrame(daily).to_csv(out / "13b_daily.csv", index=False)
    sw = pd.DataFrame(swap); sw.to_csv(out / "13b_param_swap.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(sw.round(3).to_string(index=False)); print("DIAG DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ohio"); ap.add_argument("e13"); ap.add_argument("out"); ap.add_argument("--pids", default="584,588,559")
    A = ap.parse_args()
    main(A.ohio, Path(A.e13), Path(A.out), set(A.pids.split(",")))
