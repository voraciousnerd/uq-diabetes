"""E18b: how much of the insulin response survives fitting? Definition: runs/E18b_response_size/DEFINITION.md (D68).

No fitting. The saved E18 parameters are re-used and the EKF is re-run with one bolus scaled to 0.5x and to 1.5x; the
measure is the forecast change per unit of insulin at 30 and 60 min. Each arm is also run at its published population
values (`start_vector`, the vector the fit starts from) as the reference for the pass mark.

Usage: python run_e18_response.py <ohio_dir> <e18_out_root> <out_dir> [--arms MVP,H04,RBG] [--pids 584,588,570,559]
Only aggregated numbers are written (per-patient medians and the summary); per-moment forecasts stay in memory, as
OhioT1DM per-sample predictions may not leave the runtime.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.twin2 as W2, uqgluc.twin3 as W3

HMAX = max(D.HORIZONS)
ARMS = {"MVP": (W2, 1, "MVP_v2"), "H04": (W2, 0, "H04_v2"), "RBG": (W3, 0, "RBG")}
MEAL_WIN = int(round(30 / D.DT))        # carbohydrate exclusion window, 30 min either side of the bolus
LAG = 1                                 # forecast origin in 5-min steps after the bolus: 1 = E16 primary, 7 = E16 secondary (35 min)
SEP_BINS = int(round(360 / D.DT))       # 6 h: boluses scaled in the same filter run are at least this far apart
MIN_MOMENTS = 10                        # a patient with fewer moments is reported but left out of the medians
DOSE_LO, DOSE_HI = 0.5, 1.5


def series(p):
    d = p.df
    return (d.cgm.values.astype(float), d.insulin.values.astype(float),
            d.carbs.values.astype(float), d.basal_rate.values * D.DT / 60.0)


def inputs(arm, p, u_raw, fut):
    """The insulin series as each arm's fitting script builds it. RBG delays insulin by 8 min and needs W.IPB (run_e18_twins.py)."""
    if arm != "RBG":
        return u_raw
    ui = np.zeros_like(u_raw); ui[1:] += 0.4 * u_raw[:-1]; ui[2:] += 0.6 * u_raw[:-2]
    n = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
    W3.IPB[0] = W3.ipb_from_basal(fut[:n])
    return ui


def moments(p):
    """Test-split correction boluses of at least 1 U with a valid forecast origin 5 min later (E16 Part 1)."""
    z, u, uc, _ = series(p)
    c = np.nan_to_num(uc)
    ok = set(int(v) for v in D.origins(p, "test", 1))
    out = []
    for t in np.flatnonzero(u >= 1.0):
        o = int(t) + LAG
        if o not in ok or o >= len(z) - HMAX:
            continue
        lo, hi = max(0, int(t) - MEAL_WIN), min(len(z), int(t) + MEAL_WIN + 1)
        if c[lo:hi].sum() > 0:                                  # meal bolus, not a correction
            continue
        out.append((int(t), o, float(u[t])))
    return out


def batches(mom):
    """Group moments so that boluses scaled in one filter run are at least SEP_BINS apart; then each moment's forecast
    sees only its own bolus changed, insulin action being shorter than that gap."""
    out = []
    for t, o, dose in mom:
        for b in out:
            if t - b[-1][0] >= SEP_BINS:
                b.append((t, o, dose)); break
        else:
            out.append([(t, o, dose)])
    return out


def run(arm, p, theta, mom):
    """Forecast change per unit of insulin at every horizon, for each moment of one patient."""
    mod, model, _ = ARMS[arm]
    z, u_raw, uc, fut = series(p)
    ui0 = inputs(arm, p, u_raw, fut)
    th, Q, R = mod.unpack(model, np.array(theta, float))
    x0, P0 = mod.init_state(model, z, ui0)                      # from the unchanged series, so both doses start alike
    rows = []
    for b in batches(mom):
        idx = np.array([t for t, _, _ in b]); o = np.array([oo for _, oo, _ in b], dtype=np.int64)
        got = {}
        for tag, s in (("lo", DOSE_LO), ("hi", DOSE_HI)):
            u = u_raw.copy(); u[idx] *= s
            ui = inputs(arm, p, u, fut)
            _, mu, _ = mod.run_filter2(model, z, ui, uc, fut, th, Q, R, x0, P0, o, HMAX, False)
            got[tag] = mu
        for j, (t, oo, dose) in enumerate(b):
            for h in D.HORIZONS:
                d = (got["hi"][j, h - 1] - got["lo"][j, h - 1]) / ((DOSE_HI - DOSE_LO) * dose)
                rows.append(dict(pid=p.pid, t=t, horizon_min=h * D.DT, per_unit=float(d)))
    return pd.DataFrame(rows)


def main(A):
    P = D.load_all(A.ohio)
    assert len(P) == 12
    if A.pids:
        P = [p for p in P if p.pid in set(A.pids.split(","))]
    root, OUT = Path(A.root), Path(A.out); OUT.mkdir(parents=True, exist_ok=True)

    counts = [dict(pid=p.pid, moments=len(moments(p)), batches=len(batches(moments(p)))) for p in P]
    cnt = pd.DataFrame(counts)
    print(f"Moments per patient (test correction boluses >= 1 U, origin {LAG * D.DT} min after):")
    print(cnt.to_string(index=False), flush=True)
    keep = set(cnt[cnt.moments >= MIN_MOMENTS].pid)
    if len(keep) < len(P):
        print(f"Excluded from the medians (< {MIN_MOMENTS} moments): {sorted(set(cnt.pid) - keep)}", flush=True)

    rows = []
    for arm in A.arms.split(","):
        mod, model, sub = ARMS[arm]
        for p in P:
            mom = moments(p)
            if not mom:
                continue
            z, u_raw, _, fut = series(p)
            ui0 = inputs(arm, p, u_raw, fut)
            fitted = json.loads((root / sub / "twin" / f"{p.pid}.json").read_text())
            assert fitted["done"], f"{arm} {p.pid} not finished"
            # the vector the fit started from: start_vector is called on the fit part, as in the fitting scripts
            nfit = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
            published = mod.start_vector(model, z[:nfit], ui0[:nfit])
            for src, theta in (("fitted", fitted["theta"]), ("published", published)):
                r = run(arm, p, theta, mom)
                for h, g in r.groupby("horizon_min"):
                    rows.append(dict(arm=arm, source=src, pid=p.pid, horizon_min=int(h), n=len(g),
                                     per_unit=float(g.per_unit.median()),
                                     q25=float(g.per_unit.quantile(0.25)), q75=float(g.per_unit.quantile(0.75)),
                                     share_wrong=float((g.per_unit > 0).mean())))
            print(f"{arm} {p.pid} done", flush=True)

    per = pd.DataFrame(rows)
    cnt.to_csv(OUT / "18b_moments.csv", index=False)
    per.to_csv(OUT / "18b_per_patient.csv", index=False)
    med = (per[per.pid.isin(keep)].groupby(["arm", "source", "horizon_min"])
           .agg(n_patients=("pid", "nunique"), per_unit=("per_unit", "median"), share_wrong=("share_wrong", "mean"))
           .reset_index())
    med.to_csv(OUT / "18b_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nPer patient (median mg/dL per unit of insulin; negative = glucose falls):")
    print(per.round(3).to_string(index=False))
    print("\nMedian over patients:")
    print(med.round(3).to_string(index=False))

    print("\nPass mark (D68): fitted response at least 50 % of the published-value response, both horizons.")
    for arm in A.arms.split(","):
        g = med[med.arm == arm]
        if g.empty:
            continue
        ok, parts = True, []
        for h in sorted(g.horizon_min.unique()):
            f = float(g[(g.source == "fitted") & (g.horizon_min == h)].per_unit.iloc[0])
            b = float(g[(g.source == "published") & (g.horizon_min == h)].per_unit.iloc[0])
            frac = f / b if b < 0 else float("nan")
            ok &= bool(b < 0 and frac >= 0.5)
            parts.append(f"{h} min: fitted {f:.2f}, published {b:.2f}, kept {100 * frac:.0f} %")
        print(f"  {arm}: {'KEEPS' if ok else 'LOSES'} its insulin response — " + "; ".join(parts))
    print("RESPONSE DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ohio"); ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--arms", default="MVP,H04,RBG"); ap.add_argument("--pids", default=None)
    ap.add_argument("--lag", type=int, default=LAG)
    ap.add_argument("--fix_r", type=float, default=None,
                    help="E21 (D73): hold the RBG CGM noise variance at this value, (mg/dL)^2")
    A = ap.parse_args(); LAG = A.lag          # rebinding the module global, which moments() reads
    if A.fix_r is not None:
        W3.R_FIX[0] = A.fix_r
        print(f"E21: RBG CGM noise variance held at R = {A.fix_r:g} (mg/dL)^2", flush=True)
    print(f"forecast origin: {LAG} step(s) = {LAG * D.DT} min after the bolus", flush=True)
    main(A)
