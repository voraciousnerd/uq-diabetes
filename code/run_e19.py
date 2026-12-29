"""E19: the hybrid arm — a network given the twin's forecast. Definition: runs/E19_hybrid/DEFINITION.md (D69).

The residual hybrid changes exactly one thing in the E01 pipeline: the network predicts the twin's error instead of the
change from the last CGM value. E01 trains on (y - last_cgm)/sd_g and reconstructs with `last` as the offset; here the
offset is the twin's own forecast at that origin and horizon. Features, windows, splits, origins, horizons, architecture,
seeds and early stopping are unchanged, and the E01 scaler and history length are loaded rather than refitted.

Stages
  train     fit the 5 Gaussian LSTM seeds on the residual target, save mixtures and weights
  eval      per-patient CRPS/RMSE/PICP95 against the E01 networks and the twin (accuracy pass mark)
  response  E16 Part 1 direction audit on the hybrid (consistency pass mark)

Usage: python run_e19.py <stage> <data_dir> <runs_root> <out_dir> [--seeds 5] [--base theta|theta0]

Per-sample predictions (`pred/*.npz`) and weights (`weights/*.pt`) are patient data under the OhioT1DM agreement: they
stay in the runtime or on Drive and are git-ignored. Only the aggregated CSVs leave.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.dl as M, uqgluc.twin as T, uqgluc.evaluate as E

HMAX = max(D.HORIZONS); NH = len(D.HORIZONS)
L_REQ = 36                              # origins need a complete 3-h window, as E01
MEAL_WIN = int(round(30 / D.DT))        # E16 Part 1 carbohydrate exclusion window
LAG = 1                                 # forecast origin one step after the bolus (E16 primary)
DOSE_LO, DOSE_HI = 0.5, 1.5
WRONG_MARGIN = 2.5                      # mg/dL rise from 0.5x to 1.5x that counts as a wrong response (E16)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


class Shim:
    """Minimal stand-in for a patient: M.features and twin_inputs read only .df."""
    def __init__(self, df, pid):
        self.df, self.pid = df, pid


def twin_inputs(p):
    """Exactly fit_twins.inputs / run_e12.inputs: insulin and basal are taken relative to the median fit-split basal."""
    d = p.df
    u_ref = float(np.median(d.basal_rate[d.part == "fit"]))
    return (d.cgm.values.astype(float), d.insulin.values - u_ref * D.DT / 60.0, d.carbs.values.astype(float),
            (d.basal_rate.values - u_ref) * D.DT / 60.0)


def twin_run(p, theta):
    """Twin v3 (EKF) forecast over the whole record. Returns the origin index and mu, var of shape (n_origins, HMAX)."""
    z, ui, uc, bd = twin_inputs(p)
    th, Q, R = T.unpack(np.array(theta, float)); x0, P0 = T.init_state(z)
    all_o = np.flatnonzero(~np.isnan(z) & (np.arange(len(z)) < len(z) - HMAX)).astype(np.int64)
    _, mu, var, _ = T.run_filter(0, z, ui, uc, bd, th, Q, R, x0, P0, all_o, HMAX, False, False)
    return all_o, mu, var


def at_origins(all_o, mu, o):
    """The twin forecast at the requested origins, one column per horizon, shape (len(o), NH)."""
    pos = np.searchsorted(all_o, o)
    assert np.all(all_o[pos] == o), "origin missing from the twin run"
    return np.stack([mu[pos, h - 1] for h in D.HORIZONS], 1)


def load_scaler(e01):
    """The E01 scaler, loaded not refitted, so features and sd_g are identical to E01."""
    j = json.loads((e01 / "dl" / "scaler.json").read_text())
    sc = M.Scaler(); sc.m = np.array(j["feat_mean"], np.float32); sc.s = np.array(j["feat_sd"], np.float32)
    return sc, float(j["sd_g"])


def setup(A):
    P = D.load_all(A.data)
    e01 = Path(A.runs) / "E01_baseline"
    sc, sd_g = load_scaler(e01)
    L = int(json.loads((e01 / "dl" / "L_selection.json").read_text())["selected"])
    theta = {}
    for p in P:
        s = json.loads((Path(A.runs) / "E12_twin_convergence" / "twin" / f"{p.pid}.json").read_text())
        theta[p.pid] = s[A.base]
    return P, e01, sc, sd_g, L, theta


def build(P, sc, sd_g, L, theta, part, cache):
    """E01's build() with the twin forecast as the offset instead of the last CGM value."""
    X, base, Y, pid, org = [], [], [], [], []
    for p in P:
        o = D.origins(p, part, L_REQ)
        o = o[o < len(p.df) - HMAX]
        if p.pid not in cache:
            cache[p.pid] = twin_run(p, theta[p.pid])
        all_o, mu, _ = cache[p.pid]
        x, _, y = M.windows(sc(M.features(p)), p.df.cgm.values, o, L)
        X.append(x); base.append(at_origins(all_o, mu, o)); Y.append(y)
        pid += [p.pid] * len(o); org.append(o)
    X = np.concatenate(X).astype(np.float32); base = np.concatenate(base); Y = np.concatenate(Y)
    return X, base, Y, ((Y - base) / sd_g).astype(np.float32), np.array(pid), np.concatenate(org)


def to_mgdl(mix, base, sd_g):
    """As M.to_mgdl, but the offset is per horizon: base is (n, NH), mu is (n, NH, K)."""
    w, mu, sd = mix
    return w, base[:, :, None] + sd_g * mu, sd_g * sd


# ----------------------------------------------------------------------------- stages
def stage_train(A, P, sc, sd_g, L, theta, OUT):
    cache = {}
    Xtr, _, _, Ytr, _, _ = build(P, sc, sd_g, L, theta, "fit", cache)
    parts = {s: build(P, sc, sd_g, L, theta, s, cache) for s in ("val", "test")}
    Xva, Yva = parts["val"][0], parts["val"][3]
    log(f"windows: fit {Xtr.shape}, val {Xva.shape}, test {parts['test'][0].shape}; L={L}, sd_g={sd_g:.3f}")
    (OUT / "weights").mkdir(parents=True, exist_ok=True); (OUT / "pred").mkdir(parents=True, exist_ok=True)

    members, infos = [], []
    for s in range(A.seeds):
        w = OUT / "weights" / f"lstm_seed{s}.pt"
        m = M.LSTMNet(Xtr.shape[-1], NH)
        if w.exists():
            m.load_state_dict(torch.load(w, map_location="cpu")); m = m.to(M.DEV)
            info = json.loads((OUT / "weights" / f"lstm_seed{s}.json").read_text()); log(f"seed {s}: loaded")
        else:
            m, info = M.train(m, Xtr, Ytr, Xva, Yva, seed=s)
            torch.save(m.state_dict(), w); (OUT / "weights" / f"lstm_seed{s}.json").write_text(json.dumps(info, default=float))
            log(f"seed {s}: val NLL {info['best_val_nll']:.4f} ({info['epochs']} ep, {info['train_s']:.0f}s)")
        members.append(m); infos.append(info)

    for split in ("val", "test"):
        Xs, base, Ymg, _, pid, org = parts[split]
        single = to_mgdl(M.predict(members[0], Xs), base, sd_g)
        comb = tuple(np.concatenate([M.predict(m, Xs)[j] / (len(members) if j == 0 else 1) for m in members], -1)
                     for j in range(3))
        ens = to_mgdl(comb, base, sd_g)
        for name, mix in (("Hybrid-LSTM", single), ("Hybrid-Ensemble", ens)):
            np.savez_compressed(OUT / "pred" / f"{name}_{split}.npz", w=mix[0].astype(np.float32),
                                mu=mix[1].astype(np.float32), sd=mix[2].astype(np.float32),
                                pid=pid, origin=org, y=Ymg, base=base)
    json.dump(dict(seeds=A.seeds, base=A.base, L=L, sd_g=sd_g,
                   best_val_nll=[i["best_val_nll"] for i in infos], train_s=sum(i["train_s"] for i in infos)),
              open(OUT / "19_train.json", "w"), indent=1, default=float)
    log("TRAIN DONE")


def stage_eval(A, OUT, runs):
    rows = []
    for split in ("val", "test"):
        for name in ("Hybrid-LSTM", "Hybrid-Ensemble"):
            f = np.load(OUT / "pred" / f"{name}_{split}.npz", allow_pickle=True)
            pid, y, w, mu, sd = f["pid"].astype(str), f["y"], f["w"], f["mu"], f["sd"]
            for q in sorted(set(pid)):
                m = pid == q
                for j, h in enumerate(D.HORIZONS):
                    a = E.aggregate(E.per_sample(y[m][:, j], w[m][:, j], mu[m][:, j], sd[m][:, j]))
                    rows.append(dict(pid=q, split=split, model=name, horizon_min=h * D.DT, n=int(m.sum()),
                                     CRPS=a["CRPS"], RMSE=a["RMSE"], PICP95=a["PICP95"]))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "19_per_patient.csv", index=False)

    base = pd.read_csv(runs / "E12_twin_convergence" / "12_per_patient.csv", dtype={"pid": str})
    keep = base[base.model.isin(["EKF-new", "LSTM-Gauss", "DeepEnsemble"])][res.columns.intersection(base.columns).tolist()]
    allm = pd.concat([keep, res], ignore_index=True)
    med = allm.groupby(["split", "horizon_min", "model"])[["CRPS", "RMSE", "PICP95"]].median().reset_index()
    med.to_csv(OUT / "19_summary_median.csv", index=False)
    pd.set_option("display.width", 250)
    print(med.round(3).to_string(index=False))

    print("\nAccuracy pass mark (D69, from E16 Part 2): mean per-patient RMSE no more than 1 % worse than the plain network.")
    for hyb, plain in (("Hybrid-LSTM", "LSTM-Gauss"), ("Hybrid-Ensemble", "DeepEnsemble")):
        for hm in sorted(allm.horizon_min.unique()):
            g = allm[(allm.split == "val") & (allm.horizon_min == hm)].pivot(index="pid", columns="model", values="RMSE")
            if hyb not in g or plain not in g:
                continue
            g = g.dropna(subset=[hyb, plain])
            rel = 100 * (g[hyb].mean() - g[plain].mean()) / g[plain].mean()
            print(f"  val {int(hm)} min  {hyb} vs {plain}: RMSE {g[hyb].mean():.2f} vs {g[plain].mean():.2f} "
                  f"({rel:+.2f} %) -> {'PASS' if rel <= 1.0 else 'FAIL'}  [{len(g)} patients]")
    print("EVAL DONE")


def moments(p):
    """Test-split correction boluses of at least 1 U with a valid origin one step later (E16 Part 1)."""
    d = p.df
    u = d.insulin.values.astype(float); c = np.nan_to_num(d.carbs.values.astype(float))
    ok = set(int(v) for v in D.origins(p, "test", L_REQ))
    out = []
    for t in np.flatnonzero(u >= 1.0):
        o = int(t) + LAG
        if o not in ok or o >= len(d) - HMAX:
            continue
        lo, hi = max(0, int(t) - MEAL_WIN), min(len(d), int(t) + MEAL_WIN + 1)
        if c[lo:hi].sum() > 0:
            continue
        out.append((int(t), o, float(u[t])))
    return out


def stage_response(A, P, sc, sd_g, L, theta, OUT):
    """E16 Part 1 on the hybrid: scale one correction bolus to 0.5x and 1.5x and compare the reconstructed forecasts.
    Both halves of the hybrid move: the twin base is re-filtered and the network's own insulin features are rebuilt."""
    members = []
    for s in range(A.seeds):
        m = M.LSTMNet(len(sc.m), NH)
        m.load_state_dict(torch.load(OUT / "weights" / f"lstm_seed{s}.pt", map_location="cpu"))
        members.append(m.to(M.DEV))

    rows = []
    for p in P:
        mom = moments(p)
        if not mom:
            continue
        idx = np.array([t for t, _, _ in mom]); o = np.array([oo for _, oo, _ in mom], dtype=np.int64)
        dose = np.array([dd for _, _, dd in mom])
        got = {}
        for tag, s in (("lo", DOSE_LO), ("hi", DOSE_HI)):
            d = p.df.copy(); u = d.insulin.values.astype(float).copy(); u[idx] *= s; d["insulin"] = u
            q = Shim(d, p.pid)
            all_o, mu, _ = twin_run(q, theta[p.pid])
            bse = at_origins(all_o, mu, o)
            X, _, _ = M.windows(sc(M.features(q)), d.cgm.values, o, L)
            X = X.astype(np.float32)
            single = to_mgdl(M.predict(members[0], X), bse, sd_g)
            comb = tuple(np.concatenate([M.predict(m, X)[j] / (len(members) if j == 0 else 1) for m in members], -1)
                         for j in range(3))
            got[tag] = dict(twin=bse,
                            single=(single[0] * single[1]).sum(-1),
                            ens=(lambda e: (e[0] * e[1]).sum(-1))(to_mgdl(comb, bse, sd_g)))
        for key, label in (("twin", "EKF-new"), ("single", "Hybrid-LSTM"), ("ens", "Hybrid-Ensemble")):
            rise = got["hi"][key] - got["lo"][key]
            for j, h in enumerate(D.HORIZONS):
                rows.append(dict(pid=p.pid, model=label, horizon_min=h * D.DT, n=len(mom),
                                 share_wrong=float((rise[:, j] > WRONG_MARGIN).mean()),
                                 per_unit=float(np.median(rise[:, j] / ((DOSE_HI - DOSE_LO) * dose)))))
        log(f"{p.pid}: {len(mom)} moments")

    per = pd.DataFrame(rows); per.to_csv(OUT / "19_response_per_patient.csv", index=False)
    med = per.groupby(["model", "horizon_min"]).agg(n_patients=("pid", "nunique"), moments=("n", "sum"),
                                                    share_wrong=("share_wrong", "mean"),
                                                    per_unit=("per_unit", "median")).reset_index()
    med.to_csv(OUT / "19_response_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(med.round(3).to_string(index=False))
    print("\nConsistency pass mark (D69, from E16): wrong-direction share at most 5 % at both horizons.")
    for name in med.model.unique():
        g = med[med.model == name]
        ok = bool((g.share_wrong <= 0.05).all())
        print(f"  {name}: {'PASS' if ok else 'FAIL'} — " +
              "; ".join(f"{int(r.horizon_min)} min {100 * r.share_wrong:.1f} % wrong, {r.per_unit:.2f} mg/dL per unit"
                        for r in g.itertuples()))
    print("RESPONSE DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "eval", "response"))
    ap.add_argument("data"); ap.add_argument("runs"); ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--base", default="theta", choices=("theta", "theta0"))   # theta = E12 continued ("EKF-new")
    A = ap.parse_args()
    OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
    if A.stage == "eval":
        stage_eval(A, OUT, Path(A.runs))
    else:
        P, _, sc, sd_g, L, theta = setup(A)
        run = stage_train if A.stage == "train" else stage_response
        run(A, P, sc, sd_g, L, theta, OUT)
