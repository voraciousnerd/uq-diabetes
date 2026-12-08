"""E10 difficult conditions: damaged TEST inputs, no retraining or refitting (D54, D55). Targets are never changed.
Usage: python run_e10.py <data_dir> <runs_root> <out_dir>
  -> 10_per_patient.csv, 10_summary.csv, 10_primary_tests.csv, 10_reproduction.csv (aggregates only)"""
import sys, json, copy
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.dl as M, uqgluc.twin as T, uqgluc.evaluate as E

DATA, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
L, H, HMAX, HZ = 12, len(D.HORIZONS), max(D.HORIZONS), list(D.HORIZONS)
CONDS = [("clean", None, (0,)), ("meals50", 0.5, (0, 1, 2)), ("meals100", 1.0, (0,)), ("noise5", 5.0, (0, 1, 2)),
         ("noise10", 10.0, (0, 1, 2)), ("bias-20", -20.0, (0,)), ("bias+20", 20.0, (0,)), ("drift20", 20.0, (0,))]
log = lambda *a: print(*a, flush=True)

P = {p.pid: p for p in D.load_all(DATA)}
E01 = ROOT / "E01_baseline"; idx = np.load(E01 / "dl" / "index.npz", allow_pickle=True)
SEL = {q: np.flatnonzero(idx["test_pid"] == q)[np.argsort(idx["test_origin"][idx["test_pid"] == q])] for q in P}
ORG = {q: idx["test_origin"][SEL[q]].astype(np.int64) for q in P}
sc = M.Scaler().fit(np.concatenate([M.features(P[q])[P[q].df.part.values == "fit"] for q in sorted(P)])); sd_g = float(sc.s[0])
W = ROOT / "E03_sensitivity" / "dl" / "weights"
C = M.features(P[sorted(P)[0]]).shape[1]


def load(m, key):
    m.load_state_dict(torch.load(W / f"{key}.pt", map_location=M.DEV)); return m.to(M.DEV).eval()


LSTMS = [load(M.LSTMNet(C, H), f"lstm_s{s}") for s in range(5)]
TFM = load(M.TransformerMDN(C, H, K=3, L=L), "tfm_K3_s300")
# persistence variance from the validation residuals (D34)
last_v = np.array([P[q].df.cgm.values[int(o)] for q, o in zip(idx["val_pid"], idx["val_origin"])])
VAR_P = ((idx["val_y"] - last_v[:, None]) ** 2).mean(0)


def damage(p, cond, level, seed):
    """A copy of the patient whose TEST samples carry the damaged inputs."""
    q = copy.copy(p); d = p.df.copy(); test = np.flatnonzero(d.part.values == "test")
    rng = np.random.default_rng([seed, int(p.pid)])
    if cond.startswith("meals"):
        meals = test[d.carbs.values[test] > 0]
        drop = rng.choice(meals, int(round(level * len(meals))), replace=False)
        d.iloc[drop, d.columns.get_loc("carbs")] = 0.0
    elif cond != "clean":
        g = d.cgm.values.astype(float).copy(); n = len(test)
        if cond.startswith("noise"):
            v = rng.standard_normal(n); e = np.empty(n); e[0] = level * v[0]
            for i in range(1, n):
                e[i] = 0.7 * e[i - 1] + np.sqrt(1 - 0.7 ** 2) * level * v[i]
        elif cond.startswith("bias"):
            e = np.full(n, level)
        else:                                                       # drift: 0 -> level over each day
            e = level * (d.index.hour.values[test] * 60 + d.index.minute.values[test]) / 1440
        g[test] = np.clip(g[test] + e, 40, 400)                     # NaN stays NaN
        d["cgm"] = g; d["cgm_in"] = D.interp_short_gaps(g)
    q.df = d
    return q


def forecasts(p, q):
    """p = original patient (ids), q = damaged copy (inputs). Returns {model: (w, mu, sd)} at the E01 test origins."""
    o = ORG[p.pid]; d = q.df
    X = M.windows(sc(M.features(q)), d.cgm.values, o, L)[0].astype(np.float32); last = d.cgm.values[o]
    assert np.isfinite(X).all() and np.isfinite(last).all()
    out = {}
    parts = [M.predict(m, X) for m in LSTMS]
    out["LSTM-Gauss"] = M.to_mgdl(parts[0], last, sd_g)
    ens = tuple(np.concatenate([x[j] / (len(parts) if j == 0 else 1) for x in parts], -1) for j in range(3))
    out["DeepEnsemble"] = M.to_mgdl(ens, last, sd_g)
    out["Transformer-MDN"] = M.to_mgdl(M.predict(TFM, X), last, sd_g)
    out["Persistence"] = (np.ones((len(o), H, 1)), np.repeat(last[:, None, None], H, 1), np.broadcast_to(np.sqrt(VAR_P)[None, :, None], (len(o), H, 1)))
    j = json.load(open(E01 / "twin" / f"{p.pid}.json")); th, Q, R = T.unpack(np.array(j["EKF"]["theta"])); u_ref = j["u_ref"]
    z = d.cgm.values.astype(float); x0, P0 = T.init_state(z)
    _, mu, var, _ = T.run_filter(0, z, d.insulin.values - u_ref * D.DT / 60.0, d.carbs.values.astype(float),
                                 (d.basal_rate.values - u_ref) * D.DT / 60.0, th, Q, R, x0, P0, o, HMAX, False, False)
    cols = [h - 1 for h in HZ]
    out["EKF"] = (np.ones((len(o), H, 1)), mu[:, cols, None], np.sqrt(var[:, cols, None]))
    return out


rows, pooled = [], {}
for cond, level, seeds in CONDS:
    for seed in seeds:
        for q in sorted(P):
            f = forecasts(P[q], damage(P[q], cond, level, seed)); y = idx["test_y"][SEL[q]]
            for n, (w, mu, sd) in f.items():
                for k, h in enumerate(HZ):
                    ps = E.per_sample(y[:, k], w[:, k].astype(float), mu[:, k].astype(float), sd[:, k].astype(float))
                    a = E.aggregate(ps)
                    rows.append(dict(condition=cond, seed=seed, pid=q, model=n, horizon_min=h * D.DT, n=a["n"],
                                     CRPS=a["CRPS"], RMSE=a["RMSE"], PICP95=a["PICP95"], MPIW95=a["MPIW95"]))
                    if cond == "clean":
                        pooled.setdefault((n, h * D.DT), []).append((ps["crps"], (ps["m"] - y[:, k]) ** 2))
        log("done", cond, "seed", seed)
    if cond == "clean":                                              # D54: do the saved weights reproduce E01?
        ref = pd.read_csv(E01 / "06_metrics_overall.csv"); ref = ref[ref.variant == "native"]
        rep = []
        for (n, hm), v in sorted(pooled.items()):
            crps = np.concatenate([a for a, _ in v]).mean(); rmse = np.sqrt(np.concatenate([b for _, b in v]).mean())
            r = ref[(ref.base == n) & (ref.horizon_min == hm)].iloc[0]
            rep.append(dict(model=n, horizon_min=hm, CRPS=crps, CRPS_E01=r.CRPS, RMSE=rmse, RMSE_E01=r.RMSE))
        rep = pd.DataFrame(rep); rep.to_csv(OUT / "10_reproduction.csv", index=False)
        log(rep.round(3).to_string(index=False))
        worst = max((rep.CRPS - rep.CRPS_E01).abs().max(), (rep.RMSE - rep.RMSE_E01).abs().max())
        log("largest difference from E01:", round(float(worst), 4))
        if worst > 0.15:                                             # D54 (update 2): approved to continue, own clean baseline
            log("NOTE: above the 0.15 limit; each model is compared with its own clean results (D54 update 2)")

res = pd.DataFrame(rows).groupby(["condition", "pid", "model", "horizon_min"])[["CRPS", "RMSE", "PICP95", "MPIW95"]].mean().reset_index()
base = res[res.condition == "clean"].set_index(["pid", "model", "horizon_min"])
for m in ("CRPS", "RMSE"):
    res[f"rel_{m}"] = res[m].values / base.loc[list(zip(res.pid, res.model, res.horizon_min)), m].values - 1
res.to_csv(OUT / "10_per_patient.csv", index=False)

B = np.random.default_rng(0).integers(0, 12, (2000, 12)); summ = []
for key, g in res.groupby(["condition", "model", "horizon_min"]):
    g = g.sort_values("pid"); r = dict(zip(["condition", "model", "horizon_min"], key))
    for m in ("CRPS", "RMSE", "PICP95", "MPIW95", "rel_CRPS", "rel_RMSE"):
        v = g[m].values; bs = v[B].mean(1)
        r.update({m: v.mean(), m + "_lo": np.percentile(bs, 2.5), m + "_hi": np.percentile(bs, 97.5)})
    summ.append(r)
summ = pd.DataFrame(summ); summ.to_csv(OUT / "10_summary.csv", index=False)

tests = []
for cond in ("meals100", "noise10", "bias-20"):
    for hm in (30, 60):
        get = lambda n: res[(res.condition == cond) & (res.model == n) & (res.horizon_min == hm)].set_index("pid").rel_CRPS.sort_index()
        a, b = get("EKF"), get("DeepEnsemble")
        tests.append(dict(condition=cond, horizon_min=hm, rel_change_EKF=a.mean(), rel_change_ensemble=b.mean(),
                          median_diff=float(np.median(a - b)), ekf_degrades_less_in=int((a < b).sum()), p=E.paired_wilcoxon(a, b)))
t = pd.DataFrame(tests); order = np.argsort(t.p.values); adj = np.empty(len(t)); run = 0.0
for i, j in enumerate(order):
    run = max(run, (len(t) - i) * t.p.values[j]); adj[j] = min(run, 1.0)
t["p_holm"] = adj; t.to_csv(OUT / "10_primary_tests.csv", index=False)
log(t.round(4).to_string(index=False))
for hm in (30, 60):
    g = summ[summ.horizon_min == hm]
    for m in ("rel_CRPS", "CRPS", "PICP95"):
        log(f"--- {m} {hm} min"); log(g.pivot(index="model", columns="condition", values=m).round(3).to_string())
log("DONE")

