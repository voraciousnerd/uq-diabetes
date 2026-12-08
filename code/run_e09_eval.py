"""E09 evaluation (D52): per-patient metrics for whatever predictions exist; summary and primary tests when all 12 are there.
Usage: python run_e09_eval.py <data_dir> <E01_run_dir> <out_dir>
  -> 09_per_patient.csv, 09_summary.csv, 09_primary_tests.csv (aggregates only)"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.evaluate as E

DATA, RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
P = {p.pid: p for p in D.load_all(DATA)}
idx = np.load(RUN / "dl" / "index.npz", allow_pickle=True)
HZ = list(D.HORIZONS); KEEP = ("RMSE", "CRPS", "PICP95", "MPIW95", "CalErr_MAE", "NLL")
SEL = {q: np.flatnonzero(idx["test_pid"] == q)[np.argsort(idx["test_origin"][idx["test_pid"] == q])] for q in P}
VSE = {q: ((idx["val_y"][idx["val_pid"] == q] - P[q].df.cgm.values[idx["val_origin"][idx["val_pid"] == q].astype(int)][:, None]) ** 2) for q in P}


def score(q, arm, k, w, mu, sd):
    y = idx["test_y"][SEL[q]]
    out = []
    for j, h in enumerate(HZ):
        a = E.aggregate(E.per_sample(y[:, j], w[:, j], mu[:, j], sd[:, j]))
        out.append(dict(pid=q, arm=arm, k=k, horizon_min=h * D.DT, n=a["n"], **{m: a[m] for m in KEEP}))
    return out


rows = []
files = sorted((OUT / "pred").glob("*.npz"))
for f in files:
    q, arm, k = re.match(r"(\d+)_(.+)_k(\w+)$", f.stem).groups()
    z = np.load(f)
    assert np.array_equal(z["origin"], idx["test_origin"][SEL[q]]), f"origins differ: {f.name}"
    rows += score(q, arm, k, z["w"].astype(float), z["mu"].astype(float), z["sd"].astype(float))
for q in sorted({r["pid"] for r in rows}):                              # persistence reference (variance from the other 11)
    var = np.concatenate([VSE[r] for r in P if r != q]).mean(0)
    last = P[q].df.cgm.values[idx["test_origin"][SEL[q]].astype(int)]
    n = len(last)
    rows += score(q, "Persistence", "0", np.ones((n, len(HZ), 1)), np.repeat(last[:, None, None], len(HZ), 1),
                  np.broadcast_to(np.sqrt(var)[None, :, None], (n, len(HZ), 1)))
res = pd.DataFrame(rows); res.to_csv(OUT / "09_per_patient.csv", index=False)

full = res.groupby(["arm", "k", "horizon_min"]).pid.nunique()
if (full == 12).all():
    B = np.random.default_rng(0).integers(0, 12, (2000, 12))
    summ = []
    for key, g in res.groupby(["arm", "k", "horizon_min"]):
        g = g.sort_values("pid"); r = dict(zip(["arm", "k", "horizon_min"], key))
        for m in KEEP:
            v = g[m].values; bs = v[B].mean(1)
            r.update({m: v.mean(), m + "_lo": np.percentile(bs, 2.5), m + "_hi": np.percentile(bs, 97.5)})
        summ.append(r)
    pd.DataFrame(summ).to_csv(OUT / "09_summary.csv", index=False)
    tests = []
    for k, ref in (("0", "LSTM-pop"), ("3", "LSTM-ft")):
        for hm in (30, 60):
            get = lambda arm: res[(res.arm == arm) & (res.k == k) & (res.horizon_min == hm)].set_index("pid").CRPS.sort_index()
            a, b = get("EKF"), get(ref)
            tests.append(dict(k=k, horizon_min=hm, comparison=f"EKF vs {ref}", CRPS_EKF=a.mean(), CRPS_DL=b.mean(),
                              median_diff=float(np.median(a - b)), ekf_better_in=int((a < b).sum()), p=E.paired_wilcoxon(a, b)))
    t = pd.DataFrame(tests)
    order = np.argsort(t.p.values); adj = np.empty(len(t)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(t) - i) * t.p.values[j]); adj[j] = min(run, 1.0)
    t["p_holm"] = adj; t.to_csv(OUT / "09_primary_tests.csv", index=False)
    print(t.round(4).to_string(index=False))
else:
    print("not all 12 patients yet; per-patient table only")
    print(res[res.horizon_min == 60].pivot_table(index="arm", columns="k", values="CRPS").round(2).to_string())
    print(res[res.horizon_min == 30].pivot_table(index="arm", columns="k", values="CRPS").round(2).to_string())
print("DONE")

