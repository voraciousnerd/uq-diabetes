"""E11 external test on AZT1D (D56, D57). Reuses the E09 twin and fine-tuning code. Resumable.
Usage: python run_e11.py <audit|twin|dl|eval> <azt1d_root> <ohio_dir> <runs_root> <out_dir> [--patients A01,A02]
  pred/*.npz and weights stay on Drive only; CSV outputs are aggregates."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, re, json, copy, argparse
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.azt1d as Z

L, L_REQ, H, KS = 12, 36, len(D.HORIZONS), ("3", "7", "14")
HIGH_DOSE = ("A01", "A03", "A11")

ap = argparse.ArgumentParser()
ap.add_argument("stage"); ap.add_argument("azt"); ap.add_argument("ohio"); ap.add_argument("runs"); ap.add_argument("out")
ap.add_argument("--patients", default=None)


def test_origins(p):
    return D.origins(p, "test", L_REQ)


def stage_twin(P, who, runs, OUT):
    from joblib import Parallel, delayed
    import run_e09_twin as T9
    for s in ("pred", "twin"):
        (OUT / s).mkdir(parents=True, exist_ok=True)
    v2 = np.array([T9.v2_theta(runs / "E01_baseline", q.pid) for q in D.load_all(A.ohio)])     # all 12 OhioT1DM
    assert len(v2) == 12
    Parallel(n_jobs=2)(delayed(T9.one)(P[q], k, v2, test_origins(P[q]), OUT) for k in ("0",) + KS for q in who)


def stage_dl(P, who, runs, OUT):
    import torch, uqgluc.dl as M, run_e09_dl as R9
    for s in ("pred", "dl"):
        (OUT / s).mkdir(parents=True, exist_ok=True)
    ohio = D.load_all(A.ohio)
    sc = M.Scaler().fit(np.concatenate([M.features(p)[p.df.part.values == "fit"] for p in ohio]))
    W = runs / "E03_sensitivity" / "dl" / "weights"
    C = M.features(ohio[0]).shape[1]
    nets = {"LSTM": (M.LSTMNet(C, H), "lstm_s0", 0), "Transformer": (M.TransformerMDN(C, H, K=3, L=L), "tfm_K3_s300", 300)}
    for name, (net, key, seed) in nets.items():
        net.load_state_dict(torch.load(W / f"{key}.pt", map_location=M.DEV)); net.to(M.DEV).eval()
    for q in who:
        p = P[q]; o = test_origins(p)
        for name, (pop, key, seed) in nets.items():
            def save(arm, k, model, info):
                X, last, _ = R9.data_for(p, sc, o)
                w, mu, sd = M.to_mgdl(M.predict(model, X), last, float(sc.s[0]))
                assert np.isfinite(mu).all() and np.all(sd > 0)
                np.savez_compressed(OUT / "pred" / f"{q}_{name}-{arm}_k{k}.npz", origin=o, w=w.astype(np.float32),
                                    mu=mu.astype(np.float32), sd=sd.astype(np.float32))
                json.dump(info, open(OUT / "dl" / f"{q}_{name}-{arm}_k{k}.json", "w"), indent=1, default=float)
                print(q, name, arm, "k=" + k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in info.items()}, flush=True)
            if not (OUT / "pred" / f"{q}_{name}-pop_k0.npz").exists():
                save("pop", "0", pop, {})
            for k in KS:
                if (OUT / "pred" / f"{q}_{name}-ft_k{k}.npz").exists():
                    continue
                _, _, o_tr, o_ho = R9.k_origins(p, k)
                (xa, _, ya), (xb, _, yb) = R9.data_for(p, sc, o_tr), R9.data_for(p, sc, o_ho)
                m, info = R9.train_small(copy.deepcopy(pop), xa, ya, xb, yb, 1e-4, seed, True)
                save("ft", k, m, dict(info, n_train=len(o_tr), n_holdout=len(o_ho)))


def stage_eval(P, who, runs, OUT):
    import uqgluc.evaluate as E
    idx = np.load(runs / "E01_baseline" / "dl" / "index.npz", allow_pickle=True)
    ohio = {p.pid: p for p in D.load_all(A.ohio)}
    last_v = np.array([ohio[q].df.cgm.values[int(o)] for q, o in zip(idx["val_pid"], idx["val_origin"])])
    var_p = ((idx["val_y"] - last_v[:, None]) ** 2).mean(0)                     # persistence variance from OhioT1DM val
    rows = []

    def score(q, arm, k, w, mu, sd):
        p = P[q]; y = D.targets(p, test_origins(p))
        for j, h in enumerate(D.HORIZONS):
            a = E.aggregate(E.per_sample(y[:, j], w[:, j], mu[:, j], sd[:, j]))
            rows.append(dict(pid=q, arm=arm, k=k, horizon_min=h * D.DT, n=a["n"],
                             **{m: a[m] for m in ("CRPS", "RMSE", "PICP95", "MPIW95", "CalErr_MAE")},
                             out_of_range=int(((mu[:, j] < 0) | (mu[:, j] > 600)).any(-1).sum())))

    for f in sorted((OUT / "pred").glob("*.npz")):
        q, arm, k = re.match(r"(A\d+)_(.+)_k(\w+)$", f.stem).groups()
        z = np.load(f)
        assert q in P and np.array_equal(z["origin"], test_origins(P[q])), f"origins differ: {f.name}"
        score(q, arm, k, z["w"].astype(float), z["mu"].astype(float), z["sd"].astype(float))
    for q in who:
        o = test_origins(P[q]); n = len(o)
        last = P[q].df.cgm.values[o]
        score(q, "Persistence", "0", np.ones((n, H, 1)), np.repeat(last[:, None, None], H, 1),
              np.broadcast_to(np.sqrt(var_p)[None, :, None], (n, H, 1)))
    res = pd.DataFrame(rows); res.to_csv(OUT / "11_per_patient.csv", index=False)
    done = res.groupby(["arm", "k", "horizon_min"]).pid.nunique()
    if not (done == len(P)).all():
        print(res.pivot_table(index=["horizon_min", "arm"], columns="k", values="CRPS", aggfunc="median").round(2).to_string())
        print("DONE (partial)"); return
    med = res.groupby(["arm", "k", "horizon_min"])[["CRPS", "RMSE", "PICP95", "MPIW95", "CalErr_MAE"]].median().reset_index()
    med.to_csv(OUT / "11_summary_median.csv", index=False)
    tests = []
    for label, keep in (("all", sorted(P)), ("without high-dose", [q for q in sorted(P) if q not in HIGH_DOSE])):
        block = []
        for k, ref in (("0", "LSTM-pop"), ("3", "LSTM-ft")):
            for hm in (30, 60):
                get = lambda arm: res[(res.arm == arm) & (res.k == k) & (res.horizon_min == hm) & res.pid.isin(keep)].set_index("pid").CRPS.sort_index()
                a, b = get("EKF"), get(ref)
                block.append(dict(set=label, n=len(a), k=k, horizon_min=hm, comparison=f"EKF vs {ref}", median_EKF=a.median(),
                                  median_DL=b.median(), median_diff=float(np.median(a - b)), ekf_better_in=int((a < b).sum()),
                                  p=E.paired_wilcoxon(a, b)))
        p = np.array([r["p"] for r in block]); run = 0.0
        for i, j in enumerate(np.argsort(p)):
            run = max(run, (len(p) - i) * p[j]); block[j]["p_holm"] = min(run, 1.0)
        tests += block
    t = pd.DataFrame(tests); t.to_csv(OUT / "11_primary_tests.csv", index=False)
    print(t.round(4).to_string(index=False))
    for hm in (30, 60):
        for m in ("CRPS", "PICP95"):
            print(f"--- median {m} {hm} min"); print(med[med.horizon_min == hm].pivot(index="arm", columns="k", values=m).round(3).to_string())
    print("EKF files with out-of-range forecasts:", int((res[res.arm == "EKF"].out_of_range > 0).sum()))
    print("DONE")


if __name__ == "__main__":
    A = ap.parse_args()
    OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
    patients, audit = Z.load_all(A.azt)
    P = {p.pid: p for p in patients}
    who = A.patients.split(",") if A.patients else sorted(P)
    if A.stage == "audit":
        audit.to_csv(OUT / "11_loader_audit.csv", index=False)
        pd.set_option("display.width", 250)
        print(audit.to_string(index=False))
        print("kept:", len(P), "| test origins per person: min", min(len(test_origins(p)) for p in patients), "max", max(len(test_origins(p)) for p in patients))
        print("DONE")
    else:
        {"twin": stage_twin, "dl": stage_dl, "eval": stage_eval}[A.stage](P, who, Path(A.runs), OUT)
        if A.stage != "eval":
            print("DONE", flush=True)

