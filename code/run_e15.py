"""E15 point-forecast LSTM vs Gaussian LSTM. Definition: runs/E15_point_lstm/DEFINITION.md.
Usage: python run_e15.py <data_dir> <E01_run_dir> <out_dir>
  Reads E01, writes only to <out_dir>. pred/*.npz stay on Drive only. Resumes per (arm, seed)."""
import sys, json, copy, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.dl as M, uqgluc.evaluate as E

DATA, E01, OUT = (Path(a) for a in sys.argv[1:4])
assert OUT.resolve() != E01.resolve()
(OUT / "pred").mkdir(parents=True, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
L, L_REQ, H, SEEDS = 12, 36, len(D.HORIZONS), range(5)
HZ = list(D.HORIZONS)

P = {p.pid: p for p in D.load_all(DATA)}
PIDS = list(P)                       # load_all order, as in E01 (run_dl.py)
feats = {q: M.features(p) for q, p in P.items()}
sc = M.Scaler().fit(np.concatenate([feats[q][P[q].df.part.values == "fit"] for q in PIDS]))
sd_g = float(sc.s[0])
idx = np.load(E01 / "dl" / "index.npz", allow_pickle=True)


def build(part):
    X, last, Y, pid, org = [], [], [], [], []
    for q in PIDS:
        o = D.origins(P[q], part, L_REQ)
        x, l, y = M.windows(sc(feats[q]), P[q].df.cgm.values, o, L)
        X.append(x); last.append(l); Y.append(y); pid += [q] * len(o); org.append(o)
    X, last, Y = np.concatenate(X).astype(np.float32), np.concatenate(last), np.concatenate(Y)
    return X, last, Y, ((Y - last[:, None]) / sd_g).astype(np.float32), np.array(pid), np.concatenate(org)


Xtr, _, _, Ytr, _, _ = build("fit")
split = {s: build(s) for s in ("val", "test")}
for s, (_, _, Y, _, pid, org) in split.items():
    assert np.array_equal(pid, idx[f"{s}_pid"]) and np.array_equal(org, idx[f"{s}_origin"]), "origins differ from E01"
    assert np.allclose(Y, idx[f"{s}_y"]), "targets differ from E01"
Xva, Yva = split["val"][0], split["val"][3]


def train_point(model, seed, lr=1e-3, bs=512, max_epochs=100, patience=10):
    """Same loop as uqgluc.dl.train, with squared error on the mean output."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(M.DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=M.DEV)
    xtr, ytr, xva, yva = t(Xtr), t(Ytr), t(Xva), t(Yva)
    loss_of = lambda x, y: ((model(x)[1][..., 0] - y) ** 2).sum(-1).mean()
    best, state, bad, ep, t0 = np.inf, None, 0, 0, time.time()
    for ep in range(1, max_epochs + 1):
        model.train(); perm = torch.randperm(len(xtr), device=M.DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = loss_of(xtr[b], ytr[b])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            v = float(np.mean([loss_of(xva[i:i + 4096], yva[i:i + 4096]).item() for i in range(0, len(xva), 4096)]))
        if v < best - 1e-4:
            best, bad, state = v, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state); model.eval()
    return model, dict(best_val_loss=best, epochs=ep, train_s=time.time() - t0)


# ----------------------------------------------------------------------------- training
for s in SEEDS:
    for arm in ("point", "gauss"):
        f = OUT / "pred" / f"{arm}_s{s}.npz"
        if f.exists():
            continue
        torch.manual_seed(s)                                   # identical initial weights for both arms
        net = M.LSTMNet(Xtr.shape[-1], H)
        if arm == "point":
            net, info = train_point(net, s)
        else:
            net, info = M.train(net, Xtr, Ytr, Xva, Yva, seed=s); info.pop("val_curve")
        out = {}
        for part, (X, last, _, _, _, _) in split.items():
            w, mu, sd = M.to_mgdl(M.predict(net, X), last, sd_g)
            out[f"{part}_mu"], out[f"{part}_sd"] = mu[..., 0], sd[..., 0]     # K = 1
        assert np.isfinite(out["test_mu"]).all()
        np.savez_compressed(f, **out)
        json.dump(info, open(OUT / f"train_{arm}_s{s}.json", "w"), indent=1, default=float)
        log("trained", arm, "seed", s, "epochs", info["epochs"], round(info["train_s"]), "s")

# ----------------------------------------------------------------------------- predictive distributions
Z = {(a, s): np.load(OUT / "pred" / f"{a}_s{s}.npz") for a in ("point", "gauss") for s in SEEDS}
yv, yt = split["val"][2], split["test"][2]
pid_te, org_te = split["test"][4], split["test"][5]


def constant(mu_val, mu):
    """Single-component mixture with the pooled validation residual spread per horizon."""
    sd = np.sqrt(((yv - mu_val) ** 2).mean(0))
    return np.ones(mu.shape + (1,)), mu[..., None], np.broadcast_to(sd[None, :, None], mu.shape + (1,)).copy()


mix = {}
for s in SEEDS:
    z = Z[("point", s)]
    mix[f"Point-s{s}"] = {"val": constant(z["val_mu"], z["val_mu"]), "test": constant(z["val_mu"], z["test_mu"])}
    z = Z[("gauss", s)]
    mix[f"Gauss-s{s}"] = {p: (np.ones(z[f"{p}_mu"].shape + (1,)), z[f"{p}_mu"][..., None], z[f"{p}_sd"][..., None]) for p in ("val", "test")}
mean_mu = {p: np.mean([Z[("point", s)][f"{p}_mu"] for s in SEEDS], 0) for p in ("val", "test")}
mix["PointEnsemble"] = {p: constant(mean_mu["val"], mean_mu[p]) for p in ("val", "test")}
mix["GaussEnsemble"] = {p: (np.full(mean_mu[p].shape + (5,), 0.2),
                            np.stack([Z[("gauss", s)][f"{p}_mu"] for s in SEEDS], -1),
                            np.stack([Z[("gauss", s)][f"{p}_sd"] for s in SEEDS], -1)) for p in ("val", "test")}

# ----------------------------------------------------------------------------- scoring (as code/run_eval.py)
rows, prow, srow, brow = [], [], [], []


def bias_rows(name, mean, j, h):
    err = mean - yt[:, j]
    out = [dict(model=name, horizon_min=h * D.DT, stratum="all", n=len(err), mean_signed_error=err.mean())]
    for sname, (a, b) in E.STRATA.items():
        k = (yt[:, j] >= a) & (yt[:, j] < b)
        out.append(dict(model=name, horizon_min=h * D.DT, stratum=sname, n=int(k.sum()), mean_signed_error=err[k].mean()))
    return out


for name, m in mix.items():
    for j, h in enumerate(HZ):
        wv, muv, sdv = (a[:, j] for a in m["val"]); wt, mut, sdt = (a[:, j] for a in m["test"])
        mv, vv = E.moments(wv, muv, sdv)
        ps = E.per_sample(yt[:, j], wt, mut, sdt); mt, st = ps["m"], ps["sd"]
        cal = np.abs(yv[:, j] - mv) / np.sqrt(vv)
        cp = {lev: E.split_conformal(yv[:, j], mv, np.sqrt(vv), mt, st, lev)[:2] for lev in E.LEVELS}
        aci = {}
        for lev in E.LEVELS:
            lo, hi = np.empty(len(mt)), np.empty(len(mt))
            for q in PIDS:
                k = pid_te == q
                lo[k], hi[k] = E.aci(yt[k, j], mt[k], st[k], org_te[k], h, cal, lev)
            aci[lev] = (lo, hi)
        for variant, ints in (("native", None), ("CP", cp), ("ACI", aci)):
            base = dict(model=name, variant=variant, horizon_min=h * D.DT)
            rows.append(dict(base, **E.aggregate(ps, None, ints)))
            for q in PIDS:
                prow.append(dict(base, pid=q, **E.aggregate(ps, pid_te == q, ints)))
            for sname, (a, b) in E.STRATA.items():
                k = (yt[:, j] >= a) & (yt[:, j] < b)
                if k.sum() >= 30:
                    srow.append(dict(base, stratum=sname, **E.aggregate(ps, k, ints)))
        brow += bias_rows(name, mt, j, h)
    log("scored", name)

for f in sorted((E01 / "dl").glob("*_test.npz")):                # saved E01 networks: signed error only
    z = np.load(f)
    for j, h in enumerate(HZ):
        brow += bias_rows("E01-" + f.name[:-len("_test.npz")], E.moments(z["w"][:, j], z["mu"][:, j], z["sd"][:, j])[0], j, h)

pp = pd.DataFrame(prow)
pd.DataFrame(rows).to_csv(OUT / "15_metrics_overall.csv", index=False)
pp.to_csv(OUT / "15_metrics_per_patient.csv", index=False)
pd.DataFrame(srow).to_csv(OUT / "15_metrics_by_stratum.csv", index=False)
pd.DataFrame(brow).to_csv(OUT / "15_signed_error.csv", index=False)

# ----------------------------------------------------------------------------- primary tests
nat = pp[pp.variant == "native"]


def per_patient(prefix, hm, metric="RMSE"):
    names = [f"{prefix}-s{s}" for s in SEEDS] if prefix in ("Point", "Gauss") else [prefix]
    return nat[nat.model.isin(names) & (nat.horizon_min == hm)].groupby("pid")[metric].mean().sort_index()


tests = []
for a, b in (("Point", "Gauss"), ("PointEnsemble", "GaussEnsemble")):
    for h in HZ:
        x, y = per_patient(a, h * D.DT), per_patient(b, h * D.DT)
        assert list(x.index) == list(y.index) == sorted(PIDS)
        tests.append(dict(comparison=f"{a} vs {b}", horizon_min=h * D.DT, RMSE_a=x.mean(), RMSE_b=y.mean(),
                          rel_diff=x.mean() / y.mean() - 1, a_better_in=int((x < y).sum()), p=E.paired_wilcoxon(x, y),
                          CRPS_a=per_patient(a, h * D.DT, "CRPS").mean(), CRPS_b=per_patient(b, h * D.DT, "CRPS").mean()))
t = pd.DataFrame(tests)
order = np.argsort(t.p.values); adj = np.empty(len(t)); run = 0.0
for i, j in enumerate(order):
    run = max(run, (len(t) - i) * t.p.values[j]); adj[j] = min(run, 1.0)
t["p_holm"] = adj; t.to_csv(OUT / "15_primary_tests.csv", index=False)
json.dump(dict(python=sys.version, numpy=np.__version__, torch=torch.__version__, device=M.DEV),
          open(OUT / "environment.json", "w"), indent=1)
print(t.round(4).to_string(index=False))
log("DONE")

