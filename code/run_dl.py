"""Train all probabilistic DL models on the GLOBAL fit split, early-stop on val, predict val + test mixtures.
Usage: python run_dl.py <data_dir> <run_dir>"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.dl as M

DATA, RUN = Path(sys.argv[1]), Path(sys.argv[2])
OUT = RUN / "dl"; OUT.mkdir(parents=True, exist_ok=True)
L_REQ = 36                    # origins require a complete 3-h window -> identical origin sets whatever L is chosen
H = len(D.HORIZONS)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

P = D.load_all(DATA)
feats = {p.pid: M.features(p) for p in P}
sc = M.Scaler().fit(np.concatenate([feats[p.pid][p.df.part.values == "fit"] for p in P]))
sd_g = float(sc.s[0])
json.dump(dict(feat_mean=sc.m.tolist(), feat_sd=sc.s.tolist(), sd_g=sd_g,
               features=["cgm_in", "insulin_prev", "carbs_prev", "IOB", "COB", "sin_tod", "cos_tod"]),
          open(OUT / "scaler.json", "w"), indent=1)


def build(part, L):
    X, last, Y, pid, org = [], [], [], [], []
    for p in P:
        o = D.origins(p, part, L_REQ)
        x, l, y = M.windows(sc(feats[p.pid]), p.df.cgm.values, o, L)
        X.append(x); last.append(l); Y.append(y); pid += [p.pid] * len(o); org.append(o)
    X, last, Y = np.concatenate(X).astype(np.float32), np.concatenate(last), np.concatenate(Y)
    return X, last, Y, ((Y - last[:, None]) / sd_g).astype(np.float32), np.array(pid), np.concatenate(org)


# ---- 1. history length selection on validation NLL (D30)
sel = {}
for L in (12, 24, 36):
    Xtr, _, _, Ytr, _, _ = build("fit", L); Xva, _, _, Yva, _, _ = build("val", L)
    _, info = M.train(M.LSTMNet(Xtr.shape[-1], H), Xtr, Ytr, Xva, Yva, seed=0)
    sel[L] = info["best_val_nll"]; log(f"L={L}: val NLL {info['best_val_nll']:.4f} ({info['epochs']} ep)")
L = min(sel, key=sel.get); log("selected L =", L)
json.dump(dict(val_nll={str(k): v for k, v in sel.items()}, selected=L), open(OUT / "L_selection.json", "w"), indent=1)

Xtr, _, _, Ytr, _, _ = build("fit", L)
Xva, lva, Yva_mg, Yva, pva, ova = build("val", L)
Xte, lte, Yte_mg, Yte, pte, ote = build("test", L)
np.savez_compressed(OUT / "index.npz", val_pid=pva, val_origin=ova, val_y=Yva_mg, test_pid=pte, test_origin=ote, test_y=Yte_mg)
log(f"windows: fit {Xtr.shape}, val {Xva.shape}, test {Xte.shape}")

meta = {}
def save(name, mixes_val, mixes_te, info, model, passes, train_mode):
    for split, mix, last in (("val", mixes_val, lva), ("test", mixes_te, lte)):
        w, mu, sd = M.to_mgdl(mix, last, sd_g)
        np.savez_compressed(OUT / f"{name}_{split}.npz", w=w.astype(np.float32), mu=mu.astype(np.float32), sd=sd.astype(np.float32))
    mods = model if isinstance(model, list) else [model]
    meta[name] = dict(info, n_params=sum(M.n_params(m) for m in mods), passes=passes,
                      lat_cpu_ms=sum(M.latency_ms(m, Xte, passes, train_mode, "cpu") for m in mods),
                      lat_gpu_ms=sum(M.latency_ms(m, Xte, passes, train_mode, "cuda") for m in mods) if torch.cuda.is_available() else None)
    meta[name].pop("val_curve", None); meta[name]["val_curve"] = info.get("val_curve")
    json.dump(meta, open(OUT / "models.json", "w"), indent=1, default=float)
    log(name, {k: v for k, v in meta[name].items() if k != "val_curve"})


# ---- 2. Gaussian LSTM x5 seeds -> single model (seed 0) and Deep Ensemble (D15, D16)
members, infos = [], []
for s in range(5):
    m, info = M.train(M.LSTMNet(Xtr.shape[-1], H), Xtr, Ytr, Xva, Yva, seed=s); members.append(m); infos.append(info)
save("LSTM-Gauss", M.predict(members[0], Xva), M.predict(members[0], Xte), infos[0], members[0], 1, False)
comb = lambda X: tuple(np.concatenate([M.predict(m, X)[j] / (len(members) if j == 0 else 1) for m in members], -1) for j in range(3))
ens_info = dict(train_s=sum(i["train_s"] for i in infos), epochs=[i["epochs"] for i in infos],
                best_val_nll=[i["best_val_nll"] for i in infos])
save("DeepEnsemble", comb(Xva), comb(Xte), ens_info, members, 1, False)

# ---- 3. MC-dropout, p=0.2, T=50 (D16)
m, info = M.train(M.LSTMNet(Xtr.shape[-1], H, p_drop=0.2), Xtr, Ytr, Xva, Yva, seed=100)
save("MC-Dropout", M.predict(m, Xva, 50, True), M.predict(m, Xte, 50, True), info, m, 50, True)

# ---- 4. Bayesian LSTM, Bayes-by-Backprop, 50 posterior samples (D17)
m, info = M.train(M.BayesLSTM(Xtr.shape[-1], H), Xtr, Ytr, Xva, Yva, seed=200, bayes=True)
save("BNN-BBB", M.predict(m, Xva, 50), M.predict(m, Xte, 50), info, m, 50, False)

# ---- 5. Transformer with mixture density head, K=3 (D18)
m, info = M.train(M.TransformerMDN(Xtr.shape[-1], H, K=3, L=L), Xtr, Ytr, Xva, Yva, seed=300)
save("Transformer-MDN", M.predict(m, Xva), M.predict(m, Xte), info, m, 1, False)
log("DONE")

