"""Follow-up DL experiments, same protocol/origins as E01 (D2-D7, D30). Models are SAVED (state_dict) for reproducibility.
  E02_future_inputs : DL models also see the logged future insulin/carbs (oracle information set, ablation of D6)
  E03_sensitivity   : ensemble size M in {1,2,3,5,10}; MC passes T in {10,50,200}; mixture components K in {1,3,5}
  E06_seeds         : 3 extra seeds for LSTM-Gauss, MC-Dropout, BNN-BBB, Transformer-MDN (training variability)
Usage: python run_exp_dl.py <data_dir> <runs_root> <EXP> <L>"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.dl as M

DATA, ROOT, EXP, L = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
RUN = ROOT / EXP; OUT = RUN / "dl"; (OUT / "weights").mkdir(parents=True, exist_ok=True); (RUN / "logs").mkdir(exist_ok=True)
L_REQ, H, HMAX = 36, len(D.HORIZONS), max(D.HORIZONS)
FUTURE = EXP.startswith("E02")
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

P = D.load_all(DATA)
def feats_of(p):
    F = M.features(p)
    if FUTURE:   # extra channels: insulin / carbs delivered in bin k (i.e. NOT lagged) -> used only for future steps
        F = np.concatenate([F, p.df[["insulin", "carbs"]].values.astype(np.float32)], 1)
    return F
feats = {p.pid: feats_of(p) for p in P}
sc = M.Scaler().fit(np.concatenate([feats[p.pid][p.df.part.values == "fit"] for p in P])); sd_g = float(sc.s[0])

def build(part):
    X, last, Y, pid, org = [], [], [], [], []
    for p in P:
        o = D.origins(p, part, L_REQ); F = sc(feats[p.pid]); cgm = p.df.cgm.values
        if FUTURE:
            # past window: all channels except the 2 unlagged ones (zeroed); future steps t+1..t+HMAX: only the 2 unlagged ones
            past = F[o[:, None] + np.arange(-L + 1, 1)[None, :]].copy(); past[..., -2:] = 0
            fut = np.zeros((len(o), HMAX, F.shape[1]), np.float32); fut[..., -2:] = F[o[:, None] + np.arange(0, HMAX)[None, :]][..., -2:]
            x = np.concatenate([past, fut], 1)   # bins t..t+HMAX-1 = inputs delivered after the origin
        else:
            x, _, _ = M.windows(F, cgm, o, L)
        X.append(x); last.append(cgm[o]); Y.append(cgm[o[:, None] + np.array(D.HORIZONS)[None, :]]); pid += [p.pid] * len(o); org.append(o)
    X, last, Y = np.concatenate(X).astype(np.float32), np.concatenate(last), np.concatenate(Y)
    return X, last, Y, ((Y - last[:, None]) / sd_g).astype(np.float32), np.array(pid), np.concatenate(org)

Xtr, _, _, Ytr, _, _ = build("fit"); Xva, lva, Yva_mg, Yva, pva, ova = build("val"); Xte, lte, Yte_mg, Yte, pte, ote = build("test")
np.savez_compressed(OUT / "index.npz", val_pid=pva, val_origin=ova, val_y=Yva_mg, test_pid=pte, test_origin=ote, test_y=Yte_mg)
json.dump(dict(feat_mean=sc.m.tolist(), feat_sd=sc.s.tolist(), sd_g=sd_g, L=L, future=FUTURE), open(OUT / "scaler.json", "w"), indent=1)
log(f"{EXP}: fit {Xtr.shape} val {Xva.shape} test {Xte.shape}; device {M.DEV}")
C = Xtr.shape[-1]; meta = {}

def save(name, model, mv, mt, info, passes=1, train_mode=False):
    for split, mix, last in (("val", mv, lva), ("test", mt, lte)):
        w, mu, sd = M.to_mgdl(mix, last, sd_g)
        np.savez_compressed(OUT / f"{name}_{split}.npz", w=w.astype(np.float32), mu=mu.astype(np.float32), sd=sd.astype(np.float32))
    mods = model if isinstance(model, list) else [model]
    meta[name] = {k: v for k, v in info.items() if k != "val_curve"}
    meta[name].update(n_params=sum(M.n_params(m) for m in mods), passes=passes,
                      lat_cpu_ms=sum(M.latency_ms(m, Xte, passes, train_mode, "cpu") for m in mods),
                      lat_gpu_ms=sum(M.latency_ms(m, Xte, passes, train_mode, "cuda") for m in mods) if torch.cuda.is_available() else None)
    json.dump(meta, open(OUT / "models.json", "w"), indent=1, default=float); log(name, meta[name])

def trained(key, ctor, seed, bayes=False):
    """Train or reload (weights/<key>.pt) -> idempotent, resumable, reproducible."""
    f = OUT / "weights" / f"{key}.pt"; m = ctor()
    if f.exists():
        m.load_state_dict(torch.load(f, map_location=M.DEV)); m.to(M.DEV).eval()
        info = json.load(open(f.with_suffix(".json")))
    else:
        m, info = M.train(m, Xtr, Ytr, Xva, Yva, seed=seed, bayes=bayes)
        torch.save(m.state_dict(), f); json.dump({k: v for k, v in info.items()}, open(f.with_suffix(".json"), "w"), default=float)
    return m, info

lstm = lambda p=0.0: (lambda: M.LSTMNet(C, H, p_drop=p))
def mix_of(models, X, passes=1, tm=False):
    parts = [M.predict(m, X, passes, tm) for m in models]
    return tuple(np.concatenate([p_[j] / (len(models) if j == 0 else 1) for p_ in parts], -1) for j in range(3))

if EXP.startswith("E02"):
    mem = [trained(f"lstm_s{s}", lstm(), s) for s in range(5)]
    save("LSTM-Gauss", mem[0][0], M.predict(mem[0][0], Xva), M.predict(mem[0][0], Xte), mem[0][1])
    ms = [m for m, _ in mem]
    save("DeepEnsemble", ms, mix_of(ms, Xva), mix_of(ms, Xte), dict(train_s=sum(i["train_s"] for _, i in mem)))
    m, i = trained("mc_s100", lstm(0.2), 100); save("MC-Dropout", m, M.predict(m, Xva, 50, True), M.predict(m, Xte, 50, True), i, 50, True)
    m, i = trained("bnn_s200", lambda: M.BayesLSTM(C, H), 200, True); save("BNN-BBB", m, M.predict(m, Xva, 50), M.predict(m, Xte, 50), i, 50)
    m, i = trained("tfm_s300", lambda: M.TransformerMDN(C, H, K=3, L=Xtr.shape[1]), 300); save("Transformer-MDN", m, M.predict(m, Xva), M.predict(m, Xte), i)

elif EXP.startswith("E03"):
    mem = [trained(f"lstm_s{s}", lstm(), s) for s in range(10)]
    for Mn in (1, 2, 3, 5, 10):
        ms = [m for m, _ in mem[:Mn]]
        save(f"Ensemble-M{Mn}", ms, mix_of(ms, Xva), mix_of(ms, Xte), dict(train_s=sum(i["train_s"] for _, i in mem[:Mn])))
    m, i = trained("mc_s100", lstm(0.2), 100)
    for T in (10, 50, 200):
        save(f"MC-Dropout-T{T}", m, M.predict(m, Xva, T, True), M.predict(m, Xte, T, True), i, T, True)
    for K in (1, 3, 5):
        m, i = trained(f"tfm_K{K}_s300", lambda: M.TransformerMDN(C, H, K=K, L=L), 300)
        save(f"Transformer-K{K}", m, M.predict(m, Xva), M.predict(m, Xte), i)

elif EXP.startswith("E06"):
    for s in (1, 2, 3):
        m, i = trained(f"lstm_s{1000+s}", lstm(), 1000 + s); save(f"LSTM-Gauss-seed{s}", m, M.predict(m, Xva), M.predict(m, Xte), i)
        m, i = trained(f"mc_s{1100+s}", lstm(0.2), 1100 + s); save(f"MC-Dropout-seed{s}", m, M.predict(m, Xva, 50, True), M.predict(m, Xte, 50, True), i, 50, True)
        m, i = trained(f"bnn_s{1200+s}", lambda: M.BayesLSTM(C, H), 1200 + s, True); save(f"BNN-BBB-seed{s}", m, M.predict(m, Xva, 50), M.predict(m, Xte, 50), i, 50)
        m, i = trained(f"tfm_s{1300+s}", lambda: M.TransformerMDN(C, H, K=3, L=L), 1300 + s); save(f"Transformer-MDN-seed{s}", m, M.predict(m, Xva), M.predict(m, Xte), i)
log("DONE")

