"""E09 deep learning, leave-one-patient-out (D49, D51). Arms per model: pop (k=0), ft and own (k = 3, 7, 14, full).
Resumable per (patient, model, arm, k). Usage: python run_e09_dl.py <data_dir> <E01_run_dir> <out_dir> [--patients 559]
  -> <out_dir>/pred/<pid>_<model>-<arm>_k<k>.npz, <out_dir>/weights/<pid>_<model>.pt (Drive only), <out_dir>/dl/<...>.json"""
import sys, json, copy, time, argparse
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.dl as M

L, H, L_REQ = 12, len(D.HORIZONS), 36
DAY = 24 * 60 // D.DT
MODELS = {"LSTM": (lambda c: M.LSTMNet(c, H), 0), "Transformer": (lambda c: M.TransformerMDN(c, H, K=3, L=L), 300)}
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def data_for(p, sc, o):
    X, last, Y = M.windows(sc(M.features(p)), p.df.cgm.values, o, L)
    return X.astype(np.float32), last, ((Y - last[:, None]) / float(sc.s[0])).astype(np.float32)


def k_origins(p, k):
    """Origins whose input window and targets lie inside the k-day window; last 20 % (in time) held out for early stopping."""
    n_fit = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
    start = 0 if k == "full" else max(0, n_fit - int(k) * DAY)
    o = D.origins(p, "fit", L)
    o = o[(o - L + 1 >= start) & (o + max(D.HORIZONS) < n_fit)]
    cut = start + int(0.8 * (n_fit - start))
    tr, ho = o[o + max(D.HORIZONS) < cut], o[o >= cut]
    if len(tr) == 0 or len(ho) == 0:             # a gap emptied one part (D51 update): split the origins 80/20 by count
        cut = int(o[int(0.8 * len(o))])
        tr, ho = o[o + max(D.HORIZONS) < cut], o[o >= cut]
        log("holdout by origin count", p.pid, "k=" + k, len(tr), len(ho))
    assert len(tr) and len(ho), f"no usable origins {p.pid} k={k}"
    return start, n_fit, tr, ho


def train_small(model, Xtr, Ytr, Xva, Yva, lr, seed, keep_initial, bs=64, max_epochs=100, patience=10):
    """As M.train (Adam, clip 1.0, early stopping); keep_initial lets the starting weights win (fine-tuning, D51)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(M.DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=M.DEV)
    xtr, ytr, xva, yva = t(Xtr), t(Ytr), t(Xva), t(Yva)

    def val():
        model.eval()
        with torch.no_grad():
            return M.mixture_nll(*model(xva), yva).item()

    best, state, bad, best_ep = (val(), copy.deepcopy(model.state_dict()), 0, 0) if keep_initial else (np.inf, None, 0, 0)
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train(); perm = torch.randperm(len(xtr), device=M.DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = M.mixture_nll(*model(xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = val()
        if v < best - 1e-4:
            best, bad, best_ep, state = v, 0, ep, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state); model.eval()
    return model, dict(best_val_nll=best, best_epoch=best_ep, epochs=ep, train_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("e01"); ap.add_argument("out"); ap.add_argument("--patients", default=None)
    A = ap.parse_args()
    OUT = Path(A.out)
    for s in ("pred", "weights", "dl"):
        (OUT / s).mkdir(parents=True, exist_ok=True)
    P = {p.pid: p for p in D.load_all(A.data)}
    idx = np.load(Path(A.e01) / "dl" / "index.npz", allow_pickle=True)
    raw = {q: M.features(p) for q, p in P.items()}
    log("device", M.DEV)
    for q in (A.patients.split(",") if A.patients else sorted(P)):
        p = P[q]; others = [P[r] for r in sorted(P) if r != q]
        sc = M.Scaler().fit(np.concatenate([raw[r.pid][r.df.part.values == "fit"] for r in others]))
        test_o = np.sort(idx["test_origin"][idx["test_pid"] == q]).astype(np.int64)

        def build(part):
            parts = [data_for(r, sc, D.origins(r, part, L_REQ)) for r in others]
            return np.concatenate([x[0] for x in parts]), np.concatenate([x[2] for x in parts])

        def save(name, k, model, scaler, info):
            X, last, _ = data_for(p, scaler, test_o)
            w, mu, sd = M.to_mgdl(M.predict(model, X), last, float(scaler.s[0]))
            assert np.isfinite(mu).all() and np.all(sd > 0)
            np.savez_compressed(OUT / "pred" / f"{q}_{name}_k{k}.npz", origin=test_o, w=w.astype(np.float32),
                                mu=mu.astype(np.float32), sd=sd.astype(np.float32))
            json.dump(info, open(OUT / "dl" / f"{q}_{name}_k{k}.json", "w"), indent=1, default=float)
            log(q, name, "k=" + k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in info.items()})

        Xtr = None
        for mname, (ctor, seed) in MODELS.items():
            wpath = OUT / "weights" / f"{q}_{mname}.pt"
            torch.manual_seed(seed)
            pop = ctor(raw[q].shape[1]).to(M.DEV)
            if wpath.exists():
                pop.load_state_dict(torch.load(wpath, map_location=M.DEV))
            else:
                if Xtr is None:
                    Xtr, Ytr = build("fit"); Xva, Yva = build("val")
                pop, info = M.train(pop, Xtr, Ytr, Xva, Yva, seed=seed)
                info.pop("val_curve")
                torch.save(pop.state_dict(), wpath)
                json.dump(info, open(OUT / "dl" / f"{q}_{mname}_pretrain.json", "w"), indent=1, default=float)
                log(q, mname, "pretrained", round(info["train_s"]), "s,", info["epochs"], "epochs")
            pop.eval()
            if not (OUT / "pred" / f"{q}_{mname}-pop_k0.npz").exists():
                save(f"{mname}-pop", "0", pop, sc, dict(n_train=0))
            for k in ("3", "7", "14", "full"):
                start, n_fit, o_tr, o_ho = k_origins(p, k)
                if not (OUT / "pred" / f"{q}_{mname}-ft_k{k}.npz").exists():
                    (xa, _, ya), (xb, _, yb) = data_for(p, sc, o_tr), data_for(p, sc, o_ho)
                    m, info = train_small(copy.deepcopy(pop), xa, ya, xb, yb, 1e-4, seed, True)
                    save(f"{mname}-ft", k, m, sc, dict(info, n_train=len(o_tr), n_holdout=len(o_ho)))
                if not (OUT / "pred" / f"{q}_{mname}-own_k{k}.npz").exists():
                    own = M.Scaler().fit(raw[q][start:n_fit])
                    (xa, _, ya), (xb, _, yb) = data_for(p, own, o_tr), data_for(p, own, o_ho)
                    torch.manual_seed(seed)
                    m, info = train_small(ctor(raw[q].shape[1]), xa, ya, xb, yb, 1e-3, seed, False)
                    save(f"{mname}-own", k, m, own, dict(info, n_train=len(o_tr), n_holdout=len(o_ho)))
    log("DONE")


if __name__ == "__main__":
    main()

