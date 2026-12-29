"""E17 linear models on AZT1D (D63). Definition: runs/E17_linear_azt1d/DEFINITION.md.
Usage: python run_e17_azt1d.py <ohio_dir> <azt1d_root> <E11_run_dir> <out_dir>
  ohio_dir    folder with the OhioT1DM XML files (training data of every linear model)
  azt1d_root  folder that contains 'CGM Records/' (the unzipped AZT1D 2025 data)
  E11_run_dir runs/E11_azt1d (its 11_per_patient.csv gives EKF, LSTM, Transformer, Persistence on the same people)
Self-contained: needs neither the E01 predictions nor trained weights. Writes only aggregates (CSV) to <out_dir>."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import uqgluc.data as D, uqgluc.dl as M, uqgluc.evaluate as E, uqgluc.azt1d as Z

OHIO, AZT, E11, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

HZ = list(D.HORIZONS); HMIN = [h * D.DT for h in HZ]
L, L_REQ, DAY = 12, 36, 24 * 60 // D.DT                 # L = 12 as in E09/E11 (D51); origins need a 36-step window as everywhere
LAMS = [10.0 ** i for i in range(-4, 5)]
FORGET, DELTAS = (1.0, 0.999, 0.998, 0.995, 0.99), (1e-4, 1e-3, 1e-2, 1e-1)   # as E14
SETS = {"AR": [0], "ARX": [0, 1, 2], "Ridge": list(range(7))}                # columns of uqgluc.dl.features
KEEP = ("RMSE", "CRPS", "PICP95", "MPIW95", "CalErr_MAE")
HIGH_DOSE = ("A01", "A03", "A11")                                           # as E11


# ----------------------------------------------------------------------------- shared linear algebra (as run_e14.py)
def design(F, o, cols):
    X = F[:, cols][o[:, None] + np.arange(-L + 1, 1)[None, :]].reshape(len(o), -1)
    return np.column_stack([np.ones(len(o)), X])


def xy(S, q, o, cols, h):
    return design(S["F"][q], o, cols), S["cgm"][q][o + h] - S["cgm"][q][o]


def gram(S, pids, part, cols, h):
    G = b = 0
    for q in pids:
        X, y = xy(S, q, D.origins(S["P"][q], part, L_REQ), cols, h)
        G, b = G + X.T @ X, b + X.T @ y
    return G, b


def solve(G, b, lam):
    pen = np.full(len(b), lam); pen[0] = 0.0                                # intercept not penalised
    return np.linalg.solve(G + np.diag(pen), b)


def mse(S, pids, th, cols, h):
    e = []
    for q in pids:
        X, y = xy(S, q, D.origins(S["P"][q], "val", L_REQ), cols, h)
        e.append(y - X @ th)
    return float(np.mean(np.concatenate(e) ** 2))


@njit(cache=False)
def rls(Xu, yu, ou, Xq, oq, th0, h, lam, delta):
    """Predictions at origins oq; a pair (Xu[i], yu[i]) is used only once its target time ou[i]+h <= current origin."""
    n = th0.shape[0]; th = th0.copy(); S = np.eye(n) * delta; tr0 = n * delta
    out = np.empty(oq.shape[0]); i = 0
    for j in range(oq.shape[0]):
        while i < ou.shape[0] and ou[i] + h <= oq[j]:
            x = Xu[i]; Sx = S @ x
            k = Sx / (lam + x @ Sx)
            th = th + k * (yu[i] - x @ th)
            S = (S - np.outer(k, Sx)) / lam
            S = 0.5 * (S + S.T)
            tr = np.trace(S)
            if tr > tr0:
                S = S * (tr0 / tr)
            i += 1
        out[j] = Xq[j] @ th
    return out, th


def stream(S, q, parts, h):
    o = np.concatenate([D.origins(S["P"][q], s, L_REQ, (h,)) for s in parts]).astype(np.int64)
    X, y = xy(S, q, o, SETS["Ridge"], h)
    return np.ascontiguousarray(X), y, o


def rls_val(S, q, th0, h, lam, delta):
    """Residuals of online RLS (started from th0) at the validation origins of an OhioT1DM patient."""
    Xu, yu, ou = stream(S, q, ("fit", "val"), h)
    o = D.origins(S["P"][q], "val", L_REQ).astype(np.int64)
    Xq, yq = xy(S, q, o, SETS["Ridge"], h)
    pred, _ = rls(Xu, yu, ou, np.ascontiguousarray(Xq), o, th0, h, lam, delta)
    assert np.isfinite(pred).all(), f"RLS diverged: {q} h={h} lam={lam} delta={delta}"
    return yq - pred


def rls_select(S, pids, th0, h):
    best = None
    for lam in FORGET:
        for delta in DELTAS:
            e = np.concatenate([rls_val(S, q, th0, h, lam, delta) for q in pids])
            v = float(np.mean(e ** 2))
            if best is None or v < best[2]:
                best = (lam, delta, v)
    return best


# ----------------------------------------------------------------------------- 1. fit on OhioT1DM
def load_ohio():
    P = {p.pid: p for p in D.load_all(OHIO)}
    raw = {q: M.features(p) for q, p in P.items()}
    sc = M.Scaler().fit(np.concatenate([raw[q][P[q].df.part.values == "fit"] for q in P]))   # same scaler for AZT1D (D57)
    S = dict(P=P, F={q: np.nan_to_num(sc(raw[q])).astype(np.float64) for q in P}, cgm={q: p.df.cgm.values for q, p in P.items()})
    assert len(P) == 12
    return S, sc


def fit_population(S):
    """Per model and horizon: ridge strength by pooled validation MSE; weights on the pooled fit split; residual variance."""
    pids = sorted(S["P"]); fit = {}
    for j, h in enumerate(HZ):
        for n, cols in SETS.items():
            G, b = gram(S, pids, "fit", cols, h)
            best = min(((mse(S, pids, th, cols, h), lam, th) for lam in (LAMS if n == "Ridge" else [1e-6]) for th in [solve(G, b, lam)]),
                       key=lambda t: t[0])
            fit[(n, h)] = dict(var=best[0], lam=best[1], th=best[2])
            log("fitted", n, "h", h, "ridge", best[1], "val MSE", round(best[0], 2))
        lam, delta, v = rls_select(S, pids, fit[("Ridge", h)]["th"], h)
        fit[("RLS", h)] = dict(var=v, lam=lam, delta=delta)
        log("RLS h", h, "forgetting", lam, "delta", delta, "val MSE", round(v, 2))
    return fit


# ----------------------------------------------------------------------------- 2. apply to AZT1D
def score(y, mu, sd):
    a = E.aggregate(E.per_sample(y, np.ones((len(y), 1)), mu[:, None], sd[:, None]))
    return {m: a[m] for m in KEEP} | dict(n=a["n"])


def run_azt(fit, sc):
    patients, audit = Z.load_all(AZT)
    audit.to_csv(OUT / "17_loader_audit.csv", index=False)
    assert len(patients) == 23, f"expected the 23 people of E11, got {len(patients)}"
    rows = []
    for p in patients:
        q = p.pid
        S = dict(P={q: p}, F={q: np.nan_to_num(sc(M.features(p))).astype(np.float64)}, cgm={q: p.df.cgm.values})
        o = D.origins(p, "test", L_REQ).astype(np.int64)
        Y = D.targets(p, o); last = p.df.cgm.values[o]
        n_fit = int(np.flatnonzero(p.df.part.values == "fit")[-1]) + 1
        for j, h in enumerate(HZ):
            y = Y[:, j]; hm = h * D.DT
            for n, cols in SETS.items():                                         # population models, k = 0
                f = fit[(n, h)]
                rows.append(dict(pid=q, arm=n + "-pop", k="0", horizon_min=hm,
                                 **score(y, last + design(S["F"][q], o, cols) @ f["th"], np.full(len(o), np.sqrt(f["var"])))))
            th0 = fit[("Ridge", h)]["th"]; lam, delta = fit[("RLS", h)]["lam"], fit[("RLS", h)]["delta"]
            Xq = np.ascontiguousarray(design(S["F"][q], o, SETS["Ridge"]))
            Xf, yf, of = stream(S, q, ("fit",), h)
            Xt, yt, ot = stream(S, q, ("test",), h)
            for k in ("0", "3", "7", "14"):
                use = (of - L + 1 >= max(0, n_fit - int(k) * DAY)) & (of + h < n_fit) if k != "0" else np.zeros(len(of), bool)
                th_k = th0
                if use.any():                                                    # replay the k days, keep the final weights
                    _, th_k = rls(np.ascontiguousarray(Xf[use]), yf[use], of[use], Xq[:1], np.array([n_fit], np.int64), th0, h, lam, delta)
                online, _ = rls(np.ascontiguousarray(np.concatenate([Xf[use], Xt])), np.concatenate([yf[use], yt]),
                                np.concatenate([of[use], ot]), Xq, o, th0, h, lam, delta)
                for arm, change, var in (("RLS-frozen", Xq @ th_k, fit[("Ridge", h)]["var"]), ("RLS-online", online, fit[("RLS", h)]["var"])):
                    if arm == "RLS-frozen" and k == "0":
                        continue                                                 # identical to Ridge-pop
                    assert np.isfinite(change).all(), f"non-finite forecast {q} {arm} k={k}"
                    rows.append(dict(pid=q, arm=arm, k=k, horizon_min=hm, n_updates=int(use.sum()),
                                     **score(y, last + change, np.full(len(o), np.sqrt(var)))))
        log("done", q)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3. compare with E11
def compare(res):
    old = pd.read_csv(E11 / "11_per_patient.csv", dtype={"pid": str, "k": str})
    allr = pd.concat([old[["pid", "arm", "k", "horizon_min", "CRPS", "RMSE", "PICP95", "MPIW95", "CalErr_MAE"]],
                      res[["pid", "arm", "k", "horizon_min", "CRPS", "RMSE", "PICP95", "MPIW95", "CalErr_MAE"]]], ignore_index=True)
    allr.to_csv(OUT / "17_combined_per_patient.csv", index=False)
    med = allr.groupby(["arm", "k", "horizon_min"])[list(KEEP)].median().reset_index()
    med.to_csv(OUT / "17_summary_median.csv", index=False)
    pairs = [("k0 Ridge vs EKF", "Ridge-pop", "EKF", "0"), ("k0 Ridge vs LSTM", "Ridge-pop", "LSTM-pop", "0"),
             ("k3 RLS vs EKF", "RLS-frozen", "EKF", "3"), ("k3 RLS vs LSTM", "RLS-frozen", "LSTM-ft", "3")]
    tests = []
    for label, keep in (("all", sorted(res.pid.unique())), ("without high-dose", [q for q in sorted(res.pid.unique()) if q not in HIGH_DOSE])):
        block = []
        for name, a_arm, b_arm, k in pairs:
            for hm in HMIN:
                get = lambda arm: allr[(allr.arm == arm) & (allr.k == k) & (allr.horizon_min == hm) & allr.pid.isin(keep)].set_index("pid").CRPS.sort_index()
                a, b = get(a_arm), get(b_arm)
                assert list(a.index) == list(b.index) == keep, (name, hm)
                block.append(dict(set=label, n=len(a), comparison=name, horizon_min=hm, median_linear=a.median(), median_other=b.median(),
                                  median_diff=float(np.median(a - b)), linear_better_in=int((a < b).sum()), p=E.paired_wilcoxon(a, b)))
        p = np.array([r["p"] for r in block]); run = 0.0
        for i, jx in enumerate(np.argsort(p)):
            run = max(run, (len(p) - i) * p[jx]); block[jx]["p_holm"] = min(run, 1.0)
        tests += block
    t = pd.DataFrame(tests); t.to_csv(OUT / "17_primary_tests.csv", index=False)
    print(t.round(4).to_string(index=False))
    for hm in HMIN:
        print(f"--- median CRPS {hm} min")
        print(med[med.horizon_min == hm].pivot(index="arm", columns="k", values="CRPS").round(2).to_string())


if __name__ == "__main__":
    json.dump(dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__), open(OUT / "environment.json", "w"), indent=1)
    S, sc = load_ohio()
    fit = fit_population(S)
    pd.DataFrame([dict(model=n, horizon_min=h * D.DT, ridge=v.get("lam") if n != "RLS" else None, forgetting=v.get("lam") if n == "RLS" else None,
                       delta=v.get("delta"), val_mse=v["var"]) for (n, h), v in fit.items()]).to_csv(OUT / "17_selected.csv", index=False)
    res = run_azt(fit, sc)
    res.to_csv(OUT / "17_per_patient.csv", index=False)
    compare(res)
    log("DONE")
