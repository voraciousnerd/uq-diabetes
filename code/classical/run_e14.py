"""E14 linear baselines and RLS. Definition: runs/E14_linear/DEFINITION.md. Reads E01/E09, writes only to <out_dir>.
Usage: python run_e14.py <data_dir> <E01_run_dir> <E09_run_dir> <out_dir>
  pred/*.npz stay on Drive only (git-ignored); CSV outputs are aggregates. The little-data part resumes per patient."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import uqgluc.data as D, uqgluc.dl as M, uqgluc.evaluate as E

DATA, E01, E09, OUT = (Path(a) for a in sys.argv[1:5])
assert OUT.resolve() not in (E01.resolve(), E09.resolve()), "refusing to write into an old run"
(OUT / "pred").mkdir(parents=True, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

HZ = list(D.HORIZONS); HMIN = [h * D.DT for h in HZ]
L_REQ, L_LOPO, DAY = 36, 12, 24 * 60 // D.DT
LS, LAMS = (12, 24, 36), [10.0 ** i for i in range(-4, 5)]
FORGET, DELTAS = (1.0, 0.999, 0.998, 0.995, 0.99), (1e-4, 1e-3, 1e-2, 1e-1)
SETS = {"AR": [0], "ARX": [0, 1, 2], "Ridge": list(range(7))}       # columns of uqgluc.dl.features
KEEP = ("RMSE", "CRPS", "PICP95", "MPIW95", "CalErr_MAE", "NLL")

P = {p.pid: p for p in D.load_all(DATA)}
PIDS = sorted(P)
RAW = {q: M.features(p) for q, p in P.items()}
CGM = {q: p.df.cgm.values for q, p in P.items()}
idx = np.load(E01 / "dl" / "index.npz", allow_pickle=True)
ORG = {(s, q): idx[f"{s}_origin"][idx[f"{s}_pid"] == q].astype(np.int64) for s in ("val", "test") for q in PIDS}
for (s, q), o in ORG.items():
    assert np.array_equal(o, D.origins(P[q], s, L_REQ)), f"origins differ from E01: {q} {s}"


def scaled(pids):
    """Features of every patient, scaled with the fit split of `pids`."""
    sc = M.Scaler().fit(np.concatenate([RAW[q][P[q].df.part.values == "fit"] for q in pids]))
    return {q: np.nan_to_num(sc(RAW[q])).astype(np.float64) for q in PIDS}    # NaNs lie outside every used window


def design(F, o, L, cols):
    X = F[:, cols][o[:, None] + np.arange(-L + 1, 1)[None, :]].reshape(len(o), -1)
    return np.column_stack([np.ones(len(o)), X])


def xy(F, q, o, L, cols, h):
    return design(F[q], o, L, cols), CGM[q][o + h] - CGM[q][o]


def gram(F, pids, part, L, cols, h):
    G = b = 0
    for q in pids:
        X, y = xy(F, q, D.origins(P[q], part, L_REQ), L, cols, h)
        G, b = G + X.T @ X, b + X.T @ y
    return G, b


def solve(G, b, lam):
    pen = np.full(len(b), lam); pen[0] = 0.0                          # intercept not penalised
    return np.linalg.solve(G + np.diag(pen), b)


def mse(F, pids, th, L, cols, h):
    e = []
    for q in pids:
        X, y = xy(F, q, D.origins(P[q], "val", L_REQ), L, cols, h)
        e.append(y - X @ th)
    return float(np.mean(np.concatenate(e) ** 2))


# ----------------------------------------------------------------------------- RLS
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


def stream(F, q, parts, L, h):
    """Update pairs of the given parts, in time order."""
    o = np.concatenate([D.origins(P[q], s, L_REQ, (h,)) for s in parts]).astype(np.int64)
    X, y = xy(F, q, o, L, SETS["Ridge"], h)
    return np.ascontiguousarray(X), y, o


def rls_run(F, q, split, th0, L, h, lam, delta):
    """Online RLS from th0 over fit -> val (-> test); residuals and predicted changes at the E01 origins of `split`."""
    Xu, yu, ou = stream(F, q, ("fit", "val") if split == "val" else ("fit", "val", "test"), L, h)
    o = ORG[(split, q)]
    Xq, yq = xy(F, q, o, L, SETS["Ridge"], h)
    pred, _ = rls(Xu, yu, ou, np.ascontiguousarray(Xq), o, th0, h, lam, delta)
    assert np.isfinite(pred).all(), f"RLS diverged: {q} h={h} lam={lam} delta={delta}"
    return pred, yq - pred


def rls_select(F, pids, th0, L, h):
    """(forgetting, delta, residual variance) with the smallest pooled validation MSE over `pids`."""
    best = None
    for lam in FORGET:
        for delta in DELTAS:
            e = np.concatenate([rls_run(F, q, "val", th0, L, h, lam, delta)[1] for q in pids])
            v = float(np.mean(e ** 2))
            if best is None or v < best[2]:
                best = (lam, delta, v)
    return best


# ----------------------------------------------------------------------------- A. full-data setting
def full_setting():
    F = scaled(PIDS)
    models = ["AR", "ARX", "Ridge", "Ridge-patient", "RLS"]
    mix = {(n, s): [np.empty((sum(len(ORG[(s, q)]) for q in PIDS), len(HZ))) for _ in range(2)]
           for n in models for s in ("val", "test")}                 # [mean, sd]
    where = {(s, q): idx[f"{s}_pid"] == q for s in ("val", "test") for q in PIDS}
    chosen = []

    def put(n, s, q, j, h, change, var):
        mix[(n, s)][0][where[(s, q)], j] = CGM[q][ORG[(s, q)]] + change
        mix[(n, s)][1][where[(s, q)], j] = np.sqrt(var)

    for j, h in enumerate(HZ):
        pooled = {}
        for n, cols in SETS.items():
            best = None
            for L in LS:
                G, b = gram(F, PIDS, "fit", L, cols, h)
                for lam in (LAMS if n == "Ridge" else [1e-6]):
                    th = solve(G, b, lam); v = mse(F, PIDS, th, L, cols, h)
                    if best is None or v < best[0]:
                        best = (v, L, lam, th)
            v, L, lam, th = best; pooled[n] = best
            chosen.append(dict(model=n, pid="all", horizon_min=h * D.DT, L=L, ridge=lam, val_mse=v))
            for s in ("val", "test"):
                for q in PIDS:
                    put(n, s, q, j, h, design(F[q], ORG[(s, q)], L, cols) @ th, v)
            log("fitted", n, "h", h, "L", L, "ridge", lam)
        cols = SETS["Ridge"]
        for q in PIDS:
            best = None
            for L in LS:
                G, b = gram(F, [q], "fit", L, cols, h)
                for lam in LAMS:
                    th = solve(G, b, lam); v = mse(F, [q], th, L, cols, h)
                    if best is None or v < best[0]:
                        best = (v, L, lam, th)
            v, L, lam, th = best
            chosen.append(dict(model="Ridge-patient", pid=q, horizon_min=h * D.DT, L=L, ridge=lam, val_mse=v))
            for s in ("val", "test"):
                put("Ridge-patient", s, q, j, h, design(F[q], ORG[(s, q)], L, cols) @ th, v)
        _, L, _, th0 = pooled["Ridge"]
        lam, delta, v = rls_select(F, PIDS, th0, L, h)
        chosen.append(dict(model="RLS", pid="all", horizon_min=h * D.DT, L=L, forgetting=lam, delta=delta, val_mse=v))
        for s in ("val", "test"):
            for q in PIDS:
                put("RLS", s, q, j, h, rls_run(F, q, s, th0, L, h, lam, delta)[0], v)
        log("RLS h", h, "forgetting", lam, "delta", delta)
    pd.DataFrame(chosen).to_csv(OUT / "14_selected.csv", index=False)
    for (n, s), (mu, sd) in mix.items():
        np.savez_compressed(OUT / "pred" / f"{n}_{s}.npz", w=np.ones(mu.shape + (1,)), mu=mu[..., None], sd=sd[..., None])
    evaluate(models, mix)


def evaluate(models, mix):
    """Same scoring as code/run_eval.py: native, split conformal, ACI; overall, per patient, per glycaemic range."""
    yv, yt = idx["val_y"], idx["test_y"]; pid_te, org_te = idx["test_pid"], idx["test_origin"]
    rows, prow, srow = [], [], []
    for n in models:
        for j, h in enumerate(HZ):
            m_v, s_v = (a[:, j] for a in mix[(n, "val")]); m_t, s_t = (a[:, j] for a in mix[(n, "test")])
            y = yt[:, j]
            ps = E.per_sample(y, np.ones((len(y), 1)), m_t[:, None], s_t[:, None])
            cal = np.abs(yv[:, j] - m_v) / s_v
            cp = {lev: E.split_conformal(yv[:, j], m_v, s_v, m_t, s_t, lev)[:2] for lev in E.LEVELS}
            aci = {}
            for lev in E.LEVELS:
                l, u = np.empty(len(y)), np.empty(len(y))
                for q in PIDS:
                    k = pid_te == q
                    l[k], u[k] = E.aci(y[k], m_t[k], s_t[k], org_te[k], h, cal, lev)
                aci[lev] = (l, u)
            for variant, ints in (("", None), ("+CP", cp), ("+ACI", aci)):
                base = dict(model=n + variant, base=n, variant=variant or "native", horizon_min=h * D.DT)
                rows.append(dict(base, **E.aggregate(ps, None, ints)))
                for q in PIDS:
                    prow.append(dict(base, pid=q, **E.aggregate(ps, pid_te == q, ints)))
                for name, (a, b) in E.STRATA.items():
                    k = (y >= a) & (y < b)
                    if k.sum() >= 30:
                        srow.append(dict(base, stratum=name, **E.aggregate(ps, k, ints)))
        log("scored", n)
    pp = pd.DataFrame(prow)
    pd.DataFrame(rows).to_csv(OUT / "14_metrics_overall.csv", index=False)
    pp.to_csv(OUT / "14_metrics_per_patient.csv", index=False)
    pd.DataFrame(srow).to_csv(OUT / "14_metrics_by_stratum.csv", index=False)

    old = pd.read_csv(E01 / "06_metrics_per_patient.csv", dtype={"pid": str})
    both = pd.concat([old, pp], ignore_index=True); both["pid"] = both.pid.astype(str)
    nat = both[both.variant == "native"]
    nat.groupby(["model", "horizon_min"])[list(KEEP)].mean().reset_index().to_csv(OUT / "14_combined_summary.csv", index=False)
    tests = []
    for a, b in (("Ridge", "DeepEnsemble"), ("Ridge", "EKF"), ("RLS", "Ridge")):
        for hm in HMIN:
            get = lambda m: nat[(nat.model == m) & (nat.horizon_min == hm)].set_index("pid").CRPS.sort_index()
            x, y = get(a), get(b)
            assert list(x.index) == list(y.index) == PIDS
            tests.append(dict(comparison=f"{a} vs {b}", horizon_min=hm, CRPS_a=x.mean(), CRPS_b=y.mean(),
                              rel_diff=x.mean() / y.mean() - 1, median_diff=float(np.median(x - y)),
                              a_better_in=int((x < y).sum()), p=E.paired_wilcoxon(x, y)))
    t = pd.DataFrame(tests)
    order = np.argsort(t.p.values); adj = np.empty(len(t)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(t) - i) * t.p.values[j]); adj[j] = min(run, 1.0)
    t["p_holm"] = adj; t.to_csv(OUT / "14_primary_tests.csv", index=False)
    print(t.round(4).to_string(index=False))


# ----------------------------------------------------------------------------- B. little data (leave one patient out)
def little_data(q):
    others = [r for r in PIDS if r != q]
    F = scaled(others)
    cols, L = SETS["Ridge"], L_LOPO
    test_o = ORG[("test", q)]
    n_fit = int(np.flatnonzero(P[q].df.part.values == "fit")[-1]) + 1
    rows = []
    for h in HZ:
        G, b = gram(F, others, "fit", L, cols, h)
        v0, th0 = min(((mse(F, others, th, L, cols, h), th) for th in (solve(G, b, lam) for lam in LAMS)), key=lambda t: t[0])
        lam, delta, v_on = rls_select(F, others, th0, L, h)
        Xq = np.ascontiguousarray(design(F[q], test_o, L, cols)); y = CGM[q][test_o + h]
        Xf, yf, of = stream(F, q, ("fit",), L, h)
        Xt, yt, ot = stream(F, q, ("test",), L, h)
        for k in ("0", "3", "7", "14", "full"):
            start = 0 if k == "full" else max(0, n_fit - int(k) * DAY)
            use = (of - L + 1 >= start) & (of + h < n_fit) if k != "0" else np.zeros(len(of), bool)
            th_k = th0
            if use.any():                                             # replay the k days, keep the final weights
                _, th_k = rls(np.ascontiguousarray(Xf[use]), yf[use], of[use], Xq[:1], np.array([n_fit]), th0, h, lam, delta)
            online, _ = rls(np.ascontiguousarray(np.concatenate([Xf[use], Xt])), np.concatenate([yf[use], yt]),
                            np.concatenate([of[use], ot]), Xq, test_o, th0, h, lam, delta)
            for arm, change, var in (("RLS-frozen", Xq @ th_k, v0), ("RLS-online", online, v_on)):
                assert np.isfinite(change).all()
                mu = CGM[q][test_o] + change; sd = np.full(len(mu), np.sqrt(var))
                a = E.aggregate(E.per_sample(y, np.ones((len(y), 1)), mu[:, None], sd[:, None]))
                rows.append(dict(pid=q, arm=arm, k=k, horizon_min=h * D.DT, n=a["n"], forgetting=lam, delta=delta,
                                 n_updates=int(use.sum()), **{m: a[m] for m in KEEP}))
    return pd.DataFrame(rows)


def little_data_all():
    (OUT / "little").mkdir(exist_ok=True)
    for q in PIDS:
        f = OUT / "little" / f"{q}.csv"
        if not f.exists():
            little_data(q).to_csv(f, index=False)
            log("little data done", q)
    res = pd.concat([pd.read_csv(OUT / "little" / f"{q}.csv", dtype={"pid": str, "k": str}) for q in PIDS])
    res.to_csv(OUT / "14_little_data_per_patient.csv", index=False)
    old = pd.read_csv(E09 / "09_per_patient.csv", dtype={"pid": str, "k": str})
    both = pd.concat([old, res[old.columns]], ignore_index=True)
    both.groupby(["arm", "k", "horizon_min"])[list(KEEP)].mean().reset_index().to_csv(OUT / "14_little_data_summary.csv", index=False)


if __name__ == "__main__":
    json.dump(dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__), open(OUT / "environment.json", "w"), indent=1)
    if not (OUT / "14_primary_tests.csv").exists():
        full_setting()
    little_data_all()
    log("DONE")

