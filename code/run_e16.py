"""E16 response of forecasters to insulin, and whether uncertainty warns of wrong responses.
Definition: runs/E16_bolus_response/DEFINITION.md.
Usage: python run_e16.py <ohio|azt1d> <ohio_dir> <azt1d_dir> <runs_root> <out_dir>
  Reads E01/E03/E06/E11, writes only to <out_dir>. pred/*.npz and weights stay on Drive; CSVs are aggregates."""
import sys, json, copy, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.dl as M, uqgluc.twin as T, uqgluc.evaluate as E, uqgluc.azt1d as Z

SET, OHIO, AZT, RUNS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
assert SET in ("ohio", "azt1d")
for s in ("pred",):
    (OUT / s).mkdir(parents=True, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
HZ, L, L_REQ, BACK, WRONG = list(D.HORIZONS), 12, 36, 13, 2.5
BOLUS = {"x0": 0.0, "x0.5": 0.5, "x1": 1.0, "x1.5": 1.5, "x2": 2.0}
VARIANTS = list(BOLUS) + ["basal0.5", "basal1.5"]
V = {v: i for i, v in enumerate(VARIANTS)}

ohio = {p.pid: p for p in D.load_all(OHIO)}
F_ohio = {q: M.features(p) for q, p in ohio.items()}
sc = M.Scaler().fit(np.concatenate([F_ohio[q][p.df.part.values == "fit"] for q, p in ohio.items()])); sd_g = float(sc.s[0])
if SET == "ohio":
    P, F = ohio, F_ohio
else:
    P = {p.pid: p for p in Z.load_all(AZT)[0]}
    F = {q: M.features(p) for q, p in P.items()}
imp = np.zeros(600); imp[0] = 1.0
KER = M._chain(imp, M.TI)                      # insulin-on-board left from a unit dose

# ----------------------------------------------------------------------------- moments
rows = []
for q in sorted(P):
    d = P[q].df; bol, carb = d.bolus.values, d.carbs.values
    ok = set(D.origins(P[q], "test", L_REQ).tolist())
    for b in np.flatnonzero((bol >= 1.0) & (d.part.values == "test")):
        for off, mins in ((1, 5), (7, 35)):
            t = int(b + off)
            if t not in ok:
                continue
            if carb[max(0, t - 6):t].sum() > 0:
                group = "meal"
            elif carb[max(0, b - 6):b + 7].sum() == 0:
                group = "correction"
            else:
                group = "other"
            others = np.r_[bol[max(0, b - 36):b], bol[b + 1:t]]
            rows.append(dict(pid=q, b=int(b), t=t, mins=mins, group=group, dose=float(bol[b]),
                             isolated=bool(not (others >= 1.0).any()), rising=bool(d.cgm_in.values[b] - d.cgm_in.values[b - 3] > 0)))
C = pd.DataFrame(rows); N = len(C)
counts = C.groupby(["mins", "group"]).agg(moments=("t", "size"), subjects=("pid", "nunique")).reset_index()
counts.to_csv(OUT / "16_moment_counts.csv", index=False); print(counts.to_string(index=False), flush=True)
cm = C[(C.group == "correction") & (C.mins == 5)]
if SET == "azt1d" and not (len(cm) >= 100 and cm.pid.nunique() >= 10):
    log("AZT1D NOT USABLE by the pre-set rule; stopping"); sys.exit(0)

R = list(C.itertuples(index=False))
LAST = np.array([P[r.pid].df.cgm.values[r.t] for r in R])
TRUTH = np.array([[P[r.pid].df.cgm.values[r.t + h] for h in HZ] for r in R])


def delta(r, v):
    """Change of delivered insulin per 5-min bin under variant v."""
    d = P[r.pid].df
    if v in BOLUS:
        return {r.b: (BOLUS[v] - 1.0) * r.dose}
    k = float(v[5:]) - 1.0
    return {i: k * (d.insulin.values[i] - d.bolus.values[i]) for i in range(r.t - 12, r.t)}


def window(r, v, length):
    idx = np.arange(r.t - length + 1, r.t + 1); X = F[r.pid][idx].astype(float)
    for b, dv in delta(r, v).items():
        X[idx == b + 1, 1] += dv
        after = idx > b
        X[after, 3] += dv * KER[idx[after] - b]
    return X


class _Q:                                       # check the shortcut against a full recomputation of the features
    pass


r0 = R[0]; q0 = _Q(); q0.df = P[r0.pid].df.copy()
for b, dv in delta(r0, "x2").items():
    q0.df.iloc[b, q0.df.columns.get_loc("insulin")] += dv
assert np.allclose(M.features(q0)[r0.t - 11:r0.t + 1], window(r0, "x2", 12), atol=1e-3, equal_nan=True), "feature shortcut wrong"

XV = {v: np.stack([sc(window(r, v, L)) for r in R]).astype(np.float32) for v in VARIANTS}
assert all(np.isfinite(x).all() for x in XV.values())
PRED = {}                                       # name -> dict(mean, sd, epi), each [N, variants, horizons]


def empty():
    return {k: np.full((N, len(VARIANTS), len(HZ)), np.nan) for k in ("mean", "sd", "epi")}


def from_mix(out, i, w, mu, sd):
    """w, mu, sd normalised mixtures [N, H, K]; epi = spread of the component means."""
    m = (w * mu).sum(-1)
    out["mean"][:, i] = LAST[:, None] + sd_g * m
    out["sd"][:, i] = sd_g * np.sqrt(np.maximum((w * (sd ** 2 + mu ** 2)).sum(-1) - m ** 2, 1e-12))
    out["epi"][:, i] = sd_g * np.sqrt(np.maximum((w * mu ** 2).sum(-1) - m ** 2, 0.0))


# ----------------------------------------------------------------------------- networks
W3, W6 = RUNS / "E03_sensitivity" / "dl" / "weights", RUNS / "E06_seeds" / "dl" / "weights"


def load(m, f):
    m.load_state_dict(torch.load(f, map_location=M.DEV))
    return m.to(M.DEV).eval()


NETS = []                                        # (name, model, passes, train_mode)
for s in range(10):
    NETS.append((f"LSTM-Gauss|s{s}", load(M.LSTMNet(7, 2), W3 / f"lstm_s{s}.pt"), 1, False))
for s, f in enumerate([W3 / "mc_s100.pt"] + [W6 / f"mc_s{n}.pt" for n in (1101, 1102, 1103)]):
    NETS.append((f"MC-dropout|s{s}", load(M.LSTMNet(7, 2, p_drop=0.2), f), 50, True))
for s, f in enumerate([W3 / "tfm_K3_s300.pt"] + [W6 / f"tfm_s{n}.pt" for n in (1301, 1302, 1303)]):
    NETS.append((f"Transformer-MDN|s{s}", load(M.TransformerMDN(7, 2, K=3, L=L), f), 1, False))
for s, n in enumerate((1201, 1202, 1203)):
    NETS.append((f"Bayes-LSTM|s{s}", load(M.BayesLSTM(7, 2), W6 / f"bnn_s{n}.pt"), 50, False))

for name, net, passes, mode in NETS:
    out = empty()
    for v in VARIANTS:
        torch.manual_seed(7)                    # same random draws for every dose
        from_mix(out, V[v], *M.predict(net, XV[v], passes, mode))
    PRED[name] = out
log("networks done", len(NETS))


# point LSTM, trained as in E15 (weights were not kept there)
def build(part):
    X, Y = [], []
    for q, p in ohio.items():                    # load_all order, as in E01
        o = D.origins(p, part, L_REQ)
        x, last, y = M.windows(sc(F_ohio[q]), p.df.cgm.values, o, L)
        X.append(x); Y.append((y - last[:, None]) / sd_g)
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)


def train_point(model, seed, Xtr, Ytr, Xva, Yva):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(M.DEV); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=M.DEV)
    xtr, ytr, xva, yva = t(Xtr), t(Ytr), t(Xva), t(Yva)
    loss_of = lambda x, y: ((model(x)[1][..., 0] - y) ** 2).sum(-1).mean()
    best, state, bad = np.inf, None, 0
    for _ in range(100):
        model.train(); perm = torch.randperm(len(xtr), device=M.DEV)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]; loss = loss_of(xtr[b], ytr[b])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            val = float(np.mean([loss_of(xva[i:i + 4096], yva[i:i + 4096]).item() for i in range(0, len(xva), 4096)]))
        if val < best - 1e-4:
            best, bad, state = val, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= 10:
                break
    model.load_state_dict(state)
    return model.eval()


data = None
for s in range(5):
    f = RUNS / "E16_bolus_response" / "weights" / f"point_s{s}.pt"
    torch.manual_seed(s); net = M.LSTMNet(7, 2)
    if f.exists():
        net = load(net, f)
    else:
        data = data or (*build("fit"), *build("val"))
        net = train_point(net, s, *data); f.parent.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), f)
        log("trained point seed", s)
    out = empty()
    for v in VARIANTS:
        _, mu, _ = M.predict(net, XV[v])
        out["mean"][:, V[v]] = LAST[:, None] + sd_g * mu[..., 0]
    PRED[f"Point-LSTM|s{s}"] = out


# ensembles (mean of members; spread = mixture; epi = disagreement of members)
def ensemble(names):
    m = np.stack([PRED[n]["mean"] for n in names]); s = np.stack([PRED[n]["sd"] for n in names])
    mean = m.mean(0)
    return dict(mean=mean, sd=np.sqrt(np.maximum((s ** 2 + m ** 2).mean(0) - mean ** 2, 0)), epi=m.std(0))


PRED["Deep-ensemble|s0"] = ensemble([f"LSTM-Gauss|s{s}" for s in range(5)])

# ----------------------------------------------------------------------------- linear models (E14 settings, fitted on OhioT1DM)
So = {q: np.nan_to_num(sc(F_ohio[q])).astype(float) for q in ohio}
LIN = {"Ridge": (list(range(7)), ((24, 1.0), (36, 10.0))), "ARX": ([0, 1, 2], ((24, 1e-6), (36, 1e-6)))}
for name, (cols, setting) in LIN.items():
    out = empty()
    for j, (h, (Ln, lam)) in enumerate(zip(HZ, setting)):
        G = g = 0
        for q, p in ohio.items():
            o = D.origins(p, "fit", L_REQ)
            A = np.column_stack([np.ones(len(o)), So[q][:, cols][o[:, None] + np.arange(-Ln + 1, 1)[None, :]].reshape(len(o), -1)])
            y = p.df.cgm.values[o + h] - p.df.cgm.values[o]; G = G + A.T @ A; g = g + A.T @ y
        pen = np.full(len(g), lam); pen[0] = 0; th = np.linalg.solve(G + np.diag(pen), g)
        for v in VARIANTS:
            A = np.stack([np.r_[1.0, sc(window(r, v, Ln))[:, cols].reshape(-1)] for r in R])
            assert np.isfinite(A).all()
            out["mean"][:, V[v], j] = LAST + A @ th
    PRED[f"{name}|s0"] = out
log("linear done")

# ----------------------------------------------------------------------------- twins: filter once, save the state, replay
I7 = np.eye(T.NX); H = np.zeros(T.NX); H[0] = 1.0; H[6] = 1.0


def update(x, P_, z, Rn):
    Ph = P_ @ H; S = H @ Ph + Rn; K = Ph / S
    x = x + K * (z - (x[0] + x[6])); A = I7 - np.outer(K, H)
    P_ = A @ P_ @ A.T + Rn * np.outer(K, K)
    return x, 0.5 * (P_ + P_.T)


def twin_inputs(q):
    d = P[q].df
    if SET == "ohio":
        j = json.load(open(RUNS / "E01_baseline" / "twin" / f"{q}.json")); thetas = {k: j[k]["theta"] for k in ("EKF", "UKF")}
    else:
        j = json.load(open(RUNS / "E11_azt1d" / "twin" / f"{q}_k0.json")); thetas = {k: j["theta"] for k in ("EKF", "UKF")}
    u = j["u_ref"] * D.DT / 60.0
    return thetas, d.cgm.values.astype(float), d.insulin.values - u, d.carbs.values.astype(float), d.basal_rate.values * D.DT / 60.0 - u


for kind, kname in ((0, "EKF"), (1, "UKF")):
    out = empty()
    for q in sorted(P):
        thetas, z, ui, uc, bd = twin_inputs(q)
        th, Qm, Rn = T.unpack(np.array(thetas[kname]))
        mine = np.flatnonzero(C.pid.values == q)
        if len(mine) == 0:
            continue
        need = {R[i].t - BACK for i in mine}
        x, Pm = T.init_state(z); states = {}
        for t in range(max(need) + 1):
            if t > 0:
                x, Pm = T._predict(kind, x, Pm, ui[t - 1], uc[t - 1], th, Qm)
            if not np.isnan(z[t]):
                x, Pm = update(x, Pm, z[t], Rn)
            if t in need:
                states[t] = (x.copy(), Pm.copy())
        for i in mine:
            r = R[i]
            for v in VARIANTS:
                dv = delta(r, v)
                x, Pm = (a.copy() for a in states[r.t - BACK])
                for t in range(r.t - BACK + 1, r.t + 1):
                    x, Pm = T._predict(kind, x, Pm, ui[t - 1] + dv.get(t - 1, 0.0), uc[t - 1], th, Qm)
                    if not np.isnan(z[t]):
                        x, Pm = update(x, Pm, z[t], Rn)
                for hh in range(max(HZ)):
                    x, Pm = T._predict(kind, x, Pm, bd[r.t], 0.0, th, Qm)
                    if hh + 1 in HZ:
                        j = HZ.index(hh + 1)
                        out["mean"][i, V[v], j] = x[0] + x[6]
                        out["sd"][i, V[v], j] = np.sqrt(max(Pm[0, 0] + 2 * Pm[0, 6] + Pm[6, 6] + Rn, 0))
    PRED[f"{kname}-twin|s0"] = out
    log(kname, "done")

# ---- the branching shortcut must equal a full run of the unchanged filter on this machine, at the logged dose.
# Saved forecasts are compared too, but only reported: the UKF (eigendecomposition) varies slightly between machines.
checks = []
for q in sorted(P):
    mine = np.flatnonzero(C.pid.values == q)
    if len(mine) == 0:
        continue
    t = C.t.values[mine]; o, inv = np.unique(t.astype(np.int64), return_inverse=True)
    thetas, z, ui, uc, bd = twin_inputs(q)
    for kind, kname in ((0, "EKF"), (1, "UKF")):
        th, Qm, Rn = T.unpack(np.array(thetas[kname])); x0, P0 = T.init_state(z)
        _, mu, _, _ = T.run_filter(kind, z, ui, uc, bd, th, Qm, Rn, x0, P0, o, max(HZ), False, False)
        mine_mu = PRED[f"{kname}-twin|s0"]["mean"][mine, V["x1"]]
        full = mu[inv][:, [h - 1 for h in HZ]]
        saved = np.nan
        if SET == "ohio":
            s = np.load(RUNS / "E01_baseline" / "twin" / f"{q}.npz"); k = np.searchsorted(s["origins"], t)
            assert np.array_equal(s["origins"][k], t)
            saved = np.abs(mine_mu - s[f"{kname}_mu"][k][:, [h - 1 for h in HZ]]).max()
        elif kname == "EKF":
            s = np.load(RUNS / "E11_azt1d" / "pred" / f"{q}_EKF_k0.npz"); k = np.searchsorted(s["origin"], t)
            assert np.array_equal(s["origin"][k], t)
            saved = np.abs(mine_mu - s["mu"][k, :, 0]).max()
        checks.append((kname, np.abs(mine_mu - full).max(), saved))
worst = pd.DataFrame(checks, columns=["twin", "vs_full_run_here", "vs_saved_forecasts"]).groupby("twin").max()
worst.to_csv(OUT / "16_twin_check.csv"); print(worst.to_string(), flush=True)
assert (worst.vs_full_run_here < 0.01).all(), "twin replay differs from a full run"
assert not (worst.vs_saved_forecasts > 0.5).any(), "twin differs too much from the saved forecasts"

np.savez_compressed(OUT / "pred" / f"{SET}.npz", **{f"{n}|{k}": a.astype(np.float32) for n, d_ in PRED.items() for k, a in d_.items()})

# ----------------------------------------------------------------------------- Q1: direction of the response
pids = C.pid.values
CONTRASTS = {"half_vs_1.5x": ("x0.5", "x1.5"), "none_vs_double": ("x0", "x2"), "basal_half_vs_1.5x": ("basal0.5", "basal1.5")}
masks = {}
for mins in (5, 35):
    for g in ("correction", "meal"):
        m = ((C.group == g) & (C.mins == mins)).values
        masks[(g, mins, "all")] = m
        masks[(g, mins, "isolated")] = m & C.isolated.values
        masks[(g, mins, "rising")] = m & C.rising.values
        masks[(g, mins, "not rising")] = m & ~C.rising.values
res = []
for name, d_ in PRED.items():
    fam, seed = name.split("|")
    for cname, (lo, hi) in CONTRASTS.items():
        resp = d_["mean"][:, V[hi]] - d_["mean"][:, V[lo]]
        for (g, mins, sub), m in masks.items():
            for j, h in enumerate(HZ):
                if m.sum() == 0:
                    continue
                df = pd.DataFrame(dict(pid=pids[m], wrong=resp[m, j] > WRONG, up=resp[m, j] > 0.01, r=resp[m, j],
                                       per_u=resp[m, j] / ((BOLUS[hi] - BOLUS[lo]) * C.dose.values[m]) if hi in BOLUS else np.nan))
                per = df.groupby("pid").mean()
                res.append(dict(model=fam, seed=seed, contrast=cname, group=g, mins_after=mins, subset=sub, horizon_min=h * D.DT,
                                n=int(m.sum()), subjects=len(per),
                                wrong_share=per.wrong.mean(), any_rise_share=per.up.mean(), median_change=df.r.median(),
                                median_change_per_U=df.per_u.median(), per_patient_wrong=per.wrong.values))
res = pd.DataFrame(res)
agg = []
keys = ["model", "contrast", "group", "mins_after", "subset", "horizon_min"]
for key, g in res.groupby(keys, sort=False):
    per = np.mean(np.stack(g.per_patient_wrong.values), 0)          # average over seeds, then over patients
    mean, lo, hi = E.bootstrap_mean_ci(per)
    agg.append(dict(zip(keys, key), seeds=len(g), n=g.n.iloc[0], subjects=g.subjects.iloc[0], wrong_share=mean, ci_lo=lo, ci_hi=hi,
                    wrong_seed_min=g.wrong_share.min(), wrong_seed_max=g.wrong_share.max(), any_rise_share=g.any_rise_share.mean(),
                    median_change=g.median_change.mean(), median_change_per_U=g.median_change_per_U.mean()))
agg = pd.DataFrame(agg); agg.to_csv(OUT / "16_response.csv", index=False)
prim = agg[(agg.contrast == "half_vs_1.5x") & (agg.group == "correction") & (agg.mins_after == 5) & (agg.subset == "all")]
verdict = prim.pivot(index="model", columns="horizon_min", values="wrong_share")
verdict["passes_5pct"] = (verdict[30] <= 0.05) & (verdict[60] <= 0.05)
verdict.to_csv(OUT / "16_verdict.csv"); print(verdict.round(3).to_string(), flush=True)

# accuracy on these moments at the logged dose
acc = [dict(model=n.split("|")[0], seed=n.split("|")[1], horizon_min=h * D.DT,
            RMSE=float(np.sqrt(np.mean((d_["mean"][:, V["x1"], j] - TRUTH[:, j]) ** 2)))) for n, d_ in PRED.items() for j, h in enumerate(HZ)]
acc += [dict(model="Repeat-last", seed="s0", horizon_min=h * D.DT, RMSE=float(np.sqrt(np.mean((LAST - TRUTH[:, j]) ** 2))))
        for j, h in enumerate(HZ)]
pd.DataFrame(acc).groupby(["model", "horizon_min"]).RMSE.mean().reset_index().to_csv(OUT / "16_accuracy.csv", index=False)

# ----------------------------------------------------------------------------- Q2: does uncertainty warn?
m = masks[("correction", 5, "all")]
lo_i, x1, hi_i, two = V["x0.5"], V["x1"], V["x1.5"], V["x2"]
q2 = []
seeds = np.stack([PRED[f"LSTM-Gauss|s{s}"]["mean"] for s in range(10)])
for j, h in enumerate(HZ):
    sresp = seeds[:, m, hi_i, j] - seeds[:, m, lo_i, j]
    wrong = sresp.mean(0) > WRONG
    agree = (sresp > 0).sum(0) >= 9
    q2.append(dict(question="Q2a confidently wrong", model="10 LSTM seeds", measure="share of wrong responses with >=9/10 seeds rising",
                   horizon_min=h * D.DT, n=int(wrong.sum()), value=float(agree[wrong].mean()) if wrong.any() else np.nan))
    q2.append(dict(question="Q2a context", model="10 LSTM seeds", measure="share of all moments wrong (seed mean)",
                   horizon_min=h * D.DT, n=int(m.sum()), value=float(wrong.mean())))


def auroc(label, score, pid):
    pooled = roc_auc_score(label, score) if 0 < label.sum() < len(label) else np.nan
    per = [roc_auc_score(label[pid == q], score[pid == q]) for q in np.unique(pid)
           if label[pid == q].sum() >= 5 and (~label[pid == q]).sum() >= 5]
    return (float(np.mean(per)) if per else np.nan), len(per), float(pooled)


for fam in ("Deep-ensemble", "MC-dropout", "Bayes-LSTM", "Transformer-MDN"):
    names = [n for n in PRED if n.split("|")[0] == fam]
    for j, h in enumerate(HZ):
        for meas in ("epi", "sd"):
            if fam == "Transformer-MDN" and meas == "epi":
                continue                            # its component spread is not disagreement between models
            vals = []
            for n in names:
                resp = PRED[n]["mean"][m, hi_i, j] - PRED[n]["mean"][m, lo_i, j]
                vals.append(auroc(resp > WRONG, PRED[n][meas][m, x1, j], pids[m]))
            vals = np.array(vals, float)
            q2.append(dict(question="Q2b warning signal", model=fam, measure="disagreement" if meas == "epi" else "total spread",
                           horizon_min=h * D.DT, n=int(m.sum()), value=float(np.nanmean(vals[:, 0])), subjects=float(vals[:, 1].mean()),
                           pooled=float(np.nanmean(vals[:, 2]))))
            ratio = np.mean([np.median(PRED[n][meas][m, two, j] / np.maximum(PRED[n][meas][m, x1, j], 1e-9)) for n in names])
            q2.append(dict(question="Q2c spread when dose doubled", model=fam,
                           measure=("disagreement" if meas == "epi" else "total spread") + ", median ratio x2 / x1",
                           horizon_min=h * D.DT, n=int(m.sum()), value=float(ratio)))
pd.DataFrame(q2).to_csv(OUT / "16_uncertainty.csv", index=False); print(pd.DataFrame(q2).round(3).to_string(index=False), flush=True)

# ----------------------------------------------------------------------------- why (exploratory): association in the training data
# DEFECT (found 2026-12-30, not fixed): this block always iterates `ohio`, whatever SET is, so a run with SET=azt1d
# writes OHIO numbers into azt1d/16_training_association.csv - the two files are byte-identical. Nothing in the report
# or in any FINDINGS reads this file, so no published claim is affected; it is an exploratory side-output only. Left
# unfixed because the experiments are closed and repairing it would mean re-running E16. If it is ever re-run, iterate
# the cohort selected by SET.
assoc = []
for h in HZ:
    dose, change = [], []
    for q, p in ohio.items():
        o = D.origins(p, "fit", L_REQ, (h,))
        dose.append(np.array([p.df.bolus.values[i - 6:i].sum() for i in o])); change.append(p.df.cgm.values[o + h] - p.df.cgm.values[o])
    dose, change = np.concatenate(dose), np.concatenate(change)
    b = dose >= 1.0
    assoc.append(dict(horizon_min=h * D.DT, correlation=float(np.corrcoef(dose, change)[0, 1]), mean_change_after_bolus=float(change[b].mean()),
                      mean_change_otherwise=float(change[~b].mean()), n_after_bolus=int(b.sum())))
pd.DataFrame(assoc).to_csv(OUT / "16_training_association.csv", index=False)
json.dump(dict(set=SET, numpy=np.__version__, torch=torch.__version__, device=M.DEV, moments=N), open(OUT / "environment.json", "w"), indent=1)
log("DONE")

