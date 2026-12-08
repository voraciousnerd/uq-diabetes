"""Evaluate every model of a run on the IDENTICAL test origins: accuracy, UQ, conformal (split + ACI), strata,
per-patient, bootstrap CIs, Wilcoxon tests, cost, figures.
Usage: python run_eval.py <data_dir> <run_dir> [twin_dir] [twin_names] [dl_dir]
  DL models are discovered from dl_dir (default <run_dir>/dl)/*_test.npz; twins from twin_dir (default <run_dir>/twin).
  dl_dir lets a twin-only experiment (E05) be scored against the E01 baselines on the identical origins."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.evaluate as E, uqgluc.assemble as A

DATA, RUN = Path(sys.argv[1]), Path(sys.argv[2]); FIG = RUN / "figures"; FIG.mkdir(exist_ok=True)
TWIN = Path(sys.argv[3]) if len(sys.argv) > 3 else RUN / "twin"
TWIN_NAMES = sys.argv[4].split(",") if len(sys.argv) > 4 else ["EKF", "UKF"]
DL_DIR = Path(sys.argv[5]) if len(sys.argv) > 5 else None
HZ = list(D.HORIZONS); HMIN = [h * D.DT for h in HZ]
S = A.load(DATA, RUN, TWIN, TWIN_NAMES, DL_DIR)
P, idx, Y, mix, MODELS, HAS_TWIN = S["P"], S["idx"], S["Y"], S["mix"], S["models"], S["has_twin"]
DL_MODELS = [m for m in MODELS if m != "Persistence" and m not in TWIN_NAMES]
print("models:", MODELS, flush=True)

# ------------------------------------------------------------------ scoring
rows, prow, srow, pits = [], [], [], {}
pid_te, org_te = idx["test_pid"], idx["test_origin"]
PMASK = {pid: pid_te == pid for pid in np.unique(pid_te)}
for n in MODELS:
    for j, hm in enumerate(HMIN):
        sl = lambda a: a[:, j] if a.ndim == 2 else a[:, j, :]
        wv, mv, sv = (sl(a) for a in mix[(n, "val")]); wt, mt, st = (sl(a) for a in mix[(n, "test")])
        yv, yt = Y["val"][:, j], Y["test"][:, j]
        m_v, v_v = E.moments(wv, mv, sv)
        ps = E.per_sample(yt, wt, mt, st); m_t, s_t = ps["m"], ps["sd"]
        pits[(n, hm)] = ps["pit"]
        cp = {lev: E.split_conformal(yv, m_v, np.sqrt(v_v), m_t, s_t, lev)[:2] for lev in E.LEVELS}   # D19, D33
        cal_scores = np.abs(yv - m_v) / np.sqrt(v_v)
        aci = {}
        for lev in E.LEVELS:
            l = np.empty(len(yt)); u = np.empty(len(yt))
            for pid, m in PMASK.items():
                l[m], u[m] = E.aci(yt[m], m_t[m], s_t[m], org_te[m], HZ[j], cal_scores, lev)
            aci[lev] = (l, u)
        smask = {s: (yt >= a) & (yt < b) for s, (a, b) in E.STRATA.items()}
        for variant, ints in (("", None), ("+CP", cp), ("+ACI", aci)):
            base = dict(model=n + variant, base=n, variant=variant or "native", horizon_min=hm)
            rows.append(dict(base, **E.aggregate(ps, None, ints)))
            for pid, m in PMASK.items():
                prow.append(dict(base, pid=pid, cohort=P[pid].cohort, **E.aggregate(ps, m, ints)))
            for sname, m in smask.items():
                if m.sum() >= 30:
                    srow.append(dict(base, stratum=sname, **E.aggregate(ps, m, ints)))
    print("scored", n, flush=True)

ov, pp, st_ = pd.DataFrame(rows), pd.DataFrame(prow), pd.DataFrame(srow)
ov.to_csv(RUN / "06_metrics_overall.csv", index=False); pp.to_csv(RUN / "06_metrics_per_patient.csv", index=False)
st_.to_csv(RUN / "06_metrics_by_stratum.csv", index=False)

# ------------------------------------------------------------------ statistics: patient-level bootstrap + Wilcoxon (D22)
ci = []
for (n, hm), g in pp.groupby(["model", "horizon_min"]):
    for met in ["RMSE", "MAE", "CRPS", "NLL", "PICP95", "MPIW95", "IS95", "CalErr_MAE"]:
        mean, lo, hi = E.bootstrap_mean_ci(g[met].values)
        ci.append(dict(model=n, horizon_min=hm, metric=met, mean=mean, ci_lo=lo, ci_hi=hi))
pd.DataFrame(ci).to_csv(RUN / "06_bootstrap_ci.csv", index=False)
wil = []
nat = pp[pp.variant == "native"]
for hm in HMIN:
    for met in ["RMSE", "CRPS", "NLL", "IS95"]:
        piv = nat[nat.horizon_min == hm].pivot(index="pid", columns="model", values=met)
        for i, a in enumerate(MODELS):
            for b in MODELS[i + 1:]:
                wil.append(dict(horizon_min=hm, metric=met, model_a=a, model_b=b, median_diff=float(np.median(piv[a] - piv[b])),
                                a_better_in=int((piv[a] < piv[b]).sum()), p_value=E.paired_wilcoxon(piv[a], piv[b])))
pd.DataFrame(wil).to_csv(RUN / "06_wilcoxon.csv", index=False)

# ------------------------------------------------------------------ cost table (D23)
cost = []
if HAS_TWIN:
    for pid in P:
        t = json.load(open(S["twin"] / f"{pid}.json"))
        for n in TWIN_NAMES:
            if n in t:
                cost.append(dict(model=n, pid=pid, n_params=9, train_s=t[n]["fit_s"], step_ms=t[n]["step_ms"], forecast_ms=t[n]["forecast_ms"]))
dlm = json.load(open(S["dl"] / "models.json"))
for n in DL_MODELS:
    cost.append(dict(model=n, pid="global", n_params=dlm[n]["n_params"], train_s=dlm[n].get("train_s"),
                     lat_cpu_ms=dlm[n]["lat_cpu_ms"], lat_gpu_ms=dlm[n]["lat_gpu_ms"]))
pd.DataFrame(cost).to_csv(RUN / "06_cost.csv", index=False)

# ------------------------------------------------------------------ twin health: innovations ~ white N(0,1)?
if HAS_TWIN:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    hl = []
    for pid, p in P.items():
        z = np.load(S["twin"] / f"{pid}.npz"); te = p.df.part.values == "test"
        for n in TWIN_NAMES:
            if f"{n}_innov" not in z: continue
            inn = z[f"{n}_innov"][te]; inn = inn[~np.isnan(inn)]
            lb = acorr_ljungbox(inn, lags=[12], return_df=True)
            hl.append(dict(model=n, pid=pid, innov_mean=inn.mean(), innov_sd=inn.std(), lag1_acf=np.corrcoef(inn[:-1], inn[1:])[0, 1],
                           ljungbox_p_lag12=float(lb.lb_pvalue.iloc[0])))
    pd.DataFrame(hl).to_csv(RUN / "06_twin_innovations.csv", index=False)

# ------------------------------------------------------------------ figures
C = dict(zip(MODELS, plt.cm.tab20(np.linspace(0, 1, max(len(MODELS), 2)))))
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, hm in zip(axs, HMIN):
    for n in MODELS:
        ax.plot(E.GRID, [(pits[(n, hm)] <= g).mean() for g in E.GRID], "o-", ms=3, label=n, c=C[n])
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set(title=f"Reliability (PIT), {hm} min", xlabel="nominal quantile level", ylabel="observed frequency")
axs[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "06_reliability.png", dpi=130); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, hm in zip(axs, HMIN):
    for _, r in ov[ov.horizon_min == hm].iterrows():
        ax.scatter(r.MPIW95, r.PICP95, marker={"native": "o", "+CP": "s", "+ACI": "^"}[r.variant], color=C[r.base], s=50)
    ax.axhline(.95, c="k", ls="--", lw=1); ax.set(title=f"95% coverage vs width, {hm} min (o native, ■ CP, ▲ ACI)",
                                                   xlabel="MPIW95 (mg/dL)", ylabel="PICP95")
for n in MODELS: axs[1].scatter([], [], color=C[n], label=n)
axs[1].legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "06_coverage_width.png", dpi=130); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, hm in zip(axs, HMIN):
    g = st_[(st_.horizon_min == hm) & (st_.variant == "native")].pivot(index="stratum", columns="base", values="PICP95")
    g = g.reindex([s for s in E.STRATA if s in g.index])[MODELS]
    g.plot.bar(ax=ax, color=[C[n] for n in MODELS], legend=False, width=.85); ax.axhline(.95, c="k", ls="--", lw=1)
    ax.set(title=f"95% coverage by glycaemic range (native), {hm} min", ylabel="PICP95", ylim=(0, 1.02))
axs[1].legend(fontsize=6, ncol=2); plt.tight_layout(); plt.savefig(FIG / "06_coverage_by_stratum.png", dpi=130); plt.close()

pid0 = sorted(P)[0]; m = np.flatnonzero(pid_te == pid0)[:288]
show = [n for n in ["EKF", "UKF", "DeepEnsemble", "Transformer-MDN"] if n in MODELS] or MODELS[:4]
fig, axs = plt.subplots(len(show), 1, figsize=(13, 2.6 * len(show)), sharex=True)
for ax, n in zip(np.atleast_1d(axs), show):
    w, mu, sd = (a[m, -1] for a in mix[(n, "test")])
    mm, vv = E.moments(w, mu, sd); lo, hi = E.quantile(w, mu, sd, .025), E.quantile(w, mu, sd, .975)
    t = P[pid0].df.index[org_te[m] + HZ[-1]]
    ax.fill_between(t, lo, hi, alpha=.3, color=C[n]); ax.plot(t, mm, c=C[n], lw=1); ax.plot(t, Y["test"][m, -1], "k.", ms=2)
    ax.axhline(70, c="r", lw=.6); ax.axhline(180, c="orange", lw=.6); ax.set_title(f"{n}: 60-min forecast, 95% PI, patient {pid0}", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "06_example_forecasts.png", dpi=130); plt.close()
print("DONE")

