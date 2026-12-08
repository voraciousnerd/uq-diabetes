"""Builds the figures and LaTeX tables of the paper-style report from the saved CSV/JSON results in ../../runs.
Nothing is recomputed: this script only reads results files (aggregate metrics, fitted twin parameters) and plots/formats them."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = Path(__file__).resolve().parents[2] / "runs"; OUT = Path(__file__).resolve().parent; FIG = OUT / "figs"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
COL = {"Persistence": "#8c8c8c", "EKF": "#d95f02", "UKF": "#f0a35e", "LSTM-Gauss": "#1b6ca8", "MC-Dropout": "#5aa9e6",
       "DeepEnsemble": "#0b3c5d", "BNN-BBB": "#7b6fb0", "Transformer-MDN": "#2a9d8f"}
ORDER = ["Persistence", "EKF", "UKF", "LSTM-Gauss", "MC-Dropout", "DeepEnsemble", "BNN-BBB", "Transformer-MDN"]
LAB = {"DeepEnsemble": "Deep ens.", "Transformer-MDN": "Transformer", "LSTM-Gauss": "LSTM", "MC-Dropout": "MC-dropout", "BNN-BBB": "BNN"}
lab = lambda m: LAB.get(m, m)

ov = pd.read_csv(R / "E01_baseline/06_metrics_overall.csv"); ov = ov[ov.variant == "native"]
ci = pd.read_csv(R / "E01_baseline/06_bootstrap_ci.csv"); ci = ci[~ci.model.str.contains(r"\+")]
hy = pd.read_csv(R / "E01_baseline/06h_hypo_summary.csv")
pp = pd.read_csv(R / "E01_baseline/06_metrics_per_patient.csv"); pp = pp[pp.variant == "native"]

# ---------------------------------------------------------------- Fig 1: study design
fig, ax = plt.subplots(figsize=(7.6, 3.9)); ax.axis("off"); ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.30, 1.0)
def box(x, y, w, h, t, c="#eef3f8", ec="#34495e", fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.02", fc=c, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
arr = lambda p, q: ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", color="#34495e", lw=1))
box(0.00, 0.38, 0.17, 0.34, "OhioT1DM\n12 patients\nCGM, insulin,\ncarbohydrates", "#fdf1d8")
box(0.22, 0.38, 0.22, 0.34, "Protocol\n5-min grid\npast-only inputs\nchronological split\nidentical forecast\norigins", "#eef3f8")
box(0.52, 0.72, 0.26, 0.24, "Digital twin\n(Bergman + Hovorka)\nEKF / UKF, MAP per patient", "#fbe3d0")
box(0.52, 0.40, 0.26, 0.24, "Probabilistic deep learning\nLSTM, MC-dropout, ensemble,\nBNN, Transformer-MDN", "#d6e8f5", fs=6.5)
box(0.52, 0.12, 0.26, 0.20, "Baseline\npersistence", "#e6e6e6")
box(0.84, 0.38, 0.16, 0.34, "Predictive\ndistribution\nat 30 / 60 min", "#e3f1e6")
box(0.22, -0.28, 0.78, 0.30, "Evaluation (E01--E07): RMSE, CRPS, NLL, calibration, coverage,\nhypoglycaemia alarm metrics, cost; patient-level bootstrap;\nsplit-conformal and adaptive conformal calibration", "#f4f4f4", fs=7)
arr((0.17, 0.55), (0.22, 0.55)); arr((0.44, 0.55), (0.52, 0.84)); arr((0.44, 0.55), (0.52, 0.52)); arr((0.44, 0.55), (0.52, 0.22))
arr((0.78, 0.84), (0.84, 0.62)); arr((0.78, 0.52), (0.84, 0.55)); arr((0.78, 0.22), (0.84, 0.46)); arr((0.92, 0.38), (0.92, 0.02))
fig.savefig(FIG / "fig1_design.png")

# ---------------------------------------------------------------- Fig 2: accuracy with patient-level CIs
fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.6))
for r, met in enumerate(["RMSE", "CRPS"]):
    for c, hm in enumerate([30, 60]):
        ax = axs[r, c]
        for i, m in enumerate(ORDER):
            g = ci[(ci.model == m) & (ci.metric == met) & (ci.horizon_min == hm)].iloc[0]
            ax.errorbar(g["mean"], len(ORDER) - 1 - i, xerr=[[g["mean"] - g.ci_lo], [g.ci_hi - g["mean"]]], fmt="o", color=COL[m], capsize=2)
        ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([lab(m) for m in ORDER][::-1] if c == 0 else [])
        ax.set_xlabel(f"{met} (mg/dL)"); ax.set_title(f"{hm}-min horizon", fontsize=9); ax.grid(axis="x", alpha=.3)
fig.suptitle("Accuracy per model: patient-level mean with 95% bootstrap CI (12 patients)", fontsize=9); fig.tight_layout()
fig.savefig(FIG / "fig2_accuracy.png")

# ---------------------------------------------------------------- Fig 3: trade-off accuracy vs cost
lat = pd.read_csv(R / "E07_latency/07_latency.csv")
mp = {"LSTM-Gauss": "LSTM-Gauss", "DeepEnsemble (M=5)": "DeepEnsemble", "MC-Dropout (T=50)": "MC-Dropout", "Transformer-MDN (K=3)": "Transformer-MDN",
      "BNN-BBB (S=50)": "BNN-BBB", "EKF (twin)": "EKF", "UKF (twin)": "UKF"}
lat["m"] = lat.model.map(mp)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
for ax, (xcol, xl, lg) in zip(axs, [("cpu_ms", "latency per forecast, 1 CPU thread (ms)", True), ("n_params", "number of parameters", True)]):
    for _, r in lat.iterrows():
        rm = ov[(ov.model == r.m) & (ov.horizon_min == 60)].iloc[0].RMSE
        ax.scatter(r[xcol], rm, s=70, color=COL[r.m], edgecolor="k", zorder=3)
        off = {"LSTM-Gauss": (-8, -13), "Transformer-MDN": (6, 5), "MC-Dropout": (-6, 7), "DeepEnsemble": (7, -11), "BNN-BBB": (6, 5)}.get(r.m, (5, 4))
        ax.annotate(lab(r.m), (r[xcol], rm), textcoords="offset points", xytext=off, fontsize=7, ha="right" if off[0] < 0 else "left")
    ax.axhline(ov[(ov.model == "Persistence") & (ov.horizon_min == 60)].iloc[0].RMSE, color="#8c8c8c", ls="--", lw=1); ax.text(0.02, 38.5, "persistence", color="#8c8c8c", fontsize=7, transform=ax.get_yaxis_transform())
    ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylabel("60-min RMSE (mg/dL)"); ax.grid(alpha=.3); ax.set_ylim(29.5, 39)
axs[1].set_xlim(3, 1e6)
fig.suptitle("Trade-off: deep learning is more accurate; the twin is smaller and faster", fontsize=9); fig.tight_layout()
fig.savefig(FIG / "fig3_tradeoff.png")

# ---------------------------------------------------------------- Fig 4: per-patient paired RMSE twin vs deep ensemble
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=False)
for ax, hm in zip(axs, [30, 60]):
    p = pp[pp.horizon_min == hm].pivot(index="pid", columns="model", values="RMSE")
    lim = [p[["EKF", "UKF", "DeepEnsemble"]].min().min() - 1, p[["EKF", "UKF", "DeepEnsemble"]].max().max() + 1]
    ax.plot(lim, lim, "k--", lw=.8)
    ax.scatter(p.DeepEnsemble, p.EKF, color=COL["EKF"], label="EKF", s=28, zorder=3); ax.scatter(p.DeepEnsemble, p.UKF, color=COL["UKF"], label="UKF", s=28, marker="s", zorder=3)
    for pid, r in p.iterrows(): ax.annotate(str(pid), (r.DeepEnsemble, r.EKF), textcoords="offset points", xytext=(3, 3), fontsize=6)
    ax.set_xlabel("deep ensemble RMSE (mg/dL)"); ax.set_ylabel("twin RMSE (mg/dL)"); ax.set_title(f"{hm}-min horizon: each point is a patient", fontsize=9); ax.legend(frameon=False, fontsize=7)
fig.suptitle("Above the diagonal = the twin is worse than the deep ensemble", fontsize=9); fig.tight_layout(); fig.savefig(FIG / "fig4_paired.png")

# ---------------------------------------------------------------- Fig 5: hypoglycaemia (targets < 70)
fig, axs = plt.subplots(1, 3, figsize=(7.6, 3.1))
h60 = hy[hy.horizon_min == 60].set_index("model").loc[ORDER]
for i, m in enumerate(ORDER):
    r = h60.loc[m]; y = len(ORDER) - 1 - i
    axs[0].errorbar(r.PICP95_lt70, y, xerr=[[r.PICP95_lt70 - r.PICP95_lt70_lo], [r.PICP95_lt70_hi - r.PICP95_lt70]], fmt="o", color=COL[m], capsize=2)
    axs[1].errorbar(r.Brier, y, xerr=[[r.Brier - r.Brier_lo], [r.Brier_hi - r.Brier]], fmt="o", color=COL[m], capsize=2)
    axs[2].scatter(r.false_alarm_rate_at_p50 * 100, r.sens_at_p50 * 100, color=COL[m], s=45, edgecolor="k")
    if m not in ("DeepEnsemble", "BNN-BBB", "MC-Dropout"): axs[2].annotate(lab(m), (r.false_alarm_rate_at_p50 * 100, r.sens_at_p50 * 100), textcoords="offset points", xytext=(4, 3), fontsize=6)
axs[0].axvline(.95, color="k", ls="--", lw=.8); axs[0].set_xlabel("95% interval coverage, targets < 70 mg/dL"); axs[1].set_xlabel("Brier score of P(G < 70)")
axs[0].set_yticks(range(len(ORDER))); axs[0].set_yticklabels([lab(m) for m in ORDER][::-1]); axs[1].set_yticks([])
axs[2].set_xlabel("false-alarm rate (%) at p $\\geq$ 0.5"); axs[2].set_ylabel("sensitivity (%)")
for a in axs: a.grid(alpha=.3)
fig.suptitle("Hypoglycaemia at 60 min (765 targets < 70 mg/dL, bootstrap over patients)", fontsize=9); fig.tight_layout(); fig.savefig(FIG / "fig5_hypo.png")

# ---------------------------------------------------------------- Fig 6: future inputs (E02), meal windows
ms = pd.read_csv(R / "E02_future_inputs/02_meal_subset.csv"); ms = ms[(ms.horizon_min == 60) & (ms.subset == "meal in horizon")]
fig, ax = plt.subplots(figsize=(7.2, 3.0)); mods = [m for m in ORDER if m != "Persistence"]
x = np.arange(len(mods)); w = .38
a = [ms[(ms.model == m) & (ms.run == "E01 past-only")].RMSE.iloc[0] for m in mods]; b = [ms[(ms.model == m) & (ms.run == "E02 future inputs")].RMSE.iloc[0] for m in mods]
ax.bar(x - w / 2, a, w, label="past inputs only (E01)", color="#9aa5b1"); ax.bar(x + w / 2, b, w, label="future meals / insulin known (E02)", color="#2a9d8f")
for xi, (u, v) in enumerate(zip(a, b)): ax.text(xi + w / 2, v + .15, f"{(v - u) / u * 100:+.0f}%", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([lab(m) for m in mods], rotation=0, fontsize=8); ax.set_ylim(26, 38); ax.set_ylabel("60-min RMSE (mg/dL)"); ax.legend(frameon=False, fontsize=7, loc="upper left")
ax.set_title("Forecasts with a meal inside the horizon (12% of origins): knowing the future helps ~7--9%", fontsize=9); fig.savefig(FIG / "fig6_future.png")

# ---------------------------------------------------------------- Fig 7: identifiability (v2 vs v3)
rows = []
for f in sorted((R / "E01_baseline/twin").glob("*.json")):
    j3 = json.load(open(f))["EKF"]; j2 = json.load(open(R / "E01_baseline/archive_twin_v2/twin" / f.name))["EKF"]
    rows.append(dict(pid=f.stem, SI2=j2["SI"], SI3=j3["SI"], c2=j2["c"], c3=j3["c"], q2=j2["qQ"], q3=j3["qQ"]))
t = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 3, figsize=(7.6, 3.0))
for ax, (a_, b_, ttl) in zip(axs, [("SI", "SI", "insulin sensitivity SI"), ("c", "c", "carbohydrate gain c"), ("q", "q", "gut process noise")]):
    y = np.arange(len(t))
    ax.scatter(np.clip(t[a_ + "2"], 1e-9, None), y, color="#c0392b", marker="x", label="v2: plain ML"); ax.scatter(t[b_ + "3"], y, color="#2a9d8f", label="v3: MAP + priors")
    ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels(t.pid if ax is axs[0] else [], fontsize=7); ax.set_title(ttl, fontsize=8); ax.grid(alpha=.3)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=7, loc="lower center", ncol=2)
fig.suptitle("Twin parameters per patient (EKF): plain ML collapses for several patients", fontsize=9); fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIG / "fig7_identifiability.png")

# ---------------------------------------------------------------- Fig 8: hyper-parameter sensitivity (E03)
e3 = pd.read_csv(R / "E03_sensitivity/06_metrics_overall.csv"); e3 = e3[(e3.variant == "native") & (e3.horizon_min == 60)].set_index("model")
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8))
Ms = [1, 2, 3, 5, 10]; axs[0].plot(Ms, [e3.loc[f"Ensemble-M{k}"].RMSE for k in Ms], "o-", color=COL["DeepEnsemble"]); axs[0].set_xlabel("ensemble size M"); axs[0].set_ylabel("60-min RMSE (mg/dL)"); axs[0].set_xscale("log"); axs[0].set_xticks(Ms); axs[0].set_xticklabels(Ms)
Ts = [10, 50, 200]; axs[1].plot(Ts, [e3.loc[f"MC-Dropout-T{k}"].RMSE for k in Ts], "o-", color=COL["MC-Dropout"]); axs[1].set_xlabel("MC-dropout passes T"); axs[1].set_xscale("log"); axs[1].set_xticks(Ts); axs[1].set_xticklabels(Ts)
Ks = [1, 3, 5]; axs[2].plot(Ks, [e3.loc[f"Transformer-K{k}"].NLL for k in Ks], "o-", color=COL["Transformer-MDN"]); axs[2].set_xlabel("mixture components K"); axs[2].set_ylabel("60-min NLL"); axs[2].set_xticks(Ks)
axs[0].set_ylim(30.5, 31.3); axs[1].set_ylim(30.5, 31.3)   # same RMSE scale: the MC-dropout panel is essentially flat
for a in axs: a.grid(alpha=.3)
fig.suptitle("Design robustness: quality saturates at M $\\geq$ 3, T $\\geq$ 10, K = 3", fontsize=9); fig.tight_layout(); fig.savefig(FIG / "fig8_sensitivity.png")

# ---------------------------------------------------------------- Fig 9: seed variability (E06)
e6 = pd.read_csv(R / "E06_seeds/06_metrics_overall.csv"); e6 = e6[(e6.variant == "native") & (e6.horizon_min == 60)]
fig, ax = plt.subplots(figsize=(5.6, 2.8))
for i, b in enumerate(["LSTM-Gauss", "MC-Dropout", "BNN-BBB", "Transformer-MDN"]):
    v = list(e6[e6.model.str.startswith(b + "-seed")].RMSE) + [ov[(ov.model == b) & (ov.horizon_min == 60)].iloc[0].RMSE]
    ax.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, color=COL[b], s=30, edgecolor="k", zorder=3); ax.hlines(np.mean(v), i - .25, i + .25, color="k", lw=1)
ax.set_xticks(range(4)); ax.set_xticklabels(["LSTM", "MC-dropout", "BNN", "Transformer"]); ax.set_ylabel("60-min RMSE (mg/dL)"); ax.grid(axis="y", alpha=.3)
ax.set_title("Four training seeds per model: seed SD 0.06--0.14 mg/dL", fontsize=9); fig.savefig(FIG / "fig9_seeds.png")
# ---------------------------------------------------------------- Fig 10: coverage by glycaemic range (regenerated from CSV)
st = pd.read_csv(R / "E01_baseline/06_metrics_by_stratum.csv"); st = st[st.variant == "native"]
STR = ["<54", "54-70", "70-180", "180-250", ">250"]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True)
for ax, hm in zip(axs, [30, 60]):
    g = st[st.horizon_min == hm].pivot(index="stratum", columns="model", values="PICP95").loc[STR, ORDER]
    n = st[(st.horizon_min == hm)].groupby("stratum").n.first().loc[STR]
    w = .1
    for i, m in enumerate(ORDER): ax.bar(np.arange(5) + (i - 3.5) * w, g[m], w, color=COL[m], label=lab(m))
    ax.axhline(.95, color="k", ls="--", lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels([f"{s}\n(n={int(n[s]):,})" for s in STR], fontsize=7)
    ax.set_title(f"{hm}-min horizon", fontsize=9); ax.set_ylim(.5, 1.02)
axs[0].set_ylabel("95% interval coverage"); h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=8, frameon=False, fontsize=7); fig.suptitle("Coverage by glycaemic range (mg/dL)", fontsize=9); fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "fig10_strata.png")

# ---------------------------------------------------------------- Fig 11: conformal variants, hypoglycaemia coverage (regenerated from CSV)
c4 = pd.read_csv(R / "E04_conformal/04_conformal.csv"); c4 = c4[c4.level == 0.95]
VAR = [("native", "native", "#9aa5b1"), ("CP-pooled", "split CP (pooled)", "#1b6ca8"), ("CP-patient", "split CP (per patient)", "#5aa9e6"),
       ("ACI-g0.005", "ACI $\\gamma$=0.005", "#d95f02"), ("ACI-g0.02", "ACI $\\gamma$=0.02", "#f0a35e")]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
for ax, hm in zip(axs, [30, 60]):
    g = c4[c4.horizon_min == hm]; w = .16
    for i, (v, l_, col) in enumerate(VAR):
        vals = [g[(g.model == m) & (g.variant == v)].PICP_hypo70.iloc[0] for m in ORDER]
        ax.bar(np.arange(len(ORDER)) + (i - 2) * w, vals, w, color=col, label=l_)
    ax.axhline(.95, color="k", ls="--", lw=.8); ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([lab(m) for m in ORDER], rotation=40, ha="right", fontsize=7)
    ax.set_ylim(.78, 1.01); ax.set_title(f"{hm}-min horizon", fontsize=9)
axs[0].set_ylabel("95% coverage, targets < 70 mg/dL"); h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=5, frameon=False, fontsize=7); fig.suptitle("Hypoglycaemia coverage under different calibration schemes (y-axis starts at 0.78)", fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "fig11_conformal.png")
plt.close("all")

# ================================================================ tables (LaTeX fragments)
def tex(df, cols, fmt, path, colspec=None, header=None):
    hdr = header or cols
    lines = [r"\begin{tabular}{" + (colspec or "l" + "r" * (len(cols) - 1)) + "}", r"\toprule", " & ".join(hdr) + r" \\", r"\midrule"]
    for _, r in df.iterrows(): lines.append(" & ".join(f(r[c]) if not isinstance(r[c], str) else r[c] for c, f in zip(cols, fmt)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]; (OUT / path).write_text("\n".join(lines), encoding="utf-8")
f1 = lambda v: f"{v:.1f}"; f2 = lambda v: f"{v:.2f}"; f3 = lambda v: f"{v:.3f}"; f0 = lambda v: f"{v:.0f}"

a = pd.read_csv(R / "E01_baseline/01_data_audit.csv"); a["pid"] = a.pid.astype(str)
tex(a, ["pid", "cohort", "train_days", "test_days", "scored_test", "cgm_missing_pct", "tir", "tbr70", "meals_per_day"], [str, str, f1, f1, f0, f1, f1, f2, f1], "tab_data.tex",
    header=["Patient", "Cohort", "Train days", "Test days", "Scored test pts", "CGM missing (\\%)", "TIR (\\%)", "TBR$<$70 (\\%)", "Meals/day"])

rows = []
for m in ORDER:
    r = {"model": {"DeepEnsemble": "Deep ensemble (M=5)", "Transformer-MDN": "Transformer-MDN (K=3)", "LSTM-Gauss": "Gaussian LSTM", "MC-Dropout": "MC-dropout (T=50)", "BNN-BBB": "BNN (Bayes-by-Backprop)"}.get(m, m)}
    for hm in (30, 60):
        g = ov[(ov.model == m) & (ov.horizon_min == hm)].iloc[0]
        r.update({f"RMSE{hm}": g.RMSE, f"CRPS{hm}": g.CRPS, f"NLL{hm}": g.NLL, f"P{hm}": g.PICP95, f"CE{hm}": g.CalErr_MAE, f"W{hm}": g.MPIW95})
    rows.append(r)
mt = pd.DataFrame(rows)
tex(mt, ["model", "RMSE30", "CRPS30", "RMSE60", "CRPS60", "NLL60", "P60", "CE60", "W60"], [str, f1, f1, f1, f1, f2, f3, f3, f0], "tab_main.tex", colspec="lrrrrrrrr",
    header=["Model", "RMSE 30", "CRPS 30", "RMSE 60", "CRPS 60", "NLL 60", "PICP95 60", "Cal.err. 60", "Width 60"])

h = hy[hy.horizon_min == 60].set_index("model").loc[ORDER].reset_index()
h["cov"] = h.apply(lambda r: f"{r.PICP95_lt70:.2f} [{r.PICP95_lt70_lo:.2f}, {r.PICP95_lt70_hi:.2f}]", axis=1); h["bri"] = h.apply(lambda r: f"{r.Brier:.4f}", axis=1)
h["m"] = h.model.map(lambda m: {"DeepEnsemble": "Deep ensemble", "Transformer-MDN": "Transformer-MDN", "LSTM-Gauss": "Gaussian LSTM", "MC-Dropout": "MC-dropout", "BNN-BBB": "BNN"}.get(m, m))
tex(h, ["m", "cov", "RMSE_lt70", "bri", "AUROC", "sens_at_p50", "false_alarm_rate_at_p50", "PPV_at_p50"], [str, str, f1, str, f3, f2, f3, f2], "tab_hypo.tex", colspec="llrrrrrr",
    header=["Model", "95\\% coverage [CI]", "RMSE", "Brier", "AUROC", "Sens.", "False-alarm rate", "PPV"])

e4 = pd.read_csv(R / "E04_conformal/04_conformal.csv"); e4 = e4[(e4.horizon_min == 60) & (e4.level == 0.95)]
pv = e4.pivot(index="model", columns="variant", values="PICP_hypo70").loc[ORDER[1:]].reset_index()
pv["m"] = pv.model.map(lambda m: {"DeepEnsemble": "Deep ensemble", "Transformer-MDN": "Transformer-MDN", "LSTM-Gauss": "Gaussian LSTM", "MC-Dropout": "MC-dropout", "BNN-BBB": "BNN"}.get(m, m))
tex(pv, ["m", "native", "CP-pooled", "CP-patient", "ACI-g0.005", "ACI-g0.02"], [str, f3, f3, f3, f3, f3], "tab_conformal.tex", colspec="lrrrrr",
    header=["Model", "Native", "CP pooled", "CP per patient", "ACI $\\gamma$=0.005", "ACI $\\gamma$=0.02"])

l2 = lat.copy(); l2["step"] = l2.step_ms.map(lambda v: "" if pd.isna(v) else f"{v:.3f}"); l2["fc"] = l2.forecast_ms.map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
tex(l2, ["model", "n_params", "cpu_ms", "step", "fc"], [str, f0, lambda v: f"{v:.2f}", str, str], "tab_latency.tex", colspec="lrrrr",
    header=["Model", "Parameters", "Latency per forecast (ms)", "Filter step (ms)", "12-step forecast (ms)"])

pr = []
for f in sorted((R / "E01_baseline/twin").glob("*.json")):
    j = json.load(open(f))["EKF"]; pr.append(dict(pid=f.stem, p1=j["p1"], SI=j["SI"] * 1e3, c=j["c"], Gb=j["Gb"], qG=j["qG"], qQ=j["qQ"], fit=j["fit_s"] / 60))
def sci(v):
    s = f"{v:.2e}"; m, e = s.split("e"); return f"${float(m):.2f}\\cdot10^{{{int(e)}}}$" if abs(v) < 0.01 or abs(v) >= 1000 else f"{v:.3g}"
tex(pd.DataFrame(pr), ["pid", "p1", "SI", "c", "Gb", "qG", "qQ", "fit"], [str, lambda v: f"{v:.4f}", lambda v: f"{v:.3f}", f2, f0, sci, sci, f1], "tab_twin.tex",
    header=["Patient", "$p_1$ (1/min)", "SI ($10^{-3}$)", "$c$", "$G_b$ (mg/dL)", "$q_G$", "$q_Q$", "Fit time (min)"])
print("figures:", sorted(p.name for p in FIG.glob("*.png"))); print("tables:", sorted(p.name for p in OUT.glob("tab_*.tex")))

