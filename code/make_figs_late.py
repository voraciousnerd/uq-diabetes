"""Figures for the late experiments (E18-E22), which the report carried without any.

Every value is read from a CSV in ../runs; nothing is typed here. Run from the repository root:

    python -I code/make_figs_late.py

Style follows report/src/make_figs.py so the new figures sit beside the old ones: the same model
colours, the same rcParams. Grey is context (persistence, reference lines), not a series. Identity is
carried by direct labels and distinct markers as well as colour, so the figures survive greyscale
printing and colour-vision deficiency.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS, FIGS = ROOT / "runs", ROOT / "report" / "src" / "figs"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.color": "#e8e8e8", "grid.linewidth": 0.6, "axes.axisbelow": True})

COL = {"Persistence": "#8c8c8c", "EKF": "#d95f02", "UKF": "#f0a35e", "LSTM-Gauss": "#1b6ca8",
       "MC-Dropout": "#5aa9e6", "DeepEnsemble": "#0b3c5d", "BNN-BBB": "#7b6fb0",
       "Transformer-MDN": "#2a9d8f", "Ridge": "#6a8e3f", "ARX": "#9bbf6a"}
TWIN, NET, LIN = "#d95f02", "#0b3c5d", "#6a8e3f"
csv = lambda p: pd.read_csv(RUNS / p)
saved = []


def save(fig, name):
    fig.savefig(FIGS / name)
    plt.close(fig)
    saved.append(name)


# ---------------------------------------------------------------- 1. the inversion
def fig_inversion():
    """The project's thesis in one panel: accuracy on one axis, intervention consistency on the other."""
    e01, e14 = csv("E01_baseline/06_metrics_overall.csv"), csv("E14_linear/14_metrics_overall.csv")
    verd = csv("E16_bolus_response/ohio/16_verdict.csv")
    # only models whose name maps between the two experiments without a guess
    # label offsets are set per model so that no two labels overlap; see the rendered figure
    M = [("Deep-ensemble", "DeepEnsemble", e01, "Deep ensemble", NET, "o", (0, -12), "center"),
         ("LSTM-Gauss", "LSTM-Gauss", e01, "LSTM-Gauss", NET, "o", (-10, 2), "right"),
         ("MC-dropout", "MC-Dropout", e01, "MC-dropout", NET, "o", (10, -3), "left"),
         ("Transformer-MDN", "Transformer-MDN", e01, "Transformer-MDN", NET, "o", (0, 11), "center"),
         ("Ridge", "Ridge", e14, "Ridge", LIN, "s", (-10, -3), "right"),
         ("ARX", "ARX", e14, "ARX", LIN, "s", (10, 1), "left"),
         ("EKF-twin", "EKF", e01, "EKF twin", TWIN, "^", (10, -2), "left"),
         ("UKF-twin", "UKF", e01, "UKF twin", TWIN, "^", (-10, -2), "right")]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    pers = float(e01[(e01.model == "Persistence") & (e01.horizon_min == 60)].RMSE.iloc[0])
    ax.axvline(pers, color="#8c8c8c", ls="--", lw=1)
    ax.text(pers - 0.15, 55, "persistence", color="#8c8c8c", fontsize=7.5, rotation=90, va="top", ha="right")
    for vname, aname, src, label, c, mk, off, ha in M:
        x = float(src[(src.model == aname) & (src.horizon_min == 60)].RMSE.iloc[0])
        y = 100 * float(verd[verd.model == vname]["30"].iloc[0])
        ax.scatter(x, y, s=78, color=c, marker=mk, edgecolor="white", linewidth=1.1, zorder=3)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=off,
                    ha=ha, va="center", fontsize=7.6, color="#333333")
    ax.set_xlabel("Forecast error: pooled RMSE at 60 min (mg/dL)  $\\rightarrow$ worse")
    ax.set_ylabel("Wrong direction after a dose change,\n30 min (%)  $\\rightarrow$ worse")
    ax.set_ylim(-6, 70)
    ax.set_xlim(29.85, pers + 0.7)   # room for the right-aligned labels
    ax.set_title("The two properties are not the same property", fontsize=10.5, loc="left")
    # the empty quadrant is the finding: no model is both accurate and consistent
    ax.annotate("no model is here:\naccurate $\\it{and}$ consistent", (31.6, 14), fontsize=8.6,
                color="#8c8c8c", ha="center", style="italic")
    h = [plt.Line2D([], [], ls="", marker=m, color=c, label=l, markersize=7)
         for c, m, l in ((NET, "o", "probabilistic networks"), (LIN, "s", "linear models"),
                         (TWIN, "^", "physiological twins"))]
    ax.legend(handles=h, loc="upper right", frameon=False, fontsize=8)
    save(fig, "fig12_inversion.png")


# ---------------------------------------------------------------- 2. E22 forest
def fig_e22_forest():
    """Every E22 test on one axis, with the interval that decides it."""
    t = csv("E22_statistics/22_e18_tests.csv")
    order = {"primary": 0, "secondary": 1}
    t["k"] = t.family.map(order) * 10 + t.comparison.str.contains("DeepEnsemble") * 4 + (t.horizon_min == 60) * 2
    t = t.sort_values("k").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.axvline(0, color="#444444", lw=1)
    xmax = max(t.ci_hi) + 0.35
    for i, r in t.iterrows():
        y = len(t) - 1 - i
        c = TWIN if "EKF-new" in r.comparison else NET
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=c, lw=2.6, solid_capstyle="round", zorder=2)
        ax.scatter(r.median_diff, y, color=c, s=48, zorder=3, edgecolor="white", linewidth=1)
        ax.text(xmax + 0.12, y, f"{r.median_pct:+.2f} %", va="center", fontsize=7.6, color="#333333")
        ax.text(xmax + 1.05, y, f"p={r.p_holm:.4f}", va="center", fontsize=7.6, color="#333333")
    lab = [("ReplayBG vs EKF twin" if "EKF-new" in r.comparison else "ReplayBG vs deep ensemble")
           + f", {r.horizon_min} min" for _, r in t.iterrows()]
    ax.set_yticks(range(len(t) - 1, -1, -1), lab, fontsize=8)
    nprim = int((t.family == "primary").sum())
    ax.axhline(len(t) - nprim - 0.5, color="#cccccc", lw=0.9)
    ax.text(min(t.ci_lo) - 0.25, len(t) - 0.35, "primary family: validation CRPS", fontsize=7.6,
            color="#555555", style="italic")
    ax.text(min(t.ci_lo) - 0.25, len(t) - nprim - 0.9, "secondary: held-out test split", fontsize=7.6,
            color="#555555", style="italic")
    ax.text(xmax + 0.12, len(t) - 0.35, "median", fontsize=7.4, color="#777777")
    ax.text(xmax + 1.05, len(t) - 0.35, "Holm", fontsize=7.4, color="#777777")
    ax.set_xlabel("Median paired difference in CRPS (mg/dL).  Left of zero: ReplayBG is better")
    ax.set_title("E22: all eight tests. Every interval excludes zero", fontsize=10.5, loc="left")
    ax.set_xlim(min(t.ci_lo) - 0.3, xmax + 1.9)
    ax.set_xticks([v for v in range(-2, 4) if v <= xmax])   # no ticks under the annotation columns
    ax.set_ylim(-0.7, len(t) - 0.1)
    ax.grid(axis="y", visible=False)
    save(fig, "fig13_e22_forest.png")


# ---------------------------------------------------------------- 3. E22 paired patients
def fig_e22_paired():
    """What '10 of 12' and '12 of 12' look like patient by patient: the paired difference itself."""
    d = pd.concat([csv("E18_full_RBG/18_RBG_per_patient.csv"),
                   csv("E12_twin_convergence/12_per_patient.csv")], ignore_index=True)
    rng = np.random.default_rng(0)
    counts = []
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    for ax, (other, oname, c) in zip(axs, (("EKF-new", "the EKF twin (continued)", TWIN),
                                           ("DeepEnsemble", "the deep ensemble", NET))):
        for h, x in ((30, 0), (60, 1)):
            q = d[(d.split == "val") & (d.horizon_min == h)]
            r = q[q.model == "EKF-RBG"].set_index("pid").CRPS
            o = q[q.model == other].set_index("pid").CRPS
            pids = sorted(set(r.index) & set(o.index))
            assert len(pids) == 12, f"{other} {h}: {len(pids)} patients, expected 12"
            diff = np.array([r[p] - o[p] for p in pids])
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(diff)), diff, s=38, color=c,
                       edgecolor="white", linewidth=0.8, zorder=3)
            ax.plot([x - 0.2, x + 0.2], [np.median(diff)] * 2, color="#333333", lw=1.8, zorder=4)
            counts.append((ax, x, int((diff < 0).sum())))
        ax.axhline(0, color="#444444", lw=1.1)
        ax.set_xticks([0, 1], ["30 min", "60 min"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(f"ReplayBG against {oname}", fontsize=9.5, loc="left")
        ax.grid(axis="x", visible=False)
    # headroom first, then the counts, so no label can land on a dot
    lo, hi = axs[0].get_ylim()
    axs[0].set_ylim(lo, hi + 0.26 * (hi - lo))
    top = axs[0].get_ylim()[1]
    for ax, x, n in counts:
        ax.text(x, top - 0.03 * (top - lo), f"{n} of 12 better", ha="center", va="top",
                fontsize=7.8, color="#555555")
    axs[0].set_ylabel("paired difference in validation CRPS (mg/dL)")
    axs[0].text(-0.45, lo + 0.02 * (hi - lo), "below zero: ReplayBG better", fontsize=7.4,
                color="#555555", va="bottom")
    axs[1].text(1.45, lo + 0.02 * (hi - lo), "black bar: median", fontsize=7.4,
                color="#555555", ha="right", va="bottom")
    fig.suptitle("E22: one dot per patient, the same twelve in every column",
                 fontsize=10.5, x=0.012, ha="left")
    fig.tight_layout()
    save(fig, "fig14_e22_paired.png")


# ---------------------------------------------------------------- 4. E19 hybrid
def fig_e19():
    """The hybrid buys a little accuracy and spends the physiology."""
    pp, resp = csv("E19_hybrid/19_per_patient.csv"), csv("E19_hybrid/19_response_summary.csv")
    base = csv("E12_twin_convergence/12_per_patient.csv")
    verd = csv("E16_bolus_response/ohio/16_verdict.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))

    # left: mean per-patient validation RMSE, the mark E19 was judged on
    rows = [("EKF twin", TWIN, base[(base.model == "EKF-new") & (base.split == "val")]),
            ("Hybrid\n(ens.)", "#7b6fb0", pp[(pp.model == "Hybrid-Ensemble") & (pp.split == "val")]),
            ("Deep\nensemble", NET, base[(base.model == "DeepEnsemble") & (base.split == "val")])]
    for i, (lab, c, src) in enumerate(rows):
        for h, off, al in ((30, -0.17, 1.0), (60, 0.17, 0.55)):
            v = float(src[src.horizon_min == h].RMSE.mean())
            axs[0].bar(i + off, v, 0.3, color=c, alpha=al)
            axs[0].text(i + off, v + 0.4, f"{v:.1f}", ha="center", fontsize=7.2, color="#333333")
    axs[0].set_xticks(range(3), [r[0] for r in rows], fontsize=8)
    axs[0].set_ylabel("mean per-patient validation RMSE (mg/dL)")
    axs[0].set_title("Accuracy: the hybrid sits in between", fontsize=9.5, loc="left")
    axs[0].set_ylim(0, 46)                       # headroom for the note
    axs[0].text(0.02, 0.98, "solid 30 min   pale 60 min", transform=axs[0].transAxes,
                fontsize=7.4, color="#555555", va="top")
    axs[0].grid(axis="x", visible=False)

    # right: wrong direction, 30 min
    w = [("EKF twin", TWIN, 100 * float(resp[(resp.model == "EKF-new") & (resp.horizon_min == 30)].share_wrong.iloc[0])),
         ("Hybrid\n(ens.)", "#7b6fb0", 100 * float(resp[(resp.model == "Hybrid-Ensemble") & (resp.horizon_min == 30)].share_wrong.iloc[0])),
         ("Deep\nensemble", NET, 100 * float(verd[verd.model == "Deep-ensemble"]["30"].iloc[0]))]
    for i, (lab, c, v) in enumerate(w):
        axs[1].bar(i, v, 0.52, color=c)
        axs[1].text(i, v + 1.0, f"{v:.1f} %", ha="center", fontsize=8, color="#333333")
    axs[1].axhline(5, color="#c0392b", ls="--", lw=1)
    axs[1].text(-0.42, 7.2, "5 % pass mark", color="#c0392b", fontsize=7.2, ha="left")
    axs[1].set_xticks(range(3), [x[0] for x in w], fontsize=8)
    axs[1].set_ylabel("wrong direction at 30 min (%)")
    axs[1].set_ylim(0, 46)
    axs[1].set_title("Consistency: most of it is thrown away", fontsize=9.5, loc="left")
    axs[1].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig15_e19_hybrid.png")


# ---------------------------------------------------------------- 5. E21 per patient
def fig_e21():
    """Four patients. The median hides them, so draw them."""
    free_all = csv("E18_full_RBG/18_RBG_per_patient.csv")
    fixed = csv("E21_sensor_noise_prior/18_RBG_per_patient.csv")
    resp = csv("E21_sensor_noise_prior/18b_per_patient.csv")
    pids = sorted(fixed.pid.unique())
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.4))

    for ax, (h, ttl) in zip(axs[:2], ((30, "30 min"), (60, "60 min"))):
        for p in pids:
            a = float(free_all[(free_all.pid == p) & (free_all.model == "EKF-RBG") & (free_all.split == "val")
                               & (free_all.horizon_min == h)].CRPS.iloc[0])
            b = float(fixed[(fixed.pid == p) & (fixed.model == "EKF-RBG") & (fixed.split == "val")
                            & (fixed.horizon_min == h)].CRPS.iloc[0])
            ax.plot([0, 1], [a, b], marker="o", ms=5, lw=1.2, color="#c0392b" if b > a else "#2a9d8f")
            ax.annotate(str(p), (1, b), textcoords="offset points", xytext=(6, 0), fontsize=7, color="#555555")
        ax.set_xticks([0, 1], ["noise free", "$R=225$"], fontsize=8)
        ax.set_xlim(-0.25, 1.45)
        ax.set_title(f"Validation CRPS, {ttl}", fontsize=9.5, loc="left")
        ax.set_ylabel("CRPS (mg/dL)")
        ax.grid(axis="x", visible=False)

    # third panel: the insulin response itself, published parameters against the fitted ones.
    # Plotted as the raw per-unit change, not as a surviving fraction, so no ratio is defined here.
    q = resp[(resp.horizon_min == 30) & (resp.arm == "RBG")]
    assert len(q) and set(q.source) == {"fitted", "published"}, f"E21 response: {sorted(set(q.source))}"
    for pid in sorted(q.pid.unique()):
        pub = float(q[(q.pid == pid) & (q.source == "published")].per_unit.iloc[0])
        fit = float(q[(q.pid == pid) & (q.source == "fitted")].per_unit.iloc[0])
        axs[2].plot([0, 1], [pub, fit], marker="o", ms=5, lw=1.2,
                    color=TWIN if abs(fit) > 0.5 * abs(pub) else "#c0392b")
        axs[2].annotate(str(pid), (1, fit), textcoords="offset points", xytext=(6, 0),
                        fontsize=7, color="#555555")
    axs[2].axhline(0, color="#8c8c8c", lw=0.9)
    axs[2].set_xticks([0, 1], ["published\nparameters", "fitted\n($R=225$)"], fontsize=8)
    axs[2].set_xlim(-0.25, 1.45)
    axs[2].set_ylabel("forecast change per extra unit (mg/dL)")
    axs[2].set_title("Response surviving fitting, 30 min", fontsize=9.5, loc="left")
    axs[2].text(0.02, 0.03, "all below zero: the direction is always correct",
                transform=axs[2].transAxes, fontsize=7, color="#555555")
    axs[2].grid(axis="x", visible=False)
    fig.suptitle("E21: four patients, and what the median hides", fontsize=10.5, x=0.012, ha="left")
    fig.tight_layout()
    save(fig, "fig16_e21_cost.png")


# ---------------------------------------------------------------- 6. the power floor
def fig_power_floor():
    """Why four patients cannot be tested, whatever the effect."""
    f = csv("E22_statistics/22_power_floor.csv").sort_values("n")
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(f.n, f.min_two_sided_wilcoxon_p, "o-", color=NET, lw=1.8, ms=7, label="smallest attainable $p$")
    ax.plot(f.n, f.min_after_holm_over_4, "s--", color=TWIN, lw=1.6, ms=6, label="after Holm over 4 tests")
    ax.axhline(0.05, color="#c0392b", ls=":", lw=1.2)
    ax.text(f.n.max(), 0.056, "0.05", color="#c0392b", fontsize=7.6, ha="right")
    ax.set_yscale("log")
    ax.set_xticks(sorted(f.n.unique()))
    ax.set_xlabel("patients")
    ax.set_ylabel("smallest two-sided $p$ obtainable")
    ax.set_title("With five patients or fewer, no test can reach 0.05,\nhowever large the effect",
                 fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "fig17_power_floor.png")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    for fn in (fig_inversion, fig_e22_forest, fig_e22_paired, fig_e19, fig_e21, fig_power_floor):
        fn()
    print("written:", ", ".join(saved))
