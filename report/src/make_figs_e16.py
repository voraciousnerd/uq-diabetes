"""Figures for E16 (aggregates over many boluses only; no individual glucose traces). Needs the data and the saved
predictions, so it runs where run_e16.py ran.
Usage: python make_figs_e16.py <ohio_dir> <azt1d_dir> <E16_run_dir> <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import uqgluc.data as D, uqgluc.azt1d as Z

OHIO, AZT, RUN, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 170})
FACTORS = [0.0, 0.5, 1.0, 1.5, 2.0]                         # variants x0 ... x2, in the order run_e16.py stores them
COL = {"Deep-ensemble": "#0b3c5d", "Transformer-MDN": "#2a9d8f", "Point-LSTM": "#7b6fb0", "Ridge": "#8c8c8c", "EKF-twin": "#d95f02"}
LAB = {"Deep-ensemble": "Deep ensemble", "Transformer-MDN": "Transformer", "Point-LSTM": "Point LSTM", "Ridge": "Ridge", "EKF-twin": "EKF twin"}
NAMES = {"ohio": "OhioT1DM", "azt1d": "AZT1D"}


def moments(P):
    """Same selection and order as run_e16.py."""
    rows = []
    for q in sorted(P):
        d = P[q].df; bol, carb = d.bolus.values, d.carbs.values
        ok = set(D.origins(P[q], "test", 36).tolist())
        for b in np.flatnonzero((bol >= 1.0) & (d.part.values == "test")):
            for off, mins in ((1, 5), (7, 35)):
                t = int(b + off)
                if t not in ok:
                    continue
                group = "meal" if carb[max(0, t - 6):t].sum() > 0 else ("correction" if carb[max(0, b - 6):b + 7].sum() == 0 else "other")
                rows.append(dict(pid=q, mins=mins, group=group))
    return pd.DataFrame(rows)


sets = {}
for s, P in (("ohio", {p.pid: p for p in D.load_all(OHIO)}), ("azt1d", {p.pid: p for p in Z.load_all(AZT)[0]})):
    C = moments(P); z = np.load(RUN / s / "pred" / f"{s}.npz")
    assert len(C) == z["Ridge|s0|mean"].shape[0], "moments do not match the saved predictions"
    sets[s] = (C, z)


def corr5(C):
    return ((C.group == "correction") & (C.mins == 5)).values


def patient_mean(x, pid):
    return pd.DataFrame(x).groupby(pid).mean().values.mean(0)


def mean_over_seeds(z, fam):
    keys = [k for k in z.files if k.startswith(fam + "|") and k.endswith("|mean")]
    return np.stack([z[k] for k in keys])                    # [seeds, moments, variants, horizons]


# ---- Fig A: how the average forecast moves as the dose changes
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4), sharex=True)
for r, s in enumerate(sets):
    C, z = sets[s]; m = corr5(C)
    for c, h in enumerate((30, 60)):
        ax = axs[r, c]
        for fam in COL:
            x = mean_over_seeds(z, fam).mean(0)[m][:, :5, c]            # [moments, dose levels]
            ax.plot(FACTORS, patient_mean(x - x[:, [2]], C.pid.values[m]), "o-", ms=3.5, color=COL[fam], label=LAB[fam])
        ax.axhline(0, color="k", lw=.6); ax.set_title(f"{NAMES[s]}, {h} min ahead", fontsize=9); ax.grid(alpha=.25)
        if c == 0: ax.set_ylabel("change in forecast (mg/dL)")
        if r == 1: ax.set_xlabel("bolus, as a multiple of the logged dose")
axs[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Correction boluses, forecast made 5 min after. More insulin should lower the line.", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "e16_dose_response.png"); plt.close(fig)

# ---- Fig B: spread of individual responses (1.5x minus 0.5x)
fams = ["Deep-ensemble", "Transformer-MDN", "Ridge", "EKF-twin"]
fig, axs = plt.subplots(2, 4, figsize=(7.6, 4.0), sharex=True)
bins = np.linspace(-40, 40, 41); stats = []
for r, h in enumerate((30, 60)):
    C, z = sets["ohio"]; m = corr5(C)
    for c, fam in enumerate(fams):
        x = mean_over_seeds(z, fam).mean(0); resp = x[m, 3, r] - x[m, 1, r]
        ax = axs[r, c]; clipped = np.clip(resp, -39.9, 39.9)
        ax.hist(clipped[resp <= 2.5], bins=bins, color="#9aa5b1"); ax.hist(clipped[resp > 2.5], bins=bins, color="#c0392b")
        ax.axvline(0, color="k", lw=.6)
        ax.set_title(f"{LAB[fam]}, {h} min\nwrong: {100 * np.mean(resp > 2.5):.0f} %", fontsize=8)
        if r == 1: ax.set_xlabel("1.5x minus 0.5x (mg/dL)", fontsize=8)
        if c == 0: ax.set_ylabel("boluses")
fig.suptitle("OhioT1DM correction boluses: red = forecast rose by more than 2.5 mg/dL with the larger dose", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "e16_response_histograms.png"); plt.close(fig)
for s in sets:                                               # how large are the wrong responses?
    C, z = sets[s]; m = corr5(C)
    for r, h in enumerate((30, 60)):
        x = mean_over_seeds(z, "Deep-ensemble").mean(0); resp = x[m, 3, r] - x[m, 1, r]; w = resp[resp > 2.5]
        stats.append(dict(set=s, horizon_min=h, n_wrong=len(w), median_rise=np.median(w), p90_rise=np.percentile(w, 90),
                          share_rise_over_10=np.mean(resp > 10)))
pd.DataFrame(stats).to_csv(RUN / "16_wrong_size.csv", index=False)

# ---- Fig C: uncertainty does not warn
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.0))
for r, s in enumerate(sets):
    C, z = sets[s]; m = corr5(C)
    seeds = np.stack([z[f"LSTM-Gauss|s{i}|mean"] for i in range(10)])[:, m]
    ax = axs[r, 0]
    k = ((seeds[:, :, 3, 0] - seeds[:, :, 1, 0]) > 0).sum(0)
    ax.bar(range(11), np.bincount(k, minlength=11) / len(k) * 100, color="#0b3c5d")
    ax.set_title(f"{NAMES[s]}: how many of 10 LSTMs raise the forecast", fontsize=8); ax.set_ylabel("share of boluses (%)")
    ax.set_xticks(range(11))
    if r == 1: ax.set_xlabel("number of LSTMs (30 min ahead)")
    ax = axs[r, 1]
    mean = z["Deep-ensemble|s0|mean"][m]; epi = z["Deep-ensemble|s0|epi"][m]
    data, pos, cols = [], [], []
    for j in range(2):
        wrong = (mean[:, 3, j] - mean[:, 1, j]) > 2.5
        data += [epi[~wrong, 2, j], epi[wrong, 2, j]]; pos += [3 * j, 3 * j + 1]; cols += ["#9aa5b1", "#c0392b"]
    bp = ax.boxplot(data, positions=pos, widths=.8, showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], cols): patch.set_facecolor(col)
    ax.set_xticks([.5, 3.5]); ax.set_xticklabels(["30 min", "60 min"])
    ax.set_title(f"{NAMES[s]}: ensemble disagreement at the logged dose", fontsize=8); ax.set_ylabel("mg/dL")
axs[0, 1].legend([bp["boxes"][0], bp["boxes"][1]], ["response acceptable", "response wrong"], fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "e16_uncertainty.png"); plt.close(fig)

# ---- Fig D: by model, and by time since the bolus
order = ["Deep-ensemble", "LSTM-Gauss", "MC-dropout", "Bayes-LSTM", "Transformer-MDN", "Point-LSTM", "Ridge", "ARX", "EKF-twin", "UKF-twin"]
labels = ["Deep ens.", "LSTM", "MC-drop.", "Bayes", "Transf.", "Point", "Ridge", "ARX", "EKF", "UKF"]
fig, axs = plt.subplots(2, 2, figsize=(7.6, 4.8), sharey=True)
for r, s in enumerate(sets):
    a = pd.read_csv(RUN / s / "16_response.csv")
    a = a[(a.contrast == "half_vs_1.5x") & (a.group == "correction") & (a.subset == "all")]
    for c, h in enumerate((30, 60)):
        ax = axs[r, c]
        for off, mins, col in ((-.2, 5, "#c0392b"), (.2, 35, "#9aa5b1")):
            v = a[(a.horizon_min == h) & (a.mins_after == mins)].set_index("model").loc[order]
            ax.bar(np.arange(len(order)) + off, 100 * v.wrong_share, .4, color=col, label=f"{mins} min after bolus")
        ax.axhline(5, color="k", ls="--", lw=.8); ax.set_title(f"{NAMES[s]}, {h} min ahead", fontsize=9)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, rotation=60, fontsize=7)
        if c == 0: ax.set_ylabel("wrong responses (%)")
axs[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Share of wrong responses; dashed line: the 5 % pass mark", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "e16_by_model.png"); plt.close(fig)
print(pd.DataFrame(stats).round(3).to_string(index=False))
print("figures:", sorted(p.name for p in OUT.glob("e16_*.png")))

