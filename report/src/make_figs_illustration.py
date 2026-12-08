"""Schematic of 95 % prediction intervals for the summary.

The glucose curve is INVENTED (no patient data). Only the relative interval widths come from results:
E01 mean 95 % widths in mg/dL, EKF twin 92 / 158 and Gaussian LSTM 70 / 115 at 30 / 60 min.
"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figs" / "intervals_schematic.png"
W30 = {"EKF twin": 92, "Gaussian LSTM": 70}
W60 = {"EKF twin": 158, "Gaussian LSTM": 115}
COL = {"EKF twin": "#d9660a", "Gaussian LSTM": "#1f77b4"}


def curve(t):                      # invented, smooth, glucose-like shape (arbitrary level)
    return 160 + 45 * np.sin(t / 55) + 18 * np.sin(t / 23 + 1.0)


rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

# left: one forecast from "now"
ax = axes[0]
past = np.arange(-120, 1, 5); fut = np.arange(0, 61, 5)
now = curve(0)
guess = now + (curve(fut) - now) * 0.7
ax.plot(past, curve(past), "k.-", lw=1, label="measured so far")
ax.plot(fut[1:], curve(fut[1:]), "o", color="k", mfc="white", ms=4, label="what happens next")
for name in W30:
    half = np.interp(fut, [0, 30, 60], [4, W30[name] / 2, W60[name] / 2])
    ax.fill_between(fut, guess - half, guess + half, color=COL[name], alpha=0.25, label=f"{name}: 95 % interval")
ax.plot(fut, guess, color="0.3", ls="--", lw=1.2, label="forecast")
ax.axvline(0, color="grey", lw=0.8)
ax.text(2, ax.get_ylim()[0] + 4, "now", color="grey", fontsize=8)
ax.set_title("One forecast: the range grows with the horizon", fontsize=10)
ax.legend(fontsize=7, loc="upper left")

# right: 30-minute-ahead intervals over time
ax = axes[1]
t = np.arange(0, 481, 5)
truth = curve(t)
centre = curve(t - 8) + np.convolve(rng.normal(0, 6, len(t)), np.ones(5) / 5, "same")
for name in W30:
    ax.fill_between(t, centre - W30[name] / 2, centre + W30[name] / 2, color=COL[name], alpha=0.25, label=name)
ax.plot(t, centre, color="0.3", ls="--", lw=1)
ax.plot(t, truth, "k.", ms=3, label="measured")
ax.set_title("30-minute forecasts over time", fontsize=10)
ax.legend(fontsize=7, loc="upper left", ncol=3)
ax.set_ylim(truth.min() - 75, truth.max() + 85)

for a in axes:
    a.set_xticks([]); a.set_yticks([])
    a.set_xlabel("time"); a.set_ylabel("glucose")
fig.tight_layout()
fig.savefig(OUT, dpi=170)
print("saved", OUT.name)
