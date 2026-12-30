"""The reasoning map of Section 2: the chain of questions the twenty-two experiments answer.

This is the one figure in the report that carries no data. Nothing is read from a CSV because
nothing here is a measurement: it is the structure of the argument, and every claim it states is
established in the section it names. It is kept as a script, rather than drawn by hand, so that the
team can change the wording without a drawing tool and so the file can be regenerated.

    python -I code/make_fig_map.py

Style follows report/src/make_figs.py: the same muted palette, direct labels, and no reliance on
colour alone - the figure reads in greyscale.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

FIGS = Path(__file__).resolve().parent.parent / "report" / "src" / "figs"
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})

NET, GREY, FACE = "#0b3c5d", "#9e9e9e", "#f7f7f7"

#  (title, subtitle, emphasised)  top to bottom
STEPS = [
    ("The expectation we started with", "physiology should give the better uncertainty", False),
    ("The networks win on both counts", "E01: accuracy and quality of the uncertainty", False),
    ("Ridge regression wins too", "E14, E17: the axis is data-driven, not deep", False),
    ("Six alibis for the twin, none stands", "E05, E09, E10, E12, E13; E18: complexity does not help", False),
    ("The ranking inverts", "E16: and the predictive uncertainty does not warn", True),
    ("The two families do not add", "E19: physiology given as an input does not survive", True),
]
#  the question each arrow carries
LINKS = ["E01 puts it to the test", "is it the networks' flexibility?",
         "did we handicap the twin ourselves?", "change the question",
         "can the two be combined?"]

fig = plt.figure(figsize=(5.6, 7.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 70); ax.set_ylim(-1, 101); ax.axis("off")

for i, (title, sub, emph) in enumerate(STEPS):
    top = 100 - i * 18
    ax.add_patch(FancyBboxPatch((2, top - 10), 58, 10, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=FACE, edgecolor=NET if emph else GREY,
                                linewidth=1.6 if emph else 0.8, zorder=2))
    ax.text(5, top - 3.9, title, fontsize=10, fontweight="medium",
            color=NET if emph else "#222222", va="center", zorder=3)
    ax.text(5, top - 7.3, sub, fontsize=8.4, color="#5a5a5a", va="center", zorder=3)
    if i < len(LINKS):
        ax.add_patch(FancyArrowPatch((31, top - 10.4), (31, top - 17.6),
                                     arrowstyle="-|>", mutation_scale=11,
                                     color="#777777", linewidth=0.9, zorder=1))
        ax.text(34, top - 14, LINKS[i], fontsize=8.2, style="italic",
                color="#6a6a6a", va="center", zorder=3)

out = FIGS / "fig18_reasoning.png"
fig.savefig(out); plt.close(fig)
print("wrote", out.relative_to(FIGS.parents[2]))
