#!/usr/bin/env python3
"""Generate the thesis Gantt chart for Chapter 6."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

tasks = [
    ("Literature Review\n& Dataset", 1, 1, "Literature"),
    ("Parser &\nLLM Regeneration", 2, 2, "Implementation"),
    ("Deviation Scoring\n& Pilot Study", 4, 2, "Implementation"),
    ("Full Experimental\nEvaluation", 6, 2, "Evaluation"),
    ("Baseline Comparison\n& Error Analysis", 8, 1, "Evaluation"),
    ("Thesis Writing\n& Revision", 8, 3, "Writing"),
]

colors = {
    "Literature": "#355070",
    "Implementation": "#6D597A",
    "Evaluation": "#B56576",
    "Writing": "#6A994E",
}

fig, ax = plt.subplots(figsize=(12, 5.8))

for y, (name, start, duration, phase) in enumerate(tasks):
    ax.broken_barh(
        [(start, duration)],
        (y - 0.35, 0.7),
        facecolors=colors[phase],
        edgecolors="black",
        linewidth=0.7,
    )

ax.set_yticks(range(len(tasks)))
ax.set_yticklabels([t[0] for t in tasks], fontsize=10)
ax.invert_yaxis()

ax.set_xlim(1, 11)
ax.set_xticks(range(1, 11))
ax.set_xticklabels([f"W{i}" for i in range(1, 11)])

ax.set_xlabel("Weeks", fontsize=11)
ax.set_ylabel("Activities", fontsize=11)
ax.set_title(
    "LLM Failure Attribution Thesis Timeline",
    fontsize=15,
    weight="bold",
    pad=12,
)

ax.grid(axis="x", linestyle="--", alpha=0.35)

legend = [
    Patch(facecolor=colors["Literature"], label="Literature"),
    Patch(facecolor=colors["Implementation"], label="Implementation"),
    Patch(facecolor=colors["Evaluation"], label="Evaluation"),
    Patch(facecolor=colors["Writing"], label="Writing"),
]
ax.legend(handles=legend, loc="upper right", frameon=True)

plt.tight_layout()

FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.savefig(FIG_DIR / "thesis_timeline.pdf", bbox_inches="tight")
plt.savefig(FIG_DIR / "thesis_timeline.png", dpi=300, bbox_inches="tight")
print(f"Saved {FIG_DIR / 'thesis_timeline.pdf'}")
print(f"Saved {FIG_DIR / 'thesis_timeline.png'}")
