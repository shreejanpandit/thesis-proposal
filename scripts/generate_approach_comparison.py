#!/usr/bin/env python3
"""Generate the approach comparison figure for Chapter 1.

Run from proposal-latex/ (not scripts/):

  python3 -m venv .venv
  .venv/bin/pip install -r requirements-figures.txt
  .venv/bin/python scripts/generate_approach_comparison.py

Or: make figures
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

PANELS = [
    {
        "title": "(a) Manual review",
        "steps": [
            "Open the saved\nfailure log",
            "Read Planner,\nVerifier, and Writer\nmessages",
            "Inspect messages\nfor abnormal output",
            "Assign one blamed\nagent and step",
        ],
        "output": "Output:\nblamed agent + step",
        "color": "#F8F8F8",
    },
    {
        "title": "(b) LLM-as-judge\n(Who and When, A2P)",
        "steps": [
            "Input saved\nfailure log",
            "Send trace to\nLLM judge",
            "Judge prompt asks\nwhich step failed",
            "LLM predicts\nagent and step",
        ],
        "output": "Output:\nblamed agent + step",
        "color": "#F8F8F8",
    },
    {
        "title": "(c) Replay-based\n(CAR)",
        "steps": [
            "Saved log +\nlive agent system",
            "Choose one\ncandidate step",
            "Replay execution\nfrom that step",
            "Check whether\noutcome changes",
        ],
        "output": "Output:\ncausal step",
        "color": "#F8F8F8",
    },
    {
        "title": "(d) Proposed method\n(This thesis)",
        "steps": [
            "Input saved\nfailure log",
            "Take earlier steps\nas prefix",
            "Regenerate each\nstep k times",
            "Compute deviation\nscore",
            "Flag unusually\nhigh deviation",
            "Choose earliest\nflagged step",
        ],
        "output": "Output:\npredicted agent + step",
        "color": "#EEF4FA",
    },
]


def draw_panel(ax, panel):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    frame = FancyBboxPatch(
        (0.03, 0.03),
        0.94,
        0.94,
        boxstyle="round,pad=0.012",
        linewidth=1.1,
        edgecolor="black",
        facecolor=panel["color"],
    )
    ax.add_patch(frame)

    ax.text(
        0.5,
        0.94,
        panel["title"],
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        family="serif",
    )

    top = 0.84
    bottom = 0.16
    n = len(panel["steps"])
    available = top - bottom
    box_h = min(0.075, available / max(n, 1) * 0.82)
    gap = (available - n * box_h) / (n - 1) if n > 1 else 0

    y = top
    centers = []

    for step in panel["steps"]:
        box = FancyBboxPatch(
            (0.12, y - box_h),
            0.76,
            box_h,
            boxstyle="round,pad=0.008",
            linewidth=0.8,
            edgecolor="black",
            facecolor="white",
        )
        ax.add_patch(box)
        ax.text(
            0.5,
            y - box_h / 2,
            step,
            ha="center",
            va="center",
            fontsize=8,
            family="serif",
        )
        centers.append(y - box_h / 2)
        y -= box_h + gap

    for i in range(len(centers) - 1):
        ax.annotate(
            "",
            xy=(0.5, centers[i + 1] + box_h / 2),
            xytext=(0.5, centers[i] - box_h / 2),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, mutation_scale=10),
        )

    output = FancyBboxPatch(
        (0.18, 0.05),
        0.64,
        0.06,
        boxstyle="round,pad=0.01",
        linewidth=0.8,
        linestyle="dashed",
        edgecolor="black",
        facecolor="white",
    )
    ax.add_patch(output)
    ax.text(
        0.5,
        0.08,
        panel["output"],
        ha="center",
        va="center",
        fontsize=8,
        family="serif",
        style="italic",
    )


def main():
    plt.rcParams["font.family"] = "serif"

    fig, axs = plt.subplots(1, 4, figsize=(16, 4.8))

    for ax, panel in zip(axs, PANELS):
        draw_panel(ax, panel)

    fig.subplots_adjust(
        left=0.03,
        right=0.99,
        top=0.96,
        bottom=0.06,
        wspace=0.10,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        path = FIG_DIR / f"approach_comparison.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
