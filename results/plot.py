"""Draws images/training_curves.png from the two csv files in this folder."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
TRAIN, VAL, INK, GREY, GRID = "#00b894", "#257de0", "#191919", "#666666", "#e7e7e7"
RUNS = [("run1_pf00071.csv", "First run: full of near-copies", "It memorises, so the lines split apart"),
        ("run2_ras_superfamily.csv", "Second run: near-copies removed", "It learns slower, but the lines stay together")]

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True, dpi=160)
for ax, (file, title, note) in zip(axes, RUNS):
    step, train, _, val, _ = np.loadtxt(HERE / file, delimiter=",", skiprows=1).T
    for y, color, name in [(train, TRAIN, "Training"), (val, VAL, "Validation (unseen proteins)")]:
        ax.plot(step, y, color=color, lw=2, label=name, solid_capstyle="round", solid_joinstyle="round")
        ax.plot(step[-1], y[-1], "o", color=color, ms=9, mec="white", mew=2, clip_on=False, zorder=5)
    close = abs(train[-1] - val[-1]) < 0.1
    for y, shift in [(train, -9 if close else 0), (val, 9 if close else 0)]:
        ax.annotate(f"{y[-1]:.2f}", (step[-1], y[-1]), (9, shift), textcoords="offset points", va="center", color=INK)
    ax.axhline(2.895, color=GREY, lw=1.5, dashes=(4, 2.7), zorder=1)
    ax.text(step[-1], 2.905, "guessing by letter frequency, 2.90", ha="right", va="bottom", color=GREY, fontsize=10)
    if "run2" in file:
        ax.axhline(2.292, color=GREY, lw=1.5, dashes=(4, 2.7), zorder=1)
        ax.text(step[-1], 2.302, "ESM-2 8M on the same proteins, 2.29", ha="right", va="bottom", color=GREY, fontsize=10)
    ax.text(0, 1.085, title, transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=INK)
    ax.text(0, 1.03, note, transform=ax.transAxes, color=GREY)
    ax.set(xlim=(0, step[-1]), ylim=(1.9, 2.96), xlabel="Training step")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=GREY, length=0, labelleft=True)
    ax.xaxis.label.set_color(GREY)
axes[0].set_ylabel("Loss (lower is better)", color=GREY)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, labelcolor=INK)
fig.subplots_adjust(left=0.065, right=0.955, top=0.86, bottom=0.17, wspace=0.17)
fig.savefig(HERE.parent / "images/training_curves.png", facecolor="white")
