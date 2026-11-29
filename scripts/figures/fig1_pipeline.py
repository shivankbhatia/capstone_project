#!/usr/bin/env python3
"""Fig. 1: pipeline (left) and evidence tiers (right), double column.

Pure schematic; parameter values are taken from the locks via the JSON artifacts so the
drawing cannot drift from the locked configuration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FILL = "#f2f2f2"
EDGE = "#4d4d4d"


def box(ax, x, y, w, h, text, fc=FILL, ec=EDGE, lw=0.7, fs=7, weight="normal", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight,
            linespacing=1.15)


def arrow(ax, p, q, color=EDGE, lw=0.8, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                                 ls=ls, shrinkA=0, shrinkB=0))


def main():
    S.apply()
    q = json.loads((S.TABLES / "study_q_test_once.json").read_text())
    alpha = q["fusion_alpha"]

    fig = plt.figure(figsize=(S.DOUBLE_COL_IN, 3.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- left: data flow -------------------------------------------------
    ax.text(0.01, 0.975, "a  Pipeline", fontsize=8, weight="bold", va="top")
    x0, w, h = 0.02, 0.27, 0.085
    ys = [0.82, 0.69, 0.56, 0.43, 0.20, 0.07]
    steps = [
        "EDF events\n(StimulusBegin / Type / Code, CurrentTarget)",
        "Preprocessing\n1–12 Hz band-pass; epoch 0–0.8 s",
        "M0 flash scorer + temperature $T$\n(streaming logistic regression)",
        "Key posterior $p_E^{(j)}$ per sequence",
        "Sequential decoder\naccumulate evidence; stop at $\\tau$, $m$, $M$",
        "Character decision",
    ]
    for y, s in zip(ys, steps):
        box(ax, x0, y, w, h, s)
    for a, b in zip(ys[:4], ys[1:4]):
        arrow(ax, (x0 + w / 2, a), (x0 + w / 2, b + h))
    # fusion node
    cx, cy, r = x0 + w / 2, 0.355, 0.024
    ax.add_patch(plt.Circle((cx, cy), r, fc="white", ec=S.FUSED, lw=1.0))
    ax.text(cx, cy, "+", ha="center", va="center", fontsize=10, color=S.FUSED, weight="bold")
    arrow(ax, (cx, ys[3]), (cx, cy + r))
    arrow(ax, (cx, cy - r), (cx, ys[4] + h))
    arrow(ax, (cx, ys[4]), (cx, ys[5] + h))
    lm_x = x0 + w + 0.035
    box(ax, lm_x, cy - 0.085, 0.15, 0.17,
        f"DistilGPT-2 prior $p_L$\nweight $\\alpha={alpha:g}$\ncontext: preceding\ntarget symbols",
        fc="#e8f1fa", ec=S.FUSED)
    arrow(ax, (lm_x, cy), (cx + r, cy), color=S.FUSED)
    ax.text(lm_x + 0.075, cy - 0.095, "$\\alpha=0$: EEG-only", ha="center", va="top", fontsize=7, color=S.EEG)

    # ---- right: evidence tiers -------------------------------------------
    ax.add_line(plt.Line2D([0.505, 0.505], [0.03, 0.96], color="#cccccc", lw=0.6))
    ax.text(0.525, 0.975, "b  Evidence tiers", fontsize=8, weight="bold", va="top")
    tx, tw, th = 0.70, 0.29, 0.13
    tiers = [
        ("Development (nested OOF)", "Clean Study D RC/Train pool;\nclean Study Q SE001/SE002"),
        ("Locked one-shot evaluation", "Study D manifest (57 runs, 17 subj.);\nStudy Q SE003 Test (180 runs, 36 subj.)"),
        ("Post hoc sensitivity", "Same held-out populations,\nafter one-shot results were known"),
        ("Exploratory transfer", "Study E Train (8 subj.);\nStudy G Train (20 subj.)"),
        ("Simulation and software", "LOSO EEG simulator; retrieval\nbenchmark; interface tests"),
    ]
    tys = [0.80, 0.625, 0.45, 0.235, 0.06]
    for (name, pop), y in zip(tiers, tys):
        hl = name.startswith("Locked")
        box(ax, tx, y, tw, th, "", fc="#e8f1fa" if hl else FILL, ec=S.FUSED if hl else EDGE,
            lw=1.0 if hl else 0.7)
        ax.text(tx + 0.008, y + th - 0.02, name, fontsize=7, weight="bold", va="top")
        ax.text(tx + 0.008, y + th - 0.058, pop, fontsize=7, va="top", linespacing=1.15)
    # gate: lock commit -> hash-pinned manifest + run-once marker -> locked evaluation
    gx, gw = 0.525, 0.145
    box(ax, gx, 0.80, gw, th, "Locks committed\n(method, weights,\nthresholds)", fs=7)
    box(ax, gx, 0.625, gw, th, "Hash-pinned manifest\n+ run-once marker\n(single access)", fs=7,
        ec=S.FUSED, lw=1.0)
    arrow(ax, (gx + gw / 2, 0.80), (gx + gw / 2, 0.625 + th))
    arrow(ax, (tx, 0.80 + th / 2), (gx + gw, 0.80 + th / 2))          # development -> locks
    arrow(ax, (gx + gw, 0.625 + th / 2), (tx, 0.625 + th / 2), color=S.FUSED, lw=1.0)
    box(ax, gx, 0.45, gw, th, "New run-once marker;\ntier tag; must reproduce\nlocked records first", fs=7,
        ls="--")
    arrow(ax, (gx + gw, 0.45 + th / 2), (tx, 0.45 + th / 2), ls="--")
    arrow(ax, (tx + tw / 2, 0.625), (tx + tw / 2, 0.45 + th), ls="--")
    ax.text(gx, 0.40, "No tuning on held-out data;\nno confirmatory claim\noutside the locked tier.",
            fontsize=7, va="top", color="#555555", linespacing=1.15)
    S.save(fig, "fig1_pipeline.pdf")


if __name__ == "__main__":
    main()
