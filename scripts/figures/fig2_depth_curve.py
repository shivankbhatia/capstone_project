#!/usr/bin/env python3
"""Fig. 2: Study Q accuracy vs sequence depth (locked reference, teacher-forced context).

Reads only results/tables/study_q_test_once.json (metrics.accuracy_vs_depth_biased_descriptive).
Depths 1-4 include all characters; depths >= 5 include only characters whose recorded depth
reaches that sequence (selection-biased), drawn dashed with the contributing count as light bars.
No cued-target depth curve exists in the post hoc JSONs, so the figure has one panel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def main():
    S.apply()
    q = json.loads((S.TABLES / "study_q_test_once.json").read_text())
    curve = q["metrics"]["accuracy_vs_depth_biased_descriptive"]
    depths = sorted(int(k) for k in curve)
    n = [curve[str(d)]["characters_with_prefix"] for d in depths]
    total = max(n)
    full = [d for d, k in zip(depths, n) if k == total]
    last_full = max(full)

    fig, ax = plt.subplots(figsize=(S.SINGLE_COL_IN, 2.3))
    ax2 = ax.twinx()
    ax2.bar(depths, n, width=0.6, color=S.LIGHT, zorder=0)
    ax2.set_ylim(0, total * 2.6)
    ax2.set_yticks([0, 400, 800, 1200])
    ax2.set_ylabel("Characters contributing", color="#8c8c8c")
    ax2.tick_params(axis="y", colors="#8c8c8c")
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#8c8c8c")
    ax2.spines["top"].set_visible(False)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    for key, colour, label in (("fused_accuracy", S.FUSED, "Fused"), ("eeg_accuracy", S.EEG, "EEG-only")):
        y = [100 * curve[str(d)][key] for d in depths]
        solid = [i for i, d in enumerate(depths) if d <= last_full]
        dashed = [i for i, d in enumerate(depths) if d >= last_full]
        ax.plot([depths[i] for i in solid], [y[i] for i in solid], "-o", color=colour, ms=3, label=label)
        ax.plot([depths[i] for i in dashed], [y[i] for i in dashed], "--o", color=colour, ms=3,
                mfc="white", mew=1.0)
    ax.axvline(last_full + 0.5, color="#b0b0b0", lw=0.6, ls=":")
    ax.text(last_full + 0.6, 67, "depth > 4: selection-biased", fontsize=7, color="#6f6f6f", va="top")
    ax.set_xlim(0.5, max(depths) + 0.5)
    ax.set_xticks(depths)
    ax.set_ylim(0, 70)
    ax.set_xlabel("Sequences observed")
    ax.set_ylabel("Character accuracy (%)")
    ax.legend(loc="upper left", frameon=False)
    S.save(fig, "fig2_depth_curve.pdf")
    for d, k in zip(depths, n):
        c = curve[str(d)]
        print(d, k, round(100 * c["eeg_accuracy"], 2), round(100 * c["fused_accuracy"], 2))


if __name__ == "__main__":
    main()
