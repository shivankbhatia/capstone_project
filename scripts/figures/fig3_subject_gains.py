#!/usr/bin/env python3
"""Fig. 3: per-subject fusion gains on Study Q (fused - EEG-only, percentage points).

Columns: locked reference (teacher-forced; study_q_test_once.json), cued target (teacher-forced)
and cued target (decoded context), both from posthoc_t2a_decoded_context.json. Means and 95% CIs
are the existing subject-bootstrap results (10,000 reps) stored in those JSONs; nothing is
re-estimated. A participant-by-analysis tile plot shows every original subject-level value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EXPECTED = (3.55, 7.72, 4.94)


def main():
    S.apply()
    q = json.loads((S.TABLES / "study_q_test_once.json").read_text())
    t = json.loads((S.TABLES / "posthoc_t2a_decoded_context.json").read_text())
    by = q["metrics"]["by_condition_and_overall"]
    cond_of = {s: c for c in S.CONDITION_MARKERS for s in by[c]["per_subject"]}
    locked = {s: v["paired_delta"] for s, v in by["overall"]["per_subject"].items()}
    cue = t["comparisons"]["cue_reference"]
    cols = [
        ("Locked ref.\nteacher-forced", locked, by["overall"]["paired_fused_minus_eeg_subject_bootstrap"], S.FUSED),
        ("Cued target\nteacher-forced", cue["fused_teacher_forced_vs_eeg_only"]["groups"]["overall"]["per_subject_delta"],
         cue["fused_teacher_forced_vs_eeg_only"]["groups"]["overall"]["paired_subject_delta_bootstrap"], S.FUSED),
        ("Cued target\ndecoded", cue["fused_decoded_vs_eeg_only"]["groups"]["overall"]["per_subject_delta"],
         cue["fused_decoded_vs_eeg_only"]["groups"]["overall"]["paired_subject_delta_bootstrap"], S.DECODED),
    ]
    subjects = sorted(locked)
    assert all(sorted(c[1]) == subjects for c in cols) and len(subjects) == 36
    for (_, d, boot, _), exp in zip(cols, EXPECTED):
        assert abs(100 * boot["mean"] - exp) < 0.005, (boot["mean"], exp)
        assert abs(np.mean(list(d.values())) - boot["mean"]) < 1e-12

    # An annotated tile plot makes the full participant-by-analysis pattern legible
    # without overplotting 108 markers and 36 connecting paths.  Rows are ordered by
    # each participant's mean gain solely for display; each tile remains an original
    # participant-level value.
    subjects = sorted(subjects, key=lambda s: -np.mean([c[1][s] for c in cols]))
    values = np.array([[100 * c[1][s] for c in cols] for s in subjects])
    column_colours = ["#3976b8", "#16858b", "#d97706"]
    cmap = LinearSegmentedColormap.from_list("gain", ["#f6f7f7", "#c7e2e1", "#63b5b3", "#087b86"])

    fig = plt.figure(figsize=(3.7, 5.15))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.15, 7.5], hspace=0.13)
    sax = fig.add_subplot(grid[0])
    ax = fig.add_subplot(grid[1], sharex=sax)

    # Summary interval strip: the same stored subject-bootstrap estimates as before.
    for i, (_, _, boot, _) in enumerate(cols):
        m, (lo, hi) = 100 * boot["mean"], [100 * x for x in boot["ci95"]]
        sax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=column_colours[i],
                     mfc=column_colours[i], mec="white", mew=0.75, ms=6.4, capsize=3,
                     lw=1.8, zorder=3)
        sax.annotate(f"{m:+.2f}", (i, hi), xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", color=column_colours[i], fontsize=7.2,
                     fontweight="bold")
    sax.set_ylim(0, 11.5)
    sax.set_yticks([0, 5, 10])
    sax.set_ylabel("Mean gain\n(points)", fontsize=6.8)
    sax.tick_params(axis="x", bottom=False, labelbottom=False)
    sax.spines[["top", "right", "bottom"]].set_visible(False)
    sax.grid(axis="y", color="#e8edef", lw=0.6)
    sax.set_axisbelow(True)

    image = ax.imshow(values, cmap=cmap, vmin=0, vmax=22.5, aspect="auto", interpolation="nearest")
    for x in np.arange(-0.5, len(cols), 1):
        ax.axvline(x, color="white", lw=2)
    for y in np.arange(-0.5, len(subjects), 1):
        ax.axhline(y, color="white", lw=0.45, alpha=0.65)
    ax.set_xticks(range(3))
    ax.set_xticklabels([c[0] for c in cols], fontsize=7.6)
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False, pad=5)
    ax.set_yticks(range(len(subjects)))
    ax.set_yticklabels(subjects, fontsize=5.5)
    for label, subject in zip(ax.get_yticklabels(), subjects):
        label.set_color({"ColorIntensification": "#3976b8", "Grey-to-Color": "#16858b", "Grey-to-White": "#d97706"}[cond_of[subject]])
        label.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylabel("Participant (ordered by mean gain)", labelpad=8)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.045, pad=0.085,
                            aspect=35)
    colorbar.set_label("Individual fusion gain (fused minus EEG-only, percentage points)", fontsize=7)
    colorbar.ax.tick_params(labelsize=6.5, length=2)
    handles = [Line2D([], [], color=colour, lw=2.2, label=label)
               for label, colour in [("Color intensification", "#3976b8"),
                                     ("Grey-to-Color", "#16858b"),
                                     ("Grey-to-White", "#d97706")]]
    sax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.43), ncol=3,
               frameon=False, fontsize=6.1, handlelength=1.1, columnspacing=0.9)
    S.save(fig, "fig3_subject_gains.pdf")
    for name, d, boot, _ in cols:
        v = np.array(list(d.values()))
        print(name.replace("\n", " "), f"mean {100*boot['mean']:+.2f} CI {[round(100*x,2) for x in boot['ci95']]}",
              f"+/=/- {(v>1e-12).sum()}/{(abs(v)<=1e-12).sum()}/{(v<-1e-12).sum()}")


if __name__ == "__main__":
    main()
