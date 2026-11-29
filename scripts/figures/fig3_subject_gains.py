#!/usr/bin/env python3
"""Fig. 3: per-subject fusion gains on Study Q (fused - EEG-only, percentage points).

Columns: locked reference (teacher-forced; study_q_test_once.json), cued target (teacher-forced)
and cued target (decoded context), both from posthoc_t2a_decoded_context.json. Means and 95% CIs
are the existing subject-bootstrap results (10,000 reps) stored in those JSONs; nothing is
re-estimated. Lines join each subject across columns.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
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

    rng = np.random.default_rng(0)  # horizontal jitter only (display)
    jit = {s: rng.uniform(-0.17, 0.17) for s in subjects}
    fig, ax = plt.subplots(figsize=(S.SINGLE_COL_IN, 2.6))
    ax.axhline(0, color="#9a9a9a", lw=0.6, zorder=0)
    for s in subjects:
        ys = [100 * c[1][s] for c in cols]
        ax.plot([i + jit[s] for i in range(3)], ys, color="#cfcfcf", lw=0.4, zorder=1)
    for i, (_, d, boot, colour) in enumerate(cols):
        for s in subjects:
            ax.scatter(i + jit[s], 100 * d[s], s=9, marker=S.CONDITION_MARKERS[cond_of[s]],
                       facecolor="white", edgecolor=colour, linewidth=0.7, zorder=2)
        m, (lo, hi) = 100 * boot["mean"], [100 * x for x in boot["ci95"]]
        ax.errorbar(i + 0.33, m, yerr=[[m - lo], [hi - m]], fmt="D", color=S.INK, ms=3.5,
                    capsize=2, lw=0.9, zorder=3)
        ax.text(i + 0.40, m, f"{m:+.2f}", fontsize=7, va="center", ha="left")
    ax.set_xticks(range(3))
    ax.set_xticklabels([c[0] for c in cols])
    ax.set_xlim(-0.45, 2.75)
    ax.set_ylabel("Fused $-$ EEG-only (points)")
    handles = [Line2D([], [], ls="", marker=mk, mfc="white", mec=S.INK, mew=0.7, ms=4,
                      label=c.replace("ColorIntensification", "Color intensification"))
               for c, mk in S.CONDITION_MARKERS.items()]
    handles.append(Line2D([], [], ls="", marker="D", color=S.INK, ms=3.5, label="Mean, 95% CI"))
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=2, handletextpad=0.2,
              columnspacing=0.8)
    ymax = max(100 * max(c[1].values()) for c in cols)
    ax.set_ylim(min(-3, 100 * min(min(c[1].values()) for c in cols) - 2), ymax + 9)
    S.save(fig, "fig3_subject_gains.pdf")
    for name, d, boot, _ in cols:
        v = np.array(list(d.values()))
        print(name.replace("\n", " "), f"mean {100*boot['mean']:+.2f} CI {[round(100*x,2) for x in boot['ci95']]}",
              f"+/=/- {(v>1e-12).sum()}/{(abs(v)<=1e-12).sum()}/{(v<-1e-12).sum()}")


if __name__ == "__main__":
    main()
