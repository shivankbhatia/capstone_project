"""Fig. 4: language-model fusion gains across all tests (forest plot) and accuracy levels.

Every number is read from result JSONs in results/tables (no hand-typed values):
  study_q_test_once.json, posthoc_t2a_decoded_context.json, posthoc_t3_lda_baseline.json,
  eg_fusion_replication.json, ablation_ladder_clean_m0.json, posthoc_h_ablation_cue_holm.json.
Gains are mean subject-level paired differences (fused - EEG-only) in percentage points with the
95% subject-bootstrap intervals stored in those files.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

import style as S


def load(name):
    return json.loads((S.TABLES / name).read_text())


def main():
    S.apply()
    q = load("study_q_test_once.json")["metrics"]["by_condition_and_overall"]["overall"]
    t2 = load("posthoc_t2a_decoded_context.json")["comparisons"]
    t3 = load("posthoc_t3_lda_baseline.json")["comparisons"]
    eg = load("eg_fusion_replication.json")["studies"]
    lad = {c["comparison"]: c for c in load("ablation_ladder_clean_m0.json")["statistics"]["comparisons"]}
    hcu = {c["comparison"]: c for c in load("posthoc_h_ablation_cue_holm.json")["ablation_cue"]["statistics"]["comparisons"]}

    def boot(d):
        return 100 * d["mean"], 100 * d["ci95"][0], 100 * d["ci95"][1]

    def egrow(st, key):
        if key == "primary":
            p = eg[st]["primary"]
        else:
            p = next(x for x in eg[st]["secondary_unadjusted"] if x["comparison"] == key)
        return (100 * p["mean_difference"], 100 * p["ci95"][0], 100 * p["ci95"][1],
                f"n={p['n_subjects']}, {p['improved']}/{p['tied']}/{p['declined']}")

    qtf_c = t2["cue_reference"]["fused_teacher_forced_vs_eeg_only"]["groups"]["overall"]
    qdec_c = t2["cue_reference"]["fused_decoded_vs_eeg_only"]["groups"]["overall"]
    lda_c = t3["cue_reference"]["lda_fused_vs_lda_eeg_only"]["groups"]["overall"]

    def cnt(g):
        return f"n={g['subjects']}, {g['subjects_improved']}/{g['subjects_tied']}/{g['subjects_declined']}"

    qper = [v["paired_delta"] for v in q["per_subject"].values()]
    qcnt = (f"n={len(qper)}, {sum(d > 1e-12 for d in qper)}/{sum(abs(d) <= 1e-12 for d in qper)}/"
            f"{sum(d < -1e-12 for d in qper)}")

    groups = [
        ("Prespecified tests (α = 0.1)", [
            ("Study Q, locked reference", *boot(q["paired_fused_minus_eeg_subject_bootstrap"]), qcnt),
            ("Study E, cued target", *egrow("E", "primary")),
            ("Study G, cued target", *egrow("G", "primary")),
        ]),
        ("Post hoc sensitivity (α = 0.1)", [
            ("Study Q, cued target", *boot(qtf_c["paired_subject_delta_bootstrap"]), cnt(qtf_c)),
            ("Study Q, cued, decoded context", *boot(qdec_c["paired_subject_delta_bootstrap"]), cnt(qdec_c)),
            ("Study E, cued, decoded context", *egrow("E", "fused_decoded - eeg_only")),
            ("Study G, cued, decoded context", *egrow("G", "fused_decoded - eeg_only")),
            ("Study Q, shrinkage LDA, cued", *boot(lda_c["paired_subject_delta_bootstrap"]), cnt(lda_c)),
        ]),
        ("Study D ablation (α = 0.85)", [
            ("Rung 1 − 0, locked reference", 100 * lad["1v0"]["mean_accuracy_difference"],
             100 * lad["1v0"]["bootstrap_subject_ci_95"][0], 100 * lad["1v0"]["bootstrap_subject_ci_95"][1], "n=17"),
            ("Rung 1 − 0, cued target", 100 * hcu["1v0"]["mean_accuracy_difference"],
             100 * hcu["1v0"]["bootstrap_subject_ci_95"][0], 100 * hcu["1v0"]["bootstrap_subject_ci_95"][1], "n=17"),
        ]),
    ]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.DOUBLE_COL_IN, 3.65),
                                 gridspec_kw={"width_ratios": [1.75, 1], "wspace": 0.90})

    # (a) forest plot
    y, ticks, labels = 0, [], []
    for gi, (gname, rows) in enumerate(groups):
        ax.text(-0.02, y, gname, fontsize=7, fontweight="bold", color="#34424c", va="center", ha="right",
                transform=blended_transform_factory(ax.transAxes, ax.transData))
        y -= 1
        for label, m, lo, hi, note in rows:
            c = "#d97706" if "decoded" in label else ("#78838b" if gi == 2 else "#2878b7")
            ax.plot([lo, hi], [y, y], color=c, lw=1.7, solid_capstyle="round")
            ax.plot(m, y, "o" if gi == 0 else ("s" if gi == 1 else "D"), color=c, ms=5.0, zorder=3)
            ax.text(1.03, y, f"{m:+.2f}  [{lo:.2f}, {hi:.2f}]", fontsize=5.9, va="center", ha="left",
                    transform=blended_transform_factory(ax.transAxes, ax.transData))
            ticks.append(y)
            labels.append(f"{label}  ({note})")
            y -= 1
        y -= 0.4
    ax.axvline(0, color="#65727a", lw=0.75, ls=(0, (3, 2)))
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.3)
    ax.set_xlim(-1.5, 12.8)
    ax.set_xticks([0, 2.5, 5, 7.5, 10, 12.5])
    ax.set_ylim(y + 0.4, 0.8)
    ax.set_xlabel("Fusion gain (percentage points; 95% CI)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(-0.75, 1.02, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")
    ax.text(1.03, 1.015, "Estimate [95% CI]", transform=ax.transAxes, fontsize=6.2,
            fontweight="bold", color="#34424c", ha="left", va="bottom")

    # (b) accuracy levels for the three prespecified tests (and Study Q against cued targets)
    lv = [
        ("Q (locked)", 100 * q["eeg_accuracy"], 100 * q["fused_accuracy"]),
        ("Q (cued)", 100 * qtf_c["B_accuracy"], 100 * qtf_c["A_accuracy"]),
        ("E (cued)", 100 * eg["E"]["summary"]["arms"]["eeg_only"]["accuracy_mean_of_subjects"],
         100 * eg["E"]["summary"]["arms"]["fused_tf_cue"]["accuracy_mean_of_subjects"]),
        ("G (cued)", 100 * eg["G"]["summary"]["arms"]["eeg_only"]["accuracy_mean_of_subjects"],
         100 * eg["G"]["summary"]["arms"]["fused_tf_cue"]["accuracy_mean_of_subjects"]),
    ]
    for i, (name, e, f) in enumerate(lv):
        bx.plot([e, f], [i, i], color="#c8d2d8", lw=3.2, solid_capstyle="round", zorder=1)
        bx.plot(e, i, "o", color="#7b858c", ms=6.2, zorder=2, label="EEG only" if i == 0 else None)
        bx.plot(f, i, "o", color="#2878b7", ms=6.2, zorder=3, label="With language model" if i == 0 else None)
        bx.text(max(e, f) + 2, i, f"{e:.1f} to {f:.1f}", fontsize=6, va="center")
    bx.set_yticks(range(len(lv)))
    bx.set_yticklabels([n for n, *_ in lv], fontsize=7)
    bx.set_xlim(25, 100)
    bx.set_ylim(len(lv) - 0.4, -0.9)
    bx.set_xlabel("Character accuracy (%)")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False, fontsize=6.3, handletextpad=0.3, columnspacing=1.0)
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    bx.text(-0.22, 1.02, "(b)", transform=bx.transAxes, fontweight="bold", va="bottom")

    S.save(fig, "fig4_fusion_forest.pdf")


if __name__ == "__main__":
    main()
