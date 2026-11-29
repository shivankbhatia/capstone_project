# Novelty lock-in: figures, positioning, Study D Holm (tasks F, P, H)

Brief for a local Claude Code session in this repo. Manuscript: `paper/manuscript_v2.tex` (elsarticle; bib `paper/references_v2.bib`). Prior task log: `paper/NOVELTY_TASKS.md` (read its appended results first).

## Hard rules (unchanged from NOVELTY_TASKS.md)
1. Never modify `splits/`, existing `results/tables/*.json`, or any existing `*.started` marker.
2. New code only under `scripts/posthoc/` (analysis) and `scripts/figures/` (plots). Do not modify locked builders/evaluators.
3. Anything that reads held-out labels is post hoc: new run-once marker, output tagged `"tier": "post_hoc_sensitivity"`, no tuning.
4. A re-scoring is trusted only after it reproduces the locked per-character records exactly.
5. Record git hash, lock/manifest SHA-256s and seeds in every output.
6. Manuscript edits: make them, then show me a diff summary. Do not change any reported number without citing the JSON it comes from. Do not commit.

Order: **H first** (it changes a number used in figure/text), then **F**, then **P**.

---

## H — Study D ablation: re-score rungs 2–4 against cued targets, recompute Holm
Why: the paper currently reports rung1−rung0 under cued targets as uncorrected p=.052 with a Bonferroni bound, because rungs 2–4 were not re-scored.
- Use the existing `wt_e7b133c` worktree (or recreate it at `e7b133c`), the same code path and cued-target definition used for rungs 0–1 in the previous session.
- Sanity gate: rungs 2–4 under the locked reference must reproduce the locked records in `results/tables/ablation_ladder_clean_m0.json` exactly (per rung, all records).
- Re-score rungs 2, 3, 4 against cued targets (same 340-character population as rungs 0–1; same two no-target-flash characters dropped).
- Stats exactly as locked: per-subject paired Wilcoxon, subject bootstrap 10,000 reps seed 0, Holm over the five planned contrasts 1v0, 2v1, 3v1, 4v1, 4v2.
- Output: `results/tables/posthoc_h_ablation_cue_holm.json` (+ marker `posthoc_h_ablation_cue.started`).
- Manuscript: replace "uncorrected $p=.052$, Bonferroni bound .258" (Results §Reference definition, Table `tab:cue`, and the Methods post hoc item that says Holm cannot be recomputed) with the Holm-adjusted value; add rungs 2–4 cued-target accuracies to Results §Retrieval rungs. Remove the limitation sentence about the non-recomputable Holm adjustment in the Discussion.

## F — Three figures
Style: one shared palette across all figures, colour-blind safe (e.g. EEG-only = grey `#7f7f7f`, fused = blue `#1f77b4`, decoded-context = orange `#ff7f0e`); vector PDF at single-column width 3.5 in (Fig. 1 may be double-column 7.2 in); 8 pt fonts; no titles inside the image (captions carry them). Save to `paper/figures/` as `fig1_pipeline.pdf`, `fig2_depth_curve.pdf`, `fig3_subject_gains.pdf`. Scripts in `scripts/figures/`, each reading only existing result JSONs.

**Fig. 1 — Pipeline and evidence tiers (double column).**
Left: data flow — EDF events → preprocessing (1–12 Hz, 0–0.8 s) → M0 + temperature → key posterior → ⊕ DistilGPT-2 prior (α) → sequential decoder / stopping. Right: the five evidence tiers of Table `tab:evidence-tiers` with the population each uses, and arrows showing that locked one-shot evaluation sits behind hash-pinned manifest + run-once marker. Draw with matplotlib patches or TikZ (TikZ preferred if it compiles cleanly in the manuscript); keep text ≥ 7 pt.

**Fig. 2 — Study Q accuracy vs sequence depth (single column).**
Source: `results/tables/study_q_test_once.json` → `metrics` accuracy-vs-depth block (fused and EEG-only, locked reference). x = sequences 1–10, y = accuracy (%). Solid lines for depths 1–4 (all 1,296 characters), dashed for 5–10 with the number of contributing characters annotated or shown as a light bar on a secondary axis (selection-biased; say so in the caption). If the post hoc JSONs contain the same curve under cued targets, add it as a second panel (b); otherwise one panel.
Caption must state: locked reference, teacher-forced context, one-shot artifact, depths >4 selection-biased.

**Fig. 3 — Per-subject fusion gains, Study Q (single column).**
Source: per-subject accuracies in `study_q_test_once.json` (locked) and the T2a / cued-target post hoc JSONs. 36 subjects; three columns of points (or a dot-and-line plot): locked reference (teacher-forced), cued target (teacher-forced), cued target (decoded context); y = fused − EEG-only (points); zero line; mean ± 95% CI from the existing bootstrap results overlaid. Colour or marker by stimulus condition. Reported means must equal the manuscript numbers (+3.55, +7.72, +4.94).

Insert all three into the manuscript with `\begin{figure}` / `figure*` environments, `\includegraphics` (add `\usepackage{graphicx}`), labels `fig:pipeline`, `fig:depth`, `fig:gains`, and reference each once in the text (Methods §Overview → Fig. 1; Results §Depth profile → Fig. 2; Results §Reference definition / Decoded context → Fig. 3). Compile with `latexmk -pdf` and fix any float/overfull issues.

## P — Positioning checks for the reference-label finding (reading + targeted edits)
Goal: decide whether the finding is a *discovery* or a *documented-but-ignored channel semantic*, and how prior bigP3BCI work handled it. Do not overclaim.
1. **Descriptor.** Read `data/raw/bigP3BCI_dataset/README.md`, the PhysioNet page https://physionet.org/content/bigp3bci/1.0.0/ and, if fetchable, its `bigP3BCI_v1_0_0.pdf`. Record verbatim (≤ 1 sentence each) how `CurrentTarget`, `SelectedTarget`, `StimulusType` are defined, and whether the descriptor warns that `SelectedTarget` is the online decision.
2. **Gorenshtein et al. (2026, medRxiv, DOI 10.64898/2026.08.30.26361777).** Find which reference they scored against (cued target vs selection), how they segmented characters, and whether multi-character keys were handled. If the full text is not reachable, record that.
3. **Other bigP3BCI / BCI2000 P300 offline reanalyses** you can find quickly (search: "bigP3BCI", "SelectedTarget CurrentTarget BCI2000 P300 offline"): note any that state their reference definition.
4. Write findings to `paper/positioning_notes.md` (sources with URLs; short quotes ≤ 15 words).
5. Manuscript edits, depending on findings:
   - If the descriptor documents `SelectedTarget` as the online decision → reword the contribution bullet and Discussion to "quantifies the consequence of scoring against recorded selections" (not "finding").
   - If Gorenshtein et al. scored against selections → add one neutral sentence in Related Work §2.4 noting that their accuracies are agreement-with-online-decoder measures; if they used cues → cite them as using the cued reference. If unknown → say nothing about their labels.
   - Keep Table `tab:rw` unchanged unless a fact is verified.

## Done when
- `posthoc_h_ablation_cue_holm.json` exists and passed its sanity gate; manuscript updated with the Holm value.
- Three PDFs in `paper/figures/`, inserted and referenced; `latexmk` compiles without errors.
- `paper/positioning_notes.md` written; manuscript positioning edits made (or explicitly "no change" with reason).
- Append a short summary (numbers, files, deviations) to the bottom of this file. Nothing committed.

---

## Summary (appended by Claude Code session, 2026-11-29)

### H — done
- Output: `results/tables/posthoc_h_ablation_cue_holm.json` (tier `post_hoc_sensitivity`, status `completed`). Run-once marker: `posthoc_h_ablation_cue.started`. Script: `scripts/posthoc/h_ablation_cue_holm.py`.
- Code path: run from the `wt_e7b133c` worktree with the unmodified `_evaluate_run` and the unmodified locked `_statistics` (Holm over 1v0, 2v1, 3v1, 4v1, 4v2; subject bootstrap 10,000 reps, seed 0, from `ablation_lock.json`). The cue adapter is the same one as for rungs 0/1, with all rungs kept.
- Dry run first, on a clean training run (D_01_SE001_RC_Train01): cue path == locked path for all 5 rungs.
- Gates (all passed):
  1. The locked path reproduces `ablation_ladder_clean_m0.json`: 1,695/1,695 records, 0 mismatches, 339 per rung.
  2. The locked statistics block is reproduced for all 5 comparisons.
  3. Cue-path rungs 0/1 equal the earlier `partB` records (680/680).
- Population: 340 characters (2 with no cue dropped; 3 parsed-length guard substitutions), as for rungs 0/1.

| Rung | Cued-target accuracy | Contrast | Δ subject mean [95% CI] | Wilcoxon p | Holm p | +/=/− |
|---|---|---|---|---|---|---|
| 0 | 74.41 | 1v0 | +6.17 [+1.00, +11.44] | .052 | **.258** | 11/3/3 |
| 1 | 81.76 | 2v1 | +0.90 [−1.72, +3.48] | .575 | 1.000 | 8/4/5 |
| 2 | 83.82 | 3v1 | −1.18 [−3.76, +0.91] | .325 | 1.000 | 4/9/4 |
| 3 | 81.47 | 4v1 | +0.90 [−1.71, +3.48] | .575 | 1.000 | 8/4/5 |
| 4 | 83.82 | 4v2 | 0.00 [0, 0] | 1.000 | 1.000 | 0/17/0 |

- The Holm p for 1v0 equals the previously reported Bonferroni bound, because 1v0 has the smallest p in the family.
- Manuscript edits:
  - Methods post hoc item: now says all five rungs were re-scored and Holm was recomputed.
  - Results §Reference definition and Table `tab:cue`: "Holm-adjusted p=.258", plus "did not reject the null hypothesis after correction".
  - Results §Retrieval rungs: cued-target rungs 2–4 added.
  - Discussion limitation sentence on the non-recomputable Holm adjustment: removed.
  - **Additional edit:** the Discussion said the Study D gain "approached" correction against cued targets. This is now worded as not surviving correction under either definition (Holm .861 / .258), although the cued-target CI excludes zero.

### F — done
- `paper/figures/fig1_pipeline.pdf` (7.2 in), `fig2_depth_curve.pdf` (3.5 in), `fig3_subject_gains.pdf` (3.5 in). Scripts: `scripts/figures/{style,fig1_pipeline,fig2_depth_curve,fig3_subject_gains}.py`.
- Shared palette: EEG grey `#7f7f7f`, fused blue `#1f77b4`, decoded orange `#ff7f0e`. 8 pt fonts, no in-image titles.
- Fig. 3 asserts that its means equal +3.55 / +7.72 / +4.94; all three match.
- Fig. 2 has one panel only. No post hoc JSON contains a cued-target depth curve: T2a stores final-depth guesses only, and combining locked-context per-depth guesses with cue labels would be a hybrid curve.
- Fig. 1 is drawn in matplotlib, not TikZ, because no TeX was installed to verify TikZ.
- Manuscript edits:
  - Added `graphicx`.
  - Fig. 1 is referenced in Methods §Overview, Fig. 2 in the existing Results "Depth profile" paragraph (§4.4), and Fig. 3 in Results §Reference definition.
  - Partitions table: last column narrowed from .21 to .19\textwidth to fix a pre-existing 5.2pt overfull box.
- **Deviation:** compiled with `tectonic` (installed via Homebrew with author approval), not `latexmk -pdf`, because the machine has no TeX Live. No errors and no undefined references. One remaining 2.22pt overfull box comes from the page header/footer (output routine) and was there before these edits. Figures land on pp. 5, 9 and 10.

### P — done
- See `paper/positioning_notes.md`.
- Verdict: **documented semantic**, not a discovery.
  - The descriptor's Table 3 defines `Selected<Target/Row/Column>` as "Index of predicted target character/row/column". BCI2000 `P3SpellerTask` says it is set "upon classification".
  - Neither source explicitly warns against using it as ground truth.
- Gorenshtein et al. score against the cued target: "the symbol the participant was asked to select", with the online selection stored separately. Evidence: their data dictionary and code. The EDF→trial mapping function itself is unpublished.
  - Their segmentation is by `PhaseInSequence` trials.
  - Multi-character keys don't arise (6×6 single-cell grid).
- No other bigP3BCI reanalysis stating a reference definition was found.
- Manuscript edits:
  - Contribution bullet and Discussion reworded to "quantification of the consequence of scoring against recorded selections", citing the descriptor.
  - Related Work §2.4: one sentence citing the descriptor and Gorenshtein et al. as using the cued reference.
  - Table `tab:rw` unchanged.

### Noted, not changed
- Results §Study Q confirmatory test says "27 improved, 9 were unchanged". `study_q_test_once.json` (`metrics.by_condition_and_overall.overall.per_subject`) gives **25 improved, 11 unchanged, 0 declined**, matching the T2a reproduction. This is outside H/F/P, so it was left for the author.

Nothing committed.
