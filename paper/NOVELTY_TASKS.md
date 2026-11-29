# Novelty-strengthening tasks (T1, T2a, T3)

Brief for a Claude Code session run locally in this repo. Manuscript: `paper/manuscript_v2.tex`.
Results go into its red `\todo{T1}`, `\todo{T2a}`, `\todo{T3}` placeholders (Methods §"Post hoc sensitivity analyses", Results, Discussion, abstract).

## Hard rules (do not break)
1. Do **not** modify any file in `splits/`, any existing `results/tables/*.json`, or `results/tables/study_q_test_once.started`.
2. Do **not** modify the locked cache builders or one-shot evaluators. Write **new** scripts under `scripts/posthoc/`.
3. These analyses re-touch held-out data after the one-shot results are known → label every output `"tier": "post_hoc_sensitivity"`. No tuning on held-out data. No change to any locked method.
4. Each new held-out evaluator writes its **own** run-once marker (`results/tables/posthoc_<name>.started`) before reading labels, and refuses to run if it exists.
5. Record in each output JSON: git hash, lock SHA-256s used, manifest SHA-256, training-cache SHA-256, seeds, library versions.
6. CPU only, no neural networks. Studies are never pooled.
7. Study Q +3.55 points (Holm p=3.95e-5) remains the only confirmatory result.

## T1 — Leakage magnitude (Study D)
Question: how much did the 19-run train/manifest overlap inflate held-out accuracy?
- Build a **separate** training cache from the full 102-run historical pool (includes the 19 overlapping runs), using the locked M0 recipe: 1–12 Hz, baseline off, epoch −0.1..0.8 s, feature window 0..0.8 s, decimation 2, all common channels, no artifact rejection. Run list: `results/tables/classifier_protocol_audit.json`.
- Train M0 (SGDClassifier log_loss, L2 alpha=0.01, average=True, class_weight {0:1,1:5}, 5 passes, random_state 2000*) on 102 runs; refit the temperature on run-grouped OOF of the same 102 runs (sequence NLL), exactly as for the clean model.
  *Corrected 2026-11-29 from "random_state 42". The locked clean M0 that produced 78.40%/72.49% was fitted with random_state 2000: `_fit_final_models` in `scripts/evaluate_classifier_manifest.py` uses `lock["models"]["M0"].get("fit_sample_seed", 2000)`, and `finalist_lock.json` sets no M0 seed. Seed 42 (42+fold) is only used in the `run_classical_cv.py` OOF screen. Both T1 arms use 2000 so the training pool is the only difference; the refit clean model is coefficient-identical to the locked export.
- Evaluate on the frozen 57-run manifest with the **same** evaluator settings as the finalist comparison: α=0.1, τ=0.80, min 2, max 10.
- Compare with clean M0 (83 runs; existing 78.40% fused / 72.49% EEG-only).
- Report: fused and EEG-only accuracy, (a) on all manifest runs, (b) on the 19 overlapping RC/Train runs only, (c) on the 38 non-overlapping runs; paired per-subject Wilcoxon + subject bootstrap 95% CI (20,000 reps, seed 42). Also report on the 312 harmonized characters (exclude runs D_02_SE001_Dyn_Test01, D_07_SE001_Dyn_Test02, D_11_SE001_DynBigram_Test05, D_12_SE001_Dyn_Test03, D_17_SE001_DynBigram_Test01).
- Output: `results/tables/posthoc_t1_leakage_magnitude.json`.

## T2a — Decoded (free-running) context (Study Q)
Question: does the +3.55 gain survive when the LM context is the decoder's own output instead of the true targets?
- Reuse the locked Study Q setup exactly (`splits/studyq_classifier_lock.json`): clean M0 trained on 360 SE001/SE002 runs, T=1.692164566195408, α=0.1, DistilGPT-2 revision 2290a62, frozen special-key map, as-recorded depth on all 1,296 SE003 characters.
- Only change: after each character, append the **fused decision** (not the target) to the context.
- Report fused-decoded vs EEG-only and vs fused-teacher-forced: overall + 3 conditions, paired Wilcoxon, subject bootstrap (10,000 reps, seed 1907), Holm over overall+3 conditions; subjects improved/tied/declined.
- Output: `results/tables/posthoc_t2a_decoded_context.json`.

## T3 — Classical baseline (Study Q)
Question: is the Study Q classifier weak, or is the task hard?
- Shrinkage LDA (solver lsqr, shrinkage auto) on the same Study Q training cache/features as M0; temperature fitted on session-grouped OOF of SE001/SE002 only.
- Evaluate once on SE003 Test at recorded depth, EEG-only and fused (α=0.1, teacher-forced, same as the locked test).
- Report vs M0: overall + conditions, paired Wilcoxon, subject bootstrap (10,000, seed 1907).
- Output: `results/tables/posthoc_t3_lda_baseline.json`.

## Done when
Each JSON exists with the fields above, numbers are sanity-checked (EEG-only M0 on Study Q must reproduce 55.86%, clean M0 on Study D must reproduce 78.40%/72.49% before any new arm is trusted), and a short summary is appended to the bottom of this file.

## Summary (appended by Claude Code session, 2026-11-29)

### T1 — Leakage magnitude (Study D) — done
Output: `results/tables/posthoc_t1_leakage_magnitude.json` (tier `post_hoc_sensitivity`, status `completed`).

- **Sanity gate passed:** clean M0 re-evaluated in the same pass reproduces 78.40% fused / 72.49% EEG-only on 338 characters, with 0 mismatches across all 349 per-character records vs `classifier_manifest_eval.json`. The clean T refit from scratch reproduces 4.1869360663, and the clean M0 coefficients are bit-identical to the locked export.
- **102-run cache:** `data/cache/posthoc_t1_contaminated_102run_1_12_no_baseline.h5` (104,040 epochs). The 83 clean runs in it are bit-identical to the locked clean cache. Refit T for the 102-run arm = 3.578.
- **Results (M0_102 − M0_clean; subject-level Wilcoxon, subject bootstrap 20,000 reps, seed 42):**

| Subset | chars | Fused clean → 102 | Δ pooled / subject-mean [95% CI], p | EEG-only clean → 102 | Δ pooled / subject-mean [95% CI], p |
|---|---|---|---|---|---|
| All 57 runs | 338 | 78.40 → 79.59 | +1.18 / +0.61 [−1.66, +2.94], p=.59 | 72.49 → 72.78 | +0.30 / +0.12 [−1.89, +2.12], p=.94 |
| 19 overlap RC/Train runs | 114 | 86.84 → 88.60 | +1.75 / +1.79 [−2.38, +5.95], p=.45 | 79.82 → 80.70 | +0.88 / +0.60 [−4.17, +4.76], p=.92 |
| 38 non-overlap runs | 224 | 74.11 → 75.00 | +0.89 / −0.01 [−2.62, +2.59], p=.92 | 68.75 → 68.75 | +0.00 / −0.38 [−2.54, +1.85], p=.69 |
| Harmonized | 312 | 79.17 → 80.77 | +1.60 / +1.52 [−0.93, +4.31], p=.33 | 73.72 → 74.68 | +0.96 / +0.95 [−0.72, +2.68], p=.29 |

  Interpretation: training on the 19 overlapping runs inflated held-out accuracy by about 1–2 points at most. All CIs include 0, and mean sequences are unchanged (3.82 vs 3.82). The overlap was not a large driver of the Study D numbers.
- **Deviations / incidents (all recorded in the JSON):**
  1. M0 `random_state` = 2000 (the brief originally said 42; corrected above with the reason). 2000 is what the locked clean M0 actually used (`_fit_final_models` default). Author-approved, so that only the training pool differs between arms.
  2. **Aborted attempt 1.** Marker `posthoc_t1_leakage_magnitude.started` was claimed with the HEAD evaluator. It crashed on manifest run 6 (zero-coverage character) after scoring 5 runs in memory. No accuracy was computed or seen.
     - Root cause: the locked result was produced at commit `e16ed22`. Commit `88d19ec` later refactored `_evaluate_run` (zero-coverage characters now crash), and `llm_predictor.py` also changed, so **the HEAD Study D evaluator no longer reproduces the locked numbers**.
     - Approved re-run under `posthoc_t1_leakage_magnitude_r2.started`, with evaluator/LM/fusion code taken unmodified from a worktree pinned at `e16ed22`. Locks and manifest are byte-identical at both commits.
  3. Run-once markers: `posthoc_t1_cache.started`, `posthoc_t1_leakage_magnitude.started` (aborted), `posthoc_t1_leakage_magnitude_r2.started`.

### T2a, T3 — done (see the target-definition finding below before using any number)
Code-drift check: since the locked SE003 run (`f5010b0`), only trivial changes touch the Study Q path (an optional `model_names` arg; a no-op filter guard), so HEAD code was used. Both runs passed the sanity gate: M0 teacher-forced records match `study_q_test_once.json` on all 1,296 characters (EEG-only 55.86%, fused 59.41%, 0 mismatches), and the locked contrast reproduces at +3.55, Holm p = 3.95e-5. All statistics below are subject-level paired Wilcoxon with subject bootstrap (10,000 reps, seed 1907) and Holm across overall + 3 conditions. Δ = mean subject-level difference in points.

On SE003, the locked reference equals the cued target for only **73.7%** of the 1,296 characters (cue defined for all 1,296; none ambiguous).

**T2a — decoded context** (`results/tables/posthoc_t2a_decoded_context.json`)

| Reference | Contrast | Overall Δ [95% CI] | Holm p | +/=/− subj | Per-condition Δ (CI / Gr→C / Gr→W) |
|---|---|---|---|---|---|
| Locked | Decoded fused − EEG-only (58.95 vs 55.86) | +3.09 [+2.08, +4.17] | 5.0e-5 | 24/12/0 | +3.03 / +2.55 / +3.63, all Holm < .03 |
| Locked | Decoded − teacher-forced fused | −0.46 [−1.00, 0.00] | .49 | 3/24/9 | none significant |
| Cue | Teacher-forced fused − EEG-only (76.39 vs 68.67) | +7.72 [+6.02, +9.49] | 3.0e-6 | 32/4/0 | +7.07 / +6.94 / +8.97, all Holm < .01 |
| Cue | Decoded fused − EEG-only (73.61 vs 68.67) | +4.94 [+3.55, +6.40] | 9.0e-6 | 29/7/0 | +5.30 / +3.47 / +5.98, all Holm < .02 |
| Cue | Decoded − teacher-forced fused | −2.78 [−3.86, −1.85] | 1.2e-4 | 0/14/22 | −1.77 / −3.47 / −2.99, all Holm < .04 |

The gain survives free-running context under both definitions, in every condition, and no subject declines. Under the locked reference, decoded and teacher-forced context score almost the same, which fits the "teacher-forced" context being the online speller's (error-containing) output. Against cued targets, true teacher forcing is optimistic by about 2.8 points.

**T3 — shrinkage-LDA baseline** (`results/tables/posthoc_t3_lda_baseline.json`; temperature in `posthoc_t3_lda_temperature.json`)
- LDA: lsqr, Ledoit–Wolf `auto`, priors [0.5, 0.5] (project convention for LDA arms). It uses a streaming implementation matching sklearn to a relative difference of 3e-14. Temperature T = 1.046 was fitted on subject×session GroupKFold(3) OOF of SE001/SE002 only, the same scheme that reproduces the M0 T exactly. OOF epoch AUC: LDA 0.777 vs M0 0.746.

| Reference | Contrast | Overall (LDA vs M0) | Δ [95% CI] | Holm p | +/=/− subj |
|---|---|---|---|---|---|
| Locked | EEG-only | 60.34 vs 55.86 | +4.48 [+1.62, +7.25] | .0024 | 27/2/7 |
| Locked | Fused (teacher-forced) | 62.96 vs 59.41 | +3.55 [+0.93, +6.10] | .020 | 24/4/8 |
| Cue | EEG-only | 74.00 vs 68.67 | +5.32 [+1.85, +9.03] | .0071 | 23/5/8 |
| Cue | Fused (teacher-forced) | 79.40 vs 76.39 | +3.01 [0.00, +6.48] | .19 | 18/8/10 |

- LDA's own fusion gain: +2.62 (locked, Holm 3.2e-4) and +5.40 (cue, Holm 4.0e-6), compared with M0's +3.55 and +7.72.
- Interpretation: a standard shrinkage LDA beats M0 by about 4.5–5.3 points EEG-only, so the Study Q classifier is somewhat weak. The task is still hard: about 26% of characters are wrong even for LDA against cued targets. The LM gain persists on the stronger classifier but shrinks, as expected when the EEG evidence is better. Per-condition, the LDA advantage is driven mainly by Grey-to-White and is not significant for ColorIntensification.

**Note on markers and outputs:** `posthoc_t2a_decoded_context.started` and `posthoc_t3_lda_baseline.started` were each claimed before vault access. `posthoc_t3_lda_temperature.json` is a training-only artifact. The Study Q scripts are in `scripts/posthoc/` (`studyq_common.py`, `streaming_lda.py`, `t2a_decoded_context.py`, `t3_lda_baseline.py`).

### Finding: reference labels are online selections, not cued targets (found 2026-11-29 while preparing T2a/T3)
- `parse_bigp3bci_edf` (src/data/batch_preprocess.py) uses the EDF `SelectedTarget` channel as ground truth whenever it has pulses (all Dyn/DynBigram files; Study Q group-flash files). `SelectedTarget` is the online speller's selection. The cue the participant was told to spell is `CurrentTarget`, which the per-flash training labels also follow.
- The locked Study Q evaluator requires vault target == parsed `SelectedTarget` string, so the locked SE003 references are online selections.
- Diagnostics on non-held-out data only (SE003 untouched). Scripts are in the session scratchpad: `diag/selected_vs_current.py`, `diag/test_runs_selected_vs_current.py`.
  - 360 Q SE001/SE002 Train runs: SelectedTarget = cue for 5.8% of 2,592 characters (no trained online classifier).
  - 360 Q SE001/SE002 Test runs: SelectedTarget = cue for **82.7%** of 2,592 characters. By condition: ColorIntensification 82.1%, Grey-to-Color 86.8%, Grey-to-White 79.0%. By subject: 47.2%–98.6%, median 86.1%.
- Implication, if SE003 is similar: about 1 in 6 SE003 reference characters is not the cued target. Locked Q accuracies (55.86% EEG-only, the +3.55 fused gain) would then measure agreement with the online decoder, and the teacher-forced LM context contains the online speller's errors. Study D Dyn/DynBigram references (part of the manifest numbers and T1) come from the same code path and need the same check.
- Status: resolved for T2a/T3 by reporting both definitions (see the T2a/T3 summary above). Observed on SE003: locked reference = cue for 73.7% of characters. Under cued targets, locked M0 is 68.67% EEG-only / 76.39% fused (+7.72), compared with the locked 55.86% / 59.41% (+3.55). Study D re-scored 2026-11-29: see "Study D cued-target re-scoring" below.
- **Study D check (167 non-manifest Dyn/DynBigram runs, 1,002 characters):** SelectedTarget = cue for **90.1%** (Dyn 89.2%, DynBigram 91.0%; by subject 70.8%–96.7%). Script: `diag/studyd_selected_vs_current.py`.
- **Vault = joined selection stream.** For all 360 Q SE001/SE002 Test runs, the vault string equals the joined SelectedTarget labels exactly. In 137 of them it also equals the cue, because the online speller made no errors. Script: `diag/vault_vs_streams.py`.
- **Second defect: misalignment after multi-letter keys.** Selections can be multi-letter keys (`Bs`, `Del`, `Home`, …). The locked evaluator joins the vault entry into one string and indexes it per character, so every reference after a multi-letter selection is shifted. Example: Q_01_SE002_Grey-to-White_Test06 has 7 selections D,R,I,V,Bs,A,G → vault `DRIVBsAG`, so characters 5 and 6 are scored against `s` and `A`; the cue was DRIVING.
- Author decision (2026-11-29): T2a and T3 report both definitions. (i) Locked reference: sanity gate reproduces the locked records. (ii) Cued target: per character, the unique cell lit in every target-labelled flash (the same labels the classifier trains on), which also gives cued-target versions of the locked M0 EEG-only and teacher-forced fused numbers.

### Study D cued-target re-scoring (post hoc correction) — done 2026-11-29
Author decision: the locked results remain confirmatory. Cued-target re-scoring is reported as a post hoc correction, with both definitions shown. Output: `results/tables/posthoc_studyd_cue_rescore.json` (merged), with per-character records in `posthoc_studyd_cue_rescore_partA_finalist_t1.json` and `posthoc_studyd_cue_rescore_partB_ablation.json`. One run-once marker for the whole re-score: `posthoc_studyd_cue_rescore.started`. Orchestrator and workers are in `scripts/posthoc/studyd_cue_*.py`.

- **Code versions.** Each part ran from the code of its original one-shot run.
  - Finalist and T1: worktree pinned at `e16ed22`.
  - Ablation: worktree pinned at **`e7b133c`**, not e16ed22. The ablation script did not exist at e16ed22; it ran at e7b133c with a changed LLM predictor and special-key map.
- **Method.**
  - Cued target = majority target row and column code among the character's target-labelled flashes.
  - Validated on 167 non-manifest Dyn/DynBigram runs: equals `CurrentTarget` for 1,000/1,002 characters (2 undefined, 0 disagreements).
  - Cued keys were fed into the unmodified evaluators through input adapters only (`studyd_cue.py`). They replace the scoring target and the teacher-forced context, and the ablation's string tokenizer is bypassed with an explicit key list.
  - Dry run on a clean training run: adapters give records identical to the locked path.
- **Sanity gates (all passed).** Re-running each original evaluator on the locked targets reproduced every record:
  - finalist M0 349/349 and M3a 349/349
  - T1 M0_102 349/349
  - ablation rungs 0/1 678/678
- **Reference agreement on the manifest (locked vs cue):** RC/Train 114/114 (100%), because the parser takes RC targets from cue blocks. Dyn/DynBigram 186/210 (88.6%) in runs where the locked string tokenizes to the right length; 3 runs mis-tokenize (the `EC`-split runs). Ablation cue path: 2 characters with undefined cue dropped; parsed-length guard substituted in those same 3 runs.
- **Population:** 340 scored characters under cued targets (2 zero-coverage), vs 338 under the locked definition.

| Analysis | Locked (confirmatory) | Cued target (post hoc correction) |
|---|---|---|
| Finalist M0 fused / EEG-only | 78.40 / 72.49 (n=338) | **84.12 / 74.71** (n=340) |
| Finalist M3a fused / EEG-only | 74.26 / 60.95 | 79.12 / 62.06 |
| M3a − M0 fused (subject Δ, 95% CI, Holm p; 20,000 reps, seed 42) | −4.20 [−10.25, +1.08], p=.266 | −4.66 [−10.42, +0.39], p=.168; 3/6/8 better/tied/worse |
| Ablation rung 0 (EEG-only) / rung 1 (fixed LM, w=0.85) | 70.80 / 75.81 (n=339) | **74.41 / 81.76** (n=340) |
| Rung 1 − rung 0 (subject Δ, 95% CI; 10,000 reps, seed 0) | +3.79 [−1.29, +9.08], p=.172, Holm .861 | **+6.17 [+1.00, +11.44]**, p=.052; Holm not recomputable (rungs 2–4 not re-scored), Bonferroni-5 upper bound .258; 11/3/3 |

T1 under cued targets (M0_102 − M0_clean; subject Δ [95% CI], two-sided Wilcoxon p; 20,000 reps, seed 42):

| Subset | chars | Fused clean → 102 | Δ fused | EEG-only clean → 102 | Δ EEG-only |
|---|---|---|---|---|---|
| All 57 runs | 340 | 84.12 → 84.71 | +0.41 [−1.48, +2.34], p=.68 | 74.71 → 73.24 | −1.21 [−3.73, +0.98], p=.47 |
| 19 overlap RC/Train | 114 | 86.84 → 88.60 | +1.79 [−2.38, +5.95], p=.45 | 79.82 → 80.70 | +0.60 [−4.17, +4.76], p=.92 |
| 38 non-overlap | 226 | 82.74 → 82.74 | −0.65 [−2.78, +1.39], p=.59 | 72.12 → 69.47 | −2.60 [−5.38, −0.29], p=.046 (uncorrected) |
| Harmonized-run subset | 310 | 84.52 → 85.48 | +1.14 [−1.09, +3.83], p=.48 | 75.16 → 75.16 | +0.42 [−0.85, +1.80], p=.59 |

Reading:
- Against cued targets, Study D absolute accuracies rise, mainly on Dyn/DynBigram (M0 fused 74.1 → 82.7). RC/Train is unchanged.
- The LM ablation gain (rung 1 − rung 0) grows from +3.79 to +6.17, and its subject-bootstrap CI now excludes 0. The uncorrected Wilcoxon p is .052, and a Holm-family p cannot be stated without re-scoring rungs 2–4.
- M3a still does not beat M0.
- The T1 conclusion is unchanged: the overlap did not inflate held-out accuracy (all CIs for the main contrasts include 0).
- The "harmonized" subset here keeps characters from all runs except the 5 excluded runs; under cued targets it has 310 characters, not 312.
