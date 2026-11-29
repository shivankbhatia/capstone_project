# Prototype → deterministic presentation demo (tasks A–F)

Brief for a local Claude Code session. App: `prototype/` (`server.py`, `app.js`, `index.html`, `styles.css`, "Neural Type"). Paper numbers: `paper/manuscript_v2.tex` and `paper/tables/*.tex`.

Goal: a demo that (1) opens on something that works, (2) plays identically every run, (3) shows the paper's effect with the paper's settings and numbers, (4) is short and readable for a non-expert audience, (5) stays honest (recorded vs simulated always labelled).

## Rules
1. Never modify `splits/`, existing `results/tables/*`, or any `*.started` marker. Do not touch locked evaluators; reuse them read-only.
2. Demo data are **precomputed** by a script into `prototype/demo_data/*.json`; the browser plays them back. No model inference at presentation time.
3. Every number shown in the UI comes from those JSONs or from `results/tables/*.json`; none typed by hand.
4. Keep the current code working until the new mode passes its checks; then remove dead paths. Do not commit; show a diff summary at the end.

## Live-test findings this brief fixes (2026-11-29)
- Replay used the old `run_pipeline` scoring path: 18 sessions gave 61.6% → 65.2%, vs paper 72.49% → 78.40% (M0, finalist) / 70.80% → 75.81% (ladder); EEG-only ran 10 sequences on most characters.
- Fixed LM used α = 0.85; the paper's prespecified tests (Q, E, G) use α = 0.1.
- Replay targets are online selection strings (e.g. `DRIVMS`, `PauseQ0CEC`), not cued targets.
- Default screen empty without `--allow-heldout-eval`.
- Simulation is always 100% correct and the LM arm used more sequences than EEG-only (23 vs 22 on "PLEASE HELP").
- Replay ~13 s/char on "Fast"; simulation ~4 s/char.
- Stale/wrong text: "saved SWLDA classifier" (model is M0); simulation runs end with "Frozen replay result… Backend result reproduced"; header "Study D replay" in simulation; research jargon ("Research arm", "RAG is disabled", "Evidence boundary", "Load backend run", "G3 no-go").
- Multi-character keys concatenate in decoded text ("LISTabE3", "RIGBsTK").
- Simulated flash scores constant (0.72 / 0.03).
- Status label overlap ("RECORDED RC ORDER0.27"); progress hits n/n while badge says "in progress"; waveform below the fold.

## A — Precompute faithful replays
`scripts/demo/build_demo_replays.py`:
- Use the **locked M0 scorer and locked sequence-scoring code** (the path that reproduces `classifier_manifest_eval.json`, i.e. `e16ed22` / shared `src/evaluation/sequence_scoring.py` as pinned in `splits/baseline_d_lock.json`). Temperature 4.1869360663. Stopping τ = 0.80, min 2, max 10.
- Reference = **cued target** (cell lit by every target-labelled flash = `CurrentTarget`), never `SelectedTarget`. Teacher-forced cued context for the prior.
- Prior: DistilGPT-2 revision 2290a62, current full-continuation predictor + `configs/llm/special_key_map.json`. Arms: EEG-only (α = 0) and fixed fusion **α = 0.1** (paper setting). Also store α = 0.85 for an optional toggle.
- **Parity gate:** for all manifest runs, EEG-only and α = 0.1 per-character decisions must equal the cued-target post hoc records already produced (Study D finalist re-scoring, 340 characters). Abort if any mismatch.
- Per session, store per character: target key, per-sequence flash list (stimulus code, keys lit, calibrated target probability), posterior top-5 after each sequence, prior top-5, stop depth, decision, correct — for both arms.
- **Curate 4 sessions** for the demo automatically: choose single-key-target sessions (no multi-character targets) where fused accuracy ≥ EEG-only, covering one RC/Train and one Dyn run, plus **one honest session where fusion changes nothing or hurts** (kept as the last, optional item). Record the selection rule and the chosen IDs in `demo_data/manifest.json`. Do not hand-pick on looks.
- Also export a `demo_data/paper_summary.json` with the paper headline numbers read from result JSONs: Study Q +3.55 [2.47, 4.78], E +4.87, G +5.54 (cued), Study D M0 72.49 → 78.40.

## B — Rebuild the simulation with realistic noise (keep, clearly labelled)
- Replace `_synthetic_eeg` with draws from the **empirical calibrated M0 flash-score distributions** (target vs non-target, from Study D clean OOF scores), fixed seed per (message, character, sequence). Errors must be possible; the LM must be able to help.
- Same decoder, stopping and α = 0.1 as A. Label everywhere: "Simulated EEG (scores sampled from recorded Study D distributions)".
- Precompute the AAC preset ("I NEED WATER") and 2 more preset sentences into `demo_data/sim_*.json`; custom text may still run live but uses the same sampler and seed.
- Sanity check printed by the script: over 50 random seeds on the presets, report EEG-only vs fused accuracy and sequences; fused should not be systematically worse. Report the numbers; do not tune the sampler to make fusion look good.

## C — Demo UI
- Default view: **Recorded replay**, first curated session loaded, no flag needed (precomputed data contain no extra held-out exposure beyond what the paper reports; keep `--allow-heldout-eval` only for the old live path, or remove that path).
- **Side-by-side**: EEG-only and LM-assisted (α = 0.1) keyboards play the same session in sync; live counters for characters correct and sequences used under each.
- Controls reduced to: Session (curated list + presets), Play / Pause / Restart, Speed (1× / 2× / 4×). Target: one 6-letter word ≈ 15–20 s at 2×.
- Show the next-character prior as a small bar list (top 3) only in the LM column.
- Decoded text: render multi-character keys as tokens/chips (e.g. ⌫ for Bs, ␣ for Sp), never concatenated letters.
- End card after a run: this session's result + the paper's three prespecified gains from `paper_summary.json`, with one-line caveat "offline replay of recorded EEG; not a live user".
- Remove jargon: "Research arm", "Evidence boundary", "RAG is disabled", "Load backend run", "G3 no-go", "scan_mode". Replace with plain labels ("Without language model" / "With language model").
- Correct labels: classifier "M0 (logistic, calibrated)"; simulation never uses replay wording; header reflects the active mode.

## D — Fix visual bugs
- Status line overflow ("…ORDER0.27"): separate fields, truncate with ellipsis.
- Progress/badge consistency: badge flips to complete only when playback finishes.
- Move the waveform/evidence panel into view (or collapse to a compact sparkline under the keyboard).
- Check at 1280×800 and 1920×1080 (projector) without scrolling for the main area.

## E — Determinism checks (script + manual)
- `scripts/demo/check_demo.py`: load each demo JSON twice and via the API; assert byte-identical payloads; assert UI-facing numbers equal the JSON; assert paper_summary values equal the result JSONs.
- Run the server cold twice; record total time to first frame and per-session playback time at 2×.

## F — Video-ready
- Add a "presentation" URL flag (`?present=1`) that hides dev controls, enlarges fonts, and auto-plays: curated session 1 → session 2 → AAC simulation → end card.
- Write `prototype/DEMO_SCRIPT.md`: 90-second narration outline matched to the auto-play sequence (what to say at each step). The narration is for the author to record in their own voice.

## Done when
- Parity gate passes; 4 curated sessions + 3 simulations precomputed; UI opens on a working replay; side-by-side playback; jargon removed; bugs fixed; `check_demo.py` passes; `?present=1` auto-plays end to end.
- Summary appended to this file (selected sessions and why, parity result, simulation sanity numbers, timings). Nothing committed.

---

## Summary of work (2026-11-29)

**A — Faithful replays (`scripts/demo/build_demo_replays.py`, `build_paper_summary.py`).**
Runs inside the e16ed22 worktree (the code behind `classifier_manifest_eval.json`), using the same pattern as the cued re-scoring: copy the script into the worktree, verify the copy hash, run the worker. M0 is refit through the locked `_fit_final_models` (seed 2000, T = 4.1869360663, τ = .80 / min 2 / max 10, α = 0.1 from `splits/finalist_lock.json`). For each of the 57 manifest runs, the script runs the unmodified `_evaluate_run` on cued targets (`studyd_cue.KeySeq`) and builds a per-sequence trace with the same arithmetic.
- **Parity gate: PASSED.** 342/342 records (340 scored + 2 zero-coverage) match `posthoc_studyd_cue_rescore_partA_finalist_t1.json` (model M0) on decision, correctness and stop depth for EEG-only and α = 0.1, on both the locked path and the trace. Mismatches: 0 / 0.
- **Predictor deviation from the brief.** The brief asks for the *current* full-continuation predictor, but the cued finalist reference records were produced with the *earlier* prefix predictor of e16ed22 (manuscript §Prior says so explicitly). With the current predictor, α = 0.1 differs on 153/342 records, so the gate cannot pass with it. The replays therefore use the locked e16ed22 predictor, which is the one behind the paper's Study D M0 numbers (72.49% → 78.40%). The current predictor's top-5 and decisions are stored next to it for reference. The simulations (B) and live custom text use the current predictor; their data files say so.
- Note: the shared `src/evaluation/sequence_scoring.py` SHA-256 does not match the value pinned in `splits/baseline_d_lock.json` (5c5f5e…; no commit has that hash). Parity is therefore established against the evaluator that produced the records (e16ed22 `_evaluate_run`), not that module.
- α = 0.85 is stored per character (`lm_085`); the UI shows it only with `?alpha=0.85` (no extra control).
- **Curation (automatic; rule stored in `demo_data/manifest.json`).** I first ranked by largest gain. That picked showcase runs (EEG-only 0/6 → 3/6) that overstate the effect, so the final rule picks *typical* sessions: single-key cued targets only (55/57 eligible), gain ≥ 0, ranked by distance to the pooled cued Study D gain (+9.41 points), then sequences saved, then run_id.

  | # | Run | Role | Intended | EEG-only | With LM (α = 0.1) |
  |---|---|---|---|---|---|
  | 1 | D_09_SE001_RC_Train04 | typical RC/Train | COURSE | 5/6, 44 seq | 6/6, 20 seq |
  | 2 | D_13_SE001_Dyn_Test05 | typical Dyn | TAUGHT | 3/6, 44 seq | 4/6, 25 seq |
  | 3 | D_07_SE001_RC_Train05 | typical, any | DEGREE | 4/6, 49 seq | 5/6, 26 seq |
  | 4 | D_03_SE001_DynBigram_Test08 | honest: LM hurts (optional, last) | 764070 | 5/6, 21 seq | 4/6, 21 seq |
- `paper_summary.json`: Study Q +3.55 [2.47, 4.78]; E +4.87 [3.13, 6.61]; G +5.54 [3.32, 7.78]; Study D M0 72.49 → 78.40. Each value stores its source file, key path and file SHA-256.

**B — Simulation (`scripts/demo/sim_core.py`, `build_demo_sims.py`).** Flash scores are drawn from the empirical `M0_calibrated` OOF scores of the Study D clean training pool (9,960 target and 74,700 non-target flashes; no held-out run). The seed is sha256(seed | message | char | sequence). Decoder, stopping and α match A. Presets: "I NEED WATER", "PLEASE HELP", "THANK YOU" (seed 0). Every surface is labelled "Simulated EEG (scores sampled from recorded Study D distributions)".
- **Sanity check (50 seeds per preset, not tuned):**

  | Preset | EEG-only accuracy | EEG-only seq/char | With LM accuracy | With LM seq/char | Seeds better/tied/worse |
  |---|---|---|---|---|---|
  | I NEED WATER | 94.33% | 6.98 | 95.00% | 6.60 | 6/41/3 |
  | PLEASE HELP | 92.18% | 6.76 | 93.64% | 6.18 | 9/39/2 |
  | THANK YOU | 92.00% | 6.85 | 94.67% | 6.49 | 12/37/1 |
  | Pooled | 92.84% | 6.87 | 94.44% | 6.42 | |

  Errors occur, and fusion is not systematically worse. Simulated depth (≈6.9 sequences/char) is higher than recorded Study D EEG-only depth, because the sampler draws flashes independently.
- Observation: after a trailing space (e.g. "I NEED "), the current predictor ranks ␣ ! ? highest. That is the paper predictor's behaviour and is shown as is.

**C/D — UI (`prototype/index.html`, `app.js`, `logic.js`, `styles.css`; old UI replaced).**
- Opens on recorded replay 1 with no flag.
- Side-by-side "Without language model" / "With language model (weight 0.1)" keyboards play the same session character by character, with live correct and sequence counters.
- Controls: Session, Play/Pause, Restart, 1×/2×/4×.
- The LM column shows a top-3 prior bar list.
- Multi-character keys render as chips (␣ ⌫ ⏎ …).
- End card shows the session result, the paper's three prespecified gains and Study D, plus the caveat.
- Jargon and stale labels removed; the classifier is shown as "M0 (logistic, calibrated)"; the header follows the mode.
- Status fields are separate pills with ellipsis. The badge reads Complete only at the end of playback. The evidence panel is a compact per-flash sparkline under the keyboards.
- Main area fits 1280×800 and 1920×1080 without scrolling (checked in headless Chrome screenshots).
- `server.py` now serves only the precomputed JSON (byte-for-byte), `POST /api/demo/simulate` and an optional timing log. The live replay path, `--allow-heldout-eval`, `/api/replay`, `/api/samples` and `/api/flash_trace` are removed. `tests/test_prototype_api_contract.py` was rewritten for the new contract; ReplayService tests were dropped from `tests/test_prototype_flash_plan.py`.
- Two bugs found and fixed during testing:
  1. Dyn runs contain partial final sequences (9–16 flashes). The schedule now uses the recorded flash count per sequence, and `check_demo.py` sweeps every playback position.
  2. Playback is timer-driven, because rAF can stop in headless Chrome.

**E — Checks (`scripts/demo/check_demo.py`): ALL 58 CHECKS PASSED.** Covered:
- Byte identity: disk ×2 and cold API ×2.
- UI numbers computed by `logic.js` under JavaScriptCore equal the JSON and the stored summaries, for both α arms.
- `paper_summary` equals values re-derived from the result JSONs.
- Simulations regenerate byte-identically.
- Parity recorded; grid order; recorded/simulated labels; no banned jargon.

Full pytest: 82 passed.
- **Timings** (headless Chrome, real time, cold server):

  | | Cold run 1 | Cold run 2 |
  |---|---|---|
  | Server ready | 60 ms | 64 ms |
  | Server start to first frame | 428 ms | 440 ms |
  | Full `?present=1` sequence | 93.2 s | 93.2 s |

  | Playback at 2× | Seconds |
  |---|---|
  | replay 1 | 19.8 |
  | replay 2 | 19.4 |
  | replay 3 | 21.7 |
  | replay 4 | 10.3 |
  | sim 1 | 38.6 |
  | sim 2 | 37.0 |
  | sim 3 | 28.8 |

  Measured playback matched the schedule to within 25 ms in every case.

**F — `?present=1`** hides the controls, enlarges fonts and auto-plays: title → replay 1 → result → title → replay 2 → result → title → "I NEED WATER" simulation → final end card (sessions seen + paper gains). `prototype/DEMO_SCRIPT.md` has the 90-second narration outline matched to these cues.

Nothing committed.

---

## Session library extension (2026-11-29)

**What changed**
- **Builder.** `build_demo_replays.py` additionally exports every eligible manifest run (every cued key is a single character and every character is cued; no outcome filter) as `demo_data/library/<run_id>.json`, in the same payload format as the featured replays. `manifest.json` gains a `library` list (run_id, subject, condition, word, EEG-only vs α = 0.1 correct and sequences), sorted by run_id, i.e. participant then run.
- **Re-run.** Parity gate **passed again: 342/342 records**, 0 mismatches on both the locked path and the trace; nothing is written before the gate. The 4 featured replays, `paper_summary.json` and sims 1–3 are **byte-identical** to the previous build (checked with `cmp`).
- **Simulations.** 5 new presets with the same sampler and seed policy (seed 0): "CALL MY NURSE", "I AM IN PAIN", "TURN OFF THE LIGHT", "GOOD MORNING", "YES" (`sim_4`–`sim_8`).
- **UI.** The Session dropdown now has three optgroups:
  - "Featured replays" (the 4 curated runs).
  - "All recorded runs (55)", with entries like "D_07 · DEGREE · RC/Train — LM helped". The tag comes from the stored summary via `logic.js` `outcomeTag`.
  - "Simulated EEG" (8 presets + your own text).

  `?session=lib:<run_id>` opens a library run directly. `?present=1` is unchanged and uses only the featured sequence.
- **Server.** `Cache-Control: no-store` on every response, static and API alike (via `end_headers`). Library paths are matched by a strict regex, so traversal attempts return 404.

**Library result**

| | EEG-only | α = 0.1 |
|---|---|---|
| Correct (330 characters) | 245 (74.24%) | 279 (84.55%) |
| Sequences per character | 5.06 | 3.82 |

- 55 runs of the 57 in the manifest; 2 runs are excluded because they contain multi-character or uncued targets.
- **LM helped 30, no change 21, hurt 4.**
- These figures equal the cued-target records for the same 55 runs in `posthoc_studyd_cue_rescore_partA_finalist_t1.json`, character for character, and sequence totals match too (1,669 EEG-only, 1,260 α = 0.1). For reference, all 340 cued characters give 74.71% vs 84.12%.

**Finding while checking.** 6 characters in 5 Dyn/DynBigram runs have only one recorded sequence. The locked evaluator decides them after that one sequence (stop = 1, threshold not reached), and the reference records show the same. My earlier consistency check wrongly assumed stop ≥ 2. It now allows stop < 2 only when the recording ran out, and the UI adds "(no more recorded)" in that case.

**Simulation sanity** (50 seeds per preset, not tuned):

| Preset | Accuracy, EEG-only vs LM | Seeds better/tied/worse |
|---|---|---|
| CALL MY NURSE | 90.77% vs 91.85% | 9/38/3 |
| I AM IN PAIN | 90.67% vs 91.67% | 7/40/3 |
| TURN OFF THE LIGHT | 92.22% vs 94.11% | 17/31/2 |
| GOOD MORNING | 91.83% vs 94.17% | 13/37/0 |
| YES | 92.00% vs 95.33% | 5/45/0 |

Pooled over all 8 presets: 92.00% vs 93.80% accuracy, 6.87 vs 6.48 sequences per character. On seed 0, "GOOD MORNING" loses one character with the LM (11 → 10/12); it is kept as computed.

**Checks.** `check_demo.py`: **ALL 427 CHECKS PASSED**. They now cover every library file:
- Byte identity on disk ×2 and through a cold API ×2.
- UI end card, counters and outcome tag computed by `logic.js` (JavaScriptCore) equal the JSON and the manifest.
- Every playback position shows a recorded flash.
- The library equals the eligible set and its cue keys equal the re-scoring.
- Pooled library accuracy and sequences equal the cued-target records.
- `no-store` header on static and API responses.

pytest: 87 passed.

Library playback runs 6.5–25.9 s at 2×. Nothing committed.
