# Demo: LM word completion in simulation (task W)

Same rules as `prototype/PROTOTYPE_DEMO.md` / `DEMO_V3.md`: recorded replays, library files and their decisions stay byte-identical (`check_demo.py` must still pass); no changes to `splits/`, `results/tables/`, `.started` markers or locked code; extend the current `styles.css` look; don't commit.

## Why
Character-level fusion (α = 0.1) only reweights single keys. Whole-word suggestions let one selection type several letters; simulation studies report ~40% typing-speed gains from GPT-2 multi-word prediction (Parthasarathy et al. 2024, arXiv 2410.15161). Recorded EEG has no flashes for suggestion keys, so this is **simulation only** and labelled "concept feature, not evaluated in the paper".

## W1 — Deterministic word suggester (`scripts/demo/word_suggest.py`, also used by the server for custom text)
- Vocabulary: alphabetic whole-word entries of the DistilGPT-2 tokenizer (tokens starting with the word-boundary marker, letters only, length ≥ 2), upper-cased, plus every word in the preset sentences and quick-phrase set. Store the list and its SHA-256 in `demo_data/word_vocab.json`.
- Given the decoded context and the current partial word (≥ 1 letter typed), candidates = vocabulary words starting with the partial word; rank by DistilGPT-2 (revision 2290a62, same model files, local only) log-probability of the full word + trailing space given the prior text; ties by word. Return the top **4** whose length > partial length. No sampling: fully deterministic. Cache per (context, partial).
- No suggestions before the first letter of a word (avoids 4 near-random words on every keystroke).

## W2 — Simulation with a suggestion row
- Grid gets one extra flash group: a row of 4 suggestion cells above the letter grid (below the quick-phrase row if present). Suggestions update after every selected character.
- Flashing and scores: same sampler and seed policy as `sim_core.py`; the suggestion row is flashed like any row group. Letter keys keep the α = 0.1 character prior; the 4 suggestion cells share prior mass equally with each other (same treatment as quick phrases). Do not tune any weight to make suggestions win.
- Simulated user policy (fixed, written in the data files): if the intended word appears among the current 4 suggestions, the target is that suggestion cell; otherwise the target is the next letter. Selecting a suggestion appends the rest of the word plus a space. A wrongly selected suggestion is kept (no automatic undo) and counted as an error, like a wrong letter.
- Arms per preset (precomputed into `demo_data/sim_wc_*.json`):
  1. EEG only, letters only
  2. LM α = 0.1, letters only
  3. LM α = 0.1 + word suggestions
- Presets: the existing letter presets ("I NEED WATER", "PLEASE HELP", "THANK YOU", …) plus 2 longer sentences (e.g. "PLEASE CALL MY DAUGHTER", "I WOULD LIKE SOME WATER"). Custom text runs live through the server with the same code.

## W3 — Metrics and honesty check
Per arm: selections, character accuracy (on the final text vs intended), sequences, recording time (flashes × 125 ms), characters per minute, ITR (Wolpaw, N = number of selectable cells), and **keystroke savings** = 1 − selections / characters.
`scripts/demo/build_demo_sims.py --word-completion --seeds 50`: over 50 seeds per preset report mean and range for every metric and arm, and how often arm 3 is slower or less accurate than arm 2. Report the numbers as they come; no tuning. Write to `demo_data/word_completion_sanity.json`.

## W4 — UI
- Simulation sessions get a three-way toggle above the right keyboard: "Letters only" / "Letters + word suggestions" (left keyboard stays EEG-only). Default for the word-completion presets: suggestions on.
- Suggestion row: 4 word chips, flashing like keys, top-1 marked with the green dot style used for LM favourites.
- Counters under each keyboard: selections, sequences, recording time, characters/min. End card adds "Keystroke savings: 42%" and "Selections: 23 letters vs 9 with suggestions" (computed, not typed).
- Label on the row and end card: "Word suggestions — simulated EEG; concept feature, not evaluated in the paper."
- `?present=1`: after the quick-phrase simulation, add one word-completion preset at 2× (keep total under ~3:30). Update `DEMO_SCRIPT.md`. `&fast=1` keeps its current sequence.

## Done when
- Replays/library unchanged and `check_demo.py` passes (extended to cover sim_wc files: determinism, UI numbers = JSON, keystroke savings formula); 50-seed sanity numbers reported; toggle, counters, labels and present-mode step working. Summary (sanity numbers per arm, vocabulary size, any deviations) appended here. Nothing committed.

---

## Summary (2026-11-29)

**Unchanged.** All 4 featured replays, all 55 library files, sims 1–8, phrase sims 1–6, `paper_summary.json` and `quick_phrases.json` are byte-identical to the pre-W build (checked with `cmp`). Parity is as recorded (342/342). `check_demo.py`: **ALL 756 CHECKS PASSED**; pytest: 89 passed. Only `manifest.json` gained the word-completion entries.

### W1 — Suggester (`scripts/demo/word_suggest.py`)
- **Vocabulary:** **24,568 words**, SHA-256 `0e246c96da44dd8435be417df5ed89127e707005ba56b22b1b121b48649ac48c`, in `demo_data/word_vocab.json`. It contains DistilGPT-2 (2290a62) tokens that start with the word-boundary marker, letters only, length ≥ 2, upper-cased, plus every word of the 10 presets and the quick-phrase set.
- **Ranking:** summed DistilGPT-2 log-probability of " word " given the prior text; ties by word; top 4 longer than the partial word; nothing before the first letter of a word. The model is pinned to revision 2290a62, local files only.
- **Exactness:** every candidate is scored exactly. The prefix's key/value cache is reused for speed (about 0.1–1.4 s per new context, cached per (prior text, partial word)). Results were verified equal to a brute-force full scoring on 11 contexts.

### W2 — Simulation with a suggestion row (`sim_core.simulate_wc`, `demo_data/sim_wc_1..10.json`)
- **Presets:** the 8 letter presets plus "PLEASE CALL MY DAUGHTER" and "I WOULD LIKE SOME WATER".
- **Arms:** (1) EEG only, letters; (2) LM α = 0.1, letters; (3) LM α = 0.1 + word suggestions.
- **Grid:** the suggestion row is a 10th flash row above the letters (18 flashes per sequence when suggestions exist; none at word starts). The prior is the LM on letters scaled to 72/(72+k), with 1/(72+k) for each of the k suggestion cells. No weight was tuned.
- **Seeds:** the same sampler and seed policy as the letter sims, keyed by (message, selection index, sequence). The EEG-only track therefore reproduces the existing `sim_N` EEG-only decisions exactly (asserted by `check_demo.py`).
- **User policy** (written in every file): if the intended word is among the 4 suggestions it is the target, otherwise the next intended character. A suggestion replaces the partial word with the word plus a space. Errors are kept (no undo), and the user advances through the intended text by the intended action.
- Custom text runs live via `POST /api/demo/simulate_wc` with the same code.
- **Deviations / choices:**
  - Prior context for all three arms is the **decoded** text, not teacher-forced, because suggestions must follow what was actually typed. Arm 2 therefore differs from the teacher-forced `sim_N` α = 0.1 arm after an error.
  - A wrongly selected control key (Bs, Tab, PgDn, …) types nothing; it is counted as a wrong selection. My first build appended the key label as literal text ("PgDn"), which inflated edit distances. I caught this from the mismatch with the letter-sim accuracy, fixed it and rebuilt before any numbers were reported.
  - When a wrong letter is decoded during a suggestion step, the intended pointer still moves to the end of the word (per the fixed policy). That error shows up in character accuracy.

### W3 — Metrics and 50-seed sanity (`build_demo_sims.py --word-completion --seeds 50` → `demo_data/word_completion_sanity.json`)

Definitions are stored in each file:

| Metric | Definition |
|---|---|
| Character accuracy | 100 × (1 − Levenshtein(final, intended) / length) |
| Recording time | flashes × 125 ms |
| Characters/min | final-text characters / recording minutes |
| ITR | Wolpaw, N = selectable cells at each selection, P = the arm's fraction of correct selections |
| Keystroke savings | 1 − selections / characters |

Seeds 1–50 per preset. Mean [min–max], reported as computed:

| Preset | Arm 2 (LM letters) | Arm 3 (LM + words) | Arm 3 slower / less accurate than arm 2 |
|---|---|---|---|
| I NEED WATER | acc 94.83 [75–100], 12 sel, 168.8 s, 4.29 cpm, ITR 24.27 | acc 95.00 [58.3–100], 6.70 sel, 95.5 s, 7.86 cpm, ITR 25.09, KS 0.442 [0–0.50] | 0 / 7 |
| PLEASE HELP | 93.27 [81.8–100], 11, 145.7 s, 4.52, 25.15 | 96.18 [54.5–100], 6.70, 96.9 s, 7.02, 25.02, KS 0.391 [0.09–0.45] | 2 / 4 |
| THANK YOU | 95.11 [77.8–100], 9, 125.1 s, 4.33, 24.81 | 96.22 [77.8–100], 6.34, 89.0 s, 6.30, 25.79, KS 0.295 [0.11–0.33] | 1 / 6 |
| CALL MY NURSE | 91.54 [69.2–100], 13, 179.4 s, 4.33, 23.12 | 93.23 [61.5–100], 8.06, 117.8 s, 6.96, 23.48, KS 0.380 [0.08–0.46] | 4 / 13 |
| I AM IN PAIN | 91.67 [75–100], 12, 168.4 s, 4.27, 22.98 | 93.17 [66.7–100], 9.14, 133.5 s, 5.53, 23.06, KS 0.238 [0–0.33] | 7 / 11 |
| TURN OFF THE LIGHT | 94.11 [77.8–100], 18, 252.4 s, 4.26, 23.80 | 93.33 [72.2–100], 11.00, 160.0 s, 7.04, 23.24, KS 0.389 [0.11–0.50] | 2 / 16 |
| GOOD MORNING | 94.17 [75–100], 12, 167.2 s, 4.32, 24.21 | 95.67 [66.7–100], 5.06, 72.7 s, 11.61, 25.41, KS 0.578 [0–0.67] | 3 / 8 |
| YES | 95.33 [66.7–100], 3, 41.1 s, 4.52, 25.86 | 94.67 [33.3–100], 3.00, 42.7 s, 4.29, 24.65, KS 0 | **27** / 3 |
| PLEASE CALL MY DAUGHTER | 94.00 [82.6–100], 23, 319.3 s, 4.31, 23.85 | 95.22 [82.6–100], 13.18, 186.9 s, 7.65, 23.90, KS 0.427 [0.17–0.52] | 0 / 13 |
| I WOULD LIKE SOME WATER | 94.61 [78.3–100], 23, 314.2 s, 4.38, 24.61 | 95.13 [78.3–100], 13.38, 189.9 s, 7.59, 23.84, KS 0.418 [0.09–0.52] | 0 / 14 |

Pooled over presets (mean of preset means):

| Arm | Accuracy | Recording time | Selections | Chars/min | ITR | Keystroke savings |
|---|---|---|---|---|---|---|
| EEG only | 92.18% | 198.7 s | 13.6 | 4.08 | 22.26 | 0 |
| LM letters | 93.86% | 188.2 s | 13.6 | 4.35 | 24.27 | 0 |
| LM + words | 94.78% | 118.5 s | 8.26 | 7.18 | 24.35 | 35.6% |

Arm 3 was **slower than arm 2 in 46/500 runs** and **less accurate in 95/500**.

Notes:
- For "YES" the suggestions never save a selection: after Y the word is not in the top 4, and E-S follow. The extra flash row makes arm 3 slower in 27/50 seeds.
- ITR barely moves (24.27 → 24.35) even though selections drop by 39%: a suggestion selection carries about log2(76) bits like any other selection, while its N is only slightly larger. The gain shows up in characters per minute.
- These are simulated scores with independent flash noise; they say nothing about real users.

### W4 — UI
- **Toggle:** word-completion sessions get a toggle above the right keyboard: "Letters only" / "Letters + word suggestions" (default on). The left keyboard stays EEG-only letters. *Deviation:* the brief says "three-way" but lists two options, so it is a two-way toggle. The EEG-only arm is always the left column.
- **Suggestion row:** 4 word cells flashing like keys, with the top-1 marked by the green-dot favourite style. Cells are dashed and empty at word starts, and labelled "Word suggestions — simulated EEG; concept feature, not evaluated in the paper."
- **Counters** under each keyboard: selections, sequences, recording time, chars/min.
- **End card:** three tiles (EEG only, LM letters, LM + words: selections, accuracy, recording time, chars/min, final text), plus "Keystroke savings: 67% · Selections: 12 letters vs 4 with suggestions" and the label. Every figure is computed by `logic.js` from the track; `check_demo.py` asserts equality with the JSON metrics and the savings formula.
- **Phrase strip:** in word-suggestion sessions the passive quick-phrase strip is emptied, because the 10-row keyboard plus the toggle did not fit at 1280×800.
- **`?present=1`:** the quick-phrase step is followed by a word-completion step at 2×. The preset is chosen by a stored rule: the highest seed-0 keystroke savings whose step keeps the total ≤ 210 s → **GOOD MORNING** (G → GOOD → M → MORNING: 4 selections, 0:54 vs 3:07 recording time). The step ends when the right column finishes; the left column's full totals are on the end card.
  - Measured cold: **206.1 s** (3:26); first frame 351 ms after server start.
  - `?present=1&fast=1` is unchanged at 93.3 s.
- **Script:** `DEMO_SCRIPT.md` updated (new 2:51–3:26 rows, end card at 3:26, and a note with the 50-seed numbers).

Nothing committed.

### Fix (2026-11-29): word selections displayed as extra characters
- **Bug:** the UI rendered every selection as its own chip, so a word suggestion was shown as if it were one more typed character, appended after the letters it completes ("G" + "GOOD" read as "GGOOD"; "I ␣ N NEED W WATER"). The trailing space a suggestion adds was not shown. The header also said "2/4 correct", counting selections as characters.
- **Not affected:** the simulation, the stored `text_after`, metrics, accuracy and the 50-seed numbers were already correct. A suggestion replaces the partial word plus a space in `sim_core._apply`. No data file changed.
- **Fix:** `logic.js` `wcSegments` builds the displayed text the way it is formed: letters append; a word replaces the partial word's letters and adds an automatic space (shown as a faint ␣); a wrong control key types nothing and is shown struck through. The header reads "n/m selections correct" in word-completion sessions.
- **Check:** `check_demo.py` now asserts that the displayed text equals the stored text after every selection, for every word-completion file and arm (all pass; 766 checks). pytest: 89 passed.
