# Demo v3: real-time playback + quick-phrase speed dial (tasks T, Q)

Run after the library task (all eligible runs + Cache-Control) is finished. Same rules as `prototype/PROTOTYPE_DEMO.md`: no changes to `splits/`, `results/tables/`, `.started` markers or locked code; replay decisions must stay byte-identical (re-run `check_demo.py`); don't commit. Visual style = current `styles.css` (old look) — extend it, don't replace it.

## T — Real-time playback
Today `logic.js` uses `flashMs: 45`, so "1×" is ~2.8× faster than the recording and the default "2×" is ~5.6×.
- Real recording timing: stimulus onset asynchrony **125 ms per flash** (17 flashes = 2.125 s per row/column sequence; read SOA from the replay JSON if present, else 125 ms). Set `flashMs = 125` for **1× = real time**.
- Decision feedback pause after each selected character: 1.0 s at 1× (state in the footer: "timing = recorded flash timing; pauses between characters not part of the recording").
- Speed buttons: **Real time (1×)**, 2×, 4×. Default: real time for recorded replays; 2× for simulations.
- Add a per-column **stopwatch** under each keyboard: "Recording time 0:42" = flashes shown × SOA (not wall clock), so it is identical at any speed.
- When the LM column finishes first, show on it: "Finished — 51 s sooner" (computed from the two stopwatch totals) and keep it static while the EEG-only column continues; EEG-only column shows "Still collecting evidence…".
- End card: add a row "Time to spell (recorded flash time): without LM 1:34 · with LM 0:43".
- `?present=1`: play featured replay 1 in **real time** (the real-time showcase), featured replay 2 at 4×, AAC simulation at 2×, end card. Add `?present=1&fast=1` to keep the old 93 s sequence. Update `DEMO_SCRIPT.md` timings and narration cues ("watch the right side finish first").
- `check_demo.py`: assert stopwatch totals = sequences × 17 × SOA for every replay/library file.

## Q — Quick-phrase speed dial (concept feature, not evaluated)
Defaults chosen (author can change): realistic P300 flash row in simulation; generic set + one "learned" slot.
- Phrase set file `prototype/demo_data/quick_phrases.json`, curated generic AAC set for a locked-in user, 6 shown at once with simple icons: 💧 I NEED WATER · 🔔 CALL THE NURSE · 😣 I AM IN PAIN · 🛏 PLEASE MOVE ME · ✔ YES · ✖ NO (others available: THANK YOU, WAIT, I AM COLD, TURN OFF THE LIGHT, I LOVE YOU, START AGAIN). Do **not** use Study D copy-spelling words as "frequent phrases" (they were assigned tasks, not the participant's vocabulary).
- Label everywhere: "Quick phrases — generic AAC set, not personalised; concept feature, not evaluated in the paper."
- **Recorded replay mode:** passive strip only. After each decoded character, highlight phrases whose text starts with the decoded prefix (prefix match, case-insensitive). No effect on decoding; replay JSONs and decisions unchanged.
- **Simulation mode:** the 6 phrases are a 10th flash group (one extra row above the grid) flashed with the same sampler (`sim_core.py`, fixed seeds, same α=0.1 prior on letters; phrase row prior uniform). Selecting a phrase completes the message in one selection. End card: "Selections: 12 letter-by-letter vs 1 with a quick phrase".
- **Learned slot:** a 7th chip "Recent: …" filled with the last completed message spelled in this browser session (in-memory only, nothing stored or sent). Label "learned this session".
- Keep `?present=1` order unchanged except: in the AAC simulation, show the phrase strip and select 💧 I NEED WATER via the phrase row after first spelling "I N" letter by letter.

## Done when
- Replay decisions unchanged (`check_demo.py` passes, parity unchanged); real-time default works; stopwatch and "finished sooner" shown; phrase strip passive in replay and selectable in simulation; labels present; `DEMO_SCRIPT.md` updated. Summary appended here. Nothing committed.

---

## Summary (2026-11-29)

**Replay decisions unchanged.** No replay or library file was rebuilt. All 4 featured replays, all 55 library files, sims 1–8 and `paper_summary.json` are byte-identical to before v3; only `manifest.json` gained the quick-phrase entries. Parity is as recorded (342/342). `check_demo.py`: **ALL 693 CHECKS PASSED**; pytest: 87 passed.

### T — Real-time playback (`logic.js`, `app.js`, `index.html`, `styles.css` extended)
- 1× = recorded time: SOA 125 ms per flash. The replay JSONs carry no SOA field, so the default 125 ms is used; `soa_ms` would be honoured if present. Feedback pause is 1.0 s per selection at 1×, and the footer says "timing = recorded flash timing (125 ms per flash); pauses between characters not part of the recording".
- Speed buttons: **Real time (1×)**, 2×, 4×. The default is real time for recorded replays and 2× for simulations.
- **Columns now run independently** (each on its own timeline), so the column that needs fewer flashes finishes first. It shows "Finished — N s sooner" (from the two stopwatch totals) and stays static, while the other column shows "Still collecting evidence…".
  - Featured replay 1: with LM 0:43 vs without LM 1:34, so "51 s sooner".
  - The legacy lockstep mode (both columns step through characters together) is kept for `?fast=1`.
- **Stopwatch** under each keyboard: "Recording time m:ss" = flashes shown × SOA, the same at every speed.
- End card row: "Time to spell (recorded flash time): without LM 1:34 · with LM 0:43".
- `?present=1`: replay 1 in real time → replay 2 at 4× → quick-phrase AAC simulation at 2× → end card. Measured cold: **170.4 s** (first frame 465 ms after server start; playback 100.0 / 24.5 / 30.4 s, each within 25 ms of schedule). `?present=1&fast=1` reproduces the old sequence: **93.3 s**, replay 1 at 19.8 s exactly as before.
- **Deviation from the brief:** the brief asks `check_demo.py` to assert stopwatch total = sequences × 17 × SOA. That conflicts with its own definition of the stopwatch (flashes shown × SOA) whenever an arm uses a partial final sequence. Online-stopped Dyn/DynBigram runs often record only 1–16 flashes in their last sequence, and the locked evaluator counts that as a full sequence (`flashes_used = sequences × 17`).
  - The stopwatch shows the flashes actually shown.
  - `check_demo.py` asserts total = recorded flashes × SOA for every replay, library, simulation and phrase file, and additionally = sequences × 17 × SOA wherever no partial sequence is used.
  - Result: 146 file-arms checked; 70 match sequences × 17 × SOA exactly. 76 use partial sequences (303 in all), where sequences × 17 × SOA would overstate the time by 317 s in total (at most 7.9 s per file-arm).
  - `check_demo.py` also checks that the stopwatch never runs backwards (both modes, both columns) and that every playback position shows a recorded flash.

### Q — Quick-phrase speed dial (concept feature, not evaluated)
- `demo_data/quick_phrases.json`: the generic AAC set, with 6 shown (💧 I NEED WATER · 🔔 CALL THE NURSE · 😣 I AM IN PAIN · 🛏 PLEASE MOVE ME · ✔ YES · ✖ NO) and 6 more available. No Study D copy-spelling words are used.
- Label shown in the strip, on phrase simulations and on the end card: "Quick phrases — generic AAC set, not personalised; concept feature, not evaluated in the paper."
- **Recorded replays (and letter-only simulations):** the strip is passive (tagged "passive") and highlights phrases whose text starts with the with-LM decoded text. It has no effect on decoding; the JSONs are unchanged.
- **Phrase-row simulations** (`sim_core.simulate_phrases`, `demo_data/phrase_1..6.json`, one per shown phrase):
  - Grid: the 6 phrases are a 10th flash row shown above the grid (6 cells; columns extended), giving 78 selectable cells and 18 flashes per sequence.
  - Sampler and decoder: same sampler, fixed seeds (`message#quick-phrases`), same stopping and α = 0.1.
  - Prior: the LM prior on the 72 keys, scaled to 72/78 of the mass; each phrase cell gets the uniform 1/78.
  - Plan rule: spell the shortest intended prefix that matches only one shown phrase, then select the phrase. For 💧 that is "I N" and then the phrase row, as the brief asks.
  - End card: "Selections: 12 letter-by-letter vs 4 with a quick phrase".
  - Results, seed 0, both arms:

    | Phrase | Selections | Correct |
    |---|---|---|
    | 💧 I NEED WATER | 4 | 4/4 |
    | 🔔 CALL THE NURSE | 2 | 2/2 |
    | 😣 I AM IN PAIN | 4 | 3/4 without LM, 4/4 with |
    | 🛏 PLEASE MOVE ME | 2 | 2/2 |
    | ✔ YES | 2 | 1/2 |
    | ✖ NO | 2 | 1/2 |

  - Over 50 seeds, every selection was correct in 35–44 runs per phrase and arm (in `manifest.json`), reported as computed.
  - On 💧, the LM column is slightly slower (0:56 vs 0:54 recording time); the narration says so.
- **Learned slot:** a 7th chip "Recent: …", labelled "learned this session". It holds the last completed message decoded with the LM in this tab (in memory only; nothing stored or sent).
- `?present=1` order is unchanged apart from the AAC step, which now uses the phrase-row simulation (spell "I N", then select 💧). `?fast=1` keeps the letter-by-letter `sim_1`.
- `DEMO_SCRIPT.md` is rewritten with the ≈2:50 real-time timeline and cues ("watch the right side finish first"), plus the legacy 93 s table.

Visual style: the current `styles.css` (restored original look) was extended with new rules only; no existing rule was replaced except adding one auto row to the two shell grid templates for the phrase strip.

Nothing committed.
