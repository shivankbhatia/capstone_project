# Neural Type — demo narration (v3)

Outline for the author to record in their own voice over the auto-playing
presentation. Start the server with `.venv/bin/python prototype/server.py`, then open
`http://127.0.0.1:8000/?present=1` at 1920×1080. The run takes about 3 min 26 s and
the timeline is identical on every run (measured: 206.1 s).
Replay 1 plays in **real time** (125 ms per flash, the recorded timing), replay 2 at 4×,
and the quick-phrase and word-suggestion simulations at 2×. After each selection there is a 1 s feedback
pause, which is not part of the recording. The "Recording time" stopwatch under each
keyboard counts recorded flash time only, so it reads the same at any speed.

For the earlier 93-second accelerated version, use `?present=1&fast=1`; the cues are in
the second table.

## `?present=1` (real-time showcase, ≈3:26)

| Time | On screen | What to say |
|---|---|---|
| 0:00–0:03 | Title "1. Recorded EEG replay, in real time": D_09 spelling "COURSE" | "This is a P300 speller: rows and columns flash, and the brain responds when the key you want lights up. This is recorded EEG from our held-out data, replayed at the speed it was recorded. It is not a live user." |
| 0:03–0:25 | Both keyboards flash the same recorded rows and columns, each at its own pace. Stopwatches run under each keyboard. Quick-phrase strip above (passive). | "Both sides get exactly the same brain signals. The right side also gets a small hint from a language model about the likely next letter; that's the bar list at the top right. Each side stops a letter once it is 80% sure." |
| 0:25–0:52 | **Watch the right side finish first.** With the LM, the word is done at 0:43 of recording time, around 0:52 on the clock. The right column then reads "Finished — 51 s sooner". | "Watch the right side finish first. With the hint it needs fewer flashes per letter, and it also fixes the R that the brain signal alone gets wrong." |
| 0:52–1:43 | Left column: "Still collecting evidence…". It ends at 1:34 of recording time, 5/6 correct with T instead of R. | "Without the language model, the same participant is still going, nearly a minute later, and still gets one letter wrong." |
| 1:43–1:47 | Result card: 5/6 vs 6/6; time to spell 1:34 vs 0:43 | "Same EEG: one more correct letter, in less than half the time." |
| 1:47–1:50 | Title "2. Recorded EEG replay, at 4× speed": D_13, "TAUGHT" | "A second participant whose signals were harder to read, sped up four times." |
| 1:50–2:14 | The right side finishes first again, at about 2:05 on the clock. Neither side recovers the early errors (A, U). | "The language model doesn't work miracles. When the brain signal points firmly at the wrong key, a weak hint can't override it. Where the signal is ambiguous, it helps, and it saves time." |
| 2:14–2:18 | Result card: 3/6 vs 4/6; 1:32 vs 0:52 recording time | "One more correct letter, and about 40 seconds less flashing." |
| 2:18–2:21 | Title "3. Simulated EEG with quick phrases": spell "I N", then pick 💧 I NEED WATER | "Now a concept we have not evaluated: quick phrases. Six common requests are added as one extra flashing row. This part is simulated, with brain-signal scores sampled from the recorded study." |
| 2:21–2:51 | "I", space and "N" are spelled. The strip highlights 💧 I NEED WATER and 😣 I AM IN PAIN after "I", then only 💧 after "I N". The phrase row is then selected. | "As letters arrive, matching phrases light up. After 'I N' only one is left, and one more selection completes the whole sentence. Here the language model doesn't speed things up (0:56 against 0:54); the phrase row does." |
| 2:51–2:55 | Result card: 4 selections instead of 12 letters | "Four selections instead of twelve." |
| 2:55–2:58 | Title "4. Simulated EEG with word suggestions": "GOOD MORNING". Left: letters only, without LM. Right: LM + 4 word suggestions. | "One more concept, also not evaluated: the language model suggests four whole words in an extra row, updated after every letter." |
| 2:58–3:26 | Right: G, then "GOOD" from the suggestion row (top suggestion marked with a dot after "G": GET · GOOD · GAME · GO), then M, then "MORNING". It finishes in 4 selections and 0:54 of recording time ("Finished — 133 s sooner"). Left is still collecting evidence when the step ends. | "After one letter the word is often there to pick. Four selections instead of twelve, at under a minute of flashing. In our simulations this saved about a third of the selections on average, though it was occasionally slower or less accurate; the numbers are on the end card." |
| 3:26– | End card: what you saw; "Keystroke savings: 67% · Selections: 12 letters vs 4 with suggestions"; the paper's prespecified gains (Study Q +3.55 points, Study E +4.87, Study G +5.54; Study D 72.49% → 78.40%) | "Across our prespecified tests, adding the language model raised character accuracy by about three and a half to five and a half points. These are offline replays of recorded EEG, not live users; the quick phrases are a concept, not a result. A live study is the next step." |

## `?present=1&fast=1` (legacy accelerated version, 93 s)

The previous sequence is unchanged: both columns step through characters together, at the old accelerated timing (not real time).

| Time | On screen |
|---|---|
| 0:00–0:03 | Title, replay 1 (COURSE) |
| 0:03–0:23 | Replay 1 |
| 0:23–0:26 | Result |
| 0:26–0:29 | Title, replay 2 (TAUGHT) |
| 0:29–0:48 | Replay 2 |
| 0:48–0:52 | Result |
| 0:52–0:55 | Title, letter-by-letter "I NEED WATER" simulation |
| 0:55–1:33 | Simulation |
| 1:33– | End card |

Use the previous narration, but drop "watch the right side finish first": in this mode both sides move together character by character.

## Notes for recording
- Every number on screen is read from `prototype/demo_data/*.json`, built from the locked evaluator and the result JSONs. "Points" means percentage points of character accuracy. "Recording time" is recorded flashes × 125 ms. It excludes the feedback pauses, and partial final sequences of online-stopped runs count only the flashes that were actually recorded.
- The quick-phrase set is a generic AAC set, not personalised, and is not evaluated in the paper. Say so if it comes up. The "Recent" chip only remembers the last message decoded in this browser tab (in memory); nothing is stored or sent.
- The optional fourth featured replay (D_03, 5/6 → 4/6) and the "All recorded runs (55)" list are in the Session menu if someone asks whether the language model ever hurts. It does in 4 of 55 runs.
- Word suggestions are simulated only (recorded EEG has no suggestion flashes) and not evaluated in the paper. Over 50 seeds × 10 presets they cut selections by 36% on average (13.6 → 8.3) and recording time by 37% versus LM letters only. They were slower in 46/500 runs and less accurate in 95/500 (`demo_data/word_completion_sanity.json`). The step in `?present=1` ends when the right column finishes; the left column's full totals are on the end card.
- If you change speed, data or order, re-run `scripts/demo/check_demo.py`, which prints all durations, and update these cues.
