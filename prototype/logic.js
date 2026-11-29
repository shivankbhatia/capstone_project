/* Neural Type demo: pure playback logic (no DOM).
 * Shared by app.js in the browser and by scripts/demo/check_demo.py (run under
 * JavaScriptCore), so the numbers the UI shows can be checked against the JSON.
 *
 * Timing: 1x = recorded time. Each flash lasts one stimulus onset asynchrony
 * (SOA, 125 ms unless the session JSON states soa_ms). After each selection a
 * feedback pause is added (not part of the recording).
 * Modes:  'independent' (default) - each column runs its own timeline, so the
 *           column that needs fewer flashes finishes first;
 *         'lockstep' (legacy ?fast=1) - characters start together in both columns. */
(function (root) {
  const FLASHES_PER_SEQUENCE = 17;
  const DEFAULT_SOA_MS = 125;
  const TIMING = { decisionMs: 1000, introMs: 500 };
  const LEGACY = { flashMs: 45, decisionMs: 900, introMs: 500 };   // pre-v3 timing (?fast=1)
  const ARMS = { plain: 'eeg_only', lm: 'lm', lm085: 'lm_085' };

  const KEY_GLYPHS = {
    Sp: '␣', Bs: '⌫', Prd: '.', Ret: '⏎', Tab: '⇥', Shft: '⇧', Caps: '⇪',
    LfAw: '←', RtAw: '→', UpAw: '↑', DnAw: '↓', Del: '⌦',
  };
  const KEY_NAMES = {
    Sp: 'space', Bs: 'backspace', Prd: 'full stop', Ret: 'return', Tab: 'tab', Shft: 'shift',
    Caps: 'caps lock', LfAw: 'left arrow', RtAw: 'right arrow', UpAw: 'up arrow', DnAw: 'down arrow',
    Del: 'delete', Esc: 'escape', Ctrl: 'control', PgUp: 'page up', PgDn: 'page down',
  };
  let PHRASES = {};   // 'phrase:j' -> {icon, text}; set by setPhrases()
  function setPhrases(map) { PHRASES = map || {}; }
  function isPhrase(key) { return String(key).startsWith('phrase:'); }
  function isSugg(key) { return String(key).startsWith('sugg:'); }
  function glyph(key) {
    if (isPhrase(key)) { const p = PHRASES[key]; return p ? `${p.icon} ${p.text}` : key; }
    if (isSugg(key)) return String(key).slice(5);
    return KEY_GLYPHS[key] || key;
  }
  function isToken(key) { return String(key).length > 1; }
  function keyName(key) { return isPhrase(key) ? `quick phrase ${glyph(key)}` : (KEY_NAMES[key] || key); }
  /* Text a key adds to the message (a phrase replaces the whole message). */
  function keyText(key) {
    if (isPhrase(key)) return PHRASES[key] ? PHRASES[key].text : '';
    return key === 'Sp' ? ' ' : key === 'Prd' ? '.' : String(key).length === 1 ? key : '';
  }
  function decodedText(keys) {
    let s = '';
    for (const k of keys) s = isPhrase(k) ? keyText(k) : s + keyText(k);
    return s;
  }

  function scored(session) { return session.characters.filter(c => !c.zero_coverage); }
  /* Selections an arm made: word-completion sessions keep one track per arm. */
  function charsFor(session, arm) { return session.tracks ? session.tracks[arm] : scored(session); }
  function soaMs(session) { return session.soa_ms || DEFAULT_SOA_MS; }

  /* Recorded flashes an arm used for one character (a partial final sequence counts as recorded). */
  function flashesUsed(c, arm) {
    let n = 0;
    for (let s = 0; s < c.arms[arm].stop; s++) n += c.sequences[s].length;
    return n;
  }

  /* Per-arm totals exactly as the end card and counters show them. */
  function summarize(session, lmArm) {
    const out = { characters: scored(session).length };
    for (const [name, arm] of [['plain', ARMS.plain], ['lm', lmArm || ARMS.lm]]) {
      const chars = charsFor(session, arm);
      const flashes = chars.reduce((n, c) => n + flashesUsed(c, arm), 0);
      out[name] = {
        arm,
        correct: chars.reduce((n, c) => n + (c.arms[arm].correct ? 1 : 0), 0),
        sequences: chars.reduce((n, c) => n + c.arms[arm].stop, 0),
        flashes, recordingMs: flashes * soaMs(session),
      };
      out[name].selections = chars.length;
      out[name].accuracy = chars.length ? Math.round(10000 * out[name].correct / chars.length) / 100 : 0;
      if (session.tracks) Object.assign(out[name], wcSummary(session, arm));
    }
    return out;
  }

  /* Word-completion figures shown by the UI (re-derived here; check_demo compares them with the JSON). */
  function wcSummary(session, arm) {
    const chars = charsFor(session, arm);
    const flashes = chars.reduce((n, c) => n + flashesUsed(c, arm), 0);
    const ms = flashes * soaMs(session);
    const final = chars.length ? chars[chars.length - 1].text_after.replace(/\s+$/, '') : '';
    const sugg = chars.filter(c => isSugg(c.arms[arm].decision)).length;
    return { selections: chars.length, sequences: chars.reduce((n, c) => n + c.arms[arm].stop, 0),
             recordingMs: ms, finalText: final,
             charsPerMin: ms ? Math.round(100 * final.length / (ms / 60000)) / 100 : 0,
             keystrokeSavings: Math.round(10000 * (1 - chars.length / session.message.length)) / 10000,
             letterSelections: chars.length - sugg, suggestionSelections: sugg };
  }

  /* Decoded-text segments for word-completion tracks, built the way the text is formed:
     a letter (or space/full stop) appends; a word suggestion REPLACES the partial word's letters and
     appends a space; a control key (Bs, Tab, ...) types nothing (shown as a wasted selection).
     text(segments) always equals the selection's stored text_after (asserted in check_demo.py). */
  function wcSegments(chars, arm, upto) {
    const seg = [];
    for (const c of chars.slice(0, upto)) {
      const a = c.arms[arm], k = a.decision;
      if (isSugg(k)) {
        while (seg.length && seg[seg.length - 1].type === 'key' && seg[seg.length - 1].key !== 'Sp') seg.pop();
        seg.push({ type: 'word', key: k, text: k.slice(5), ok: a.correct });
        seg.push({ type: 'auto-space', key: 'Sp', text: ' ', ok: a.correct });
      } else {
        const t = keyText(k);
        seg.push(t ? { type: 'key', key: k, text: t, ok: a.correct } : { type: 'noop', key: k, text: '', ok: false });
      }
    }
    return seg;
  }
  function segmentsText(seg) { return seg.map(x => x.text).join(''); }
  /* Letters a word selection replaced are not lost from the record, only from the display; the count
     of typed characters a suggestion saved is word length - replaced letters. */

  /* Library tag from a stored per-run summary (EEG-only vs alpha = 0.1). */
  function outcomeTag(summary) {
    const d = summary.lm.correct - summary.eeg_only.correct;
    return d > 0 ? 'LM helped' : d < 0 ? 'LM hurt' : 'no change';
  }

  function blocksFor(session, seqsOf, timing, arm) {
    let t = timing.introMs;
    const blocks = charsFor(session, arm).map((c, i) => {
      const seqs = seqsOf(c);
      const starts = [0];
      for (let s = 0; s < seqs; s++) starts.push(starts[s] + c.sequences[s].length);
      const flashMs = starts[seqs] * timing.flashMs;
      const b = { index: i, start: t, flashEnd: t + flashMs, end: t + flashMs + timing.decisionMs, seqs, starts };
      t = b.end;
      return b;
    });
    return { blocks, total: t, flashMs: timing.flashMs, introMs: timing.introMs };
  }

  /* Deterministic schedule with one timeline per arm ('plain' / 'lm'). */
  function schedule(session, lmArm, mode) {
    const lm = lmArm || ARMS.lm;
    const legacy = mode === 'lockstep' && !session.tracks;   // separate tracks cannot step together
    const timing = legacy ? LEGACY : { ...TIMING, flashMs: soaMs(session) };
    let arms;
    if (legacy) {
      const shared = blocksFor(session, c => Math.max(c.arms[ARMS.plain].stop, c.arms[lm].stop), timing, lm);
      arms = { plain: shared, lm: shared };
    } else {
      arms = { plain: blocksFor(session, c => c.arms[ARMS.plain].stop, timing, ARMS.plain),
               lm: blocksFor(session, c => c.arms[lm].stop, timing, lm) };
    }
    return { mode: legacy ? 'lockstep' : 'independent', arms, lmArm: lm,
             total: Math.max(arms.plain.total, arms.lm.total) };
  }

  function durationMs(session, speed, lmArm, mode) { return schedule(session, lmArm, mode).total / (speed || 1); }

  /* Position on one arm's timeline at elapsed 1x time t. */
  function positionAt(tl, t) {
    if (t < tl.introMs) return { phase: 'intro', char: 0, seq: 0, flash: -1 };
    for (const b of tl.blocks) {
      if (t < b.flashEnd) {
        const step = Math.floor((t - b.start) / tl.flashMs);
        let s = 0;
        while (s + 1 < b.seqs && b.starts[s + 1] <= step) s++;
        return { phase: 'flash', char: b.index, seq: s + 1, flash: step - b.starts[s] };
      }
      if (t < b.end) return { phase: 'decision', char: b.index, seq: b.seqs, flash: -1 };
    }
    return { phase: 'done', char: tl.blocks.length - 1, seq: 0, flash: -1 };
  }
  function armPos(S, name, t) { return positionAt(S.arms[name], t); }

  /* State of one arm at a position: completed sequences, decision if made. */
  function armState(c, armKey, pos) {
    const a = c.arms[armKey];
    const completed = pos.phase === 'flash' ? pos.seq - 1 : pos.phase === 'intro' ? 0 : a.stop;
    const seen = Math.min(completed, a.stop);
    const decided = pos.phase !== 'flash' ? pos.phase !== 'intro' : completed >= a.stop;
    const flashing = pos.phase === 'flash' && pos.seq <= a.stop;
    const post = seen > 0 ? a.posterior_top5[seen - 1] : null;
    return { decided, flashing, leading: post ? post[0] : null, decision: decided ? a.decision : null,
             correct: decided ? a.correct : null, stop: a.stop,
             ranOut: !a.threshold_reached && a.stop < 10 && c.sequences.length === a.stop };
  }

  /* Running counters for one arm up to a position, incl. the recording-time stopwatch
     (flashes shown x SOA, independent of playback speed). */
  function counters(session, armKey, pos) {
    const chars = charsFor(session, armKey);
    let correct = 0, decided = 0, sequences = 0, flashes = 0;
    chars.forEach((c, i) => {
      if (pos.phase === 'done' || i < pos.char) {
        decided += 1; correct += c.arms[armKey].correct ? 1 : 0;
        sequences += c.arms[armKey].stop; flashes += flashesUsed(c, armKey);
      } else if (i === pos.char && pos.phase !== 'intro') {
        const s = armState(c, armKey, pos);
        if (s.decided) {
          decided += 1; correct += s.correct ? 1 : 0; sequences += s.stop; flashes += flashesUsed(c, armKey);
        } else {
          sequences += Math.min(pos.seq, s.stop);
          for (let q = 0; q < pos.seq - 1; q++) flashes += c.sequences[q].length;
          flashes += pos.flash + 1;
        }
      }
    });
    const recordingMs = flashes * soaMs(session);
    const text = session.tracks ? (decided ? chars[decided - 1].text_after : '')
      : decodedText(chars.slice(0, decided).map(c => c.arms[armKey].decision));
    const typed = text.replace(/\s+$/, '').length;
    return { correct, decided, sequences, flashes, recordingMs, total: chars.length, text,
             charsPerMin: recordingMs ? Math.round(100 * typed / (recordingMs / 60000)) / 100 : 0 };
  }

  function clock(ms) {
    const s = Math.round(ms / 1000);
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  }

  const api = { FLASHES_PER_SEQUENCE, DEFAULT_SOA_MS, TIMING, LEGACY, ARMS, glyph, isToken, keyName, isPhrase,
                isSugg, keyText, decodedText, setPhrases, scored, charsFor, soaMs, summarize, wcSummary, wcSegments, segmentsText,
                flashesUsed, outcomeTag,
                schedule, durationMs, positionAt, armPos, armState, counters, clock };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.NTLogic = api;
})(typeof window !== 'undefined' ? window : this);
