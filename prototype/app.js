/* Neural Type demo: plays precomputed sessions from /api/demo/*. No inference here. */
(() => {
  const L = window.NTLogic;
  const params = new URLSearchParams(location.search);
  const PRESENT = params.get('present') === '1';
  const FAST = params.get('fast') === '1';            // legacy 93 s presentation (lockstep, old timing)
  const MODE = FAST ? 'lockstep' : 'independent';
  const TIMING_LOG = params.get('timing') === '1';
  const LM_ARM = params.get('alpha') === '0.85' ? 'lm_085' : 'lm';
  const PRESENT_ORDER = FAST
    ? [['replay:1', 2], ['replay:2', 2], ['sim:1', 2]]
    : [['replay:1', 1], ['replay:2', 4], ['phrase:1', 2], ['wc:present', 2]];
  const t0 = performance.now();

  const $ = s => document.querySelector(s);
  const els = {
    badge: $('#badge'), modeTitle: $('#modeTitle'), modeLabel: $('#modeLabel'),
    select: $('#sessionSelect'), customField: $('#customField'), customText: $('#customText'),
    play: $('#playButton'), restart: $('#restartButton'), speeds: [...document.querySelectorAll('[data-speed]')],
    chips: $('#targetChips'), statusPlain: $('#statusChar'), statusLm: $('#statusSeq'),
    endcard: $('#endcard'), titlecard: $('#titlecard'), spark: $('#spark'), alpha: $('#alphaLabel'),
    phraseLabel: $('#phraseLabel'), phraseChips: $('#phraseChips'), foot: $('#footNote'),
    wcToggle: $('#wcToggle'), wcLabel: $('#wcLabel'), wcBar: $('#wcBar'),
  };
  const cols = { plain: column('#colPlain', 'eeg_only', 'plain'), lm: column('#colLm', LM_ARM, 'lm') };
  const st = { manifest: null, paper: null, phrases: null, session: null, meta: null, S: null, t: 0, speed: 1,
               playing: false, last: 0, raf: 0, posKey: '', onDone: null, seen: [], recent: null, wcArm: 'lm_wc' };
  /* Arm shown in the right column: LM letters, or (word-completion presets) the toggle's choice. */
  const RA = () => (st.session && st.session.word_completion ? st.wcArm : LM_ARM);
  const WC = () => !!(st.session && st.session.word_completion);

  function column(sel, arm, name) {
    const root = $(sel);
    const q = k => root.querySelector(`[data-k="${k}"]`);
    return { root, arm, name, kb: q('keyboard'), decoded: q('decoded'), guess: q('guess'), prior: q('prior'),
             correct: q('correct'), total: q('total'), sequences: q('sequences'), clock: q('clock'),
             sw: root.querySelector('.stopwatch'), keys: new Map(), suggCells: null };
  }

  const api = async name => {
    const r = await fetch(`/api/demo/${name}`);
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    return r.json();
  };
  const pct = v => `${(100 * v).toFixed(0)}%`;
  const signed = v => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
  const chip = (key, cls = '') =>
    `<span class="chip ${L.isToken(key) ? 'tok' : ''} ${L.isPhrase(key) ? 'phrase' : ''} ${cls}" title="${esc(L.keyName(key))}">${esc(L.glyph(key))}</span>`;

  function setBadge(state, text) {
    els.badge.dataset.state = state;
    els.badge.querySelector('span').textContent = text;
  }

  function setSpeed(v) {
    st.speed = v;
    els.speeds.forEach(x => x.classList.toggle('on', Number(x.dataset.speed) === v));
  }

  /* Keyboard: 9x8 Study D grid. Phrase-row simulations add a 10th row (above) of 6 phrases;
     the right keyboard of a word-completion session with suggestions on adds a row of 4 suggestion cells. */
  function buildKeyboards(phraseRow) {
    const keys = st.manifest.grid.keys;
    for (const c of Object.values(cols)) {
      c.kb.innerHTML = '';
      c.keys.clear();
      const sugg = WC() && c.name === 'lm' && RA() === 'lm_wc';
      c.kb.classList.toggle('with-phrases', phraseRow || sugg);
      c.suggCells = sugg ? [] : null;
      const cells = phraseRow
        ? [...Array.from({ length: 8 }, (_, j) => (j < st.phrases.shown.length ? `phrase:${j}` : null)), ...keys]
        : sugg ? [...Array.from({ length: 8 }, (_, j) => (j < 4 ? `@sugg${j}` : null)), ...keys] : keys;
      for (const k of cells) {
        const d = document.createElement('div');
        if (k === null) { d.className = 'key empty'; c.kb.appendChild(d); continue; }
        if (k.startsWith('@sugg')) {
          d.className = 'key sugg-key';
          d.title = 'word suggestion';
          c.kb.appendChild(d);
          c.suggCells.push(d);
          continue;
        }
        const ph = L.isPhrase(k);
        d.className = `key${L.isToken(k) && !ph ? ' tok' : ''}${ph ? ' phrase-key' : ''}`;
        d.textContent = ph ? st.phrases.shown[+k.split(':')[1]].icon : L.glyph(k);
        d.title = L.keyName(k);
        c.kb.appendChild(d);
        c.keys.set(k, d);
      }
    }
  }

  function sessionOptions() {
    const m = st.manifest;
    const opt = (v, t) => `<option value="${esc(v)}">${esc(t)}</option>`;
    const featured = m.replays.map((r, i) => {
      const tail = r.role.startsWith('honest') ? ' — optional: the language model did not help' : '';
      return opt(`replay:${i + 1}`, `Recorded EEG ${i + 1}: ${r.run_id.split('_SE')[0]} (${r.condition})${tail}`);
    });
    const library = (m.library || []).map(r =>
      opt(`lib:${r.run_id}`, `${r.subject} · ${r.word} · ${r.condition} — ${L.outcomeTag(r.summary)}`));
    const sims = m.simulations.map((s, i) => opt(`sim:${i + 1}`, `“${s.message}”`));
    (m.quick_phrase_sims || []).forEach((s, i) => sims.push(opt(`phrase:${i + 1}`, `Quick phrase: ${s.icon} ${s.message}`)));
    (m.word_completion_sims || []).forEach((s, i) => sims.push(opt(`wc:${i + 1}`, `Word suggestions: “${s.message}”`)));
    sims.push(opt('custom', 'Your own text…'));
    sims.push(opt('custom-wc', 'Your own text with word suggestions…'));
    els.select.innerHTML =
      `<optgroup label="Featured replays">${featured.join('')}</optgroup>` +
      (library.length ? `<optgroup label="All recorded runs (${library.length})">${library.join('')}</optgroup>` : '') +
      `<optgroup label="Simulated EEG">${sims.join('')}</optgroup>`;
  }

  async function loadChoice(value) {
    stop();
    els.endcard.hidden = true;
    els.customField.hidden = value !== 'custom' && value !== 'custom-wc';
    let data, meta;
    if (value === 'custom' || value === 'custom-wc') {
      const r = await fetch(value === 'custom' ? '/api/demo/simulate' : '/api/demo/simulate_wc', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                                body: JSON.stringify({ message: els.customText.value }) });
      data = await r.json();
      if (!r.ok) throw new Error(data.error || 'simulation failed');
      meta = { kind: 'simulation', title: 'Your text' };
    } else {
      const [kind, n] = value.split(':');
      const m = st.manifest;
      const wcN = kind === 'wc' && n === 'present' ? m.word_completion_present.index : n;
      const entry = kind === 'replay' ? m.replays[n - 1] : kind === 'lib' ? m.library.find(r => r.run_id === n)
        : kind === 'phrase' ? (m.quick_phrase_sims || [])[n - 1]
        : kind === 'wc' ? (m.word_completion_sims || [])[wcN - 1] : m.simulations[n - 1];
      if (!entry) throw new Error(`unknown session ${value}`);
      data = await api(entry.file);
      meta = { kind: data.kind, entry };
    }
    setSession(data, meta, value);
  }

  function setSession(data, meta, value) {
    st.session = data;
    st.meta = meta;
    st.value = value;
    if (data.word_completion && !PRESENT_KEEP_TOGGLE) st.wcArm = 'lm_wc';   // default: suggestions on
    prepareArm();
    const replay = data.kind === 'recorded_replay';
    document.body.dataset.mode = replay ? 'replay' : 'simulation';
    els.modeTitle.textContent = replay ? 'Recorded EEG replay' : data.phrase_row ? 'Simulated EEG · quick phrases'
      : data.word_completion ? 'Simulated EEG · word suggestions' : 'Simulated EEG';
    els.modeLabel.textContent = replay
      ? `Offline replay of recorded EEG · Study D participant ${data.subject}, held-out run (${data.condition}) · not a live user`
      : data.label;
    els.chips.innerHTML = data.word_completion
      ? [...data.message].map(ch => chip(ch === ' ' ? 'Sp' : ch)).join('')
      : L.scored(data).map(c => chip(c.target)).join('');
    els.foot.textContent = 'Classifier: M0 (logistic, calibrated) · stops when 80% sure (2–10 sequences) · language model: DistilGPT-2 · ' +
      (FAST ? 'accelerated legacy timing (not real time)'
            : replay ? `timing = recorded flash timing (${L.soaMs(data)} ms per flash); pauses between characters not part of the recording`
                     : `timing = Study D flash timing (${L.soaMs(data)} ms per flash); pauses between selections added`);
    if (!PRESENT) setSpeed(replay ? 1 : 2);   // default: real time for recordings, 2x for simulations
    setBadge('ready', 'Ready');
    els.play.textContent = '▶ Play';
    render(true);
  }

  let PRESENT_KEEP_TOGGLE = false;
  /* (Re)build the right column for the current arm: schedule, keyboard, toggle and labels. */
  function prepareArm() {
    const data = st.session;
    cols.lm.arm = RA();
    st.S = L.schedule(data, RA(), MODE);
    st.t = 0;
    st.posKey = '';
    buildKeyboards(!!data.phrase_row);
    els.wcBar.hidden = !data.word_completion;
    document.body.dataset.wc = data.word_completion ? '1' : '';
    els.wcToggle.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.wc === st.wcArm));
    els.wcLabel.textContent = data.word_completion && RA() === 'lm_wc' ? data.wc_label : '';
    const first = L.charsFor(data, RA())[0];
    els.alpha.textContent = `(weight ${first.arms[RA()].alpha}${data.word_completion && RA() === 'lm_wc' ? ' + word suggestions' : ''})`;
  }

  /* ------------------------------------------------------------ rendering */
  function render(force = false) {
    const S = st.S;
    const pos = { plain: L.armPos(S, 'plain', st.t), lm: L.armPos(S, 'lm', st.t) };
    const key = ['plain', 'lm'].map(a => `${pos[a].phase}|${pos[a].char}|${pos[a].seq}|${pos[a].flash}`).join('/');
    if (!force && key === st.posKey) return;
    st.posKey = key;
    const chars = { plain: L.charsFor(st.session, cols.plain.arm), lm: L.charsFor(st.session, cols.lm.arm) };
    const sum = L.summarize(st.session, RA());
    const cnt = { plain: L.counters(st.session, cols.plain.arm, pos.plain), lm: L.counters(st.session, cols.lm.arm, pos.lm) };

    [...els.chips.children].forEach((el, i) => {
      if (WC()) {   // progress through the intended text = length of each column's text so far
        const a = cnt.plain.text.length, b = cnt.lm.text.length;
        el.classList.toggle('now', pos.plain.phase !== 'done' && i === a);
        el.classList.toggle('now-lm', pos.lm.phase !== 'done' && i === b);
        el.classList.toggle('done', i < Math.min(a, b));
        return;
      }
      el.classList.toggle('now', pos.plain.phase !== 'done' && i === pos.plain.char);
      el.classList.toggle('now-lm', pos.lm.phase !== 'done' && i === pos.lm.char);
      el.classList.toggle('done', pos.plain.phase === 'done' || i < Math.min(pos.plain.char, pos.lm.char));
    });
    const status = (name, p, n) => p.phase === 'done' ? `${name}: finished`
      : p.phase === 'intro' ? `${name}: starting`
      : `${name}: ${WC() ? 'selection ' : ''}${p.char + 1}/${n} · ${p.phase === 'flash' ? `seq ${p.seq}` : 'selected'}`;
    els.statusPlain.textContent = status('Without LM', pos.plain, chars.plain.length);
    els.statusLm.textContent = status(WC() && RA() === 'lm_wc' ? 'LM + words' : 'With LM', pos.lm, chars.lm.length);

    for (const col of Object.values(cols)) {
      const other = col.name === 'plain' ? 'lm' : 'plain';
      renderColumn(col, chars[col.name], pos[col.name], pos[other], sum[col.name], sum[other], cnt[col.name]);
    }
    renderPhrases(cnt.lm.text, L.charsFor(st.session, cols.lm.arm), pos.lm);
    drawSpark(chars, pos);
  }

  function renderColumn(col, chars, pos, otherPos, mine, theirs, cnt) {
    const done = pos.phase === 'done';
    const c = chars[pos.char];
    const s = L.armState(c, col.arm, pos);
    if (col.suggCells) {   // suggestion row shows the current selection's 4 words
      for (const k of [...col.keys.keys()]) if (L.isSugg(k)) col.keys.delete(k);
      const words = done ? [] : (c.suggestions || []);
      col.suggCells.forEach((el, j) => {
        el.className = `key sugg-key${j === 0 && words.length ? ' top1' : ''}${words[j] ? '' : ' blank'}`;
        el.textContent = words[j] || '';
        if (words[j]) col.keys.set(`sugg:${words[j]}`, el);
      });
    }
    for (const el of col.keys.values()) el.className = el.className.replace(/ (lit|target|lead|chosen-ok|chosen-bad)/g, '');
    const add = (k, cls) => { const el = col.keys.get(k); if (el) el.className += ` ${cls}`; };
    if (!done) add(c.target, 'target');
    const fl = s.flashing && pos.flash >= 0 ? (c.sequences[pos.seq - 1] || [])[pos.flash] : null;
    if (fl) for (const k of fl.keys) add(k, 'lit');
    if (s.decided && !done) add(s.decision, s.correct ? 'chosen-ok' : 'chosen-bad');
    else if (s.leading && !done) add(s.leading.key, 'lead');

    col.correct.textContent = cnt.correct;
    col.total.textContent = WC() ? `${cnt.total} selections` : cnt.total;
    col.sequences.textContent = cnt.sequences;
    if (WC()) {
      col.sw.innerHTML = `<span>Selections</span> <b>${cnt.decided}</b> <span>Sequences</span> <b>${cnt.sequences}</b>
        <span>Recording time</span> <b data-k="clock">${L.clock(cnt.recordingMs)}</b> <span>Chars/min</span> <b>${cnt.charsPerMin.toFixed(1)}</b>`;
    } else if (!col.sw.querySelector('[data-k="clock"]') || col.sw.children.length !== 2) {
      col.sw.innerHTML = `<span>Recording time</span> <b data-k="clock">${L.clock(cnt.recordingMs)}</b>`;
    } else {
      col.sw.querySelector('[data-k="clock"]').textContent = L.clock(cnt.recordingMs);
    }

    const upto = done ? chars.length : pos.char + (s.decided ? 1 : 0);
    if (WC()) {   // word selections complete the partial word; they are not extra characters
      col.decoded.innerHTML = L.wcSegments(chars, col.arm, upto).map(g =>
        g.type === 'word' ? `<span class="chip word ${g.ok ? 'ok' : 'bad'}" title="word suggestion">${esc(g.text)}</span>`
        : g.type === 'auto-space' ? `<span class="chip auto-space ${g.ok ? 'ok' : 'bad'}" title="space added with the word">␣</span>`
        : g.type === 'noop' ? `<span class="chip noop" title="${esc(L.keyName(g.key))}: wrong selection, types nothing">${esc(L.glyph(g.key))}</span>`
        : chip(g.key, g.ok ? 'ok' : 'bad')).join('') || '<span class="prior-none">Selected keys appear here</span>';
    } else {
      col.decoded.innerHTML = chars.slice(0, upto).map(ch => {
        const a = ch.arms[col.arm];
        return chip(a.decision, a.correct ? 'ok' : 'bad');
      }).join('') || '<span class="prior-none">Selected keys appear here</span>';
    }

    const otherDone = otherPos.phase === 'done';
    const sooner = Math.round((theirs.recordingMs - mine.recordingMs) / 1000);
    col.root.classList.toggle('finished-first', done && !otherDone);
    if (done && !otherDone) col.guess.innerHTML = `<b>Finished — ${sooner} s sooner</b> · ${cnt.correct} of ${cnt.total} correct`;
    else if (done) col.guess.innerHTML = `Finished: <b>${cnt.correct} of ${cnt.total}</b> correct · <b>${cnt.sequences}</b> sequences · ${L.clock(cnt.recordingMs)} recording time`;
    else {
      const lead = !s.decided && otherDone ? 'Still collecting evidence… ' : '';
      if (s.decided) col.guess.innerHTML = `Selected <b>${esc(L.glyph(s.decision))}</b>${L.isSugg(s.decision) ? ' (word)' : ''} after ${s.stop} sequence${s.stop > 1 ? 's' : ''}${s.ranOut ? ' (no more recorded)' : ''} ${s.correct ? '✓' : '✗ (wanted ' + esc(L.glyph(c.target)) + ')'}`;
      else if (s.leading) col.guess.innerHTML = `${lead}Leading guess <b>${esc(L.glyph(s.leading.key))}</b> · ${pct(s.leading.p)} sure · needs 80%`;
      else col.guess.textContent = lead || 'Collecting evidence…';
    }

    if (col.prior && done) col.prior.innerHTML = '<span class="prior-none">Done.</span>';
    else if (col.prior) {
      const top = (c.prior_top5 || []).slice(0, 3);
      const flat = !top.length || Math.abs(top[0].p - top[top.length - 1].p) < 1e-6;
      col.prior.innerHTML = flat
        ? '<span class="prior-none">No text yet, so every key starts equal.</span>'
        : '<span class="prior-title">Next-key guess</span>' + top.map(e =>
          `<span class="pbar${L.isSugg(e.key) ? ' word' : ''}"><b>${esc(L.isPhrase(e.key) ? st.phrases.shown[+e.key.split(':')[1]].icon : L.glyph(e.key))}</b><span class="track"><span class="fill" style="width:${(100 * e.p).toFixed(1)}%"></span></span><span class="v">${pct(e.p)}</span></span>`).join('');
    }
  }

  /* Quick-phrase strip. Recorded replays: passive prefix highlight only (no effect on decoding).
     Phrase-row simulations: the phrases are also a flash row on the keyboard. */
  function renderPhrases(textSoFar, chars, pos) {
    const done = pos.phase === 'done';
    const keys = chars.slice(0, done ? chars.length : pos.char + (L.armState(chars[pos.char], RA(), pos).decided ? 1 : 0))
      .map(c => c.arms[RA()].decision);
    const text = textSoFar.toUpperCase();
    const chosen = keys.find(k => L.isPhrase(k));
    const items = st.phrases.shown.map((p, j) => ({ ...p, key: `phrase:${j}` }));
    let html = items.map(p => {
      const match = text && p.text.startsWith(text) && !chosen;
      const cls = chosen === p.key ? 'chosen' : match ? 'match' : '';
      return `<span class="qp ${cls}" title="${esc(p.text)}"><i>${esc(p.icon)}</i>${esc(p.text)}</span>`;
    }).join('');
    html += `<span class="qp recent ${st.recent ? '' : 'empty'}" title="learned this session (in memory only)"><i>↺</i>${
      st.recent ? `Recent: ${esc(st.recent)}` : 'Recent: —'}<small>learned this session</small></span>`;
    els.phraseChips.innerHTML = html;
    const sel = !!st.session.phrase_row;
    els.phraseLabel.textContent = st.phrases.label;
    els.phraseLabel.title = sel ? 'Selectable: the phrases are an extra flash row on the keyboard.'
      : 'Passive: highlights phrases matching the text so far (with LM); no effect on decoding.';
    els.phraseChips.insertAdjacentHTML('afterbegin', `<span class="qp-mode">${sel ? 'selectable' : 'passive'}</span>`);
  }

  function drawSpark(chars, pos) {
    const cv = els.spark;
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const n = st.session.phrase_row || (WC() && RA() === 'lm_wc') ? 18 : L.FLASHES_PER_SEQUENCE;
    const bw = w / n, rh = h / 2;
    ['plain', 'lm'].forEach((name, r) => {
      const y0 = r * rh;
      g.fillStyle = '#eef1ec';
      for (let i = 0; i < n; i++) g.fillRect(i * bw + 2, y0 + 2, bw - 4, rh - 4);
      const p = pos[name];
      if (p.phase === 'done' || p.seq < 1) return;
      const c = chars[name][p.char];
      const seq = c.sequences[p.seq - 1];
      if (!seq) return;
      const upto = p.phase === 'flash' ? p.flash : seq.length - 1;
      for (let i = 0; i <= upto && i < seq.length; i++) {
        const f = seq[i];
        if (f.p == null) continue;
        const bh = Math.max(2, f.p * (rh - 4));
        g.fillStyle = f.keys.includes(c.target) ? (name === 'lm' ? '#2f8a57' : '#1d6a47') : '#a3ada6';
        g.fillRect(i * bw + 2, y0 + rh - 2 - bh, bw - 4, bh);
      }
    });
  }

  /* ------------------------------------------------------------ end card */
  function resultTiles(session) {
    if (session.word_completion) return wcTiles(session);
    const s = L.summarize(session, RA());
    return `<div class="row">
      <div class="tile"><div class="muted">Without language model</div><div class="big">${s.plain.correct}/${s.characters} correct</div><div>${s.plain.sequences} sequences of flashes</div></div>
      <div class="tile lm"><div class="muted">With language model</div><div class="big">${s.lm.correct}/${s.characters} correct</div><div>${s.lm.sequences} sequences of flashes</div></div></div>
      <div class="timerow">Time to spell (recorded flash time): without LM <b>${L.clock(s.plain.recordingMs)}</b> · with LM <b>${L.clock(s.lm.recordingMs)}</b></div>${
      session.phrase_row ? `<div class="timerow">Selections: <b>${session.selections_letter_by_letter}</b> letter-by-letter vs <b>${session.selections_with_phrase}</b> with a quick phrase <span class="muted">(${esc(session.phrase_label)})</span></div>` : ''}`;
  }

  /* Word-completion end card: every figure computed by logic.js from the track (= JSON metrics, checked). */
  function wcTiles(session) {
    const arms = [['eeg_only', 'Without language model (letters)'], ['lm', 'With language model, letters only'],
                  ['lm_wc', 'With language model + word suggestions']];
    const w = Object.fromEntries(arms.map(([a]) => [a, L.wcSummary(session, a)]));
    const acc = a => session.metrics[a].char_accuracy;
    const tile = ([a, label]) => `<div class="tile${a === 'lm_wc' ? ' lm' : ''}"><div class="muted">${label}</div>
      <div class="big">${w[a].selections} selections</div><div>${acc(a).toFixed(0)}% characters correct · ${L.clock(w[a].recordingMs)} recording time · ${w[a].charsPerMin.toFixed(1)} chars/min</div>
      <div class="muted">“${esc(w[a].finalText)}”</div></div>`;
    return `<div class="row three">${arms.map(tile).join('')}</div>
      <div class="timerow">Keystroke savings: <b>${Math.round(100 * w.lm_wc.keystrokeSavings)}%</b> · Selections: <b>${w.lm.selections}</b> letters vs <b>${w.lm_wc.selections}</b> with suggestions</div>
      <div class="muted">${esc(session.wc_label)}</div>`;
  }

  function paperBlock() {
    const it = st.paper.items;
    const g = id => {
      const v = it[id].values;
      return `<div class="paper"><div class="muted">${esc(it[id].label)}</div><div class="big">${signed(v.gain)} points</div>
        <div class="muted">95% CI [${v.ci_low.toFixed(2)}, ${v.ci_high.toFixed(2)}] · ${v.eeg_only.toFixed(2)}% → ${v.with_lm.toFixed(2)}%</div></div>`;
    };
    const d = it.study_d_m0.values;
    return `<div><strong>In the paper</strong> <span class="muted">— gain in character accuracy from adding the language model (prespecified tests)</span></div>
      <div class="papers">${g('study_q')}${g('study_e')}${g('study_g')}</div>
      <div class="muted">Study D held-out runs, classifier M0: ${d.eeg_only.toFixed(2)}% → ${d.with_lm.toFixed(2)}%.</div>`;
  }

  function caveat(session) {
    return session.kind === 'recorded_replay'
      ? 'Offline replay of recorded EEG; not a live user.'
      : 'Simulated EEG (scores sampled from recorded Study D distributions); not a recording and not a live user.';
  }

  function sessionName(s) {
    return s.kind === 'recorded_replay' ? `Replay ${s.subject}`
      : `${s.phrase_row ? 'Quick phrase' : s.word_completion ? 'Word suggestions' : 'Simulation'} “${s.message}”`;
  }

  function showEndcard(final = false) {
    const s = st.session;
    const title = s.kind === 'recorded_replay'
      ? `This replay: participant ${esc(s.subject)}, intended “${L.scored(s).map(c => L.glyph(c.target)).join('')}”`
      : `This ${s.phrase_row ? 'quick-phrase simulation' : s.word_completion ? 'word-suggestion simulation' : 'simulation'}: “${esc(s.message)}”`;
    const seen = final && st.seen.length > 1
      ? `<div class="muted">${st.seen.map(x => `${esc(x.name)}: ${x.s.plain.correct}/${x.s.plain.selections} → ${x.s.lm.correct}/${x.s.lm.selections} correct selections, ${L.clock(x.s.plain.recordingMs)} → ${L.clock(x.s.lm.recordingMs)} recording time`).join(' · ')}</div>` : '';
    els.endcard.innerHTML = `<h3>${title}</h3>${resultTiles(s)}${seen}${paperBlock()}
      <div class="caveat">${caveat(s)}</div>${PRESENT ? '' : '<button type="button" id="closeEnd">Close</button>'}`;
    els.endcard.hidden = false;
    const close = $('#closeEnd');
    if (close) close.onclick = () => { els.endcard.hidden = true; };
  }

  /* ------------------------------------------------------------ playback */
  /* Timer-driven (not requestAnimationFrame): position is a pure function of
     elapsed time, and timers keep running where rAF can be suspended. */
  const TICK_MS = 16;
  function frame() {
    if (!st.playing) return;
    const ts = performance.now();
    st.t += (ts - st.last) * st.speed;
    st.last = ts;
    const end = st.stopAtRight ? st.S.arms.lm.total : st.S.total;
    if (st.t >= end) {
      st.t = end;
      render();
      finish();
      return;
    }
    render();
    st.raf = setTimeout(frame, TICK_MS);
  }

  function play() {
    if (st.t >= (st.stopAtRight ? st.S.arms.lm.total : st.S.total)) { st.t = 0; els.endcard.hidden = true; }
    st.playing = true;
    st.started = st.started ?? performance.now();
    st.last = performance.now();
    setBadge('playing', 'Playing');
    els.play.textContent = '❚❚ Pause';
    st.raf = setTimeout(frame, TICK_MS);
  }

  function stop() {
    st.playing = false;
    clearTimeout(st.raf);
  }

  function pause() {
    stop();
    setBadge('paused', 'Paused');
    els.play.textContent = '▶ Play';
  }

  function finish() {
    stop();
    setBadge('complete', 'Complete');
    els.play.textContent = '▶ Play again';
    const s = L.summarize(st.session, RA());
    st.seen.push({ name: sessionName(st.session), s });
    // learned slot: last completed message (right-column output), in memory only
    const rc = L.charsFor(st.session, RA());
    st.recent = (WC() ? rc[rc.length - 1].text_after
                      : L.decodedText(rc.map(c => c.arms[RA()].decision))).trim() || st.recent;
    render(true);
    if (TIMING_LOG) logTiming({ event: 'playback', value: st.value, speed: st.speed,
                                ms: Math.round(performance.now() - st.started),
                                scheduled_ms: Math.round((st.stopAtRight ? st.S.arms.lm.total : st.S.total) / st.speed) });
    st.started = null;
    if (st.onDone) st.onDone();
    else showEndcard();
  }

  function logTiming(obj) {
    fetch('/api/demo/timing', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...obj, wall: Date.now() }) })
      .catch(() => {});
  }

  /* ------------------------------------------------------------ presentation */
  const wait = ms => new Promise(r => setTimeout(r, ms));
  async function presentation() {
    document.body.classList.add('present');
    const speedText = v => (v === 1 ? 'in real time' : `at ${v}× speed`);
    for (let i = 0; i < PRESENT_ORDER.length; i++) {
      const [v, speed] = PRESENT_ORDER[i];
      await loadChoice(v);
      setSpeed(speed);
      const d = st.session;
      const word = L.scored(d).map(c => L.glyph(c.target)).join('');
      st.stopAtRight = v.startsWith('wc');   // word step ends when the suggestion column finishes
      const [h, p] = v.startsWith('wc')
        ? [`${i + 1}. Simulated EEG with word suggestions`, `“${d.message}”: letters only on the left, letters + 4 word suggestions on the right. The step ends when the right side finishes.`]
        : v.startsWith('replay')
        ? [`${i + 1}. Recorded EEG replay, ${FAST ? 'accelerated' : speedText(speed)}`,
           `Participant ${d.subject} tried to spell “${word}”. Same brain signals, two decoders${speed === 1 && !FAST ? ' — watch the right side finish first.' : '.'}`]
        : d.phrase_row
          ? [`${i + 1}. Simulated EEG with quick phrases`, `Spell “I N”, then pick 💧 ${d.message} from the phrase row. Scores sampled from recorded Study D distributions.`]
          : [`${i + 1}. Simulated EEG`, `An AAC phrase, “${d.message}”, with scores sampled from recorded Study D distributions.`];
      els.titlecard.innerHTML = `<h3>${esc(h)}</h3><p>${esc(p)}</p>`;
      els.titlecard.hidden = false;
      await wait(2600);
      els.titlecard.hidden = true;
      await new Promise(res => { st.onDone = res; play(); });
      st.onDone = null;
      if (i < PRESENT_ORDER.length - 1) {
        els.endcard.innerHTML = `<h3>${d.kind === 'recorded_replay' ? 'Replay' : 'Simulation'} result</h3>${resultTiles(d)}<div class="caveat">${caveat(d)}</div>`;
        els.endcard.hidden = false;
        await wait(3800);
        els.endcard.hidden = true;
      } else {
        showEndcard(true);
      }
    }
    st.stopAtRight = false;
    if (TIMING_LOG) logTiming({ event: 'presentation_complete', ms: Math.round(performance.now() - t0) });
  }

  /* ------------------------------------------------------------ init */
  async function init() {
    [st.manifest, st.paper, st.phrases] = await Promise.all([api('manifest.json'), api('paper_summary.json'), api('quick_phrases.json')]);
    L.setPhrases(Object.fromEntries(st.phrases.shown.map((p, j) => [`phrase:${j}`, p])));
    sessionOptions();
    await loadChoice(PRESENT ? PRESENT_ORDER[0][0] : (params.get('session') || 'replay:1'));
    els.select.value = st.value;
    requestAnimationFrame(() => {
      if (TIMING_LOG) logTiming({ event: 'first_frame', ms: Math.round(performance.now() - t0) });
    });
    els.select.onchange = () => loadChoice(els.select.value).catch(err => setBadge('ready', err.message));
    els.customText.onchange = () => { if (els.select.value === 'custom') loadChoice('custom').catch(err => setBadge('ready', err.message)); };
    els.play.onclick = () => (st.playing ? pause() : play());
    els.restart.onclick = () => { stop(); st.t = 0; els.endcard.hidden = true; render(true); play(); };
    els.speeds.forEach(b => b.onclick = () => setSpeed(Number(b.dataset.speed)));
    els.wcToggle.querySelectorAll('button').forEach(b => b.onclick = () => {
      stop();
      st.wcArm = b.dataset.wc;
      prepareArm();
      els.endcard.hidden = true;
      setBadge('ready', 'Ready');
      els.play.textContent = '▶ Play';
      render(true);
    });
    window.addEventListener('resize', () => render(true));
    if (PRESENT) presentation();
    else if (params.get('autoplay') === '1') play();
  }
  init().catch(err => { setBadge('ready', 'Could not load demo data'); els.modeLabel.textContent = err.message; });
})();
