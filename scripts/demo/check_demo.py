#!/usr/bin/env python3
"""Determinism and number checks for the Neural Type demo (task E).

1. Each demo JSON read twice from disk and fetched through the API (from a cold
   server started here) is byte-identical.
2. UI-facing numbers, computed by prototype/logic.js itself (run under
   JavaScriptCore), equal the values recomputed in Python from the JSON and the
   stored summaries.
3. paper_summary.json values equal the result JSONs they cite (re-derived).
4. Simulations re-generated in memory are byte-identical to the stored files.
5. Parity gate recorded as passed; grid matches the Study D layout; recorded vs
   simulated labels present; banned jargon absent from the UI sources.
Exit code 1 on any failure.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DD = ROOT / "prototype/demo_data"
JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
UI_FILES = ["index.html", "app.js", "logic.js", "styles.css"]
BANNED = ["Research arm", "Evidence boundary", "RAG is disabled", "Load backend run", "G3 no-go", "scan_mode",
          "SWLDA", "Backend result reproduced", "Frozen replay result"]
FAIL = []
STOPWATCH = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def demo_files():
    m = json.loads((DD / "manifest.json").read_text())
    return ["manifest.json", "paper_summary.json"] + [r["file"] for r in m["replays"]] + \
        [s["file"] for s in m["simulations"]] + [s["file"] for s in m.get("quick_phrase_sims", [])] + \
        ["quick_phrases.json"] + [r["file"] for r in m.get("library", [])] + \
        [s["file"] for s in m.get("word_completion_sims", [])] + \
        (["word_vocab.json", "word_completion_sanity.json"] if m.get("word_completion_sims") else [])


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def api_bytes(files):
    port = free_port()
    env = dict(os.environ, P300_PROTOTYPE_PORT=str(port))
    proc = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(ROOT / "prototype/server.py")], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1).read()
                break
            except Exception:
                if time.time() - t0 > 60:
                    raise SystemExit("server did not start")
                time.sleep(0.2)
        out = {}
        for f in files:
            out[f] = [urllib.request.urlopen(f"http://127.0.0.1:{port}/api/demo/{f}").read() for _ in range(2)]
        heads = {u: urllib.request.urlopen(f"http://127.0.0.1:{port}{u}").headers.get("Cache-Control")
                 for u in ("/", "/app.js", "/api/demo/manifest.json", "/api/health")}
        return out, heads
    finally:
        proc.terminate()
        proc.wait()


def js_numbers(files):
    harness = f"""
load({json.dumps(str(ROOT / 'prototype/logic.js'))});
var L = this.NTLogic, out = {{}};
var files = {json.dumps({f: str(DD / f) for f in files})};
for (var name in files) {{
  var s = JSON.parse(readFile(files[name]));
  var res = {{}};
  if (s.tracks) {{
    var wc = {{}}, badw = 0, stepsw = 0;
    ['eeg_only', 'lm', 'lm_wc'].forEach(function (arm) {{ wc[arm] = L.wcSummary(s, arm); }});
    ['lm', 'lm_wc'].forEach(function (arm) {{
      var S = L.schedule(s, arm, 'independent');
      ['plain', 'lm'].forEach(function (name) {{
        var tl = S.arms[name], key = name === 'plain' ? 'eeg_only' : arm, ch = L.charsFor(s, key);
        for (var t = 0; t <= S.total + 1; t += tl.flashMs / 2) {{
          var p = L.positionAt(tl, t); stepsw++;
          if (p.phase === 'flash') {{
            var seq = ch[p.char].sequences[p.seq - 1];
            if (!seq || !seq[p.flash]) badw++;
          }}
        }}
        var endc = L.counters(s, key, L.positionAt(tl, S.total + 1));
        wc['end_' + key] = {{ selections: endc.decided, sequences: endc.sequences, recordingMs: endc.recordingMs,
                             charsPerMin: endc.charsPerMin, text: endc.text }};
      }});
    }});
    var segBad = 0, segN = 0, wordSel = 0;
    ['eeg_only', 'lm', 'lm_wc'].forEach(function (arm) {{
      var tr = L.charsFor(s, arm);
      for (var u = 1; u <= tr.length; u++) {{
        segN++;
        if (L.segmentsText(L.wcSegments(tr, arm, u)) !== tr[u - 1].text_after) segBad++;
        if (L.isSugg(tr[u - 1].arms[arm].decision)) wordSel++;
      }}
    }});
    wc.segments = {{ checked: segN, bad: segBad, word_selections: wordSel }};
    res.wc = wc; res.sweep = {{ steps: stepsw, bad: badw }};
    out[name] = res;
    continue;
  }}
  ['lm', 'lm_085'].forEach(function (arm) {{
    var S = L.schedule(s, arm, 'independent');
    var endP = L.armPos(S, 'plain', S.total + 1), endL = L.armPos(S, 'lm', S.total + 1);
    res[arm] = {{ summary: L.summarize(s, arm), ms_1x: L.durationMs(s, 1, arm),
                 ms_2x: L.durationMs(s, 2, arm), ms_4x: L.durationMs(s, 4, arm),
                 ms_fast_2x: L.durationMs(s, 2, arm, 'lockstep'),
                 tag: s.summary ? L.outcomeTag({{ eeg_only: s.summary.eeg_only, lm: s.summary[arm] }}) : null,
                 done_plain: L.counters(s, 'eeg_only', endP), done_lm: L.counters(s, arm, endL) }};
  }});
  var bad = 0, steps = 0, ch = L.scored(s), mono = 0;
  ['independent', 'lockstep'].forEach(function (mode) {{
    var S = L.schedule(s, 'lm', mode);
    ['plain', 'lm'].forEach(function (name) {{
      var tl = S.arms[name], key = name === 'plain' ? 'eeg_only' : 'lm', last = -1;
      for (var t = 0; t <= S.total + 1; t += tl.flashMs / 2) {{
        var p = L.positionAt(tl, t); steps++;
        if (p.phase === 'flash') {{
          var seq = ch[p.char].sequences[p.seq - 1];
          if (!seq || !seq[p.flash] || p.flash < 0) bad++;
        }}
        var rec = L.counters(s, key, p).recordingMs;   // stopwatch never runs backwards
        if (rec < last) mono++;
        last = rec;
      }}
    }});
  }});
  res.stopwatch_backwards = mono;
  res.sweep = {{ steps: steps, bad: bad }};
  out[name] = res;
}}
print(JSON.stringify(out));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(harness)
    try:
        return json.loads(subprocess.check_output([JSC, fh.name], text=True))
    finally:
        os.unlink(fh.name)


def library_report(man, js):
    """Library coverage, outcome counts and pooled accuracy vs the cued-target records."""
    lib = man.get("library", [])
    if not lib:
        check(False, "manifest has a library")
        return
    ref_doc = json.loads((ROOT / "results/tables/posthoc_studyd_cue_rescore_partA_finalist_t1.json").read_text())
    cue_keys = ref_doc["cue_keys_by_run"]
    elig = sorted(r for r, k in cue_keys.items() if all(x is not None and len(x) == 1 for x in k))
    ids = [r["run_id"] for r in lib]
    check(ids == elig, f"library = every eligible manifest run, sorted ({len(ids)} of {len(cue_keys)} runs)")
    for r in lib:
        d = json.loads((DD / r["file"]).read_text())
        if r["word"] != "".join(cue_keys[r["run_id"]]) or d["cue_keys"] != cue_keys[r["run_id"]]:
            check(False, f"{r['run_id']}: word/cue keys equal the cued re-scoring")
    tags = [js[r["file"]]["lm"]["tag"] for r in lib]
    counts = {t: tags.count(t) for t in ("LM helped", "no change", "LM hurt")}
    n = sum(r["summary"]["characters"] for r in lib)
    eeg = sum(r["summary"]["eeg_only"]["correct"] for r in lib)
    lm = sum(r["summary"]["lm"]["correct"] for r in lib)
    eseq = sum(r["summary"]["eeg_only"]["sequences"] for r in lib)
    lseq = sum(r["summary"]["lm"]["sequences"] for r in lib)
    ref = [x for x in ref_doc["records_cue"] if x["model"] == "M0" and x["run_id"] in set(ids) and not x["zero_coverage"]]
    r_eeg = sum(bool(x["correct_eeg"]) for x in ref)
    r_lm = sum(bool(x["correct_fused"]) for x in ref)
    check((len(ref), r_eeg, r_lm) == (n, eeg, lm),
          f"library pooled accuracy equals cued-target records for those runs: EEG-only {eeg}/{n} = "
          f"{100 * eeg / n:.2f}% (ref {r_eeg}/{len(ref)}), alpha 0.1 {lm}/{n} = {100 * lm / n:.2f}% (ref {r_lm}/{len(ref)})")
    check(eseq == sum(x["eeg_sequences_used"] for x in ref) and lseq == sum(x["sequences_used"] for x in ref),
          f"library sequences equal cued-target records: EEG-only {eseq}, alpha 0.1 {lseq}")
    print(f"LIBRARY: {len(lib)} runs, {n} characters; LM helped {counts['LM helped']}, no change "
          f"{counts['no change']}, hurt {counts['LM hurt']}; pooled EEG-only {100 * eeg / n:.2f}% vs "
          f"alpha 0.1 {100 * lm / n:.2f}%; sequences/char {eseq / n:.2f} vs {lseq / n:.2f}")


def main():
    files = demo_files()
    # 1. byte identity: disk twice, API twice (cold server)
    disk = {f: [(DD / f).read_bytes(), (DD / f).read_bytes()] for f in files}
    api, heads = api_bytes(files)
    check(all(v == "no-store" for v in heads.values()), f"Cache-Control: no-store on static and API responses {heads}")
    for f in files:
        check(disk[f][0] == disk[f][1] == api[f][0] == api[f][1],
              f"{f}: disk x2 and API x2 byte-identical (sha256 {hashlib.sha256(disk[f][0]).hexdigest()[:12]})")

    # 2. UI numbers from logic.js vs JSON
    sess = [f for f in files if f.startswith(("replay_", "sim_", "phrase_", "library/")) and not f.startswith("sim_wc_")]
    wcf = [f for f in files if f.startswith("sim_wc_")]
    js = js_numbers(sess + wcf)
    man = json.loads((DD / "manifest.json").read_text())
    man_sum = {r["file"]: r["summary"] for r in man["replays"]} | {s["file"]: s["summary"] for s in man["simulations"] + man.get("quick_phrase_sims", [])}
    lib_sum = {r["file"]: r["summary"] for r in man.get("library", [])}
    for f in sess:
        d = json.loads((DD / f).read_text())
        chars = [c for c in d["characters"] if not c["zero_coverage"]]
        for arm in ("lm", "lm_085"):
            py = {"plain": {"correct": sum(c["arms"]["eeg_only"]["correct"] for c in chars),
                            "sequences": sum(c["arms"]["eeg_only"]["stop"] for c in chars)},
                  "lm": {"correct": sum(c["arms"][arm]["correct"] for c in chars),
                         "sequences": sum(c["arms"][arm]["stop"] for c in chars)}}
            j = js[f][arm]
            ok = all(j["summary"][k]["correct"] == py[k]["correct"] and j["summary"][k]["sequences"] == py[k]["sequences"]
                     for k in py) and j["summary"]["characters"] == len(chars)
            ok &= j["done_plain"]["correct"] == py["plain"]["correct"] and j["done_lm"]["correct"] == py["lm"]["correct"]
            ok &= j["done_plain"]["sequences"] == py["plain"]["sequences"] and j["done_lm"]["sequences"] == py["lm"]["sequences"]
            stored = d["summary"]
            ok &= stored["eeg_only"] == py["plain"] and stored[arm] == py["lm"]
            if f in lib_sum:
                ok &= lib_sum[f] == {"characters": stored["characters"], "eeg_only": stored["eeg_only"], "lm": stored["lm"]}
                ok &= j["tag"] == ("LM helped" if py["lm"]["correct"] > py["plain"]["correct"] else
                                   "LM hurt" if py["lm"]["correct"] < py["plain"]["correct"] else "no change") \
                    if arm == "lm" else True
            else:
                ok &= man_sum[f] == stored
            check(ok, f"{f} [{arm}]: UI end card/counters {py['plain']['correct']}/{len(chars)} -> "
                      f"{py['lm']['correct']}/{len(chars)}, sequences {py['plain']['sequences']} -> "
                      f"{py['lm']['sequences']} equal JSON")
        # internal consistency of each arm trace
        good = True
        for c in chars:
            for a in c["arms"].values():
                good &= len(a["posterior_top5"]) == a["stop"] and 1 <= a["stop"] <= 10
                # below min depth (2) only when the recording itself ran out of sequences
                good &= a["stop"] >= 2 or (not a["threshold_reached"] and len(c["sequences"]) == a["stop"])
                good &= a["correct"] == (a["decision"] == c["target"])
            good &= len(c["sequences"]) >= max(a["stop"] for a in c["arms"].values())
        check(good, f"{f}: per-character traces consistent (posteriors per sequence, stop 2..10 or recording exhausted)")
        soa = d.get("soa_ms", 125)
        for arm in ("eeg_only", "lm"):
            flashes = sum(len(sq) for c in chars for sq in c["sequences"][:c["arms"][arm]["stop"]])
            nominal = sum(c["arms"][arm]["stop"] for c in chars) * (18 if d.get("phrase_row") else 17) * soa
            got = js[f]["lm"]["done_plain" if arm == "eeg_only" else "done_lm"]["recordingMs"]
            partial = sum(1 for c in chars for sq in c["sequences"][:c["arms"][arm]["stop"]]
                          if len(sq) < (18 if d.get("phrase_row") else 17))
            STOPWATCH.append((f, arm, partial, nominal - flashes * soa))
            check(got == flashes * soa and (partial > 0 or got == nominal),
                  f"{f} [{arm}]: stopwatch total {got / 1000:.3f} s = recorded flashes {flashes} x {soa} ms"
                  + (f" (= sequences x 17 x SOA)" if partial == 0 else f"; {partial} partial sequence(s), "
                     f"sequences x 17 x SOA would be {nominal / 1000:.3f} s"))
        check(js[f]["stopwatch_backwards"] == 0, f"{f}: stopwatch never runs backwards (both modes, both columns)")
        check(js[f]["sweep"]["bad"] == 0, f"{f}: every playback position ({js[f]['sweep']['steps']} steps) shows a recorded flash")

    # 3. paper summary re-derived
    from scripts.demo import build_paper_summary as bps
    check(json.loads((DD / "paper_summary.json").read_text()) == bps.build(),
          "paper_summary.json equals values re-derived from results/tables/*.json")
    ps = json.loads((DD / "paper_summary.json").read_text())["items"]
    expect = {"study_q": (3.55, 2.47, 4.78), "study_e": (4.87,), "study_g": (5.54,)}
    for k, v in expect.items():
        got = (ps[k]["values"]["gain"], ps[k]["values"]["ci_low"], ps[k]["values"]["ci_high"])[:len(v)]
        check(got == v, f"paper_summary {k} gain {got} matches brief {v}")
    check((ps["study_d_m0"]["values"]["eeg_only"], ps["study_d_m0"]["values"]["with_lm"]) == (72.49, 78.4),
          "paper_summary Study D M0 72.49 -> 78.40")

    # 4. simulations regenerate byte-identically
    from functools import lru_cache
    from scripts.demo import sim_core as S
    from src.models.llm_predictor import LLMPredictor
    from run_pipeline import load_spelling_matrix
    spelling, _, _ = load_spelling_matrix("data/processed/grid_layout.json", study_name="StudyD")
    keys = [str(k) for k in spelling.ravel()]
    check(keys == man["grid"]["keys"], "manifest grid equals Study D grid_layout order")
    llm = LLMPredictor(spelling, local_files_only=True)
    prior = lru_cache(maxsize=None)(llm.predict_next_char)
    pools = S.load_pools()
    for s in man["simulations"]:
        stored = json.loads((DD / s["file"]).read_text())
        p = S.payload(s["message"], S.simulate(s["message"], keys, prior, pools, seed=0), 0, s["title"],
                      stored["pools"])
        p["predictor"] = stored["predictor"]
        check(S.dumps(p).encode() == (DD / s["file"]).read_bytes(), f"{s['file']}: regenerated simulation byte-identical")

    qp = json.loads((DD / "quick_phrases.json").read_text())
    want = "Quick phrases — generic AAC set, not personalised; concept feature, not evaluated in the paper."
    check(qp["label"] == want and [p["text"] for p in qp["shown"]] ==
          ["I NEED WATER", "CALL THE NURSE", "I AM IN PAIN", "PLEASE MOVE ME", "YES", "NO"],
          "quick_phrases.json: generic AAC set (6 shown) with the required label")
    for e in man.get("quick_phrase_sims", []):
        stored = json.loads((DD / e["file"]).read_text())
        plan = S.phrase_plan(e["message"])
        p = S.payload(e["message"], S.simulate_phrases(e["message"], plan, keys, prior, pools, seed=0), 0,
                      stored["title"], stored["pools"])
        p.update({k: stored[k] for k in ("phrase_row", "phrase_label", "plan", "selections_letter_by_letter",
                                         "selections_with_phrase", "predictor", "prior_note")})
        check(S.dumps(p).encode() == (DD / e["file"]).read_bytes() and stored["phrase_label"] == want
              and stored["plan"] == [list(x) for x in plan],
              f"{e['file']}: phrase-row simulation regenerates byte-identically, labelled, plan {len(plan)} selections")

    # 4b. word completion
    if wcf:
        from scripts.demo import word_suggest as W
        voc = json.loads((DD / "word_vocab.json").read_text())
        check(hashlib.sha256("\n".join(voc["words"]).encode()).hexdigest() == voc["sha256"] and voc["count"] == len(voc["words"]),
              f"word_vocab.json: {voc['count']} words, SHA-256 matches")
        sg = W.WordSuggester()
        sims_by_msg = {e["message"]: e["file"] for e in man["simulations"]}
        wl = "Word suggestions — simulated EEG; concept feature, not evaluated in the paper."
        for e in man["word_completion_sims"]:
            f = e["file"]
            d = json.loads((DD / f).read_text())
            tracks, metrics = S.simulate_wc(e["message"], keys, prior, sg.suggest, pools, seed=0)
            regen = S.wc_payload(e["message"], tracks, metrics, 0, d["title"], d["pools"], d["word_vocab_sha256"])
            check(S.dumps(regen).encode() == (DD / f).read_bytes(), f"{f}: regenerates byte-identically (seed 0)")
            check(d["label"].startswith("Simulated EEG") and d["wc_label"] == wl and d["word_vocab_sha256"] == voc["sha256"],
                  f"{f}: labelled simulated + word-suggestion label; vocabulary hash recorded")
            j = js[f]["wc"]
            ok = True
            for arm in ("eeg_only", "lm", "lm_wc"):
                m, w = d["metrics"][arm], j[arm]
                ok &= (w["selections"], w["sequences"], w["recordingMs"], w["finalText"]) == \
                      (m["selections"], m["sequences"], m["recording_ms"], m["final_text"])
                ok &= abs(w["charsPerMin"] - m["chars_per_min"]) < 1e-9 and abs(w["keystrokeSavings"] - m["keystroke_savings"]) < 1e-9
                ok &= abs(m["keystroke_savings"] - round(1 - m["selections"] / len(d["message"]), 4)) < 1e-12
                ok &= m == S.wc_metrics(d["message"], d["tracks"][arm], arm)
                end = j["end_" + arm]
                ok &= (end["selections"], end["sequences"], end["recordingMs"]) == (m["selections"], m["sequences"], m["recording_ms"])
                ok &= abs(end["charsPerMin"] - m["chars_per_min"]) < 1e-9
                ok &= m["letter_selections"] + m["suggestion_selections"] == m["selections"]
            ok &= d["metrics"]["eeg_only"]["suggestion_selections"] == 0 and d["metrics"]["lm"]["suggestion_selections"] == 0
            check(ok, f"{f}: UI counters/end card (logic.js) = JSON metrics; keystroke savings = 1 - selections/chars "
                      f"({d['metrics']['lm']['selections']} letters vs {d['metrics']['lm_wc']['selections']} with suggestions, "
                      f"savings {d['metrics']['lm_wc']['keystroke_savings']:.2f})")
            sg_ = j["segments"]
            check(sg_["bad"] == 0, f"{f}: displayed text = stored text after every selection ({sg_['checked']} prefixes, "
                                   f"{sg_['word_selections']} word selections complete the partial word, not appended)")
            check(js[f]["sweep"]["bad"] == 0, f"{f}: every playback position shows a flash ({js[f]['sweep']['steps']} steps)")
            if e["message"] in sims_by_msg:
                ref = json.loads((DD / sims_by_msg[e["message"]]).read_text())["characters"]
                same = [(t["arms"]["eeg_only"]["decision"], t["arms"]["eeg_only"]["stop"]) for t in d["tracks"]["eeg_only"]] == \
                       [(c["arms"]["eeg_only"]["decision"], c["arms"]["eeg_only"]["stop"]) for c in ref]
                check(same, f"{f}: EEG-only track equals {sims_by_msg[e['message']]} EEG-only decisions (same seeds)")
        san = json.loads((DD / "word_completion_sanity.json").read_text())
        check(san["seeds"] == [1, 50] and set(san["presets"]) == {e["message"] for e in man["word_completion_sims"]}
              and san["word_vocab_sha256"] == voc["sha256"], "word_completion_sanity.json: 50 seeds for every preset")
        pres = man.get("word_completion_present", {})
        check(pres.get("estimated_total_seconds", 999) <= 210, f"present word step: {pres.get('message')} "
              f"({pres.get('step_seconds_at_2x')} s at 2x, presentation ≈ {pres.get('estimated_total_seconds')} s)")

    # 5. gates and labels
    check(man["parity_gate"]["passed_locked_predictor"] and man["parity_gate"]["records"] == 342
          and man["parity_gate"]["reference_records"] == 342, "parity gate recorded as passed (342/342 records)")
    for f in sess:
        d = json.loads((DD / f).read_text())
        if f.startswith(("replay_", "library/")):
            check(d["kind"] == "recorded_replay" and "Recorded EEG replay" in d["label"], f"{f}: labelled recorded")
        else:
            check(d["kind"] == "simulation" and d["label"].startswith("Simulated EEG"), f"{f}: labelled simulated")
    for ui in UI_FILES:
        p = ROOT / "prototype" / ui
        if p.exists():
            text = p.read_text()
            hits = [b for b in BANNED if b in text]
            check(not hits, f"prototype/{ui}: no banned jargon {hits if hits else ''}")
    for ui, needle in (("index.html", "pauses between characters not part of the recording"),
                       ("app.js", "pauses between characters not part of the recording"),
                       ("index.html", "Real time (1×)")):
        check(needle in (ROOT / "prototype" / ui).read_text(), f"prototype/{ui}: contains '{needle}'")
    library_report(man, js)
    aff = [x for x in STOPWATCH if x[2] > 0]
    print(f"STOPWATCH: {len(STOPWATCH)} file-arms checked; {len(aff)} use partial recorded sequences "
          f"({sum(x[2] for x in aff)} partial sequences; sequences x 17 x SOA would overstate by "
          f"{sum(x[3] for x in aff) / 1000:.1f} s in total, max {max([x[3] for x in aff] or [0]) / 1000:.1f} s per file-arm)")
    print(f"\n{'ALL CHECKS PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED'}")
    print("durations 1x/2x/4x/legacy-2x (s): " + ", ".join(
        f"{f} {js[f]['lm']['ms_1x'] / 1000:.1f}/{js[f]['lm']['ms_2x'] / 1000:.1f}/{js[f]['lm']['ms_4x'] / 1000:.1f}/"
        f"{js[f]['lm']['ms_fast_2x'] / 1000:.1f}" for f in sess if not f.startswith("library/")))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
