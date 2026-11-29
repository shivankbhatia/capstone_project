#!/usr/bin/env python3
"""Precompute the demo simulations and print the sampler sanity check (task B).

Writes prototype/demo_data/sim_score_pools.npz, sim_{1,2,3}.json and adds a
``simulations`` block to prototype/demo_data/manifest.json. The sanity check
runs 50 further seeds per preset and reports EEG-only versus fused (alpha=0.1)
accuracy and sequences as they come out; nothing is tuned on it.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from run_pipeline import load_spelling_matrix  # noqa: E402
from scripts.demo import sim_core as S  # noqa: E402
from src.models.llm_predictor import LLMPredictor  # noqa: E402

OUT = ROOT / "prototype/demo_data"
PRESETS = [("I NEED WATER", "AAC phrase"), ("PLEASE HELP", "Request"), ("THANK YOU", "Courtesy"),
           ("CALL MY NURSE", "Request"), ("I AM IN PAIN", "AAC phrase"), ("TURN OFF THE LIGHT", "Request"),
           ("GOOD MORNING", "Greeting"), ("YES", "Answer")]
SANITY_SEEDS = range(1, 51)


WC_EXTRA = [("PLEASE CALL MY DAUGHTER", "Longer request"), ("I WOULD LIKE SOME WATER", "Longer request")]
WC_METRICS = ("selections", "char_accuracy", "sequences", "recording_ms", "chars_per_min", "itr_bits_per_min",
              "keystroke_savings")


def word_completion(n_seeds):
    """W1-W3: vocabulary, sim_wc_*.json (seed 0) and the n-seed sanity check. Letter sims untouched."""
    from scripts.demo import word_suggest as W
    presets = PRESETS + WC_EXTRA
    extra = [w for msg, _ in presets for w in msg.split()] + \
        [w for p in S.QUICK_PHRASES["shown"] for w in p["text"].split()] + \
        [w for t in S.QUICK_PHRASES["available"] for w in t.split()]
    vocab = W.write_vocab(extra)
    print(f"word vocabulary: {vocab['count']} words, sha256 {vocab['sha256']}")
    meta = json.loads((OUT / "manifest.json").read_text())["simulation_sampler"]
    meta = {k: meta[k] for k in ("field", "label_cache", "n_nontarget", "n_target", "scores_file", "scores_sha256")}
    pools = S.load_pools()
    spelling, _, _ = load_spelling_matrix("data/processed/grid_layout.json", study_name="StudyD")
    char_list = [str(c) for c in np.asarray(spelling).ravel()]
    llm = LLMPredictor(spelling, local_files_only=True)
    prior = lru_cache(maxsize=None)(llm.predict_next_char)
    sg = W.WordSuggester()
    entries = []
    for n, (msg, title) in enumerate(presets, 1):
        tracks, metrics = S.simulate_wc(msg, char_list, prior, sg.suggest, pools, seed=0)
        p = S.wc_payload(msg, tracks, metrics, 0, title, meta, vocab["sha256"])
        (OUT / f"sim_wc_{n}.json").write_text(S.dumps(p))
        entries.append({"file": f"sim_wc_{n}.json", "message": msg, "title": title,
                        "metrics": {a: {k: m[k] for k in WC_METRICS + ("final_text",)} for a, m in metrics.items()}})
        print(f"sim_wc_{n} {msg!r}: " + " | ".join(
            f"{a}: {m['selections']} sel, acc {m['char_accuracy']}, {m['recording_ms'] / 1000:.1f} s, "
            f"KS {m['keystroke_savings']:.2f}" for a, m in metrics.items()), flush=True)

    seeds = range(1, n_seeds + 1)
    res = {}
    for msg, _ in presets:
        runs = {a: [] for a in S.WC_ARMS}
        for seed in seeds:
            _, metrics = S.simulate_wc(msg, char_list, prior, sg.suggest, pools, seed=seed)
            for a in runs:
                runs[a].append(metrics[a])
        r = {a: {k: {"mean": round(float(np.mean([m[k] for m in v])), 4),
                     "min": float(min(m[k] for m in v)), "max": float(max(m[k] for m in v))} for k in WC_METRICS}
             for a, v in runs.items()}
        r["arm3_vs_arm2"] = {
            "seeds_slower": int(sum(c["recording_ms"] > b["recording_ms"] for b, c in zip(runs["lm"], runs["lm_wc"]))),
            "seeds_less_accurate": int(sum(c["char_accuracy"] < b["char_accuracy"]
                                           for b, c in zip(runs["lm"], runs["lm_wc"]))),
            "seeds": len(seeds)}
        res[msg] = r
        print(f"sanity {msg!r}: " + " | ".join(
            f"{a}: acc {r[a]['char_accuracy']['mean']:.2f} [{r[a]['char_accuracy']['min']:.1f}, "
            f"{r[a]['char_accuracy']['max']:.1f}], time {r[a]['recording_ms']['mean'] / 1000:.1f} s, "
            f"sel {r[a]['selections']['mean']:.2f}, KS {r[a]['keystroke_savings']['mean']:.3f}, "
            f"cpm {r[a]['chars_per_min']['mean']:.2f}, ITR {r[a]['itr_bits_per_min']['mean']:.2f}"
            for a in S.WC_ARMS) + f" | arm3 slower {r['arm3_vs_arm2']['seeds_slower']}/{len(seeds)}, "
            f"less accurate {r['arm3_vs_arm2']['seeds_less_accurate']}/{len(seeds)}", flush=True)
    pooled = {a: {k: round(float(np.mean([res[m][a][k]["mean"] for m, _ in presets])), 4) for k in WC_METRICS}
              for a in S.WC_ARMS}
    pooled["arm3_vs_arm2"] = {k: int(sum(res[m]["arm3_vs_arm2"][k] for m, _ in presets))
                              for k in ("seeds_slower", "seeds_less_accurate")}
    pooled["arm3_vs_arm2"]["runs"] = len(seeds) * len(presets)
    out = {"label": S.WC_LABEL, "seeds": [seeds.start, seeds.stop - 1], "arms": {a: {"alpha": v[0], "suggestions": v[1]}
           for a, v in S.WC_ARMS.items()}, "metric_definitions": S.WC_METRIC_DEFS, "user_policy": S.WC_USER_POLICY,
           "word_vocab_sha256": vocab["sha256"], "word_vocab_count": vocab["count"], "presets": res,
           "pooled_mean_of_preset_means": pooled, "note": "reported as computed; nothing tuned"}
    (OUT / "word_completion_sanity.json").write_text(S.dumps(out))
    print("pooled:", json.dumps(pooled, indent=1))
    man_path = OUT / "manifest.json"
    man = json.loads(man_path.read_text())
    man["word_completion_sims"] = entries
    man["word_completion_sanity"] = {"file": "word_completion_sanity.json", "seeds": out["seeds"]}
    man["word_completion_present"] = wc_present_choice(entries)
    man_path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


PRESENT_BUDGET_S = 210.0
PRESENT_FIXED_S = 100.0 + 24.5 + 30.375 + 4 * 2.6 + 3 * 3.8   # replay 1 @1x, replay 2 @4x, phrase @2x, titles, results


def wc_present_choice(entries):
    """Deterministic pick of the ?present=1 word-completion step (played at 2x, ends with the right column)."""
    rows = []
    for n, e in enumerate(entries, 1):
        d = json.loads((OUT / e["file"]).read_text())
        tr = d["tracks"]["lm_wc"]
        timeline = 0.5 + d["metrics"]["lm_wc"]["recording_ms"] / 1000 + len(tr) * 1.0
        rows.append((n, e["message"], timeline / 2, d["metrics"]["lm_wc"]["keystroke_savings"]))
    ok = [r for r in rows if PRESENT_FIXED_S + 2.6 + r[2] <= PRESENT_BUDGET_S]
    best = sorted(ok, key=lambda r: (-r[3], -len(r[1]), r[0]))[0]
    return {"index": best[0], "message": best[1], "step_seconds_at_2x": round(best[2], 2),
            "estimated_total_seconds": round(PRESENT_FIXED_S + 2.6 + best[2], 1),
            "rule": f"among word-completion presets whose suggestion-column playback at 2x keeps the whole "
                    f"presentation <= {PRESENT_BUDGET_S:.0f} s, the highest seed-0 keystroke savings, then the "
                    f"longer message, then the lower index"}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--word-completion", action="store_true", help="only build the word-completion simulations")
    ap.add_argument("--seeds", type=int, default=50)
    a = ap.parse_args()
    if a.word_completion:
        return word_completion(a.seeds)
    letter_sims()


def letter_sims():
    meta = S.build_pools()
    pools = S.load_pools()
    spelling, _, _ = load_spelling_matrix("data/processed/grid_layout.json", study_name="StudyD")
    char_list = [str(c) for c in np.asarray(spelling).ravel()]
    llm = LLMPredictor(spelling, local_files_only=True)

    @lru_cache(maxsize=None)
    def prior(ctx):
        return llm.predict_next_char(ctx)

    entries = []
    for n, (msg, title) in enumerate(PRESETS, 1):
        chars = S.simulate(msg, char_list, prior, pools, seed=0)
        p = S.payload(msg, chars, 0, title, meta)
        p["predictor"] = "current full-continuation predictor (src/models/llm_predictor.py)"
        (OUT / f"sim_{n}.json").write_text(S.dumps(p))
        entries.append({"file": f"sim_{n}.json", "message": msg, "title": title, "summary": p["summary"]})
        print(f"sim_{n} {msg!r}: {p['summary']}")

    sanity = {}
    for msg, _ in PRESETS:
        acc = {a: [] for a in ("eeg_only", "lm")}
        seq = {a: [] for a in ("eeg_only", "lm")}
        for seed in SANITY_SEEDS:
            sm = S.summary(S.simulate(msg, char_list, prior, pools, seed=seed,
                                      alphas={"eeg_only": 0.0, "lm": 0.1}, detail=False))
            for a in acc:
                acc[a].append(sm[a]["correct"] / sm["characters"])
                seq[a].append(sm[a]["sequences"] / sm["characters"])
        sanity[msg] = {a: {"accuracy_mean": round(100 * float(np.mean(acc[a])), 2),
                           "sequences_per_char_mean": round(float(np.mean(seq[a])), 3)} for a in acc}
        sanity[msg]["seeds_fused_better_tied_worse"] = [
            int(sum(x > y for x, y in zip(acc["lm"], acc["eeg_only"]))),
            int(sum(x == y for x, y in zip(acc["lm"], acc["eeg_only"]))),
            int(sum(x < y for x, y in zip(acc["lm"], acc["eeg_only"])))]
    allacc = {a: np.mean([sanity[m][a]["accuracy_mean"] for m, _ in PRESETS]) for a in ("eeg_only", "lm")}
    allseq = {a: np.mean([sanity[m][a]["sequences_per_char_mean"] for m, _ in PRESETS]) for a in ("eeg_only", "lm")}
    sanity["pooled_over_presets"] = {a: {"accuracy_mean": round(float(allacc[a]), 2),
                                         "sequences_per_char_mean": round(float(allseq[a]), 3)} for a in allacc}
    print("sanity (50 seeds per preset):")
    print(json.dumps(sanity, indent=1))

    # quick phrases (concept feature): phrase set + one precomputed phrase-row simulation per shown phrase
    (OUT / "quick_phrases.json").write_text(S.dumps({**S.QUICK_PHRASES, "label": S.PHRASE_LABEL,
        "plan_rule": "spell the shortest intended prefix that matches only one shown phrase, then select it "
                     "from the phrase row"}))
    phrase_entries, phrase_sanity = [], {}
    for n, ph in enumerate(S.QUICK_PHRASES["shown"], 1):
        plan = S.phrase_plan(ph["text"])
        chars = S.simulate_phrases(ph["text"], plan, char_list, prior, pools, seed=0)
        p = S.payload(ph["text"], chars, 0, f"Quick phrase {ph['icon']} {ph['text']}", meta)
        p.update({"phrase_row": True, "phrase_label": S.PHRASE_LABEL, "plan": [list(x) for x in plan],
                  "selections_letter_by_letter": len(ph["text"]), "selections_with_phrase": len(plan),
                  "predictor": "current full-continuation predictor (src/models/llm_predictor.py)",
                  "prior_note": "LM prior on the 72 keys scaled to 72/78; each phrase cell 1/78 (uniform)"})
        (OUT / f"phrase_{n}.json").write_text(S.dumps(p))
        phrase_entries.append({"file": f"phrase_{n}.json", "message": ph["text"], "icon": ph["icon"],
                               "selections_with_phrase": len(plan), "summary": p["summary"]})
        print(f"phrase_{n} {ph['text']!r} plan {len(plan)} selections: {p['summary']}")
        ok = {a: 0 for a in ("eeg_only", "lm")}
        for seed in SANITY_SEEDS:
            sm = S.summary(S.simulate_phrases(ph["text"], plan, char_list, prior, pools, seed=seed,
                                              alphas={"eeg_only": 0.0, "lm": 0.1}))
            for a in ok:
                ok[a] += sm[a]["correct"] == sm["characters"]
        phrase_sanity[ph["text"]] = {a: f"{v}/{len(SANITY_SEEDS)} seeds all selections correct" for a, v in ok.items()}
    print("phrase sanity:", json.dumps(phrase_sanity, indent=1))
    man_path = OUT / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man["simulations"] = entries
    man["quick_phrase_sims"] = phrase_entries
    man["quick_phrase_sanity"] = {"seeds": [SANITY_SEEDS.start, SANITY_SEEDS.stop - 1], "results": phrase_sanity}
    man["grid"] = {"rows": 9, "columns": 8, "keys": char_list,
                   "source": "data/processed/grid_layout.json (StudyD), row-major"}
    man["simulation_sampler"] = {**meta, "label": S.LABEL, "seed_rule": "sha256('seed|message|char|sequence')",
                                 "presets_seed": 0, "policy": S.POLICY}
    man["simulation_sanity"] = {"seeds": [SANITY_SEEDS.start, SANITY_SEEDS.stop - 1], "results": sanity,
                                "note": "reported as computed; sampler not tuned"}
    man_path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
