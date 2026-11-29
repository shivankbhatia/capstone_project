#!/usr/bin/env python3
"""Precompute deterministic recorded-EEG replays for the Neural Type demo (task A).

Two modes (same pattern as scripts/posthoc/studyd_cue_rescore.py):

  launcher (default)  copies this file and scripts/posthoc/studyd_cue.py into the
                      git worktree pinned at e16ed22 (the evaluator commit that
                      reproduces classifier_manifest_eval.json), verifies the copies,
                      and runs the worker there.
  --worker            runs ONLY inside that worktree. For every manifest run it
                        1. calls the unmodified locked ``_evaluate_run`` with the cued
                           targets (studyd_cue.KeySeq, as in the cued re-scoring) and
                        2. builds a per-sequence trace with the same arithmetic
                           (row/column softmax of temperature-scaled M0 logits,
                           log-domain accumulation, tau=.80/min 2/max 10 stopping,
                           BayesianFusionEngine fixed prior applied once).
                      Parity gate: trace == locked path == cued post hoc records
                      (posterior_studyd_cue_rescore_partA_finalist_t1.json, model M0)
                      for EEG-only and alpha=0.1, all characters. Abort on mismatch.

No locked file, result table or marker is written. Outputs go to prototype/demo_data/.
The manifest characters re-read here were already scored and reported by the cued
post hoc re-scoring; this script reports no new statistic.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
PINNED = "e16ed2236e41480a7eb494a233d7a1e18c94ef16"
DEFAULT_WT = Path(os.environ.get(
    "DEMO_E16ED22_WORKTREE",
    "/private/tmp/claude-501/-Users-shivank-Projects-P300-EEG-Speller-p300-llm-speller/"
    "bd9a6d26-0857-4827-b7b0-e0cd1ff4147e/scratchpad/wt_e16ed22"))
MAIN = Path(os.environ.get("DEMO_MAIN_ROOT", ROOT))
OUT = MAIN / "prototype/demo_data"
CUE_REF = MAIN / "results/tables/posthoc_studyd_cue_rescore_partA_finalist_t1.json"
FINALIST_REF = MAIN / "results/tables/classifier_manifest_eval.json"
FIELDS = ("decision_eeg", "decision_fused", "correct_eeg", "correct_fused",
          "sequences_used", "eeg_sequences_used", "zero_coverage")
ALPHAS = {"eeg_only": 0.0, "lm": 0.1, "lm_085": 0.85}
TOPK = 5


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def git(root, *a):
    return subprocess.check_output(["git", *a], cwd=root, text=True).strip()


# --------------------------------------------------------------------- launcher
def launch(wt: Path):
    if not wt.exists():
        subprocess.check_call(["git", "worktree", "add", "--detach", str(wt), PINNED], cwd=ROOT)
    if git(wt, "rev-parse", "HEAD") != PINNED:
        raise SystemExit(f"worktree {wt} is not at {PINNED}")
    pairs = [(HERE, wt / "scripts/demo/build_demo_replays.py"),
             (ROOT / "scripts/posthoc/studyd_cue.py", wt / "scripts/posthoc/studyd_cue.py")]
    for src, dst in pairs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        (dst.parent / "__init__.py").touch()
        shutil.copy2(src, dst)
        if sha256(src) != sha256(dst):
            raise SystemExit(f"copy differs: {dst}")
    env = dict(os.environ, DEMO_MAIN_ROOT=str(ROOT), PYTHONHASHSEED="0")
    subprocess.check_call([str(ROOT / ".venv/bin/python"), "-m", "scripts.demo.build_demo_replays",
                           "--worker"], cwd=wt, env=env)
    subprocess.check_call([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/demo/build_paper_summary.py")])


# ----------------------------------------------------------------------- worker
def load_current_predictor_class():
    """The current full-continuation predictor from the main repo (read-only)."""
    path = MAIN / "src/models/llm_predictor.py"
    spec = importlib.util.spec_from_file_location("demo_current_llm_predictor", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LLMPredictor, sha256(path)


def topk(vec, char_list, k=TOPK):
    idx = sorted(range(len(vec)), key=lambda i: (-float(vec[i]), i))[:k]
    return [{"key": str(char_list[i]), "p": round(float(vec[i]), 4)} for i in idx]


def trace_run(np, softmax, epochs, keys, logits, char_list, engine_cls, priors, policy):
    """Per-character trace mirroring ecm._evaluate_run arithmetic for one model."""
    from scripts.posthoc import studyd_cue as SC
    md = epochs.metadata
    codes = md["stimulus_code"].to_numpy(dtype=np.int32)
    chars, seqs = SC.char_seq_indices(epochs)
    out = []
    for ci, key in enumerate(keys):
        rec = {"char_idx": ci, "target": key or ""}
        if not key or key not in char_list:
            rec["zero_coverage"] = True
            out.append(rec)
            continue
        tidx = char_list.index(key)
        sequences = sorted(set(int(s) for c, s in zip(chars, seqs) if int(c) == ci and int(s) > 0))
        seq_rows = []
        for s in sequences[:policy["max_sequences"]]:
            ix = np.flatnonzero((chars == ci) & (seqs == s))
            if not len(ix):
                continue
            rows, cols = np.zeros(9), np.zeros(8)
            flashes = []
            for j in ix:
                v, code = logits[j], int(codes[j])
                lit = ([str(k) for k in char_list[(code - 1) * 8:(code - 1) * 8 + 8]] if 1 <= code <= 9
                       else [str(char_list[r * 8 + code - 10]) for r in range(9)] if 10 <= code <= 17 else [])
                fin = bool(np.isfinite(v))
                flashes.append({"code": code, "keys": lit,
                                "p": round(float(1 / (1 + np.exp(-v))), 4) if fin else None})
                if not fin:
                    continue
                if 1 <= code <= 9:
                    rows[code - 1] += v
                elif 10 <= code <= 17:
                    cols[code - 10] += v
            p = np.outer(softmax(rows), softmax(cols)).ravel()
            seq_rows.append((np.log(np.clip(p, 1e-9, 1.0)), flashes))
        rec["sequences"] = [f for _, f in seq_rows]
        rec["zero_coverage"] = len(seq_rows) == 0
        arms = {}
        for arm, alpha in ALPHAS.items():
            prior = priors[ci] if arm != "eeg_only" else None
            engine = engine_cls(len(char_list), mode="fixed", base_alpha=alpha)
            state = engine.get_initial_log_bias(prior) if prior is not None else np.zeros(len(char_list))
            state = np.array(state, dtype=float)
            posts, stop, dec, conf = [], None, None, None
            for n, (lp, _) in enumerate(seq_rows, 1):
                state = state + lp
                post = softmax(state)
                posts.append(topk(post, char_list))
                if n >= policy["min_sequences"] and post.max() >= policy["tau"]:
                    stop, dec, conf = n, int(post.argmax()), float(post.max())
                    break
            hit = stop is not None
            if stop is None:
                stop = min(len(seq_rows), policy["max_sequences"])
                post = softmax(state)
                dec, conf = int(post.argmax()), float(post.max())
            arms[arm] = {"alpha": alpha, "posterior_top5": posts, "stop": int(stop),
                         "decision": str(char_list[dec]), "confidence": round(conf, 4),
                         "correct": dec == tidx, "threshold_reached": hit}
        rec["arms"] = arms
        out.append(rec)
    return out


def worker():
    import h5py  # noqa: F401
    import numpy as np
    from scipy.special import softmax
    if git(ROOT, "rev-parse", "HEAD") != PINNED:
        raise SystemExit("worker must run from the e16ed22 worktree")
    sys.path.insert(0, str(ROOT))
    import scripts.evaluate_classifier_manifest as ecm
    from run_pipeline import load_spelling_matrix
    from scripts.posthoc import studyd_cue as SC
    from src.models.fusion import BayesianFusionEngine
    from src.models.llm_predictor import LLMPredictor as LockedPredictor

    lock_path = MAIN / "splits/finalist_lock.json"
    manifest_path = MAIN / "splits/heldout_manifest.json"
    lock = json.loads(lock_path.read_text())
    if sha256(manifest_path) != lock["manifest_sha256"]:
        raise SystemExit("manifest hash mismatch")
    assert abs(lock["models"]["M0"]["sequence_temperature"] - 4.1869360663) < 1e-12
    pol = lock["stopping_policy"]["M0"]
    assert (pol["tau"], pol["min_sequences"], pol["max_sequences"]) == (0.8, 2, 10)
    assert float(lock["fusion"]["alpha"]) == 0.1

    clean_cache = ROOT / "data/cache/classifier_1_12_no_baseline.h5"
    config = ROOT / "configs/classifier_optimization/preprocessing/baseline_off.json"
    models, ch, cfg, sf, tm = ecm._fit_final_models(clean_cache, config, lock)
    m0 = {"M0": models["M0"]}
    print("[demo] M0 fitted", flush=True)
    spelling, _, _ = load_spelling_matrix("data/processed/grid_layout.json", study_name="StudyD")
    char_list = [str(c) for c in np.asarray(spelling).ravel()]
    locked_llm = LockedPredictor(spelling, local_files_only=True)
    Current, current_sha = load_current_predictor_class()
    current_llm = Current(spelling, local_files_only=True)
    edf = {pp.stem: pp for pp in (ROOT / "data/raw/bigP3BCI_dataset").rglob("*.edf")
           if not pp.name.startswith("._")}
    manifest = json.loads(manifest_path.read_text())
    ids = [r for v in manifest.values() for r in v]

    ref = {(r["run_id"], r["char_idx"]): r for r in json.loads(CUE_REF.read_text())["records_cue"]
           if r["model"] == "M0"}
    gate = {"locked_path_vs_reference": 0, "trace_locked_prior_vs_reference": 0,
            "trace_current_prior_vs_reference_alpha_0p1": 0, "records": 0, "examples": []}
    sessions = {}
    for i, rid in enumerate(ids, 1):
        cond = ecm._condition(rid)
        epochs, parsed, info = ecm.parse_bigp3bci_edf(
            edf[rid], tmin=-0.1, tmax=0.8, l_freq=1.0, h_freq=12.0, baseline_correction=False,
            decim=1, sequences_per_selection=20, verbose=False)
        keys = SC.cue_keys(epochs, char_list)
        # 1. unmodified locked evaluator on cued targets
        orig = ecm.parse_bigp3bci_edf
        ecm.parse_bigp3bci_edf = lambda *a, **k: (epochs, "x" * len(keys), info)
        try:
            recs, _ = ecm._evaluate_run(rid, edf[rid], cond, lock, m0, ch, cfg, sf, tm,
                                        spelling, char_list, locked_llm, SC.KeySeq(keys))
        finally:
            ecm.parse_bigp3bci_edf = orig
        # 2. trace with identical arithmetic
        ep = ecm._channel_order(epochs, ch)
        X = ep.get_data(copy=False).astype(np.float32, copy=False)
        logits = ecm._score_epochs(m0, X, ch, cfg, sf, tm)["M0"]
        ks = SC.KeySeq(keys)
        ctx = [ks[:c] for c in range(len(keys))]
        pri_locked = [locked_llm.predict_next_char(c) for c in ctx]
        pri_current = [current_llm.predict_next_char(c) for c in ctx]
        tr_locked = trace_run(np, softmax, ep, keys, logits, char_list, BayesianFusionEngine,
                              pri_locked, pol)
        tr_current = trace_run(np, softmax, ep, keys, logits, char_list, BayesianFusionEngine,
                               pri_current, pol)
        for r, tl, tc in zip(recs, tr_locked, tr_current):
            k = (rid, r["char_idx"])
            gate["records"] += 1
            rr = ref.get(k)
            if rr is None or any(rr.get(f) != r.get(f) for f in FIELDS):
                gate["locked_path_vs_reference"] += 1
                gate["examples"].append(["locked", *k])
            if r["zero_coverage"]:
                if not tl["zero_coverage"]:
                    gate["trace_locked_prior_vs_reference"] += 1
                continue
            e, f = tl["arms"]["eeg_only"], tl["arms"]["lm"]
            mine = {"decision_eeg": e["decision"], "decision_fused": f["decision"],
                    "correct_eeg": e["correct"], "correct_fused": f["correct"],
                    "eeg_sequences_used": e["stop"], "sequences_used": f["stop"], "zero_coverage": False}
            if rr is None or any(rr.get(fld) != v for fld, v in mine.items()):
                gate["trace_locked_prior_vs_reference"] += 1
                gate["examples"].append(["trace", *k, mine, {fld: rr.get(fld) for fld in mine} if rr else None])
            fc = tc["arms"]["lm"]
            if rr is None or (fc["decision"], fc["stop"]) != (rr["decision_fused"], rr["sequences_used"]):
                gate["trace_current_prior_vs_reference_alpha_0p1"] += 1
        for t, pl, pc in zip(tr_locked, pri_locked, pri_current):
            if not t["zero_coverage"]:
                t["prior_top5"] = topk(pl, char_list)
                t["prior_top5_current_predictor"] = topk(pc, char_list)
        sessions[rid] = {"run_id": rid, "subject": rid.split("_SE", 1)[0], "condition": cond,
                         "cue_keys": keys, "characters": tr_locked,
                         "current_predictor_lm_decisions": [
                             (t["arms"]["lm"]["decision"], t["arms"]["lm"]["stop"]) if not t["zero_coverage"]
                             else None for t in tr_current]}
        print(f"[demo] {i}/{len(ids)} {rid} gate so far "
              f"{gate['locked_path_vs_reference']}/{gate['trace_locked_prior_vs_reference']}/"
              f"{gate['trace_current_prior_vs_reference_alpha_0p1']}", flush=True)

    gate["reference_records"] = len(ref)
    gate["passed_locked_predictor"] = (gate["locked_path_vs_reference"] == 0 and
                                       gate["trace_locked_prior_vs_reference"] == 0 and
                                       gate["records"] == len(ref))
    gate["passed_current_predictor"] = gate["passed_locked_predictor"] and \
        gate["trace_current_prior_vs_reference_alpha_0p1"] == 0
    gate["examples"] = gate["examples"][:10]
    print("[demo] parity", json.dumps(gate), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not gate["passed_locked_predictor"]:
        (OUT / "parity_failed.json").write_text(json.dumps(gate, indent=1) + "\n")
        raise SystemExit("PARITY GATE FAILED - no demo data written")

    if os.environ.get("DEMO_SESSIONS_CACHE"):  # optional scratch copy of all 57 traces
        Path(os.environ["DEMO_SESSIONS_CACHE"]).write_text(json.dumps(sessions))
    curated, rule = curate(sessions)
    prov = {"code_git_hash": PINNED, "main_git_hash": git(MAIN, "rev-parse", "HEAD"),
            "finalist_lock_sha256": sha256(lock_path), "manifest_sha256": sha256(manifest_path),
            "clean_cache_sha256": sha256(clean_cache), "cue_reference_sha256": sha256(CUE_REF),
            "current_predictor_sha256": current_sha,
            "special_key_map_sha256": sha256(MAIN / "configs/llm/special_key_map.json"),
            "m0_temperature": lock["models"]["M0"]["sequence_temperature"],
            "m0_fit_seed": int(lock["models"]["M0"].get("fit_sample_seed", 2000)),
            "stopping": pol, "alphas": ALPHAS}
    for n, rid in enumerate(curated, 1):
        s = sessions[rid]
        payload = {"kind": "recorded_replay", "session_index": n, **s,
                   "summary": session_summary(s), "provenance": prov,
                   "label": "Recorded EEG replay (offline; Study D held-out run, cued targets)"}
        (OUT / f"replay_{n}.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    lib_dir = OUT / "library"
    lib_dir.mkdir(exist_ok=True)
    library = []
    for rid in sorted(r for r in sessions if eligible(sessions[r])):  # participant, then run
        s = sessions[rid]
        payload = {"kind": "recorded_replay", "session_index": None, **s,
                   "summary": session_summary(s), "provenance": prov,
                   "label": "Recorded EEG replay (offline; Study D held-out run, cued targets)"}
        (lib_dir / f"{rid}.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        sm = payload["summary"]
        library.append({"file": f"library/{rid}.json", "run_id": rid, "subject": s["subject"],
                        "condition": s["condition"], "word": "".join(s["cue_keys"]),
                        "summary": {"characters": sm["characters"], "eeg_only": sm["eeg_only"], "lm": sm["lm"]}})
    allsum = {rid: session_summary(s) for rid, s in sessions.items()}
    man_path = OUT / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man.update({"replays": [{"file": f"replay_{n}.json", "run_id": rid, "condition": sessions[rid]["condition"],
                             "role": role, "summary": allsum[rid]}
                            for n, (rid, role) in enumerate(zip(curated, rule["roles"]), 1)],
                "selection_rule": rule["text"], "selection_detail": {k: v for k, v in rule.items() if k != "text"}, "parity_gate": gate, "provenance": prov,
                "all_session_summaries": allsum, "library": library,
                "library_rule": "every eligible manifest run (every cued key a single character, every character "
                                "cued), no outcome filter; sorted by run_id (participant, then run)"})
    man_path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print("[demo] wrote", [f"replay_{n}.json" for n in range(1, len(curated) + 1)],
          f"+ {len(library)} library runs", flush=True)


def session_summary(s):
    chars = [c for c in s["characters"] if not c["zero_coverage"]]
    out = {"characters": len(chars), "zero_coverage": len(s["characters"]) - len(chars)}
    for arm in ALPHAS:
        out[arm] = {"correct": sum(c["arms"][arm]["correct"] for c in chars),
                    "sequences": sum(c["arms"][arm]["stop"] for c in chars)}
    return out


def eligible(s):
    return all(k is not None and len(k) == 1 for k in s["cue_keys"])


def curate(sessions):
    """Deterministic, representative selection; no visual judgement involved."""
    ref = json.loads(CUE_REF.read_text())["finalist_cue"]["summaries"]["M0"]["None"]
    target = 100 * (ref["fused_accuracy"] - ref["eeg_accuracy"])
    text = ("Eligible: every cued key is a single character and every character has a cue. "
            "gain = 100*(fused(alpha .1) correct - EEG-only correct)/characters. Sessions 1-3 need "
            f"gain >= 0 and are ranked by |gain - {target:.2f}| (the pooled cued Study D M0 gain from "
            "posthoc_studyd_cue_rescore_partA_finalist_t1.json, so the replays are typical rather than "
            "best cases), then sequences saved (EEG-only - fused) descending, then run_id. Session 1 = "
            "top RC/Train run; session 2 = top Dyn/DynBigram run; session 3 = top remaining run. "
            "Session 4 (last, optional) = the eligible run where fusion helps least "
            "(lowest gain, must be <= 0), ties by fewest sequences saved, then run_id.")
    elig = {}
    for rid, s in sessions.items():
        if not eligible(s):
            continue
        sm = session_summary(s)
        gain = 100 * (sm["lm"]["correct"] - sm["eeg_only"]["correct"]) / sm["characters"]
        elig[rid] = (gain, sm["eeg_only"]["sequences"] - sm["lm"]["sequences"])
    good = sorted((r for r in elig if elig[r][0] >= 0),
                  key=lambda r: (round(abs(elig[r][0] - target), 9), -elig[r][1], r))
    s1 = next(r for r in good if sessions[r]["condition"] == "RC/Train")
    s2 = next(r for r in good if sessions[r]["condition"] != "RC/Train")
    s3 = next(r for r in good if r not in (s1, s2))
    honest = sorted((r for r in elig if elig[r][0] <= 0 and r not in (s1, s2, s3)),
                    key=lambda r: (elig[r][0], elig[r][1], r))
    s4 = honest[0]
    return [s1, s2, s3, s4], {"text": text, "target_gain_points": target,
                              "roles": ["typical RC/Train", "typical Dyn", "typical (any condition)",
                                        "honest: fusion no help"],
                              "eligible_runs": len(elig)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worktree", default=str(DEFAULT_WT))
    a = p.parse_args()
    if a.worker:
        worker()
    else:
        launch(Path(a.worktree))


if __name__ == "__main__":
    main()
