#!/usr/bin/env python3
"""Study D cued-target re-scoring, worker A: finalist (M0 vs M3a) and T1 arms.

Runs ONLY from the git worktree pinned at e16ed22 (code of the locked finalist
one-shot run), launched by scripts/posthoc/studyd_cue_rescore.py, which owns the
run-once marker. For every manifest run:
  locked path : unmodified _evaluate_run on the vault target string -> must
                reproduce classifier_manifest_eval.json (M0, M3a) and
                posthoc_t1_leakage_magnitude.json (M0_102) record for record
  cue path    : the same unmodified _evaluate_run with cued targets supplied via
                studyd_cue.KeySeq (scoring target and teacher-forced context)
Statistics: the locked _paired_subject_statistics (finalist; 20,000 reps, seed 42)
and the T1 paired() (20,000 reps, seed 42).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import scripts.evaluate_classifier_manifest as ecm  # noqa: E402
from run_pipeline import load_spelling_matrix  # noqa: E402
from scripts.posthoc import studyd_cue as SC  # noqa: E402
from scripts.posthoc.common import RESULTS_ROOT, TIER, git_state, sha256_file  # noqa: E402
from scripts.posthoc.t1_leakage_magnitude import (  # noqa: E402
    HARMONIZE_EXCLUDE, paired, summarize,
)
from scripts.run_classical_cv import _fit_m0_streaming  # noqa: E402
from scripts.screen_shrinkage_lda import _decode_strings, _load_metadata  # noqa: E402
from src.models.llm_predictor import LLMPredictor  # noqa: E402
from src.preprocessing.build_session_sequence import yield_character_trials  # noqa: E402

PINNED = "e16ed2236e41480a7eb494a233d7a1e18c94ef16"
LOCK = ROOT / "splits/finalist_lock.json"
MANIFEST = ROOT / "splits/heldout_manifest.json"
CLEAN_CACHE = ROOT / "data/cache/classifier_1_12_no_baseline.h5"
CACHE_102 = ROOT / "data/cache/posthoc_t1_contaminated_102run_1_12_no_baseline.h5"
CONFIG = ROOT / "configs/classifier_optimization/preprocessing/baseline_off.json"
RAW_DIR = ROOT / "data/raw/bigP3BCI_dataset"
FINALIST_REF = RESULTS_ROOT / "results/tables/classifier_manifest_eval.json"
T1_REF = RESULTS_ROOT / "results/tables/posthoc_t1_leakage_magnitude.json"
PART = RESULTS_ROOT / "results/tables/posthoc_studyd_cue_rescore_partA_finalist_t1.json"
FIELDS = ("decision_eeg", "decision_fused", "correct_eeg", "correct_fused",
          "sequences_used", "eeg_sequences_used", "zero_coverage")


def _log(m):
    print(f"[worker A] {m}", flush=True)


def _parse(path):
    return ecm.parse_bigp3bci_edf(path, tmin=-0.1, tmax=0.8, l_freq=1.0, h_freq=12.0,
                                  baseline_correction=False, decim=1,
                                  sequences_per_selection=20, verbose=False)


def _evaluate_cue(run_id, path, cond, lock, models, ch, cfg, sf, tm, spelling, char_list, llm, cached):
    epochs, _, info = cached
    keys = SC.cue_keys(epochs, char_list)
    chars, _ = SC.char_seq_indices(epochs)
    assert len(keys) == int(chars.max()) + 1  # one cue key per metadata character
    orig = ecm.parse_bigp3bci_edf
    ecm.parse_bigp3bci_edf = lambda *a, **k: (epochs, "x" * len(keys), info)
    try:
        recs, _ = ecm._evaluate_run(run_id, path, cond, lock, models, ch, cfg, sf, tm,
                                    spelling, char_list, llm, SC.KeySeq(keys))
    finally:
        ecm.parse_bigp3bci_edf = orig
    return recs, keys


def _match(mine, ref_records, model_ref, arm):
    ref = {(r["run_id"], r["char_idx"]): r for r in ref_records if r["model"] == model_ref}
    got = {(r["run_id"], r["char_idx"]): r for r in mine if r["model"] == arm}
    bad = [k for k in set(ref) | set(got) if k not in ref or k not in got
           or any(ref[k].get(f) != got[k].get(f) for f in FIELDS)]
    return {"records_compared": len(got), "reference_records": len(ref),
            "mismatches": len(bad), "first": [list(k) for k in sorted(bad)[:5]]}


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run")
    g.add_argument("--heldout", action="store_true")
    a = p.parse_args()
    state = git_state()
    if state.get("code_git_hash") != PINNED:
        raise SystemExit(f"worker A must run from the e16ed22 worktree (got {state.get('code_git_hash')})")
    lock = json.loads(LOCK.read_text())
    if sha256_file(MANIFEST) != lock["manifest_sha256"]:
        raise SystemExit("manifest hash mismatch")
    if a.heldout:
        marker = RESULTS_ROOT / "results/tables/posthoc_studyd_cue_rescore.started"
        token = os.environ.get("POSTHOC_RUN_TOKEN")
        if not marker.exists() or not token or json.loads(marker.read_text()).get("token") != token:
            raise SystemExit("held-out mode requires the orchestrator's run-once marker and token")
        if PART.exists():
            raise SystemExit(f"partial output exists: {PART}")

    cfg = json.loads(CONFIG.read_text())
    models, ch, cfg, sf, tm = ecm._fit_final_models(CLEAN_CACHE, CONFIG, lock)
    finalist = {"M0": models["M0"], "M3a": models["M3a"]}
    t1 = json.loads(T1_REF.read_text())
    T102 = float(t1["training_caches"]["M0_102"]["temperature"])
    with h5py.File(CACHE_102, "r") as h5:
        meta = _load_metadata(h5)
        y = meta["y"]
        assert str(h5.attrs["channels"]).split(",") == ch
        clf, scaler, _, _, _ = _fit_m0_streaming(h5["X"], np.arange(len(y)), np.arange(1), y, cfg,
                                                 ch, sf, tm, 2000)
    m102 = {"M0": {"classifier": clf, "scaler": scaler, "temperature": T102}}
    _log("models fitted")
    spelling, _, _ = load_spelling_matrix("data/processed/grid_layout.json", study_name="StudyD")
    char_list = list(np.asarray(spelling).ravel())
    llm = LLMPredictor(spelling, local_files_only=True)
    edf = {pp.stem: pp for pp in RAW_DIR.rglob("*.edf") if not pp.name.startswith("._")}

    if a.dry_run:
        audit = json.loads((RESULTS_ROOT / "results/tables/classifier_protocol_audit.json").read_text())
        if a.dry_run not in audit["training_pool_run_ids"]:
            raise SystemExit("dry run accepts a clean training-pool run only")
        ids = [a.dry_run]
        trials = yield_character_trials("data/processed/ground_truth_registry.json", None,
                                        study="StudyD", include_heldout=False)
    else:
        manifest = json.loads(MANIFEST.read_text())
        ids = [r for v in manifest.values() for r in v]
        trials = yield_character_trials("data/processed/ground_truth_registry.json", None,
                                        study="StudyD", include_heldout=True)
    tb = defaultdict(list)
    for t in trials:
        tb[t["session_id"]].append(t["target_char"])

    locked, cue, cue_keys = [], [], {}
    for i, rid in enumerate(ids, 1):
        cond = ecm._condition(rid)
        text = "".join(tb[rid])
        for arm, mods in (("finalist", finalist), ("M0_102", m102)):
            recs, _ = ecm._evaluate_run(rid, edf[rid], cond, lock, mods, ch, cfg, sf, tm,
                                        spelling, char_list, llm, text)
            for r in recs:
                r["model"] = "M0_102" if arm == "M0_102" else r["model"]
            locked.extend(recs)
        cached = _parse(edf[rid])
        for arm, mods in (("finalist", finalist), ("M0_102", m102)):
            recs, keys = _evaluate_cue(rid, edf[rid], cond, lock, mods, ch, cfg, sf, tm,
                                       spelling, char_list, llm, cached)
            for r in recs:
                r["model"] = "M0_102" if arm == "M0_102" else r["model"]
            cue.extend(recs)
        cue_keys[rid] = keys
        _log(f"{i}/{len(ids)} {rid}")

    if a.dry_run:
        rid = ids[0]
        print("cue keys == registry keys:", cue_keys[rid] == list(tb[rid]), cue_keys[rid], list(tb[rid]))
        same = all(x[f] == y_[f] for x, y_ in zip(locked, cue) for f in FIELDS)
        print("cue path == locked path:", same, len(locked), len(cue))
        return

    sanity = {"M0": _match(locked, json.loads(FINALIST_REF.read_text())["records"], "M0", "M0"),
              "M3a": _match(locked, json.loads(FINALIST_REF.read_text())["records"], "M3a", "M3a"),
              "M0_102": _match(locked, t1["records"], "M0_102", "M0_102")}
    sanity["passed"] = all(v["mismatches"] == 0 and v["records_compared"] == v["reference_records"]
                           for v in sanity.values() if isinstance(v, dict))
    _log(f"sanity {sanity}")

    finalist_cue = [r for r in cue if r["model"] in ("M0", "M3a")]
    fin_summ = {m: {str(c): ecm._aggregate(finalist_cue, m, c) for c in (None, "RC/Train", "Dyn/DynBigram")}
                for m in ("M0", "M3a")}
    fin_stats = ecm._paired_subject_statistics(finalist_cue)
    t1_recs = [dict(r, model="M0_clean") for r in cue if r["model"] == "M0"] + \
              [r for r in cue if r["model"] == "M0_102"]
    ov = set(t1["overlap_runs"])
    subsets = {"all_manifest_runs": lambda r: True,
               "overlap_19_rc_train_runs": lambda r: r in ov,
               "non_overlap_38_runs": lambda r: r not in ov,
               "harmonized_312_characters_runs": lambda r: r not in HARMONIZE_EXCLUDE}
    t1_res = {}
    for name, f in subsets.items():
        b, c = summarize(t1_recs, "M0_clean", f), summarize(t1_recs, "M0_102", f)
        t1_res[name] = {"M0_clean": b, "M0_102": c,
                        "M0_102_minus_M0_clean": {k: paired(b, c, k) for k in ("fused_accuracy", "eeg_accuracy")}}
    out = {"tier": TIER, "worker": "A finalist + T1", **state,
           "status": "completed" if sanity["passed"] else "sanity_failed_do_not_trust",
           "sanity_locked_path_reproduces_originals": sanity,
           "finalist_lock_sha256": sha256_file(LOCK), "manifest_sha256": sha256_file(MANIFEST),
           "clean_cache_sha256": sha256_file(CLEAN_CACHE), "cache_102_sha256": sha256_file(CACHE_102),
           "M0_102_temperature": T102,
           "cue_keys_by_run": cue_keys,
           "finalist_cue": {"summaries": fin_summ, "statistics": fin_stats},
           "t1_cue": t1_res,
           "records_cue": cue}
    PART.write_text(json.dumps(out, indent=2, default=str) + "\n")
    _log(f"wrote {PART} status={out['status']}")


if __name__ == "__main__":
    main()
