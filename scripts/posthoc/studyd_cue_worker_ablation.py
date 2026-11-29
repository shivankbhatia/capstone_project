#!/usr/bin/env python3
"""Study D cued-target re-scoring, worker B: ablation rungs 0 (EEG-only) and 1 (fixed LM).

Runs ONLY from the git worktree pinned at e7b133c (code of the locked ablation
one-shot run), launched by scripts/posthoc/studyd_cue_rescore.py, which owns the
run-once marker. Per manifest run:
  locked path : unmodified _evaluate_run on the vault string -> rungs 0/1 must
                reproduce results/tables/ablation_ladder_clean_m0.json record for record
  cue path    : the same unmodified _evaluate_run, with _split_target_keys
                temporarily replaced so the cued key list is used verbatim
The function computes all five rungs internally; only rungs 0 and 1 are kept.
Statistic for 1v0 exactly as the locked _statistics (first comparison in its loop,
default_rng(0), 10,000 subject-bootstrap reps, two-sided Wilcoxon). The Holm family
of the original (1v0, 2v1, 3v1, 4v1, 4v2) is not re-scored, so the corrected p is
reported as a Bonferroni-5 upper bound on the Holm-adjusted value.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import scripts.run_clean_m0_ablation_ladder as abl  # noqa: E402
from run_pipeline import load_spelling_matrix  # noqa: E402
from scripts.posthoc import studyd_cue as SC  # noqa: E402
from scripts.posthoc.common import RESULTS_ROOT, TIER, git_state, sha256_file  # noqa: E402
from src.models.llm_predictor import LLMPredictor  # noqa: E402

PINNED = "e7b133c987d266eb3790b4a4a956f09c586802e5"
LOCK = ROOT / "splits/ablation_lock.json"
MANIFEST = ROOT / "splits/heldout_manifest.json"
RAW_DIR = ROOT / "data/raw/bigP3BCI_dataset/bigP3BCI-data-backup/StudyD"
REF = RESULTS_ROOT / "results/tables/ablation_ladder_clean_m0.json"
PART = RESULTS_ROOT / "results/tables/posthoc_studyd_cue_rescore_partB_ablation.json"
FIELDS = ("decision", "correct", "sequences_used", "flashes_used", "zero_coverage", "target")


def _log(m):
    print(f"[worker B] {m}", flush=True)


def _cue_call(rid, path, keys, lock, scorer, spelling, char_list, llm):
    placeholder = [k if k is not None else char_list[0] for k in keys]
    drop = {i for i, k in enumerate(keys) if k is None}
    orig = abl._split_target_keys
    guard = {"parsed_length_substituted": 0}

    def split(text, cl):
        if isinstance(text, SC.CueText):
            return list(text.keys)
        r = orig(text, cl)
        if len(r) != len(placeholder):  # parsed list feeds only a length guard
            guard["parsed_length_substituted"] += 1
            return [None] * len(placeholder)
        return r

    abl._split_target_keys = split
    try:
        recs = abl._evaluate_run(rid, path, SC.CueText(placeholder), lock, scorer, spelling, char_list, llm)
    finally:
        abl._split_target_keys = orig
    recs = [r for r in recs if r["rung"] in (0, 1) and r["char_idx"] not in drop]
    return recs, len(drop), guard["parsed_length_substituted"]


def stat_1v0(records, seed, n_boot):
    s1 = abl._aggregate(records, 1)["per_subject"]
    s0 = abl._aggregate(records, 0)["per_subject"]
    subjects = sorted(set(s1) & set(s0))
    d = np.asarray([s1[s]["accuracy"] - s0[s]["accuracy"] for s in subjects], dtype=float)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    rng = np.random.default_rng(seed)  # 1v0 is the first draw in the locked _statistics loop
    samples = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return {"comparison": "1v0", "n_subjects": len(subjects), "subjects": subjects,
            "mean_accuracy_difference": float(d.mean()), "median_accuracy_difference": float(np.median(d)),
            "subjects_better": int((d > 0).sum()), "subjects_tied": int((d == 0).sum()),
            "subjects_worse": int((d < 0).sum()), "wilcoxon_p": p,
            "holm_p_upper_bound_bonferroni5": min(1.0, 5 * p),
            "bootstrap_subject_ci_95": [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))],
            "bootstrap": {"unit": "subject", "n_boot": n_boot, "seed": seed}}


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run")
    g.add_argument("--heldout", action="store_true")
    a = p.parse_args()
    state = git_state()
    if state.get("code_git_hash") != PINNED:
        raise SystemExit(f"worker B must run from the e7b133c worktree (got {state.get('code_git_hash')})")
    lock = json.loads(LOCK.read_text())
    if sha256_file(MANIFEST) != lock["parent_locks"]["manifest_sha256"]:
        raise SystemExit("manifest hash mismatch")
    if a.heldout:
        marker = RESULTS_ROOT / "results/tables/posthoc_studyd_cue_rescore.started"
        token = os.environ.get("POSTHOC_RUN_TOKEN")
        if not marker.exists() or not token or json.loads(marker.read_text()).get("token") != token:
            raise SystemExit("held-out mode requires the orchestrator's run-once marker and token")
        if PART.exists():
            raise SystemExit(f"partial output exists: {PART}")

    spelling, _, _ = load_spelling_matrix("data/processed/grid_layout.json", study_name="StudyD")
    char_list = list(np.asarray(spelling).ravel())
    llm = LLMPredictor(spelling, local_files_only=True,
                       special_key_map_path=ROOT / lock["lm"]["special_key_map_path"])
    scorer = joblib.load(ROOT / lock["classifier"]["scorer_path"])
    raw = {pp.stem: pp for pp in RAW_DIR.rglob("*.edf") if not pp.name.startswith("._")}
    if a.dry_run:
        audit = json.loads((RESULTS_ROOT / "results/tables/classifier_protocol_audit.json").read_text())
        if a.dry_run not in audit["training_pool_run_ids"]:
            raise SystemExit("dry run accepts a clean training-pool run only")
        ids = [a.dry_run]
        targets = json.loads((ROOT / "data/processed/ground_truth_registry.json").read_text())
    else:
        manifest = json.loads(MANIFEST.read_text())
        ids = [r for v in manifest.values() for r in v]
        targets = json.loads((ROOT / "data/evaluation/ground_truth_vault.json").read_text())

    locked, cue, keys_by_run, agree = [], [], {}, Counter()
    dropped = substituted = 0
    for i, rid in enumerate(ids, 1):
        recs = abl._evaluate_run(rid, raw[rid], targets[rid], lock, scorer, spelling, char_list, llm)
        locked.extend(r for r in recs if r["rung"] in (0, 1))
        epochs, _, _ = abl.parse_bigp3bci_edf(str(raw[rid]), tmin=-0.1, tmax=0.8, l_freq=1.0, h_freq=12.0,
                                              baseline_correction=False, decim=1,
                                              sequences_per_selection=20, verbose=False)
        keys = SC.cue_keys(epochs, char_list)
        r2, nd, ns = _cue_call(rid, raw[rid], keys, lock, scorer, spelling, char_list, llm)
        cue.extend(r2)
        dropped += nd
        substituted += ns
        keys_by_run[rid] = keys
        lk = abl._split_target_keys(targets[rid], char_list)
        cond = abl._condition(rid)
        cond = "Dyn/DynBigram" if cond != "RC/Train" else cond
        if len(lk) == len(keys):
            agree[(cond, "equal")] += sum(x == y for x, y in zip(lk, keys))
            agree[(cond, "chars")] += len(keys)
        else:
            agree[(cond, "runs_length_mismatch")] += 1
        _log(f"{i}/{len(ids)} {rid}")

    if a.dry_run:
        rid = ids[0]
        print("cue keys == registry keys:", keys_by_run[rid] == abl._split_target_keys(targets[rid], char_list))
        same = all(x[f] == y[f] for x, y in zip(locked, cue) for f in FIELDS)
        print("cue path == locked path:", same, len(locked), len(cue), "dropped", dropped, "subst", substituted)
        return

    ref = {(r["run_id"], r["rung"], r["char_idx"]): r for r in json.loads(REF.read_text())["records"]
           if r["rung"] in (0, 1)}
    got = {(r["run_id"], r["rung"], r["char_idx"]): r for r in locked}
    bad = [k for k in set(ref) | set(got) if k not in ref or k not in got
           or any(ref[k].get(f) != got[k].get(f) for f in FIELDS)]
    sanity = {"records_compared": len(got), "reference_records": len(ref), "mismatches": len(bad),
              "first": [list(k) for k in sorted(bad)[:5]]}
    sanity["passed"] = not bad and len(got) == len(ref)
    _log(f"sanity {sanity}")
    st = lock["evaluation"]["stats"]
    summ = {str(r): {s: abl._aggregate(cue, r, c) for s, c in
                     (("overall", None), ("RC/Train", "RC/Train"), ("Dyn/DynBigram", "Dyn/DynBigram"))}
            for r in (0, 1)}
    agreement = {c: {"chars": agree[(c, "chars")], "locked_equals_cue": agree[(c, "equal")],
                     "fraction": agree[(c, "equal")] / max(agree[(c, "chars")], 1),
                     "runs_length_mismatch": agree[(c, "runs_length_mismatch")]}
                 for c in ("RC/Train", "Dyn/DynBigram")}
    out = {"tier": TIER, "worker": "B ablation rungs 0/1", **state,
           "status": "completed" if sanity["passed"] else "sanity_failed_do_not_trust",
           "sanity_locked_path_reproduces_original_rungs_0_1": sanity,
           "ablation_lock_sha256": sha256_file(LOCK), "manifest_sha256": sha256_file(MANIFEST),
           "scorer_sha256": sha256_file(ROOT / lock["classifier"]["scorer_path"]),
           "cue_characters_without_cue_dropped": dropped,
           "parsed_length_guard_substitutions": substituted,
           "locked_reference_vs_cue_agreement_tokenised_as_locked": agreement,
           "cue_keys_by_run": keys_by_run,
           "ablation_cue": {"summaries": summ,
                            "statistics_1v0": stat_1v0(cue, st["seed"], st["n_boot"])},
           "records_cue": cue}
    PART.write_text(json.dumps(out, indent=2, default=str) + "\n")
    _log(f"wrote {PART} status={out['status']}")


if __name__ == "__main__":
    main()
