#!/usr/bin/env python3
"""Task H: Study D ablation, all five rungs re-scored against cued targets; Holm recomputed.

Tier: post_hoc_sensitivity. Extends the cued-target re-score of rungs 0/1
(scripts/posthoc/studyd_cue_worker_ablation.py, marker posthoc_studyd_cue_rescore.started)
to rungs 2, 3, 4, so the locked five-contrast Holm family (1v0, 2v1, 3v1, 4v1, 4v2)
can be computed under the cued-target reference.

Code path: identical to worker B. It runs only from the git worktree pinned at
e7b133c (the code of the locked ablation one-shot run), calls the unmodified
_evaluate_run (which computes all five rungs), and uses the same cue adapter
(_cue_call from worker B, with all rungs kept). Statistics: the locked
_statistics function itself (per-subject paired Wilcoxon, one default_rng(seed)
shared across the five comparisons in the locked order, 10,000 subject-bootstrap reps,
seed 0, Holm), taken from the ablation lock.

Gates (all must pass before status == completed):
  1. locked path, every rung 0-4, reproduces results/tables/ablation_ladder_clean_m0.json
     record for record (decision, correct, sequences_used, flashes_used, zero_coverage, target);
  2. _statistics on the reproduced locked records equals the locked statistics block;
  3. cue-path rungs 0/1 equal records_cue of posthoc_studyd_cue_rescore_partB_ablation.json.

Launch (main repo):  .venv/bin/python scripts/posthoc/h_ablation_cue_holm.py --launch {--dry-run RUN | --heldout}
The launcher copies scripts/posthoc into the worktree (hash-verified) and runs this
file there with POSTHOC_RESULTS_ROOT set. --heldout claims the run-once marker
results/tables/posthoc_h_ablation_cue.started first.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.posthoc.common import (RESULTS_ROOT, TIER, claim_run_once_marker, git_state,  # noqa: E402
                                    library_versions, sha256_file)

PINNED = "e7b133c987d266eb3790b4a4a956f09c586802e5"
WT = Path("/private/tmp/claude-501/-Users-shivank-Projects-P300-EEG-Speller-p300-llm-speller/"
          "bd9a6d26-0857-4827-b7b0-e0cd1ff4147e/scratchpad/wt_e7b133c")
OUT = RESULTS_ROOT / "results/tables/posthoc_h_ablation_cue_holm.json"
REF = RESULTS_ROOT / "results/tables/ablation_ladder_clean_m0.json"
PARTB = RESULTS_ROOT / "results/tables/posthoc_studyd_cue_rescore_partB_ablation.json"
FIELDS = ("decision", "correct", "sequences_used", "flashes_used", "zero_coverage", "target")
STAT_KEYS = ("comparison", "subjects", "n_subjects", "mean_accuracy_difference",
             "median_accuracy_difference", "subjects_better", "subjects_tied", "subjects_worse",
             "wilcoxon_p", "bootstrap_subject_ci_95", "holm_p")


def _log(m):
    print(f"[H] {m}", flush=True)


def launch(mode):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WT, text=True).strip()
    if head != PINNED:
        raise SystemExit(f"worktree at {head}, expected {PINNED}")
    dst = WT / "scripts/posthoc"
    dst.mkdir(exist_ok=True)
    for src in sorted((ROOT / "scripts/posthoc").glob("*.py")):
        shutil.copy2(src, dst / src.name)
        assert sha256_file(src) == sha256_file(dst / src.name), src.name
    if "--heldout" in mode:
        if OUT.exists():
            raise SystemExit(f"output exists: {OUT}")
        claim_run_once_marker("h_ablation_cue",
                              "Task H: Study D ablation rungs 0-4 vs cued targets; Holm over 5 contrasts")
    env = dict(os.environ, POSTHOC_RESULTS_ROOT=str(ROOT))
    subprocess.check_call([str(ROOT / ".venv/bin/python"), str(dst / Path(__file__).name), *mode],
                          cwd=WT, env=env)


def _key(r):
    return (r["run_id"], r["rung"], r["char_idx"])


def _diff(ref, got):
    bad = [k for k in set(ref) | set(got) if k not in ref or k not in got
           or any(ref[k].get(f) != got[k].get(f) for f in FIELDS)]
    return {"records_compared": len(got), "reference_records": len(ref), "mismatches": len(bad),
            "first": [list(k) for k in sorted(bad)[:5]], "passed": not bad and len(got) == len(ref)}


def _close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b


def work(a):
    import joblib
    import numpy as np
    import scripts.run_clean_m0_ablation_ladder as abl
    from run_pipeline import load_spelling_matrix
    from scripts.posthoc import studyd_cue as SC
    from scripts.posthoc.studyd_cue_worker_ablation import (LOCK, MANIFEST, RAW_DIR)
    import scripts.posthoc.studyd_cue_worker_ablation as WB
    from src.models.llm_predictor import LLMPredictor

    state = git_state()
    if state.get("code_git_hash") != PINNED:
        raise SystemExit(f"must run from the e7b133c worktree (got {state.get('code_git_hash')})")
    lock = json.loads(LOCK.read_text())
    if sha256_file(MANIFEST) != lock["parent_locks"]["manifest_sha256"]:
        raise SystemExit("manifest hash mismatch")
    marker = RESULTS_ROOT / "results/tables/posthoc_h_ablation_cue.started"
    if a.heldout and not marker.exists():
        raise SystemExit("held-out mode requires the run-once marker (use --launch)")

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

    # worker B's adapter keeps rungs 0/1 only; keep all five rungs here, same logic otherwise
    def cue_call(rid, path, keys):
        placeholder = [k if k is not None else char_list[0] for k in keys]
        drop = {i for i, k in enumerate(keys) if k is None}
        orig = abl._split_target_keys
        guard = {"n": 0}

        def split(text, cl):
            if isinstance(text, SC.CueText):
                return list(text.keys)
            r = orig(text, cl)
            if len(r) != len(placeholder):
                guard["n"] += 1
                return [None] * len(placeholder)
            return r

        abl._split_target_keys = split
        try:
            recs = abl._evaluate_run(rid, path, SC.CueText(placeholder), lock, scorer, spelling, char_list, llm)
        finally:
            abl._split_target_keys = orig
        return [r for r in recs if r["char_idx"] not in drop], len(drop), guard["n"]

    locked, cue = [], []
    dropped = substituted = 0
    for i, rid in enumerate(ids, 1):
        locked.extend(abl._evaluate_run(rid, raw[rid], targets[rid], lock, scorer, spelling, char_list, llm))
        epochs, _, _ = abl.parse_bigp3bci_edf(str(raw[rid]), tmin=-0.1, tmax=0.8, l_freq=1.0, h_freq=12.0,
                                              baseline_correction=False, decim=1,
                                              sequences_per_selection=20, verbose=False)
        keys = SC.cue_keys(epochs, char_list)
        r2, nd, ns = cue_call(rid, raw[rid], keys)
        cue.extend(r2)
        dropped += nd
        substituted += ns
        _log(f"{i}/{len(ids)} {rid}")

    if a.dry_run:
        same = len(locked) == len(cue) and all(
            _key(x) == _key(y) and all(x[f] == y[f] for f in FIELDS) for x, y in zip(locked, cue))
        print("rungs:", sorted({r["rung"] for r in cue}), "records", len(locked), len(cue),
              "cue path == locked path (all rungs):", same, "dropped", dropped, "subst", substituted)
        return

    refj = json.loads(REF.read_text())
    gate1 = _diff({_key(r): r for r in refj["records"]}, {_key(r): r for r in locked})
    gate1["per_rung"] = {
        str(g): _diff({_key(r): r for r in refj["records"] if r["rung"] == g},
                      {_key(r): r for r in locked if r["rung"] == g}) for g in range(5)}
    st = lock["evaluation"]["stats"]
    rest = abl._statistics(locked, seed=st["seed"], n_boot=st["n_boot"])
    refc = {c["comparison"]: c for c in refj["statistics"]["comparisons"]}
    gate2 = {c["comparison"]: all(_close(c[k], refc[c["comparison"]][k]) for k in STAT_KEYS)
             for c in rest["comparisons"]}
    gate2 = {"per_comparison": gate2, "passed": len(gate2) == 5 and all(gate2.values())}
    partb = json.loads(PARTB.read_text())["records_cue"]
    gate3 = _diff({_key(r): r for r in partb}, {_key(r): r for r in cue if r["rung"] in (0, 1)})
    passed = gate1["passed"] and gate2["passed"] and gate3["passed"]
    _log(f"gate1 {gate1['passed']} gate2 {gate2['passed']} gate3 {gate3['passed']}")

    cue_stats = abl._statistics(cue, seed=st["seed"], n_boot=st["n_boot"])
    summ = {str(g): {s: abl._aggregate(cue, g, c) for s, c in
                     (("overall", None), ("RC/Train", "RC/Train"), ("Dyn/DynBigram", "Dyn/DynBigram"))}
            for g in range(5)}
    out = {"tier": TIER, "task": "H: Study D ablation rungs 0-4 vs cued targets; Holm over 5 planned contrasts",
           "status": "completed" if passed else "sanity_failed_do_not_trust",
           "run_once_marker": "results/tables/posthoc_h_ablation_cue.started", **state,
           "code": {"worktree_commit": PINNED, "evaluator": "scripts/run_clean_m0_ablation_ladder.py::_evaluate_run",
                    "statistics": "scripts/run_clean_m0_ablation_ladder.py::_statistics (unmodified)",
                    "cue_adapter": "same as scripts/posthoc/studyd_cue_worker_ablation.py::_cue_call, all rungs kept"},
           "cue_definition": "majority target row/column code among target-labelled flashes per character",
           "ablation_lock_sha256": sha256_file(LOCK), "manifest_sha256": sha256_file(MANIFEST),
           "scorer_sha256": sha256_file(ROOT / lock["classifier"]["scorer_path"]),
           "stats_settings": {"seed": st["seed"], "n_boot": st["n_boot"], "source": "ablation_lock.evaluation.stats"},
           "library_versions": library_versions(),
           "gate1_locked_path_reproduces_all_rungs": gate1,
           "gate2_locked_statistics_reproduced": gate2,
           "gate3_cue_rungs_0_1_equal_previous_partB": gate3,
           "cue_characters_without_cue_dropped": dropped,
           "parsed_length_guard_substitutions": substituted,
           "ablation_cue": {"summaries": summ, "statistics": cue_stats},
           "records_cue": cue}
    OUT.write_text(json.dumps(out, indent=2, default=str) + "\n")
    _log(f"wrote {OUT} status={out['status']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--launch", action="store_true")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run")
    g.add_argument("--heldout", action="store_true")
    a = p.parse_args()
    if a.launch:
        launch(["--dry-run", a.dry_run] if a.dry_run else ["--heldout"])
    else:
        work(a)


if __name__ == "__main__":
    main()
