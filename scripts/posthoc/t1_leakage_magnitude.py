#!/usr/bin/env python3
"""T1 (post hoc sensitivity): how much did the 19-run train/manifest overlap
inflate Study D held-out accuracy?

Arms (identical recipe, only the training pool differs):
  M0_clean : locked clean M0, 83 runs, T = 4.1869360663 (finalist_lock.json)
  M0_102   : same recipe on the 102-run historical pool (83 clean + 19 overlap),
             temperature refit on run-grouped OOF of those 102 runs.
Recipe as in the locked code path (scripts/evaluate_classifier_manifest.py ->
_fit_final_models / scripts/nested_sequence_calibration.py):
  final model  : _fit_m0_streaming on the whole pool, random_state 2000
  temperature  : GroupKFold(3) by run, M0 seeds 3000+fold, bounded scalar
                 minimisation of row/column sequence NLL on log T in [-4, 4]
Evaluation   : locked _evaluate_run (alpha=0.1, tau=0.80, min 2, max 10).

Stages
  --check-temperature  refit clean T from scratch, must equal the lock (no held-out)
  --dry-run RUN        full pipeline on one clean training run (no held-out)
  --allow-heldout-eval claims results/tables/posthoc_t1_leakage_magnitude.started,
                       then reads the evaluation vault and scores the 57 manifest runs.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from run_pipeline import load_spelling_matrix  # noqa: E402
from scripts.evaluate_classifier_manifest import _condition, _evaluate_run  # noqa: E402
from scripts.nested_sequence_calibration import _sequence_nll  # noqa: E402
from scripts.run_classical_cv import _fit_m0_streaming  # noqa: E402
from scripts.screen_shrinkage_lda import _decode_strings, _load_metadata  # noqa: E402
from scripts.posthoc.build_t1_contaminated_cache import DEFAULT_OUT as CACHE_102, run_lists  # noqa: E402
from scripts.posthoc.common import (  # noqa: E402
    RESULTS_ROOT, TIER, claim_run_once_marker, git_state, library_versions, sha256_file,
)
from src.models.llm_predictor import LLMPredictor  # noqa: E402
from src.preprocessing.build_session_sequence import yield_character_trials  # noqa: E402

LOCK = ROOT / "splits/finalist_lock.json"
MANIFEST = ROOT / "splits/heldout_manifest.json"
CLEAN_CACHE = ROOT / "data/cache/classifier_1_12_no_baseline.h5"
CONFIG = ROOT / "configs/classifier_optimization/preprocessing/baseline_off.json"
RAW_DIR = ROOT / "data/raw/bigP3BCI_dataset"
LOCKED_EVAL = RESULTS_ROOT / "results/tables/classifier_manifest_eval.json"
OUTPUT = RESULTS_ROOT / "results/tables/posthoc_t1_leakage_magnitude.json"
FINAL_SEED = 2000
LOCKED_EVAL_COMMIT = "e16ed2236e41480a7eb494a233d7a1e18c94ef16"
# Attempt 1 (marker posthoc_t1_leakage_magnitude.started) aborted; approved re-run uses r2.
MARKER_NAME = "t1_leakage_magnitude_r2"
ABORTED_ATTEMPT = {
    "marker": "results/tables/posthoc_t1_leakage_magnitude.started",
    "what_happened": (
        "Attempt 1 ran with the HEAD evaluator (220fe1d). It loaded the evaluation vault, "
        "scored 5 of 57 manifest runs in memory and crashed on run 6 (D_02_SE001_Dyn_Test01) "
        "with TypeError in _evaluate_run on a zero-coverage character. No accuracy was "
        "computed, printed or written; nothing was tuned or changed in response to labels."),
    "root_cause": (
        "The locked one-shot result (78.40/72.49) was produced at commit e16ed22. Commit "
        "88d19ec later refactored _evaluate_run onto SequentialDecoder, whose result() "
        "returns None for characters with zero valid sequences (crash); the e16ed22 code "
        "records argmax of the empty posterior. llm_predictor.py also changed after e16ed22. "
        "The HEAD evaluator therefore cannot reproduce the locked numbers."),
    "remedy": (
        "Re-run (approved by the author) under marker posthoc_t1_leakage_magnitude_r2.started "
        "with the evaluator, parser, fusion and LM code taken unmodified from a git worktree "
        "pinned at e16ed22; finalist lock and manifest are byte-identical at both commits. "
        "Model fit / temperature code is identical between e16ed22 and HEAD."),
    "debug_access": (
        "While diagnosing, decision fields (not targets) of zero-coverage records in the "
        "existing classifier_manifest_eval.json were inspected."),
}
HARMONIZE_EXCLUDE = {
    "D_02_SE001_Dyn_Test01", "D_07_SE001_Dyn_Test02", "D_11_SE001_DynBigram_Test05",
    "D_12_SE001_Dyn_Test03", "D_17_SE001_DynBigram_Test01",
}


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_arm(cache_path, cfg):
    """Final M0 + run-grouped OOF temperature, exactly the locked recipe."""
    with h5py.File(cache_path, "r") as h5:
        meta = _load_metadata(h5)
        meta["run_id"] = _decode_strings(meta["run_id"])
        y, runs = meta["y"], meta["run_id"]
        channels = str(h5.attrs["channels"]).split(",")
        sfreq, tmin = float(h5.attrs["sfreq"]), float(h5.attrs["tmin"])
        pool = np.arange(len(y))
        raw_oof = np.full(len(y), np.nan)
        folds = GroupKFold(n_splits=3)
        for fold, (tr, te) in enumerate(folds.split(pool, y, groups=runs), start=1):
            _, _, scores, kept, _ = _fit_m0_streaming(
                h5["X"], tr, te, y, cfg, channels, sfreq, tmin, 3000 + fold)
            raw_oof[kept] = scores
            _log(f"{cache_path.name}: OOF fold {fold}/3 done")
        v = np.isfinite(raw_oof) & (meta["char_idx"] >= 0) & (meta["seq_idx"] >= 0)
        m = (runs[v], meta["char_idx"][v], meta["seq_idx"][v], meta["stim_code"][v])
        opt = minimize_scalar(_sequence_nll, bounds=(-4.0, 4.0), method="bounded",
                              args=(raw_oof[v], y[v], m))
        temperature = float(np.exp(opt.x))
        clf, scaler, _, _, n_train = _fit_m0_streaming(
            h5["X"], pool, pool[:1], y, cfg, channels, sfreq, tmin, FINAL_SEED)
        _log(f"{cache_path.name}: T={temperature:.10f}, final fit on {n_train} epochs")
    info = {"cache": str(cache_path.relative_to(ROOT)), "runs": int(len(set(runs))),
            "training_epochs": int(n_train), "temperature": temperature,
            "oof_sequence_nll_at_T": float(opt.fun), "final_random_state": FINAL_SEED,
            "oof_seeds": [3001, 3002, 3003]}
    return {"classifier": clf, "scaler": scaler, "temperature": temperature}, \
        channels, sfreq, tmin, info


def evaluate(arm_models, ids, targets_by_run, lock, cfg, channels, sfreq, tmin):
    spelling, _, _ = load_spelling_matrix("data/processed/grid_layout.json", study_name="StudyD")
    char_list = list(np.asarray(spelling).ravel())
    llm = LLMPredictor(spelling, local_files_only=True)
    edf = {p.stem: p for p in RAW_DIR.rglob("*.edf") if not p.name.startswith("._")}
    records = []
    for i, run_id in enumerate(ids, start=1):
        for arm, model in arm_models.items():
            # _evaluate_run dispatches features and policy by the key "M0".
            recs, _ = _evaluate_run(run_id, edf[run_id], _condition(run_id), lock,
                                    {"M0": model}, channels, cfg, sfreq, tmin,
                                    spelling, char_list, llm, "".join(targets_by_run[run_id]))
            for r in recs:
                r["model"] = arm
            records.extend(recs)
        _log(f"evaluated {i}/{len(ids)} {run_id}")
    return records


def _usable(records, arm, run_filter):
    return [r for r in records if r["model"] == arm and not r.get("zero_coverage")
            and run_filter(r["run_id"])]


def summarize(records, arm, run_filter):
    rows = _usable(records, arm, run_filter)
    if not rows:
        return {"characters": 0}
    per_subject = {}
    for s in sorted({r["subject"] for r in rows}):
        sr = [r for r in rows if r["subject"] == s]
        per_subject[s] = {"characters": len(sr),
                          "fused_accuracy": float(np.mean([r["correct_fused"] for r in sr])),
                          "eeg_accuracy": float(np.mean([r["correct_eeg"] for r in sr]))}
    return {"characters": len(rows), "runs": len({r["run_id"] for r in rows}),
            "subjects": len(per_subject),
            "fused_accuracy": float(np.mean([r["correct_fused"] for r in rows])),
            "eeg_accuracy": float(np.mean([r["correct_eeg"] for r in rows])),
            "mean_sequences_fused": float(np.mean([r["sequences_used"] for r in rows])),
            "mean_sequences_eeg": float(np.mean([r["eeg_sequences_used"] for r in rows])),
            "per_subject": per_subject}


def paired(base, cand, key, n_boot=20000, seed=42):
    subjects = sorted(set(base["per_subject"]) & set(cand["per_subject"]))
    d = np.array([cand["per_subject"][s][key] - base["per_subject"][s][key] for s in subjects])
    try:
        stat, p = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        stat, p = float(stat), float(p)
    except ValueError:  # all-zero differences
        stat, p = None, 1.0
    rng = np.random.default_rng(seed)  # fresh generator per comparison
    boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return {"metric": key, "subjects": len(subjects), "subject_ids": subjects,
            "mean_paired_subject_delta": float(d.mean()),
            "pooled_character_delta": cand[key] - base[key],
            "subjects_improved": int((d > 0).sum()), "subjects_tied": int((d == 0).sum()),
            "subjects_declined": int((d < 0).sum()),
            "wilcoxon_statistic": stat, "p_two_sided": p,
            "bootstrap_95_ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "bootstrap": {"reps": n_boot, "seed": seed, "unit": "subject"}}


def sanity_against_locked(records):
    locked = json.loads(LOCKED_EVAL.read_text())
    ref = {(r["run_id"], r["char_idx"]): r for r in locked["records"] if r["model"] == "M0"}
    mine = {(r["run_id"], r["char_idx"]): r for r in records if r["model"] == "M0_clean"}
    mism = [k for k, r in mine.items() if k not in ref or any(
        r.get(f) != ref[k].get(f) for f in ("decision_eeg", "decision_fused", "sequences_used",
                                             "eeg_sequences_used", "zero_coverage"))]
    s = summarize(records, "M0_clean", lambda _: True)
    ok = (len(mine) == len(ref) and not mism and s["characters"] == 338
          and round(s["fused_accuracy"] * 100, 2) == 78.40
          and round(s["eeg_accuracy"] * 100, 2) == 72.49)
    return {"passed": bool(ok), "characters": s["characters"],
            "fused_accuracy": s["fused_accuracy"], "eeg_accuracy": s["eeg_accuracy"],
            "expected": {"fused": 0.7840, "eeg": 0.7249, "characters": 338},
            "records_compared": len(mine), "record_mismatches": len(mism),
            "first_mismatches": [list(k) for k in mism[:10]]}


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-temperature", action="store_true")
    g.add_argument("--dry-run")
    g.add_argument("--allow-heldout-eval", action="store_true")
    a = p.parse_args()

    lock = json.loads(LOCK.read_text())
    if sha256_file(MANIFEST) != lock["manifest_sha256"]:
        raise SystemExit("manifest SHA-256 differs from finalist lock")
    if lock["stopping_policy"]["M0"]["tau"] != 0.8 or lock["fusion"]["alpha"] != 0.1:
        raise SystemExit("unexpected locked evaluator settings")
    cfg = json.loads(CONFIG.read_text())
    clean_runs, overlap = run_lists()

    clean, channels, sfreq, tmin, clean_info = fit_arm(CLEAN_CACHE, cfg)
    locked_T = float(lock["models"]["M0"]["sequence_temperature"])
    if abs(clean["temperature"] - locked_T) > 1e-6:
        raise SystemExit(f"clean T refit {clean['temperature']} != locked {locked_T}")
    _log(f"clean temperature reproduced: {clean['temperature']:.10f}")
    clean["temperature"] = locked_T  # use the locked value verbatim
    if a.check_temperature:
        return

    contaminated, ch2, sf2, tm2, cont_info = fit_arm(CACHE_102, cfg)
    assert (ch2, sf2, tm2) == (channels, sfreq, tmin)
    arms = {"M0_clean": clean, "M0_102": contaminated}

    if a.dry_run:
        if a.dry_run not in clean_runs:
            raise SystemExit("dry run accepts a clean training run only")
        import joblib
        try:
            exported = joblib.load(ROOT / "data/processed/clean_m0_epoch_scorer.pkl")
        except AttributeError:  # scorer class postdates e16ed22; parity was verified at HEAD
            exported = None
            print("coef parity: skipped (exported scorer class unavailable at this commit)")
        for attr in (vars(exported) if exported is not None else []):
            obj = getattr(exported, attr)
            if hasattr(obj, "coef_"):
                print("coef parity vs exported locked M0:",
                      np.array_equal(obj.coef_, clean["classifier"].coef_),
                      float(np.abs(obj.coef_ - clean["classifier"].coef_).max()))
        trials = yield_character_trials("data/processed/ground_truth_registry.json", None,
                                        study="StudyD", include_heldout=False)
        tb = defaultdict(list)
        for t in trials:
            tb[t["session_id"]].append(t["target_char"])
        recs = evaluate(arms, [a.dry_run], tb, lock, cfg, channels, sfreq, tmin)
        for arm in arms:
            print(arm, {k: v for k, v in summarize(recs, arm, lambda _: True).items()
                        if k != "per_subject"})
        return

    manifest = json.loads(MANIFEST.read_text())
    ids = [rid for runs in manifest.values() for rid in runs]
    assert len(ids) == 57 == len(set(ids)) and set(overlap) <= set(ids)
    state = git_state()
    if state.get("code_git_hash") != LOCKED_EVAL_COMMIT:
        raise SystemExit(f"held-out run must use evaluator code at {LOCKED_EVAL_COMMIT}; "
                         f"got {state.get('code_git_hash')}")
    claim_run_once_marker(MARKER_NAME, "T1 manifest evaluation r2: M0_clean + M0_102, "
                                       "evaluator code pinned at e16ed22")
    trials = yield_character_trials("data/processed/ground_truth_registry.json", None,
                                    study="StudyD", include_heldout=True)
    tb = defaultdict(list)
    for t in trials:
        tb[t["session_id"]].append(t["target_char"])
    records = evaluate(arms, ids, tb, lock, cfg, channels, sfreq, tmin)
    sanity = sanity_against_locked(records)
    _log(f"sanity: {sanity}")

    ov = set(overlap)
    subsets = {
        "all_manifest_runs": lambda r: True,
        "overlap_19_rc_train_runs": lambda r: r in ov,
        "non_overlap_38_runs": lambda r: r not in ov,
        "harmonized_312_characters": lambda r: r not in HARMONIZE_EXCLUDE,
    }
    results = {}
    for name, f in subsets.items():
        base, cand = summarize(records, "M0_clean", f), summarize(records, "M0_102", f)
        results[name] = {"M0_clean": base, "M0_102": cand,
                         "M0_102_minus_M0_clean": {k: paired(base, cand, k)
                                                   for k in ("fused_accuracy", "eeg_accuracy")}}
    out = {
        "tier": TIER, "task": "T1 leakage magnitude (Study D)",
        "status": "completed" if sanity["passed"] else "sanity_failed_do_not_trust",
        "sanity_check_clean_m0": sanity,
        **git_state(),
        "run_once_marker": f"results/tables/posthoc_{MARKER_NAME}.started",
        "aborted_attempt_1": ABORTED_ATTEMPT,
        "locks": {"finalist_lock": {"path": str(LOCK.relative_to(ROOT)), "sha256": sha256_file(LOCK)}},
        "manifest_sha256": sha256_file(MANIFEST),
        "training_caches": {
            "M0_clean": {**clean_info, "temperature_used": locked_T,
                         "sha256": sha256_file(CLEAN_CACHE)},
            "M0_102": {**cont_info, "sha256": sha256_file(CACHE_102)},
        },
        "overlap_runs": overlap,
        "harmonized_exclusions": sorted(HARMONIZE_EXCLUDE),
        "evaluator": {"script": "scripts/evaluate_classifier_manifest.py::_evaluate_run, unmodified, "
                                f"from a worktree pinned at {LOCKED_EVAL_COMMIT}",
                      "alpha": lock["fusion"]["alpha"], **{k: lock["stopping_policy"]["M0"][k]
                      for k in ("tau", "min_sequences", "max_sequences")},
                      "lm": "local DistilGPT2 via LLMPredictor, teacher-forced context"},
        "seeds": {"final_fit": FINAL_SEED, "oof": [3001, 3002, 3003], "bootstrap": 42},
        "deviation_from_brief": "Brief lists random_state 42; the locked clean M0 that produced "
                                "78.40/72.49 used random_state 2000 (_fit_final_models default). "
                                "2000 used for both arms so only the training pool differs (approved).",
        "library_versions": library_versions(),
        "results": results, "records": records,
    }
    OUTPUT.write_text(json.dumps(out, indent=2) + "\n")
    _log(f"wrote {OUTPUT} status={out['status']}")


if __name__ == "__main__":
    main()
