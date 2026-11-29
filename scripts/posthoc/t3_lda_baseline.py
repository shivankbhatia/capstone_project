#!/usr/bin/env python3
"""T3 (post hoc sensitivity): classical shrinkage-LDA baseline on Study Q.

LDA(solver lsqr, shrinkage auto, priors [0.5, 0.5]: project convention for LDA arms)
on exactly the M0 training cache and features (1-12 Hz, baseline off, 0-0.8 s,
already-decimated cache, all 32 channels, no artifact rejection), fitted with the
streaming implementation in scripts/posthoc/streaming_lda.py (sklearn-equivalent,
checked by --verify-lda) because the full design matrix does not fit in memory.

Temperature: same scheme that reproduces the locked M0 T (1.692164566195408):
GroupKFold(3) over subject x session on SE001/SE002, OOF scores, then
nested_study_q_calibration_fusion._fit_temperature on all OOF rows.

Evaluation once on SE003 at as-recorded depth: EEG-only and fused (alpha 0.1,
teacher-forced). Both reference definitions as in T2a (locked / cue); fused
teacher-forced context follows the definition (locked: vault string; cue: cued keys).

Stages
  --verify-lda         streaming LDA vs sklearn on a training subsample (no held-out)
  --fit-temperature    LDA OOF temperature on SE001/SE002 only (no held-out)
  --dry-run RUN        one training-cache run
  --allow-heldout-eval claims results/tables/posthoc_t3_lda_baseline.started
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.posthoc import studyq_common as Q  # noqa: E402
from scripts.posthoc import streaming_lda as SL  # noqa: E402
from scripts.posthoc.common import (  # noqa: E402
    RESULTS_ROOT, TIER, claim_run_once_marker, git_state, library_versions, sha256_file,
)
from scripts.nested_study_q_calibration_fusion import _fit_temperature  # noqa: E402
from scripts.run_classical_cv import _load_transform_batch  # noqa: E402

OUTPUT = RESULTS_ROOT / "results/tables/posthoc_t3_lda_baseline.json"
TEMP_FILE = RESULTS_ROOT / "results/tables/posthoc_t3_lda_temperature.json"
MARKER_NAME = "t3_lda_baseline"
PRIORS = (0.5, 0.5)
GUESSES = ("eeg_guess", "fused_tf_locked_guess", "fused_tf_cue_guess")


def _transform_factory(channels, sfreq, tmin):
    cfg = Q.m0_cfg()
    return lambda X: _load_transform_batch(X, cfg, channels, sfreq, tmin)


def verify_lda():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    with h5py.File(Q.CACHE, "r") as h5:
        y = h5["y"][:].astype(np.uint8)
        ch = str(h5.attrs["channels"]).split(",")
        tf = _transform_factory(ch, float(h5.attrs["sfreq"]), float(h5.attrs["tmin"]))
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(y), 12000, replace=False))
        ev = np.sort(rng.choice(np.setdiff1d(np.arange(len(y)), idx), 4000, replace=False))
        m = SL.fit(h5["X"], idx, y, tf, PRIORS)
        F, _ = tf(h5["X"][idx]); Fe, _ = tf(h5["X"][ev])
    sk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=list(PRIORS)).fit(
        F.astype(np.float64), y[idx])
    a, b = SL.decision_function(m, Fe), sk.decision_function(Fe.astype(np.float64))
    rel = float(np.abs(a - b).max() / np.abs(b).max())
    print(f"features {F.shape[1]}; max |diff| {np.abs(a - b).max():.3e}; relative {rel:.3e}; "
          f"corr {np.corrcoef(a, b)[0, 1]:.12f}; shrinkage {m['shrinkage_per_class']}")
    if rel > 1e-6:
        raise SystemExit("streaming LDA does not match sklearn")
    return {"subsample_fit": 12000, "subsample_eval": 4000, "max_relative_diff": rel}


def fit_temperature():
    with h5py.File(Q.CACHE, "r") as h5:
        meta = Q.cache_meta(h5)
        ch = str(h5.attrs["channels"]).split(",")
        tf = _transform_factory(ch, float(h5.attrs["sfreq"]), float(h5.attrs["tmin"]))
        groups = np.char.add(np.char.add(meta["subject"], "_"), meta["session"])
        splitter = GroupKFold(n_splits=min(3, len(set(groups))))  # as run_study_q_classifier_cv
        oof = np.full(len(meta["y"]), np.nan)
        for fold, (tr, te) in enumerate(splitter.split(np.arange(len(oof)), meta["y"], groups=groups), 1):
            m = SL.fit(h5["X"], tr, meta["y"], tf, PRIORS)
            for s in range(0, len(te), 4096):
                b = te[s:s + 4096]
                F, keep = tf(h5["X"][b])
                oof[b[keep]] = SL.decision_function(m, F[keep])
            Q.log(f"LDA OOF fold {fold}/3")
    rows = np.flatnonzero(np.isfinite(oof))
    T, nll = _fit_temperature(oof, meta, rows)
    from sklearn.metrics import roc_auc_score
    out = {"tier": TIER, "model": "shrinkage LDA (lsqr, auto, priors 0.5/0.5), streaming",
           "temperature": T, "oof_sequence_nll": nll, "oof_epoch_auc": float(roc_auc_score(meta["y"][rows], oof[rows])),
           "scheme": "GroupKFold(3) by subject_session on SE001/SE002 (same splitter as locked M0 CV)",
           "heldout_access": False, **git_state(), "training_cache_sha256": sha256_file(Q.CACHE)}
    TEMP_FILE.write_text(json.dumps(out, indent=2) + "\n")
    Q.log(f"LDA T={T:.6f} OOF AUC={out['oof_epoch_auc']:.4f} -> {TEMP_FILE}")
    return out


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify-lda", action="store_true")
    g.add_argument("--fit-temperature", action="store_true")
    g.add_argument("--dry-run")
    g.add_argument("--allow-heldout-eval", action="store_true")
    a = p.parse_args()
    lock = Q.load_lock()
    if a.verify_lda:
        verify_lda()
        return
    if a.fit_temperature:
        fit_temperature()
        return
    temp = json.loads(TEMP_FILE.read_text())
    T_lda, T_m0 = float(temp["temperature"]), float(lock["calibration"]["temperature"])
    alpha = float(lock["fusion"]["rung_1"]["alpha"])
    held = Q.heldout_ids()
    if a.dry_run:
        if a.dry_run not in Q.training_run_ids():
            raise SystemExit("dry run accepts one of the 360 training-cache runs only")
        run_ids = {a.dry_run}
    else:
        run_ids = held
    files = {pp.stem: pp for pp in Q.EDF_ROOT.rglob("*.edf") if pp.stem in run_ids}
    if set(files) != run_ids:
        raise SystemExit("EDF paths do not cover the requested runs")

    with h5py.File(Q.CACHE, "r") as h5:
        y = h5["y"][:].astype(np.uint8)
        ch = str(h5.attrs["channels"]).split(",")
        sfreq, tmin = float(h5.attrs["sfreq"]), float(h5.attrs["tmin"])
        m0, scaler, n_train = Q.fit_m0_final(h5, y, ch, sfreq, tmin)
        Q.log("M0 final fit done")
        lda = SL.fit(h5["X"], np.arange(len(y)), y, _transform_factory(ch, sfreq, tmin), PRIORS)
        Q.log("LDA final fit done")
    grid, prior_model = Q.grid_and_prior_model()
    flat = grid.reshape(-1)
    scorers = {"M0": lambda F: m0.decision_function(scaler.transform(F)),
               "LDA": lambda F: SL.decision_function(lda, F)}

    targets = None
    if not a.dry_run:
        claim_run_once_marker(MARKER_NAME, "T3 SE003: shrinkage-LDA vs M0; locked + cued references")
        vault = json.loads(Q.VAULT.read_text(encoding="utf-8"))
        targets = {k: v for k, v in vault.items() if k in held}
        if set(targets) != held:
            raise SystemExit("vault labels do not cover the manifest")

    locked_m0, recs = [], {"M0": [], "LDA": []}
    cache = {}
    for run_id, condition, parsed, meta, scores in Q.iterate_runs(run_ids, files, ch, sfreq, tmin, scorers):
        if targets is None:
            cues, _ = Q.cue_cells(meta)
            tstr = "".join(str(flat[c]) for c in cues.values() if c is not None)
        else:
            tstr = "".join(str(s) for s in targets[run_id])
            if parsed.upper() != tstr.upper():
                raise ValueError(f"parsed EDF targets disagree with the vault for {run_id}")
        locked_m0.extend(Q.locked._char_records(scores["M0"], meta, tstr, grid, condition, alpha, T_m0))
        for name, T in (("M0", T_m0), ("LDA", T_lda)):
            r, _ = Q.decode_run(scores[name], meta, tstr, grid, condition, alpha, T, prior_model,
                                cache, contexts=("tf_locked", "tf_cue"))
            recs[name].extend(r)
    for name in recs:
        Q.add_correctness(recs[name], GUESSES)
    lk = {(r["run_id"], r["char_idx"]): r for r in locked_m0}
    internal_mism = sum(lk[(r["run_id"], r["char_idx"])]["eeg_correct"] != r["eeg_guess_ok_locked"]
                        or lk[(r["run_id"], r["char_idx"])]["fused_correct"] != r["fused_tf_locked_guess_ok_locked"]
                        for r in recs["M0"]) + abs(len(lk) - len(recs["M0"]))
    # paired records: one row per character with both models' correctness
    lda_by = {(r["run_id"], r["char_idx"]): r for r in recs["LDA"]}
    paired = []
    for r in recs["M0"]:
        l = lda_by[(r["run_id"], r["char_idx"])]
        row = {k: r[k] for k in ("subject", "run_id", "condition", "char_idx", "depth",
                                 "locked_ref_cell", "cue_cell")}
        for g in GUESSES:
            for ref in ("locked", "cue"):
                row[f"M0_{g}_ok_{ref}"] = r[f"{g}_ok_{ref}"]
                row[f"LDA_{g}_ok_{ref}"] = l[f"{g}_ok_{ref}"]
        row["M0_guesses"] = {g: r[g] for g in GUESSES}
        row["LDA_guesses"] = {g: l[g] for g in GUESSES}
        paired.append(row)

    if a.dry_run:
        for k in sorted(paired[0]):
            if k.endswith(("_ok_locked", "_ok_cue")):
                print(k, np.mean([r[k] for r in paired if r[k] is not None]))
        print("chars", len(paired), "internal mismatches", internal_mism)
        return

    sanity = Q.sanity_vs_locked(locked_m0)
    Q.log(f"sanity: {sanity}; internal mismatches {internal_mism}")
    C = Q.compare
    comps = {}
    for ref, fused in (("locked", "fused_tf_locked_guess"), ("cue", "fused_tf_cue_guess")):
        comps[f"{ref}_reference"] = {
            "lda_vs_m0_eeg_only": C(paired, f"LDA_eeg_guess_ok_{ref}", f"M0_eeg_guess_ok_{ref}",
                                    "LDA - M0, EEG-only"),
            "lda_vs_m0_fused": C(paired, f"LDA_{fused}_ok_{ref}", f"M0_{fused}_ok_{ref}",
                                 "LDA - M0, fused (teacher-forced)"),
            "lda_fused_vs_lda_eeg_only": C(paired, f"LDA_{fused}_ok_{ref}", f"LDA_eeg_guess_ok_{ref}",
                                           "LDA fused - LDA EEG-only"),
            "m0_fused_vs_m0_eeg_only": C(paired, f"M0_{fused}_ok_{ref}", f"M0_eeg_guess_ok_{ref}",
                                         "M0 fused - M0 EEG-only"),
        }
    out = {
        "tier": TIER, "task": "T3 classical shrinkage-LDA baseline, Study Q SE003",
        "status": ("completed" if sanity["passed"] and internal_mism == 0
                   else "sanity_failed_do_not_trust"),
        "sanity_check_m0_teacher_forced_locked_reference": sanity,
        "internal_consistency_mismatches_vs_locked_char_records": int(internal_mism),
        **git_state(), "run_once_marker": f"results/tables/posthoc_{MARKER_NAME}.started",
        **Q.provenance(lock),
        "models": {
            "M0": {"temperature": T_m0, "final_random_state": Q.M0_FINAL_SEED, "training_epochs": int(n_train)},
            "LDA": {"solver": "lsqr", "shrinkage": "auto (Ledoit-Wolf, per class, sklearn-equivalent)",
                    "priors": list(PRIORS), "implementation": "scripts/posthoc/streaming_lda.py",
                    "temperature": T_lda, "temperature_fit": temp,
                    "n_per_class": lda["n_per_class"], "shrinkage_per_class": lda["shrinkage_per_class"],
                    "n_features": lda["n_features"]},
        },
        "alpha": alpha, "depth": "as recorded",
        "reference_definitions": "see posthoc_t2a_decoded_context.json; fused context follows the definition",
        "seeds": {"m0_final_fit": Q.M0_FINAL_SEED, "bootstrap": Q.BOOT["seed"]},
        "library_versions": library_versions(),
        "comparisons": comps,
        "character_records": paired,
    }
    OUTPUT.write_text(json.dumps(out, indent=2) + "\n")
    Q.log(f"wrote {OUTPUT} status={out['status']}")


if __name__ == "__main__":
    main()
