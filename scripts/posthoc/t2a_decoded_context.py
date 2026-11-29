#!/usr/bin/env python3
"""T2a (post hoc sensitivity): Study Q fusion with decoded (free-running) context.

Locked Study Q setup unchanged (clean M0 on 360 SE001/SE002 runs, random_state 42,
T = 1.692164566195408, alpha = 0.1, DistilGPT-2, frozen special-key map,
as-recorded depth on all SE003 characters). Only change: the LM context after
each character is the decoder's own fused decision instead of the target.

Two reference definitions (author decision 2026-11-29, see paper/NOVELTY_TASKS.md):
  locked : vault string indexed per character, exactly as the locked evaluator
           (= online SelectedTarget stream; shifts after multi-letter keys)
  cue    : cued target = the unique cell lit in every target-labelled flash
Arms:  EEG-only | fused teacher-forced (locked context) | fused teacher-forced
       (cue context) | fused decoded context (identical under both definitions).

Stages
  --dry-run RUN        one training-cache run; its vault string is replaced by the
                       cue string (training runs have no meaningful selection stream)
  --allow-heldout-eval claims results/tables/posthoc_t2a_decoded_context.started,
                       then reads the vault and scores all 180 SE003 runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.posthoc import studyq_common as Q  # noqa: E402
from scripts.posthoc.common import (  # noqa: E402
    RESULTS_ROOT, TIER, claim_run_once_marker, git_state, library_versions,
)

OUTPUT = RESULTS_ROOT / "results/tables/posthoc_t2a_decoded_context.json"
MARKER_NAME = "t2a_decoded_context"
GUESSES = ("eeg_guess", "fused_tf_locked_guess", "fused_tf_cue_guess", "fused_decoded_guess")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run")
    g.add_argument("--allow-heldout-eval", action="store_true")
    a = p.parse_args()

    lock = Q.load_lock()
    T = float(lock["calibration"]["temperature"])
    alpha = float(lock["fusion"]["rung_1"]["alpha"])
    assert abs(T - 1.692164566195408) < 1e-12 and alpha == 0.1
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
        channels = str(h5.attrs["channels"]).split(",")
        sfreq, tmin = float(h5.attrs["sfreq"]), float(h5.attrs["tmin"])
        model, scaler, n_train = Q.fit_m0_final(h5, y, channels, sfreq, tmin)
    Q.log(f"M0 final fit on {n_train} epochs")
    grid, prior_model = Q.grid_and_prior_model()
    flat = grid.reshape(-1)
    scorer = {"M0": lambda F: model.decision_function(scaler.transform(F))}

    targets = None
    if not a.dry_run:
        claim_run_once_marker(MARKER_NAME, "T2a SE003: decoded-context fusion; locked + cued references")
        vault = json.loads(Q.VAULT.read_text(encoding="utf-8"))
        targets = {k: v for k, v in vault.items() if k in held}
        if set(targets) != held:
            raise SystemExit("vault labels do not cover the manifest")

    locked_recs, recs = [], []
    cache, ambiguous_total = {}, 0
    for run_id, condition, parsed, meta, scores in Q.iterate_runs(
            run_ids, files, channels, sfreq, tmin, scorer):
        if targets is None:
            cues, _ = Q.cue_cells(meta)
            tstr = "".join(str(flat[c]) for c in cues.values() if c is not None)
        else:
            tstr = "".join(str(s) for s in targets[run_id])
            if parsed.upper() != tstr.upper():
                raise ValueError(f"parsed EDF targets disagree with the vault for {run_id}")
        locked_recs.extend(Q.locked._char_records(scores["M0"], meta, tstr, grid, condition, alpha, T))
        r, amb = Q.decode_run(scores["M0"], meta, tstr, grid, condition, alpha, T, prior_model, cache)
        recs.extend(r)
        ambiguous_total += amb
    Q.add_correctness(recs, GUESSES)

    # internal consistency: our locked-context arm must equal the locked evaluator per character
    lk = {(r["run_id"], r["char_idx"]): r for r in locked_recs}
    internal_mism = sum(
        lk[(r["run_id"], r["char_idx"])]["eeg_correct"] != r["eeg_guess_ok_locked"]
        or lk[(r["run_id"], r["char_idx"])]["fused_correct"] != r["fused_tf_locked_guess_ok_locked"]
        for r in recs) + abs(len(lk) - len(recs))

    if a.dry_run:
        for k in GUESSES:
            print(k, "locked-ref", np.mean([r[f"{k}_ok_locked"] for r in recs]),
                  "cue-ref", np.mean([r[f"{k}_ok_cue"] for r in recs if r[f"{k}_ok_cue"] is not None]))
        print("chars", len(recs), "internal mismatches", internal_mism, "ambiguous cues", ambiguous_total)
        return

    sanity = Q.sanity_vs_locked(locked_recs)
    Q.log(f"sanity: {sanity}; internal mismatches {internal_mism}")
    n_cue = sum(r["cue_cell"] is not None for r in recs)
    agree = [int(r["cue_cell"] == r["locked_ref_cell"]) for r in recs if r["cue_cell"] is not None]
    C = Q.compare
    out = {
        "tier": TIER, "task": "T2a decoded (free-running) LM context, Study Q SE003",
        "status": ("completed" if sanity["passed"] and internal_mism == 0
                   else "sanity_failed_do_not_trust"),
        "sanity_check_m0_teacher_forced_locked_reference": sanity,
        "internal_consistency_mismatches_vs_locked_char_records": int(internal_mism),
        **git_state(), "run_once_marker": f"results/tables/posthoc_{MARKER_NAME}.started",
        **Q.provenance(lock),
        "setup": {"model": "clean M0, 360 SE001/SE002 Train runs", "final_random_state": Q.M0_FINAL_SEED,
                  "training_epochs": int(n_train), "temperature": T, "alpha": alpha,
                  "lm": "local DistilGPT2 (LLMPredictor), frozen special-key map",
                  "depth": "as recorded", "only_change": "context = previous fused decisions"},
        "reference_definitions": {
            "locked": "vault string indexed per character, as in the locked evaluator "
                      "(= online SelectedTarget stream; misaligned after multi-letter keys)",
            "cue": "unique grid cell lit in every target-labelled flash of the character",
            "characters": len(recs), "characters_with_cue": n_cue,
            "ambiguous_or_missing_cue": int(ambiguous_total),
            "locked_reference_equals_cue_fraction": float(np.mean(agree)) if agree else None,
            "context_rules": "decoded and cue contexts append grid labels mapped via the frozen "
                             "special-key map; characters with no output (or no cue) append nothing",
        },
        "seeds": {"m0_final_fit": Q.M0_FINAL_SEED, "bootstrap": Q.BOOT["seed"]},
        "library_versions": library_versions(),
        "comparisons": {
            "locked_reference": {
                "fused_decoded_vs_eeg_only": C(recs, "fused_decoded_guess_ok_locked", "eeg_guess_ok_locked",
                                               "fused (decoded) - EEG-only"),
                "fused_decoded_vs_fused_teacher_forced": C(recs, "fused_decoded_guess_ok_locked",
                                                           "fused_tf_locked_guess_ok_locked",
                                                           "fused (decoded) - fused (teacher-forced, locked context)"),
                "fused_teacher_forced_vs_eeg_only_locked_result": C(recs, "fused_tf_locked_guess_ok_locked",
                                                                    "eeg_guess_ok_locked",
                                                                    "locked confirmatory contrast (reproduced)"),
            },
            "cue_reference": {
                "fused_decoded_vs_eeg_only": C(recs, "fused_decoded_guess_ok_cue", "eeg_guess_ok_cue",
                                               "fused (decoded) - EEG-only"),
                "fused_decoded_vs_fused_teacher_forced": C(recs, "fused_decoded_guess_ok_cue",
                                                           "fused_tf_cue_guess_ok_cue",
                                                           "fused (decoded) - fused (teacher-forced, cue context)"),
                "fused_teacher_forced_vs_eeg_only": C(recs, "fused_tf_cue_guess_ok_cue", "eeg_guess_ok_cue",
                                                      "fused (teacher-forced, cue context) - EEG-only"),
            },
        },
        "character_records": recs,
    }
    OUTPUT.write_text(json.dumps(out, indent=2) + "\n")
    Q.log(f"wrote {OUTPUT} status={out['status']}")


if __name__ == "__main__":
    main()
