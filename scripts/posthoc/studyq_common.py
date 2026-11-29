"""Shared Study Q machinery for post hoc T2a / T3 (tier: post_hoc_sensitivity).

Everything here mirrors scripts/evaluate_study_q_test_once.py (locked one-shot
evaluator, unmodified): same lock/manifest checks, same M0 final fit
(random_state 42 on all 360 SE001/SE002 runs), same EDF parsing and channel
order, same membership-mask aggregation. The locked evaluator's own helpers
(_char_records, _bootstrap, _paired_test, _holm) are imported, not copied.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import scripts.evaluate_study_q_test_once as locked  # noqa: E402
from scripts.run_classical_cv import _fit_m0_streaming, _load_transform_batch  # noqa: E402
from scripts.run_study_q_classifier_cv import M0_PREPROCESSING, _decode  # noqa: E402
from scripts.posthoc.common import RESULTS_ROOT, sha256_file  # noqa: E402
from src.data.batch_preprocess import parse_bigp3bci_edf  # noqa: E402

LOCK = ROOT / "splits/studyq_classifier_lock.json"
MANIFEST = ROOT / "splits/study_q_manifest.json"
VAULT = ROOT / "data/evaluation/ground_truth_vault.json"
CACHE = ROOT / "data/cache/study_q_classifier_epochs.h5"
EDF_ROOT = ROOT / "data/raw/bigP3BCI_dataset/bigP3BCI-data-backup/StudyQ"
LOCKED_RESULT = RESULTS_ROOT / "results/tables/study_q_test_once.json"
M0_FINAL_SEED = 42
BOOT = {"reps": 10000, "seed": 1907, "unit": "subject"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def m0_cfg():
    cfg = dict(M0_PREPROCESSING)
    cfg["decim"] = 1  # cache and parsed epochs are already decimated by two (as locked)
    return cfg


def load_lock():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != lock["manifest_sha256"]:
        raise SystemExit("Study Q manifest hash differs from the lock")
    if sha256_file(CACHE) != lock["training_pool"]["cache_sha256"]:
        raise SystemExit("Study Q training cache hash differs from the lock")
    return lock


def heldout_ids():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {r for ids in manifest.values() for r in ids}


def training_run_ids():
    with h5py.File(CACHE, "r") as h5:
        runs = set(np.unique(_decode(h5["run_id"][:])).tolist())
    assert len(runs) == 360 and not runs & heldout_ids()
    return runs


def cache_meta(h5):
    return {"y": h5["y"][:].astype(np.uint8), "run_id": _decode(h5["run_id"][:]),
            "subject": _decode(h5["subject"][:]), "session": _decode(h5["session"][:]),
            "char_idx": h5["char_idx"][:].astype(np.int32),
            "seq_idx": h5["seq_idx"][:].astype(np.int32),
            "lit_mask": h5["lit_mask"][:].astype(np.uint8)}


def fit_m0_final(h5, y, channels, sfreq, tmin):
    idx = np.arange(len(y))
    model, scaler, _, _, n = _fit_m0_streaming(h5["X"], idx, idx[:1], y, m0_cfg(),
                                               channels, sfreq, tmin, seed=M0_FINAL_SEED)
    return model, scaler, n


def grid_and_prior_model():
    layout = json.loads((ROOT / "data/processed/grid_layout.json").read_text())["StudyQ"]
    grid = np.empty((layout["n_rows"], layout["n_cols"]), dtype=object)
    for symbol, (row, col) in layout["grid_map"].items():
        grid[row - 1, col - 1] = symbol
    from src.models.llm_predictor import LLMPredictor
    prior_model = LLMPredictor(grid, local_files_only=True)
    locked._char_records.prior_model = prior_model
    locked._char_records.prior_cache = {}
    return grid, prior_model


def iterate_runs(run_ids, files, channels, sfreq, tmin, scorers):
    """Yield (run_id, condition, parsed_target_string, test_meta, scores_by_name).

    Parsing and validity masks follow the locked evaluator line for line.
    scorers: {name: callable(features) -> raw decision values}.
    """
    cfg = m0_cfg()
    for i, run_id in enumerate(sorted(run_ids), start=1):
        path = files[run_id]
        epochs, parsed_targets, info = parse_bigp3bci_edf(
            path, tmin=-0.1, tmax=0.8, l_freq=1.0, h_freq=12.0,
            verbose=False, baseline_correction=False, reject_threshold=None, decim=2,
        )
        if info["n_rows"] != 9 or info["n_cols"] != 8 or not info["group_flash"]:
            raise ValueError(f"Unexpected Study Q grid/scoring for {run_id}")
        if set(channels) != set(epochs.ch_names):
            raise ValueError(f"EEG channel set differs from the locked cache for {run_id}")
        epochs.reorder_channels(channels)
        if not np.isclose(float(epochs.info["sfreq"]), sfreq):
            raise ValueError(f"Sampling rate differs for {run_id}")
        X = epochs.get_data(copy=True)
        meta = epochs.metadata
        masks = np.asarray([[int(b) for b in m] for m in meta["lit_mask"].astype(str)])
        features, keep = _load_transform_batch(X, cfg, channels, sfreq, tmin)
        scores = {}
        for name, fn in scorers.items():
            s = np.full(len(X), np.nan)
            s[keep] = fn(features[keep])
            scores[name] = s
        valid = keep & (meta["char_index"].to_numpy() >= 0) & (meta["sequence_in_char"].to_numpy() >= 0)
        test_meta = {"subject": run_id.split("_SE", 1)[0], "run_id": run_id,
                     "char_idx": meta["char_index"].to_numpy()[valid].astype(int),
                     "seq_idx": meta["sequence_in_char"].to_numpy()[valid].astype(int),
                     "lit_mask": masks[valid],
                     # per-flash target labels (StimulusType); used only for the cued-target
                     # definition, never by the locked _char_records path
                     "y": epochs.events[:, 2].astype(np.uint8)[valid]}
        yield run_id, path.parent.name, parsed_targets, test_meta, \
            {k: v[valid] for k, v in scores.items()}
        if i % 10 == 0:
            log(f"parsed {i}/{len(run_ids)} runs")


def cue_cells(test_meta):
    """Cued target per character: the unique cell lit in every target-labelled flash."""
    out, ambiguous = {}, 0
    for c in sorted(set(test_meta["char_idx"].tolist())):
        sel = (test_meta["char_idx"] == c) & (test_meta["y"] == 1)
        if not sel.any():
            out[c] = None
            ambiguous += 1
            continue
        inter = np.flatnonzero(np.all(test_meta["lit_mask"][sel] == 1, axis=0))
        out[c] = int(inter[0]) if len(inter) == 1 else None
        ambiguous += int(len(inter) != 1)
    return out, ambiguous


def locked_target_cell(symbol, grid):
    """Exactly the locked evaluator's vault-symbol -> cell mapping."""
    match = np.flatnonzero(grid.reshape(-1) == symbol)
    if len(match) != 1:
        match = np.flatnonzero(np.char.upper(grid.astype(str)).reshape(-1) == str(symbol).upper())
    if len(match) != 1:
        raise ValueError(f"symbol {symbol!r} does not map uniquely to the Study Q grid")
    return int(match[0])


def _final_guesses(logits, meta, indices, seqs, context, alpha, temperature, prior_model, cache):
    """Locked arithmetic (see evaluate_study_q_test_once._char_records) at as-recorded depth."""
    from scipy.special import softmax
    from src.evaluation.sequence_scoring import aggregate_membership_logits
    if context not in cache:
        cache[context] = prior_model.predict_next_char(context)
    prior = np.asarray(cache[context], dtype=float).reshape(-1)
    log_prior = np.full(72, -1e9)
    pos = prior > 0
    log_prior[pos] = alpha * np.log(np.clip(prior[pos], 1e-12, 1.0))
    cumulative = np.zeros(72)
    fused = log_prior.copy()
    for seq in seqs:
        ix = indices[meta["seq_idx"][indices] == seq]
        if not len(ix):
            continue
        post = aggregate_membership_logits(logits[ix] / temperature, meta["lit_mask"][ix],
                                           n_rows=9, n_cols=8)
        ev = np.log(np.clip(post, 1e-12, 1.0))
        cumulative += ev
        fused += ev
    return int(softmax(cumulative).argmax()), int(softmax(fused).argmax())


def decode_run(logits, meta, vault_str, grid, condition, alpha, temperature, prior_model,
               cache, contexts=("tf_locked", "tf_cue", "decoded")):
    """Per-character guesses under several LM contexts plus both reference cells.

    tf_locked : locked convention, context = vault string symbols before char_idx
    tf_cue    : context = grid labels of previous cued targets (scored characters)
    decoded   : context = grid labels of previous fused-decoded decisions
    Keys are mapped as in the locked evaluator: special_key_map.get(k, k.lower()).
    A character with no scorable sequences or no cue appends nothing.
    """
    flat = grid.reshape(-1)
    kmap = lambda k: prior_model.special_key_map.get(k, str(k).lower())  # noqa: E731
    cues, ambiguous = cue_cells(meta)
    records, cue_ctx, dec_ctx = [], "", ""
    for char_idx in sorted(set(meta["char_idx"].tolist())):
        if char_idx < 0:
            continue
        indices = np.flatnonzero(meta["char_idx"] == char_idx)
        seqs = sorted(s for s in set(meta["seq_idx"][indices].tolist()) if s >= 0)
        if not len(indices) or not seqs:
            continue
        rec = {"subject": meta["subject"], "run_id": meta["run_id"], "condition": condition,
               "char_idx": int(char_idx), "depth": len(seqs),
               "locked_ref_cell": locked_target_cell(vault_str[char_idx], grid),
               "cue_cell": cues.get(char_idx)}
        ctx = {"tf_locked": "".join(kmap(s) for s in vault_str[:char_idx]),
               "tf_cue": cue_ctx, "decoded": dec_ctx}
        for name in contexts:
            eeg, fused = _final_guesses(logits, meta, indices, seqs, ctx[name], alpha,
                                        temperature, prior_model, cache)
            rec["eeg_guess"] = eeg
            rec[f"fused_{name}_guess"] = fused
        records.append(rec)
        if rec["cue_cell"] is not None:
            cue_ctx += kmap(flat[rec["cue_cell"]])
        if "decoded" in contexts:
            dec_ctx += kmap(flat[rec["fused_decoded_guess"]])
    return records, ambiguous


def add_correctness(records, guess_keys):
    """Adds <guess>_ok_locked and <guess>_ok_cue (None when no cue) for each guess key."""
    for r in records:
        for g in guess_keys:
            r[f"{g}_ok_locked"] = int(r[g] == r["locked_ref_cell"])
            r[f"{g}_ok_cue"] = None if r["cue_cell"] is None else int(r[g] == r["cue_cell"])
    return records


def subject_table(records, key):
    out = {}
    for r in records:
        out.setdefault(r["subject"], []).append(r[key])
    return {s: float(np.mean(v)) for s, v in out.items()}


def groups_of(records):
    g = {"overall": records}
    for c in sorted({r["condition"] for r in records}):
        g[c] = [r for r in records if r["condition"] == c]
    return g


def compare(records, key_a, key_b, label):
    """Paired subject-level comparison A - B on the same characters (those where both
    are defined), overall + conditions, Holm over the four groups."""
    usable = [r for r in records if r[key_a] is not None and r[key_b] is not None]
    groups = groups_of(usable)
    rows, pvals = {}, {}
    for group, rs in groups.items():
        sa, sb = subject_table(rs, key_a), subject_table(rs, key_b)
        subjects = sorted(sa)
        d = np.array([sa[s] - sb[s] for s in subjects])
        pvals[group] = locked._paired_test(d)
        rows[group] = {
            "characters": len(rs), "subjects": len(subjects),
            "A_accuracy": float(np.mean([r[key_a] for r in rs])),
            "B_accuracy": float(np.mean([r[key_b] for r in rs])),
            "pooled_character_delta": float(np.mean([r[key_a] for r in rs])
                                            - np.mean([r[key_b] for r in rs])),
            "paired_subject_delta_bootstrap": locked._bootstrap(d, seed=BOOT["seed"], reps=BOOT["reps"]),
            "subjects_improved": int((d > 0).sum()), "subjects_tied": int((d == 0).sum()),
            "subjects_declined": int((d < 0).sum()),
            "wilcoxon_p": pvals[group],
            "per_subject_delta": dict(zip(subjects, d.tolist())),
        }
    holm = locked._holm(pvals)
    for g in rows:
        rows[g]["wilcoxon_holm_p"] = holm[g]
    return {"comparison": label, "A": key_a, "B": key_b,
            "characters_excluded_undefined": len(records) - len(usable),
            "holm_family": list(rows), "bootstrap": BOOT, "groups": rows}


def sanity_vs_locked(m0_records):
    """M0 teacher-forced records must match study_q_test_once.json exactly."""
    ref = json.loads(LOCKED_RESULT.read_text())
    lr = {(r["run_id"], r["char_idx"]): r for r in ref["character_records"]}
    mine = {(r["run_id"], r["char_idx"]): r for r in m0_records}
    mism = [k for k in set(lr) | set(mine) if k not in lr or k not in mine or any(
        lr[k][f] != mine[k][f] for f in ("eeg_correct", "fused_correct", "depth", "target_cell"))]
    eeg = float(np.mean([r["eeg_correct"] for r in m0_records]))
    fused = float(np.mean([r["fused_correct"] for r in m0_records]))
    ok = (not mism and len(mine) == 1296 and round(eeg * 100, 2) == 55.86
          and round(fused * 100, 2) == round(ref["metrics"]["by_condition_and_overall"]
                                             ["overall"]["fused_accuracy"] * 100, 2))
    return {"passed": bool(ok), "characters": len(mine), "eeg_accuracy": eeg,
            "fused_accuracy_teacher_forced": fused,
            "expected": {"eeg": 0.5586, "fused": ref["metrics"]["by_condition_and_overall"]
                         ["overall"]["fused_accuracy"], "characters": 1296},
            "record_mismatches": len(mism), "first_mismatches": [list(k) for k in sorted(mism)[:10]]}


def provenance(lock):
    return {"locks": {"studyq_classifier_lock": {"path": str(LOCK.relative_to(ROOT)),
                                                 "sha256": sha256_file(LOCK)}},
            "manifest_sha256": sha256_file(MANIFEST),
            "training_cache": {"path": str(CACHE.relative_to(ROOT)), "sha256": sha256_file(CACHE)},
            "locked_one_shot_reference": {"path": "results/tables/study_q_test_once.json",
                                          "sha256": sha256_file(LOCKED_RESULT)}}
