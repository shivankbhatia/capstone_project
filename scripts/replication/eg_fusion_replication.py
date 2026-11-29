#!/usr/bin/env python3
"""Prespecified fusion replication on Studies E and G (splits/eg_replication_lock.json).

Tier: prespecified external replication. Every setting is read from the committed lock;
nothing is tuned. Modes:
  --selftest   exercises the full fold/decode/statistics path on Study Q *development*
               data (SE001/SE002 training cache, never held out); no E/G access
  --run        verifies the lock is committed and unchanged, claims
               results/tables/eg_replication.started, then
                 1. sanity gate: own-study EEG-only LOSO with the run_pooled_loso.py seed
                    scheme (fold + 0) and T = 1 must reproduce pooled_loso_seed0.json
                    per-subject accuracy and AUC exactly; stops on failure
                 2. cue check: cued target == EDF CurrentTarget for every character
                 3. all arms per LOSO fold (M0 seed 2000; per-fold run-grouped temperature)
               Progress is checkpointed to results/tables/eg_fusion_replication_partial.json;
  --resume     continues an interrupted --run under the same marker and lock hash.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_study_q_test_once import _bootstrap, _holm, _paired_test  # noqa: E402
from scripts.nested_study_q_calibration_fusion import _fit_temperature  # noqa: E402
from scripts.posthoc import streaming_lda as SL  # noqa: E402
from scripts.posthoc.common import library_versions, sha256_file  # noqa: E402
from scripts.run_classical_cv import _fit_m0_streaming, _load_transform_batch  # noqa: E402
from scripts.run_pooled_loso import group_metrics  # noqa: E402
from src.evaluation.sequence_scoring import aggregate_membership_logits  # noqa: E402

LOCK = ROOT / "splits/eg_replication_lock.json"
TABLES = ROOT / "results/tables"
MARKER = TABLES / "eg_replication.started"
OUTPUT = TABLES / "eg_fusion_replication.json"
PARTIAL = TABLES / "eg_fusion_replication_partial.json"
EDF_BASE = Path("/Volumes/Shared/bigP3BCI Dataset/bigP3BCI-data")
ARMS = ("eeg_only", "fused_tf_cue", "fused_decoded", "lda_eeg_only", "lda_fused_tf_cue")
SECONDARY = (("fused_decoded", "eeg_only"), ("fused_decoded", "fused_tf_cue"),
             ("lda_eeg_only", "eeg_only"), ("lda_fused_tf_cue", "lda_eeg_only"),
             ("lda_fused_tf_cue", "fused_tf_cue"))
SOA_S, FLASHES_PER_SEQ, N_CELLS = 0.125, 12, 72


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


# --------------------------------------------------------------------------- lock

def verify_lock():
    lock_bytes = LOCK.read_bytes()
    committed = subprocess.check_output(["git", "show", "HEAD:splits/eg_replication_lock.json"], cwd=ROOT)
    if committed != lock_bytes:
        # the lock may be committed in an earlier commit; compare with the last commit touching it
        rev = git("log", "-1", "--format=%H", "--", "splits/eg_replication_lock.json")
        committed = subprocess.check_output(["git", "show", f"{rev}:splits/eg_replication_lock.json"], cwd=ROOT)
        if committed != lock_bytes:
            raise SystemExit("lock file differs from its committed version")
    rev = git("log", "-1", "--format=%H", "--", "splits/eg_replication_lock.json")
    lock = json.loads(lock_bytes)
    info = {"lock_sha256": hashlib.sha256(lock_bytes).hexdigest(), "lock_commit": rev,
            "lock_commit_time": git("log", "-1", "--format=%cI", rev)}
    if sha256_file(ROOT / lock["classifier"]["preprocessing"]["config"]) != \
            lock["classifier"]["preprocessing"]["config_sha256"]:
        raise SystemExit("preprocessing config hash differs from lock")
    if sha256_file(ROOT / lock["prior"]["special_key_map"]) != lock["prior"]["special_key_map_sha256"]:
        raise SystemExit("special key map hash differs from lock")
    if sha256_file(ROOT / lock["sanity_gate"]["reference"]["path"]) != lock["sanity_gate"]["reference"]["sha256"]:
        raise SystemExit("sanity reference hash differs from lock")
    snaps = sorted(p.name for p in (Path.home() / ".cache/huggingface/hub/models--distilgpt2/snapshots").iterdir())
    if snaps != [lock["prior"]["revision"]]:
        raise SystemExit(f"distilgpt2 snapshot(s) {snaps} != locked revision")
    return lock, info


def lock_grid_map(lock):
    """The committed lock nests the layout: population.grid.grid_map = {n_rows, n_cols, grid_map}."""
    g = lock["population"]["grid"]
    inner = g["grid_map"]["grid_map"] if "grid_map" in g["grid_map"] else g["grid_map"]
    assert len(inner) == g["n_rows"] * g["n_cols"] == 72
    return inner


def grid_from_lock(lock):
    g = lock["population"]["grid"]
    grid = np.empty((g["n_rows"], g["n_cols"]), dtype=object)
    for sym, (r, c) in lock_grid_map(lock).items():
        grid[r - 1, c - 1] = sym
    assert all(v is not None for v in grid.ravel())
    return grid


def prior_model_for(grid, key_map_path):
    from src.models.llm_predictor import LLMPredictor
    return LLMPredictor(grid, local_files_only=True, special_key_map_path=key_map_path)


# --------------------------------------------------------------------------- fitting

def fit_m0(X, train_idx, pred_idx, y, cfg, channels, sfreq, tmin, seed):
    _, _, scores, kept, n = _fit_m0_streaming(X, train_idx, pred_idx, y, cfg, channels, sfreq, tmin, seed)
    out = np.full(len(y), np.nan)
    out[kept] = scores
    return out, int(n)


def fit_lda(X, train_idx, pred_idx, y, tf):
    model = SL.fit(X, train_idx, y, tf, (0.5, 0.5))
    out = np.full(len(y), np.nan)
    for s in range(0, len(pred_idx), 4096):
        b = pred_idx[s:s + 4096]
        F, keep = tf(X[b])
        out[b[keep]] = SL.decision_function(model, F[keep])
    return out


def oof_temperature(fit_fn, train_idx, meta):
    groups = meta["run_id"][train_idx]
    oof = np.full(len(meta["y"]), np.nan)
    for tr, te in GroupKFold(n_splits=3).split(train_idx, groups=groups):
        oof[train_idx[te]] = fit_fn(train_idx[tr], train_idx[te])[train_idx[te]]
    rows = train_idx[np.isfinite(oof[train_idx])]
    T, nll = _fit_temperature(oof, meta, rows)
    return T, nll, float(roc_auc_score(meta["y"][rows], oof[rows]))


# --------------------------------------------------------------------------- decoding

def char_evidence(scores, meta, idx, T):
    """{(run, char): (cue_cell|None, [per-sequence log posterior (72,)])} for the rows idx."""
    out = {}
    run, ch, sq = meta["run_id"], meta["char_idx"], meta["seq_idx"]
    keys = {}
    for i in idx:
        if ch[i] >= 0 and sq[i] >= 0 and np.isfinite(scores[i]):
            keys.setdefault((str(run[i]), int(ch[i])), []).append(int(i))
    for key, rows in keys.items():
        rows = np.asarray(rows)
        tm = meta["lit_mask"][rows[meta["y"][rows] == 1]].astype(bool)
        inter = np.flatnonzero(tm.all(axis=0)) if len(tm) else np.array([], int)
        cue = int(inter[0]) if len(inter) == 1 else None
        evs = []
        for s in np.unique(sq[rows]):
            loc = rows[sq[rows] == s]
            post = aggregate_membership_logits(scores[loc] / T, meta["lit_mask"][loc], 9, 8)
            evs.append(np.log(np.clip(post, 1e-12, 1.0)))
        out[key] = (cue, evs)
    return out


def log_prior(prior_model, context, alpha, cache):
    if context not in cache:
        cache[context] = np.asarray(prior_model.predict_next_char(context), float).reshape(-1)
    p = cache[context]
    lp = np.full(N_CELLS, -1e9)
    pos = p > 0
    lp[pos] = alpha * np.log(np.clip(p[pos], 1e-12, 1.0))
    return lp


def decode_subject(ev_m0, ev_lda, grid, prior_model, alpha, cache):
    """Per-character records for one held-out subject; contexts reset per run."""
    flat = grid.reshape(-1)
    kmap = lambda k: prior_model.special_key_map.get(k, str(k).lower())  # noqa: E731
    records = []
    for run in sorted({r for r, _ in ev_m0}):
        cue_ctx = dec_ctx = ""
        for c in sorted(ch for r, ch in ev_m0 if r == run):
            cue, evs = ev_m0[(run, c)]
            _, evs_l = ev_lda[(run, c)]
            depth = len(evs)
            lp_cue = log_prior(prior_model, cue_ctx, alpha, cache)
            lp_dec = log_prior(prior_model, dec_ctx, alpha, cache)
            rec = {"run_id": run, "char_idx": c, "depth": depth, "cue_cell": cue,
                   "by_depth": {}}
            cum, cum_l = np.zeros(N_CELLS), np.zeros(N_CELLS)
            for d in range(depth):
                cum += evs[d]
                cum_l += evs_l[d]
                rec["by_depth"][d + 1] = {
                    "eeg_only": int(cum.argmax()), "fused_tf_cue": int((cum + lp_cue).argmax()),
                    "fused_decoded": int((cum + lp_dec).argmax()),
                    "lda_eeg_only": int(cum_l.argmax()), "lda_fused_tf_cue": int((cum_l + lp_cue).argmax())}
            rec.update(rec["by_depth"][depth])
            for a in ARMS:
                rec[f"{a}_ok"] = None if cue is None else int(rec[a] == cue)
            records.append(rec)
            if cue is not None:
                cue_ctx += kmap(flat[cue])
            dec_ctx += kmap(flat[rec["fused_decoded"]])
    return records


# --------------------------------------------------------------------------- summaries

def wolpaw(p, n=N_CELLS):
    p = min(max(p, 0.0), 1.0)
    if p <= 1.0 / n:
        return 0.0
    b = np.log2(n) + p * np.log2(p)
    if p < 1:
        b += (1 - p) * np.log2((1 - p) / (n - 1))
    return float(b)


def subject_summary(records, auc_m0, auc_lda, T_m0, T_lda, n_train):
    scored = [r for r in records if r["cue_cell"] is not None]
    depth = int(np.mean([r["depth"] for r in scored])) if scored else None
    out = {"characters": len(scored), "characters_without_cue": len(records) - len(scored),
           "auc_m0": auc_m0, "auc_lda": auc_lda, "temperature_m0": T_m0, "temperature_lda": T_lda,
           "train_epochs": n_train, "mean_sequences": float(np.mean([r["depth"] for r in scored])),
           "accuracy": {a: float(np.mean([r[f"{a}_ok"] for r in scored])) for a in ARMS}}
    mind = min(r["depth"] for r in scored)
    out["accuracy_by_depth"] = {str(d): {a: float(np.mean([r["by_depth"][d][a] == r["cue_cell"] for r in scored]))
                                         for a in ARMS} for d in range(1, mind + 1)}
    out["min_depth"] = mind
    return out


def study_summary(subjects, lock_boot):
    subs = sorted(subjects)
    acc = {a: np.array([subjects[s]["accuracy"][a] for s in subs]) for a in ARMS}
    seqs = float(np.mean([subjects[s]["mean_sequences"] for s in subs]))
    flashes = seqs * FLASHES_PER_SEQ
    t = flashes * SOA_S
    out = {"subjects": len(subs), "characters": int(sum(subjects[s]["characters"] for s in subs)),
           "mean_sequences": seqs, "flashes_per_character": flashes, "time_per_character_s": t,
           "time_note": "flashes x 0.125 s SOA; excludes inter-character pauses",
           "auc_m0_mean": float(np.mean([subjects[s]["auc_m0"] for s in subs])),
           "auc_lda_mean": float(np.mean([subjects[s]["auc_lda"] for s in subs])),
           "arms": {}}
    for a in ARMS:
        m = float(acc[a].mean())
        itr_sub = [wolpaw(x) * 60.0 / t for x in acc[a]]
        out["arms"][a] = {"accuracy_mean_of_subjects": m,
                          "accuracy_pooled_characters": float(
                              sum(subjects[s]["accuracy"][a] * subjects[s]["characters"] for s in subs)
                              / max(out["characters"], 1)),
                          "itr_bits_per_min_at_mean_accuracy": wolpaw(m) * 60.0 / t,
                          "itr_bits_per_min_mean_of_subjects": float(np.mean(itr_sub))}
    mind = min(subjects[s]["min_depth"] for s in subs)
    out["accuracy_by_depth_mean_of_subjects"] = {
        str(d): {a: float(np.mean([subjects[s]["accuracy_by_depth"][str(d)][a] for s in subs])) for a in ARMS}
        for d in range(1, mind + 1)}
    return out


def contrast(subjects, a, b, boot):
    subs = sorted(subjects)
    d = np.array([subjects[s]["accuracy"][a] - subjects[s]["accuracy"][b] for s in subs])
    bs = _bootstrap(d, seed=boot["seed"], reps=boot["reps"])
    return {"comparison": f"{a} - {b}", "n_subjects": len(subs), "mean_difference": bs["mean"],
            "ci95": bs["ci95"], "wilcoxon_p": _paired_test(d),
            "improved": int((d > 1e-12).sum()), "tied": int((np.abs(d) <= 1e-12).sum()),
            "declined": int((d < -1e-12).sum()),
            "per_subject_difference": dict(zip(subs, d.tolist()))}


# --------------------------------------------------------------------------- data

def load_eg(lock):
    src = ROOT / lock["population"]["epoch_source"]["path"]
    if sha256_file(src) != lock["population"]["epoch_source"]["sha256"]:
        raise SystemExit("epoch cache hash differs from lock")
    with h5py.File(src, "r") as h5:
        study = h5["study"][:].astype(str)
        subject_all = h5["subject"][:].astype(str)
        rows = np.flatnonzero(np.isin(study, ["E", "G"]))
        assert rows[0] == np.flatnonzero(study != "D")[0] and np.all(np.diff(rows) == 1)
        sl = slice(int(rows[0]), int(rows[-1]) + 1)
        channels = str(h5.attrs["channels"]).split(",")
        assert channels == lock["population"]["eeg_channels"]
        meta = {"y": h5["y"][sl].astype(np.uint8), "subject": subject_all[sl], "study": study[sl],
                "run_id": h5["run_id"][sl].astype(str), "char_idx": h5["char_idx"][sl].astype(np.int32),
                "seq_idx": h5["seq_idx"][sl].astype(np.int32), "lit_mask": h5["lit_mask"][sl].astype(np.uint8)}
        log(f"loading {sl.stop - sl.start} E/G epochs into memory")
        X = h5["X"][sl]
        d_subjects = sorted(set(subject_all[study == "D"]))
        sfreq, tmin = float(h5.attrs["sfreq"]), float(h5.attrs["tmin"])
    return X, meta, channels, sfreq, tmin, d_subjects


def load_selftest():
    """Study Q development cache (SE001/SE002 training runs; never held out)."""
    path = ROOT / "data/cache/study_q_classifier_epochs.h5"
    with h5py.File(path, "r") as h5:
        subj = h5["subject"][:].astype(str)
        sess = h5["session"][:].astype(str)
        keep = np.flatnonzero(np.isin(subj, ["Q_01", "Q_02", "Q_03"]) & (sess == "SE001"))
        sl = keep
        meta = {"y": h5["y"][:][sl].astype(np.uint8), "subject": subj[sl],
                "study": np.array(["Q"] * len(keep)),
                "run_id": h5["run_id"][:][sl].astype(str), "char_idx": h5["char_idx"][:][sl].astype(np.int32),
                "seq_idx": h5["seq_idx"][:][sl].astype(np.int32), "lit_mask": h5["lit_mask"][:][sl].astype(np.uint8)}
        X = h5["X"][keep]
        return X, meta, str(h5.attrs["channels"]).split(","), float(h5.attrs["sfreq"]), float(h5.attrs["tmin"])


def current_target_check(lock, grid):
    """Cued cell (from StimulusType + lit masks, as in the cache) vs EDF CurrentTarget per character."""
    import mne
    from src.data.batch_preprocess import parse_bigp3bci_edf
    mne.set_log_level("ERROR")
    gm = lock_grid_map(lock)
    code_to_cell = {(r - 1) * 8 + c: (r - 1) * 8 + (c - 1) for _, (r, c) in gm.items()}
    files = sorted(p for st in ("StudyE", "StudyG")
                   for p in glob.glob(str(EDF_BASE / st / "**/Train/**/*.edf"), recursive=True)
                   if not os.path.basename(p).startswith("._"))
    n = agree = undefined = 0
    bad = []
    for i, p in enumerate(files, 1):
        ep, _, info = parse_bigp3bci_edf(p, tmin=-0.1, tmax=0.8, l_freq=1.0, h_freq=12.0,
                                         baseline_correction=False, verbose=False)
        md = ep.metadata
        masks = np.asarray([[int(b) for b in m] for m in md["lit_mask"].astype(str)], np.uint8)
        y = ep.events[:, 2]
        ch = md["char_index"].to_numpy()
        raw = mne.io.read_raw_edf(p, preload=False, verbose=False)
        names = raw.ch_names
        st_ch = next(c for c in names if c.strip().lower() == "selectedtarget")
        ct_ch = next(c for c in names if c.strip().lower() == "currenttarget")
        d = raw.get_data(picks=[st_ch, ct_ch])
        s, c = np.round(d[0]).astype(int), np.round(d[1]).astype(int)
        edges = np.where((s[:-1] == 0) & (s[1:] != 0))[0] + 1
        prev, ct_cells = 0, []
        for e in edges:
            seg = c[prev:e]
            seg = seg[seg != 0]
            ct_cells.append(code_to_cell.get(int(np.bincount(seg).argmax())) if len(seg) else None)
            prev = e
        for k in sorted(set(ch[ch >= 0].tolist())):
            sel = (ch == k) & (y == 1)
            inter = np.flatnonzero(masks[sel].astype(bool).all(axis=0)) if sel.any() else []
            cue = int(inter[0]) if len(inter) == 1 else None
            n += 1
            if cue is None:
                undefined += 1
                continue
            ok = k < len(ct_cells) and ct_cells[k] == cue
            agree += ok
            if not ok:
                bad.append([Path(p).stem, int(k), cue, ct_cells[k] if k < len(ct_cells) else None])
        if i % 24 == 0:
            log(f"CurrentTarget check {i}/{len(files)}")
    return {"files": len(files), "characters": n, "cue_defined": n - undefined,
            "cue_equals_current_target": agree, "undefined": undefined,
            "disagreements": bad[:20], "n_disagreements": len(bad), "passed": not bad}


# --------------------------------------------------------------------------- main loops

def sanity_gate(X, meta, channels, sfreq, tmin, cfg, d_subjects, lock):
    ref = json.loads((ROOT / lock["sanity_gate"]["reference"]["path"]).read_text())["results"]
    order = [("D", s) for s in d_subjects] + [(st, s) for st in "EG"
                                              for s in sorted(set(meta["subject"][meta["study"] == st]))]
    rows, bad = {}, []
    for fold, (st, s) in enumerate(order, 10):
        if st == "D":
            continue
        held = np.flatnonzero(meta["subject"] == s)
        train = np.flatnonzero((meta["study"] == st) & (meta["subject"] != s))
        sc, n = fit_m0(X, train, held, meta["y"], cfg, channels, sfreq, tmin, seed=fold + 0)
        gm = group_metrics(sc[held], meta["y"][held], meta["run_id"][held], meta["char_idx"][held],
                           meta["seq_idx"][held], meta["lit_mask"][held])
        auc = float(roc_auc_score(meta["y"][held], sc[held]))
        ev = char_evidence(sc, meta, held, 1.0)
        own = [int(np.sum(np.vstack(evs), axis=0).argmax() == cue) for cue, evs in ev.values() if cue is not None]
        r = ref[f"own_study|{s}"]
        rec = {"seed": fold, "train_epochs": n, "ref_train_epochs": r["train_epochs"],
               "full_accuracy": gm["full_accuracy"], "ref_full_accuracy": r["full_accuracy"],
               "auc": auc, "ref_auc": r["auc"], "own_decoder_accuracy_T1": float(np.mean(own)),
               "accuracy_by_depth_equal": gm["accuracy_by_depth"] == r["accuracy_by_depth"]}
        rec["passed"] = (n == r["train_epochs"] and abs(gm["full_accuracy"] - r["full_accuracy"]) <= 1e-12
                         and abs(auc - r["auc"]) <= 1e-12 and rec["accuracy_by_depth_equal"]
                         and abs(rec["own_decoder_accuracy_T1"] - gm["full_accuracy"]) <= 1e-12)
        rows[s] = rec
        log(f"sanity {s}: acc {gm['full_accuracy']:.4f} vs {r['full_accuracy']:.4f}, auc {auc:.6f} vs {r['auc']:.6f} "
            f"{'OK' if rec['passed'] else 'MISMATCH'}")
        if not rec["passed"]:
            bad.append(s)
    return {"reference": lock["sanity_gate"]["reference"], "seed_scheme": "fold + 0 (run_pooled_loso.py)",
            "temperature": 1.0, "subjects": rows, "mismatches": bad, "passed": not bad and len(rows) == 28}


def run_fold(X, meta, held, train, cfg, channels, sfreq, tmin, seed, grid, prior_model, alpha, cache):
    y = meta["y"]
    tf = lambda Z: _load_transform_batch(Z, cfg, channels, sfreq, tmin)  # noqa: E731
    m0 = lambda tr, pr: fit_m0(X, tr, pr, y, cfg, channels, sfreq, tmin, seed)[0]  # noqa: E731
    lda = lambda tr, pr: fit_lda(X, tr, pr, y, tf)  # noqa: E731
    T_m0, nll_m0, oof_auc_m0 = oof_temperature(m0, train, meta)
    T_lda, nll_lda, oof_auc_lda = oof_temperature(lda, train, meta)
    sc_m0, n_train = fit_m0(X, train, held, y, cfg, channels, sfreq, tmin, seed)
    sc_lda = lda(train, held)
    recs = decode_subject(char_evidence(sc_m0, meta, held, T_m0), char_evidence(sc_lda, meta, held, T_lda),
                          grid, prior_model, alpha, cache)
    summ = subject_summary(recs, float(roc_auc_score(y[held], sc_m0[held])),
                           float(roc_auc_score(y[held], sc_lda[held])), T_m0, T_lda, n_train)
    summ["temperature_fit"] = {"m0": {"T": T_m0, "oof_sequence_nll": nll_m0, "oof_auc": oof_auc_m0},
                               "lda": {"T": T_lda, "oof_sequence_nll": nll_lda, "oof_auc": oof_auc_lda}}
    return summ, recs


def selftest():
    lock = json.loads(LOCK.read_text())
    X, meta, channels, sfreq, tmin = load_selftest()
    cfg = dict(json.loads((ROOT / lock["classifier"]["preprocessing"]["config"]).read_text()))
    cfg["decim"] = 1  # the Study Q cache is stored decimated by two
    layout = json.loads((ROOT / "data/processed/grid_layout.json").read_text())["StudyQ"]
    grid = np.empty((9, 8), dtype=object)
    for sym, (r, c) in layout["grid_map"].items():
        grid[r - 1, c - 1] = sym
    pm = prior_model_for(grid, ROOT / lock["prior"]["special_key_map"])
    held = np.flatnonzero(meta["subject"] == "Q_03")
    train = np.flatnonzero(meta["subject"] != "Q_03")
    summ, recs = run_fold(X, meta, held, train, cfg, channels, sfreq, tmin, 2000, grid, pm, 0.1, {})
    subjects = {"Q_03": summ, "Q_03b": json.loads(json.dumps(summ))}
    st = study_summary(subjects, None)
    c = contrast(subjects, "fused_tf_cue", "eeg_only", {"seed": 1907, "reps": 200})
    print(json.dumps({k: summ[k] for k in ("characters", "characters_without_cue", "auc_m0", "auc_lda",
                                          "temperature_m0", "temperature_lda", "accuracy", "min_depth")}, indent=1))
    print("study keys ok:", sorted(st["arms"]) == sorted(ARMS), "contrast:", c["mean_difference"], c["wilcoxon_p"])
    print("example record:", {k: v for k, v in recs[3].items() if k != "by_depth"})


def run(resume):
    lock, info = verify_lock()
    head = git("rev-parse", "HEAD")
    if resume:
        if not MARKER.exists() or not PARTIAL.exists():
            raise SystemExit("--resume needs the marker and the partial checkpoint")
        state = json.loads(PARTIAL.read_text())
        if state["lock_sha256"] != info["lock_sha256"]:
            raise SystemExit("lock changed since the run started")
        state.setdefault("resumes", []).append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_hash": head})
    else:
        if OUTPUT.exists() or PARTIAL.exists():
            raise SystemExit("output or partial checkpoint already exists")
        with MARKER.open("x") as fh:
            fh.write(json.dumps({"task": "E/G prespecified fusion replication", **info, "git_hash": head,
                                 "git_dirty": bool(git("status", "--porcelain")),
                                 "claimed": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
        state = {"lock_sha256": info["lock_sha256"], "subjects": {}, "records": {}}

    def save():
        PARTIAL.write_text(json.dumps(state, default=str) + "\n")

    X, meta, channels, sfreq, tmin, d_subjects = load_eg(lock)
    cfg = json.loads((ROOT / lock["classifier"]["preprocessing"]["config"]).read_text())
    if "sanity_gate" not in state:
        state["sanity_gate"] = sanity_gate(X, meta, channels, sfreq, tmin, cfg, d_subjects, lock)
        save()
    if not state["sanity_gate"]["passed"]:
        log("SANITY GATE FAILED - stopping before any fused number is computed")
        return finish(state, lock, info, "sanity_failed_do_not_trust")
    grid = grid_from_lock(lock)
    if "current_target_check" not in state:
        state["current_target_check"] = current_target_check(lock, grid)
        save()
    if not state["current_target_check"]["passed"]:
        log("cued target != CurrentTarget - stopping")
        return finish(state, lock, info, "cue_check_failed_do_not_trust")

    pm = prior_model_for(grid, ROOT / lock["prior"]["special_key_map"])
    alpha, seed, cache = lock["prior"]["alpha"], lock["classifier"]["model"]["random_state"], {}
    for st in "EG":
        for s in sorted(set(meta["subject"][meta["study"] == st])):
            if s in state["subjects"]:
                continue
            held = np.flatnonzero(meta["subject"] == s)
            train = np.flatnonzero((meta["study"] == st) & (meta["subject"] != s))
            summ, recs = run_fold(X, meta, held, train, cfg, channels, sfreq, tmin, seed, grid, pm, alpha, cache)
            summ["study"] = st
            state["subjects"][s] = summ
            state["records"][s] = recs
            save()
            a = summ["accuracy"]
            log(f"{s}: T={summ['temperature_m0']:.3f} eeg {a['eeg_only']:.3f} fused {a['fused_tf_cue']:.3f} "
                f"decoded {a['fused_decoded']:.3f} lda {a['lda_eeg_only']:.3f}/{a['lda_fused_tf_cue']:.3f}")
    return finish(state, lock, info, "completed")


def finish(state, lock, info, status):
    boot = {"seed": 1907, "reps": 10000}
    out = {"tier": "prespecified_external_replication", "status": status, **info,
           "git_hash": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
           "run_once_marker": str(MARKER.relative_to(ROOT)),
           "epoch_cache_sha256": lock["population"]["epoch_source"]["sha256"],
           "seeds": {"m0": lock["classifier"]["model"]["random_state"], "bootstrap": boot["seed"],
                     "sanity_gate": "fold + 0"},
           "library_versions": library_versions(), "lm_revision": lock["prior"]["revision"],
           "sanity_gate": state.get("sanity_gate"), "current_target_check": state.get("current_target_check"),
           "resumes": state.get("resumes", [])}
    if status == "completed":
        studies, primary = {}, {}
        for st in "EG":
            subs = {s: v for s, v in state["subjects"].items() if v["study"] == st}
            studies[st] = {"summary": study_summary(subs, boot), "per_subject": subs,
                           "primary": contrast(subs, "fused_tf_cue", "eeg_only", boot),
                           "secondary_unadjusted": [contrast(subs, a, b, boot) for a, b in SECONDARY]}
            primary[st] = studies[st]["primary"]["wilcoxon_p"]
        for st, p in _holm(primary).items():
            studies[st]["primary"]["holm_p"] = p
        out["primary_family"] = "Holm over fused_tf_cue - eeg_only in E and G"
        out["studies"] = studies
        out["character_records"] = state["records"]
    OUTPUT.write_text(json.dumps(out, indent=2, default=str) + "\n")
    log(f"wrote {OUTPUT} status={status}")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.selftest:
        selftest()
    else:
        run(resume=a.resume)


if __name__ == "__main__":
    main()
