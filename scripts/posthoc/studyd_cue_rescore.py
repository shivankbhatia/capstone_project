#!/usr/bin/env python3
"""Study D cued-target re-scoring orchestrator (tier: post_hoc_sensitivity).

Author decision 2026-11-29: locked results stay confirmatory; cued-target
re-scoring is reported as a post hoc correction. Scope: finalist M0 vs M3a,
ablation rungs 0 and 1, T1 both arms. Each part runs from the code of its
original one-shot run (worker A: e16ed22 worktree; worker B: e7b133c worktree).

Stages
  --prepare            create/refresh worktrees, copy scripts/posthoc into both, verify hashes
  --validate-dyn       y-derived cue vs CurrentTarget on the 167 non-manifest Dyn/DynBigram runs
  --dry-run            both workers on one clean training-pool run (no held-out access)
  --allow-heldout-eval claim results/tables/posthoc_studyd_cue_rescore.started (one marker
                       for the whole re-score), run both workers, merge into
                       results/tables/posthoc_studyd_cue_rescore.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.posthoc.common import TIER, git_state, library_versions, sha256_file  # noqa: E402

SCRATCH = Path("/private/tmp/claude-501/-Users-shivank-Projects-P300-EEG-Speller-p300-llm-speller/"
               "bd9a6d26-0857-4827-b7b0-e0cd1ff4147e/scratchpad")
WT = {"A": (SCRATCH / "wt_e16ed22", "e16ed2236e41480a7eb494a233d7a1e18c94ef16",
            "studyd_cue_worker_finalist.py"),
      "B": (SCRATCH / "wt_e7b133c", "e7b133c987d266eb3790b4a4a956f09c586802e5",
            "studyd_cue_worker_ablation.py")}
PY = ROOT / ".venv/bin/python"
DRY_RUN_ID = "D_01_SE001_RC_Train01"
MARKER = ROOT / "results/tables/posthoc_studyd_cue_rescore.started"
OUTPUT = ROOT / "results/tables/posthoc_studyd_cue_rescore.json"
POSTHOC_FILES = sorted(p.name for p in (ROOT / "scripts/posthoc").glob("*.py"))


def prepare():
    wt, commit, _ = WT["B"]
    if not wt.exists():
        subprocess.check_call(["git", "worktree", "add", "--detach", str(wt), commit], cwd=ROOT)
        data = wt / "data"
        data.mkdir(exist_ok=True)
        for entry in (ROOT / "data").iterdir():  # keep tracked data at e7b133c; link the rest
            if not (data / entry.name).exists():
                (data / entry.name).symlink_to(entry)
    for key, (wt, commit, _) in WT.items():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt, text=True).strip()
        assert head == commit, (key, head)
        dst = wt / "scripts/posthoc"
        dst.mkdir(exist_ok=True)
        for name in POSTHOC_FILES:
            shutil.copy2(ROOT / "scripts/posthoc" / name, dst / name)
    return verify()


def verify():
    out = {}
    for key, (wt, commit, _) in WT.items():
        for name in POSTHOC_FILES:
            if sha256_file(wt / "scripts/posthoc" / name) != sha256_file(ROOT / "scripts/posthoc" / name):
                raise SystemExit(f"worktree {key} copy of {name} differs from main repo")
        out[key] = {"worktree_commit": commit, "posthoc_files_identical_to_main": True}
    print(json.dumps(out))
    return out


def validate_dyn():
    import mne
    import numpy as np
    from run_pipeline import load_spelling_matrix
    from scripts.posthoc import studyd_cue as SC
    from src.data.batch_preprocess import parse_bigp3bci_edf
    mne.set_log_level("ERROR")
    manifest = json.loads((ROOT / "splits/heldout_manifest.json").read_text())
    held = {r for v in manifest.values() for r in v}
    spelling, _, _ = load_spelling_matrix("data/processed/grid_layout.json", study_name="StudyD")
    char_list = list(np.asarray(spelling).ravel())
    files = {}
    for p in glob.glob(str(ROOT / "data/raw/bigP3BCI_dataset/**/D_*Dyn*.edf"), recursive=True):
        b = os.path.basename(p)
        if not b.startswith("._") and b[:-4] not in held:
            files.setdefault(b[:-4], p)
    assert not set(files) & held
    agree = n = undefined = 0
    for run in sorted(files):
        epochs, _, _ = parse_bigp3bci_edf(files[run], tmin=-0.1, tmax=0.8, l_freq=1.0, h_freq=12.0,
                                          baseline_correction=False, decim=1,
                                          sequences_per_selection=20, verbose=False)
        keys = SC.cue_keys(epochs, char_list)
        raw = mne.io.read_raw_edf(files[run], preload=False, verbose=False)
        chs = raw.ch_names
        st = next(c for c in chs if c.strip().lower() == "selectedtarget")
        ct = next(c for c in chs if c.strip().lower() == "currenttarget")
        d = raw.get_data(picks=[st, ct])
        s, c = np.round(d[0]).astype(int), np.round(d[1]).astype(int)
        edges = np.where((s[:-1] == 0) & (s[1:] != 0))[0] + 1
        gm = {}
        for chn in chs:
            parts = chn.strip().rsplit("_", 2)
            if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                gm[parts[0]] = (int(parts[1]), int(parts[2]))
        lab = {(r - 1) * 8 + col: l for l, (r, col) in gm.items()}
        prev, cues = 0, []
        for e in edges:
            seg = c[prev:e]
            seg = seg[seg != 0]
            cues.append(lab.get(int(np.bincount(seg).argmax())) if len(seg) else None)
            prev = e
        for k, q in zip(keys, cues):
            n += 1
            undefined += k is None
            agree += k == q
    res = {"runs": len(files), "characters": n, "y_derived_cue_equals_currenttarget": agree,
           "fraction": agree / max(n, 1), "undefined": undefined}
    print(json.dumps(res))
    return res


def run_worker(key, mode, env_extra=None):
    wt, _, script = WT[key]
    env = dict(os.environ, POSTHOC_RESULTS_ROOT=str(ROOT), **(env_extra or {}))
    args = [str(PY), str(wt / "scripts/posthoc" / script)] + mode
    print(f"== worker {key}: {' '.join(mode)}", flush=True)
    subprocess.check_call(args, cwd=wt, env=env)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    for f in ("prepare", "validate-dyn", "dry-run", "allow-heldout-eval"):
        g.add_argument(f"--{f}", action="store_true")
    a = p.parse_args()
    if a.prepare:
        prepare()
        return
    if a.validate_dyn:
        validate_dyn()
        return
    verify()
    if a.dry_run:
        run_worker("A", ["--dry-run", DRY_RUN_ID])
        run_worker("B", ["--dry-run", DRY_RUN_ID])
        return
    token = secrets.token_hex(16)
    try:
        with MARKER.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps({"tier": TIER, "token": token, **git_state(),
                                 "note": "Study D cued-target re-score: finalist, ablation rungs 0/1, T1"}) + "\n")
    except FileExistsError:
        raise SystemExit(f"Run-once marker exists, refusing to run: {MARKER}")
    run_worker("A", ["--heldout"], {"POSTHOC_RUN_TOKEN": token})
    run_worker("B", ["--heldout"], {"POSTHOC_RUN_TOKEN": token})
    A = json.loads((ROOT / "results/tables/posthoc_studyd_cue_rescore_partA_finalist_t1.json").read_text())
    B = json.loads((ROOT / "results/tables/posthoc_studyd_cue_rescore_partB_ablation.json").read_text())
    ok = A["status"] == "completed" and B["status"] == "completed"
    out = {"tier": TIER, "task": "Study D re-scoring against cued targets (post hoc correction)",
           "status": "completed" if ok else "sanity_failed_do_not_trust",
           "decision": "locked results remain confirmatory; this is a post hoc correction (author, 2026-11-29)",
           "run_once_marker": str(MARKER.relative_to(ROOT)), **git_state(),
           "code": {k: {"worktree_commit": v[1], "worker": v[2]} for k, v in WT.items()},
           "cue_definition": "majority target row/column code among target-labelled flashes per character",
           "library_versions": library_versions(),
           "parts": {"A_finalist_t1": {k: v for k, v in A.items() if k != "records_cue"},
                     "B_ablation": {k: v for k, v in B.items() if k != "records_cue"}},
           "partial_files_with_records": ["results/tables/posthoc_studyd_cue_rescore_partA_finalist_t1.json",
                                          "results/tables/posthoc_studyd_cue_rescore_partB_ablation.json"]}
    OUTPUT.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(f"wrote {OUTPUT} status={out['status']}")


if __name__ == "__main__":
    main()
