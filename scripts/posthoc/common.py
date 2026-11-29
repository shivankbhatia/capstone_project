"""Shared provenance helpers for post hoc sensitivity analyses (tier: post_hoc_sensitivity)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIER = "post_hoc_sensitivity"
# Outputs and run-once markers always live in the main repo, even when the code
# runs from a git worktree pinned to the commit used for a locked one-shot run.
RESULTS_ROOT = Path(os.environ.get("POSTHOC_RESULTS_ROOT", ROOT))


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    def _git(root, *args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    out = {"git_hash": _git(RESULTS_ROOT, "rev-parse", "HEAD"),
           "git_dirty": bool(_git(RESULTS_ROOT, "status", "--porcelain"))}
    if ROOT.resolve() != RESULTS_ROOT.resolve():
        out["code_git_hash"] = _git(ROOT, "rev-parse", "HEAD")
        out["code_root"] = "git worktree pinned to the evaluator commit of the locked one-shot run"
    return out


def library_versions() -> dict:
    import h5py, mne, numpy, scipy, sklearn
    out = {"python": platform.python_version(), "numpy": numpy.__version__,
           "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
           "mne": mne.__version__, "h5py": h5py.__version__}
    for mod in ("pyriemann", "torch", "transformers"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover - optional
            pass
    return out


def claim_run_once_marker(name: str, note: str) -> Path:
    """Create results/tables/posthoc_<name>.started atomically; refuse if it exists."""
    marker = RESULTS_ROOT / "results/tables" / f"posthoc_{name}.started"
    try:
        with marker.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps({"tier": TIER, "note": note, **git_state()}) + "\n")
    except FileExistsError:
        raise SystemExit(f"Run-once marker exists, refusing to run: {marker}")
    return marker
