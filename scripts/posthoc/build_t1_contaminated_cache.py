#!/usr/bin/env python3
"""T1 (post hoc sensitivity): build the 102-run Study D training cache.

The 102-run historical pool = the 83 clean RC/Train runs plus the 19 RC/Train
runs that are also in the frozen held-out manifest (the overlap whose effect we
measure). Run list comes from results/tables/classifier_protocol_audit.json.

Recipe matches the locked clean cache (data/cache/classifier_1_12_no_baseline.h5):
raw EDF -> parse_bigp3bci_edf(tmin=-0.1, tmax=0.8, 1-12 Hz, baseline off), all
channels as parsed, no artifact rejection, then fixed-RC grouping of
10 sequences x 17 flashes per character (scripts/fix_fixed_sequence_cache_indices.py).

The locked builder (scripts/build_classifier_cache.py) is NOT modified; its
helpers are imported read-only.

Modes
  --parity RUN [RUN ...]  build clean runs only into a scratch file and compare
                          bit-for-bit against the locked clean cache. Refuses
                          any held-out run. No held-out access.
  --full                  build all 102 runs. Reads labels of 19 manifest runs,
                          so it claims results/tables/posthoc_t1_cache.started first.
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

from scripts.build_classifier_cache import _condition, _metadata_array  # noqa: E402
from scripts.fix_fixed_sequence_cache_indices import fix_cache  # noqa: E402
from scripts.posthoc.common import (  # noqa: E402
    RESULTS_ROOT, TIER, claim_run_once_marker, git_state, library_versions, sha256_file,
)
from src.evaluation.classifier_protocol import load_heldout_run_ids  # noqa: E402

AUDIT = RESULTS_ROOT / "results/tables/classifier_protocol_audit.json"
MANIFEST = ROOT / "splits/heldout_manifest.json"
CLEAN_CACHE = ROOT / "data/cache/classifier_1_12_no_baseline.h5"
RAW_DIR = ROOT / "data/raw/bigP3BCI_dataset"
EPOCH_DIR = ROOT / "data/processed/StudyD"
DEFAULT_OUT = ROOT / "data/cache/posthoc_t1_contaminated_102run_1_12_no_baseline.h5"


def run_lists():
    audit = json.loads(AUDIT.read_text())
    clean = list(audit["training_pool_run_ids"])
    overlap = list(audit["existing_swlda_manifest_overlap_runs"])
    assert len(clean) == 83 and len(overlap) == 19 and not set(clean) & set(overlap)
    heldout = load_heldout_run_ids(MANIFEST)
    assert set(overlap) <= heldout and not set(clean) & heldout
    fifs = {p.name.removesuffix("-epo.fif") for p in EPOCH_DIR.glob("D_*_SE001*Train*-epo.fif")
            if not p.name.startswith("._")}
    assert fifs == set(clean) | set(overlap), "102-run pool does not match the historical glob"
    return clean, overlap


def build(run_ids, output: Path):
    from src.data.batch_preprocess import parse_bigp3bci_edf
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    raw_paths = {}
    for p in RAW_DIR.rglob("*.edf"):
        if not p.name.startswith("._"):
            raw_paths.setdefault(p.stem, p)
    total = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as h5:
        ds = {}
        for run_id in sorted(run_ids):  # same ordering as the locked builder (sorted paths)
            epochs, _, _ = parse_bigp3bci_edf(
                raw_paths[run_id], tmin=-0.1, tmax=0.8, l_freq=1.0, h_freq=12.0,
                baseline_correction=False, verbose=False,
            )
            X = epochs.get_data(copy=False).astype(np.float32, copy=False)
            y = epochs.events[:, 2].astype(np.uint8, copy=False)
            if not ds:
                nc, nt = X.shape[1:]
                channels = list(epochs.ch_names)
                h5.attrs["channels"] = ",".join(channels)
                h5.attrs["sfreq"] = float(epochs.info["sfreq"])
                h5.attrs["tmin"] = float(epochs.tmin)
                h5.attrs["tmax"] = float(epochs.tmax)
                ds["X"] = h5.create_dataset("X", (0, nc, nt), maxshape=(None, nc, nt), dtype="f4",
                                            chunks=(32, nc, nt), compression="gzip", compression_opts=1)
                for name, dt in (("y", "u1"), ("seq_idx", "i4"), ("stim_code", "i4"), ("char_idx", "i4")):
                    ds[name] = h5.create_dataset(name, (0,), maxshape=(None,), dtype=dt,
                                                 chunks=(8192,), compression="gzip")
                for name in ("subject", "run_id", "condition"):
                    ds[name] = h5.create_dataset(name, (0,), maxshape=(None,),
                                                 dtype=h5py.string_dtype("utf-8"),
                                                 chunks=(8192,), compression="gzip")
            if list(epochs.ch_names) != channels or X.shape[1:] != (nc, nt):
                raise ValueError(f"{run_id}: channel/shape mismatch")
            n = len(y)
            values = {
                "X": X, "y": y,
                "seq_idx": np.full(n, -1, np.int32), "char_idx": np.full(n, -1, np.int32),
                "stim_code": _metadata_array(epochs, "stimulus_code", -1).astype(np.int32),
                "subject": np.full(n, run_id.split("_SE", 1)[0], dtype=object),
                "run_id": np.full(n, run_id, dtype=object),
                "condition": np.full(n, _condition(run_id), dtype=object),
            }
            for name, v in values.items():
                d = ds[name]
                d.resize((total + n,) + d.shape[1:])
                d[total:total + n] = v
            total += n
            print(f"cached {run_id}: {n} epochs (total {total})", flush=True)
        h5.attrs["tier"] = TIER
        h5.attrs["training_run_count"] = len(run_ids)
        h5.attrs["source_filter"] = "1.0-12.0 Hz"
        h5.attrs["l_freq"], h5.attrs["h_freq"] = 1.0, 12.0
        h5.attrs["baseline_correction"] = False
        h5.attrs["filter_applied"] = True
        h5.attrs["manifest_sha256"] = sha256_file(MANIFEST)
    fix_cache(output, apply=True)  # 10 seq x 17 flashes grouping, as for the locked cache
    return total


def compare_with_clean(path: Path, run_ids):
    with h5py.File(path) as a, h5py.File(CLEAN_CACHE) as b:
        for key in ("channels", "sfreq", "tmin", "tmax"):
            assert a.attrs[key] == b.attrs[key], key
        b_runs = b["run_id"][:].astype(str)
        a_runs = a["run_id"][:].astype(str)
        for run_id in run_ids:
            ia, ib = np.flatnonzero(a_runs == run_id), np.flatnonzero(b_runs == run_id)
            assert len(ia) == len(ib), run_id
            for k in ("y", "stim_code", "seq_idx", "char_idx"):
                assert np.array_equal(a[k][ia], b[k][ib]), (run_id, k)
            xa, xb = a["X"][ia[0]:ia[-1] + 1], b["X"][ib[0]:ib[-1] + 1]
            print(f"{run_id}: metadata identical; X max|diff|={np.abs(xa - xb).max():.3e} "
                  f"exact={np.array_equal(xa, xb)}")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--parity", nargs="+")
    g.add_argument("--full", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    clean, overlap = run_lists()
    if a.parity:
        bad = [r for r in a.parity if r not in clean]
        if bad:
            raise SystemExit(f"parity mode accepts clean runs only: {bad}")
        if a.output is None:
            raise SystemExit("--parity requires --output (use a scratch path)")
        out = a.output
        build(a.parity, out)
        compare_with_clean(out, a.parity)
        return
    claim_run_once_marker("t1_cache", "builds 102-run cache incl. 19 manifest RC/Train runs")
    out = a.output or DEFAULT_OUT
    total = build(clean + overlap, out)
    meta = {"tier": TIER, "output": str(out), "epochs": total,
            "clean_runs": clean, "overlap_runs": overlap, **git_state(),
            "library_versions": library_versions(), "cache_sha256": sha256_file(out)}
    out.with_suffix(".provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if "runs" not in k}, indent=2))


if __name__ == "__main__":
    main()
