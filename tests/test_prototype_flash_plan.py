import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from run_pipeline import real_eeg_classifier_flash_stream


def test_fallback_grid_keys_are_lm_mapped_or_alphanumeric():
    with open("configs/studyd_grid_layout.json", encoding="utf-8") as file:
        layout = json.load(file)
    with open("configs/llm/special_key_map.json", encoding="utf-8") as file:
        special = json.load(file)

    keys = layout["StudyD"]["grid_map"]
    unmapped = {key for key in keys if key not in special and not key.isalnum()}

    assert unmapped == {"!", "'", "+", ",", "-", "/", ";", "=", "?", "\\"}


def test_locked_special_key_map_hash_is_unchanged():
    path = Path("configs/llm/special_key_map.json")

    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "eb1eadd6e21ab4c290611a97284a4745e9bd329ec1a9c85c2f3f70d19397088e"
    )


def test_fallback_grid_matches_processed_grid_when_available():
    fallback_path = Path("configs/studyd_grid_layout.json")
    processed_path = Path("data/processed/grid_layout.json")
    if not processed_path.exists():
        pytest.skip("processed Study D grid is unavailable in this checkout")

    fallback = json.loads(fallback_path.read_text(encoding="utf-8"))["StudyD"]
    processed = json.loads(processed_path.read_text(encoding="utf-8"))["StudyD"]

    assert fallback["grid_map"] == processed["grid_map"]


def test_real_flash_stream_preserves_epoch_stimulus_order(monkeypatch):
    import run_pipeline

    class Epochs:
        def __init__(self, codes):
            self.metadata = pd.DataFrame({
                "stimulus_code": codes,
                "char_index": [0] * len(codes),
                "sequence_in_char": [1] * len(codes),
            })

        def __len__(self):
            return len(self.metadata)

        def __getitem__(self, rows):
            return Epochs(self.metadata.iloc[list(rows)]["stimulus_code"].tolist())

        def pick(self, *_args, **_kwargs):
            return self

        def get_data(self, copy=False):
            return np.zeros((len(self.metadata), 1, 2))

    class Classifier:
        def calibrated_logits(self, values):
            return np.arange(len(values), dtype=float)

    path = "recorded-order-test.fif"
    monkeypatch.setattr(run_pipeline, "_epoch_cache", {path: Epochs([10, 1, 11])})
    monkeypatch.setattr(run_pipeline, "_adaptive_index_cache", {path: {(0, 1): np.array([0, 1, 2])}})

    flashes = real_eeg_classifier_flash_stream(path, 0, 1, Classifier(), 9, 8, 17)

    assert [flash["stimulus_code"] for flash in flashes] == [10, 1, 11]
