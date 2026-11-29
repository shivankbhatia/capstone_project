"""Study D cued-target derivation and input adapters (tier: post_hoc_sensitivity).

Cued target of a character = majority target row code (1-9) and column code
(10-17) among its target-labelled flashes (StimulusType == 1), i.e. the same
per-flash labels the classifier trains on and that both locked evaluators use
for sequence NLL. Character / sequence indices follow the locked evaluators:
metadata char_index when present (Dyn/DynBigram), else fixed RC grouping
(17 flashes x 10 sequences per character).

Adapters let the unmodified locked evaluators run on cued targets:
  KeySeq      - stands in for the e16ed22 evaluator's target string: indexing
                returns one key; slicing returns the concatenated labels, the
                same context convention the evaluator uses for vault strings.
                Missing cues are '' (scored as zero coverage by the evaluator).
  patched e16ed22 parse: the evaluator compares len(parsed_targets) with
                len(target_text) only as a guard; the adapter replaces that
                guard with a stronger one (one cue key per metadata character).
  patched e7b133c _split_target_keys: returns the explicit cue key list
                instead of re-tokenising concatenated labels (avoids EC/F2/F5
                mis-splits); for the parsed string it supplies the expected
                length (that list is only used in a length guard).
"""
from __future__ import annotations

import numpy as np


def char_seq_indices(epochs, n=None):
    md = epochs.metadata
    if md is not None and {"char_index", "sequence_in_char"}.issubset(md.columns):
        return (md["char_index"].to_numpy(dtype=np.int32),
                md["sequence_in_char"].to_numpy(dtype=np.int32))
    n = len(epochs) if n is None else n
    chars = np.arange(n, dtype=np.int32) // (17 * 10)
    seqs = ((np.arange(n, dtype=np.int32) // 17) % 10) + 1
    return chars, seqs


def cue_keys(epochs, char_list):
    """List of cued keys per character index 0..max (None where undefined)."""
    chars, _ = char_seq_indices(epochs)
    codes = epochs.metadata["stimulus_code"].to_numpy(dtype=np.int32)
    y = epochs.events[:, 2]
    keys = []
    for c in range(int(chars.max()) + 1 if len(chars) else 0):
        sel = (chars == c) & (y == 1)
        t = codes[sel]
        tr, tc = t[(t >= 1) & (t <= 9)], t[(t >= 10) & (t <= 17)]
        if not len(tr) or not len(tc):
            keys.append(None)
            continue
        r, col = int(np.bincount(tr - 1).argmax()), int(np.bincount(tc - 10).argmax())
        keys.append(str(char_list[r * 8 + col]))
    return keys


class KeySeq:
    def __init__(self, keys):
        self.keys = ["" if k is None else str(k) for k in keys]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return "".join(self.keys[i])
        return self.keys[i]


class CueText(str):
    """String carrying an explicit key list for the e7b133c tokenizer adapter."""
    def __new__(cls, keys):
        obj = super().__new__(cls, "".join("" if k is None else k for k in keys))
        obj.keys = list(keys)
        return obj
