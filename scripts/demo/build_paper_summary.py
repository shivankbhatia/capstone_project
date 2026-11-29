#!/usr/bin/env python3
"""Export the paper's headline numbers for the demo end card (task A).

Every value is read from a result JSON; the source file, its SHA-256 and the key
path are stored next to each value so check_demo.py can re-derive them.
"""
from __future__ import annotations

import hashlib
import json
from functools import reduce
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results/tables"
OUT = ROOT / "prototype/demo_data/paper_summary.json"

# (id, file, key path, scale, label)
SPEC = {
    "study_q": {
        "label": "Study Q (36 people, prespecified test)",
        "gain": ("study_q_test_once.json",
                 ["metrics", "by_condition_and_overall", "overall", "paired_fused_minus_eeg_subject_bootstrap", "mean"]),
        "ci_low": ("study_q_test_once.json",
                   ["metrics", "by_condition_and_overall", "overall", "paired_fused_minus_eeg_subject_bootstrap", "ci95", 0]),
        "ci_high": ("study_q_test_once.json",
                    ["metrics", "by_condition_and_overall", "overall", "paired_fused_minus_eeg_subject_bootstrap", "ci95", 1]),
        "eeg_only": ("study_q_test_once.json", ["metrics", "by_condition_and_overall", "overall", "eeg_accuracy"]),
        "with_lm": ("study_q_test_once.json", ["metrics", "by_condition_and_overall", "overall", "fused_accuracy"]),
        "subjects": ("study_q_test_once.json", ["metrics", "by_condition_and_overall", "overall", "subjects"]),
    },
    "study_e": {
        "label": "Study E (8 people, prespecified replication)",
        "gain": ("eg_fusion_replication.json", ["studies", "E", "primary", "mean_difference"]),
        "ci_low": ("eg_fusion_replication.json", ["studies", "E", "primary", "ci95", 0]),
        "ci_high": ("eg_fusion_replication.json", ["studies", "E", "primary", "ci95", 1]),
        "eeg_only": ("eg_fusion_replication.json", ["studies", "E", "summary", "arms", "eeg_only", "accuracy_mean_of_subjects"]),
        "with_lm": ("eg_fusion_replication.json", ["studies", "E", "summary", "arms", "fused_tf_cue", "accuracy_mean_of_subjects"]),
        "subjects": ("eg_fusion_replication.json", ["studies", "E", "summary", "subjects"]),
    },
    "study_g": {
        "label": "Study G (20 people, prespecified replication)",
        "gain": ("eg_fusion_replication.json", ["studies", "G", "primary", "mean_difference"]),
        "ci_low": ("eg_fusion_replication.json", ["studies", "G", "primary", "ci95", 0]),
        "ci_high": ("eg_fusion_replication.json", ["studies", "G", "primary", "ci95", 1]),
        "eeg_only": ("eg_fusion_replication.json", ["studies", "G", "summary", "arms", "eeg_only", "accuracy_mean_of_subjects"]),
        "with_lm": ("eg_fusion_replication.json", ["studies", "G", "summary", "arms", "fused_tf_cue", "accuracy_mean_of_subjects"]),
        "subjects": ("eg_fusion_replication.json", ["studies", "G", "summary", "subjects"]),
    },
    "study_d_m0": {
        "label": "Study D (17 people, locked held-out runs)",
        "eeg_only": ("classifier_manifest_eval.json", ["summaries", "M0", "overall", "eeg_accuracy"]),
        "with_lm": ("classifier_manifest_eval.json", ["summaries", "M0", "overall", "fused_accuracy"]),
        "characters": ("classifier_manifest_eval.json", ["summaries", "M0", "overall", "characters"]),
    },
}
PERCENT = {"gain", "ci_low", "ci_high", "eeg_only", "with_lm"}
NOTES = {
    "study_q": "Fusion gain, locked reference, alpha = 0.1; mean per-person difference with 95% CI.",
    "study_e": "Fusion gain against cued targets, alpha = 0.1; locked before evaluation.",
    "study_g": "Fusion gain against cued targets, alpha = 0.1; locked before evaluation.",
    "study_d_m0": "M0 classifier, alpha = 0.1, dynamic stopping; locked reference.",
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def get(path):
    f, keys = path
    return reduce(lambda d, k: d[k], keys, json.loads((T / f).read_text()))


def build():
    out = {"caveat": "Offline replay of recorded EEG; not a live user.", "items": {}, "sources": {}}
    for sid, spec in SPEC.items():
        item = {"label": spec["label"], "note": NOTES[sid], "values": {}, "paths": {}}
        for k, path in spec.items():
            if k == "label":
                continue
            v = get(path)
            item["values"][k] = round(100 * v, 2) if k in PERCENT else v
            item["paths"][k] = {"file": f"results/tables/{path[0]}", "keys": path[1],
                                "scale": 100 if k in PERCENT else 1}
            out["sources"][f"results/tables/{path[0]}"] = sha(T / path[0])
        out["items"][sid] = item
    return out


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = build()
    OUT.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    for sid, it in data["items"].items():
        print(sid, it["values"])


if __name__ == "__main__":
    main()
