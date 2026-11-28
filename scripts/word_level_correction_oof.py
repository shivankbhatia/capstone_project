#!/usr/bin/env python3
"""Retroactive word-level correction on clean-pool nested OOF M0 logits (demo track, exploratory).

n-best EEG hypotheses per word rescored by LM: log P_EEG + beta * log P_LM. No word length, no vocabulary.
beta chosen leave-one-subject-out over words.
"""
import gc
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.sequence_scoring import SequentialDecoder, aggregate_flash_logits  # noqa: E402
from src.models.llm_predictor import LLMPredictor  # noqa: E402

BETAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]


def load_grid():
    g = json.loads((ROOT / "configs/studyd_grid_layout.json").read_text())["StudyD"]
    keys = [None] * (g["n_rows"] * g["n_cols"])
    for key, (r, c) in g["grid_map"].items():
        keys[(r - 1) * g["n_cols"] + (c - 1)] = key
    return keys


def character_posteriors(logits, meta, policy, tau=0.80, min_seq=2, max_seq=10):
    seqs = {}
    for i, (run, ch, sq) in enumerate(zip(meta["run_id"], meta["char_idx"], meta["seq_idx"])):
        if ch >= 0 and sq >= 0:
            seqs.setdefault((str(run), int(ch), int(sq)), []).append(i)
    per_char = {}
    for (run, ch, sq), rows in seqs.items():
        ix = np.asarray(rows)
        if len(ix) != 17:
            continue
        ev = aggregate_flash_logits(logits[ix], meta["stim_code"][ix])
        t = meta["stim_code"][ix][meta["y"][ix] == 1]
        tr, tc = t[(t >= 1) & (t <= 9)], t[(t >= 10) & (t <= 17)]
        if ev is None or not len(tr) or not len(tc):
            continue
        per_char.setdefault((run, ch), []).append(
            (sq, ev, int(np.bincount(tr - 1, minlength=9).argmax()), int(np.bincount(tc - 10, minlength=8).argmax())))
    out = {}
    for (run, ch), items in per_char.items():
        items.sort(key=lambda x: x[0])
        tr, tc = items[0][2], items[0][3]
        row, col, used = np.zeros(9), np.zeros(8), 0
        dec = SequentialDecoder(72, tau=tau, min_sequences=min_seq, max_sequences=max_seq)
        for _, ev, r, c in items:
            if (r, c) != (tr, tc):
                continue
            row += np.log(np.clip(ev.row, 1e-12, 1.0))
            col += np.log(np.clip(ev.column, 1e-12, 1.0))
            used += 1
            if policy == "locked":
                _, stopped = dec.add(ev.grid)
                if stopped or used >= max_seq:
                    break
        lp = (row[:, None] + col[None, :]).ravel()
        out[(run, ch)] = (lp - np.logaddexp.reduce(lp), tr * 8 + tc)
    return out


def build_words(post):
    runs = {}
    for (run, ch), (lp, truth) in post.items():
        runs.setdefault(run, []).append((ch, lp, truth))
    words = []
    for run, items in sorted(runs.items()):
        items.sort(key=lambda x: x[0])
        words.append({"run": run, "subject": run.split("_SE", 1)[0],
                      "lps": np.stack([x[1] for x in items]), "truth": [x[2] for x in items]})
    return words


def nbest(lps, alnum_idx, k, beam, n_best):
    hyps = [(0.0, ())]
    for lp in lps:
        cand = alnum_idx[np.argsort(lp[alnum_idx])[::-1][:k]]
        hyps = sorted(((s + lp[j], h + (int(j),)) for s, h in hyps for j in cand),
                      key=lambda x: -x[0])[:beam]
    return hyps[:n_best]


def paired(a, b, seed=0, n_boot=10000):
    d = np.asarray(a, float) - np.asarray(b, float)
    boots = np.random.default_rng(seed).choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    p = float(wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    return {"n_subjects": len(d), "mean_difference": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wilcoxon_p": p, "better": int((d > 0).sum()), "tied": int((d == 0).sum()), "worse": int((d < 0).sum())}


FORMATS = {"plain": lambda s: s, "space": lambda s: " " + s, "title": lambda s: s.capitalize()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=ROOT / "results/tables/classifier_nested_calibration_scores.npz")
    ap.add_argument("--meta", type=Path, default=ROOT / "results/tables/classifier_m2_inner_scores.npz")
    ap.add_argument("--policy", choices=("full", "locked"), default="full")
    ap.add_argument("--models", nargs="+", default=["distilgpt2"])
    ap.add_argument("--lm-formats", nargs="+", choices=tuple(FORMATS), default=["plain"])
    ap.add_argument("--allow-download", action="store_true", help="allow fetching models not cached locally")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--beam", type=int, default=200)
    ap.add_argument("--n-best", type=int, default=100)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--debug", type=int, default=0)
    a = ap.parse_args()

    keys = load_grid()
    alnum = np.array([i for i, k in enumerate(keys) if len(k) == 1 and k.isalnum()])
    m_npz = np.load(a.meta, allow_pickle=True)
    meta = {k: m_npz[k] for k in ("y", "run_id", "stim_code", "char_idx", "seq_idx")}
    logits = np.load(a.scores)["M0_calibrated"]
    assert len(logits) == len(meta["y"]), "score/metadata length mismatch"
    words = build_words(character_posteriors(logits, meta, a.policy))
    raw_char = np.mean([int(lp.argmax()) == t for w in words for lp, t in zip(w["lps"], w["truth"])])
    print(f"words={len(words)} raw character accuracy={raw_char:.4f} (expect about .79-.82)", flush=True)

    # n-best hypotheses from EEG only (shared by every LM configuration)
    for w in words:
        w["raw"] = tuple(int(lp.argmax()) for lp in w["lps"])
        w["eligible"] = all(len(keys[j]) == 1 and keys[j].isalnum() for j in w["raw"])
        if w["eligible"]:
            hyps = nbest(w["lps"], alnum, a.k, a.beam, a.n_best)
            w["hyps"] = [h for _, h in hyps]
            w["eeg"] = np.array([s for s, _ in hyps])
            w["lm"] = {}
    eligible = [w for w in words if w["eligible"]]
    truth_in_nbest = sum(any(list(h) == w["truth"] for h in w["hyps"]) for w in eligible)

    cfgs = [(m, f) for m in a.models for f in a.lm_formats]
    for model_name in a.models:
        lm = LLMPredictor(np.array(keys).reshape(9, 8), model_name=model_name,
                          local_files_only=not a.allow_download)
        for fmt in a.lm_formats:
            for w in eligible:
                strings = [FORMATS[fmt]("".join(keys[j].lower() for j in h)) for h in w["hyps"]]
                w["lm"][(model_name, fmt)] = lm._continuation_log_probabilities("", strings)
            print(f"scored {model_name} / {fmt}", flush=True)
        del lm
        gc.collect()
    if a.debug:
        cfg0 = cfgs[0]
        print("distinct truth words:", sorted({"".join(keys[j] for j in w["truth"]) for w in words}))
        for w in eligible[:a.debug]:
            lm_s = w["lm"][cfg0]
            order = np.argsort(-lm_s)
            truth_rank = next((int(np.flatnonzero(order == i)[0]) for i, h in enumerate(w["hyps"])
                               if list(h) == w["truth"]), None)
            top = [("".join(keys[j].lower() for j in w["hyps"][i]), round(float(lm_s[i]), 1),
                    round(float(w["eeg"][i]), 1)) for i in order[:3]]
            print(w["run"], "truth:", "".join(keys[j] for j in w["truth"]),
                  "raw:", "".join(keys[j] for j in w["raw"]),
                  "truth LM rank:", truth_rank, "LM top3 (str, lm, eeg):", top)

    def chosen(w, cfg, beta):
        if not w["eligible"]:
            return w["raw"]
        return w["hyps"][int(np.argmax(w["eeg"] + beta * w["lm"][cfg]))]

    def correct(w, hyp):
        return int(list(hyp) == w["truth"])

    C = np.zeros((len(words), len(cfgs), len(BETAS)), dtype=np.int8)
    for wi, w in enumerate(words):
        for ci, cfg in enumerate(cfgs):
            for bi, b in enumerate(BETAS):
                C[wi, ci, bi] = correct(w, chosen(w, cfg, b))
    raw_ok = np.array([correct(w, w["raw"]) for w in words])

    lm_only = {f"{m}|{f}": int(sum(
        list(w["hyps"][int(np.argmax(w["lm"][(m, f)]))]) == w["truth"] for w in eligible)) for m, f in cfgs}
    grid = {f"{m}|{f}": {str(b): float(C[:, ci, bi].mean()) for bi, b in enumerate(BETAS)}
            for ci, (m, f) in enumerate(cfgs)}

    subjects = sorted({w["subject"] for w in words})
    subj_arr = np.array([w["subject"] for w in words])
    selected, rows = {}, []
    for s in subjects:
        totals = C[subj_arr != s].sum(axis=0)
        ci, bi = max(((c, b) for c in range(len(cfgs)) for b in range(len(BETAS))),
                     key=lambda cb: (totals[cb], -cb[1], -cb[0]))
        selected[s] = {"model": cfgs[ci][0], "format": cfgs[ci][1], "beta": BETAS[bi]}
        for wi in np.flatnonzero(subj_arr == s):
            w = words[wi]
            hyp = chosen(w, cfgs[ci], BETAS[bi])
            rows.append({"subject": s, "raw": int(raw_ok[wi]), "cor": int(C[wi, ci, bi]),
                         "raw_chars": float(np.mean([r == t for r, t in zip(w["raw"], w["truth"])])),
                         "cor_chars": float(np.mean([h == t for h, t in zip(hyp, w["truth"])]))})
    n_raw = sum(r["raw"] for r in rows)
    fixed = sum(r["cor"] and not r["raw"] for r in rows)
    harmed = sum(r["raw"] and not r["cor"] for r in rows)
    per_subject = {s: (float(np.mean([r["raw"] for r in rows if r["subject"] == s])),
                       float(np.mean([r["cor"] for r in rows if r["subject"] == s]))) for s in subjects}
    out = {"exploratory": True, "policy": a.policy, "words": len(words), "eligible_words": len(eligible),
           "truth_in_nbest": truth_in_nbest, "lm_only_picks_truth": lm_only,
           "raw_word_accuracy": n_raw / len(rows),
           "corrected_word_accuracy": sum(r["cor"] for r in rows) / len(rows),
           "raw_char_accuracy": float(np.mean([r["raw_chars"] for r in rows])),
           "corrected_char_accuracy": float(np.mean([r["cor_chars"] for r in rows])),
           "fixed": int(fixed), "harmed": int(harmed),
           "harm_fraction_of_raw_correct": harmed / max(n_raw, 1),
           "word_accuracy_grid_all_words": grid, "loso_selected": selected,
           "paired_word_accuracy": paired([v[1] for v in per_subject.values()],
                                          [v[0] for v in per_subject.values()]),
           "settings": {"models": a.models, "formats": a.lm_formats, "k": a.k, "beam": a.beam,
                        "n_best": a.n_best, "betas": BETAS}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k not in ("loso_selected", "word_accuracy_grid_all_words")}, indent=2))


if __name__ == "__main__":
    main()