"""Simulated EEG for the Neural Type demo (task B).

Per-flash scores are drawn from the empirical calibrated M0 flash-score
distributions of the Study D clean training pool (run-grouped OOF logits,
``M0_calibrated`` in results/tables/classifier_nested_calibration_scores.npz,
labels from data/cache/classifier_epochs.h5; no held-out run is involved).
Target flashes draw from the target pool, non-target flashes from the
non-target pool, with a fixed seed per (message, character, sequence).

Decoding is the arithmetic of the locked Study D evaluator used for the recorded
replays: row/column softmax per sequence, log-domain accumulation, fixed
language prior applied once (BayesianFusionEngine), tau = .80, min 2, max 10.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
POOLS = ROOT / "prototype/demo_data/sim_score_pools.npz"
LABEL = "Simulated EEG (scores sampled from recorded Study D distributions)"
POLICY = {"tau": 0.8, "min_sequences": 2, "max_sequences": 10}
ALPHAS = {"eeg_only": 0.0, "lm": 0.1, "lm_085": 0.85}
N_ROWS, N_COLS = 9, 8


def build_pools():
    import h5py
    scores = ROOT / "results/tables/classifier_nested_calibration_scores.npz"
    cache = ROOT / "data/cache/classifier_epochs.h5"
    with np.load(scores) as d:
        z = d["M0_calibrated"].astype(np.float64)
    with h5py.File(cache, "r") as h5:
        y = h5["y"][:].astype(int)
        ci = h5["char_idx"][:].astype(int)
    keep = (ci >= 0) & np.isfinite(z)
    POOLS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(POOLS, target=np.sort(z[keep & (y == 1)]), nontarget=np.sort(z[keep & (y == 0)]))
    return {"scores_file": str(scores.relative_to(ROOT)), "scores_sha256": _sha(scores),
            "label_cache": str(cache.relative_to(ROOT)), "field": "M0_calibrated",
            "n_target": int((keep & (y == 1)).sum()), "n_nontarget": int((keep & (y == 0)).sum())}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_pools():
    with np.load(POOLS) as d:
        return d["target"], d["nontarget"]


def rng_for(message, char_idx, sequence, seed=0):
    digest = hashlib.sha256(f"{seed}|{message}|{char_idx}|{sequence}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def text_to_keys(message, char_list):
    keys = []
    for ch in message:
        k = "Sp" if ch == " " else "Prd" if ch == "." else ch.upper()
        if k not in char_list:
            raise ValueError(f"{ch!r} is not on the Study D keyboard")
        keys.append(k)
    return keys


def topk(vec, char_list, k=5):
    idx = sorted(range(len(vec)), key=lambda i: (-float(vec[i]), i))[:k]
    return [{"key": str(char_list[i]), "p": round(float(vec[i]), 4)} for i in idx]


def lit_keys(code, char_list):
    if 1 <= code <= N_ROWS:
        return [str(k) for k in char_list[(code - 1) * N_COLS:code * N_COLS]]
    return [str(char_list[r * N_COLS + code - N_ROWS - 1]) for r in range(N_ROWS)]


def simulate(message, char_list, prior_fn, pools, seed=0, alphas=ALPHAS, detail=True):
    """Return per-character traces in the same schema as the recorded replays.

    prior_fn(context_text) -> next-key prior (teacher-forced intended text).
    """
    from src.models.fusion import BayesianFusionEngine
    target_pool, nontarget_pool = pools
    keys = text_to_keys(message, char_list)
    chars = []
    for ci, key in enumerate(keys):
        tidx = char_list.index(key)
        tr, tc = divmod(tidx, N_COLS)
        tcodes = {tr + 1, N_ROWS + tc + 1}
        seq_lp, seq_flashes = [], []
        for s in range(1, POLICY["max_sequences"] + 1):
            rng = rng_for(message, ci, s, seed)
            order = rng.permutation(np.arange(1, N_ROWS + N_COLS + 1))
            rows, cols, flashes = np.zeros(N_ROWS), np.zeros(N_COLS), []
            for code in order:
                pool = target_pool if code in tcodes else nontarget_pool
                v = float(pool[rng.integers(len(pool))])
                if code <= N_ROWS:
                    rows[code - 1] += v
                else:
                    cols[code - N_ROWS - 1] += v
                if detail:
                    flashes.append({"code": int(code), "keys": lit_keys(int(code), char_list),
                                    "p": round(1 / (1 + np.exp(-v)), 4)})
            p = np.outer(softmax(rows), softmax(cols)).ravel()
            seq_lp.append(np.log(np.clip(p, 1e-9, 1.0)))
            seq_flashes.append(flashes)
        context = message[:ci]
        prior = prior_fn(context) if any(a > 0 for a in alphas.values()) else None
        arms, max_stop = {}, 0
        for arm, alpha in alphas.items():
            engine = BayesianFusionEngine(len(char_list), mode="fixed", base_alpha=alpha)
            state = (np.array(engine.get_initial_log_bias(prior), dtype=float)
                     if alpha > 0 else np.zeros(len(char_list)))
            posts, stop = [], None
            for n, lp in enumerate(seq_lp, 1):
                state = state + lp
                post = softmax(state)
                if detail:
                    posts.append(topk(post, char_list))
                if n >= POLICY["min_sequences"] and post.max() >= POLICY["tau"]:
                    stop = n
                    break
            hit = stop is not None
            stop = stop or POLICY["max_sequences"]
            post = softmax(state)
            dec = int(post.argmax())
            arms[arm] = {"alpha": alpha, "posterior_top5": posts, "stop": stop,
                         "decision": str(char_list[dec]), "confidence": round(float(post.max()), 4),
                         "correct": dec == tidx, "threshold_reached": hit}
            max_stop = max(max_stop, stop)
        rec = {"char_idx": ci, "target": key, "zero_coverage": False, "arms": arms}
        if detail:
            rec["sequences"] = seq_flashes[:max_stop]
            rec["prior_top5"] = topk(prior, char_list) if prior is not None else []
        chars.append(rec)
    return chars


def summary(chars):
    out = {"characters": len(chars), "zero_coverage": 0}
    for arm in chars[0]["arms"] if chars else []:
        out[arm] = {"correct": sum(c["arms"][arm]["correct"] for c in chars),
                    "sequences": sum(c["arms"][arm]["stop"] for c in chars)}
    return out


def payload(message, chars, seed, title, pools_meta=None):
    return {"kind": "simulation", "label": LABEL, "title": title, "message": message, "seed": seed,
            "characters": chars, "summary": summary(chars), "policy": POLICY,
            "alphas": ALPHAS, "pools": pools_meta}


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True) + "\n"


# --------------------------------------------------------------------------
# Quick phrases (concept feature, not evaluated in the paper)
# --------------------------------------------------------------------------
PHRASE_LABEL = ("Quick phrases — generic AAC set, not personalised; "
                "concept feature, not evaluated in the paper.")
QUICK_PHRASES = {
    "shown": [
        {"id": "water", "icon": "💧", "text": "I NEED WATER"},
        {"id": "nurse", "icon": "🔔", "text": "CALL THE NURSE"},
        {"id": "pain", "icon": "😣", "text": "I AM IN PAIN"},
        {"id": "move", "icon": "🛏", "text": "PLEASE MOVE ME"},
        {"id": "yes", "icon": "✔", "text": "YES"},
        {"id": "no", "icon": "✖", "text": "NO"},
    ],
    "available": ["THANK YOU", "WAIT", "I AM COLD", "TURN OFF THE LIGHT", "I LOVE YOU", "START AGAIN"],
}
N_PHRASE = 6


def phrase_plan(text, phrases=None):
    """Spell the shortest intended prefix that matches only this shown phrase, then select it."""
    phrases = phrases or QUICK_PHRASES["shown"]
    j = next(i for i, p in enumerate(phrases) if p["text"] == text)
    n = 1
    while sum(p["text"].startswith(text[:n]) for p in phrases) > 1:
        n += 1
    return [("key", ch) for ch in text[:n]] + [("phrase", j)]


def _phrase_lit(code, char_list):
    """Keys lit by one code in the 10-row phrase grid (rows 1-9 letters, row 10 phrases; cols 11-18)."""
    if 1 <= code <= N_ROWS:
        return [str(k) for k in char_list[(code - 1) * N_COLS:code * N_COLS]]
    if code == N_ROWS + 1:
        return [f"phrase:{j}" for j in range(N_PHRASE)]
    col = code - N_ROWS - 2
    return [str(char_list[r * N_COLS + col]) for r in range(N_ROWS)] + ([f"phrase:{col}"] if col < N_PHRASE else [])


def simulate_phrases(message, plan, char_list, prior_fn, pools, seed=0, alphas=ALPHAS):
    """Letters + a 10th flash row of 6 quick phrases (78 selectable cells, 18 flashes per sequence).

    Same sampler and stopping as simulate(). Prior: the LM prior on the 72 keys
    (teacher-forced intended text), scaled to 72/78 of the mass; each phrase cell
    gets the uniform share 1/78. Fusion: BayesianFusionEngine(78, fixed alpha).
    """
    from src.models.fusion import BayesianFusionEngine
    target_pool, nontarget_pool = pools
    n_rows, n_cells = N_ROWS + 1, len(char_list) + N_PHRASE
    cell_of = [r * N_COLS + c for r in range(N_ROWS) for c in range(N_COLS)] + \
              [N_ROWS * N_COLS + j for j in range(N_PHRASE)]          # flat index in the 10x8 grid
    labels = [str(k) for k in char_list] + [f"phrase:{j}" for j in range(N_PHRASE)]
    chars, typed = [], ""
    for ci, (kind, val) in enumerate(plan):
        key = (("Sp" if val == " " else "Prd" if val == "." else val) if kind == "key" else f"phrase:{val}")
        tidx = labels.index(key)
        tr, tc = divmod(cell_of[tidx], N_COLS)
        tcodes = {tr + 1, n_rows + tc + 1}
        seq_lp, seq_flashes = [], []
        for s in range(1, POLICY["max_sequences"] + 1):
            rng = rng_for(f"{message}#quick-phrases", ci, s, seed)
            order = rng.permutation(np.arange(1, n_rows + N_COLS + 1))
            rows, cols, flashes = np.zeros(n_rows), np.zeros(N_COLS), []
            for code in order:
                v = float((target_pool if code in tcodes else nontarget_pool)[
                    rng.integers(len(target_pool if code in tcodes else nontarget_pool))])
                if code <= n_rows:
                    rows[code - 1] += v
                else:
                    cols[code - n_rows - 1] += v
                flashes.append({"code": int(code), "keys": _phrase_lit(int(code), char_list),
                                "p": round(1 / (1 + np.exp(-v)), 4)})
            grid = np.outer(softmax(rows), softmax(cols)).ravel()[cell_of]
            grid = grid / grid.sum()
            seq_lp.append(np.log(np.clip(grid, 1e-9, 1.0)))
            seq_flashes.append(flashes)
        lm = np.asarray(prior_fn(typed), dtype=float)
        prior = np.concatenate([lm * len(char_list) / n_cells, np.full(N_PHRASE, 1.0 / n_cells)])
        arms, max_stop = {}, 0
        for arm, alpha in alphas.items():
            engine = BayesianFusionEngine(n_cells, mode="fixed", base_alpha=alpha)
            state = (np.array(engine.get_initial_log_bias(prior), dtype=float) if alpha > 0 else np.zeros(n_cells))
            posts, stop = [], None
            for n, lp in enumerate(seq_lp, 1):
                state = state + lp
                post = softmax(state)
                posts.append(topk(post, labels))
                if n >= POLICY["min_sequences"] and post.max() >= POLICY["tau"]:
                    stop = n
                    break
            hit = stop is not None
            stop = stop or POLICY["max_sequences"]
            post = softmax(state)
            dec = int(post.argmax())
            arms[arm] = {"alpha": alpha, "posterior_top5": posts, "stop": stop, "decision": labels[dec],
                         "confidence": round(float(post.max()), 4), "correct": dec == tidx,
                         "threshold_reached": hit}
            max_stop = max(max_stop, stop)
        chars.append({"char_idx": ci, "target": key, "zero_coverage": False, "arms": arms,
                      "sequences": seq_flashes[:max_stop],
                      "prior_top5": topk(prior, labels)})
        typed = QUICK_PHRASES["shown"][val]["text"] if kind == "phrase" else typed + val
    return chars


# --------------------------------------------------------------------------
# Word completion (concept feature, not evaluated in the paper)
# --------------------------------------------------------------------------
WC_LABEL = "Word suggestions — simulated EEG; concept feature, not evaluated in the paper."
WC_ARMS = {"eeg_only": (0.0, False), "lm": (0.1, False), "lm_wc": (0.1, True)}
WC_USER_POLICY = (
    "Simulated user (fixed): if the intended current word is among the 4 suggestions, the target is that "
    "suggestion cell; otherwise the target is the next intended character. Selecting a suggestion replaces the "
    "partial word with the suggested word plus a space. Errors are kept (no undo). After each selection the "
    "user moves on through the intended text by the intended action (one character, or to the end of the "
    "word and its space). A wrongly selected control key (Bs, Tab, ...) types nothing. Prior context = the "
    "decoded text so far (not teacher-forced).")
N_SUGG = 4


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _wolpaw_bits(n, p):
    bits = np.log2(n)
    if p > 0:
        bits += p * np.log2(p)
    if p < 1:
        bits += (1 - p) * np.log2((1 - p) / (n - 1))
    return max(0.0, float(bits))


def _key_of(ch):
    return "Sp" if ch == " " else "Prd" if ch == "." else ch


def _apply(decoded, key):
    """Text after one selection. Control keys (Bs, Tab, PgDn, ...) type nothing here: a wrong one is a
    wasted selection (counted as an error), not literal text and not an edit of earlier text."""
    if key.startswith("sugg:"):
        i = decoded.rfind(" ")
        return decoded[:i + 1] + key[5:] + " "
    if key == "Sp":
        return decoded + " "
    if key == "Prd":
        return decoded + "."
    return decoded + key if len(key) == 1 else decoded


def simulate_wc_track(message, char_list, prior_fn, suggest_fn, pools, arm, seed=0, soa_ms=125):
    """One arm's selection track. Letter-only arms use the letter simulator's seeds, grid and flash order."""
    from src.models.fusion import BayesianFusionEngine
    alpha, use_sugg = WC_ARMS[arm]
    target_pool, nontarget_pool = pools
    letters = [str(k) for k in char_list]
    sels, decoded, p, i = [], "", 0, 0
    while p < len(message):
        sugg = suggest_fn(decoded)[:N_SUGG] if use_sugg else []
        k = len(sugg)
        ws = message.rfind(" ", 0, p) + 1
        we = message.find(" ", p)
        we = len(message) if we < 0 else we
        word = message[ws:we]
        if k and word in sugg:
            target, advance = f"sugg:{word}", min(we + 1, len(message))
        else:
            target, advance = _key_of(message[p]), p + 1
        labels = letters + [f"sugg:{w}" for w in sugg]
        n_rows = N_ROWS + (1 if k else 0)
        cell_of = [r * N_COLS + c for r in range(N_ROWS) for c in range(N_COLS)] + [N_ROWS * N_COLS + j for j in range(k)]
        tidx = labels.index(target)
        tr, tc = divmod(cell_of[tidx], N_COLS)
        tcodes = {tr + 1, n_rows + tc + 1}

        def lit(code):
            if 1 <= code <= N_ROWS:
                return letters[(code - 1) * N_COLS:code * N_COLS]
            if k and code == N_ROWS + 1:
                return [f"sugg:{w}" for w in sugg]
            col = code - n_rows - 1
            return [letters[r * N_COLS + col] for r in range(N_ROWS)] + ([f"sugg:{sugg[col]}"] if col < k else [])

        seq_lp, seq_flashes = [], []
        for s in range(1, POLICY["max_sequences"] + 1):
            rng = rng_for(message, i, s, seed)
            order = rng.permutation(np.arange(1, n_rows + N_COLS + 1))
            rows, cols, flashes = np.zeros(n_rows), np.zeros(N_COLS), []
            for code in order:
                pool = target_pool if code in tcodes else nontarget_pool
                v = float(pool[rng.integers(len(pool))])
                if code <= n_rows:
                    rows[code - 1] += v
                else:
                    cols[code - n_rows - 1] += v
                flashes.append({"code": int(code), "keys": lit(int(code)), "p": round(1 / (1 + np.exp(-v)), 4)})
            grid = np.outer(softmax(rows), softmax(cols)).ravel()[cell_of]
            grid = grid / grid.sum()
            seq_lp.append(np.log(np.clip(grid, 1e-9, 1.0)))
            seq_flashes.append(flashes)
        n_cells = len(labels)
        if alpha > 0:
            lm = np.asarray(prior_fn(decoded), dtype=float)
            prior = np.concatenate([lm * len(letters) / n_cells, np.full(k, 1.0 / n_cells)])
            state = np.array(BayesianFusionEngine(n_cells, mode="fixed", base_alpha=alpha).get_initial_log_bias(prior),
                             dtype=float)
        else:
            prior, state = None, np.zeros(n_cells)
        posts, stop = [], None
        for n, lp in enumerate(seq_lp, 1):
            state = state + lp
            post = softmax(state)
            posts.append(topk(post, labels))
            if n >= POLICY["min_sequences"] and post.max() >= POLICY["tau"]:
                stop = n
                break
        hit = stop is not None
        stop = stop or POLICY["max_sequences"]
        post = softmax(state)
        dec = labels[int(post.argmax())]
        decoded = _apply(decoded, dec)
        sels.append({"char_idx": i, "target": target, "zero_coverage": False, "suggestions": sugg,
                     "n_cells": n_cells, "sequences": seq_flashes[:stop],
                     "prior_top5": topk(prior, labels) if prior is not None else [],
                     "text_after": decoded,
                     "arms": {arm: {"alpha": alpha, "posterior_top5": posts, "stop": stop, "decision": dec,
                                    "confidence": round(float(post.max()), 4), "correct": dec == target,
                                    "threshold_reached": hit}}})
        p, i = advance, i + 1
    return sels, wc_metrics(message, sels, arm, soa_ms)


def wc_metrics(message, sels, arm, soa_ms=125):
    final = sels[-1]["text_after"].rstrip() if sels else ""
    n_sel = len(sels)
    correct = sum(s["arms"][arm]["correct"] for s in sels)
    flashes = sum(len(q) for s in sels for q in s["sequences"][:s["arms"][arm]["stop"]])
    minutes = flashes * soa_ms / 60000
    p_sel = correct / n_sel if n_sel else 0.0
    bits = sum(_wolpaw_bits(s["n_cells"], p_sel) for s in sels)
    return {"final_text": final, "selections": n_sel, "correct_selections": correct,
            "letter_selections": sum(not s["arms"][arm]["decision"].startswith("sugg:") for s in sels),
            "suggestion_selections": sum(s["arms"][arm]["decision"].startswith("sugg:") for s in sels),
            "char_accuracy": round(100 * max(0.0, 1 - _levenshtein(final, message) / len(message)), 2),
            "sequences": sum(s["arms"][arm]["stop"] for s in sels), "flashes": flashes,
            "recording_ms": flashes * soa_ms,
            "chars_per_min": round(len(final) / minutes, 2) if minutes else 0.0,
            "itr_bits_per_min": round(bits / minutes, 2) if minutes else 0.0,
            "keystroke_savings": round(1 - n_sel / len(message), 4)}


WC_METRIC_DEFS = {
    "selections": "number of selections made",
    "char_accuracy": "100 * max(0, 1 - Levenshtein(final text, intended) / len(intended))",
    "sequences": "sum of sequences used",
    "recording_ms": "recorded flashes x 125 ms (feedback pauses excluded)",
    "chars_per_min": "characters in the final text / recording minutes",
    "itr_bits_per_min": "sum over selections of Wolpaw bits(N = selectable cells at that selection, P = arm's "
                        "fraction of correct selections) / recording minutes",
    "keystroke_savings": "1 - selections / characters of the intended text",
}


def simulate_wc(message, char_list, prior_fn, suggest_fn, pools, seed=0):
    tracks, metrics = {}, {}
    for arm in WC_ARMS:
        tracks[arm], metrics[arm] = simulate_wc_track(message, char_list, prior_fn, suggest_fn, pools, arm, seed)
    return tracks, metrics


def wc_payload(message, tracks, metrics, seed, title, pools_meta=None, vocab_sha=None):
    return {"kind": "simulation", "word_completion": True, "label": LABEL, "wc_label": WC_LABEL,
            "title": title, "message": message, "seed": seed, "policy": POLICY, "user_policy": WC_USER_POLICY,
            "arms": {a: {"alpha": v[0], "suggestions": v[1]} for a, v in WC_ARMS.items()},
            "tracks": tracks, "metrics": metrics, "metric_definitions": WC_METRIC_DEFS,
            "characters": [], "pools": pools_meta, "word_vocab_sha256": vocab_sha,
            "predictor": "current full-continuation predictor (src/models/llm_predictor.py)",
            "suggester": "scripts/demo/word_suggest.py (DistilGPT-2 2290a62 whole-word log-probability, top 4)",
            "prior_note": "letters: LM prior scaled to 72/(72+k); each of the k suggestion cells 1/(72+k)"}
