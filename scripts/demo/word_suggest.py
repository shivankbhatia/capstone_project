"""Deterministic whole-word suggester for the Neural Type demo (task W1).

Concept feature, not evaluated in the paper; used only in simulation.

Vocabulary: alphabetic whole-word tokens of the DistilGPT-2 tokenizer (token text
starts with the word-boundary marker, the rest is letters only, length >= 2),
upper-cased, plus every word of the demo preset sentences and the quick-phrase set.
Stored with its SHA-256 in prototype/demo_data/word_vocab.json.

Ranking: given the decoded text, split it into the prior text (completed words)
and the current partial word (>= 1 letter; no suggestions otherwise). Candidates
are vocabulary words that start with the partial word and are longer than it.
Each is scored by the DistilGPT-2 (revision 2290a62, local files only)
log-probability of " word " given the prior text, summed over its tokens; ties
are broken by the word. The top 4 are returned. Nothing is sampled.

Every candidate is scored exactly. The prefix is run once and its key/value
cache is reused, so each candidate only runs its own tokens.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOCAB_PATH = ROOT / "prototype/demo_data/word_vocab.json"
MODEL = "distilgpt2"
REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
TOP_K = 4
LABEL = "Word suggestions — simulated EEG; concept feature, not evaluated in the paper."
_ALPHA = re.compile(r"^[A-Za-z]+$")


def _load_model():
    import logging

    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer
    logging.getLogger("transformers").setLevel(logging.ERROR)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model.eval()
    return tok, model


def build_vocab(tokenizer, extra_words):
    words = set()
    for tid in range(len(tokenizer)):
        piece = tokenizer.convert_ids_to_tokens(tid)
        if piece.startswith("Ġ"):
            w = piece[1:]
            if len(w) >= 2 and _ALPHA.match(w):
                words.add(w.upper())
    words |= {w.upper() for w in extra_words if _ALPHA.match(w)}
    words = sorted(words)
    return {"words": words, "count": len(words),
            "sha256": hashlib.sha256("\n".join(words).encode()).hexdigest(),
            "source": f"{MODEL}@{REVISION} tokenizer: tokens starting with the word-boundary marker, letters "
                      "only, length >= 2, upper-cased; plus every word of the demo presets and quick phrases"}


def write_vocab(extra_words):
    tok, _ = _load_model()
    v = build_vocab(tok, extra_words)
    VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.write_text(json.dumps(v, indent=0, sort_keys=True) + "\n")
    return v


def split_context(text):
    """(prior text of completed words, current partial word) from the decoded text."""
    i = text.rfind(" ")
    return (text[:i + 1], text[i + 1:]) if i >= 0 else ("", text)


class WordSuggester:
    def __init__(self, vocab=None):
        import torch
        self.torch = torch
        self.tok, self.model = _load_model()
        v = vocab or json.loads(VOCAB_PATH.read_text())
        if hashlib.sha256("\n".join(v["words"]).encode()).hexdigest() != v["sha256"]:
            raise ValueError("word vocabulary hash mismatch")
        self.words = v["words"]
        self.sha256 = v["sha256"]
        self.bos = self.tok.bos_token_id or self.tok.eos_token_id
        self._cache = {}
        self._ids = {}

    def _word_ids(self, w):
        if w not in self._ids:
            self._ids[w] = self.tok.encode(" " + w.lower() + " ", add_special_tokens=False)
        return self._ids[w]

    def _prefix_ids(self, prior):
        prior = prior.rstrip().lower()
        ids = self.tok.encode(prior, add_special_tokens=False) if prior else []
        return [self.bos] + ids

    def _exact(self, prefix, cands):
        """Summed log-probability of each candidate's tokens after the prefix (batched, right-padded)."""
        torch = self.torch
        seqs = [prefix + self._word_ids(w) for w in cands]
        n = max(map(len, seqs))
        inp = torch.full((len(seqs), n), self.bos, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        tgt = torch.zeros((len(seqs), n - 1), dtype=torch.long)
        msk = torch.zeros((len(seqs), n - 1), dtype=torch.float32)
        start = len(prefix)
        for i, s in enumerate(seqs):
            inp[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
            k = len(s) - start                       # candidate tokens predicted at positions start-1 .. len-2
            tgt[i, start - 1:start - 1 + k] = torch.tensor(s[start:])
            msk[i, start - 1:start - 1 + k] = 1.0
        with torch.no_grad():
            logits = self.model(input_ids=inp, attention_mask=att).logits[:, :-1].float()
            lp = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
        return [float(v) for v in (lp * msk).sum(-1)]

    def _cached_scores(self, prefix, cands, first_lp, past):
        """Exact scores using the prefix's key/value cache: only candidate tokens 2..k are run."""
        torch = self.torch
        from transformers import DynamicCache
        out = {}
        multi = []
        for w in cands:
            ids = self._word_ids(w)
            if len(ids) == 1:
                out[w] = float(first_lp[ids[0]])
            else:
                multi.append(w)
        for i in range(0, len(multi), 256):
            batch = multi[i:i + 256]
            toks = [self._word_ids(w) for w in batch]
            n = max(len(t) for t in toks) - 1
            B, P = len(batch), len(prefix)
            inp = torch.full((B, n), self.bos, dtype=torch.long)
            att = torch.zeros((B, P + n), dtype=torch.long)
            att[:, :P] = 1
            for j, t in enumerate(toks):
                inp[j, :len(t) - 1] = torch.tensor(t[:-1])
                att[j, P:P + len(t) - 1] = 1
            cache = DynamicCache.from_legacy_cache(
                tuple((k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous()) for k, v in past))
            pos = torch.arange(P, P + n).unsqueeze(0).expand(B, -1)
            tgt = torch.zeros((B, n), dtype=torch.long)
            msk = torch.zeros((B, n), dtype=torch.float32)
            for j, t in enumerate(toks):
                tgt[j, :len(t) - 1] = torch.tensor(t[1:])
                msk[j, :len(t) - 1] = 1.0
            with torch.no_grad():
                logits = self.model(input_ids=inp, attention_mask=att, past_key_values=cache,
                                    position_ids=pos).logits.float()
                lp = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
                rest = (lp * msk).sum(-1).tolist()
            for j, (w, t) in enumerate(zip(batch, toks)):
                out[w] = float(first_lp[t[0]]) + rest[j]
        return out

    def suggest(self, text):
        """Top-4 words (upper case) for the decoded text; [] before the first letter of a word."""
        prior, partial = split_context(text.upper())
        if not partial or not _ALPHA.match(partial):
            return []
        key = (prior, partial)
        if key in self._cache:
            return list(self._cache[key])
        cands = [w for w in self.words if w.startswith(partial) and len(w) > len(partial)]
        if not cands:
            self._cache[key] = []
            return []
        prefix = self._prefix_ids(prior)
        torch = self.torch
        with torch.no_grad():
            o = self.model(input_ids=torch.tensor([prefix]), use_cache=True)
        first = torch.log_softmax(o.logits[0, -1].float(), -1)
        past = o.past_key_values.to_legacy_cache() if hasattr(o.past_key_values, "to_legacy_cache") else o.past_key_values
        scores = self._cached_scores(prefix, cands, first, past)
        best = [(scores[w], w) for w in cands]
        top = [w for _, w in sorted(best, key=lambda x: (-x[0], x[1]))[:TOP_K]]
        self._cache[key] = tuple(top)
        return list(top)
