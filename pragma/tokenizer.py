"""Key / value / time tokeniser, saved to and loaded from JSON.

Numbers -> percentile buckets (+ a zero bucket); low-cardinality strings -> one token each;
high-cardinality strings (free text) -> sub-word pieces from a BPE model trained on the
training data's text values (HuggingFace `tokenizers`), as in the paper.
"""

import json
from collections import Counter

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

SPECIALS = ["[PAD]", "[MASK]", "[UNK]", "[USR]", "[EVT]"]
PAD, MASK, UNK, USR, EVT = range(5)


def softlog(t):
    """Soft log from the paper: 8*ln(1 + t/8), t in seconds."""
    return 8.0 * np.log1p(np.maximum(np.asarray(t, dtype=np.float64), 0) / 8.0)


class Tokeniser:
    def __init__(self, n_buckets=16, text_card_threshold=100, min_word_count=2,
                 bpe_vocab_size=2000, text_max_tokens=8):
        self.n_buckets = n_buckets
        self.text_card_threshold = text_card_threshold
        self.min_word_count = min_word_count      # min frequency of a BPE merge
        self.bpe_vocab_size = bpe_vocab_size
        self.text_max_tokens = text_max_tokens    # cap on sub-word pieces per text value
        self.vocab = {t: i for i, t in enumerate(SPECIALS)}
        self.kind, self.bounds = {}, {}
        self.bpe = None
        self._text_cache = {}

    # --- fitting -----------------------------------------------------------
    def _add(self, tok):
        if tok not in self.vocab:
            self.vocab[tok] = len(self.vocab)

    @staticmethod
    def _fields(user):
        for k, v, _ in user["profile"]:
            yield k, v
        for _, fields in user["events"]:
            yield from fields

    def fit(self, users):
        nums, strs = {}, {}
        for u in users:
            for k, v in self._fields(u):
                if isinstance(v, float):
                    nums.setdefault(k, []).append(v)
                else:
                    strs.setdefault(k, Counter())[v] += 1
        return self.fit_from_stats(nums, strs)

    def fit_from_stats(self, nums, strs, min_cat_count=1):
        """nums: key -> numeric values (a sample is fine); strs: key -> Counter of string values.
        Categories seen fewer than `min_cat_count` times map to [UNK]."""
        nums = {k: list(v) for k, v in nums.items()}
        text_keys = {k for k, v in strs.items() if len(v) > self.text_card_threshold}
        strs = {k: (Counter(v) if k in text_keys else Counter({s: c for s, c in v.items() if c >= min_cat_count}))
                for k, v in strs.items()}
        for k in sorted(set(nums) & set(strs)):  # mixed numbers and strings -> strings
            for v in nums.pop(k):
                strs[k][str(int(v)) if v.is_integer() else str(v)] += 1
        for k in sorted(nums):
            vals = np.array(nums[k])
            nz = vals[vals != 0]
            qs = np.linspace(0, 1, self.n_buckets + 1)[1:-1]
            self.bounds[k] = np.quantile(nz, qs).tolist() if len(nz) else []
            self.kind[k] = "num"
            self._add(f"N:{k}:zero")
            for b in range(self.n_buckets):
                self._add(f"N:{k}:b{b}")
        text_corpus = Counter()
        for k in sorted(strs):
            if k in text_keys:
                self.kind[k] = "text"
                text_corpus.update({str(s): c for s, c in strs[k].items()})
            else:
                self.kind[k] = "cat"
                for s in sorted(map(str, strs[k])):
                    self._add(f"C:{k}:{s}")
        if text_corpus:
            self._train_bpe(text_corpus)
        for k in sorted(self.kind):
            self._add(f"K:{k}")
        return self

    def _train_bpe(self, corpus):
        """Train a BPE model on text values (frequent values repeated, capped, to weight them)."""
        bpe = Tokenizer(models.BPE(unk_token="[UNK]"))
        bpe.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.BpeTrainer(vocab_size=self.bpe_vocab_size, min_frequency=self.min_word_count,
                                      special_tokens=["[UNK]"], show_progress=False)
        bpe.train_from_iterator((s for s, c in corpus.items() for _ in range(min(c, 50))), trainer)
        self.bpe = bpe
        for piece in sorted(bpe.get_vocab()):
            if piece != "[UNK]":
                self._add(f"T:{piece}")

    # --- encoding ----------------------------------------------------------
    def text_ids(self, v):
        """BPE pieces of a text value -> token ids (cached)."""
        v = str(v)
        ids = self._text_cache.get(v)
        if ids is None:
            pieces = self.bpe.encode(v).tokens if self.bpe is not None else []
            ids = [self.vocab.get(f"T:{p}", UNK) for p in pieces][: self.text_max_tokens] or [UNK]
            if len(self._text_cache) < 1_000_000:
                self._text_cache[v] = ids
        return ids

    def value_ids(self, k, v):
        kind = self.kind.get(k)
        if kind == "num" and isinstance(v, float):
            if v == 0:
                return [self.vocab[f"N:{k}:zero"]]
            b = int(np.searchsorted(self.bounds[k], v))
            return [self.vocab[f"N:{k}:b{b}"]]
        if kind == "text":
            return self.text_ids(v)
        if kind == "cat":
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            return [self.vocab.get(f"C:{k}:{v}", UNK)]
        return [UNK]

    def encode_fields(self, fields, cls_id, max_len):
        """Key repeated per value token; within-field positions restart at 0."""
        ks, vs, ps = [cls_id], [PAD], [0]
        for k, v in fields:
            kid = self.vocab.get(f"K:{k}", UNK)
            for pos, vid in enumerate(self.value_ids(k, v)):
                ks.append(kid); vs.append(vid); ps.append(pos)
        return ks[:max_len], vs[:max_len], ps[:max_len]

    def decode(self, ids):
        inv = {i: t for t, i in self.vocab.items()}
        return [inv.get(int(i), "?") for i in ids]

    # --- persistence -------------------------------------------------------
    def to_dict(self):
        return dict(n_buckets=self.n_buckets, text_card_threshold=self.text_card_threshold,
                    min_word_count=self.min_word_count, bpe_vocab_size=self.bpe_vocab_size,
                    text_max_tokens=self.text_max_tokens, vocab=self.vocab, kind=self.kind,
                    bounds=self.bounds, bpe=self.bpe.to_str() if self.bpe is not None else None)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        tok = cls(d["n_buckets"], d["text_card_threshold"], d["min_word_count"],
                  d.get("bpe_vocab_size", 2000), d.get("text_max_tokens", 8))
        tok.vocab, tok.kind, tok.bounds = d["vocab"], d["kind"], d["bounds"]
        tok.bpe = Tokenizer.from_str(d["bpe"]) if d.get("bpe") else None
        return tok
