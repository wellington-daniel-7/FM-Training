"""Key / value / time tokeniser, saved to and loaded from JSON."""

import json
from collections import Counter

import numpy as np

SPECIALS = ["[PAD]", "[MASK]", "[UNK]", "[USR]", "[EVT]"]
PAD, MASK, UNK, USR, EVT = range(5)


def softlog(t):
    """Soft log from the paper: 8*ln(1 + t/8), t in seconds."""
    return 8.0 * np.log1p(np.maximum(np.asarray(t, dtype=np.float64), 0) / 8.0)


class Tokeniser:
    def __init__(self, n_buckets=16, text_card_threshold=100, min_word_count=20):
        self.n_buckets = n_buckets
        self.text_card_threshold = text_card_threshold
        self.min_word_count = min_word_count
        self.vocab = {t: i for i, t in enumerate(SPECIALS)}
        self.kind, self.bounds, self.words = {}, {}, set()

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
        word_counts = Counter()
        for k in sorted(strs):
            if len(strs[k]) > self.text_card_threshold:
                self.kind[k] = "text"
                for s, c in strs[k].items():
                    for w in str(s).split():
                        word_counts[w] += c
            else:
                self.kind[k] = "cat"
                for s in sorted(map(str, strs[k])):
                    self._add(f"C:{k}:{s}")
        self.words = {w for w, c in word_counts.items() if c >= self.min_word_count}
        pieces = sorted({p for w in word_counts for p in self._split_word(w)})
        for p in pieces:
            self._add(f"T:{p}")
        for k in sorted(self.kind):
            self._add(f"K:{k}")
        return self

    # --- encoding ----------------------------------------------------------
    def _split_word(self, w):
        return [w] if w in self.words else [w[i:i + 3] for i in range(0, len(w), 3)]

    def value_ids(self, k, v):
        kind = self.kind.get(k)
        if kind == "num" and isinstance(v, float):
            if v == 0:
                return [self.vocab[f"N:{k}:zero"]]
            b = int(np.searchsorted(self.bounds[k], v))
            return [self.vocab[f"N:{k}:b{b}"]]
        if kind == "text":
            ids = [self.vocab.get(f"T:{p}", UNK) for w in str(v).split() for p in self._split_word(w)]
            return ids or [UNK]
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
                    min_word_count=self.min_word_count, vocab=self.vocab, kind=self.kind,
                    bounds=self.bounds, words=sorted(self.words))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        tok = cls(d["n_buckets"], d["text_card_threshold"], d["min_word_count"])
        tok.vocab, tok.kind, tok.bounds, tok.words = d["vocab"], d["kind"], d["bounds"], set(d["words"])
        return tok
