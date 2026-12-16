"""Checks for packed varlen attention, the PRAGMA forward pass, BPE and Muon."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pragma.model import Pragma, pack_lengths, varlen_attention  # noqa: E402
from pragma.optim import MuonFallback, build_optimizers  # noqa: E402
from pragma.tokenizer import EVT, PAD, USR, Tokeniser  # noqa: E402

M = dict(d_model=32, d_ffn=64, heads=4, depth_profile=1, depth_event=2, depth_history=2, dropout=0.0)


def test_varlen_matches_per_segment():
    torch.manual_seed(0)
    lengths = torch.tensor([3, 1, 7, 4])
    cu, ml = pack_lengths(lengths)
    q, k, v = (torch.randn(int(lengths.sum()), 2, 8) for _ in range(3))
    out = varlen_attention(q, k, v, cu, ml)
    for s in range(len(lengths)):
        a, b = cu[s].item(), cu[s + 1].item()
        ref = F.scaled_dot_product_attention(q[a:b].transpose(0, 1), k[a:b].transpose(0, 1),
                                             v[a:b].transpose(0, 1)).transpose(0, 1)
        assert torch.allclose(out[a:b], ref, atol=1e-5)


def _batch(B, E, T, V, seed):
    g = torch.Generator().manual_seed(seed)
    n_ev = torch.randint(1, E + 1, (B,), generator=g)
    ev_mask = torch.arange(E)[None] < n_ev[:, None]
    ntok = torch.randint(2, T + 1, (B, E), generator=g)
    tokmask = (torch.arange(T)[None, None] < ntok[..., None]) & ev_mask[..., None]
    ev_k = torch.where(tokmask, torch.randint(6, V, (B, E, T), generator=g), PAD)
    ev_k[..., 0] = torch.where(ev_mask, EVT, PAD)
    ev_v = torch.where(tokmask, torch.randint(6, V, (B, E, T), generator=g), PAD)
    ev_v[..., 0] = PAD
    pr_k = torch.full((B, 5), PAD); pr_k[:, :3] = torch.randint(6, V, (B, 3), generator=g); pr_k[:, 0] = USR
    pr_v = torch.where(pr_k != PAD, torch.randint(6, V, (B, 5), generator=g), PAD); pr_v[:, 0] = PAD
    return dict(ev_k=ev_k, ev_v=ev_v, ev_p=torch.zeros_like(ev_k), ev_mask=ev_mask, n_ev=n_ev,
                ev_cal=torch.rand(B, E, 3) * 20, ev_t=torch.rand(B, E) * 50 * ev_mask,
                pr_k=pr_k, pr_v=pr_v, pr_p=torch.zeros_like(pr_k), pr_t=torch.rand(B, 5))


def _take(b, rows):
    out = {k: v[rows] for k, v in b.items()}
    E = int(out["n_ev"].max())
    for k in ("ev_k", "ev_v", "ev_p", "ev_mask", "ev_cal", "ev_t"):
        out[k] = out[k][:, :E]
    return out


def test_records_are_independent_of_batch():
    torch.manual_seed(0)
    model = Pragma(50, M).eval()
    b = _batch(6, 9, 7, 50, seed=1)
    with torch.no_grad():
        zh_all, _ = model(b)
        for r in range(6):
            zh_one, _ = model(_take(b, [r]))
            n = int(b["n_ev"][r]) + 1
            assert torch.allclose(zh_all[r, :n], zh_one[0, :n], atol=1e-5)


def test_mlm_logits_shape():
    model = Pragma(50, M)
    b = _batch(4, 6, 5, 50, seed=2)
    zh, ze = model(b)
    target = (b["ev_k"] != PAD) & (torch.arange(5) > 0)
    fm, ft = target[b["ev_mask"]].nonzero(as_tuple=True)
    logits = model.mlm_logits(zh, ze, b, fm, ft)
    assert logits.shape == (len(fm), 50)
    logits.sum().backward()


def test_bpe_trained_and_reloaded(tmp_path):
    texts = Counter({f"coffee house {t}": 3 for t in ["leeds", "york", "bath", "derby", "hull"]})
    texts.update({f"pizza corner {i}": 1 for i in range(200)})
    tok = Tokeniser(n_buckets=4, text_card_threshold=10, bpe_vocab_size=200).fit_from_stats({}, {"description": texts})
    assert tok.kind["description"] == "text" and tok.bpe is not None
    ids = tok.value_ids("description", "coffee house leeds")
    assert len(ids) >= 2 and all(i > 4 for i in ids)
    tok.save(tmp_path / "t.json")
    tok2 = Tokeniser.load(tmp_path / "t.json")
    assert tok2.value_ids("description", "coffee house leeds") == ids


def test_muon_groups_and_step():
    model = Pragma(50, M)
    opts, desc = build_optimizers(model, {"name": "muon_adamw", "muon_lr": 0.02}, 1e-3, 0.01)
    assert len(opts) == 2 and "Muon" in desc
    muon_ids = {id(p) for g in opts[0].param_groups for p in g["params"]}
    assert all(p.ndim == 2 for g in opts[0].param_groups for p in g["params"])
    assert id(model.E.weight) not in muon_ids  # embeddings stay on AdamW
    # reference Muon reduces a simple least-squares loss
    torch.manual_seed(0)
    W = torch.nn.Parameter(torch.randn(16, 8))
    X, Y = torch.randn(64, 8), torch.randn(64, 16)
    opt = MuonFallback([W], lr=0.05)
    first = None
    for _ in range(50):
        loss = ((X @ W.T - Y) ** 2).mean()
        first = loss.item() if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < first
