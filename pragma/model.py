"""PRAGMA backbone: Profile State, Event and History encoders, plus LoRA."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import PAD


def apply_rope(x, pos):
    """Rotary embedding with continuous (time-valued) positions.
    x: [B, H, L, Dh], pos: [B, L]."""
    half = x.shape[-1] // 2
    # angles in float32: in bf16, time positions up to ~100 would be rounded badly
    freqs = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    ang = pos[:, None, :, None].float() * freqs
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class Block(nn.Module):
    """Pre-norm bidirectional Transformer block with optional RoPE."""

    def __init__(self, d, h, ffn, p):
        super().__init__()
        self.h, self.p = h, p
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, pad, pos=None):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if pos is not None:
            q, k = apply_rope(q, pos), apply_rope(k, pos)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :],
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


class Encoder(nn.Module):
    def __init__(self, depth, m):
        super().__init__()
        self.blocks = nn.ModuleList(Block(m["d_model"], m["heads"], m["d_ffn"], m["dropout"])
                                    for _ in range(depth))
        self.ln = nn.LayerNorm(m["d_model"])

    def forward(self, x, pad, pos=None):
        for blk in self.blocks:
            x = blk(x, pad, pos)
        return self.ln(x)


def sinusoid_table(n, d):
    pos = torch.arange(n)[:, None].float()
    ang = pos / (10000 ** (torch.arange(0, d, 2).float() / d))
    t = torch.zeros(n, d)
    t[:, 0::2], t[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return t


class Pragma(nn.Module):
    def __init__(self, vocab_size, m):
        super().__init__()
        d = m["d_model"]
        self.vocab_size, self.mcfg = vocab_size, dict(m)
        self.E = nn.Embedding(vocab_size, d, padding_idx=PAD)  # one table for keys & values
        nn.init.normal_(self.E.weight, std=0.02)
        with torch.no_grad():
            self.E.weight[PAD].zero_()
        self.register_buffer("posemb", sinusoid_table(64, d), persistent=False)
        self.profile_enc = Encoder(m["depth_profile"], m)
        self.event_enc = Encoder(m["depth_event"], m)
        self.history_enc = Encoder(m["depth_history"], m)
        self.cal_mlp = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        self.mlm_proj = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.LayerNorm(d))

    def embed(self, k, v, p):
        return self.E(k) + self.E(v) + self.posemb[p]  # PosEmb + E(k) + E(v)

    def forward(self, b, ev_v=None):
        ev_v = b["ev_v"] if ev_v is None else ev_v
        B, E, T = b["ev_k"].shape
        # Profile State Encoder -> [USR] (RoPE over time since life-long events)
        za = self.profile_enc(self.embed(b["pr_k"], b["pr_v"], b["pr_p"]),
                              b["pr_k"] == PAD, b["pr_t"])[:, 0]
        # Event Encoder: only real events, each on its own
        m = b["ev_mask"]
        fk = b["ev_k"][m]
        ze_tok = self.event_enc(self.embed(fk, ev_v[m], b["ev_p"][m]), fk == PAD)
        cal = b["ev_cal"][m] / torch.tensor([24.0, 7.0, 31.0], device=fk.device) * 2 * math.pi
        ze = ze_tok[:, 0] + self.cal_mlp(torch.cat([cal.sin(), cal.cos()], -1))
        Z = ze.new_zeros(B, E, ze.shape[-1])
        Z[m] = ze
        # History Encoder over [USR, EVT_1..EVT_n] (RoPE over log-time to last event)
        z = torch.cat([za[:, None], Z], 1)
        pad = torch.cat([m.new_zeros(B, 1), ~m], 1)
        t = torch.cat([b["ev_t"].new_zeros(B, 1), b["ev_t"]], 1)
        return self.history_enc(z, pad, t), ze_tok

    @staticmethod
    def record_embedding(zh, n_ev):
        """[USR] output concatenated with the last [EVT] output."""
        last = zh[torch.arange(zh.shape[0], device=zh.device), n_ev]
        return torch.cat([zh[:, 0], last], -1)

    def mlm_logits(self, zh, ze_tok, b, fm, ft):
        bi, ei = b["ev_mask"].nonzero(as_tuple=True)
        h = torch.cat([ze_tok[fm, ft], zh[bi[fm], 1 + ei[fm]], zh[bi[fm], 0]], -1)
        return self.mlm_proj(h) @ self.E.weight.T  # tied to the embedding table


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x  with W frozen."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def add_lora(model, r, alpha):
    for p in model.parameters():
        p.requires_grad = False
    for mod in model.modules():
        if isinstance(mod, Block):
            for name in ("qkv", "out", "fc1", "fc2"):
                setattr(mod, name, LoRALinear(getattr(mod, name), r, alpha))
    return model


class Classifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(2 * backbone.mcfg["d_model"], 1)

    def forward(self, b):
        zh, _ = self.backbone(b)
        return self.head(self.backbone.record_embedding(zh, b["n_ev"])).squeeze(-1)


def save_checkpoint(path, model, extra=None):
    torch.save({"state_dict": model.state_dict(), "vocab_size": getattr(model, "vocab_size", None),
                "model_cfg": getattr(model, "mcfg", None), **(extra or {})}, path)


def load_pretrained(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = Pragma(ck["vocab_size"], ck["model_cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model
