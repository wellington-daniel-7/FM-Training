"""PRAGMA backbone: Profile State, Event and History encoders, plus LoRA."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import PAD


# ----------------------------------------------------------------------------
# varlen (packed) attention
# ----------------------------------------------------------------------------
try:  # FlashAttention-2 varlen kernel (CUDA, fp16/bf16)
    from flash_attn import flash_attn_varlen_func
except Exception:  # not installed / no CUDA build
    flash_attn_varlen_func = None

_BACKEND = {"name": "auto"}


def set_attention_backend(name):
    """'auto' (flash-attn varlen when possible, else exact PyTorch fallback), 'flash', or 'sdpa'."""
    if name not in ("auto", "flash", "sdpa"):
        raise ValueError("attention_backend must be auto | flash | sdpa")
    if name == "flash" and flash_attn_varlen_func is None:
        raise RuntimeError("attention_backend=flash but the flash-attn package is not installed")
    _BACKEND["name"] = name


def attention_backend_in_use(device, amp):
    if _BACKEND["name"] == "sdpa" or flash_attn_varlen_func is None:
        return "sdpa (packed, exact fallback)"
    if str(device).startswith("cuda") and amp:
        return "flash-attn varlen"
    return "sdpa (packed, exact fallback: flash-attn needs CUDA + bf16)"


def varlen_attention(q, k, v, cu, max_len, dropout_p=0.0):
    """Self-attention within each segment of a packed sequence; segments never attend to each other.
    q, k, v: [N, H, Dh] (all segments' tokens back to back); cu: int32 [S+1] segment offsets."""
    if (_BACKEND["name"] != "sdpa" and flash_attn_varlen_func is not None and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)):
        return flash_attn_varlen_func(q, k, v, cu, cu, max_len, max_len, dropout_p=dropout_p, causal=False)
    # exact fallback: scatter segments into [S, max_len], masked SDPA, gather back
    N, H, Dh = q.shape
    S = cu.numel() - 1
    lengths = (cu[1:] - cu[:-1]).long()
    seg = torch.repeat_interleave(torch.arange(S, device=q.device), lengths)
    pos = torch.arange(N, device=q.device) - cu[:-1].long()[seg]

    def pad(t):
        out = t.new_zeros(S, max_len, H, Dh)
        out[seg, pos] = t
        return out.transpose(1, 2)

    mask = torch.arange(max_len, device=q.device)[None] < lengths[:, None]
    o = F.scaled_dot_product_attention(pad(q), pad(k), pad(v), attn_mask=mask[:, None, None, :],
                                       dropout_p=dropout_p)
    return o.transpose(1, 2)[seg, pos]


def pack_lengths(lengths):
    """Lengths [S] -> (cu int32 [S+1], max_len int)."""
    cu = F.pad(torch.cumsum(lengths, 0), (1, 0)).to(torch.int32)
    return cu, int(lengths.max().item()) if lengths.numel() else 0


def apply_rope(x, pos):
    """Rotary embedding with continuous (time-valued) positions. x: [N, H, Dh], pos: [N]."""
    half = x.shape[-1] // 2
    # angles in float32: in bf16, time positions up to ~100 would be rounded badly
    freqs = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    ang = pos.float()[:, None, None] * freqs
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class Block(nn.Module):
    """Pre-norm bidirectional Transformer block over a packed (varlen) token buffer."""

    def __init__(self, d, h, ffn, p):
        super().__init__()
        self.h, self.p = h, p
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, cu, max_len, pos=None):
        N, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(N, 3, self.h, D // self.h).unbind(1)
        if pos is not None:
            q, k = apply_rope(q, pos), apply_rope(k, pos)
        a = varlen_attention(q, k, v, cu, max_len, self.p if self.training else 0.0)
        x = x + self.drop(self.out(a.reshape(N, D)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


class Encoder(nn.Module):
    def __init__(self, depth, m):
        super().__init__()
        self.blocks = nn.ModuleList(Block(m["d_model"], m["heads"], m["d_ffn"], m["dropout"])
                                    for _ in range(depth))
        self.ln = nn.LayerNorm(m["d_model"])

    def forward(self, x, cu, max_len, pos=None):
        for blk in self.blocks:
            x = blk(x, cu, max_len, pos)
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
        """Returns (zh [B, 1+E, d] padded history outputs, ze_tok [N_tok, d] packed event tokens,
        cu_e event offsets into ze_tok). Profile, event and history encoders all run on packed,
        padding-free token buffers."""
        ev_v = b["ev_v"] if ev_v is None else ev_v
        B, E, T = b["ev_k"].shape
        dev = b["ev_k"].device
        # Profile State Encoder -> [USR]  (RoPE over time since life-long events)
        pv = b["pr_k"] != PAD                      # tokens are left-aligned within a row
        cu_a, ml_a = pack_lengths(pv.sum(1))
        xa = self.embed(b["pr_k"][pv], b["pr_v"][pv], b["pr_p"][pv])
        za = self.profile_enc(xa, cu_a, ml_a, b["pr_t"][pv])[cu_a[:-1].long()]
        # Event Encoder: every real event is a segment of the packed buffer
        m = b["ev_mask"]
        fk = b["ev_k"][m]                          # [M, T]
        tv = fk != PAD
        cu_e, ml_e = pack_lengths(tv.sum(1))
        xe = self.embed(fk[tv], ev_v[m][tv], b["ev_p"][m][tv])
        ze_tok = self.event_enc(xe, cu_e, ml_e)
        cal = b["ev_cal"][m] / torch.tensor([24.0, 7.0, 31.0], device=dev) * 2 * math.pi
        ze = ze_tok[cu_e[:-1].long()] + self.cal_mlp(torch.cat([cal.sin(), cal.cos()], -1))
        # History Encoder over [USR, EVT_1..EVT_n] per record, packed  (RoPE over log-time to last event)
        n_ev = m.sum(1)
        cu_h, ml_h = pack_lengths(n_ev + 1)
        bi, ei = m.nonzero(as_tuple=True)
        start = cu_h[:-1].long()
        idx_e = start[bi] + 1 + ei
        z = ze.new_zeros(int(cu_h[-1].item()), ze.shape[-1])
        z[start] = za.to(z.dtype)
        z[idx_e] = ze
        t = z.new_zeros(z.shape[0], dtype=torch.float32)
        t[idx_e] = b["ev_t"][m].float()
        zh_p = self.history_enc(z, cu_h, ml_h, t)
        zh = zh_p.new_zeros(B, E + 1, zh_p.shape[-1])
        zh[:, 0] = zh_p[start]
        zh[bi, 1 + ei] = zh_p[idx_e]
        return zh, (ze_tok, cu_e)

    @staticmethod
    def record_embedding(zh, n_ev):
        """[USR] output concatenated with the last [EVT] output."""
        last = zh[torch.arange(zh.shape[0], device=zh.device), n_ev]
        return torch.cat([zh[:, 0], last], -1)

    def mlm_logits(self, zh, ze, b, fm, ft):
        """fm: index of the (real) event, ft: token position within it, for each masked token.
        Head input: [token's Event Encoder output, its event's History output, the record's USR]."""
        ze_tok, cu_e = ze
        bi, ei = b["ev_mask"].nonzero(as_tuple=True)
        h = torch.cat([ze_tok[cu_e[:-1].long()[fm] + ft], zh[bi[fm], 1 + ei[fm]], zh[bi[fm], 0]], -1)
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
