"""Muon + AdamW, as used for PRAGMA pre-training.

Muon (Jordan, 2024) updates each 2-D hidden weight matrix with an orthogonalised momentum
(Newton-Schulz iterations). It is applied to the Transformer blocks' projection matrices
(qkv, out, fc1, fc2). Everything else (embeddings, biases, LayerNorms, calendar MLP, MLM
projection, classifier heads, LoRA adapters) uses AdamW.

PyTorch's built-in torch.optim.Muon is used when available (PyTorch >= 2.9); otherwise the
reference implementation below.
"""

import math

import torch


def _newton_schulz(G, steps=5, eps=1e-7):
    """Approximately orthogonalise G (quintic Newton-Schulz, coefficients from Jordan, 2024)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transposed else X


class MuonFallback(torch.optim.Optimizer):
    """Reference Muon: SGD-momentum (Nesterov) whose update is orthogonalised per matrix,
    scaled by sqrt(max(1, rows/cols)), with decoupled weight decay."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = p.grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                upd = _newton_schulz(upd, g["ns_steps"]).to(p.dtype)
                upd *= math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=-g["lr"])
        return loss


def _is_muon_param(name, p):
    return p.ndim == 2 and ".blocks." in f".{name}" and name.endswith(".weight")


def build_optimizers(model, opt_cfg, lr, weight_decay):
    """Returns (list of optimizers, description). opt_cfg: {'name': 'muon_adamw'|'adamw', 'muon_lr', ...}."""
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    name = (opt_cfg or {}).get("name", "adamw")
    if name == "adamw":
        return [torch.optim.AdamW([p for _, p in params], lr=lr, weight_decay=weight_decay)], "AdamW"
    if name != "muon_adamw":
        raise ValueError("optimizer.name must be muon_adamw or adamw")
    muon = [p for n, p in params if _is_muon_param(n, p)]
    rest = [p for n, p in params if not _is_muon_param(n, p)]
    muon_lr = opt_cfg.get("muon_lr", 0.02)
    mom = opt_cfg.get("muon_momentum", 0.95)
    muon_wd = opt_cfg.get("muon_weight_decay", 0.0)
    opts, used = [], "AdamW"
    if muon:
        if hasattr(torch.optim, "Muon"):
            opts.append(torch.optim.Muon(muon, lr=muon_lr, momentum=mom, nesterov=True, weight_decay=muon_wd))
            used = "Muon (torch.optim.Muon)"
        else:
            opts.append(MuonFallback(muon, lr=muon_lr, momentum=mom, weight_decay=muon_wd))
            used = "Muon (reference implementation)"
    if rest:
        opts.append(torch.optim.AdamW(rest, lr=lr, weight_decay=weight_decay))
    n_m, n_r = sum(p.numel() for p in muon), sum(p.numel() for p in rest)
    return opts, f"{used} on {len(muon)} matrices ({n_m:,} params) + AdamW on {n_r:,} params"


def build_schedulers(opts, total_steps, warmup_frac=0.05, min_ratio=0.1):
    """Linear warm-up, then cosine decay to min_ratio x the base learning rate (every optimizer)."""
    warm = max(1, int(total_steps * warmup_frac))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, total_steps - warm))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    return [torch.optim.lr_scheduler.LambdaLR(o, f) for o in opts]
