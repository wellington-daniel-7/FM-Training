"""Masked-modelling pre-training and downstream fine-tuning loops."""

import contextlib
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .dataset import collate, make_batches
from .optim import build_optimizers, build_schedulers
from .tokenizer import MASK, PAD, UNK


def autocast(device, enabled):
    """bf16 mixed precision on CUDA (as in the paper); a no-op on CPU."""
    if enabled and str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def mask_batch(b, vocab_size, gen, pc):
    """Token, whole-event and key-level masking over event value tokens.
    A fraction of chosen positions get [UNK] and are left out of the loss."""
    k, v = b["ev_k"], b["ev_v"]
    B, E, T = k.shape
    dev = k.device
    rnd = lambda *s: torch.rand(*s, generator=gen).to(dev)
    is_value = (k != PAD) & (torch.arange(T, device=dev) > 0) & b["ev_mask"][..., None]
    sel = rnd(B, E, T) < pc["mask_token_p"]
    sel |= rnd(B, E, 1) < pc["mask_event_p"]
    key_pick = rnd(B, vocab_size) < pc["mask_key_p"]
    sel |= key_pick[torch.arange(B, device=dev)[:, None, None], k]
    sel &= is_value
    unk = sel & (rnd(B, E, T) < pc["unk_p"])
    v_in = v.clone()
    v_in[sel & ~unk] = MASK
    v_in[unk] = UNK
    return v_in, sel & ~unk


def _mlm_step(model, b, vocab_size, gen, pc):
    v_in, target = mask_batch(b, vocab_size, gen, pc)
    zh, ze = model(b, v_in)
    fm, ft = target[b["ev_mask"]].nonzero(as_tuple=True)
    logits = model.mlm_logits(zh, ze, b, fm, ft)
    y = b["ev_v"][b["ev_mask"]][fm, ft]
    loss = F.cross_entropy(logits, y, label_smoothing=0.1)
    return loss, (logits.argmax(-1) == y).sum().item(), len(y)


@torch.no_grad()
def mlm_eval(model, d, idx, pc, device, amp=False, seed=123):
    model.eval()
    gen = torch.Generator().manual_seed(seed)  # same masks every evaluation
    tot = cor = n = 0
    for bidx in make_batches(d["n_ev"], idx, 256, False, None, pc.get("events_per_batch")):
        with autocast(device, amp):
            loss, c, k = _mlm_step(model, collate(d, bidx, device), model.vocab_size, gen, pc)
        tot += loss.item() * k; cor += c; n += k
    return tot / max(n, 1), cor / max(n, 1)


def pretrain(model, d, tr_idx, va_idx, cfg, device, log, on_epoch_end=None):
    pc = cfg["pretrain"]
    rng = np.random.default_rng(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    amp, budget = cfg.get("amp", True), pc.get("events_per_batch")
    steps = pc["epochs"] * len(make_batches(d["n_ev"], tr_idx, pc["batch_size"], False, None, budget))
    opts, desc = build_optimizers(model, pc.get("optimizer"), pc["lr"], pc["weight_decay"])
    scheds = build_schedulers(opts, steps, pc.get("warmup_frac", 0.05))
    log(f"  optimizer: {desc} | {steps} steps")
    step_hist, epoch_hist, step = [], [], 0
    for ep in range(1, pc["epochs"] + 1):
        model.train()
        t0, tot, cor, n = time.time(), 0.0, 0, 0
        for bidx in make_batches(d["n_ev"], tr_idx, pc["batch_size"], True, rng, budget):
            with autocast(device, amp):
                loss, c, k = _mlm_step(model, collate(d, bidx, device), model.vocab_size, gen, pc)
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o, sc in zip(opts, scheds):
                o.step(); sc.step()
            step += 1
            tot += loss.item() * k; cor += c; n += k
            step_hist.append(dict(step=step, epoch=ep, loss=loss.item(), acc=c / max(k, 1),
                                  lr=scheds[-1].get_last_lr()[0]))
        va_loss, va_acc = mlm_eval(model, d, va_idx, pc, device, amp) if len(va_idx) else (float("nan"),) * 2
        rec = dict(epoch=ep, train_loss=tot / n, train_acc=cor / n, val_loss=va_loss,
                   val_acc=va_acc, seconds=time.time() - t0)
        epoch_hist.append(rec)
        log(f"  pretrain epoch {ep}/{pc['epochs']}  train loss {rec['train_loss']:.3f} "
            f"acc {rec['train_acc']:.1%} | val loss {va_loss:.3f} acc {va_acc:.1%} "
            f"({rec['seconds']:.0f}s)")
        if on_epoch_end:
            on_epoch_end(ep, rec)
    return step_hist, epoch_hist


@torch.no_grad()
def predict(clf, d, idx, device):
    clf.eval()
    idx = np.asarray(idx)
    pos = {u: i for i, u in enumerate(idx)}
    out = np.zeros(len(idx))
    for bidx in make_batches(d["n_ev"], idx, 256, False, None):
        out[[pos[u] for u in bidx]] = torch.sigmoid(clf(collate(d, bidx, device))).cpu().numpy()
    return out


def finetune(clf, d, tr, va, cfg, device, log, tag, optimizer=None):
    fc = cfg["finetune"]
    params = [p for p in clf.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    n_backbone = sum(p.numel() for n_, p in clf.backbone.named_parameters()
                     if not n_.endswith((".A", ".B")))
    log(f"  [{tag}] trainable params {n_train:,} ({n_train / n_backbone:.1%} of backbone)")
    opts, desc = build_optimizers(clf, optimizer or {"name": "adamw"}, fc["lr"], 0.01)
    log(f"  [{tag}] optimizer: {desc}")
    rng = np.random.default_rng(cfg["seed"])
    yva = d["label"][va]
    use_auc = len(np.unique(yva)) > 1  # otherwise select the epoch on validation loss
    best, best_state, hist = -np.inf, None, []
    for ep in range(1, fc["epochs"] + 1):
        clf.train()
        tot = n = 0
        for bidx in make_batches(d["n_ev"], tr, fc["batch_size"], True, rng, fc.get("events_per_batch")):
            b = collate(d, bidx, device)
            with autocast(device, cfg.get("amp", True)):
                logits = clf(b)
            loss = F.binary_cross_entropy_with_logits(logits.float(), b["label"])
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            for o in opts:
                o.step()
            tot += loss.item() * len(bidx); n += len(bidx)
        p = predict(clf, d, va, device)
        val_loss = float(-np.mean(yva * np.log(p + 1e-7) + (1 - yva) * np.log(1 - p + 1e-7)))
        val_auc = roc_auc_score(yva, p) if use_auc else float("nan")
        hist.append(dict(epoch=ep, train_loss=tot / n, val_loss=val_loss, val_roc_auc=val_auc))
        log(f"  [{tag}] epoch {ep}/{fc['epochs']}  train loss {tot / n:.4f}  "
            f"val loss {val_loss:.4f}  val ROC-AUC {val_auc:.3f}")
        score = val_auc if use_auc else -val_loss
        if score > best:  # keep the best epoch on validation ROC-AUC (or loss)
            best, best_state = score, {k: v.detach().clone() for k, v in clf.state_dict().items()}
    clf.load_state_dict(best_state)
    return hist, dict(trainable_params=n_train, backbone_params=n_backbone, best_val_roc_auc=best)
