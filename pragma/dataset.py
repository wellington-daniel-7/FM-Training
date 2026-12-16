"""Encode users into padded arrays, save/load them, and batch them."""

import time

import numpy as np
import torch

from .tokenizer import EVT, PAD, USR, softlog

ARRAY_KEYS = ["ev_k", "ev_v", "ev_p", "ev_cal", "ev_t", "n_ev",
              "pr_k", "pr_v", "pr_p", "pr_t", "label"]


def encode_users(users, tok, pcfg):
    """Users -> dict of numpy arrays. Missing labels are stored as -1."""
    N, E = len(users), pcfg["max_events"]
    T, A = pcfg["max_event_tokens"], pcfg["max_profile_tokens"]
    d = dict(
        ev_k=np.zeros((N, E, T), np.int32), ev_v=np.zeros((N, E, T), np.int32),
        ev_p=np.zeros((N, E, T), np.int8), ev_cal=np.zeros((N, E, 3), np.float32),
        ev_t=np.zeros((N, E), np.float32), n_ev=np.zeros(N, np.int32),
        pr_k=np.zeros((N, A), np.int32), pr_v=np.zeros((N, A), np.int32),
        pr_p=np.zeros((N, A), np.int8), pr_t=np.zeros((N, A), np.float32),
        label=np.array([-1 if u["label"] is None else u["label"] for u in users], np.float32),
    )
    for i, u in enumerate(users):
        ks, vs, ps = tok.encode_fields([(k, v) for k, v, _ in u["profile"]], USR, A)
        ts = [0.0]
        for k, v, t in u["profile"]:  # life-long events carry log-seconds since they happened
            ts += [float(softlog(t)) if t is not None else 0.0] * len(tok.value_ids(k, v))
        L = len(ks)
        d["pr_k"][i, :L], d["pr_v"][i, :L], d["pr_p"][i, :L], d["pr_t"][i, :L] = ks, vs, ps, ts[:L]
        evs = u["events"][-E:]  # keep the most recent events
        last_ts = evs[-1][0]
        d["n_ev"][i] = len(evs)
        for j, (t, fields) in enumerate(evs):
            ks, vs, ps = tok.encode_fields(fields, EVT, T)
            L = len(ks)
            d["ev_k"][i, j, :L], d["ev_v"][i, j, :L], d["ev_p"][i, j, :L] = ks, vs, ps
            g = time.gmtime(t)
            d["ev_cal"][i, j] = (g.tm_hour, g.tm_wday, g.tm_mday)
            d["ev_t"][i, j] = softlog(last_ts - t)  # log-time to the most recent event
    return d


def save_arrays(d, path, user_ids):
    np.savez_compressed(path, user_id=np.array(user_ids), **{k: d[k] for k in ARRAY_KEYS})


def load_arrays(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in ARRAY_KEYS}
    return d, z["user_id"].tolist()


def make_batches(n_ev, idx, bs, shuffle, rng, events_budget=None):
    """Group users of similar history length to minimise padding.

    With `events_budget`, batches are packed greedily so that
    (users in batch) x (longest history in batch) <= events_budget: short histories get big
    batches, long ones small batches. This is the paper's dynamic batching with a fixed budget."""
    idx = np.asarray(idx)
    order = idx[np.argsort(n_ev[idx], kind="stable")]
    if events_budget:
        batches, cur = [], []
        for u in order:  # ascending length, so u is the longest so far
            if cur and (len(cur) + 1) * int(n_ev[u]) > events_budget:
                batches.append(np.array(cur)); cur = []
            cur.append(u)
        if cur:
            batches.append(np.array(cur))
    else:
        batches = [order[i:i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(d, b, device):
    """Slice one batch and trim padding along the event and token axes."""
    E = int(d["n_ev"][b].max())
    T = int((d["ev_k"][b, :E] != PAD).sum(-1).max())
    A = int((d["pr_k"][b] != PAD).sum(-1).max())
    out = {
        "ev_k": d["ev_k"][b, :E, :T], "ev_v": d["ev_v"][b, :E, :T], "ev_p": d["ev_p"][b, :E, :T],
        "ev_cal": d["ev_cal"][b, :E], "ev_t": d["ev_t"][b, :E],
        "pr_k": d["pr_k"][b, :A], "pr_v": d["pr_v"][b, :A], "pr_p": d["pr_p"][b, :A],
        "pr_t": d["pr_t"][b, :A], "label": d["label"][b], "n_ev": d["n_ev"][b],
    }
    out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}
    for k in ("ev_k", "ev_v", "ev_p", "pr_k", "pr_v", "pr_p", "n_ev"):
        out[k] = out[k].long()
    out = {k: v.to(device) for k, v in out.items()}
    out["ev_mask"] = torch.arange(E, device=device)[None] < out["n_ev"][:, None]
    return out
