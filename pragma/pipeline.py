"""End-to-end pipeline: S3 raw data -> preprocess -> pre-train -> fine-tune -> artifacts.

    python -m pragma.pipeline --config configs/default.yaml \
        --set data.source=s3://my-bucket/pragma/raw \
        --set artifacts.s3_uri=s3://my-bucket/pragma/artifacts

Stages can be run separately with --stages and resumed with --run-id:
    python -m pragma.pipeline --stages preprocess
    python -m pragma.pipeline --stages pretrain,finetune --run-id pragma-20261216-0600

Everything a run produces is written to artifacts/<run_id>/ (see README for the layout),
packed into artifacts/<run_id>.tar.gz, and uploaded to artifacts.s3_uri if set.
"""

import argparse
import csv
import gzip
import json
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml

from . import __version__, storage
from .baseline import fit_feature_space, handcrafted_features, linear_probe, scores
from .data import build_users, load_raw
from .dataset import collate, encode_users, load_arrays, make_batches, save_arrays
from .model import (Classifier, Pragma, add_lora, attention_backend_in_use, load_pretrained,
                    save_checkpoint, set_attention_backend)
from .plots import plot_finetune, plot_pretrain, plot_roc_pr
from .publish import publish
from .tokenizer import Tokeniser
from .train import finetune, predict, pretrain

STAGES = ["preprocess", "pretrain", "finetune"]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
class Run:
    def __init__(self, cfg, run_id=None):
        self.cfg = cfg
        self.id = run_id or f"{cfg['run_name']}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
        self.dir = Path(cfg["artifacts"]["local_dir"]) / self.id
        for sub in ("data", "models/checkpoints", "metrics", "plots", "predictions", "logs"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self._log = open(self.dir / "logs" / "pipeline.log", "a")

    def log(self, msg):
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        self._log.write(line + "\n"); self._log.flush()

    def path(self, *p):
        return self.dir.joinpath(*p)


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def save_users(users, path):
    with gzip.open(path, "wt") as f:
        for u in users:
            f.write(json.dumps(u) + "\n")


def load_users(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


_DEVICE = None


def device():
    return _DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")


def set_device(cfg, log):
    global _DEVICE
    want = str(cfg.get("device", "auto"))
    if want == "auto":
        want = "cuda" if torch.cuda.is_available() else "cpu"
    if want.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device is set to cuda but no GPU is visible to PyTorch")
    _DEVICE = want
    if want.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        log(f"Device {want}: {torch.cuda.get_device_name(torch.device(want))} | "
            f"bf16 autocast {'on' if cfg.get('amp', True) else 'off'}")
    else:
        log("Device cpu (no GPU found)")


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------
def stage_preprocess(run):
    cfg, pc, sc = run.cfg, run.cfg["preprocess"], run.cfg["split"]
    if cfg["data"].get("format", "generic") == "bank10k":
        from .sources import bank10k
        return bank10k.preprocess(run)
    run.log(f"Reading raw tables from {cfg['data']['source']}")
    ev, pr, lb = load_raw(cfg)
    run.log(f"  events {len(ev):,} rows | profiles {0 if pr is None else len(pr):,} | "
            f"labels {0 if lb is None else len(lb):,}")
    users = build_users(ev, pr, lb)
    run.log(f"  built {len(users):,} user records")

    rng = np.random.default_rng(cfg["seed"])
    labelled = np.array([i for i, u in enumerate(users) if u["label"] is not None])
    unlabelled = np.array([i for i, u in enumerate(users) if u["label"] is None])
    lab = rng.permutation(labelled)
    n_te, n_va = int(len(lab) * sc["test_fraction"]), int(len(lab) * sc["val_fraction"])
    task_test, task_val, task_train = lab[:n_te], lab[n_te:n_te + n_va], lab[n_te + n_va:]
    # pre-train on everything except the labelled val/test users (no test leakage)
    pool = rng.permutation(np.concatenate([unlabelled, task_train]).astype(int))
    n_pv = int(len(pool) * sc["pretrain_val_fraction"])
    splits = dict(pretrain_val=pool[:n_pv], pretrain_train=pool[n_pv:],
                  task_train=task_train, task_val=task_val, task_test=task_test)
    splits = {k: sorted(int(i) for i in v) for k, v in splits.items()}

    tok = Tokeniser(pc["n_buckets"], pc["text_card_threshold"], pc["min_word_count"],
                    pc.get("bpe_vocab_size", 2000), pc.get("text_max_tokens", 8))
    tok.fit([users[i] for i in splits["pretrain_train"]])
    run.log(f"  tokeniser: vocab {len(tok.vocab):,}, field kinds {tok.kind}")
    arrays = encode_users(users, tok, pc)

    tok.save(run.path("data", "tokenizer.json"))
    save_arrays(arrays, run.path("data", "encoded.npz"), [u["user_id"] for u in users])
    save_users(users, run.path("data", "users.jsonl.gz"))
    write_json(splits, run.path("data", "splits.json"))
    n_events = np.array([len(u["events"]) for u in users])
    labels = np.array([u["label"] for u in users if u["label"] is not None])
    stats = dict(
        users=len(users), labelled=int(len(labelled)), events=int(n_events.sum()),
        events_per_user=dict(mean=float(n_events.mean()), median=float(np.median(n_events)),
                             max=int(n_events.max())),
        users_truncated=int((n_events > pc["max_events"]).sum()),
        positive_rate=float(labels.mean()) if len(labels) else None,
        vocab_size=len(tok.vocab), field_kinds=tok.kind,
        split_sizes={k: len(v) for k, v in splits.items()},
    )
    write_json(stats, run.path("data", "stats.json"))
    run.log(f"  splits: {stats['split_sizes']}")


def stage_pretrain(run):
    cfg = run.cfg
    torch.manual_seed(cfg["seed"])
    d, _ = load_arrays(run.path("data", "encoded.npz"))
    splits = json.loads(run.path("data", "splits.json").read_text())
    tok = Tokeniser.load(run.path("data", "tokenizer.json"))
    model = Pragma(len(tok.vocab), cfg["model"]).to(device())
    run.log(f"Pre-training PRAGMA ({sum(p.numel() for p in model.parameters()):,} params) on {device()}")

    def on_epoch_end(ep, rec):
        if cfg["artifacts"]["keep_epoch_checkpoints"]:
            save_checkpoint(run.path("models", "checkpoints", f"pretrain_epoch{ep:03d}.pt"), model,
                            {"epoch": ep, "metrics": rec})

    step_hist, epoch_hist = pretrain(model, d, splits["pretrain_train"], splits["pretrain_val"],
                                     cfg, device(), run.log, on_epoch_end)
    save_checkpoint(run.path("models", "pretrained.pt"), model,
                    {"epoch": len(epoch_hist), "metrics": epoch_hist[-1]})
    write_csv(step_hist, run.path("metrics", "pretrain_steps.csv"))
    write_csv(epoch_hist, run.path("metrics", "pretrain_epochs.csv"))
    plot_pretrain(step_hist, epoch_hist, run.path("plots", "pretrain_loss.png"))


@torch.no_grad()
def _embeddings(model, d, idx):
    model.eval()
    idx = np.asarray(idx)
    pos = {u: i for i, u in enumerate(idx)}
    out = np.zeros((len(idx), 2 * model.mcfg["d_model"]), np.float32)
    for bidx in make_batches(d["n_ev"], idx, 256, False, None):
        b = collate(d, bidx, device())
        zh, _ = model(b)
        out[[pos[u] for u in bidx]] = model.record_embedding(zh, b["n_ev"]).cpu().numpy()
    return out


def stage_finetune(run):
    cfg, fc = run.cfg, run.cfg["finetune"]
    d, user_ids = load_arrays(run.path("data", "encoded.npz"))
    splits = json.loads(run.path("data", "splits.json").read_text())
    tr, va, te = (np.array(splits[k]) for k in ("task_train", "task_val", "task_test"))
    if len(tr) == 0 or len(te) == 0:
        run.log("No labelled users: skipping fine-tuning.")
        return
    y = d["label"]
    preds, results, hists = {}, {}, {}
    run.log("Downstream task")

    # 1. hand-crafted baseline
    trva = np.concatenate([tr, va])
    if run.path("data", "baseline_features.npz").exists():  # built during preprocessing
        z = np.load(run.path("data", "baseline_features.npz"))
        X, space = z["X"], {"columns": z["columns"].tolist()}
    else:
        users = load_users(run.path("data", "users.jsonl.gz"))
        space = fit_feature_space([users[i] for i in tr])
        X = handcrafted_features(users, space)
    preds["hand-crafted baseline"], base_model = linear_probe(X[trva], y[trva], X[te])
    joblib.dump({"feature_space": space, "scaler_and_model": base_model},
                run.path("models", "baseline_logreg.joblib"))

    # 2. linear probe on frozen PRAGMA embeddings
    backbone = load_pretrained(run.path("models", "pretrained.pt"), device())
    emb = _embeddings(backbone, d, np.arange(len(user_ids)))
    np.savez_compressed(run.path("data", "embeddings.npz"), user_id=np.array(user_ids), embedding=emb)
    preds["PRAGMA linear probe"], probe = linear_probe(emb[trva], y[trva], emb[te])
    joblib.dump(probe, run.path("models", "probe_logreg.joblib"))

    # 3. LoRA fine-tuning of the pre-trained backbone
    torch.manual_seed(cfg["seed"])
    lora = Classifier(add_lora(load_pretrained(run.path("models", "pretrained.pt"), device()),
                               fc["lora_rank"], fc["lora_alpha"])).to(device())
    hists["LoRA"], info = finetune(lora, d, tr, va, cfg, device(), run.log, "LoRA")
    preds["PRAGMA + LoRA"] = predict(lora, d, te, device())
    meta = {"vocab_size": backbone.vocab_size, "model_cfg": backbone.mcfg,
            "lora": {"rank": fc["lora_rank"], "alpha": fc["lora_alpha"]}, **info}
    torch.save({"state_dict": lora.state_dict(), **meta}, run.path("models", "lora_classifier.pt"))
    adapters = {k: v for k, v in lora.state_dict().items() if k.endswith((".A", ".B")) or k.startswith("head.")}
    torch.save({"adapters": adapters, **meta}, run.path("models", "lora_adapters.pt"))
    results_info = {"LoRA": info}

    # 4. same architecture trained from scratch
    if fc["run_scratch"]:
        torch.manual_seed(cfg["seed"])
        scratch = Classifier(Pragma(backbone.vocab_size, cfg["model"])).to(device())
        hists["scratch"], info = finetune(scratch, d, tr, va, cfg, device(), run.log, "scratch",
                                          optimizer=cfg["pretrain"].get("optimizer"))
        preds["same model from scratch"] = predict(scratch, d, te, device())
        torch.save({"state_dict": scratch.state_dict(), "vocab_size": backbone.vocab_size,
                    "model_cfg": backbone.mcfg, **info}, run.path("models", "scratch_classifier.pt"))
        results_info["scratch"] = info

    yte = y[te]
    base = scores(yte, preds["hand-crafted baseline"])
    for name, p in preds.items():
        s = scores(yte, p)
        s["rel_roc_auc"] = s["roc_auc"] / base["roc_auc"] - 1
        s["rel_pr_auc"] = s["pr_auc"] / base["pr_auc"] - 1
        results[name] = s
    write_json({"test": results, "training": results_info, "n_test": int(len(te)),
                "test_positive_rate": float(yte.mean())}, run.path("metrics", "results.json"))
    for name, h in hists.items():
        write_csv(h, run.path("metrics", f"finetune_{name.lower()}_epochs.csv"))
    plot_finetune(hists, run.path("plots", "finetune_loss.png"))
    plot_roc_pr(yte, preds, run.path("plots", "roc_pr_test.png"))
    with open(run.path("predictions", "test_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "label", *preds])
        for j, i in enumerate(te):
            w.writerow([user_ids[i], int(y[i]), *[f"{p[j]:.6f}" for p in preds.values()]])

    run.log(f"Test results (n={len(te)}, relative = x / baseline - 1):")
    run.log(f"  {'method':28s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'rel ROC':>9s} {'rel PR':>9s}")
    for name, s in results.items():
        run.log(f"  {name:28s} {s['roc_auc']:8.3f} {s['pr_auc']:8.3f} "
                f"{s['rel_roc_auc']:+9.1%} {s['rel_pr_auc']:+9.1%}")


def finalize(run):
    """Write a manifest, pack the run into a tar.gz and optionally upload to S3."""
    files = sorted(p for p in run.dir.rglob("*") if p.is_file())
    manifest = dict(run_id=run.id, package_version=__version__,
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    files=[{"path": p.relative_to(run.dir).as_posix(), "bytes": p.stat().st_size}
                           for p in files if p.name != "manifest.json"])
    write_json(manifest, run.path("manifest.json"))
    archive = run.dir.parent / f"{run.id}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(run.dir, arcname=run.id)
    run.log(f"Artifacts: {run.dir}  (archive: {archive})")
    dest = run.cfg["artifacts"].get("s3_uri")
    if dest:
        target = storage.join(dest, run.id)
        n = storage.upload_dir(run.dir, target)
        storage.write_bytes(storage.join(dest, f"{run.id}.tar.gz"), archive.read_bytes())
        run.log(f"Uploaded {n} files + archive to {target}")
    pub = run.cfg.get("publish") or {}
    if pub.get("github_repo"):
        publish(run.dir, pub["github_repo"], pub.get("branch", "main"), pub.get("include_data", False),
                use_lfs=pub.get("lfs", True), log=run.log)
    return archive


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", action="append", default=[], help="YAML file(s), merged in order")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. pretrain.epochs=3")
    ap.add_argument("--stages", default="all", help=f"comma list of {STAGES} or 'all'")
    ap.add_argument("--run-id", default=None, help="reuse an existing run folder")
    args = ap.parse_args(argv)

    from .config import load_config
    cfg = load_config(args.config, args.set)
    stages = STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",")]
    unknown = set(stages) - set(STAGES)
    if unknown:
        ap.error(f"unknown stages {unknown}")
    run = Run(cfg, args.run_id)
    (run.path("config.yaml")).write_text(yaml.safe_dump(cfg, sort_keys=False))
    run.log(f"Run {run.id}: stages {stages}")
    set_device(cfg, run.log)
    set_attention_backend(cfg.get("attention_backend", "auto"))
    run.log(f"Attention: {attention_backend_in_use(device(), cfg.get('amp', True))}")
    t0 = time.time()
    for s in stages:
        globals()[f"stage_{s}"](run)
    finalize(run)
    run.log(f"Done in {time.time() - t0:.0f}s")
    return run


if __name__ == "__main__":
    main()
