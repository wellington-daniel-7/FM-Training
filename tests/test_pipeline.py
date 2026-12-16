"""End-to-end test: dummy data in a mocked S3 bucket -> full pipeline -> artifacts back in S3."""

import json
import os
import sys
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_dummy_data  # noqa: E402
from pragma import pipeline, storage  # noqa: E402
from pragma.model import load_pretrained  # noqa: E402
from pragma.tokenizer import Tokeniser  # noqa: E402

BUCKET = "pragma-test-bucket"


@pytest.fixture
def s3():
    os.environ.update(AWS_ACCESS_KEY_ID="test", AWS_SECRET_ACCESS_KEY="test",
                      AWS_DEFAULT_REGION="us-east-1")
    os.environ.pop("AWS_ENDPOINT_URL", None)
    with mock_aws():
        boto3.client("s3").create_bucket(Bucket=BUCKET)
        yield


def test_end_to_end_s3(s3, tmp_path):
    make_dummy_data.main(["--out", f"s3://{BUCKET}/raw", "--users", "500", "--labelled", "300",
                          "--parts", "2"])
    run = pipeline.main([
        "--config", str(ROOT / "configs" / "quick.yaml"),
        "--set", f"data.source=s3://{BUCKET}/raw",
        "--set", f"artifacts.s3_uri=s3://{BUCKET}/artifacts",
        "--set", f"artifacts.local_dir={tmp_path}",
        "--set", "pretrain.epochs=1", "--set", "finetune.epochs=1",
        "--run-id", "test-run",
    ])
    expected = [
        "config.yaml", "manifest.json", "logs/pipeline.log",
        "data/tokenizer.json", "data/encoded.npz", "data/users.jsonl.gz", "data/splits.json",
        "data/stats.json", "data/embeddings.npz",
        "models/pretrained.pt", "models/checkpoints/pretrain_epoch001.pt",
        "models/lora_classifier.pt", "models/lora_adapters.pt", "models/scratch_classifier.pt",
        "models/probe_logreg.joblib", "models/baseline_logreg.joblib",
        "metrics/pretrain_steps.csv", "metrics/pretrain_epochs.csv", "metrics/results.json",
        "metrics/finetune_lora_epochs.csv", "metrics/finetune_scratch_epochs.csv",
        "plots/pretrain_loss.png", "plots/finetune_loss.png", "plots/roc_pr_test.png",
        "predictions/test_predictions.csv",
    ]
    for f in expected:
        assert run.path(f).exists(), f
    # artifacts were uploaded to S3
    uploaded = {u.split("/artifacts/test-run/")[-1]
                for u in storage.list_files(f"s3://{BUCKET}/artifacts/test-run", suffixes=("",))}
    assert set(expected) <= uploaded
    assert storage.list_files(f"s3://{BUCKET}/artifacts", suffixes=(".tar.gz",))
    # saved objects load back
    tok = Tokeniser.load(run.path("data", "tokenizer.json"))
    model = load_pretrained(run.path("models", "pretrained.pt"))
    assert model.vocab_size == len(tok.vocab)
    res = json.loads(run.path("metrics", "results.json").read_text())
    assert 0 <= res["test"]["PRAGMA + LoRA"]["roc_auc"] <= 1


def test_publish_to_artifacts_repo(tmp_path):
    """Two runs pushed to a (local, bare) artifacts repo through Git LFS."""
    import subprocess
    remote = tmp_path / "artifacts-remote.git"
    subprocess.run(["git", "init", "--bare", "-q", "-b", "main", str(remote)], check=True)
    raw = tmp_path / "raw"
    make_dummy_data.main(["--out", str(raw), "--users", "300", "--labelled", "200", "--parts", "1"])
    for run_id in ("run-a", "run-b"):
        pipeline.main([
            "--config", str(ROOT / "configs" / "quick.yaml"),
            "--set", f"data.source={raw}", "--set", f"artifacts.local_dir={tmp_path / 'art'}",
            "--set", "pretrain.epochs=1", "--set", "finetune.epochs=1",
            "--set", "finetune.run_scratch=false",
            "--set", f"publish.github_repo={remote.as_uri()}",
            "--run-id", run_id,
        ])
    clone = tmp_path / "check"
    subprocess.run(["git", "clone", "-q", remote.as_uri(), str(clone)], check=True)
    subprocess.run(["git", "lfs", "install", "--local"], cwd=clone, check=True, capture_output=True)
    subprocess.run(["git", "lfs", "pull"], cwd=clone, check=True)   # proves LFS objects reached the remote
    for run_id in ("run-a", "run-b"):
        run = clone / "runs" / run_id
        assert (run / "models" / "pretrained.pt").stat().st_size > 10_000   # real file, not a pointer
        assert (run / "metrics" / "results.json").exists()
        assert (run / "plots" / "pretrain_loss.png").exists()
        assert (run / "data" / "tokenizer.json").exists()
        assert not (run / "data" / "users.jsonl.gz").exists()                # row-level data held back
    readme = (clone / "README.md").read_text()
    assert "run-a" in readme and "run-b" in readme
    lfs_files = subprocess.run(["git", "lfs", "ls-files"], cwd=clone, capture_output=True,
                               text=True, check=True).stdout
    assert "pretrained.pt" in lfs_files
    log = subprocess.run(["git", "log", "--oneline"], cwd=clone, capture_output=True, text=True).stdout
    assert len(log.strip().splitlines()) == 2
