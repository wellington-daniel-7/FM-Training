"""bank10k preprocessing on fake tables with the real schema: leakage, labels, splits, full run."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_fake_bank10k  # noqa: E402
from pragma import pipeline  # noqa: E402
from pragma.dataset import load_arrays  # noqa: E402

ARGS = ["--config", str(ROOT / "configs" / "gpu.yaml"), "--config", str(ROOT / "tests" / "small.yaml"),
        "--set", "bank10k.task=collections"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("b10k")
    make_fake_bank10k.main(["--out", str(tmp / "raw"), "--shards", "2", "--customers", "80"])
    r = pipeline.main(ARGS + ["--set", f"data.source={tmp / 'raw'}", "--set", f"artifacts.local_dir={tmp / 'art'}",
                              "--stages", "preprocess", "--run-id", "b"])
    r.raw = tmp / "raw" / "10k_data"
    r.tmp = tmp
    return r


def test_no_event_on_or_after_eval_date(run):
    recs = pd.read_csv(run.path("data", "records.csv"))
    assert len(recs) > 0
    for f in sorted(run.path("data", "events").glob("*.parquet")):
        date = f.stem.split("__")[1].split("_")[1]
        t = pd.Timestamp(date).timestamp()
        ts = pq.read_table(f, columns=["_ts"]).column("_ts").to_numpy()
        assert (ts < t).all(), f.name


def test_txn_window_matches_raw_and_respects_availability(run):
    cfg = run.cfg["bank10k"]
    recs = pd.read_csv(run.path("data", "records.csv"))
    r0 = recs.iloc[0]
    shard = sorted(p.stem for p in (run.raw / "customer_profile").glob("*.parquet"))
    cust, date = r0["customer_id"], r0["eval_date"]
    t = pd.Timestamp(date)
    raw = pd.concat(pq.read_table(run.raw / "txn_event" / f"{s}.parquet").to_pandas() for s in shard)
    raw = raw[(raw.customer_id == cust) & (raw.event_timestamp < t) & (raw.record_available_timestamp < t)]
    expected = np.sort(raw.event_timestamp.astype("datetime64[us]").astype("int64").to_numpy() / 1e6)
    expected = expected[-cfg["source_caps"]["txn"]:]
    s = next(s for s in shard if (run.path("data", "events") / f"txn__{s}_{date}.parquet").exists()
             and cust in pd.read_csv(run.path("data", "records.csv")).query("eval_date == @date").customer_id.values)
    f = pd.read_parquet(run.path("data", "events") / f"txn__{s}_{date}.parquet")
    chunk = recs[(recs.eval_date == date) & recs.record_id.str.contains("@")]
    local = list(chunk[chunk.record_id.isin([f"{c}@{date}" for c in chunk.customer_id])].customer_id)
    rec_local = [c for c in local if c.startswith(cust[:11])].index(cust)
    got = np.sort(f.loc[f._rec == rec_local, "_ts"].to_numpy())
    assert np.allclose(got, expected)


def test_collections_labels_match_raw(run):
    horizon = pd.Timedelta(days=run.cfg["bank10k"]["horizon_days"])
    recs = pd.read_csv(run.path("data", "records.csv"))
    cc = pd.concat(pq.read_table(p).to_pandas() for p in (run.raw / "collections_case").glob("*.parquet"))
    for _, r in recs.sample(min(60, len(recs)), random_state=0).iterrows():
        t = pd.Timestamp(r.eval_date)
        y = ((cc.customer_id == r.customer_id) & (cc.case_open_timestamp >= t)
             & (cc.case_open_timestamp < t + horizon)).any()
        assert float(y) == r.label, r.record_id


def test_eligibility_and_splits(run):
    recs = pd.read_csv(run.path("data", "records.csv"))
    prof = pd.concat(pq.read_table(p).to_pandas() for p in (run.raw / "customer_profile").glob("*.parquet"))
    prof = prof.set_index("customer_id")
    for _, r in recs.iterrows():
        t = pd.Timestamp(r.eval_date)
        assert pd.Timestamp(prof.loc[r.customer_id, "relationship_open_date"]) < t
        close = prof.loc[r.customer_id, "relationship_close_date"]
        assert close is None or pd.isna(close) or pd.Timestamp(close) >= t
    assert recs.groupby("customer_id")["split"].nunique().max() == 1  # one split per customer
    splits = json.loads(run.path("data", "splits.json").read_text())
    assert not set(splits["task_train"]) & set(splits["task_test"])


def test_encoded_arrays(run):
    d, ids = load_arrays(run.path("data", "encoded.npz"))
    assert len(ids) == len(d["label"]) > 0
    assert (d["n_ev"] > 0).all() and d["n_ev"].max() <= 64
    assert (d["ev_k"][:, :, 0][np.arange(64)[None] < d["n_ev"][:, None]] == 4).all()  # every event starts [EVT]
    assert (d["pr_k"][:, 0] == 3).all()  # every profile starts [USR]
    z = np.load(run.path("data", "baseline_features.npz"))
    assert z["X"].shape[0] == len(ids)


def test_full_run(run):
    r = pipeline.main(ARGS + ["--set", f"data.source={run.raw.parent}",
                              "--set", f"artifacts.local_dir={run.tmp / 'art'}",
                              "--set", "pretrain.epochs=1", "--set", "finetune.epochs=1",
                              "--stages", "pretrain,finetune", "--run-id", "b"])
    res = json.loads(r.path("metrics", "results.json").read_text())
    assert {"hand-crafted baseline", "PRAGMA linear probe", "PRAGMA + LoRA"} <= set(res["test"])
