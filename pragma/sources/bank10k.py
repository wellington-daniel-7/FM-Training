"""Preprocessing for the multi-table 10k bank dataset.

Layout (S3 or local), sharded by customer with the same file names in every table:

    <source>/[10k_data/]customer_profile/c0120000.parquet, c0122000.parquet, ...
                        customer_snapshot/ product_snapshot/ product_event/ txn_event/
                        interaction_event/ session/ collections_case/ collections_case_snapshot/
                        fraud_case/ fraud_case_snapshot/ merchant/merchants.parquet

How a training record is built
------------------------------
Each eligible customer is scored at every date in `bank10k.eval_dates` (record id
"<customer_id>@<date>"). For a record at date t:

* events  = rows from the event / snapshot tables with timestamp < t (transactions also need
            record_available_timestamp < t), the most recent `source_caps[source]` per source,
            then the most recent `preprocess.max_events` overall. Every event starts with a
            `type` token naming its source; other columns become key-value tokens.
* profile = customer_profile attributes + the latest customer_snapshot before t, with
            relationship_open_date / acc_cre_ts / kyc_last_review_date as life-long events.
* label   = the outcome in [t, t + horizon_days):
              collections    a collections case is opened
              fraud          a fraud case is opened (alert escalated to a case)
              delinquency30  any product reaches 30+ days delinquent
* eligibility: relationship opened before t and not closed before t; for the collections and
            delinquency tasks, customers already 30+ days delinquent at t are excluded.

Nothing dated on or after t is used as input. Columns known only later (e.g. a collections
case's promise and arrangement fields, a fraud alert's case outcome) are not used as inputs;
the dated snapshot tables carry that information as it becomes known.

Customers are split into train / val / test by a hash of customer_id, so all records of one
customer land in the same split.

Outputs (in the run folder): data/encoded.npz, data/tokenizer.json, data/splits.json,
data/stats.json, data/baseline_features.npz, data/records.csv and the per-record event windows
as Parquet under data/events/ and data/profile/.
"""

import hashlib
import io
import json
import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .. import storage
from ..dataset import save_arrays
from ..tokenizer import EVT, PAD, UNK, USR, Tokeniser, softlog

DAY = 86400.0

# Which columns of each table become event fields. `keep` lists the inputs explicitly;
# otherwise every column except `drop` (ids, hashes, masked numbers) and the time columns.
SOURCES = {
    "txn": dict(table="txn_event", ts="event_timestamp", available="record_available_timestamp",
                merchant=True,
                drop=["txn_event_id", "link_reference", "linked_event_id", "product_id", "merchant_id",
                      "reversed_transaction_id", "account_number_masked", "alert_id"]),
    "interaction": dict(table="interaction_event", ts="event_time",
                        drop=["event_id", "session_id", "transaction_id"]),
    "session": dict(table="session", ts="session_start",
                    drop=["session_id", "device_id", "ip_address_hash", "geo_location_hash"]),
    "product_event": dict(table="product_event", ts="event_date",
                          drop=["prd_event_id", "product_id", "application_id"]),
    "product_snapshot": dict(table="product_snapshot", ts="snapshot_date",
                             drop=["product_id", "account_number_masked", "linked_product_id"]),
    "customer_snapshot": dict(table="customer_snapshot", ts="snapshot_date", drop=[]),
    "collections_case": dict(table="collections_case", ts="case_open_timestamp",
                             keep=["case_open_dpd", "outstanding_at_assignment", "strategy_segment_code"]),
    "collections_snapshot": dict(table="collections_case_snapshot", ts="snapshot_date",
                                 join=("collection_case_id", "collections_case"),
                                 drop=["collection_case_id", "action_id"]),
    "fraud_alert": dict(table="fraud_case", ts="alert_timestamp",
                        keep=["alert_type", "detection_source", "alert_score_model_version"]),
    "fraud_snapshot": dict(table="fraud_case_snapshot", ts="snapshot_date",
                           join=("alert_id", "fraud_case"), drop=["alert_id"]),
}
PROFILE_DROP = {"customer_id", "customer_is_active", "relationship_close_date"}
LIFELONG = ["relationship_open_date", "acc_cre_ts", "kyc_last_review_date"]
TASKS = ("collections", "fraud", "delinquency30")


# ----------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------
def find_root(source):
    for root in (source, storage.join(source, "10k_data")):
        if storage.list_files(storage.join(root, "customer_profile"), suffixes=(".parquet",)):
            return root
    raise FileNotFoundError(f"No customer_profile/*.parquet under {source} or {source}/10k_data")


def list_shards(root):
    files = storage.list_files(storage.join(root, "customer_profile"), suffixes=(".parquet",))
    return [f.replace("\\", "/").rsplit("/", 1)[-1][:-len(".parquet")] for f in files]


def _to_seconds(series):
    x = series.to_numpy(dtype="datetime64[us]")
    out = x.astype("int64").astype("float64") / 1e6
    out[np.isnat(x)] = np.nan
    return out


def read_table(root, table, shard=None):
    """Parquet -> pandas. Strings -> categorical, bool -> 'true'/'false', decimals/ints -> float,
    dates/timestamps -> float unix seconds. Returns (frame, set of time columns)."""
    if shard:
        uri = storage.join(root, table, f"{shard}.parquet")
    else:
        uri = storage.join(root, table) if table else root
    t = pq.read_table(io.BytesIO(storage.read_bytes(uri)))
    cols, time_cols = {}, set()
    for f in t.schema:
        a = t.column(f.name)
        if pa.types.is_boolean(f.type):
            a = pc.if_else(a, "true", "false")
        elif pa.types.is_decimal(f.type) or pa.types.is_integer(f.type) or pa.types.is_floating(f.type):
            a = a.cast(pa.float64())
        elif pa.types.is_date(f.type):
            a = a.cast(pa.timestamp("ms"))
            time_cols.add(f.name)
        elif pa.types.is_timestamp(f.type):
            time_cols.add(f.name)
        cols[f.name] = a
    df = pa.table(cols).to_pandas(strings_to_categorical=True)
    for c in time_cols:
        df[c] = _to_seconds(df[c])
    return df, time_cols


# ----------------------------------------------------------------------------
# per-shard event frames
# ----------------------------------------------------------------------------
def _as_category(s):
    if isinstance(s.dtype, pd.CategoricalDtype):
        return s
    return s.astype("category")


def build_source(name, spec, df, time_cols, cust_index, link=None, mcc=None):
    """Raw table -> frame with _cust (int), _ts, _avail and the field columns, sorted by (_cust, _ts)."""
    if "customer_id" in df.columns:
        cust = df["customer_id"].astype(str)
    else:
        key, _ = spec["join"]
        cust = df[key].astype(str).map(link)
    idx = cust.map(cust_index)
    ts = df[spec["ts"]].to_numpy(float)
    avail = df[spec["available"]].to_numpy(float) if spec.get("available") else ts
    skip = {"customer_id", spec["ts"], spec.get("available"), *(spec.get("drop") or [])}
    if spec.get("join"):
        skip.add(spec["join"][0])
    fields = spec["keep"] if "keep" in spec else [c for c in df.columns if c not in skip]
    out = {}
    for c in fields:
        if c in time_cols:  # other dates inside an event -> days relative to the event
            out[c] = (df[c].to_numpy(float) - ts) / DAY
        elif pd.api.types.is_numeric_dtype(df[c]):
            out[c] = df[c].to_numpy(float)
        else:
            out[c] = _as_category(df[c])
    if spec.get("merchant") and mcc is not None:
        out["mcc"] = _as_category(df["merchant_id"].astype(str).map(mcc))
    frame = pd.DataFrame(out)
    frame["_cust"] = idx.to_numpy(dtype="float64")
    frame["_ts"] = ts
    frame["_avail"] = avail
    frame = frame[frame["_cust"].notna() & np.isfinite(frame["_ts"])]
    frame["_cust"] = frame["_cust"].astype("int64")
    order = np.lexsort((frame["_ts"].to_numpy(), frame["_cust"].to_numpy()))
    return frame.iloc[order].reset_index(drop=True)


def load_shard(root, shard, mcc):
    prof, prof_time = read_table(root, "customer_profile", shard)
    prof["customer_id"] = prof["customer_id"].astype(str)
    cust_ids = prof["customer_id"].tolist()
    cust_index = {c: i for i, c in enumerate(cust_ids)}
    raw, frames = {}, {}
    for table in ("collections_case", "fraud_case", "product_snapshot", "customer_snapshot"):
        raw[table] = read_table(root, table, shard)
    for name, spec in SOURCES.items():
        if spec["table"] in raw:
            df, tc = raw[spec["table"]]
        else:
            df, tc = read_table(root, spec["table"], shard)
        link = None
        if spec.get("join"):
            key, parent = spec["join"]
            p = raw[parent][0]
            link = dict(zip(p[key].astype(str), p["customer_id"].astype(str)))
        frames[name] = build_source(name, spec, df, tc, cust_index, link, mcc)
    return dict(profile=prof, profile_time=prof_time, cust_ids=cust_ids, cust_index=cust_index,
                raw=raw, frames=frames)


# ----------------------------------------------------------------------------
# records at one evaluation date
# ----------------------------------------------------------------------------
def _per_customer_any(cust_idx, mask, n):
    out = np.zeros(n, bool)
    out[cust_idx[mask]] = True
    return out


def labels_and_eligibility(sh, t, horizon, task):
    n = len(sh["cust_ids"])
    prof = sh["profile"]
    opened = prof["relationship_open_date"].to_numpy(float)
    closed = prof["relationship_close_date"].to_numpy(float)
    elig = (opened < t) & ~(closed < t)
    ci = sh["cust_index"]
    ps, _ = sh["raw"]["product_snapshot"]
    ps_c = ps["customer_id"].astype(str).map(ci).to_numpy(dtype="float64")
    ps_ok = ~np.isnan(ps_c)
    ps_c = np.where(ps_ok, ps_c, 0).astype(int)
    ps_t = ps["snapshot_date"].to_numpy(float)
    dpd = np.nan_to_num(ps["days_delinquent"].to_numpy(float))
    if task in ("collections", "delinquency30"):
        # exclude customers already 30+ days delinquent on any product at their latest snapshot before t
        before = ps_ok & (ps_t < t)
        latest = (pd.DataFrame({"c": ps_c[before], "p": ps["product_id"].astype(str).to_numpy()[before],
                                "t": ps_t[before], "d": dpd[before]})
                  .sort_values("t").groupby(["c", "p"]).tail(1))
        delinquent = np.zeros(n, bool)
        delinquent[latest.loc[latest["d"] >= 30, "c"].to_numpy()] = True
        elig &= ~delinquent
    in_window = lambda x: (x >= t) & (x < t + horizon)  # noqa: E731
    if task == "collections":
        cc, _ = sh["raw"]["collections_case"]
        c = cc["customer_id"].astype(str).map(ci).to_numpy(dtype="float64")
        ok = ~np.isnan(c)
        y = _per_customer_any(c[ok].astype(int), in_window(cc["case_open_timestamp"].to_numpy(float)[ok]), n)
    elif task == "fraud":
        fc, _ = sh["raw"]["fraud_case"]
        c = fc["customer_id"].astype(str).map(ci).to_numpy(dtype="float64")
        ok = ~np.isnan(c) & fc["fraud_case_id"].notna().to_numpy()
        y = _per_customer_any(c[ok].astype(int), in_window(fc["case_open_timestamp"].to_numpy(float)[ok]), n)
    elif task == "delinquency30":
        y = _per_customer_any(ps_c[ps_ok], in_window(ps_t[ps_ok]) & (dpd[ps_ok] >= 30), n)
    else:
        raise ValueError(f"bank10k.task must be one of {TASKS}")
    return elig, y.astype(np.float32)


def window_frames(sh, t, elig, caps):
    """Most recent events before t, per source, for eligible customers."""
    out = {}
    for name, f in sh["frames"].items():
        m = (f["_ts"].to_numpy() < t) & (f["_avail"].to_numpy() < t) & elig[f["_cust"].to_numpy()]
        sub = f[m]
        cap = caps.get(name)
        if cap is not None:
            sub = sub.groupby("_cust", sort=False).tail(int(cap))
        out[name] = sub
    return out


def profile_frame(sh, t, custs):
    """Static profile + latest customer_snapshot before t, for the given customer indices."""
    prof = sh["profile"].iloc[custs].reset_index(drop=True)
    out = {}
    for c in prof.columns:
        if c in PROFILE_DROP or c in LIFELONG:
            continue
        if c in sh["profile_time"]:
            out[c] = (t - prof[c].to_numpy(float)) / DAY
        elif pd.api.types.is_numeric_dtype(prof[c]):
            out[c] = prof[c].to_numpy(float)
        else:
            out[c] = _as_category(prof[c])
    for c in LIFELONG:  # seconds since the milestone, only if it happened before t
        v = t - prof[c].to_numpy(float)
        out[f"_life_{c}"] = np.where(v > 0, v, np.nan)
    cs, cs_time = sh["raw"]["customer_snapshot"]
    c_idx = cs["customer_id"].astype(str).map(sh["cust_index"]).to_numpy(dtype="float64")
    m = ~np.isnan(c_idx) & (cs["snapshot_date"].to_numpy(float) < t)
    snap = cs[m].assign(_c=c_idx[m].astype(int)).sort_values("snapshot_date").groupby("_c").tail(1).set_index("_c")
    snap = snap.reindex(custs)
    for c in cs.columns:
        if c in ("customer_id",):
            continue
        if c == "snapshot_date":
            out["snapshot_age_days"] = (t - snap[c].to_numpy(float)) / DAY
        elif c in cs_time:
            out[c] = (t - snap[c].to_numpy(float)) / DAY
        elif pd.api.types.is_numeric_dtype(cs[c]):
            out[c] = snap[c].to_numpy(float)
        else:
            out[c] = pd.Categorical(snap[c].astype(object), categories=cs[c].cat.categories)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# statistics (for the tokeniser) and vectorised encoding
# ----------------------------------------------------------------------------
class Stats:
    def __init__(self, sample_per_chunk=20000, seed=0):
        self.nums, self.cats = {}, {}
        self.rng = np.random.default_rng(seed)
        self.k = sample_per_chunk

    def add_frame(self, frame, skip_prefix="_"):
        for c in frame.columns:
            if c.startswith(skip_prefix):
                continue
            s = frame[c]
            if pd.api.types.is_numeric_dtype(s):
                x = s.to_numpy(float)
                x = x[~np.isnan(x)]
                if len(x) > self.k:
                    x = self.rng.choice(x, self.k, replace=False)
                self.nums.setdefault(c, []).append(x)
            else:
                vc = s.value_counts()
                self.cats.setdefault(c, Counter()).update({str(k): int(v) for k, v in vc.items() if v > 0})

    def add_counts(self, key, counter):
        self.cats.setdefault(key, Counter()).update(counter)

    def finalize(self):
        return {k: np.concatenate(v) for k, v in self.nums.items()}, self.cats


def _fmt(v):
    return str(int(v)) if float(v).is_integer() else str(v)


class Encoder:
    """Maps frame columns to token ids with the fitted tokeniser, column by column."""

    def __init__(self, tok):
        self.tok = tok
        self.bucket_ids = {k: np.array([tok.vocab[f"N:{k}:b{b}"] for b in range(tok.n_buckets)], np.int32)
                           for k, kind in tok.kind.items() if kind == "num"}
        self.zero_ids = {k: tok.vocab[f"N:{k}:zero"] for k in self.bucket_ids}

    def column(self, c, s):
        """Returns (valid [n, P], value ids [n, P]) for one column; P > 1 only for BPE text."""
        tok = self.tok
        kind = tok.kind.get(c)
        n = len(s)
        none = (np.zeros((n, 1), bool), np.zeros((n, 1), np.int32))
        if kind is None or f"K:{c}" not in tok.vocab:
            return none
        if kind == "num":
            x = s.to_numpy(float) if pd.api.types.is_numeric_dtype(s) \
                else pd.to_numeric(s, errors="coerce").to_numpy(float)
            valid = ~np.isnan(x)
            ids = self.bucket_ids[c][np.searchsorted(tok.bounds[c], np.where(valid, x, 0))]
            ids = np.where(x == 0, self.zero_ids[c], ids)
            return valid[:, None], ids.astype(np.int32)[:, None]
        if pd.api.types.is_numeric_dtype(s):
            x = s.to_numpy(float)
            valid = ~np.isnan(x)
            ids = np.full(n, UNK, np.int32)
            for v in np.unique(x[valid]):
                ids[x == v] = tok.vocab.get(f"C:{c}:{_fmt(v)}", UNK)
            return valid[:, None], ids[:, None]
        s = _as_category(s)
        codes = s.cat.codes.to_numpy()
        if kind == "text":  # BPE pieces per distinct value, then gathered per row
            pieces = [tok.text_ids(v) for v in s.cat.categories]
            P = max([len(p) for p in pieces] + [1])
            lut = np.zeros((len(pieces) + 1, P), np.int32)
            for i, p in enumerate(pieces):
                lut[i, :len(p)] = p
            ids = lut[codes]
            return (codes >= 0)[:, None] & (ids != 0), ids
        lut = np.array([tok.vocab.get(f"C:{c}:{v}", UNK) for v in s.cat.categories] + [0], np.int32)
        return (codes >= 0)[:, None], lut[codes][:, None]

    def frame(self, frame, cols, max_len, first=()):
        """Encode columns into [n, max_len] key / value / within-field-position ids,
        left-compacted (nulls removed). `first` = [(key_id, value_id), ...] put in front of every row."""
        n = len(frame)
        Ks, Vs, Ps = [], [], []
        for k0, v0 in first:
            Ks.append(np.full((n, 1), k0, np.int32))
            Vs.append(np.full((n, 1), v0, np.int32))
            Ps.append(np.zeros((n, 1), np.int8))
        for c in cols:
            valid, ids = self.column(c, frame[c])
            kid = self.tok.vocab.get(f"K:{c}", 0)
            Ks.append(np.where(valid, kid, 0).astype(np.int32))
            Vs.append(np.where(valid, ids, 0).astype(np.int32))
            Ps.append(np.broadcast_to(np.arange(valid.shape[1], dtype=np.int8), valid.shape).copy())
        if not Ks:
            z = np.zeros((n, max_len), np.int32)
            return z, z.copy(), z.astype(np.int8)
        K, V, P = np.concatenate(Ks, 1), np.concatenate(Vs, 1), np.concatenate(Ps, 1)
        order = np.argsort(K == 0, axis=1, kind="stable")
        K, V, P = (np.take_along_axis(a, order, 1)[:, :max_len] for a in (K, V, P))
        if K.shape[1] < max_len:
            pad = ((0, 0), (0, max_len - K.shape[1]))
            K, V, P = np.pad(K, pad), np.pad(V, pad), np.pad(P, pad)
        P = np.where(K == 0, 0, P).astype(np.int8)
        return K, V, P


def _field_cols(frame):
    return [c for c in frame.columns if not c.startswith("_")]


# ----------------------------------------------------------------------------
# main entry point
# ----------------------------------------------------------------------------
def _split_of(cust_id, test_frac, val_frac):
    u = int(hashlib.md5(cust_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if u < test_frac else ("val" if u < test_frac + val_frac else "train")


def preprocess(run):
    cfg, pcfg, bcfg = run.cfg, run.cfg["preprocess"], run.cfg["bank10k"]
    E, T, A = pcfg["max_events"], pcfg["max_event_tokens"], pcfg["max_profile_tokens"]
    task, horizon = bcfg["task"], float(bcfg["horizon_days"]) * DAY
    dates = [str(d) for d in bcfg["eval_dates"]]
    eval_ts = [pd.Timestamp(d).timestamp() for d in dates]
    caps = bcfg.get("source_caps") or {}
    root = find_root(cfg["data"]["source"])
    shards = list_shards(root)
    run.log(f"bank10k: root {root} | {len(shards)} shards | task '{task}', horizon {bcfg['horizon_days']}d "
            f"| eval dates {dates}")
    mdf, _ = read_table(storage.join(root, "merchant", "merchants.parquet"), None)
    mcc = dict(zip(mdf["merchant_id"].astype(str), mdf["primary_mcc"].astype(str)))

    ev_dir, pr_dir = run.path("data", "events"), run.path("data", "profile")
    ev_dir.mkdir(parents=True, exist_ok=True)
    pr_dir.mkdir(parents=True, exist_ok=True)

    # ---- pass 1: windows, labels, splits, statistics ------------------------------------
    stats = Stats(seed=cfg["seed"])
    records, chunks = [], []
    per_source_rows = Counter()
    for s_i, shard in enumerate(shards):
        t0 = time.time()
        sh = load_shard(root, shard, mcc)
        split = np.array([_split_of(c, bcfg["test_fraction"], bcfg["val_fraction"]) for c in sh["cust_ids"]])
        for d_i, (d, t) in enumerate(zip(dates, eval_ts)):
            elig, y = labels_and_eligibility(sh, t, horizon, task)
            win = window_frames(sh, t, elig, caps)
            has_ev = np.zeros(len(elig), bool)
            for f in win.values():
                has_ev[f["_cust"].to_numpy()] = True
            custs = np.flatnonzero(elig & has_ev)
            if len(custs) == 0:
                continue
            local = np.full(len(elig), -1)
            local[custs] = np.arange(len(custs))
            tag = f"{shard}_{d}"
            for name, f in win.items():
                f = f.assign(_rec=local[f["_cust"].to_numpy()])
                f.drop(columns=["_cust", "_avail"]).to_parquet(ev_dir / f"{name}__{tag}.parquet", index=False)
                per_source_rows[name] += len(f)
                tr = split[f["_cust"].to_numpy()] == "train"
                stats.add_frame(f[tr].drop(columns=["_cust", "_avail", "_ts", "_rec"]))
            prof = profile_frame(sh, t, custs)
            prof.to_parquet(pr_dir / f"profile__{tag}.parquet", index=False)
            stats.add_frame(prof[split[custs] == "train"])
            chunks.append(dict(tag=tag, n=len(custs), offset=len(records), t=t))
            for c in custs:
                records.append(dict(record_id=f"{sh['cust_ids'][c]}@{d}", customer_id=sh["cust_ids"][c],
                                    eval_date=d, split=split[c], label=float(y[c])))
        run.log(f"  shard {s_i + 1}/{len(shards)} {shard}: {len(records):,} records so far "
                f"({time.time() - t0:.0f}s)")
    if not records:
        raise RuntimeError("No eligible records: check bank10k.eval_dates against the data's date range")

    stats.add_counts("type", Counter({name: 1000 for name in SOURCES}))
    stats.add_counts("lifelong", Counter({c: 1000 for c in LIFELONG}))
    nums, cats = stats.finalize()
    tok = Tokeniser(pcfg["n_buckets"], pcfg["text_card_threshold"], pcfg["min_word_count"],
                    pcfg.get("bpe_vocab_size", 2000), pcfg.get("text_max_tokens", 8))
    tok.fit_from_stats(nums, cats, min_cat_count=bcfg.get("min_cat_count", 5))
    tok.save(run.path("data", "tokenizer.json"))
    run.log(f"  tokeniser: vocab {len(tok.vocab):,}, {len(tok.kind)} keys")

    # ---- pass 2: encode ------------------------------------------------------------------
    N = len(records)
    d = dict(
        ev_k=np.zeros((N, E, T), np.int32), ev_v=np.zeros((N, E, T), np.int32),
        ev_p=np.zeros((N, E, T), np.int8), ev_cal=np.zeros((N, E, 3), np.float32),
        ev_t=np.zeros((N, E), np.float32), n_ev=np.zeros(N, np.int32),
        pr_k=np.zeros((N, A), np.int32), pr_v=np.zeros((N, A), np.int32),
        pr_p=np.zeros((N, A), np.int8), pr_t=np.zeros((N, A), np.float32),
        label=np.array([r["label"] for r in records], np.float32),
    )
    enc = Encoder(tok)
    type_key = tok.vocab["K:type"]
    life_key = tok.vocab["K:lifelong"]
    base_cols = None
    base_rows = []
    for ch in chunks:
        n, off, tag = ch["n"], ch["offset"], ch["tag"]
        recs, tss, Ks, Vs, Ps = [], [], [], [], []
        feats = {}
        for name in SOURCES:
            f = pd.read_parquet(ev_dir / f"{name}__{tag}.parquet")
            cols = _field_cols(f)
            # [EVT] summary token, then the source type, then the fields
            K, V, P = enc.frame(f, cols, T, first=[(EVT, PAD), (type_key, tok.vocab.get(f"C:type:{name}", UNK))])
            recs.append(f["_rec"].to_numpy()); tss.append(f["_ts"].to_numpy())
            Ks.append(K); Vs.append(V); Ps.append(P)
            # baseline features: count + mean/max of every numeric column, per record
            r = f["_rec"].to_numpy()
            feats[f"{name}:count"] = np.bincount(r, minlength=n).astype(np.float32)
            for c in cols:
                if pd.api.types.is_numeric_dtype(f[c]):
                    g = pd.Series(f[c].to_numpy(float)).groupby(r)
                    feats[f"{name}:{c}:mean"] = g.mean().reindex(range(n)).fillna(0).to_numpy(np.float32)
                    feats[f"{name}:{c}:max"] = g.max().reindex(range(n)).fillna(0).to_numpy(np.float32)
        rec, ts = np.concatenate(recs), np.concatenate(tss)
        K, V, P = np.concatenate(Ks), np.concatenate(Vs), np.concatenate(Ps)
        order = np.lexsort((ts, rec))
        rec, ts, K, V, P = rec[order], ts[order], K[order], V[order], P[order]
        counts = np.bincount(rec, minlength=n)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        pos = np.arange(len(rec)) - starts[rec]
        drop = np.maximum(counts - E, 0)
        keep = pos >= drop[rec]
        rec, ts, K, V, P, slot = rec[keep], ts[keep], K[keep], V[keep], P[keep], (pos - drop[rec])[keep]
        g = off + rec
        d["ev_k"][g, slot], d["ev_v"][g, slot], d["ev_p"][g, slot] = K, V, P
        d["n_ev"][off:off + n] = np.minimum(counts, E)
        last = np.zeros(n)
        last[rec] = ts  # sorted by time within record, so the last write is the latest event
        d["ev_t"][g, slot] = softlog(last[rec] - ts)
        dt = pd.to_datetime(ts, unit="s")
        d["ev_cal"][g, slot] = np.stack([dt.hour, dt.dayofweek, dt.day], 1)

        prof = pd.read_parquet(pr_dir / f"profile__{tag}.parquet")
        life_cols = [c for c in prof.columns if c.startswith("_life_")]
        pcols = [c for c in prof.columns if not c.startswith("_life_")]
        PK, PV, PP = enc.frame(prof, pcols, A)
        LK = np.zeros((n, len(life_cols)), np.int32)
        LV, LT = np.zeros_like(LK), np.zeros((n, len(life_cols)), np.float32)
        for j, c in enumerate(life_cols):
            sec = prof[c].to_numpy(float)
            ok = ~np.isnan(sec)
            LK[ok, j] = life_key
            LV[ok, j] = tok.vocab.get(f"C:lifelong:{c[len('_life_'):]}", UNK)
            LT[ok, j] = softlog(sec[ok])
        allK = np.concatenate([np.full((n, 1), USR, np.int32), LK, PK], 1)
        allV = np.concatenate([np.full((n, 1), PAD, np.int32), LV, PV], 1)
        allP = np.concatenate([np.zeros((n, 1 + len(life_cols)), np.int8), PP], 1)
        allT = np.concatenate([np.zeros((n, 1), np.float32), LT, np.zeros_like(PK, np.float32)], 1)
        o = np.argsort(allK == 0, axis=1, kind="stable")
        allK, allV, allP, allT = (np.take_along_axis(a, o, 1)[:, :A] for a in (allK, allV, allP, allT))
        w = allK.shape[1]
        sl = slice(off, off + n)
        d["pr_k"][sl, :w], d["pr_v"][sl, :w], d["pr_p"][sl, :w], d["pr_t"][sl, :w] = allK, allV, allP, allT

        for c in pcols:
            if pd.api.types.is_numeric_dtype(prof[c]):
                feats[f"profile:{c}"] = np.nan_to_num(prof[c].to_numpy(float)).astype(np.float32)
            else:
                top = [v for v, _ in cats.get(c, Counter()).most_common(10)]
                vals = prof[c].astype(str).to_numpy()
                for v in top:
                    feats[f"profile:{c}={v}"] = (vals == v).astype(np.float32)
        for c in life_cols:
            feats[f"profile:{c}_days"] = np.nan_to_num(prof[c].to_numpy(float) / DAY).astype(np.float32)
        if base_cols is None:
            base_cols = sorted(feats)
        base_rows.append(np.stack([feats.get(c, np.zeros(n, np.float32)) for c in base_cols], 1))

    # ---- save ---------------------------------------------------------------------------
    rec_df = pd.DataFrame(records)
    rec_df.to_csv(run.path("data", "records.csv"), index=False)
    save_arrays(d, run.path("data", "encoded.npz"), rec_df["record_id"].tolist())
    np.savez_compressed(run.path("data", "baseline_features.npz"), X=np.concatenate(base_rows),
                        columns=np.array(base_cols))
    rng = np.random.default_rng(cfg["seed"])
    idx = {s: np.flatnonzero(rec_df["split"].to_numpy() == s) for s in ("train", "val", "test")}
    pv = idx["val"]
    if len(pv) > bcfg.get("max_pretrain_val_records", 3000):
        pv = np.sort(rng.choice(pv, bcfg.get("max_pretrain_val_records", 3000), replace=False))
    splits = dict(pretrain_train=idx["train"], pretrain_val=pv, task_train=idx["train"],
                  task_val=idx["val"], task_test=idx["test"])
    splits = {k: [int(i) for i in v] for k, v in splits.items()}
    (run.path("data", "splits.json")).write_text(json.dumps(splits))
    st = dict(
        task=task, horizon_days=bcfg["horizon_days"], shards=shards, records=N,
        customers=int(rec_df["customer_id"].nunique()),
        positive_rate=float(rec_df["label"].mean()),
        by_eval_date=rec_df.groupby("eval_date")["label"].agg(["count", "mean"]).rename(
            columns={"count": "records", "mean": "positive_rate"}).to_dict("index"),
        by_split=rec_df.groupby("split")["label"].agg(["count", "mean"]).rename(
            columns={"count": "records", "mean": "positive_rate"}).to_dict("index"),
        events_per_record=dict(mean=float(d["n_ev"].mean()), median=float(np.median(d["n_ev"])),
                               at_cap=int((d["n_ev"] >= E).sum())),
        event_rows_kept_per_source=dict(per_source_rows),
        vocab_size=len(tok.vocab), keys=len(tok.kind), baseline_features=len(base_cols),
        split_sizes={k: len(v) for k, v in splits.items()},
    )
    (run.path("data", "stats.json")).write_text(json.dumps(st, indent=2, default=float))
    run.log(f"  {N:,} records from {st['customers']:,} customers | positive rate {st['positive_rate']:.2%} "
            f"| events/record mean {st['events_per_record']['mean']:.0f}")
    run.log(f"  splits: {st['split_sizes']}")
