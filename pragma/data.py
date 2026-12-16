"""Turn raw tables into per-user records.

Expected raw layout (any mix of .parquet / .csv files under each prefix):

events/    one row per event
    user_id      str/int
    event_time   unix seconds (int/float) or a datetime column
    event_type   str, e.g. card_payment, topup, app_event
    attributes   JSON object string with the event's key-value pairs
                 (OR, instead of `attributes`, any other columns: null values are skipped)

profiles/  one row per user (optional)
    user_id
    evaluation_time   optional; events after it are dropped (no leakage).
                      Defaults to the user's last event time.
    lifelong_<name>   timestamp of a first occurrence, e.g. lifelong_first_topup
    <anything else>   profile attributes, e.g. plan, region, balance

labels/    one row per labelled user (optional; needed for fine-tuning)
    user_id, label (0/1)

Each user becomes:
    {"user_id", "eval_time", "label" (or None),
     "profile": [(key, value, seconds_since_or_None)],
     "events":  [(timestamp, [(key, value), ...]), ...]}   sorted by time
"""

import json
import math

import numpy as np
import pandas as pd

from . import storage

RESERVED = {"user_id", "event_time", "event_type", "attributes"}


def _to_unix(col):
    if pd.api.types.is_datetime64_any_dtype(col):
        if getattr(col.dt, "tz", None) is not None:
            col = col.dt.tz_convert("UTC").dt.tz_localize(None)
        return (col.astype("datetime64[ns]").astype("int64") // 10**9).astype("float64")
    if col.dtype == object:
        return _to_unix(pd.to_datetime(col, utc=True))
    return col.astype("float64")


def _clean(v):
    """Normalise a raw value: numbers -> float, everything else -> str, missing -> None."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v)).lower()
    if isinstance(v, (int, float, np.integer, np.floating)):
        return None if (isinstance(v, (float, np.floating)) and math.isnan(v)) else float(v)
    s = str(v).strip()
    return s if s else None


def load_raw(cfg):
    src = cfg["data"]["source"]
    ev = storage.read_table(storage.join(src, cfg["data"]["events_prefix"]))
    pr = storage.read_table(storage.join(src, cfg["data"]["profiles_prefix"]), required=False)
    lb = storage.read_table(storage.join(src, cfg["data"]["labels_prefix"]), required=False)
    return ev, pr, lb


def build_users(events, profiles=None, labels=None):
    for col in ("user_id", "event_time", "event_type"):
        if col not in events.columns:
            raise ValueError(f"events table is missing column '{col}'")
    events = events.copy()
    events["user_id"] = events["user_id"].astype(str)
    events["event_time"] = _to_unix(events["event_time"])
    events = events.sort_values(["user_id", "event_time"], kind="stable")
    extra = [c for c in events.columns if c not in RESERVED]

    prof_rows, eval_times = {}, {}
    if profiles is not None:
        profiles = profiles.copy()
        profiles["user_id"] = profiles["user_id"].astype(str)
        for c in profiles.columns:
            if c == "evaluation_time" or c.startswith("lifelong_"):
                profiles[c] = _to_unix(profiles[c])
        for row in profiles.to_dict("records"):
            uid = row.pop("user_id")
            et = row.pop("evaluation_time", None)
            if et is not None and not (isinstance(et, float) and math.isnan(et)):
                eval_times[uid] = float(et)
            prof_rows[uid] = row
    label_map = {}
    if labels is not None:
        label_map = {u: int(v) for u, v in zip(labels["user_id"].astype(str), labels["label"])}

    users = []
    for uid, g in events.groupby("user_id", sort=True):
        recs = g.to_dict("records")
        et = eval_times.get(uid, recs[-1]["event_time"])
        evs = []
        for r in recs:
            if r["event_time"] > et:
                continue
            fields = [("type", str(r["event_type"]))]
            attrs = r.get("attributes")
            if isinstance(attrs, str) and attrs:
                attrs = json.loads(attrs)
            if isinstance(attrs, dict):
                items = attrs.items()
            else:
                items = ((c, r[c]) for c in extra)
            for k, v in items:
                v = _clean(v)
                if v is not None:
                    fields.append((str(k), v))
            evs.append((float(r["event_time"]), fields))
        if not evs:
            continue  # the paper drops users with zero events
        profile = []
        for k, v in prof_rows.get(uid, {}).items():
            v = _clean(v)
            if v is None:
                continue
            if k.startswith("lifelong_"):
                profile.append(("lifelong", k[len("lifelong_"):], max(0.0, et - v)))
            else:
                profile.append((k, v, None))
        users.append(dict(user_id=uid, eval_time=et, label=label_map.get(uid),
                          profile=profile, events=evs))
    return users
