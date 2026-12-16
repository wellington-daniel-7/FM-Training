"""Generate synthetic raw banking tables in the layout the pipeline expects.

    python scripts/make_dummy_data.py --out data/raw                       # local
    python scripts/make_dummy_data.py --out s3://my-bucket/pragma/raw      # S3

Writes events/, profiles/ and labels/ as Parquet part files. A hidden 'risk' trait
drives behaviour (gambling, late-night activity, low balances) and the 0/1 label.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pragma import storage  # noqa: E402

DAY = 86400
REF_TIME = 1_750_032_000  # evaluation point (a midnight, UTC)
MERCHANTS = {
    "5411": ["fresh grocery mart", "corner shop", "green market"],
    "5812": ["pizza corner", "coffee house", "noodle bar"],
    "4121": ["city taxi", "ride share trip"],
    "4899": ["video streaming plan", "music premium"],
    "6012": ["metal plan fee", "plus plan fee"],
    "5999": ["online marketplace", "gadget store"],
    "7995": ["lucky spin casino", "sports bet online", "poker night club"],
}
TOWNS = ["leeds", "york", "bath", "derby", "hull", "ely", "wells", "truro", "perth",
         "lisbon", "porto", "dublin", "cork", "pune", "delhi", "goa", "austin", "boston"]
SCREENS = ["home", "cards", "p2p_amount", "confirm_p2p_dialog", "stocks", "savings",
           "loans", "help_chat"]
REGION_CCY = {"uk": "gbp", "eu": "eur", "us": "usd", "in": "inr"}


def make_user(uid, rng):
    risk = rng.beta(2, 5)
    plan = str(rng.choice(["standard", "plus", "metal"], p=[0.6, 0.3, 0.1]))
    region = str(rng.choice(list(REGION_CCY), p=[0.4, 0.3, 0.15, 0.15]))
    ccy = REGION_CCY[region]
    tenure_days = int(rng.integers(30, 1500) * (1 - 0.5 * risk))
    profile = dict(
        user_id=uid, evaluation_time=REF_TIME, plan=plan, region=region,
        age=str(rng.choice(["18-25", "25-35", "35-50", "50+"])),
        balance=round(float(rng.lognormal(7.5 - 3 * risk, 1.0)), 2),
        device=str(rng.choice(["iphone", "android", "web"])),
        lifelong_first_topup=REF_TIME - tenure_days * DAY,
        lifelong_first_p2p=REF_TIME - int(tenure_days * rng.uniform(0.2, 1.0)) * DAY,
    )
    events = []
    p_type = np.array([0.5, 0.15, 0.10 + 0.20 * risk, 0.25])
    for _ in range(int(rng.integers(5, 100))):
        day = int(rng.integers(0, 60))
        night = rng.random() < 0.05 + 0.4 * risk
        hour = int(rng.integers(0, 5)) if night else int(rng.integers(7, 23))
        ts = REF_TIME - (day + 1) * DAY + hour * 3600 + int(rng.integers(0, 3600))
        etype = str(rng.choice(["card_payment", "topup", "p2p_transfer", "app_event"],
                               p=p_type / p_type.sum()))
        if etype == "card_payment":
            gamble = rng.random() < 0.02 + 0.35 * risk ** 1.5
            mcc = "7995" if gamble else str(rng.choice([m for m in MERCHANTS if m != "7995"]))
            desc = f"{rng.choice(MERCHANTS[mcc])} {rng.choice(TOWNS)}"
            if rng.random() < 0.3:
                desc += f" {int(rng.integers(1, 999))}"
            attrs = dict(direction="out", amount=round(float(rng.lognormal(3.0 + gamble, 1.0)), 2),
                         currency=ccy,
                         fee=0.0 if rng.random() < 0.9 else round(float(rng.uniform(0.5, 3)), 2),
                         mcc=mcc, description=desc)
        elif etype == "topup":
            attrs = dict(direction="in", amount=round(float(rng.lognormal(5.0 - 1.5 * risk, 0.8)), 2),
                         currency=ccy, fee=0.0)
        elif etype == "p2p_transfer":
            attrs = dict(direction="out" if rng.random() < 0.5 + 0.4 * risk else "in",
                         amount=round(float(rng.lognormal(4.0, 1.0)), 2), currency=ccy, fee=0.0)
        else:
            w = np.ones(len(SCREENS))
            w[SCREENS.index("loans")] += 6 * risk
            w[SCREENS.index("help_chat")] += 3 * risk
            attrs = dict(screen=str(rng.choice(SCREENS, p=w / w.sum())))
        events.append(dict(user_id=uid, event_time=ts, event_type=etype, attributes=json.dumps(attrs)))
    logit = -3.5 + 7.0 * risk - 0.8 * (plan == "metal") + rng.normal(0, 0.7)
    label = int(rng.random() < 1 / (1 + math.exp(-logit)))
    return profile, events, label


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="local folder or s3:// prefix")
    ap.add_argument("--users", type=int, default=9000)
    ap.add_argument("--labelled", type=int, default=3000, help="how many users get a label")
    ap.add_argument("--parts", type=int, default=4, help="Parquet part files per table")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    profiles, events, labels = [], [], []
    for i in range(args.users):
        uid = f"u{i:07d}"
        p, e, y = make_user(uid, rng)
        profiles.append(p); events += e
        if i < args.labelled:
            labels.append(dict(user_id=uid, label=y))
    tables = {"events": pd.DataFrame(events), "profiles": pd.DataFrame(profiles),
              "labels": pd.DataFrame(labels)}
    for name, df in tables.items():
        for part, chunk in enumerate(np.array_split(np.arange(len(df)), args.parts)):
            storage.write_table(df.iloc[chunk], storage.join(args.out, name, f"part-{part:04d}.parquet"))
        print(f"{name:9s} {len(df):>9,} rows -> {storage.join(args.out, name)}")


if __name__ == "__main__":
    main()
