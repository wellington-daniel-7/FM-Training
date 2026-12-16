"""A generic hand-crafted feature baseline and the linear probe used for evaluation."""

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def scores(y, p):
    if len(np.unique(y)) < 2:  # metrics undefined with a single class
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def fit_feature_space(users, top_k=10):
    """Decide which aggregate features to build, from training users only."""
    types, num_keys, prof_num, prof_cat = Counter(), set(), set(), {}
    for u in users:
        for _, f in u["events"]:
            types[f[0][1]] += 1
            num_keys.update(k for k, v in f if isinstance(v, float))
        for k, v, t in u["profile"]:
            if t is not None:
                prof_num.add(f"lifelong:{v}")
            elif isinstance(v, float):
                prof_num.add(k)
            else:
                prof_cat.setdefault(k, Counter())[v] += 1
    return dict(types=[t for t, _ in types.most_common(top_k)], num_keys=sorted(num_keys),
                prof_num=sorted(prof_num),
                prof_cat={k: [v for v, _ in c.most_common(top_k)] for k, c in sorted(prof_cat.items())})


def handcrafted_features(users, space):
    """Event counts per type, mean/max log of every numeric key, profile numbers and one-hots."""
    rows = []
    for u in users:
        types = Counter(f[0][1] for _, f in u["events"])
        nums = {k: [] for k in space["num_keys"]}
        for _, f in u["events"]:
            for k, v in f:
                if k in nums and isinstance(v, float):
                    nums[k].append(np.log1p(abs(v)))
        prof = {}
        for k, v, t in u["profile"]:
            prof[f"lifelong:{v}" if t is not None else k] = t / 86400 if t is not None else v
        row = [len(u["events"])] + [types[t] for t in space["types"]]
        for k in space["num_keys"]:
            row += [np.mean(nums[k]) if nums[k] else 0.0, np.max(nums[k]) if nums[k] else 0.0]
        row += [float(prof.get(k, 0.0)) if isinstance(prof.get(k, 0.0), float) else 0.0
                for k in space["prof_num"]]
        for k, vals in space["prof_cat"].items():
            row += [float(prof.get(k) == v) for v in vals]
        rows.append(row)
    return np.array(rows, np.float32)


def linear_probe(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=0.1).fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1], (sc, clf)
