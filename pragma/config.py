"""Load YAML configs, with optional override files and key=value overrides."""

import copy
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _parse_value(s):
    return yaml.safe_load(s)  # "3" -> 3, "null" -> None, "s3://x" -> str


def load_config(paths=(), overrides=()):
    """default.yaml, then each file in `paths`, then 'a.b=value' overrides."""
    cfg = yaml.safe_load(DEFAULT.read_text())
    for p in paths:
        if Path(p).resolve() != DEFAULT:
            cfg = _merge(cfg, yaml.safe_load(Path(p).read_text()))
    for item in overrides:
        key, _, val = item.partition("=")
        node = cfg
        *parents, last = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = _parse_value(val)
    return cfg
