"""Minimal YAML config loader with dotted command-line overrides."""

from __future__ import annotations

import ast
import copy
import os

import yaml


def load_config(path: str, overrides=()) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("_base_", None)
    if base:
        # Resolve relative to the including file, not the working directory.
        if not os.path.isabs(base):
            base = os.path.join(os.path.dirname(os.path.abspath(path)), base)
        parent = load_config(base)
        cfg = _merge(parent, cfg)
    for ov in overrides:
        k, v = ov.split("=", 1)
        _set(cfg, k, _parse(v))
    return cfg


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _set(cfg, dotted: str, value):
    """Set ``a.b.0.c`` style paths; integer keys index into lists."""
    keys = dotted.split(".")
    for k in keys[:-1]:
        if isinstance(cfg, list):
            cfg = cfg[int(k)]
        else:
            cfg = cfg.setdefault(k, {})
    last = keys[-1]
    if isinstance(cfg, list):
        cfg[int(last)] = value
    else:
        cfg[last] = value


def _parse(v: str):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v
