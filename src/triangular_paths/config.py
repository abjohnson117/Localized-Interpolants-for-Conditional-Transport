"""Experiment configuration: one YAML file per benchmark under ``configs/``."""

import os

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resolve(path):
    """Paths in configs are relative to the repository root."""
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def load(path):
    with open(resolve(path)) as fh:
        cfg = yaml.safe_load(fh)
    out = resolve(cfg["output_dir"])
    cfg["paths"] = {"out": out, "runs": os.path.join(out, "runs"), "results": os.path.join(out, "results"),
                    "cache": os.path.join(out, "cache")}
    return cfg
