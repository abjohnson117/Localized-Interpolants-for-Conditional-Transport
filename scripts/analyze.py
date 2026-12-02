"""
Aggregate the per-model results of one benchmark over seeds (geometric mean, 95% t-interval).
Writes <output_dir>/results/{seed_level.csv, summary_capacity.csv, summary_sample_complexity.csv}.

  capacity            x = model parameters, fresh-sample models
  sample_complexity   x = N training pairs at the sweep width (N = inf: the fresh-sample models)

  python scripts/analyze.py --config configs/funnel.yaml
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from triangular_paths import config, stats


def load(cfg):
    rows = []
    for f in sorted(glob.glob(os.path.join(cfg["paths"]["results"], "per_model", "*.json"))):
        d = json.load(open(f))
        r = {k: d[k] for k in ("schedule", "width", "N", "seed", "params", "kl_weighted", "vel_rel")}
        r["N"] = np.inf if r["N"] == "fresh" else float(r["N"])
        r.update({f"kl_rep|{k}": v for k, v in d["kl_rep"].items()})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = config.load(ap.parse_args().config)
    df = load(cfg)
    res, seeds, sch = cfg["paths"]["results"], cfg["train"]["seeds"], cfg["schedules"]
    df.to_csv(os.path.join(res, "seed_level.csv"), index=False)
    metrics = ["vel_rel", "kl_weighted"] + [c for c in df.columns if c.startswith("kl_rep|")]
    cap = df[np.isinf(df.N) & df.width.isin(cfg["sweeps"]["capacity"]["widths"])]
    sc = df[df.width == cfg["sweeps"]["sample_complexity"]["width"]]
    for name, sub, x in (("capacity", cap, "params"), ("sample_complexity", sc, "N")):
        out = pd.DataFrame(stats.summarize(sub, x, metrics, sch, seeds))
        out.to_csv(os.path.join(res, f"summary_{name}.csv"), index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 12, "display.float_format", "{:.4g}".format):
            print(f"--- {name}\n", out[out.metric.isin(["vel_rel", "kl_weighted"])].to_string(index=False))


if __name__ == "__main__":
    main()
