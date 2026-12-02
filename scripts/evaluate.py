"""
Evaluate every trained model of one benchmark (see triangular_paths.evaluation for the metrics).
Writes <output_dir>/results/per_model/<schedule>__w<width>_N<N>__seed<s>.json; finished models are skipped.

  python scripts/evaluate.py --config configs/funnel.yaml [--shard 0/3]
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import jax  # noqa: E402

from triangular_paths import config, evaluation, networks, problems  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: evaluate every n-th model starting at i")
    args = ap.parse_args()
    cfg = config.load(args.config)
    problem = problems.get(cfg)
    ev = evaluation.Evaluator(problem)
    a, b = map(int, args.shard.split("/"))
    out_dir = os.path.join(cfg["paths"]["results"], "per_model")
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(cfg["paths"]["runs"], "*", "w*_N*", "seed*", "model.eqx")))[a::b]
    print(f"{len(paths)} models", flush=True)
    k = 0
    for p in paths:
        rec = json.load(open(os.path.join(os.path.dirname(p), "record.json")))
        out = os.path.join(out_dir, f"{rec['schedule']}__w{rec['width']}_N{rec['N']}__seed{rec['seed']}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        net = networks.load(p, problem.make_net(jax.random.key(0), rec["width"], rec["depth"]))
        r = {k_: rec[k_] for k_ in ("schedule", "width", "depth", "N", "seed", "params")}
        r.update(ev(net, rec["schedule"]), eval_s=time.time() - t0)
        json.dump(r, open(out, "w"))
        k += 1
        if k % 10 == 0:
            print(f"  evaluated {k}", flush=True)
    print(f"[done] {k} newly evaluated", flush=True)


if __name__ == "__main__":
    main()
