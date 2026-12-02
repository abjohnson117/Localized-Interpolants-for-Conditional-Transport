"""
Train the velocity models of one benchmark.

  capacity            widths x schedules x seeds, fresh samples every step
  sample_complexity   width w x schedules x seeds on fixed nested datasets of N pairs

Writes <output_dir>/runs/<schedule>/w<width>_N<N|fresh>/seed<s>/{model.eqx, curves.npz, record.json}.
The width-w fresh-sample models of the capacity sweep are the N = fresh reference of the sample-
complexity sweep.  Finished groups are skipped.

  python scripts/train.py --config configs/funnel.yaml --sweep capacity
  python scripts/train.py --config configs/gaussian5d.yaml --sweep sample_complexity --schedules local
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import json  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from triangular_paths import config, networks, problems, training  # noqa: E402


def run_dir(cfg, sched, width, n):
    return os.path.join(cfg["paths"]["runs"], sched, f"w{width}_N{n}")


def save_group(cfg, problem, sched, width, n, seeds, out, extra):
    nets, losses, traces, tsteps, wall = out
    for i, s in enumerate(seeds):
        sdir = os.path.join(run_dir(cfg, sched, width, n), f"seed{s}")
        os.makedirs(sdir, exist_ok=True)
        net = networks.unstack(nets, i)
        networks.save(os.path.join(sdir, "model.eqx"), net)
        np.savez(os.path.join(sdir, "curves.npz"), loss=losses[i], trace_steps=tsteps,
                 **{f"{k}_trace": v[i] for k, v in traces.items()})
        rec = {"problem": problem.name, "schedule": sched, "width": width, "depth": cfg["model"]["depth"],
               "N": n, "seed": s, "params": networks.count_params(net), "train": cfg["train"],
               "group_wall_s": wall, "finite": bool(np.all(np.isfinite(losses[i]))),
               **{f"final_{k}_rel_vel": float(v[i, -1]) for k, v in traces.items()}, **extra(i)}
        with open(os.path.join(sdir, "record.json"), "w") as fh:
            json.dump(rec, fh, indent=1)
    print(f"[done] {sched} w={width} N={n}  {wall:.0f}s  loss {losses[:, -100:].mean():.4g}  "
          f"held-out rel vel {np.exp(np.log(traces['test'][:, -1]).mean()):.4g}", flush=True)


def done(cfg, sched, width, n, seeds):
    return all(os.path.exists(os.path.join(run_dir(cfg, sched, width, n), f"seed{s}", "model.eqx")) for s in seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sweep", required=True, choices=["capacity", "sample_complexity"])
    ap.add_argument("--schedules", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*")
    args = ap.parse_args()
    cfg = config.load(args.config)
    problem = problems.get(cfg)
    tc, depth = cfg["train"], cfg["model"]["depth"]
    seeds = args.seeds or tc["seeds"]
    sw = cfg["sweeps"][args.sweep]
    test = training.heldout_tuples(problem, jax.random.key(tc["trace"]["key"]), tc["trace"]["n"])
    test = tuple(jnp.broadcast_to(a, (len(seeds),) + a.shape) for a in test)
    for sched in args.schedules or problem.schedules:
        if args.sweep == "capacity":
            for w in sw["widths"]:
                if done(cfg, sched, w, "fresh", seeds):
                    print("[skip]", sched, w, "fresh", flush=True)
                    continue
                out = training.train_group(problem, sched, seeds, w, depth, tc, traces={"test": test})
                save_group(cfg, problem, sched, w, "fresh", seeds, out, lambda i: {})
            continue
        pools = [training.pool(problem, s, max(sw["sizes"])) for s in seeds]
        for n in sw["sizes"]:
            if done(cfg, sched, sw["width"], n, seeds):
                print("[skip]", sched, sw["width"], n, flush=True)
                continue
            data = tuple(jnp.stack([p[j][:n] for p in pools]) for j in range(3))
            tt = [training.train_tuples(problem, s, tuple(a[:n] for a in p), sw["n_train_eval"])
                  for s, p in zip(seeds, pools)]
            train = tuple(jnp.stack([x[j] for x in tt]) for j in range(4))
            out = training.train_group(problem, sched, seeds, sw["width"], depth, tc, data=data,
                                       traces={"test": test, "train": train})
            hashes = [training.pool_hash([a[:n] for a in p]) for p in pools]
            save_group(cfg, problem, sched, sw["width"], n, seeds, out, lambda i: {"dataset_sha256": hashes[i]})


if __name__ == "__main__":
    main()
