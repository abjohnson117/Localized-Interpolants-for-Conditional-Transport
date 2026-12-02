"""
Precompute the global (y-averaged optimal) diagonal VP schedule of the 5-D benchmark: one q_j(t) per
coordinate, from ``triangular_paths.schedules.solve_global_vp`` on a Gauss-Legendre y-quadrature.
About 10 minutes on CPU.

Writes <output_dir>/cache/global_schedule.npz (t, s = 1 - q, qdot, dqdot, F1) and global_schedule.json
(settings, objectives J_glob >= J_loc, sha256 of the tables).

  CUDA_VISIBLE_DEVICES="" python scripts/precompute_global_schedule.py --config configs/gaussian5d.yaml
"""

import argparse
import json
import os
import time

import numpy as np

from triangular_paths import config, problems, schedules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gaussian5d.yaml")
    cfg = config.load(ap.parse_args().config)
    problem = problems.get(cfg, load_table=False)
    g = cfg["global_schedule"]
    t0 = time.time()
    Y, w = problem.y_quadrature(g["n_y"])
    L = np.asarray(problem.log_M(Y))
    tab = schedules.solve_global_vp(np.exp(L), w, g["n_intervals"], g["n_gl"], float(g["s_min"]), g["n_t"])
    arrays = {k: tab[k] for k in ("t", "s", "qdot", "dqdot", "F1")}
    meta = {"settings": g, "J_glob": tab["J_glob"], "J_loc": schedules.J_local(L, w),
            "sha256_tables": schedules.checksum(arrays), "runtime_s": time.time() - t0}
    meta["J_loc_le_J_glob"] = bool(meta["J_loc"] <= meta["J_glob"])
    os.makedirs(cfg["paths"]["cache"], exist_ok=True)
    np.savez(problem.table_path, **arrays)
    with open(problem.table_path.replace(".npz", ".json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: meta[k] for k in ("J_glob", "J_loc", "sha256_tables", "runtime_s")}, indent=1))


if __name__ == "__main__":
    main()
