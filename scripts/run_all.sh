#!/usr/bin/env bash
# Reproduce every result and figure of the paper.  Each step skips finished work, so it can be rerun.
#   bash scripts/run_all.sh                    (GPU 0;  GPU=1 bash scripts/run_all.sh for another device)
#   bash scripts/run_all.sh funnel             (one benchmark only)
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${GPU:-0}
PROBLEMS=${@:-funnel gaussian5d}

python -m tests.run_tests
for p in $PROBLEMS; do
  cfg=configs/$p.yaml
  if [ "$p" = gaussian5d ] && [ ! -f outputs/gaussian5d/cache/global_schedule.npz ]; then
    CUDA_VISIBLE_DEVICES="" python scripts/precompute_global_schedule.py --config $cfg     # ~10 min, CPU
  fi
  CUDA_VISIBLE_DEVICES=$GPU python scripts/train.py --config $cfg --sweep capacity
  CUDA_VISIBLE_DEVICES=$GPU python scripts/train.py --config $cfg --sweep sample_complexity
  CUDA_VISIBLE_DEVICES=$GPU python scripts/evaluate.py --config $cfg
  python scripts/analyze.py --config $cfg
done
python scripts/make_figures.py
