# Localized Conditional Transport in Triangular Flows

Code for the experiments and figures of [*Localized Conditional Transport in Triangular Flows*](https://openreview.net/forum?id=olIlkc8ZBo&noteId=olIlkc8ZBo).

Triangular transport serves as an effective mathematical base for generative modeling as it explains the structure of conditional sampling as the product of training over joint distribution samples `(y,u) ~ ν`. Using popular approaches like flow matching and stochastic interpolants, one may build dynamic triangular transport formulations (deemed a *triangular flow*) that sample from desired conditionals `ν(· \| y)`. Importantly, triangular approaches (in general) *amortize* the cost of sampling from arbitrarily many conditionals over just the training procedure: one trained model may be called to sample from `ν(· \| yi)` for many `i`. However, such an amortized model learns to average over many `y`, leading to a quick, yet generalized, conditional sampler.

This repository houses experiments tackling the question as to whether such triangular/amortized models can be specified during their training. The basis of such experiments is built on the following observation: in building triangular flows, observations `y` are always kept fixed over an entire trajectory while the parameter/signal `u` is transported. The corresponding velocity induced by flow-matching-type approcahes is built using an interpolant `I_t = α_t u0 + β_t u1`. On two different Gaussian-conditional benchmarks, this code allows for the comparison of three different interpolation schedules (defined below), including schedules that are allowed to deviate from observation to observation `(α_t(y), β_t(y))`. Experiments are explained in the corresponding paper, whereas code structure and setup are given here.

| schedule | definition |
|---|---|
| `linear` | `(α_t, β_t) = (1 − t, t)` |
| `global` | variance-preserving; minimises the y-averaged Lipschitz energy `E_Y ∫ ‖∇_u v_t^U‖²_F dt` |
| `local`  | variance-preserving; minimises the same energy for each conditional `ν(· \| y)` separately (depends on `y`) |

## Repository layout

```
configs/          one YAML per benchmark: every setting of the experiment
  funnel.yaml       2-D funnel, ν(·|y) = N(0, σ(y)²)
  gaussian5d.yaml   5-D anisotropic Gaussian with 2-D conditioning, structured model diag(c_θ(t, y)) z
src/triangular_paths/
  schedules.py      linear / local / global VP schedules, global-optimum solver
  gaussian.py       exact velocity slopes, Gaussian KL formulas
  networks.py       the paper's MLP (float32) and the structured diagonal model
  training.py       multi-seed flow-matching trainer (fresh samples or fixed nested datasets)
  flows.py          Heun sampler
  evaluation.py     paper metrics: E_Y KL, KL at representative y, relative v^U error
  stats.py          geometric mean and 95% t-interval over seeds
  plotting.py       figure style and layouts
  problems/         funnel.py, gaussian5d.py: target, schedules, network I/O of each benchmark
scripts/
  train.py  evaluate.py  analyze.py         pipeline, for either benchmark (--config)
  precompute_global_schedule.py             5-D global schedule table (~10 min, CPU)
  make_figures.py                           every figure except the banana illustration
  banana_flow_example.py                    triangular-flow illustration (trains a small model)
  run_all.sh                                everything, end to end
tests/            python -m tests.run_tests
data/             funnel_global_vp.npz: the paper's precomputed global schedule for the funnel
figures/          the figures, .png and .pdf
outputs/          trained models and results (created by the scripts, not tracked)
```

## Setup

```bash
conda create -n triangular-paths python=3.13 && conda activate triangular-paths
pip install -r requirements.txt            # pip install "jax[cuda12]==0.7.2" for GPUs
git clone https://github.com/abjohnson117/triangular-transport-v-mcmc.git
pip install -e triangular-transport-v-mcmc  # provides the MLP and flow trainer
pip install -e .
python -m tests.run_tests
```

## Reproducing the results

```bash
bash scripts/run_all.sh          # tests, both benchmarks, all figures (GPU=1 to pick a device)
```

On one GPU the full run takes about an hour: roughly 5 minutes of training and 20–30 minutes of evaluation per benchmark, plus the 5-D global-schedule precompute on CPU. Every step skips finished work. Step by step:

```bash
python scripts/precompute_global_schedule.py --config configs/gaussian5d.yaml
python scripts/train.py    --config configs/funnel.yaml --sweep capacity            # widths 16–256, fresh samples
python scripts/train.py    --config configs/funnel.yaml --sweep sample_complexity   # width 128, N = 512 … 131 072
python scripts/evaluate.py --config configs/funnel.yaml                             # --shard i/n to split
python scripts/analyze.py  --config configs/funnel.yaml                             # results/summary_*.csv
python scripts/make_figures.py
```