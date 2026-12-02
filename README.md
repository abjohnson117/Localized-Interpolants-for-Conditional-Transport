# Local Interpolation for Conditional Transport in Triangular Flows

Code for the experiments and figures of *Local Interpolation for Conditional Transport in Triangular Flows*.

A triangular flow keeps the observation `y` fixed and transports only `u`. Its velocity is learned by flow matching on an interpolant `I_t = α_t u0 + β_t u1`. We compare three interpolation schedules on Gaussian-conditional benchmarks, where the exact velocity is available in closed form:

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

## Figures

| slide | figure | produced by |
|---|---|---|
| Triangular flows through stochastic interpolants | `triangular_flow_banana` | `scripts/banana_flow_example.py` |
| Conditional Gaussian setting: example schedules | `schedule_families` | `scripts/make_figures.py` |
| 2D funnel benchmark | `funnel_illustration` | `scripts/make_figures.py` |
| 2D funnel: parameter efficiency | `funnel_kl_vs_params`, `funnel_velocity_vs_params` | `funnel.yaml`, capacity sweep |
| 2D funnel: sample efficiency | `funnel_kl_vs_N`, `funnel_velocity_vs_N` | `funnel.yaml`, sample-complexity sweep |
| 5D benchmark: parameter efficiency | `g5d_kl_vs_params`, `g5d_velocity_vs_params` | `gaussian5d.yaml`, capacity sweep |
| 5D benchmark: sample efficiency | `g5d_kl_vs_N`, `g5d_velocity_vs_N` | `gaussian5d.yaml`, sample-complexity sweep |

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

### Protocol

- **Training:** AdamW (lr 3·10⁻⁴, weight decay 10⁻⁴), batch 3000, 4000 steps, `t ~ U[0.002, 0.998]`, 10 seeds.
- **Pairing:** at fixed seed, all three schedules share the network initialisation, every minibatch, and the interpolation times.
- **Sample-complexity datasets:** nested prefixes of one pool of 131 072 pairs per seed.
- **Reported values:** every point is the geometric mean over seeds with a 95% t-interval.
- **Evaluation randomness:** comes from keys never used in training.

Details are in the config files and the module docstrings.

### Reproducibility

The consolidated code was checked against the original experiment code:
- **Inputs:** it draws bit-identical training minibatches and datasets.
- **Metrics:** it reproduces every per-model metric of the original trained models to ≤ 4·10⁻¹² relative error.
- **5-D global table:** it recomputes the original table with the same SHA-256.

Retraining on a GPU is not bit-reproducible from run to run, in this code or the original. Individual losses differ by about 10⁻³, so retrained results agree with the reported ones up to seed-level noise.
