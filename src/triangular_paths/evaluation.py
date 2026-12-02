"""
Per-model metrics used in the paper, on draws fixed by the config and independent of training:

  kl_weighted   E_Y KL(nu(.|y) || hat nu(.|y)) on the problem's y-grid with nu_Y weights
  kl_rep        KL at the representative conditionals
  vel_rel       relative L2 error of the learned v^U on held-out (t, y, u0, u1) tuples

Generated conditionals: Heun with ``n_heun`` steps from the shared reference draws, so every schedule
and seed is scored on identical randomness.  The KL estimator is the problem's (closed-form 1-D KL
for the funnel, Gaussian-fit KL from the full sample moments for the 5-D benchmark).

The conditionals are integrated in the same batches as in the original runs (funnel: grid and
representative y together; 5-D: grid, then all representative y).  float32 network evaluation on a
GPU rounds differently for different batch shapes, which moves small KL values by up to ~1%; keeping
the batches fixed reproduces the reported numbers exactly.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from . import flows, training

_samplers = {}


def sample(problem, net, ys, x0, n_steps):
    """Generated u (Y, N, d_u) at every y in ys."""
    key = (problem.name, n_steps)
    if key not in _samplers:
        _samplers[key] = eqx.filter_jit(lambda m, y, x: flows.heun(problem.field(m), y, x, n_steps))
    return problem.state_scale * _samplers[key](net, jnp.asarray(ys), jnp.asarray(x0))


class Evaluator:
    def __init__(self, problem):
        self.p = problem
        self.D = problem.eval_draws()
        self.n_heun = problem.cfg["eval"]["n_heun"]
        self.vel = training.heldout_tuples(problem, self.D["vel_key"], self.D["n_vel"])
        self._vel = {s: eqx.filter_jit(lambda net, tup, s=s: problem.rel_vel(net, s, tup)) for s in problem.schedules}

    def __call__(self, net, sched):
        D, p = self.D, self.p
        if D["shared_x0"]:          # one integration over grid + representative y (same reference draws)
            ys = np.concatenate([D["grid_y"], D["rep_y"]])
            kl = p.kl(sample(p, net, ys, D["grid_x0"], self.n_heun), ys)
            kl_grid, kl_rep = kl[:len(D["grid_y"])], kl[len(D["grid_y"]):]
        else:
            kl_grid = p.kl(sample(p, net, D["grid_y"], D["grid_x0"], self.n_heun), D["grid_y"])
            kl_rep = p.kl(sample(p, net, D["rep_y"], D["rep_x0"], self.n_heun), D["rep_y"])
        return {"kl_weighted": float(np.nansum(D["grid_w"] * kl_grid)), "kl_by_y": np.asarray(kl_grid).tolist(),
                "kl_rep": {k: float(v) for k, v in zip(D["rep_names"], kl_rep)},
                "vel_rel": float(self._vel[sched](net, self.vel))}
