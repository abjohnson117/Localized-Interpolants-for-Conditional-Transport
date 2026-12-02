"""Benchmarks.  Each problem class provides the same interface:

    sample_pair(ky, k0, k1, n) -> (y, x0, x1)      fresh_draw(key, n) -> (t, y, x0, x1)
    make_net(key, width, depth)                     batch(sched, t, y, x0, x1) -> loss arguments
    loss(net, *batch)                               rel_vel(net, sched, (t, y, x0, x1))
    field(net), kl(u, ys), eval_draws(), state_scale, t_eps, schedules
"""

from .funnel import Funnel
from .gaussian5d import Gaussian5D

PROBLEMS = {"funnel": Funnel, "gaussian5d": Gaussian5D}


def get(cfg, **kw):
    return PROBLEMS[cfg["problem"]["name"]](cfg, **kw)
