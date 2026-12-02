"""Sampling: integrate the learned u-flow with y frozen."""

import diffrax
import jax.numpy as jnp


def heun(field, ys, x0, n_steps):
    """x(1) of dx/dt = field(t, y, x) for every conditioning value.

    ys (Y, d_y), x0 (N, d_u) shared across y -> (Y, N, d_u).  Fixed-step Heun on a uniform grid.
    """
    ysb = ys[:, None, :]
    x = jnp.broadcast_to(x0[None], (ys.shape[0],) + x0.shape).astype(jnp.float64)
    sol = diffrax.diffeqsolve(diffrax.ODETerm(lambda t, x, args: field(t, ysb, x)), diffrax.Heun(), 0.0, 1.0,
                              None, x, stepsize_controller=diffrax.StepTo(jnp.linspace(0.0, 1.0, n_steps + 1)),
                              saveat=diffrax.SaveAt(t1=True), max_steps=n_steps + 1)
    return sol.ys[0]
