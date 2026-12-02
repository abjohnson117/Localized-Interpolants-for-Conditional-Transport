"""
Flow-matching training, shared by every benchmark.

All seeds of one (schedule, width, data) group are trained together under ``filter_vmap`` in jitted
``lax.scan`` chunks.  Randomness per seed s (schedule independent, so schedules are paired):

    fold_in(key(s), 0)   network initialisation
    fold_in(key(s), 1)   data key; the minibatch of step k uses fold_in(data key, k)
    fold_in(key(s), 2)   the fixed pool of (y, x0, x1) pairs for the sample-complexity sweep
    fold_in(key(s), 3)   interpolation times of the train-set velocity error

Fresh samples (data = None): each step draws a new minibatch with ``problem.fresh_draw``.
Fixed data: the size-N dataset is the first N rows of the pool (nested in N); each step takes
``batch`` indices uniformly with replacement and fresh times t ~ U[t_eps, 1 - t_eps].
"""

import hashlib
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import networks as nw

F64 = jnp.float64


def seed_keys(seed):
    k = jax.random.key(seed)
    return tuple(jax.random.fold_in(k, i) for i in range(4))


def make_optimizer(tc):
    return optax.adamw(tc["lr"], b1=tc["b1"], b2=tc["b2"], eps=tc["eps"], weight_decay=tc["weight_decay"])


def pool(problem, seed, n):
    """Fixed per-seed pool of n pairs (y, x0, x1)."""
    return problem.sample_pair(*jax.random.split(seed_keys(seed)[2], 3), n)


def pool_hash(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()


def heldout_tuples(problem, key, n):
    """(t, y, x0, x1) from keys never used in training."""
    kt, ky, k0, k1 = jax.random.split(key, 4)
    return (jax.random.uniform(kt, (n,), F64, problem.t_eps, 1 - problem.t_eps),) + problem.sample_pair(ky, k0, k1, n)


def train_tuples(problem, seed, data, n_eval):
    """Training pairs (cycled if N < n_eval) with fixed fresh times: the train-set velocity error."""
    idx = jnp.arange(n_eval) % data[0].shape[0]
    t = jax.random.uniform(seed_keys(seed)[3], (n_eval,), F64, problem.t_eps, 1 - problem.t_eps)
    return (t,) + tuple(d[idx] for d in data)


def draw_batch(problem, key, data, n, batch):
    """Raw minibatch (t, y, x0, x1): fresh if data is None, else indices into the first n rows."""
    if data is None:
        return problem.fresh_draw(key, batch)
    ki, kt = jax.random.split(key)
    idx = jax.random.randint(ki, (batch,), 0, n)
    t = jax.random.uniform(kt, (batch,), F64, problem.t_eps, 1.0 - problem.t_eps)
    return (t,) + tuple(d[idx] for d in data)


def train_group(problem, sched, seeds, width, depth, tc, data=None, traces=None):
    """Train one model per seed.  data: per-seed stacked (y, x0, x1) of equal length N, or None.
    traces: {name: (t, y, x0, x1) with a leading seed axis}; the relative velocity error on each is
    recorded every ``chunk`` steps.  Returns (nets, losses (S, steps), {name: (S, K)}, steps, wall)."""
    steps, batch, chunk = tc["steps"], tc["batch"], min(tc["chunk"], tc["steps"])
    opt = make_optimizer(tc)
    nets = nw.stack([problem.make_net(seed_keys(s)[0], width, depth) for s in seeds])
    opt_state = eqx.filter_vmap(lambda m: opt.init(eqx.filter(m, eqx.is_array)), in_axes=(eqx.if_array(0),))(nets)
    dkeys = jnp.stack([seed_keys(s)[1] for s in seeds])
    n = 0 if data is None else data[0].shape[1]

    def one(net, opt_state, dkey, dat, step0):
        params, static = eqx.partition(net, eqx.is_array)

        def body(carry, i):
            p, st = carry
            m = eqx.combine(p, static)
            raw = draw_batch(problem, jax.random.fold_in(dkey, step0 + i), dat, n, batch)
            loss, g = eqx.filter_value_and_grad(problem.loss)(m, *problem.batch(sched, *raw))
            upd, st = opt.update(g, st, eqx.filter(m, eqx.is_array))
            return (eqx.apply_updates(p, upd), st), loss

        (params, opt_state), losses = jax.lax.scan(body, (params, opt_state), jnp.arange(chunk))
        return eqx.combine(params, static), opt_state, losses

    run = eqx.filter_jit(eqx.filter_vmap(one, in_axes=(eqx.if_array(0), eqx.if_array(0), 0,
                                                       None if data is None else 0, None)))
    vel = eqx.filter_jit(eqx.filter_vmap(lambda m, tup: problem.rel_vel(m, sched, tup), in_axes=(eqx.if_array(0), 0)))
    traces = traces or {}
    rec = {k: [np.asarray(vel(nets, tup))] for k, tup in traces.items()}
    losses, tsteps, t0 = [], [0], time.time()
    for step in range(0, steps, chunk):
        nets, opt_state, l = run(nets, opt_state, dkeys, data, jnp.asarray(step, jnp.int32))
        losses.append(np.asarray(l))
        for k, tup in traces.items():
            rec[k].append(np.asarray(vel(nets, tup)))
        tsteps.append(step + chunk)
    return (nets, np.concatenate(losses, 1), {k: np.stack(v, 1) for k, v in rec.items()}, np.asarray(tsteps),
            time.time() - t0)
