"""5-D benchmark: target law, diagonal schedules, structured network, training pairing.
Uses a coarse global table computed on the fly, so the 10-minute precompute is not needed."""

import jax
import jax.numpy as jnp
import numpy as np

from triangular_paths import config, networks, problems, schedules, training

CFG = config.load("configs/gaussian5d.yaml")
P = problems.get(CFG, load_table=False)
_Y, _W = P.y_quadrature(24)
_T = schedules.solve_global_vp(np.exp(np.asarray(P.log_M(_Y))), _W, 1000, 8, 1e-20, 512)
P.gtab = {k: jnp.asarray(_T[k]) for k in ("s", "qdot", "dqdot")}


def test_sigma_table_and_ordering():
    for name, ref in CFG["checks"]["sigma_at"].items():
        y = jnp.asarray([float(v) for v in name.strip("()").split(",")])
        assert np.allclose(np.asarray(P.sigma(y)), ref, rtol=float(CFG["checks"]["sigma_rtol"])), name
    y = jax.random.uniform(jax.random.key(0), (5000, 2), jnp.float64, -P.y_lim, P.y_lim)
    assert np.all(np.diff(np.asarray(P.sigma(y)), axis=1) < 0)


def test_y_sampling_law():
    y = np.asarray(P.sample_y(jax.random.key(1), 400_000))
    assert np.all(np.abs(y) <= P.y_lim)
    a = P.y_lim / P.y_scale
    var = P.y_scale ** 2 * (1 - 2 * a * np.exp(-a * a / 2) / np.sqrt(2 * np.pi) / float(P.z_trunc))
    assert abs(y.mean()) < 5e-3 * P.y_scale and np.allclose(y.var(0), var, rtol=1e-2)
    assert abs(_W.sum() - 1) < 1e-12


def test_schedules_endpoints_and_slopes():
    y = jax.random.uniform(jax.random.key(2), (64, 2), jnp.float64, -P.y_lim, P.y_lim)
    for s in P.schedules:
        a0, b0, _, _ = P.coeffs(s, jnp.full(64, 1e-12), y)
        a1, b1, _, _ = P.coeffs(s, jnp.full(64, 1 - 1e-12), y)
        assert np.allclose(a0, 1, atol=1e-5) and np.allclose(b0, 0, atol=1e-5)
        assert np.allclose(a1, 0, atol=1e-5) and np.allclose(b1, 1, atol=1e-5)
        h = 1e-5
        t = jnp.full(64, 0.4)
        lv = lambda tt: jnp.log(sum(x ** 2 * v for x, v in zip(P.coeffs(s, tt, y)[:2], (P.sig0 ** 2, P.sigma(y) ** 2))))
        fd = 0.5 * (lv(t + h) - lv(t - h)) / (2 * h)
        assert np.allclose(P.slope(s, t, y), fd, rtol=1e-4, atol=1e-6), s


def test_structured_network():
    net = P.make_net(jax.random.key(0), 128)
    assert isinstance(net, networks.DiagLinearNet)
    assert networks.count_params(net) == 3 * 128 + 128 + 2 * (128 * 128 + 128) + 128 * 5 + 5
    z = jax.random.normal(jax.random.key(1), (4, 5))
    f = P.apply(net, jnp.full(4, 0.3), jnp.ones((4, 2)), z)
    c = P.apply(net, jnp.full(4, 0.3), jnp.ones((4, 2)), jnp.ones((4, 5)))
    assert np.allclose(f, c * z, rtol=1e-5)                                # f = diag(c(t, y)) z


def test_same_batches_and_init_across_schedules():
    key = jax.random.fold_in(training.seed_keys(0)[1], 5)
    B = {s: P.batch(s, *training.draw_batch(P, key, None, 0, 256)) for s in P.schedules}
    assert all(np.array_equal(B[s][0], B["linear"][0]) and np.array_equal(B[s][1], B["linear"][1]) for s in P.schedules)
    n1, n2 = (P.make_net(training.seed_keys(0)[0], 16) for _ in range(2))
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(n1), jax.tree_util.tree_leaves(n2)))


def test_training_reproducible():
    tc = dict(CFG["train"], steps=20, batch=64, chunk=10)
    runs = [training.train_group(P, "local", [0, 1], 16, 3, tc)[1] for _ in range(2)]
    assert np.array_equal(runs[0], runs[1]) and np.all(np.isfinite(runs[0]))
