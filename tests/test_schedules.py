"""Shared schedule and Gaussian formulas."""

import jax.numpy as jnp
import numpy as np

from triangular_paths import gaussian, schedules


def test_local_vp_endpoints_and_identity():
    L = jnp.log(jnp.asarray([1e-6, 1e-3, 0.3, 0.999, 1.0]))
    t = jnp.linspace(0, 1, 101)[:, None]
    s, q, qd = schedules.local_vp(t, L)
    assert np.allclose(s + q, 1, atol=1e-14)
    assert np.allclose(q[0], 0) and np.allclose(q[-1], 1)
    assert np.all(np.diff(np.asarray(q), axis=0) >= -1e-15)
    assert np.allclose(qd[:, -1], 1.0)                                    # M = 1: q = t


def test_local_slope_is_constant_and_matches_generic_formula():
    M = jnp.asarray([1e-4, 0.05, 0.7])
    t = jnp.linspace(0.01, 0.99, 50)[:, None]
    s, q, qd = schedules.local_vp(t, jnp.log(M))
    c_vp = gaussian.vp_slope(s, q, qd, M)
    c_gen = gaussian.slope(*schedules.vp_coeffs(s, q, qd), 1.0, M)
    assert np.allclose(c_vp, 0.5 * np.log(M), rtol=1e-10)
    assert np.allclose(c_gen, c_vp, rtol=1e-8)


def test_slope_is_half_log_variance_derivative():
    sig2, var0, h = 0.37, 4.0, 1e-5
    lv = lambda t: jnp.log((1 - t) ** 2 * var0 + t ** 2 * sig2)
    t = jnp.linspace(0.05, 0.95, 19)
    fd = 0.5 * (lv(t + h) - lv(t - h)) / (2 * h)
    assert np.allclose(gaussian.slope(*schedules.linear(t), var0, sig2), fd, rtol=1e-7)


def test_global_solver_hermite_and_objective():
    rng = np.random.default_rng(0)
    M = np.exp(rng.uniform(-9, -0.5, (40, 2)))
    w = rng.uniform(size=40)
    w /= w.sum()
    tab = schedules.solve_global_vp(M, w, n_intervals=800, n_gl=8, s_min=1e-14, n_t=512)
    assert np.allclose(tab["s"][0], 1) and np.allclose(tab["s"][-1], 0)
    assert np.all(np.diff(tab["s"], axis=0) <= 0)
    J = schedules.J_local(np.log(M), w)
    assert J <= tab["J_glob"]                                            # local beats global
    s, q, qd = schedules.global_vp(jnp.asarray(tab["t"][1:-1]), {k: jnp.asarray(tab[k]) for k in ("s", "qdot", "dqdot")})
    assert np.allclose(s, tab["s"][1:-1], atol=1e-12)


def test_gauss_fit_kl():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 3))
    S = A @ A.T + np.eye(3)
    m = rng.normal(size=3)
    sig2 = np.array([0.5, 2.0, 1.0])
    Si = np.linalg.inv(S)
    ref = 0.5 * (np.trace(Si @ np.diag(sig2)) + m @ Si @ m - 3 + np.log(np.linalg.det(S) / np.prod(sig2)))
    kl, flag = gaussian.gauss_fit_kl(m, S, sig2)
    assert abs(kl - ref) < 1e-10 and flag == 0
    assert abs(gaussian.kl_1d(0.3, 1.2, 0.7) - (np.log(1.2 / 0.7) + (0.49 + 0.09) / 2.88 - 0.5)) < 1e-14
