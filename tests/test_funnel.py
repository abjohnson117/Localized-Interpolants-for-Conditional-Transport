"""2-D funnel: the paper's setup."""

import hashlib

import jax
import jax.numpy as jnp
import numpy as np

from triangular_paths import config, networks, problems, schedules, training

CFG = config.load("configs/funnel.yaml")
P = problems.get(CFG)
TT, YY = np.meshgrid(np.linspace(1e-2, 1 - 1e-2, 200), np.linspace(-24, 24, 200))


def test_paper_table_and_lipschitz_suprema():
    h = hashlib.sha256(open(config.resolve(CFG["problem"]["global_table"]), "rb").read()).hexdigest()
    assert h == "e76c4c07d4edf52f48d4d24670acfa280ab7b34cb6fb0ecc22cd324ef0f83928"
    sup = {s: float(np.abs(np.asarray(P.slope(s, TT, YY))).max()) for s in P.schedules}
    assert abs(sup["linear"] - 90.1) < 0.05 and abs(sup["global"] - 14.6) < 0.05 and abs(sup["local"] - 5.7) < 0.05


def test_paper_table_is_the_global_optimum():
    """The shared solver, on the y-grid weighted by N(0, sigma0^2), recovers the paper's table."""
    ys = np.linspace(-30, 30, 6001)
    w = np.exp(-ys ** 2 / 200)
    tab = schedules.solve_global_vp(np.asarray(P.M(jnp.asarray(ys)))[:, None], w / w.sum(), 2000, 8, 1e-14, 1024)
    beta = np.sqrt(np.interp(np.asarray(P.gt["tg"]), tab["t"], 1 - tab["s"][:, 0]))
    assert np.abs(beta - np.asarray(P.gt["bt"])).max() < 0.01


def test_coefficients():
    for s in P.schedules:
        a0, b0, _, _ = P.coeffs(s, 1e-9, jnp.asarray(YY[:, 0]))
        a1, b1, _, _ = P.coeffs(s, 1 - 1e-9, jnp.asarray(YY[:, 0]))
        assert float(jnp.abs(a0 - 1).max() + jnp.abs(b0).max() + jnp.abs(a1).max() + jnp.abs(b1 - 1).max()) < 2e-3
        h, tc, yc = 1e-4, jnp.linspace(0.05, 0.95, 19)[:, None], jnp.linspace(-24, 24, 49)[None, :]
        lv = lambda t: jnp.log(sum(x ** 2 * v for x, v in zip(P.coeffs(s, t, yc)[:2], (P.sig0 ** 2, P.sigma(yc) ** 2))))
        fd = 0.5 * (lv(tc + h) - lv(tc - h)) / (2 * h)
        assert float(jnp.max(jnp.abs(fd - P.slope(s, tc, yc)) / (1 + jnp.abs(fd)))) < (2e-2 if s == "global" else 1e-5)


def test_network():
    nets = [P.make_net(jax.random.key(0), w) for w in (16, 32, 64, 128, 256)]
    assert [networks.count_params(n) for n in nets] == [642, 2306, 8706, 33794, 133122]
    assert {str(a.dtype) for a in jax.tree_util.tree_leaves(nets[0]) if hasattr(a, "dtype")} == {"float32"}


def test_fixed_data_protocol():
    pool = training.pool(P, 3000, 2048)
    assert all(np.array_equal(a, b) for a, b in zip(pool, training.pool(P, 3000, 2048)))
    assert float(jnp.abs(pool[0]).max()) <= P.y_clip
    n, data = 512, tuple(a[:512] for a in pool)
    key = jax.random.fold_in(training.seed_keys(3000)[1], 17)
    B = {s: P.batch(s, *training.draw_batch(P, key, data, n, 3000)) for s in P.schedules}
    assert all(np.array_equal(B[s][0], B["linear"][0]) and np.array_equal(B[s][1], B["linear"][1]) for s in P.schedules)
    idx = np.asarray(jax.random.randint(jax.random.split(key)[0], (3000,), 0, n))
    assert np.array_equal(np.asarray(B["local"][1]), np.asarray(data[0][idx]))
    held = np.asarray(training.heldout_tuples(P, jax.random.key(CFG["eval"]["vel_key"]), 50000)[1])
    inner = lambda a: a[np.abs(a) < P.y_clip]
    assert len(np.intersect1d(inner(held), inner(np.asarray(pool[0])))) == 0
