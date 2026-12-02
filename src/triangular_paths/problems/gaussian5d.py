"""
5-D anisotropic conditional Gaussian with 2-D conditioning.

    Y = (Y1, Y2),  Y_i ~ N(0, y_scale^2) conditioned on [-y_lim, y_lim] (sampled exactly by inverse CDF)
    U0 ~ N(0, sigma0^2 I_5)
    U1 | Y = y ~ N(0, diag sigma(y)^2),   sigma_j(y) = sigma0 exp(-a_j - lam_j g(y)),
    g(y) = 1/2 + 1/4 (tanh(y1 / g_scale) + tanh(y2 / g_scale))

Diagonal (matrix-valued) schedules I_t = A u0 + B u1, one VP schedule per coordinate:
    linear   A = (1 - t) I, B = t I
    global   q_j(t) from the y-averaged optimum (``scripts/precompute_global_schedule.py``)
    local    q_j(t, y) locally optimal; c_j = L_j / 2 = log(sigma_j / sigma0), constant in t

The network works in z = u / sigma0: inputs (t, y * y_input_scale, z), output f = v / sigma0.  With
``arch: diag_linear`` it is the structured model f = diag(c_theta(t, y)) z.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm, qmc

from .. import gaussian, networks, schedules

F64 = jnp.float64


def sobol_normals(n, seed, d):
    """Scrambled-Sobol standard normals (n, d)."""
    u = qmc.Sobol(d=d, scramble=True, seed=seed).random(n)
    return np.asarray(norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)), np.float64)


class Gaussian5D:
    name = "gaussian5d"

    def __init__(self, cfg, load_table=True):
        p = cfg["problem"]
        self.cfg = cfg
        self.d_u, self.d_y = p["d_u"], p["d_y"]
        self.sig0, self.y_lim, self.y_scale = float(p["sigma0"]), float(p["y_lim"]), float(p["y_scale"])
        self.a, self.lam, self.g_scale = np.asarray(p["a"], F64), np.asarray(p["lam"], F64), float(p["g_scale"])
        self.arch, self.y_in = cfg["model"]["arch"], float(cfg["model"]["y_input_scale"])
        self.t_eps = float(cfg["train"]["t_eps"])
        self.schedules = tuple(cfg["schedules"])
        self.state_scale = self.sig0                # the flow state is z = u / sigma0
        a_tr = self.y_lim / self.y_scale
        self._phi_lo = 0.5 * (1.0 + jax.scipy.special.erf(-a_tr / np.sqrt(2.0)))
        self.z_trunc = (1.0 - self._phi_lo) - self._phi_lo      # mass of N(0, 1) on [-a, a]
        self.table_path = os.path.join(cfg["paths"]["cache"], "global_schedule.npz")
        self.gtab = self.load_table() if load_table else None

    def load_table(self):
        if not os.path.exists(self.table_path):
            raise FileNotFoundError(f"{self.table_path} missing: run scripts/precompute_global_schedule.py")
        z = np.load(self.table_path)
        return {k: jnp.asarray(z[k]) for k in ("s", "qdot", "dqdot")}

    # ------------------------------------------------------------- target ------
    def g(self, y):
        y = jnp.asarray(y)
        return 0.5 + 0.25 * (jnp.tanh(y[..., 0] / self.g_scale) + jnp.tanh(y[..., 1] / self.g_scale))

    def log_sigma(self, y):
        return jnp.log(self.sig0) - self.a - self.lam * self.g(y)[..., None]

    def sigma(self, y):
        return jnp.exp(self.log_sigma(y))

    def log_M(self, y):
        return 2.0 * (self.log_sigma(y) - jnp.log(self.sig0))

    def sample_y(self, key, n):
        u = jax.random.uniform(key, (n, self.d_y), F64)
        return self.y_scale * jax.scipy.special.ndtri(self._phi_lo + u * self.z_trunc)

    def y_quadrature(self, n):
        """n x n product Gauss-Legendre on the square with nu_Y weights summing to 1."""
        x, w = np.polynomial.legendre.leggauss(n)
        x, w = self.y_lim * x, self.y_lim * w * np.exp(-0.5 * (self.y_lim * x / self.y_scale) ** 2)
        Y1, Y2 = np.meshgrid(x, x, indexing="ij")
        Wt = np.outer(w, w)
        return np.stack([Y1.ravel(), Y2.ravel()], -1), (Wt / Wt.sum()).ravel()

    def sample_pair(self, ky, k0, k1, n):
        """(y, z0, z1) with standard-normal z: u0 = sigma0 z0, u1 = sigma(y) z1."""
        return (self.sample_y(ky, n), jax.random.normal(k0, (n, self.d_u), F64),
                jax.random.normal(k1, (n, self.d_u), F64))

    def fresh_draw(self, key, n):
        ky, k0, k1, kt = jax.random.split(key, 4)
        return (jax.random.uniform(kt, (n,), F64, self.t_eps, 1.0 - self.t_eps),) + self.sample_pair(ky, k0, k1, n)

    # ---------------------------------------------------------- schedules ------
    def _shape(self, t, y):
        return jnp.broadcast_shapes(jnp.shape(t), jnp.shape(y)[:-1]) + (self.d_u,)

    def vp(self, sched, t, y):
        """(s, q, qdot) of a VP schedule, each (..., d_u)."""
        shp = self._shape(t, y)
        if sched == "global":
            out = schedules.global_vp(t, self.gtab)
        else:
            out = schedules.local_vp(jnp.asarray(t)[..., None], self.log_M(y))
        return tuple(jnp.broadcast_to(a, shp) for a in out)

    def coeffs(self, sched, t, y):
        if sched == "linear":
            return schedules.linear(jnp.broadcast_to(jnp.asarray(t)[..., None], self._shape(t, y)))
        return schedules.vp_coeffs(*self.vp(sched, t, y))

    def slope(self, sched, t, y):
        """Exact c_j(t, y), finite on [0, 1]."""
        sig2 = self.sigma(y) ** 2
        if sched == "linear":
            t = jnp.asarray(t)[..., None]
            return gaussian.slope(1 - t, t, -1.0, 1.0, self.sig0 ** 2, sig2)
        if sched == "local":
            return 0.5 * self.log_M(y) + 0.0 * jnp.asarray(t)[..., None]
        return gaussian.vp_slope(*self.vp(sched, t, y), sig2 / self.sig0 ** 2)

    def interpolate(self, sched, t, y, z0, z1):
        """I_t, dI_t in u units from standard-normal (z0, z1)."""
        al, be, ad, bd = self.coeffs(sched, t, y)
        u0, u1 = self.sig0 * z0, self.sigma(y) * z1
        return al * u0 + be * u1, ad * u0 + bd * u1

    # ------------------------------------------------------------ network ------
    def make_net(self, key, width, depth=3):
        if self.arch == "diag_linear":
            return networks.DiagLinearNet(key, self.d_y, self.d_u, width, depth)
        return networks.mlp(key, self.d_y + self.d_u, self.d_u, width, depth)

    def apply(self, net, t, y, z):
        """f_theta for batched t (...), y (..., d_y), z (..., d_u) -> (..., d_u) float32."""
        shp = jnp.broadcast_shapes(jnp.shape(t), y.shape[:-1], z.shape[:-1])
        t = jnp.broadcast_to(t, shp)[..., None]
        y = jnp.broadcast_to(y, shp + (self.d_y,))
        z = jnp.broadcast_to(z, shp + (self.d_u,))
        x = jnp.concatenate([t, y * self.y_in, z], -1).astype(jnp.float32).reshape(-1, 1 + self.d_y + self.d_u)
        return jax.vmap(net)(x).reshape(shp + (self.d_u,))

    def batch(self, sched, t, y, z0, z1):
        """(t, y, I / sigma0, dI / sigma0) in float32; targets computed in float64."""
        I, dI = self.interpolate(sched, t, y, z0, z1)
        f32 = lambda a: a.astype(jnp.float32)
        return f32(t), f32(y), f32(I / self.sig0), f32(dI / self.sig0)

    def loss(self, net, t, y, z, target):
        return jnp.mean(jnp.sum((self.apply(net, t, y, z) - target) ** 2, -1))

    def rel_vel(self, net, sched, tup):
        t, y, z0, z1 = tup
        I, _ = self.interpolate(sched, t, y, z0, z1)
        vs = self.slope(sched, t, y) * I
        v = self.sig0 * self.apply(net, t, y, I / self.sig0).astype(F64)
        return jnp.sqrt(((v - vs) ** 2).sum() / (vs ** 2).sum())

    # --------------------------------------------------------- evaluation ------
    def field(self, net):
        return lambda t, ys, z: self.apply(net, t, ys, z).astype(F64)

    def kl(self, u, ys):
        """Gaussian-fit KL(N(0, Sigma(y)) || N(m_hat, S_hat)) from the full sample moments."""
        return gaussian.whitened_kl(u, jnp.asarray(self.sigma(jnp.asarray(ys))))[0]

    def eval_draws(self):
        e = self.cfg["eval"]
        yg, wg = self.y_quadrature(e["grid_nodes"])
        names = list(e["rep_y"])
        return {"shared_x0": False, "grid_y": yg, "grid_w": wg,
                "grid_x0": sobol_normals(e["grid_n"], e["key"], self.d_u),
                "rep_names": names, "rep_y": np.asarray([e["rep_y"][k] for k in names], F64),
                "rep_x0": sobol_normals(e["rep_n"], e["key"] + 1, self.d_u),
                "vel_key": jax.random.split(jax.random.key(e["key"]), 8)[1], "n_vel": e["n_vel"]}
