"""
2-D funnel benchmark.

Target      y ~ N(0, sigma0^2) clipped to [-y_clip, y_clip];   u | y ~ N(0, sigma(y)^2),
            sigma(y) = exp(log sigma_lo + (log sigma_hi - log sigma_lo) sigmoid(y / ell))
Reference   u0 ~ N(0, sigma0^2)
Schedules   I_t = a u0 + b u1 on u only (the v^Y target is 0)
  linear    a = 1 - t, b = t
  local     locally optimal VP with M(y) = (sigma / sigma0)^2 clipped to m_clip
  global    the paper's precomputed Lipschitz-optimal VP table (tg, at, bt, atd, btd), applied by
            linear interpolation in t
Network     MLP (t, y, u) -> (v_y, v_u), float32;  loss mean[v_y^2 + (v_u - dI/dt)^2]
"""

import jax
import jax.numpy as jnp
import numpy as np

from .. import config, gaussian, networks, schedules

F64 = jnp.float64


class Funnel:
    name = "funnel"

    def __init__(self, cfg):
        p = cfg["problem"]
        self.cfg = cfg
        self.sig0, self.sig_lo, self.sig_hi, self.ell = (float(p[k]) for k in ("sigma0", "sigma_lo", "sigma_hi", "ell"))
        self.y_clip, self.m_clip = float(p["y_clip"]), tuple(float(v) for v in p["m_clip"])
        self.t_eps = float(cfg["train"]["t_eps"])
        self.schedules = tuple(cfg["schedules"])
        self.state_scale = 1.0                      # the flow state is u itself
        z = np.load(config.resolve(p["global_table"]))
        self.gt = {k: jnp.asarray(z[k]) for k in ("tg", "at", "bt", "atd", "btd")}

    # ------------------------------------------------------------- target ------
    def sigma(self, y):
        g = jax.nn.sigmoid(y / self.ell)
        return jnp.exp(jnp.log(self.sig_lo) + (jnp.log(self.sig_hi) - jnp.log(self.sig_lo)) * g)

    def M(self, y):
        return jnp.clip((self.sigma(y) / self.sig0) ** 2, *self.m_clip)

    def sample_y(self, key, n):
        return jnp.clip(self.sig0 * jax.random.normal(key, (n,), F64), -self.y_clip, self.y_clip)

    def sample_pair(self, ky, k0, k1, n):
        y = self.sample_y(ky, n)
        return y, self.sig0 * jax.random.normal(k0, (n,), F64), self.sigma(y) * jax.random.normal(k1, (n,), F64)

    def fresh_draw(self, key, n):
        kd, kt = jax.random.split(key)
        t = jax.random.uniform(kt, (n,), F64, self.t_eps, 1.0 - self.t_eps)
        return (t,) + self.sample_pair(*jax.random.split(kd, 3), n)

    # ---------------------------------------------------------- schedules ------
    def coeffs(self, sched, t, y):
        """(a, b, a', b') at broadcastable (t, y)."""
        t, y = jnp.broadcast_arrays(jnp.asarray(t, F64), jnp.asarray(y, F64))
        if sched == "linear":
            return schedules.linear(t)
        if sched == "global":
            it = lambda k: jnp.interp(t, self.gt["tg"], self.gt[k])
            return it("at"), it("bt"), it("atd"), it("btd")
        return schedules.vp_coeffs(*schedules.local_vp(t, jnp.log(self.M(y))))

    def slope(self, sched, t, y):
        """Exact c_t(y), v_t^U(y, u) = c u."""
        a, b, da, db = self.coeffs(sched, t, y)
        return gaussian.slope(a, b, da, db, self.sig0 ** 2, self.sigma(y) ** 2)

    def interpolate(self, sched, t, y, u0, u1):
        a, b, da, db = self.coeffs(sched, t, y)
        return a * u0 + b * u1, da * u0 + db * u1

    # ------------------------------------------------------------ network ------
    def make_net(self, key, width, depth=3):
        return networks.mlp(key, 2, 2, width, depth)

    def apply(self, net, t, y, u):
        """(v_y, v_u) at equal-shape arrays."""
        x = jnp.stack([t, y, u], -1).astype(jnp.float32)
        out = jax.vmap(net)(x.reshape(-1, 3)).astype(F64)
        return out[:, 0].reshape(t.shape), out[:, 1].reshape(t.shape)

    def batch(self, sched, t, y, u0, u1):
        return (t, y) + self.interpolate(sched, t, y, u0, u1)

    def loss(self, net, t, y, I, dI):
        vy, vu = self.apply(net, t, y, I)
        return jnp.mean(vy ** 2 + (vu - dI) ** 2)

    def rel_vel(self, net, sched, tup):
        """Relative L2 error of the learned v^U on (t, y, u0, u1) tuples."""
        t, y, u0, u1 = tup
        I, _ = self.interpolate(sched, t, y, u0, u1)
        vs = self.slope(sched, t, y) * I
        vu = self.apply(net, t, y, I)[1]
        return jnp.sqrt(jnp.sum((vu - vs) ** 2) / jnp.sum(vs ** 2))

    # --------------------------------------------------------- evaluation ------
    def field(self, net):
        """Learned v^U on the flow state: ys (Y, 1, 1), x (Y, N, 1)."""
        def f(t, ys, x):
            u = x[..., 0]
            return self.apply(net, jnp.full_like(u, t), jnp.broadcast_to(ys[..., 0], u.shape), u)[1][..., None]
        return f

    def kl(self, u, ys):
        """Closed-form KL(N(0, sigma(y)^2) || N(0, s_hat^2)), s_hat the std of the generated u."""
        s = np.asarray(jnp.std(u[..., 0], 1))
        return gaussian.kl_1d(0.0, s, np.asarray(self.sigma(jnp.asarray(ys[:, 0]))))

    def eval_draws(self):
        """Evaluation randomness, fixed and independent of every training key."""
        e = self.cfg["eval"]
        g = e["kl_grid"]
        yg = np.linspace(g["lo"], g["hi"], g["n"])
        w = np.exp(-yg ** 2 / (2 * self.sig0 ** 2))
        x0 = self.sig0 * jax.random.normal(jax.random.key(e["gen_key"]), (e["n_gen"],), F64)[:, None]
        return {"shared_x0": True, "grid_y": yg[:, None], "grid_w": w / w.sum(), "grid_x0": x0,
                "rep_names": [f"{y:g}" for y in e["rep_y"]], "rep_y": np.asarray(e["rep_y"], F64)[:, None],
                "rep_x0": x0, "vel_key": jax.random.key(e["vel_key"]), "n_vel": e["n_vel"]}
