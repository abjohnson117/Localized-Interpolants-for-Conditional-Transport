"""
Interpolation schedules I_t = alpha_t u0 + beta_t u1 for Gaussian conditionals.

Variance-preserving (VP) schedules are written through q = beta^2 and s = 1 - q = alpha^2, which
stays accurate as q -> 1.  With M = sigma^2 / sigma0^2 and L = log M:

  linear   alpha = 1 - t, beta = t
  local    the per-conditional optimum   q(t) = expm1(t L) / expm1(L),   qdot = L e^{tL} / expm1(L)
  global   the y-averaged optimum        q(t) = F^{-1}(t F(1)),  F(q) = int_0^q sqrt(K),
                                         K(q) = E_Y[((M - 1) / (1 + q (M - 1)))^2]

``solve_global_vp`` computes the global optimum for any set of M values with quadrature weights
(one call per transported coordinate); the result is stored as a table and evaluated by cubic
Hermite interpolation with exact derivatives (``hermite``).  K is sharply peaked near q = 1, so F is
integrated in x = log s on a composite Gauss-Legendre rule down to s_min.  All float64.
"""

import hashlib

import jax.numpy as jnp
import numpy as np

_L_SMALL = 1e-10          # |log M| below this: the continuous limit q = t, qdot = 1


# ------------------------------------------------------------------ closed forms ----
def linear(t):
    """(alpha, beta, alpha_dot, beta_dot) of the linear schedule."""
    one = jnp.ones_like(t)
    return 1.0 - t, t, -one, one


def local_vp(t, L):
    """(s, q, qdot) of the locally optimal VP schedule at broadcastable t and L = log M."""
    small = jnp.abs(L) < _L_SMALL
    Ls = jnp.where(small, -1.0, L)
    den = jnp.expm1(Ls)
    q = jnp.expm1(t * Ls) / den
    s = jnp.exp(t * Ls) * jnp.expm1((1.0 - t) * Ls) / den
    qdot = Ls * jnp.exp(t * Ls) / den
    return jnp.where(small, 1.0 - t, s), jnp.where(small, t, q), jnp.where(small, 1.0, qdot)


def vp_coeffs(s, q, qdot):
    """(alpha, beta, alpha_dot, beta_dot) of a VP schedule from (s, q, qdot)."""
    al, be = jnp.sqrt(s), jnp.sqrt(q)
    return al, be, -qdot / (2.0 * al), qdot / (2.0 * be)


# ------------------------------------------------------------ table evaluation ----
def hermite(t, f, df):
    """Cubic Hermite interpolation on a uniform [0, 1] table with exact slopes.
    t (...,), tables (N+1, d) -> (..., d)."""
    N = f.shape[0] - 1
    x = jnp.clip(t, 0.0, 1.0) * N
    i = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, N - 1)
    u = (x - i)[..., None]
    h = 1.0 / N
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1
    h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2
    h11 = u ** 3 - u ** 2
    return h00 * f[i] + h10 * h * df[i] + h01 * f[i + 1] + h11 * h * df[i + 1]


def global_vp(t, tab):
    """(s, q, qdot) of a global table {s, qdot, dqdot}, each (..., d)."""
    s = jnp.clip(hermite(t, tab["s"], -tab["qdot"]), 0.0, 1.0)
    return s, 1.0 - s, hermite(t, tab["qdot"], tab["dqdot"])


# ---------------------------------------------------------- global optimum solver ----
class AxisK:
    """K and K' for one transported coordinate on a fixed y-quadrature (M values, weights)."""

    def __init__(self, M, w):
        self.M, self.w = np.asarray(M, np.float64), np.asarray(w, np.float64)

    def r(self, s):
        s = np.asarray(s, np.float64)[..., None]
        return (self.M - 1.0) / (s + (1.0 - s) * self.M)

    def K(self, s):
        return self.r(s) ** 2 @ self.w

    def dK(self, s):
        return -2.0 * (self.r(s) ** 3 @ self.w)


def _build_F(ax, n_intervals, n_gl, s_min):
    """Cumulative F at boundaries x_0 = 0 > x_1 > ... > x_n = log s_min."""
    xb = np.linspace(0.0, np.log(s_min), n_intervals + 1)
    g, gw = np.polynomial.legendre.leggauss(n_gl)
    a, b = xb[1:], xb[:-1]
    xm, xh = 0.5 * (a + b), 0.5 * (b - a)
    S = np.exp(xm[:, None] + xh[:, None] * g[None])
    pieces = (np.sqrt(ax.K(S.ravel())).reshape(S.shape) * S * gw).sum(1) * xh
    F = np.concatenate([[0.0], np.cumsum(pieces)])
    return xb, F, F[-1] + np.sqrt(ax.K(0.0)) * s_min        # sqrt(K) ~ const on [0, s_min]


def _partial(ax, x, xb, n_gl=16, chunk=512):
    """int_x^{xb} sqrt(K(e^x')) e^x' dx' for x <= xb (vectorized, chunked)."""
    g, gw = np.polynomial.legendre.leggauss(n_gl)
    x, xb = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(xb, np.float64))
    out = np.empty(x.shape)
    for i in range(0, x.size, chunk):
        xs, xbs = x[i:i + chunk], xb[i:i + chunk]
        xm, xh = 0.5 * (xs + xbs), 0.5 * (xbs - xs)
        S = np.exp(xm[:, None] + xh[:, None] * g[None])
        out[i:i + chunk] = (np.sqrt(ax.K(S.ravel())).reshape(S.shape) * S * gw).sum(1) * xh
    return out


def _invert_F(ax, xb, F, F1, targets, iters=40, tol=1e-13):
    """s solving F(q(s)) = target by safeguarded Newton; F increases as x = log s decreases."""
    targets = np.asarray(targets, np.float64)
    s_out = np.empty_like(targets)
    top = targets >= F[-1]
    s_min = np.exp(xb[-1])
    s_out[top] = np.clip(s_min - (targets[top] - F[-1]) / np.sqrt(ax.K(0.0)), 0.0, s_min)
    idx = np.where(~top)[0]
    T = targets[idx]
    k = np.clip(np.searchsorted(F, T, side="right") - 1, 0, len(F) - 2)
    hb, lo, hi, Fk = xb[k], xb[k + 1].copy(), xb[k].copy(), F[k]
    x = hi + (T - Fk) / np.maximum(F[k + 1] - Fk, 1e-300) * (lo - hi)
    for _ in range(iters):
        phi = Fk + _partial(ax, x, hb) - T
        hi = np.where(phi < 0, x, hi)
        lo = np.where(phi > 0, x, lo)
        xn = x + phi / (np.sqrt(ax.K(np.exp(x))) * np.exp(x))
        x = np.where((xn <= lo) | (xn >= hi) | ~np.isfinite(xn), 0.5 * (lo + hi), xn)
        if np.max(np.abs(phi)) < tol * F1:
            break
    s_out[idx] = np.exp(x)
    return s_out


def solve_global_vp(M, w, n_intervals=6000, n_gl=8, s_min=1e-20, n_t=8192):
    """Global optimum for every coordinate.  M (n_nodes, d) mass ratios at the y-nodes, w (n_nodes,)
    weights summing to 1.  Returns {t, s, qdot, dqdot (n_t+1, d), F1 (d,), J_glob}."""
    M = np.asarray(M, np.float64).reshape(len(w), -1)
    cols = []
    for j in range(M.shape[1]):
        ax = AxisK(M[:, j], w)
        xb, F, F1 = _build_F(ax, n_intervals, n_gl, s_min)
        t = np.linspace(0.0, 1.0, n_t + 1)
        s = _invert_F(ax, xb, F, F1, t * F1)
        s[0], s[-1] = 1.0, 0.0
        K = ax.K(s)
        qdot = F1 / np.sqrt(K)
        cols.append(dict(s=s, qdot=qdot, dqdot=-0.5 * F1 * K ** -1.5 * ax.dK(s) * qdot, F1=F1))
    out = {k: np.stack([c[k] for c in cols], -1) for k in ("s", "qdot", "dqdot")}
    out["t"] = np.linspace(0.0, 1.0, n_t + 1)
    out["F1"] = np.array([c["F1"] for c in cols])
    out["J_glob"] = 0.25 * float(np.sum(out["F1"] ** 2))
    return out


def J_local(L, w):
    """E_Y int_0^1 ||C_loc||_F^2 dt = E_Y sum_j (L_j / 2)^2."""
    return float(np.sum(np.asarray(w)[:, None] * (0.5 * np.asarray(L).reshape(len(w), -1)) ** 2))


def checksum(arrays):
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(arrays[k], np.float64).tobytes())
    return h.hexdigest()
