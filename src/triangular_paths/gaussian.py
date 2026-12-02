"""
Closed-form quantities for Gaussian conditionals N(0, sigma0^2) -> N(0, sigma(y)^2).

For any schedule the exact u-velocity is linear in u: v_t^U(y, u) = c_t(y) u with
c = (1/2) d/dt log s_t^2,  s_t^2 = alpha^2 sigma0^2 + beta^2 sigma^2.
"""

import jax.numpy as jnp
import numpy as np


def slope(a, b, da, db, var0, var1):
    """c_t(y) for a generic schedule (alpha, beta, alpha_dot, beta_dot)."""
    return (a * da * var0 + b * db * var1) / (a ** 2 * var0 + b ** 2 * var1)


def vp_slope(s, q, qdot, M):
    """c_t(y) of a VP schedule given (s, q, qdot) and M = var1 / var0."""
    return 0.5 * qdot * (M - 1.0) / (s + q * M)


def kl_1d(m, s, sig):
    """KL(N(0, sig^2) || N(m, s^2))."""
    return np.log(s / sig) + (sig ** 2 + m ** 2) / (2 * s ** 2) - 0.5


def moments(u):
    """Sample mean and (ddof=1) covariance over axis -2: (..., N, d)."""
    m = u.mean(-2)
    d = u - m[..., None, :]
    return m, jnp.einsum("...ni,...nj->...ij", d, d) / (u.shape[-2] - 1)


def gauss_fit_kl(m, S, sig2):
    """KL(N(0, diag sig2) || N(m, S)) batched over leading axes (float64 NumPy).
    Returns (kl, flag); flag = 1 where S is not positive definite, 2 where it is ill-conditioned."""
    m, S, sig2 = (np.asarray(a, np.float64) for a in (m, S, sig2))
    lead, d = m.shape[:-1], m.shape[-1]
    m, S, sig2 = m.reshape(-1, d), S.reshape(-1, d, d), sig2.reshape(-1, d)
    kl, flag = np.full(len(m), np.nan), np.zeros(len(m), np.int32)
    for i in range(len(m)):
        try:
            L = np.linalg.cholesky(S[i])
        except np.linalg.LinAlgError:
            flag[i] = 1
            continue
        if np.linalg.cond(S[i]) > 1e14:
            flag[i] = 2
        Li = np.linalg.solve(L, np.eye(d))
        Sinv = Li.T @ Li
        kl[i] = 0.5 * (float(np.sum(np.diag(Sinv) * sig2[i])) + float(m[i] @ Sinv @ m[i]) - d
                       + 2.0 * np.sum(np.log(np.diag(L))) - np.sum(np.log(sig2[i])))
    return kl.reshape(lead), flag.reshape(lead)


def whitened_kl(u, sig):
    """Gaussian-fit KL of samples u (..., N, d) against N(0, diag sig^2), computed in w = u / sig
    coordinates (KL is invariant under this map; the target becomes N(0, I))."""
    m, S = moments(u / sig[..., None, :])
    return gauss_fit_kl(m, S, np.ones(m.shape))
