"""
Velocity networks: the ``triangular_transport`` MLP used throughout the paper (GELU, ``depth``
hidden layers of equal width, time as an extra input), with float32 parameters.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from triangular_transport.networks.flow_networks import MLP


def _f32(tree):
    return jax.tree_util.tree_map(lambda a: a.astype(jnp.float32) if eqx.is_inexact_array(a) else a, tree)


def mlp(key, in_dim, out_dim, width, depth=3):
    """MLP on (t, x) with x in R^in_dim -> R^out_dim."""
    return _f32(MLP(key=key, dim=in_dim, out_dim=out_dim, time_varying=True, w=width,
                    num_layers=depth + 1, activation_fn=jax.nn.gelu))


class DiagLinearNet(eqx.Module):
    """Structured model f(t, y, z) = diag(c_theta(t, y)) z: the MLP sees only (t, y)."""
    mlp: MLP
    n_cond: int = eqx.field(static=True)

    def __init__(self, key, n_cond, n_out, width, depth=3):
        self.mlp = mlp(key, n_cond, n_out, width, depth)
        self.n_cond = n_cond

    def __call__(self, x):
        return self.mlp(x[:1 + self.n_cond]) * x[1 + self.n_cond:]


def count_params(net):
    return int(sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(net, eqx.is_array))))


def stack(nets):
    return jax.tree_util.tree_map(lambda *x: jnp.stack(x) if eqx.is_array(x[0]) else x[0], *nets)


def unstack(nets, i):
    return jax.tree_util.tree_map(lambda x: x[i] if eqx.is_array(x) else x, nets)


def save(path, net):
    eqx.tree_serialise_leaves(path, net)


def load(path, template):
    return eqx.tree_deserialise_leaves(path, template)
