"""
Illustration of a triangular flow on the banana distribution (slide "Triangular flows through
stochastic interpolants"): a joint flow v_t(y, u) = (0, v_t^U(y, u)) moves only u, and at a fixed y
the u-flow carries the reference N(0, 1) to the bimodal conditional.

Linear interpolant on u, 4 x 256 GELU MLP, AdamW 2e-4, batch 1000, 300 epochs of 50 000 samples,
trained with the ``triangular_transport`` flow trainer.  Writes figures/triangular_flow_banana.{png,pdf}.

  python scripts/banana_flow_example.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import diffrax as dfx  # noqa: E402
import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from triangular_transport.flows.dataloaders import standard_gaussian_reference_sampler  # noqa: E402
from triangular_transport.flows.flow_trainer import NNTrainer  # noqa: E402
from triangular_transport.flows.interpolants import linear_interpolant, linear_interpolant_der  # noqa: E402
from triangular_transport.flows.loss_functions import vec_field_loss  # noqa: E402
from triangular_transport.flows.methods.sampling import inf_train_gen  # noqa: E402
from triangular_transport.networks.flow_networks import MLP  # noqa: E402

from triangular_paths import config, plotting  # noqa: E402

N_TRAIN, EPOCHS, BATCH, LR = 50000, 300, 1000, 2e-4
Y_COND = -5.0                       # conditioning value of the lower panel


def trajectories(model, x0, ts):
    """Dense Heun solution of dx/dt = model(t, x) from t = 0 to 1, evaluated at ts."""
    f = jax.vmap(model)
    term = dfx.ODETerm(eqx.filter_jit(lambda t, x, args: f(jnp.hstack([jnp.ones((len(x), 1)) * t, x]))))
    sol = dfx.diffeqsolve(term, dfx.Heun(), 0.0, 1.0, dt0=1e-2, y0=x0, saveat=dfx.SaveAt(dense=True), max_steps=20000)
    return jax.vmap(sol.evaluate)(ts)


def main():
    x_train = inf_train_gen("banana", rng=np.random.RandomState(0), batch_size=N_TRAIN)   # columns (y, u)
    key, k_init = jax.random.split(jax.random.key(42))
    model = MLP(key=k_init, dim=2, time_varying=True, w=[256] * 4, num_layers=5, activation_fn=jax.nn.gelu)
    trainer = NNTrainer(target_density="banana", model=model, optimizer=optax.adamw(LR),
                        interpolant=linear_interpolant, interpolant_der=linear_interpolant_der,
                        reference_sampler=standard_gaussian_reference_sampler, loss=vec_field_loss,
                        interpolant_args={"t": None, "x1": None, "x0": None})
    trainer.train(train_data=x_train, train_dim=N_TRAIN, batch_size=BATCH,
                  steps=int(np.ceil(N_TRAIN / BATCH)) * EPOCHS, x0_data=None, print_every=2000)

    ts = jnp.linspace(0.0, 1.0, 100)
    n = 1000
    u0 = jax.random.normal(key=key, shape=(n, 1))
    x0c = jnp.hstack([jnp.full((n, 1), Y_COND), u0])                  # one conditional
    x0j = jnp.hstack([x_train[:n, 0:1], u0])                          # joint: y from the data
    tc, tj = trajectories(trainer.model, x0c, ts), trajectories(trainer.model, x0j, ts)

    plotting.style(**{"font.size": 10, "axes.titlesize": 13, "axes.labelsize": 11, "xtick.labelsize": 10,
                      "ytick.labelsize": 10, "legend.fontsize": 10})
    fig, ax = plt.subplots(2, 1, figsize=(9, 8))
    ax[0].plot(tj[:, ::3, 0], tj[:, ::3, 1], color="olive", alpha=0.87, lw=1.5)
    ax[0].plot(x0j[:, 0], x0j[:, 1], ls="None", marker="o", ms=6, color="tomato", alpha=0.7, label="Ref")
    ax[0].plot(x0j[:, 0], tj[-1, :, 1], ls="None", marker="o", ms=6, color="steelblue", alpha=0.7, label="Target")
    ax[0].set_xlabel(r"$y$")
    ax[0].set_ylabel(r"$u$")
    ax[0].set_title(r"Joint Flow $v_t(y, u) = \left(0, v_t^U(y, u)\right)$")
    ax[0].legend()
    ax[1].plot(ts, tc[:, :, 1], alpha=0.05, lw=0.8)
    ax[1].plot(np.zeros(n), x0c[:, 1], ls="None", marker="o", ms=3, color="tomato", alpha=0.4, label="Ref")
    ax[1].plot(np.ones(n), tc[-1, :, 1], ls="None", marker="o", ms=3, color="steelblue", alpha=0.4, label="Target")
    ax[1].set_xlabel(r"$t$")
    ax[1].set_ylabel(r"$u$")
    ax[1].set_title(r"Conditional Flow $v_t^U(y, \cdot)$")
    ax[1].legend()
    plotting.save(fig, config.resolve("figures"), "triangular_flow_banana", exts=("png", "pdf"))


if __name__ == "__main__":
    main()
