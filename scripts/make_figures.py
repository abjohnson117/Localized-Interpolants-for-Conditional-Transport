"""
Every figure of the paper except the trained banana illustration (scripts/banana_flow_example.py).
Writes figures/*.{pdf,png}.

  schedule_families           alpha_t, beta_t: linear, global, and local for several y   (analytic)
  funnel_illustration         joint funnel density and the local transport at y = -12   (analytic)
  {funnel,g5d}_kl_vs_params        expected and representative conditional KL vs model parameters
  {funnel,g5d}_velocity_vs_params  relative L2 error of v^U vs model parameters
  {funnel,g5d}_kl_vs_N             ... vs training pairs N (width 128)
  {funnel,g5d}_velocity_vs_N

The result figures read outputs/<benchmark>/results/summary_*.csv (scripts/analyze.py); a benchmark
without results is skipped.  Every point is the geometric mean over 10 seeds with a 95% t-interval.

  python scripts/make_figures.py [--only schedule_families funnel_illustration results]
"""

import argparse
import os

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from triangular_paths import config, plotting, problems, schedules

OUT = config.resolve("figures")
PREFIX = {"funnel": "funnel", "gaussian5d": "g5d"}


# ------------------------------------------------------------------ results ------
def from_summary(path, metric, x):
    df = pd.read_csv(path)
    df = df[(df.metric == metric) & np.isfinite(df[x])].sort_values(x)
    return df[x].to_numpy(), {s: tuple(df[f"{s}_{k}"].to_numpy() for k in ("gm", "lo", "hi"))
                              for s in plotting.COLORS}


def result_figures(name):
    cfg = config.load(f"configs/{name}.yaml")
    res = cfg["paths"]["results"]
    reps = cfg["eval"].get("plot_rep") or [f"{y:g}" for y in cfg["eval"]["rep_y"]]
    for sweep, x, xlabel, tag in (("capacity", "params", "model parameters", "params"),
                                  ("sample_complexity", "N", "training pairs $N$", "N")):
        path = os.path.join(res, f"summary_{sweep}.csv")
        if not os.path.exists(path):
            print(f"[skip] {path} missing: run scripts/analyze.py --config configs/{name}.yaml")
            continue
        xs, vel = from_summary(path, "vel_rel", x)
        plotting.velocity_fig(OUT, f"{PREFIX[name]}_velocity_vs_{tag}", xs, vel, xlabel)
        panels = [(plotting.JOINT, from_summary(path, "kl_weighted", x)[1])]
        panels += [(f"KL at $y={y}$", from_summary(path, f"kl_rep|{y}", x)[1]) for y in reps]
        plotting.kl_fig(OUT, f"{PREFIX[name]}_kl_vs_{tag}", xs, panels, xlabel)


# ------------------------------------------------------- funnel: schedules -------
def schedule_families(fn):
    """alpha_t and beta_t of the linear, global and local (one curve per y) schedules."""
    sc = 0.62
    plotting.style(**{"axes.titlesize": 21 * sc, "axes.labelsize": 19 * sc, "xtick.labelsize": 14 * sc,
                      "ytick.labelsize": 14 * sc, "legend.fontsize": 16 * sc})
    lw = 0.5
    tt = np.linspace(0, 1, 300)
    ag, bg = (np.interp(tt, np.asarray(fn.gt["tg"]), np.asarray(fn.gt[k])) for k in ("at", "bt"))
    norm, cmap = Normalize(-24, 24), plt.cm.viridis
    fig, ax = plt.subplots(1, 2, figsize=(14 * lw, 5.8 * lw))
    for j, (lab, ttl) in enumerate(((r"$\alpha_t$", r"$\alpha_t^{\mathrm{lin}},\ \alpha_t^{\mathrm{glob}},\ \alpha_t^{\mathrm{loc}}(y)$"),
                                    (r"$\beta_t$", r"$\beta_t^{\mathrm{lin}},\ \beta_t^{\mathrm{glob}},\ \beta_t^{\mathrm{loc}}(y)$"))):
        a = ax[j]
        for y in np.linspace(-22, 22, 11):
            s, q, _ = schedules.local_vp(jnp.asarray(tt), jnp.log(fn.M(jnp.asarray(y))))
            a.plot(tt, np.sqrt(np.asarray(s if j == 0 else q)), color=cmap(norm(y)), lw=2 * lw)
        a.plot(tt, 1 - tt if j == 0 else tt, color="k", ls="--", lw=2.5 * lw, label="linear")
        a.plot(tt, ag if j == 0 else bg, color="crimson", lw=3.5 * lw, label="global", zorder=6)
        a.set_xlabel("t")
        a.set_ylabel(lab)
        a.set_title(ttl)
        a.set_xlim(0, 1)
        a.set_ylim(-0.02, 1.02)
        a.legend(loc="center right")
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=a, shrink=0.85, pad=0.02)
        cb.set_label("y  (local, per-conditional)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"schedule_families.{ext}"), dpi=280)
    plt.close(fig)
    print("wrote", os.path.join(OUT, "schedule_families"))


# ---------------------------------------------------- funnel: illustration -------
def funnel_illustration(fn, y_slice=-12.0):
    """Joint log density of the funnel and the exact local-schedule transport at one y:
    u_t = u_0 (sigma(y) / sigma0)^t."""
    plotting.style(**{"axes.titlesize": 20, "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15,
                      "legend.fontsize": 12})
    s0 = fn.sig0
    sig = lambda y: np.asarray(fn.sigma(jnp.asarray(y)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.08, 1]})

    y = np.linspace(-30, 30, 600)
    u = np.linspace(-30, 30, 600)
    Y, U = np.meshgrid(y, u)
    S = sig(Y)
    logp = (-0.5 * (Y / s0) ** 2 - np.log(np.sqrt(2 * np.pi) * s0)
            - 0.5 * (U / S) ** 2 - np.log(np.sqrt(2 * np.pi) * S))
    im = a.imshow(np.clip(logp, -8, None), origin="lower", extent=(-30, 30, -30, 30), aspect="auto",
                  cmap="Blues", vmin=-8, vmax=-2.2)
    a.plot(y, 2 * sig(y), color="0.35", lw=1.2, label=r"$\pm 2\sigma(y)$")
    a.plot(y, -2 * sig(y), color="0.35", lw=1.2)
    a.axvline(y_slice, color="crimson", ls="--", lw=2.5, label=f"slice y={y_slice:g}")
    a.set_xlabel("y")
    a.set_ylabel("u")
    a.set_title(r"Joint funnel density  $\nu(y, u)$")
    a.legend(loc="upper left")
    a.grid(False)
    fig.colorbar(im, ax=a, pad=0.02).set_label(r"$\log\,\nu(y, u)$")

    sy = float(sig(y_slice))
    t = np.linspace(0, 1, 200)
    u0 = s0 * np.linspace(-2.6, 2.6, 61)
    cmap, norm = plt.cm.coolwarm, Normalize(u0.min(), u0.max())
    for v in u0:
        b.plot(t, v * (sy / s0) ** t, color=cmap(norm(v)), lw=1.0, alpha=0.9)
    uu = np.linspace(-27, 27, 400)
    dens = np.exp(-0.5 * (uu / s0) ** 2)
    b.fill_betweenx(uu, -0.17 * dens, 0, color="steelblue", alpha=0.6, lw=0)
    b.plot(-0.17 * dens, uu, color="steelblue", lw=1)
    b.axvline(0, color="0.5", lw=1)
    b.axvline(1, color="0.5", lw=1)
    b.text(-0.09, 19, "reference\n" + r"$N(0,\sigma_0^2)$", color="steelblue", ha="center", fontsize=13,
           bbox=dict(facecolor="#E5E5E5", edgecolor="none", pad=1))
    b.annotate("collapse to\nthin Gaussian", xy=(1.0, 0.0), xytext=(0.72, 15), color="crimson", fontsize=13,
               arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5))
    b.set_xlim(-0.19, 1.18)
    b.set_ylim(-28, 28)
    b.set_xlabel("t")
    b.set_ylabel("u")
    b.set_title(f"Conditional transport at y={y_slice:g}:  " + r"$N(0,\sigma_0^2) \to N(0,\sigma(y)^2)$", fontsize=16)
    ins = b.inset_axes([0.62, 0.14, 0.35, 0.3])
    xs = np.linspace(-0.25, 0.25, 400)
    pd_ = np.exp(-0.5 * (xs / sy) ** 2) / (np.sqrt(2 * np.pi) * sy)
    ins.fill_between(xs, pd_, color="crimson", alpha=0.6, lw=0)
    ins.plot(xs, pd_, color="crimson", lw=1.5)
    ins.set_title(f"target $N(0, {sy:.2f}^2)$", fontsize=11)
    ins.set_xlabel(f"$u \\mid y = {y_slice:g}$", fontsize=11)
    ins.set_yticks([])
    ins.tick_params(labelsize=9)
    ins.set_facecolor("white")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"funnel_illustration.{ext}"), dpi=150)
    plt.close(fig)
    print("wrote", os.path.join(OUT, "funnel_illustration"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["schedule_families", "funnel_illustration", "results"])
    only = ap.parse_args().only
    os.makedirs(OUT, exist_ok=True)
    fn = problems.get(config.load("configs/funnel.yaml"))
    if "schedule_families" in only:
        schedule_families(fn)
    if "funnel_illustration" in only:
        funnel_illustration(fn)
    if "results" in only:
        plotting.style()
        for name in PREFIX:
            result_figures(name)


if __name__ == "__main__":
    main()
