"""Paper figure style and the two result-figure layouts (velocity error; 2 x 2 KL panels)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

COLORS = {"linear": "tab:blue", "global": "tab:orange", "local": "tab:green"}
JOINT = r"$\mathbb{E}_{y\sim\nu_Y}[\mathrm{KL}(\nu(\cdot\mid y)\,\|\,\hat\nu(\cdot\mid y))]$"
VEL = r"$v_t^U$ error"
PANEL = (3.4, 3.0)


def style(**overrides):
    plt.style.use("ggplot")
    plt.rcParams.update({"font.size": 12.5, "axes.titlesize": 14.5, "axes.labelsize": 13.5,
                         "axes.titlecolor": "black", "legend.fontsize": 11.5, "xtick.labelsize": 12,
                         "ytick.labelsize": 12, "savefig.dpi": 300, "pdf.fonttype": 42, **overrides})


def save(fig, out_dir, name, exts=("pdf", "png"), tight=True):
    os.makedirs(out_dir, exist_ok=True)
    if tight:
        fig.tight_layout()
    for ext in exts:
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out_dir, name))


def plot_lines(ax, x, ys, xlabel, legend=True):
    """ys: {schedule: (geometric mean, lower, upper)}; log-log with 95% bands."""
    for s in COLORS:
        g, lo, hi = ys[s]
        ax.fill_between(x, lo, hi, color=COLORS[s], alpha=0.2, lw=0)
        ax.plot(x, g, marker="o", ms=3.5, lw=1.4, color=COLORS[s], label=s)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.yaxis.set_minor_formatter(NullFormatter())
    if legend:
        ax.legend(loc="best", fontsize=11, handlelength=1.6, borderpad=0.4, labelspacing=0.3,
                  facecolor="white", framealpha=0.8)


def velocity_fig(out_dir, name, x, ys, xlabel):
    fig, ax = plt.subplots(figsize=PANEL)
    plot_lines(ax, x, ys, xlabel)
    ax.set_title(VEL)
    ax.set_ylabel(r"rel. $L_2$ error")
    save(fig, out_dir, name)


def kl_fig(out_dir, name, x, panels, xlabel):
    """panels: [(title, {schedule: (gm, lo, hi)})]; the first is the expected conditional KL."""
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.4))
    for k, (ax, (title, ys)) in enumerate(zip(axs.flat, panels)):
        plot_lines(ax, x, ys, xlabel if k >= 2 else "", legend=(k == 0))
        ax.set_title(title, fontsize=12 if title == JOINT else 14.5)
    for ax in axs[:, 0]:
        ax.set_ylabel("KL divergence")
    save(fig, out_dir, name)
