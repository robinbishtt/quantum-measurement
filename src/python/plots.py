"""Generate publication-quality figures for the quantum measurement bound.

Writes both EPS (for the paper) and high-DPI PNG (for previewing) to
``figures/eps/`` and ``figures/png/`` respectively.

    cd src/python && python3 plots.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.ticker import LogFormatterSciNotation

# Make sure `bound.py` (sibling in this folder) can be imported.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bound import (
    tau_measurement,
    tau_objectivity,
    tau_syndrome,
    tau_circuit_qed,
    fidelity,
)

# ---------------------------------------------------------------------------
# Publication style: LaTeX typesetting, serif fonts, clean axes.
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.4,
    "lines.markersize": 5,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

OUTDIR_EPS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "..", "figures", "eps")
OUTDIR_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "..", "figures", "png")
os.makedirs(OUTDIR_EPS, exist_ok=True)
os.makedirs(OUTDIR_PNG, exist_ok=True)

# Journal single-column size: landscape (wider than tall), compact.
W1 = 3.4   # inches wide — standard single-column journal width
H1 = 2.1   # inches tall — landscape orientation

# Clean, colour-blind-safe palette.
BLUE = "#1f77b4"
ORANGE = "#ff7f0e"
GREEN = "#2ca02c"
RED = "#d62728"
PURPLE = "#9467bd"
GREY = "#555555"
LIGHT_GREY = "#cccccc"


def save(fig, name):
    """Save a figure as vector EPS and 300-DPI PNG, then close it."""
    fig.savefig(os.path.join(OUTDIR_EPS, name + ".eps"), format="eps")
    fig.savefig(os.path.join(OUTDIR_PNG, name + ".png"), dpi=300)
    plt.close(fig)
    print(f"saved {name}")


def _style_axes(ax):
    """Apply a clean, consistent look to an axes."""
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_linewidth(1.0)
    ax.grid(True, which="both", ls=":", lw=0.6, color=LIGHT_GREY)
    ax.tick_params(which="both", direction="in", length=4, width=1.0)


def fig_model():
    """Figure 1: measurement model schematic (system -> channel -> fragments)."""
    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # System S.
    s_circ = plt.Circle((1.8, 3.05), 1.0, color=BLUE, zorder=3, ec="none")
    ax.add_patch(s_circ)
    ax.text(1.8, 3.05, r"$S$", ha="center", va="center", fontsize=12,
            color="white", fontweight="bold", zorder=4)
    ax.text(1.8, 1.62, r"$|\psi\rangle=\sum_i c_i |s_i\rangle$",
            ha="center", va="top", fontsize=7, color=GREY)

    # Quantum channel E_t.
    rect = plt.matplotlib.patches.FancyBboxPatch(
        (3.55, 2.15), 2.1, 1.7,
        boxstyle="round,pad=0.08",
        edgecolor=GREY, facecolor="#f7f7f7",
        linewidth=0.9, zorder=2,
    )
    ax.add_patch(rect)
    ax.text(4.6, 3.28, r"$\mathcal{E}_t$", ha="center", va="center",
            fontsize=11, color="black")
    ax.text(4.6, 2.52, r"quantum channel", ha="center", va="center",
            fontsize=6.5, color="#777777")

    # S -> channel arrow.
    ax.annotate("", xy=(3.55, 3.05), xytext=(2.85, 3.05),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.1))

    # Environment fragments.
    colors_e = [RED, ORANGE, GREEN]
    ey = [4.45, 3.05, 1.65]
    for k, (ypos, col) in enumerate(zip(ey, colors_e)):
        e_circ = plt.Circle((8.15, ypos), 0.62, color=col, zorder=3, ec="none")
        ax.add_patch(e_circ)
        ax.text(8.15, ypos, rf"$E_{{{k+1}}}$", ha="center", va="center",
                fontsize=8, color="white", fontweight="bold", zorder=4)
        ax.annotate("", xy=(7.55, ypos), xytext=(5.75, 3.05),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9,
                                    connectionstyle="arc3,rad=0.12"))

    # Bound time scale arrow below channel.
    ax.annotate("", xy=(3.55, 0.62), xytext=(5.75, 0.62),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.0))
    ax.text(4.65, 0.38, r"$t \geq \tau_{\mathcal{M}}$", ha="center", va="top",
            fontsize=8, color=GREY)

    # Main bound equation.
    ax.text(4.95, 6.12, r"$\tau_{\mathcal{M}} \geq \dfrac{\ln N}{2\pi\gamma}$",
            ha="center", va="center", fontsize=9, color="black",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdf3c7",
                      edgecolor="#b8a95e", linewidth=0.7))

    fig.tight_layout(pad=0.3)
    save(fig, "f1_model")


def fig_N_scaling():
    """Figure 2: bound vs number of outcomes N (log-log)."""
    fig, ax = plt.subplots(figsize=(W1, H1))
    N = np.logspace(np.log10(2), 6, 600)
    tau_ns = tau_measurement(N, 1e9) * 1e9

    ax.loglog(N, tau_ns, color=BLUE, lw=1.6, zorder=3)

    marks = [(2, RED, r"$N=2$"), (1e3, ORANGE, r"$N=10^{3}$"),
             (1e6, GREEN, r"$N=10^{6}$")]
    for Nv, col, lbl in marks:
        tv = tau_measurement(Nv, 1e9) * 1e9
        ax.scatter([Nv], [tv], color=col, s=28, zorder=5, edgecolor="white",
                   linewidth=0.6)
        ax.annotate(f"{tv:.2f} ns", xy=(Nv, tv), fontsize=7, color=col,
                    xytext=(6, 4), textcoords="offset points",
                    ha="left", va="center")

    ax.set_xlabel(r"Number of outcomes $N$")
    ax.set_ylabel(r"$\tau_{\mathcal{M}}$ (ns)")
    ax.set_title(r"Bound vs $N$, $\gamma/2\pi = 1$ GHz", fontsize=8)
    ax.xaxis.set_major_formatter(LogFormatterSciNotation())
    ax.yaxis.set_major_formatter(LogFormatterSciNotation())
    _style_axes(ax)
    fig.tight_layout(pad=0.5)
    save(fig, "f2_Nscale")


def fig_gamma_scaling():
    """Figure 3: bound vs coupling strength gamma (log-log)."""
    fig, ax = plt.subplots(figsize=(W1, H1))
    gamma = np.logspace(2, 10, 800)
    tau_s = tau_measurement(N=2, gamma=gamma)

    ax.loglog(gamma, tau_s, color=PURPLE, lw=1.6, zorder=3)

    regimes = [(1e2, "optical lattice", GREEN),
               (1e5, "NV center", ORANGE),
               (1e9, "circuit QED", BLUE)]
    for gv, lbl, col in regimes:
        tv = tau_measurement(N=2, gamma=gv)
        ax.scatter([gv], [tv], color=col, s=30, zorder=5,
                   edgecolor="white", linewidth=0.6)
        ax.annotate(lbl, xy=(gv, tv), fontsize=6.5, color=col,
                    xytext=(5, 6), textcoords="offset points",
                    ha="left", va="center")

    ax.set_xlabel(r"$\gamma/2\pi$ (Hz)")
    ax.set_ylabel(r"$\tau_{\mathcal{M}}$ (s)")
    ax.set_title(r"Bound vs coupling, $N = 2$", fontsize=8)
    ax.xaxis.set_major_formatter(LogFormatterSciNotation())
    ax.yaxis.set_major_formatter(LogFormatterSciNotation())
    _style_axes(ax)
    fig.tight_layout(pad=0.5)
    save(fig, "f3_gamma")


def fig_fidelity():
    """Figure 4: fidelity vs integration time for three coupling strengths."""
    fig, ax = plt.subplots(figsize=(W1, H1))
    gamma_vals = [1e8, 1e9, 1e10]
    colors = [GREEN, BLUE, RED]
    labels = [r"$\gamma/2\pi = 0.1$ GHz", r"$\gamma/2\pi = 1$ GHz",
              r"$\gamma/2\pi = 10$ GHz"]

    for gamma, col, lbl in zip(gamma_vals, colors, labels):
        tau_M = tau_measurement(N=2, gamma=gamma)
        tau_arr = np.linspace(0, 4 * tau_M, 1000)
        F = fidelity(tau_arr, tau_M, gamma_sat=gamma)
        ax.plot(tau_arr / tau_M, F, color=col, lw=1.4, label=lbl, zorder=3)

    ax.axvline(1.0, color=GREY, ls="--", lw=0.9,
               label=r"$\tau = \tau_{\mathcal{M}}$")
    ax.axhline(1.0, color=LIGHT_GREY, ls=":", lw=0.7)
    ax.axhline(0.5, color=LIGHT_GREY, ls=":", lw=0.7)
    ax.set_xlabel(r"$\tau / \tau_{\mathcal{M}}$")
    ax.set_ylabel("Fidelity $F$")
    ax.set_title("Fidelity vs integration time", fontsize=8)
    ax.set_ylim(0.45, 1.05)
    ax.set_xlim(0, 4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9,
              edgecolor=GREY, fontsize=7.5)
    _style_axes(ax)
    fig.tight_layout(pad=0.5)
    save(fig, "f4_fidelity")


def fig_darwinism():
    """Figure 5: objectivity timescale vs redundancy for several system sizes."""
    fig, ax = plt.subplots(figsize=(W1, H1))
    R = np.logspace(0, 20, 800)
    gamma = 1e14

    d_S_vals = [1e5, 1e10, 1e23]
    colors = [ORANGE, BLUE, RED]
    labels = [r"$d_S = 10^{5}$", r"$d_S = 10^{10}$", r"$d_S = 10^{23}$"]

    for d_S, col, lbl in zip(d_S_vals, colors, labels):
        tau_ps = tau_objectivity(d_S, R, gamma) * 1e12
        ax.loglog(R, tau_ps, color=col, lw=1.4, label=lbl, zorder=3)

    tau_macro = tau_objectivity(1e23, 1e20, 1e14) * 1e12
    ax.scatter([1e20], [tau_macro], color=RED, s=30, zorder=5,
               edgecolor="white", linewidth=0.6)
    ax.annotate(f"{tau_macro:.2f} ps", xy=(1e20, tau_macro),
                fontsize=6.5, color=RED,
                xytext=(-55, 8), textcoords="offset points",
                ha="right", va="center")

    ax.set_xlabel("Redundancy $R$")
    ax.set_ylabel(r"$\tau_{\rm obj}$ (ps)")
    ax.set_title(r"Objectivity timescale, $\gamma = 10^{14}\ \mathrm{s}^{-1}$", fontsize=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9,
              edgecolor=GREY, fontsize=8)
    ax.xaxis.set_major_formatter(LogFormatterSciNotation())
    ax.yaxis.set_major_formatter(LogFormatterSciNotation())
    _style_axes(ax)
    fig.tight_layout(pad=0.5)
    save(fig, "f5_darwin")


if __name__ == "__main__":
    fig_model()
    fig_N_scaling()
    fig_gamma_scaling()
    fig_fidelity()
    fig_darwinism()
    print("done ->", OUTDIR_PNG, "and", OUTDIR_EPS)
