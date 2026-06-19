import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from bound import tau_measurement, tau_objectivity, tau_syndrome, fidelity

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.4,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "text.usetex": False,
})

OUTDIR = "assets"
os.makedirs(OUTDIR, exist_ok=True)

W1 = 3.4
H1 = 2.6


def save(fig, name):
    fig.savefig(os.path.join(OUTDIR, name + ".eps"), format="eps", bbox_inches="tight")
    fig.savefig(os.path.join(OUTDIR, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}")


def fig_model():
    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    s_circ = mpatches.Circle((1.8, 3.0), 1.0, color="#1f77b4", zorder=3)
    ax.add_patch(s_circ)
    ax.text(1.8, 3.0, r"$S$", ha="center", va="center", fontsize=12,
            color="white", fontweight="bold", zorder=4)
    ax.text(1.8, 1.7, r"$|\psi\rangle = \sum_i c_i |s_i\rangle$",
            ha="center", va="top", fontsize=7, color="#333333")

    rect = mpatches.FancyBboxPatch((3.5, 2.1), 2.2, 1.8,
                                   boxstyle="round,pad=0.1",
                                   edgecolor="#555555", facecolor="#f0f0f0",
                                   linewidth=0.9, zorder=2)
    ax.add_patch(rect)
    ax.text(4.6, 3.25, r"$\mathcal{E}_t$", ha="center", va="center",
            fontsize=11, color="#333333")
    ax.text(4.6, 2.5, "quantum\nchannel", ha="center", va="center",
            fontsize=6.5, color="#666666")

    ax.annotate("", xy=(3.5, 3.0), xytext=(2.8, 3.0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.1))

    colors_e = ["#d62728", "#ff7f0e", "#2ca02c"]
    ey = [4.4, 3.0, 1.6]
    for k, (ypos, col) in enumerate(zip(ey, colors_e)):
        e_circ = mpatches.Circle((8.2, ypos), 0.6, color=col, zorder=3)
        ax.add_patch(e_circ)
        ax.text(8.2, ypos, rf"$E_{k+1}$", ha="center", va="center",
                fontsize=8, color="white", fontweight="bold", zorder=4)
        ax.annotate("", xy=(7.6, ypos), xytext=(5.7, 3.0),
                    arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.9,
                                   connectionstyle="arc3,rad=0.15"))

    ax.annotate("", xy=(3.5, 0.55), xytext=(5.7, 0.55),
                arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.0))
    ax.text(4.6, 0.35, r"$t \geq \tau_{\mathcal{M}}$", ha="center", va="top",
            fontsize=8, color="#333333")

    ax.text(4.6, 5.7, r"$\tau_{\mathcal{M}} \geq \ln N / (2\pi\gamma)$",
            ha="center", va="center", fontsize=9, color="#111111",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffcc",
                      edgecolor="#aaaaaa", linewidth=0.7))

    fig.tight_layout(pad=0.3)
    save(fig, "f1_model")


def fig_N_scaling():
    fig, ax = plt.subplots(figsize=(W1, H1))
    N = np.logspace(np.log10(2), 6, 400)
    tau_ns = tau_measurement(N, 1e9) * 1e9

    ax.loglog(N, tau_ns, color="#1f77b4", lw=1.6)

    marks = [(2, "#d62728", "N=2"), (1e3, "#ff7f0e", "N=10³"), (1e6, "#2ca02c", "N=10⁶")]
    for Nv, col, lbl in marks:
        tv = tau_measurement(Nv, 1e9) * 1e9
        ax.scatter([Nv], [tv], color=col, s=28, zorder=5)
        ax.annotate(f"{tv:.2f} ns", xy=(Nv, tv), fontsize=7, color=col,
                    xytext=(6, 4), textcoords="offset points")

    ax.set_xlabel("Number of outcomes $N$")
    ax.set_ylabel(r"$\tau_{\mathcal{M}}$ (ns)")
    ax.set_title(r"Bound vs $N$, $\gamma/2\pi = 1$ GHz", fontsize=8)
    ax.grid(True, which="both", ls=":", lw=0.5, color="#cccccc")
    ax.tick_params(which="both", direction="in")
    fig.tight_layout(pad=0.5)
    save(fig, "f2_Nscale")


def fig_gamma_scaling():
    fig, ax = plt.subplots(figsize=(W1, H1))
    gamma = np.logspace(2, 10, 500)
    tau_s = tau_measurement(N=2, gamma=gamma)

    ax.loglog(gamma, tau_s, color="#9467bd", lw=1.6)

    regimes = [(1e2, "optical\nlattice", "#2ca02c"),
               (1e5, "NV center",  "#ff7f0e"),
               (1e9, "circuit\nQED", "#1f77b4")]
    for gv, lbl, col in regimes:
        tv = tau_measurement(N=2, gamma=gv)
        ax.scatter([gv], [tv], color=col, s=30, zorder=5)
        ax.annotate(lbl, xy=(gv, tv), fontsize=6.5, color=col,
                    xytext=(5, 6), textcoords="offset points")

    ax.set_xlabel(r"$\gamma/2\pi$ (Hz)")
    ax.set_ylabel(r"$\tau_{\mathcal{M}}$ (s)")
    ax.set_title(r"Bound vs coupling, $N = 2$", fontsize=8)
    ax.grid(True, which="both", ls=":", lw=0.5, color="#cccccc")
    ax.tick_params(which="both", direction="in")
    fig.tight_layout(pad=0.5)
    save(fig, "f3_gamma")


def fig_fidelity():
    fig, ax = plt.subplots(figsize=(W1, H1))
    gamma_vals = [1e8, 1e9, 1e10]
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    labels = [r"$\gamma/2\pi = 0.1$ GHz", r"$\gamma/2\pi = 1$ GHz",
              r"$\gamma/2\pi = 10$ GHz"]

    for gamma, col, lbl in zip(gamma_vals, colors, labels):
        tau_M = tau_measurement(N=2, gamma=gamma)
        tau_arr = np.linspace(0, 4 * tau_M, 800)
        F = fidelity(tau_arr, tau_M, gamma_sat=gamma)
        ax.plot(tau_arr / tau_M, F, color=col, lw=1.4, label=lbl)

    ax.axvline(1.0, color="#333333", ls="--", lw=0.9, label=r"$\tau = \tau_{\mathcal{M}}$")
    ax.axhline(1.0, color="#aaaaaa", ls=":", lw=0.7)
    ax.axhline(0.5, color="#aaaaaa", ls=":", lw=0.7)
    ax.set_xlabel(r"$\tau / \tau_{\mathcal{M}}$")
    ax.set_ylabel("Fidelity $F$")
    ax.set_title("Fidelity vs integration time", fontsize=8)
    ax.set_ylim(0.45, 1.05)
    ax.set_xlim(0, 4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.tick_params(which="both", direction="in")
    ax.grid(True, which="major", ls=":", lw=0.5, color="#cccccc")
    ax.text(1.05, 0.52, r"$\tau_{\mathcal{M}}$", fontsize=8, color="#333333")
    fig.tight_layout(pad=0.5)
    save(fig, "f4_fidelity")


def fig_darwinism():
    fig, ax = plt.subplots(figsize=(W1, H1))
    R = np.logspace(0, 20, 400)
    gamma = 1e14

    d_S_vals = [1e5, 1e10, 1e23]
    colors = ["#ff7f0e", "#1f77b4", "#d62728"]
    labels = [r"$d_S = 10^{5}$", r"$d_S = 10^{10}$", r"$d_S = 10^{23}$"]

    for d_S, col, lbl in zip(d_S_vals, colors, labels):
        tau_ps = tau_objectivity(d_S, R, gamma) * 1e12
        ax.loglog(R, tau_ps, color=col, lw=1.4, label=lbl)

    tau_macro = tau_objectivity(1e23, 1e20, 1e14) * 1e12
    ax.scatter([1e20], [tau_macro], color="#d62728", s=30, zorder=5)
    ax.annotate(f"{tau_macro:.2f} ps", xy=(1e20, tau_macro),
                fontsize=6.5, color="#d62728",
                xytext=(-55, 8), textcoords="offset points")

    ax.set_xlabel("Redundancy $R$")
    ax.set_ylabel(r"$\tau_{\rm obj}$ (ps)")
    ax.set_title(r"Objectivity timescale, $\gamma = 10^{14}\ \mathrm{s}^{-1}$", fontsize=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(True, which="both", ls=":", lw=0.5, color="#cccccc")
    ax.tick_params(which="both", direction="in")
    fig.tight_layout(pad=0.5)
    save(fig, "f5_darwin")


if __name__ == "__main__":
    fig_model()
    fig_N_scaling()
    fig_gamma_scaling()
    fig_fidelity()
    fig_darwinism()
    print("done →", OUTDIR)
