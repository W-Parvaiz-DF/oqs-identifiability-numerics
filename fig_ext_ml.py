"""
Full-width figure for the extended version: shot noise, S = 1e6; ML estimates, Cramer-Rao bound and
process tomography at equal shot budget, for (a) theta and (b) gamma.
Writes fig3_ml.pdf/.png. Reads data/noise_{autopp,drive2,drive2pp}.npz (sweep_noise.py).
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
from matplotlib.lines import Line2D

mpl.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "legend.frameon": False, "legend.handlelength": 2.2,
})
P = {"autopp": (r"No control, $|{+}{+}\rangle$", "#eb6834", "D"),
     "drive2": (r"Drive both, $|00\rangle$", "#2a78d6", "s"),
     "drive2pp": (r"Drive both, $|{+}{+}\rangle$", "#8e5bd6", "v")}
KMIN = 100


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), layout="constrained")
    for j, (ax, tag) in enumerate(zip(axes, [r"(a) $\vec\theta$", r"(b) $\gamma$"])):
        for k in ["autopp", "drive2", "drive2pp"]:
            n = np.load(f"data/noise_{k}.npz")
            K = n["S1000000_K"]; sel = K >= KMIN
            ml, crb = n["S1000000_ml"][sel, :, j], n["S1000000_crb"][sel, :, j]
            lab, c, m = P[k]
            q = np.percentile(ml, [50, 25, 75], axis=1)
            ax.plot(K[sel], np.median(crb, axis=1), color=c, ls="--", lw=1.0)
            ax.errorbar(K[sel], q[0], yerr=[q[0] - q[1], q[2] - q[0]], fmt=m, color=c, elinewidth=0.7, capsize=0)
            if k == "drive2":
                for key, ls in [("base", "-"), ("bspam", "--")]:
                    e = np.median(n[f"S1000000_{key}"][sel, :, j], axis=1)
                    ax.plot(K[sel], e, color="k", ls=ls, marker="x", ms=3.5, lw=0.9)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(85, 900)
        ax.xaxis.set_major_locator(FixedLocator([100, 200, 500, 800]))
        ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"Number of samples $K$")
        ax.text(0.03, 0.04, tag, transform=ax.transAxes, ha="left", va="bottom")
    axes[0].set_ylabel("Relative error")
    axes[0].set_ylim(5e-5, 0.2); axes[1].set_ylim(4e-3, 6)
    hp = [Line2D([], [], color=P[k][1], marker=P[k][2], ls="none", label=P[k][0] + ", ML") for k in P]
    hs = [Line2D([], [], color="0.3", ls="--", label=r"$\sqrt{\mathrm{CRB}}$"),
          Line2D([], [], color="k", marker="x", label="Tomography, ideal preparations"),
          Line2D([], [], color="k", marker="x", ls="--", label="Tomography, 1% preparation error")]
    fig.legend(handles=hp + hs, loc="outside upper center", ncol=3, frameon=False)
    fig.savefig("fig3_ml.pdf")
    fig.savefig("fig3_ml.png", dpi=150)


if __name__ == "__main__":
    main()
