"""
Figure of the short version (column width): (a) exact data, Theorem 2 estimator; (b) shot noise, S = 1e6,
maximum-likelihood fit, Cramer-Rao bound and process tomography at equal shot budget.
Writes fig_results.pdf/.png. Reads data/free.npz (sweep_free.py) and data/noise_{autopp,drive2,drive2pp}.npz (sweep_noise.py).
"""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
from matplotlib.lines import Line2D

mpl.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6, "lines.linewidth": 1.0, "lines.markersize": 2.6,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "legend.handlelength": 1.8, "legend.columnspacing": 0.9, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2, "legend.frameon": False,
})
SIZE = (3.32, 1.68)          # inches; Automatica column width is 8.4 cm
P = {"auto00": (r"No control, $|00\rangle$", "0.55", "o"),
     "autopp": (r"No control, $|{+}{+}\rangle$", "#eb6834", "D"),
     "drive1": (r"Drive qubit 1, $|00\rangle$", "#1baf7a", "^"),
     "drive2": (r"Drive both, $|00\rangle$", "#2a78d6", "s"),
     "drive2pp": (r"Drive both, $|{+}{+}\rangle$", "#8e5bd6", "v")}
KMIN = 100                    # below, Levenberg-Marquardt from the linear estimate often stops at a local minimum


def axes_style(ax, ylim, yticks):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(14, 900); ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
    ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.set_xlabel(r"Number of samples $K$", labelpad=1)


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.04)

    # (a) exact data, relative theta error, Theorem 2 estimator (any setting at full rank)
    d = np.load("data/free.npz")
    K = d["K"]
    for k in ["auto00", "autopp", "drive1", "drive2"]:
        lab, c, m = P[k]
        e = d[f"{k}_th"]
        a.fill_between(K, e[:, 1], e[:, 2], color=c, alpha=0.18, lw=0)
        a.plot(K, e[:, 0], marker=m, color=c, label=lab)
        ks = float(d[f"{k}_kstar"])
        if ks > 0:
            a.axvline(ks, color=c, ls=":", lw=0.9)
    a.text(0.97, 0.985, r"(a) exact, $\vec\theta$", transform=a.transAxes, ha="right", va="top")
    axes_style(a, (1e-16, 1e3), [10.0 ** p for p in range(-16, 4, 4)])
    a.set_ylabel("Relative error", labelpad=1)

    # (b) shot noise, S = 1e6, relative gamma error
    for k in ["autopp", "drive2", "drive2pp"]:
        f = f"data/noise_{k}.npz"
        if not os.path.exists(f):
            continue
        n = np.load(f)
        K, ml, crb = n["S1000000_K"], n["S1000000_ml"][:, :, 1], n["S1000000_crb"][:, :, 1]
        sel = K >= KMIN
        lab, c, m = P[k]
        q = np.percentile(ml[sel], [50, 25, 75], axis=1)
        cm = np.median(crb[sel], axis=1)
        ok = np.isfinite(cm)
        b.plot(K[sel][ok], cm[ok], color=c, ls="--", lw=0.8)
        b.errorbar(K[sel], q[0], yerr=[q[0] - q[1], q[2] - q[0]], fmt=m, color=c, ms=2.2 if k == "drive2pp" else 2.6,
                   elinewidth=0.6, capsize=0, label=lab)
        if k == "drive2":
            for key, ls in [("base", "-"), ("bspam", "--")]:
                e = np.median(n[f"S1000000_{key}"][sel, :, 1], axis=1)
                b.plot(K[sel], e, color="k", ls=ls, marker="x", ms=2.4, lw=0.8)
    b.text(0.04, 0.04, r"(b) $S=10^6$, $\gamma$", transform=b.transAxes, ha="left", va="bottom")
    axes_style(b, (4e-3, 6e0), [1e-2, 1e-1, 1e0])
    b.set_xlim(85, 900); b.xaxis.set_major_locator(FixedLocator([100, 200, 500]))

    hp = [Line2D([], [], color=P[k][1], marker=P[k][2], label=P[k][0])
          for k in ["auto00", "autopp", "drive1", "drive2", "drive2pp"]]
    fig.legend(handles=hp, loc="outside upper center", ncol=3, frameon=False, columnspacing=0.7)
    fig.savefig("fig_results.pdf")
    fig.savefig("fig_results.png", dpi=220)


if __name__ == "__main__":
    main()
