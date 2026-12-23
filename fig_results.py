"""Figure of the short version: relative RMS errors (markers) and sqrt(CRB) (lines) for S = 1e6, theta and gamma, with the support of gamma
unknown (open, dashed) and known (filled, solid). Reads data/."""
import os, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
from matplotlib.lines import Line2D
mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "font.size": 7.8, "axes.labelsize": 7.8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2})
SIZE = (3.32, 1.66)
CASES = [("undriven", "exact", r"Undriven, $|{+}{+}\rangle$", "#eb6834", "D"), ("driven", "fitted", r"Driven, $|00\rangle$", "#2a78d6", "s"),
         ("runs", None, r"Driven, intervals with $\vec{u}=0$", "#1b9e77", "^"), ("tomography", "True", "Tomography, inputs measured", "0.15", "o")]
def load(nm):
    f = f"data/final_{nm}_S1000000.npz"; return np.load(f if os.path.exists(f) else f.replace("final_", "sweep_"))
fig, axes = plt.subplots(1, 2, figsize=SIZE, layout="constrained"); fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.03)
for j, (ax, tag) in enumerate(zip(axes, [r"$\vec{\theta}$", r"$\gamma$"])):
    for nm, k, lab, c, mk in CASES:
        d = load(nm); K = d["K"]
        for m, ls, fill in (("free", (0, (4, 1.6)), False), ("blocks", "-", True)):
            key = f"{m}_{k}" if k else m; e = np.sqrt(np.nanmean(d[key + "_err"][:, :, j] ** 2, 1)); b = np.sqrt(np.nanmean(d[key + "_crb"][:, :, j] ** 2, 1)); ok = np.isfinite(b) & (b < 30) & (K >= (150 if nm == "runs" and m == "free" else 100))
            ax.plot(K[ok], b[ok], color=c, ls=ls, lw=0.8); ax.plot(K[ok], e[ok], ls="none", marker=mk, ms=2.7, mec=c, mfc=c if fill else "white", mew=0.7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(88, 910); ax.xaxis.set_major_locator(FixedLocator([100, 200, 400, 800])); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Number of samples $K$", labelpad=1); ax.set_ylabel(r"Relative error of " + tag, labelpad=1)
axes[0].set_ylim(1e-4, 9e-2); axes[1].set_ylim(1.7e-3, 5)
h = [Line2D([], [], color=c, marker=mk, ms=2.7, lw=0.8, label=lab) for _, _, lab, c, mk in CASES]
fig.legend(handles=h, loc="outside upper center", ncol=2, frameon=False, handlelength=1.8, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
fig.savefig("fig_results.pdf"); fig.savefig("fig_results.png", dpi=300)
