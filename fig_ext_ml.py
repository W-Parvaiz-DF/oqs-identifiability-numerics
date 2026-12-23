"""Fig. 3 of the extended version: relative RMS errors (markers) and sqrt(CRB) (lines) of theta and gamma, with all 240 parameters free and
with the support of gamma known, for S = 1e6 (filled, solid) and S = 1e4 (open, dashed). Reads data/; writes fig3_ml.pdf/.png."""
import os, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
from matplotlib.lines import Line2D
mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5})
CASES = [("undriven", "exact", r"Undriven, $|{+}{+}\rangle$", "#eb6834", "D"), ("driven", "fitted", r"Driven, $|00\rangle$", "#2a78d6", "s"),
         ("runs", None, r"Driven, intervals with $\vec{u}=0$", "#1b9e77", "^"), ("tomography", "True", "Tomography, inputs measured", "0.15", "o"), ("tomography", "False", "Tomography, inputs known", "0.55", "v")]


def load(name, S):
    fn = f"data/final_{name}_S{S}.npz"; fn = fn if os.path.exists(fn) else fn.replace("final_", "sweep_")
    return np.load(fn) if os.path.exists(fn) else None


fig, axes = plt.subplots(1, 4, figsize=(7.05, 2.35), layout="constrained"); fig.get_layout_engine().set(w_pad=0.015, h_pad=0.015, wspace=0.02)
for ax, (m, j, tag) in zip(axes, [("free", 0, r"(a) $\vec{\theta}$, free"), ("free", 1, r"(b) $\gamma$, free"), ("blocks", 0, r"(c) $\vec{\theta}$, known support"), ("blocks", 1, r"(d) $\gamma$, known support")]):
    for name, k, _, c, mk in CASES:
        for S, ls, fill in ((10000, (0, (4, 1.6)), False), (1000000, "-", True)):
            d = load(name, S)
            if d is None: continue
            K = d["K"]; key = f"{m}_{k}" if k else m
            e, b = (np.sqrt(np.nanmean(d[key + s][:, :, j] ** 2, 1)) for s in ("_err", "_crb"))
            first = {("runs", "free", 1000000): 150, ("runs", "free", 10000): 300}.get((name, m, S), 100)      # before that, the fit does not reach its bound
            ok = np.isfinite(b) & (K >= first); ax.plot(K[ok], b[ok], color=c, ls=ls, lw=0.9); ax.plot(K[ok], e[ok], ls="none", marker=mk, ms=3.2, mec=c, mfc=c if fill else "white", mew=0.7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(88, 910); ax.xaxis.set_major_locator(FixedLocator([100, 200, 400, 800])); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Number of samples $K$", labelpad=1); ax.set_title(tag, fontsize=8.5, pad=3)
axes[0].set_ylabel("Relative error", labelpad=1)
h = [Line2D([], [], color=c, marker=mk, ms=3.2, lw=0.9, label=lab) for _, _, lab, c, mk in CASES] + [Line2D([], [], ls="none", label=" "), Line2D([], [], color="k", lw=0.9, label=r"$S=10^6$"), Line2D([], [], color="k", lw=0.9, ls=(0, (4, 1.6)), label=r"$S=10^4$")]
fig.legend(handles=h, loc="outside upper center", ncol=4, frameon=False, handlelength=2.0, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.1, labelspacing=0.3)
fig.savefig("fig3_ml.pdf"); fig.savefig("fig3_ml.png", dpi=250)
