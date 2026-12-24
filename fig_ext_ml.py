"""Fig. 3 of the extended version: relative RMS errors (markers) of theta and gamma against K, with all 240 parameters free, with gamma >= 0
imposed in the fit (positive.py) and with the support of gamma known, for S = 1e6 (filled) and S = 1e4 (open). Lines: Cramer-Rao bounds,
except for gamma >= 0. Reads data/; writes fig3_ml.pdf/.png."""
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


def positive(name, K, S):
    fn = f"data/positive_{name}_K{K}_S{S}.npz"; return np.sqrt(np.mean(np.square(np.load(fn)["positive"]), 0)) if os.path.exists(fn) else None


SETS = ((10000, (0, (4, 1.6)), False), (1000000, "-", True)); POS = {("tomography", "True"): "tomography_measured", ("tomography", "False"): "tomography_known"}
fig, axes = plt.subplots(2, 3, figsize=(7.05, 4.0), layout="constrained", sharex=True); fig.get_layout_engine().set(w_pad=0.015, h_pad=0.015, wspace=0.02, hspace=0.02)
for i, (j, sym) in enumerate(((0, r"$\vec{\theta}$"), (1, r"$\gamma$"))):
    for c_, (m, title) in enumerate((("free", "all parameters free"), ("positive", r"free, $\gamma\succeq0$"), ("blocks", "known support"))):
        ax = axes[i, c_]
        for name, k, _, c, mk in CASES:
            for S, ls, fill in SETS:
                if m == "positive":
                    e = {K: positive(POS.get((name, k), name), K, S) for K in (100, 150, 200, 300, 500, 800)}; e = {K: v[j] for K, v in e.items() if v is not None}
                    if name == "undriven" and S < 1e5: continue
                    ax.plot(list(e), list(e.values()), color=c, ls=ls, lw=0.7, marker=mk, ms=3.2, mec=c, mfc=c if fill else "white", mew=0.7); continue
                d = load(name, S)
                if d is None: continue
                K = d["K"]; key = f"{m}_{k}" if k else m; e, b = (np.sqrt(np.nanmean(d[key + s][:, :, j] ** 2, 1)) for s in ("_err", "_crb"))
                first = {("runs", "free", 1000000): 150, ("runs", "free", 10000): 300}.get((name, m, S), 100)      # before that, the fit does not reach its bound
                ok = np.isfinite(b) & (K >= first); ax.plot(K[ok], b[ok], color=c, ls=ls, lw=0.9); ax.plot(K[ok], e[ok], ls="none", marker=mk, ms=3.2, mec=c, mfc=c if fill else "white", mew=0.7)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(88, 910); ax.xaxis.set_major_locator(FixedLocator([100, 200, 400, 800])); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"({'abcdef'[3 * i + c_]}) {sym}, {title}", fontsize=8.5, pad=3)
        if i: ax.set_xlabel(r"Number of samples $K$", labelpad=1)
    axes[i, 0].set_ylabel("Relative error of " + sym, labelpad=1)
h = [Line2D([], [], color=c, marker=mk, ms=3.2, lw=0.9, label=lab) for _, _, lab, c, mk in CASES] + [Line2D([], [], ls="none", label=" "), Line2D([], [], color="k", lw=0.9, label=r"$S=10^6$"), Line2D([], [], color="k", lw=0.9, ls=(0, (4, 1.6)), label=r"$S=10^4$")]
fig.legend(handles=h, loc="outside upper center", ncol=4, frameon=False, handlelength=2.0, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.1, labelspacing=0.3)
fig.savefig("fig3_ml.pdf"); fig.savefig("fig3_ml.png", dpi=250)
