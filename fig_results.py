"""Figure of the short version: relative RMS errors of theta (top) and gamma (bottom) against K for S = 1e6, and for S = 1e4 at K = 800
(open markers): (a), (c) with all parameters free and gamma >= 0 imposed (positive.py), (b), (d) with known support, with the Cramer-Rao
bounds as lines (sweep.py, undriven_support.py). Reads data/."""
import os, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
from matplotlib.lines import Line2D
mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "font.size": 7.8, "axes.labelsize": 7.8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2})
SIZE = (3.32, 2.12)
CASES = [("undriven", "exact", r"Undriven, $|{+}{+}\rangle$", "#eb6834", "D"), ("driven", "fitted", r"Driven, $|00\rangle$", "#2a78d6", "s"),
         ("runs", None, r"Driven, $\vec{u}=0$ only", "#1b9e77", "^"), ("tomography", "True", "Tomography", "0.15", "o")]
KS = [100, 150, 200, 300, 500, 800]
rms = lambda v, axis=0: np.sqrt(np.nanmean(np.square(v), axis))


def load(nm, S=1000000):
    f = f"data/final_{nm}_S{S}.npz"; return np.load(f if os.path.exists(f) else f.replace("final_", "sweep_"))


def known_support_1e4(nm, key):
    if nm == "undriven": return rms(np.load("data/undriven_support_K800_S10000.npz")["err"])
    d = load(nm, 10000); return rms(d[key + "_err"][list(d["K"]).index(800)])


fig, axes = plt.subplots(2, 2, figsize=SIZE, layout="constrained", sharex=True, sharey="row"); fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.03, hspace=0.02)
for row in (0, 1):
    for nm, k, lab, c, mk in CASES:
        name = "tomography_measured" if nm == "tomography" else nm; st = dict(color=c, marker=mk, ms=3, mew=0.7, clip_on=False, zorder=3); op = dict(st, ls="none", mfc="white")
        e = {K: rms(np.load(fn)["positive"])[row] for K in KS if os.path.exists(fn := f"data/positive_{name}_K{K}_S1000000.npz")}      # K = 100 is too short for "runs"
        axes[row, 0].plot(list(e), list(e.values()), lw=0.8, **st); axes[row, 0].plot(800, rms(np.load(f"data/positive_{name}_K800_S10000.npz")["positive"])[row], **op)
        d = load(nm); key = f"blocks_{k}" if k else "blocks"; ok = d["K"] >= 100
        axes[row, 1].plot(d["K"][ok], rms(d[key + "_crb"][ok][:, :, row], 1), color=c, lw=0.8); axes[row, 1].plot(d["K"][ok], rms(d[key + "_err"][ok][:, :, row], 1), ls="none", **st)
        axes[row, 1].plot(800, known_support_1e4(nm, key)[row], **op)
for ax, title in zip(axes.flat, [r"(a) free, $\gamma\succeq0$", "(b) known support", "(c)", "(d)"]):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(88, 910); ax.xaxis.set_major_locator(FixedLocator([100, 200, 400, 800])); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
    if len(title) > 3: ax.set_title(title, fontsize=7.8, pad=2.5)
for ax in axes[1]: ax.set_xlabel(r"Number of samples $K$", labelpad=1)
axes[0, 0].set_ylabel(r"Error of $\vec{\theta}$", labelpad=1); axes[1, 0].set_ylabel(r"Error of $\gamma$", labelpad=1); axes[0, 0].set_ylim(1.2e-4, 3e-2); axes[1, 0].set_ylim(2.2e-3, 0.9)
h = [Line2D([], [], color=c, marker=mk, ms=3, lw=0.8, label=lab) for _, _, lab, c, mk in CASES]
fig.legend(handles=h, loc="outside upper center", ncol=4, frameon=False, handlelength=1.4, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.1)
fig.savefig("fig_results.pdf"); fig.savefig("fig_results.png", dpi=300)
