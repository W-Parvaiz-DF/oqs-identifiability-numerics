"""Root-mean-square relative errors and sqrt(CRB) from the saved sweeps: Table 1 of the short version and the numbers in the text."""
import os, warnings, numpy as np
warnings.filterwarnings("ignore")                       # empty slices: cases that were not run
def load(name, S):
    fn = f"data/final_{name}_S{S}.npz"; fn = fn if os.path.exists(fn) else fn.replace("final_", "sweep_"); return np.load(fn) if os.path.exists(fn) else None
ROWS = [("undriven", "exact", "Undriven |++>"), ("driven", "fitted", "Driven |00>, amplitudes fitted"), ("driven", "exact", "Driven |00>, amplitudes known"),
        ("driven", "off", "Driven |00>, amplitudes 1% off, not fitted"), ("runs", None, "Driven |00>, intervals with u = 0 only"),
        ("tomography", "True", "Tomography, inputs measured"), ("tomography", "False", "Tomography, inputs known")]
for S in (1000000, 10000):
    for K in (100, 800):
        print(f"\nS = {S:.0e}, K = {K}")
        for name, key, label in ROWS:
            d = load(name, S)
            if d is None or K not in d["K"]: continue
            i = list(d["K"]).index(K); out = []
            if np.isnan(d[("free_" + key if key else "free") + "_err"][i]).all(): continue
            for m in ("free", "blocks"):
                k = f"{m}_{key}" if key else m; e = np.sqrt(np.nanmean(d[k + "_err"][i] ** 2, 0)); b = np.sqrt(np.nanmean(d[k + "_crb"][i] ** 2, 0)); out.append(f"{m}: theta {e[0]:.1e}, gamma {e[1]:.2g}" + (f" (bound {b[0]:.1e}, {b[1]:.2g})" if np.isfinite(b).all() else ""))
            print(f"  {label:44s}", " | ".join(out))
print("\nWith gamma >= 0 imposed in the fit (positive.py), K = 800; 'free' is the unconstrained fit to the same data")
for S in (1000000, 10000):
    for name in ("undriven", "driven", "runs", "tomography_measured", "tomography_known"):
        d = np.load(f"data/positive_{name}_K800_S{S}.npz"); f, p = (np.sqrt(np.mean(d[k] ** 2, 0)) for k in ("free", "positive"))
        print(f"  S = {S:.0e}  {name:20s} free: theta {f[0]:.1e}, gamma {f[1]:.2g} | gamma >= 0: theta {p[0]:.1e}, gamma {p[1]:.2g}  ({len(d['positive'])} realizations)")
