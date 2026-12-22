"""Driven protocol (both drives) from |++>, same seeds and settings as paper_figures.compute().
Writes data/pp_data.npz, which paper_figures.py reads for Fig. 2."""
import numpy as np, warnings
import paper_figures as pf
import two_qubit_sampling as tqs
warnings.filterwarnings("ignore")
pf.PROTOCOLS["drive2pp"] = (r"Drive both, $|{+}{+}\rangle$", [0, 1, 2], "++", "#7a4fc9", "v")
tqs.REPEATS, tqs.K_LIST, tqs.BAND = pf.REPEATS, pf.K_LIST, "iqr"
data = {}
data["drive2pp_th"], data["drive2pp_ga"], data["drive2pp_kstar"] = pf.run("drive2pp", None)
for S in pf.SHOTS:
    th, ga, _ = pf.run("drive2pp", S)
    data[f"drive2pp_S{int(S)}_th"], data[f"drive2pp_S{int(S)}_ga"] = th, ga
np.savez("data/pp_data.npz", **data)
print("K* drive2pp:", data["drive2pp_kstar"])
d = pf.load()
K = np.array(pf.K_LIST)
for S in pf.SHOTS:
    for key in ["autopp", "drive2", "drive2pp"]:
        src = data if key == "drive2pp" else d
        th = src[f"{key}_S{int(S)}_th"][:, 0]; ga = src[f"{key}_S{int(S)}_ga"][:, 0]
        sel = [list(K).index(k) for k in (50, 100, 200, 500, 800)]
        print(f"S={S:.0e} {key:9s} theta:", np.array2string(th[sel], precision=3), " gamma:", np.array2string(ga[sel], precision=3))
