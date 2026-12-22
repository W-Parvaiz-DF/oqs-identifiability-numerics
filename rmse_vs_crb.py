"""Relative root-mean-square ML error against the square root of the Cramer-Rao bound (S = 1e6),
from the saved sweeps data/noise_{autopp,drive2,drive2pp}.npz (sweep_noise.py)."""
import numpy as np
for name in ["autopp", "drive2", "drive2pp"]:
    d = np.load(f"data/noise_{name}.npz")
    K, ml, crb = d["S1000000_K"], d["S1000000_ml"], d["S1000000_crb"]
    for i, k in enumerate(K):
        if k < 100:
            continue
        rmse = np.sqrt(np.mean(ml[i] ** 2, axis=0))
        bound = np.sqrt(np.mean(crb[i] ** 2, axis=0))
        print(f"{name:9s} K={k:4d}  RMSE/sqrt(CRB): theta {rmse[0]/bound[0]:.2f}  gamma {rmse[1]/bound[1]:.2f}")
