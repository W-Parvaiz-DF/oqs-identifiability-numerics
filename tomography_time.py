"""Cramer-Rao bound of the tomography baseline against its evolution time tau, at the budget of K = 800, S = 1e6 (relative errors)."""
import numpy as np, fits as f
Stot = 801 * 1e6 / 16
for model in ("free", "blocks"):
    for measured in (True, False):
        print(model, "inputs measured" if measured else "inputs known")
        for tau in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
            a, b = f.Tomo(model, measured, tau).crb(Stot); print(f"   tau = {tau}: theta {a:.2e}, gamma {b:.4f}")
