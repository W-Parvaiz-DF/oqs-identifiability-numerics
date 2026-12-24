"""Exact calculation for pure sigma_x noise (Example 7 of the short version): the physical parameters H_h = (omega sz + h sy)/2,
gamma_h = v_h v_h^T, v_h = sqrt(a) e_x + (h/sqrt(a)) e_z give exp(-h^2 t/a) times the trajectory of h = 0, so the parameters move by
order h and the samples by order h^2: the rate S^(-1/4) is attained."""
import numpy as np, qubit_model as Q
from scipy.linalg import expm
m, a = Q.m, 0.1; X, Y, Z = Q.X, Q.Yp, Q.Z
def params(h):
    v = np.array([np.sqrt(a), 0, h / np.sqrt(a)]); H = (Z + h * Y) / 2; return m.coords(np.array([np.trace(f @ H).real for f in m.F]), np.outer(v, v).astype(complex))
A0 = m.Atilde(params(0)); t = np.arange(41) * 0.5; x0 = np.array([expm(A0 * s) @ Q.b for s in t])
for h in (0.03, 0.01, 0.003, 0.001):
    x = np.array([expm(m.Atilde(params(h)) * s) @ Q.b for s in t])
    print(f"h = {h}: deviation from the identity {np.abs(x[:, :3] - np.exp(-h * h * t / a)[:, None] * x0[:, :3]).max():.1e}, parameters moved by {np.linalg.norm(params(h) - params(0)) / h:.3f} h, samples by at most {np.abs(x - x0).max() / h ** 2:.1f} h^2")
