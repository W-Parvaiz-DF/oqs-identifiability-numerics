"""One-qubit example for Proposition 6: undriven qubit from |+>, H = omega sz/2, 41 samples with omega dt = 0.5.
Samples, their derivatives with respect to (theta, gamma) and the initial state, and the shot noise."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
import numpy as np
from scipy.linalg import expm
from gksl import Model, reach_space, null_space
X = np.array([[0, 1], [1, 0]], complex); Yp = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex)
m = Model([X / np.sqrt(2), Yp / np.sqrt(2), Z / np.sqrt(2)]); n = 3; HB = m.HB
w, DT, K = 1.0, 0.5, 40
plus = np.array([1, 1]) / np.sqrt(2); b = m.state(np.outer(plus, plus))
def model(p, bb, deriv=True):
    At = m.Atilde(p); big = np.zeros((m.dim, 8, 8)); big[:, :4, :4] = At * DT; big[:, 4:, 4:] = At * DT; big[:, :4, 4:] = m.basis * DT
    E = expm(big); Ph, dPh = E[0, :4, :4], E[:, :4, 4:]
    x = np.append(bb, 1.0); S = np.zeros((4, m.dim + 3)); S[:3, m.dim:] = np.eye(3); xs, Ss = [x[:3]], [S[:3].copy()]
    for _ in range(K):
        S = Ph @ S; S[:, :m.dim] += np.einsum('iab,b->ai', dPh, x); x = Ph @ x; xs.append(x[:3]); Ss.append(S[:3].copy())
    return np.array(xs), np.array(Ss)
def sigma(xs, S): Pm = np.sqrt(2) * xs; return np.sqrt(np.maximum(1 - Pm ** 2, 1 / S) / (2 * S))      # x_j = <sigma_j>/sqrt2
