"""Shared pieces for the two-qubit example: parameter vectors and their maps, shot noise, linear estimates, and the 16 input states
of process tomography. The model is in two_qubit_sampling.py; the fits and the Cramer-Rao bounds are in fits.py."""
import numpy as np, warnings
from scipy.linalg import logm
warnings.filterwarnings("ignore")
import two_qubit_sampling as tqs
from gksl import Model

n, N, DT = tqs.n, tqs.N, tqs.DT
A0 = tqs.A0
DRIVE = [G - A0 for G in tqs.GEN]                     # known control part of each setting (0 for c = 0)
MOD = Model(tqs.F)
th_true, ga_true = tqs.theta_true, tqs.gamma_true
p_true = MOD.coords(th_true, ga_true)
# p (theta, gamma coordinates) -> q = (vec A, beta), the free top block of Atilde
Bmap = np.array([np.concatenate([Bi[:n, :n].ravel(), Bi[:n, n]]) for Bi in MOD.basis]).T     # 240 x 240
Binv = np.linalg.inv(Bmap)
NA = n * n + n                                        # 240 generator parameters


def q_of(At):
    return np.concatenate([At[:n, :n].ravel(), At[:n, n]])


def params_from_q(q):
    p = Binv @ q[:NA]
    return MOD.unpack(p)


def rel_errs(q):
    th, ga = params_from_q(q)
    return np.linalg.norm(th - th_true) / np.linalg.norm(th_true), np.linalg.norm(ga - ga_true) / np.linalg.norm(ga_true)


def state(psi):
    return MOD.state(np.outer(psi, psi.conj()))


# unit directions of the generator parameters q
EDIRS = np.zeros((NA, n + 1, n + 1))
for i in range(NA):
    if i < n * n: EDIRS[i, i // n, i % n] = 1
    else: EDIRS[i, i - n * n, n] = 1


def sigma(xs, S):
    P = 2 * xs[:, :n]
    return np.sqrt(np.maximum(1 - P ** 2, 1.0 / S) / (4 * S))


# ---------------------------------------------------------------- linear initial estimate (per setting)
def linear_estimate(Y, seq, levels):
    I = np.eye(n + 1); est = []
    for c in levels:
        idx = np.flatnonzero(seq == c)
        if len(idx) == 0: continue
        Z0, Z1 = Y[idx].T, Y[idx + 1].T
        Phi = I + (Z1 - Z0) @ np.linalg.pinv(Z0)
        est.append(logm(Phi).real / DT - DRIVE[c])
    return np.mean(est, axis=0)


def linear_any(Y, seq, levels, tol=1e-9):
    """Noise-free estimator of Theorem 2: use the settings whose data already have full rank."""
    full = []
    for c in levels:
        idx = np.flatnonzero(seq == c)
        if len(idx) == 0: continue
        Z0 = Y[idx].T
        s = np.linalg.svd(Z0, compute_uv=False)
        if s.size >= n + 1 and s[n] > tol: full.append(c)
    if not full: return linear_estimate(Y, seq, levels)
    est = []
    for c in full:
        idx = np.flatnonzero(seq == c); Z0, Z1 = Y[idx].T, Y[idx + 1].T
        est.append(logm(Z1 @ np.linalg.pinv(Z0)).real / DT - DRIVE[c])
    return np.mean(est, axis=0)


# ---------------------------------------------------------------- data
def simulate(seq, x0):
    xs = [x0]
    for c in seq: xs.append(tqs.PROP[c] @ xs[-1])
    return np.array(xs)


def measure(xs, S, rng):
    Y = xs.copy()
    if S is None: return Y
    pp = np.clip((1 + 2 * xs[:, :n]) / 2, 0, 1)
    Y[:, :n] = (2 * rng.binomial(int(S), pp) / S - 1) / 2
    return Y


# ---------------------------------------------------------------- input states of process tomography
k0, k1 = np.array([1, 0], complex), np.array([0, 1], complex)
ONE = [k0, k1, (k0 + k1) / np.sqrt(2), (k0 + 1j * k1) / np.sqrt(2)]
PREPS = np.array([state(np.kron(a, b)) for a in ONE for b in ONE])        # 16 x 16, full rank
assert np.linalg.matrix_rank(PREPS) == n + 1
