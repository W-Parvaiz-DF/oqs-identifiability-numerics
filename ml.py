"""Output-error maximum-likelihood estimation, Cramer-Rao bound and an equal-budget baseline
for the two-qubit example (uses the model in two_qubit_sampling.py)."""
import numpy as np, warnings
from scipy.linalg import expm, logm
from scipy.optimize import least_squares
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
NP = NA + n                                           # + 15 initial-state parameters


def q_of(At):
    return np.concatenate([At[:n, :n].ravel(), At[:n, n]])


def At_of(q):
    At = np.zeros((n + 1, n + 1)); At[:n, :n] = q[:n * n].reshape(n, n); At[:n, n] = q[n * n:NA]
    return At


def params_from_q(q):
    p = Binv @ q[:NA]
    return MOD.unpack(p)


def rel_errs(q):
    th, ga = params_from_q(q)
    return np.linalg.norm(th - th_true) / np.linalg.norm(th_true), np.linalg.norm(ga - ga_true) / np.linalg.norm(ga_true)


def state(psi):
    return MOD.state(np.outer(psi, psi.conj()))


# ---------------------------------------------------------------- forward model and sensitivities
EDIRS = np.zeros((NA, n + 1, n + 1))
for i in range(NA):
    if i < n * n: EDIRS[i, i // n, i % n] = 1
    else: EDIRS[i, i - n * n, n] = 1


def maps(At, levels, deriv):
    """One-step maps Phi_c and, if deriv, their derivatives along every generator parameter."""
    out = {}
    for c in levels:
        X = (At + DRIVE[c]) * DT
        if not deriv:
            out[c] = (expm(X), None); continue
        big = np.zeros((NA, 2 * (n + 1), 2 * (n + 1)))
        big[:, :n + 1, :n + 1] = X; big[:, n + 1:, n + 1:] = X; big[:, :n + 1, n + 1:] = EDIRS * DT
        E = expm(big)
        out[c] = (E[0, :n + 1, :n + 1], E[:, :n + 1, n + 1:])          # Phi, dPhi (NA, 16, 16)
    return out


def trajectory(q, seq, levels, deriv=False):
    At = At_of(q); x = np.append(q[NA:NP], 1.0)
    mp = maps(At, levels, deriv)
    xs = [x]; Ss = []
    if deriv:
        S = np.zeros((n + 1, NP)); S[:n, NA:] = np.eye(n); Ss.append(S)
    for c in seq:
        Phi, dPhi = mp[c]
        if deriv:
            S = Phi @ S
            S[:, :NA] += np.einsum('iab,b->ai', dPhi, x)
            Ss.append(S)
        x = Phi @ x; xs.append(x)
    return np.array(xs), (np.array(Ss) if deriv else None)


def sigma(xs, S):
    P = 2 * xs[:, :n]
    return np.sqrt(np.maximum(1 - P ** 2, 1.0 / S) / (4 * S))


def ml_fit(Y, seq, levels, S, q0, max_nfev=60):
    sig = sigma(Y, S)                                    # feasible weights from the data
    def res(q):
        xs, _ = trajectory(q, seq, levels)
        return ((xs[:, :n] - Y[:, :n]) / sig).ravel()
    def jac(q):
        _, Ss = trajectory(q, seq, levels, deriv=True)
        return (Ss[:, :n, :] / sig[:, :, None]).reshape(-1, NP)
    sol = least_squares(res, q0, jac=jac, method='lm', max_nfev=max_nfev, xtol=1e-12, ftol=1e-12)
    return sol.x, sol


def fisher(seq, levels, S, x0):
    q = np.concatenate([q_of(A0), x0[:n]])
    xs, Ss = trajectory(q, seq, levels, deriv=True)
    sig = sigma(xs, S)
    J = (Ss[:, :n, :] / sig[:, :, None]).reshape(-1, NP)
    return J.T @ J


def crb(seq, levels, S, x0):
    """Square roots of the Cramer-Rao bounds on E||theta-hat - theta||^2 and E||gamma-hat - gamma||_F^2, relative."""
    Fi = fisher(seq, levels, S, x0)
    w = np.linalg.eigvalsh(Fi)
    if w.min() <= 1e-12 * w.max(): return np.inf, np.inf
    C = np.linalg.inv(Fi)[:NA, :NA]
    Cp = Binv @ C @ Binv.T
    return np.sqrt(np.trace(Cp[:n, :n])) / np.linalg.norm(th_true), np.sqrt(np.trace(Cp[n:, n:])) / np.linalg.norm(ga_true)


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


# ---------------------------------------------------------------- equal-budget baseline: process tomography + log
k0, k1 = np.array([1, 0], complex), np.array([0, 1], complex)
ONE = [k0, k1, (k0 + k1) / np.sqrt(2), (k0 + 1j * k1) / np.sqrt(2)]
PREPS = np.array([state(np.kron(a, b)) for a in ONE for b in ONE])        # 16 x 16, full rank
assert np.linalg.matrix_rank(PREPS) == n + 1


def baseline(S_total_per_obs, tau, rng):
    """16 known preparations, evolve tau without control, full tomography; Phi-hat = X+ X-^{-1}."""
    Phi = expm(A0 * tau)
    Xm = PREPS.T
    Xp = measure((Phi @ Xm).T, S_total_per_obs, rng).T
    Ahat = logm(Xp @ np.linalg.inv(Xm)).real / tau
    return np.concatenate([q_of(Ahat), np.zeros(n)])


def baseline_spam(S_total_per_obs, tau, rng, eps):
    """As baseline(), but each preparation is depolarized by an unknown eps; the estimator assumes ideal states."""
    Phi = expm(A0 * tau)
    Xm_assumed = PREPS.T
    Xm_true = Xm_assumed.copy(); Xm_true[:n] *= (1 - eps)
    Xp = measure((Phi @ Xm_true).T, S_total_per_obs, rng).T
    Ahat = logm(Xp @ np.linalg.inv(Xm_assumed)).real / tau
    return np.concatenate([q_of(Ahat), np.zeros(n)])
