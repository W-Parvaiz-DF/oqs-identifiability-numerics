"""Fits for the two-qubit example: free generator (240 parameters) or known support of gamma (33 parameters),
control amplitudes known or fitted, for the trajectory protocols and for process tomography with known or measured inputs.
All fits are weighted least squares on the samples (output error) with exact Jacobians; bounds are Cramer-Rao bounds of
the binomial noise."""
import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import least_squares
import ml

n, NA, DT = ml.n, ml.NA, ml.DT
HB = ml.MOD.HB
thn, gan = np.linalg.norm(ml.th_true), np.linalg.norm(ml.ga_true)

# ---------------------------------------------------------------- parametrizations p -> q = (vec A, beta), p = (theta, coordinates of gamma)
P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
BLOCKS = [[next(j for j, F in enumerate(ml.tqs.F) if np.allclose(F, np.kron(P[a], P[0]) / 2)) for a in (1, 2, 3)],
          [next(j for j, F in enumerate(ml.tqs.F) if np.allclose(F, np.kron(P[0], P[a]) / 2)) for a in (1, 2, 3)]]
_in = lambda B, blk: np.allclose(np.delete(B, blk, 0), 0) and np.allclose(np.delete(B, blk, 1), 0)
KEEP = [i for i, B in enumerate(HB) if any(_in(B, b) for b in BLOCKS)]                      # 18 real coordinates of the two 3x3 blocks
R = np.zeros((NA, n + len(KEEP))); R[:n, :n] = np.eye(n)
for c, i in enumerate(KEEP): R[n + i, n + c] = 1
MODELS = {"free": np.eye(NA), "blocks": R}                                                  # columns: directions in p


def errors(p):
    th, ga = ml.MOD.unpack(p)
    return np.linalg.norm(th - ml.th_true) / thn, np.linalg.norm(ga - ml.ga_true) / gan


def bound(J, T):
    """sqrt(CRB) of (theta, gamma), relative; J: whitened Jacobian, first T.shape[1] columns belong to T."""
    k = T.shape[1]; F = J.T @ J; d = 1 / np.sqrt(np.diag(F)); Fs = F * d[:, None] * d
    if np.linalg.eigvalsh(Fs)[0] < 1e-13: return np.inf, np.inf
    C = (np.linalg.inv(Fs) * d[:, None] * d)[:k, :k]; C = T @ C @ T.T
    return np.sqrt(np.trace(C[:n, :n])) / thn, np.sqrt(np.trace(C[n:, n:])) / gan


# ---------------------------------------------------------------- trajectory protocols: z = (coordinates of p, b, [alpha_1, alpha_2])
class Traj:
    def __init__(self, seq, levels, model, fit_alpha=False, tilt=None):
        self.seq, self.levels, self.T, self.fa = np.asarray(seq), levels, MODELS[model], fit_alpha
        self.k = self.T.shape[1]
        self.E = np.tensordot((ml.Bmap @ self.T).T, ml.EDIRS, axes=1)                       # generator directions
        self.npar = self.k + n + (2 if fit_alpha else 0)
        self.D = ml.DRIVE

    def run(self, z, deriv=False):
        k = self.k; At = np.tensordot(z[:k], self.E, axes=1); a = z[k + n:] if self.fa else (1.0, 1.0)
        mp = {}
        for c in self.levels:
            X = (At + (self.D[c] * a[c - 1] if c else 0)) * DT
            if not deriv: mp[c] = (expm(X), None); continue
            dirs = self.E if not (self.fa and c) else np.concatenate([self.E, self.D[c][None]])
            big = np.zeros((len(dirs), 2 * (n + 1), 2 * (n + 1)))
            big[:, :n + 1, :n + 1] = X; big[:, n + 1:, n + 1:] = X; big[:, :n + 1, n + 1:] = dirs * DT
            Ex = expm(big); mp[c] = (Ex[0, :n + 1, :n + 1], Ex[:, :n + 1, n + 1:])
        x = np.append(z[k:k + n], 1.0); xs = [x]
        if deriv: Sx = np.zeros((n + 1, self.npar)); Sx[:n, k:k + n] = np.eye(n); out = [Sx]
        for c in self.seq:
            Ph, dPh = mp[c]
            if deriv:
                g = np.einsum('iab,b->ai', dPh, x); Sx = Ph @ Sx; Sx[:, :k] += g[:, :k]
                if self.fa and c: Sx[:, k + n + c - 1] += g[:, k]
                out.append(Sx)
            x = Ph @ x; xs.append(x)
        return np.array(xs)[:, :n], (np.array(out)[:, :n] if deriv else None)

    def z_true(self, x0):
        z = np.concatenate([np.linalg.lstsq(self.T, ml.p_true, rcond=None)[0], x0[:n]])
        return np.concatenate([z, [1.0, 1.0]]) if self.fa else z

    def fit(self, Y, S, z0, max_nfev=80):
        sig = ml.sigma(Y, S) if S else np.ones((len(Y), n))
        res = lambda z: ((self.run(z)[0] - Y[:, :n]) / sig).ravel()
        jac = lambda z: (self.run(z, True)[1] / sig[:, :, None]).reshape(-1, self.npar)
        s = least_squares(res, z0, jac=jac, method='lm', max_nfev=max_nfev, xtol=1e-12, ftol=1e-12)
        return s.x, 2 * s.cost / (Y[:, :n].size - self.npar)

    def start(self, Y):
        q = ml.q_of(ml.linear_estimate(Y, self.seq, self.levels))
        z = np.concatenate([np.linalg.lstsq(ml.Bmap @ self.T, q, rcond=None)[0], Y[0, :n]])
        return np.concatenate([z, [1.0, 1.0]]) if self.fa else z

    def p(self, z): return self.T @ z[:self.k]

    def crb(self, S, x0):
        xs, J = self.run(self.z_true(x0), True); sig = ml.sigma(xs, S)
        return bound((J / sig[:, :, None]).reshape(-1, self.npar), self.T)


# ---------------------------------------------------------------- tomography: 16 product inputs, evolution time tau, budget per expectation value
class Tomo:
    def __init__(self, model, measured, tau=1.0):
        self.T, self.meas, self.tau = MODELS[model], measured, tau; self.k = self.T.shape[1]
        self.E = np.tensordot((ml.Bmap @ self.T).T, ml.EDIRS, axes=1); self.npar = self.k + (16 * n if measured else 0)
        self.Phi = expm(ml.A0 * tau)

    def data(self, Stot, rng, X=None, frac=0.5):
        X = ml.PREPS if X is None else X
        self.S0, self.S1 = Stot * frac, Stot * (1 - frac) if self.meas else Stot
        Y1 = ml.measure((self.Phi @ X.T).T, self.S1, rng)
        return (ml.measure(X, self.S0, rng) if self.meas else ml.PREPS), Y1

    def model(self, z, deriv):
        X = np.tensordot(z[:self.k], self.E, axes=1) * self.tau
        B = np.column_stack([z[self.k:].reshape(16, n), np.ones(16)]) if self.meas else ml.PREPS
        big = np.zeros((self.k if deriv else 1, 2 * (n + 1), 2 * (n + 1)))
        big[:, :n + 1, :n + 1] = X; big[:, n + 1:, n + 1:] = X
        if deriv: big[:, :n + 1, n + 1:] = self.E * self.tau
        Ex = expm(big); Ph = Ex[0, :n + 1, :n + 1]; Y1 = (Ph @ B.T).T[:, :n]
        if not deriv: return B[:, :n], Y1
        J1 = np.zeros((16, n, self.npar)); J1[:, :, :self.k] = np.einsum('iab,mb->mai', Ex[:, :n, n + 1:], B)
        J0 = np.zeros((16, n, self.npar))
        if self.meas:
            for m in range(16):
                J1[m][:, self.k + m * n:self.k + (m + 1) * n] = Ph[:n, :n]; J0[m][:, self.k + m * n:self.k + (m + 1) * n] = np.eye(n)
        return J0, J1

    def fit(self, Y0, Y1):
        q = ml.q_of(logm(np.linalg.solve(Y0, Y1).T).real / self.tau)
        z0 = np.linalg.lstsq(ml.Bmap @ self.T, q, rcond=None)[0]
        if self.meas: z0 = np.concatenate([z0, Y0[:, :n].ravel()])
        s1 = ml.sigma(Y1, self.S1); s0 = ml.sigma(Y0, self.S0) if self.meas else None
        def res(z):
            B, M = self.model(z, False); r = ((M - Y1[:, :n]) / s1).ravel()
            return np.concatenate([((B - Y0[:, :n]) / s0).ravel(), r]) if self.meas else r
        def jac(z):
            J0, J1 = self.model(z, True); J = (J1 / s1[:, :, None]).reshape(-1, self.npar)
            return np.vstack([(J0 / s0[:, :, None]).reshape(-1, self.npar), J]) if self.meas else J
        s = least_squares(res, z0, jac=jac, method='lm', max_nfev=60, xtol=1e-12, ftol=1e-12)
        return self.T @ s.x[:self.k]

    def crb(self, Stot, frac=0.5):
        self.S0, self.S1 = Stot * frac, Stot * (1 - frac) if self.meas else Stot
        z = np.linalg.lstsq(self.T, ml.p_true, rcond=None)[0]
        if self.meas: z = np.concatenate([z, ml.PREPS[:, :n].ravel()])
        J0, J1 = self.model(z, True); X, Y1 = ml.PREPS, (self.Phi @ ml.PREPS.T).T
        J = (J1 / ml.sigma(Y1, self.S1)[:, :, None]).reshape(-1, self.npar)
        if self.meas: J = np.vstack([(J0 / ml.sigma(X, self.S0)[:, :, None]).reshape(-1, self.npar), J])
        return bound(J, self.T)


kp = (ml.k0 + ml.k1) / np.sqrt(2)
X00, XPP = ml.state(np.kron(ml.k0, ml.k0)), ml.state(np.kron(kp, kp))
PROTO = {"undriven": ([0], XPP), "driven": ([0, 1, 2], X00), "drivenpp": ([0, 1, 2], XPP)}


def simulate(seq, x0, alpha=(1.0, 1.0)):
    PR = [expm((ml.A0 + (ml.DRIVE[c] * alpha[c - 1] if c else 0)) * DT) for c in range(3)]
    xs = [x0]
    for c in seq: xs.append(PR[c] @ xs[-1])
    return np.array(xs)
