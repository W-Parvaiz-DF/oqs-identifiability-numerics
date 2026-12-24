"""Fits with gamma >= 0 to simulated shot noise for the two qubit models of Example 7: gamma = 0 and pure sigma_x noise. gamma = L L^+
keeps every iterate physical. Where only positivity ensures identifiability the minimizer need not be unique, so each data set is fitted from
several random physical starting points and the error of every fit that reaches the minimum counts. Prints the root-mean-square error of
(theta, gamma) and its slope per decade of S: -1/2 for gamma = 0, -1/4 for sigma_x noise."""
import sys, numpy as np, qubit_model as Q
from scipy.optimize import least_squares
m = Q.m; REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40; STARTS = 4
th0 = np.array([0, 0, 1 / 2 ** .5]); tri = np.tril_indices(3); off = [1, 3, 4]
BT = np.array([m.HB[i] for i in range(9)])


def unpack(z):
    L = np.zeros((3, 3), complex); L[tri] = z[3:9]; L[tri[0][off], tri[1][off]] += 1j * z[9:12]
    return z[:3], L, z[12:15]


def fit(Y, sg, z0):
    def f(z):
        th, L, b = unpack(z); xs, _ = Q.model(m.coords(th, L @ L.conj().T), b); return ((xs - Y) / sg).ravel()
    def jac(z):
        th, L, b = unpack(z); _, J = Q.model(m.coords(th, L @ L.conj().T), b); Jp = np.zeros((12, 12)); Jp[:3, :3] = np.eye(3)      # d(theta, gamma)/dz
        for i in range(9):
            E = np.zeros((3, 3), complex); E[tri[0][i % 6 if i < 6 else off[i - 6]], tri[1][i % 6 if i < 6 else off[i - 6]]] = 1 if i < 6 else 1j
            G = E @ L.conj().T; G = G + G.conj().T; Jp[3:, 3 + i] = np.einsum('kab,ba->k', BT.conj().transpose(0, 2, 1), G.T.conj().T).real
        return np.concatenate([J[:, :, :12] @ Jp, J[:, :, 12:]], -1).reshape(-1, 15) / np.repeat(sg.ravel()[:, None], 15, 1)
    return least_squares(f, z0, jac=jac, method="trf", x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=150)


if __name__ == "__main__":
    for name, g in (("gamma = 0", 0.0), ("gamma = 0.1 e_x e_x^T", 0.1)):
        ga = np.diag([g, 0, 0]).astype(complex); p0 = m.coords(th0, ga); x0, _ = Q.model(p0, Q.b[:3]); out = []; shots = 10.0 ** np.arange(4, 9)
        for S in shots:
            sg = Q.sigma(x0, S); e2 = []
            for r in range(REPS):
                rng = np.random.default_rng([91, r, int(np.log10(S)), int(g > 0)]); Y = x0 + sg * rng.normal(size=x0.shape); fits = []
                for s in range(STARTS):
                    z0 = np.concatenate([th0 + .3 * S ** -.25 * rng.normal(size=3), np.zeros(9), Y[0]]); z0[3] = g ** .5; z0[3:12] += .5 * S ** -.25 * rng.normal(size=9)
                    q = fit(Y, sg, z0); fits.append((2 * q.cost, q.x))
                best = min(c for c, _ in fits)
                for c, z in fits:
                    if c < best + 1e-3: th, L, _ = unpack(z); e2.append(np.linalg.norm(m.coords(th, L @ L.conj().T) - p0) ** 2 / sum(cc < best + 1e-3 for cc, _ in fits))
            out.append(np.sqrt(np.sum(e2) / REPS)); print(f"{name}: S = {S:.0e}, error {out[-1]:.2e}", flush=True)
        print("   slope per decade:", np.log10(np.array(out[1:]) / out[:-1]).round(2))
