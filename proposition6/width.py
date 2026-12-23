"""The test after Proposition 6, which needs no rank decision, on the one-qubit example: the largest distance along D inside
W_S = {d : gamma + d_gamma >= 0, |J d| <= 1}, with J the Jacobian of the samples divided by the shot noise (initial state eliminated),
i.e. how far physical parameters within one standard deviation of the data can be from the true ones in the directions that only
positivity restricts. For a fixed direction this is a semidefinite program; the direction is optimized by alternating maximization
from 40 starting points. Distances fall as S^(-1/2) for gamma = 0 and as S^(-1/4) for pure sigma_x noise."""
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
import numpy as np, cvxpy as cp
import qubit_model as Q
warnings.filterwarnings("ignore")
m, n = Q.m, 3
HR = [np.block([[B.real, -B.imag], [B.imag, B.real]]) for B in m.HB]


def largest_distance(ga, S, rate, starts=40):
    """rate: expected exponent of S along D, used only to scale the variables."""
    p0 = m.coords(np.array([0, 0, Q.w / np.sqrt(2)]), ga)
    D = Q.null_space(np.stack([B @ Q.reach_space(m.Atilde(p0), [], Q.b) for B in m.basis], -1).reshape(-1, m.dim)); E = Q.null_space(D.T)
    xs, J = Q.model(p0, Q.b[:3]); J = (J / Q.sigma(xs, S)[:, :, None]).reshape(-1, m.dim + 3); Jp, Jb = J[:, :m.dim], J[:, m.dim:]
    Jp = Jp - Jb @ np.linalg.lstsq(Jb, Jp, rcond=None)[0]; assert np.abs(Jp @ D).max() < 1e-6 * np.abs(Jp).max()      # the data do not see D
    a, e = S ** rate, S ** -0.5; u, v, c = cp.Variable(D.shape[1]), cp.Variable(E.shape[1]), cp.Parameter(D.shape[1])
    d = a * (D @ u) + e * (E @ v); _, s, Vt = np.linalg.svd(Jp @ E, full_matrices=False)
    G = np.block([[ga.real, -ga.imag], [ga.imag, ga.real]]) + sum(d[n + i] * HR[i] for i in range(9))
    t = np.where(np.diag(ga).real > 0, 1.0, S ** 0.25); T = np.diag(np.concatenate([t, t])); G = T @ G @ T          # brings all blocks to order one
    prob = cp.Problem(cp.Maximize(c @ u), [(G + G.T) / 2 >> 0, cp.norm((np.diag(s) @ Vt * e) @ v) <= 1])
    best, rng = 0.0, np.random.default_rng(0)
    for _ in range(starts):
        w = rng.normal(size=D.shape[1]); w /= np.linalg.norm(w); last = 0.0
        for _ in range(50):
            c.value = w; prob.solve(solver=cp.CLARABEL); r = np.linalg.norm(u.value); w = u.value / r
            if r - last < 1e-7 * r: break
            last = r
        best = max(best, a * r)
    return best


if __name__ == "__main__":
    for name, g, rate in [("gamma = 0", 0.0, -0.5), ("gamma = 0.1 e_x e_x^T", 0.1, -0.25)]:
        ga = np.zeros((3, 3), complex); ga[0, 0] = g; shots = 10.0 ** np.arange(3, 10)
        w = np.array([largest_distance(ga, S, rate) for S in shots])
        print(name); [print(f"   S = {S:.0e}: {x:.3e}") for S, x in zip(shots, w)]; print("   slope per decade of S:", np.log10(w[1:] / w[:-1]).round(3))
