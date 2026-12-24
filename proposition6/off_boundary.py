"""Example 7 with gamma moved off the boundary of the cone: gamma = a e_x e_x^T + eta 1. The model is then not identifiable, but the
physical parameters that give the same samples stay within sqrt(5 a eta) of the true ones to leading order (Proposition 6 with
eps = O(eta)). For a fixed direction a semidefinite program; the direction is optimized by alternating maximization."""
import numpy as np, cvxpy as cp, warnings, qubit_model as Q
warnings.filterwarnings("ignore")
m, n, a = Q.m, 3, 0.1
real = lambda A: np.block([[A.real, -A.imag], [A.imag, A.real]]); HR = [real(B) for B in m.HB]
for eta in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    ga = np.diag([a, 0, 0]).astype(complex) + eta * np.eye(3); p = m.coords(np.array([0, 0, 1 / 2 ** .5]), ga); s = eta ** .5
    D = Q.null_space(np.stack([B @ Q.reach_space(m.Atilde(p), [], Q.b) for B in m.basis], -1).reshape(-1, m.dim))
    y, c = cp.Variable(D.shape[1]), cp.Parameter(D.shape[1]); d = s * (D @ y); t = np.diag(1 / np.array([1, s, s] * 2))      # all blocks of order one
    G = t @ (real(ga) + sum(d[n + i] * HR[i] for i in range(9))) @ t; pr = cp.Problem(cp.Maximize(c @ y), [(G + G.T) / 2 >> 0]); best = 0; rng = np.random.default_rng(0)
    for _ in range(12):
        w, last = rng.normal(size=D.shape[1]), 0
        for _ in range(40):
            c.value = w / np.linalg.norm(w)
            try: pr.solve(solver=cp.CLARABEL)
            except cp.error.SolverError: pr.solve(solver=cp.SCS, eps=1e-7, max_iters=50000)
            if y.value is None: break
            w = y.value; r = np.linalg.norm(w)
            if r - last < 1e-6 * r: break
            last = r
        best = max(best, last)
    print(f"eta = {eta:.0e}: largest distance {best * s:.3e}, sqrt(5 a eta) = {(5 * a * eta) ** .5:.3e}", flush=True)
