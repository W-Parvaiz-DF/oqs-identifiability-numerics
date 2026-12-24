"""Decides conditions (i) and (ii) of Theorem 4 without comparing a solver value with zero. If positivity restores identifiability, the
semidefinite program (ii) has no strictly feasible point, so a small positive value can be solver noise. Instead, the cone is reduced
step by step. With U an orthonormal basis of the current kernel and D the remaining directions, exactly one of two things holds:
  (a) some d in D has U^+ d_gamma U > 0: then gamma + t d_gamma >= 0 for small t > 0, and the model is not identifiable;
  (b) some Z >= 0, Z != 0, has Tr(Z U^+ d_gamma U) = 0 for all d in D: then every d with gamma + d_gamma >= 0 has d_gamma U Z = 0,
      and D and U are reduced accordingly.
The model is identifiable if and only if D shrinks to {0}. Every step is checked: (a) by the eigenvalues of gamma + t d_gamma, (b) by
the residuals of the linear equations."""
import numpy as np, cvxpy as cp, warnings
warnings.filterwarnings("ignore")
real = lambda A: np.block([[A.real, -A.imag], [A.imag, A.real]])


def herm(k):
    B = []
    for i in range(k):
        for j in range(i, k):
            for c in ((1,) if i == j else (1 / 2 ** .5, 1j / 2 ** .5)): M = np.zeros((k, k), complex); M[i, j] += c; M[j, i] = np.conj(M[i, j]); B.append(M)
    return B


def null(A, tol=1e-8):
    if A.size == 0: return np.eye(A.shape[1])
    _, s, Vt = np.linalg.svd(A); return Vt[(s > tol * max(1, s[0] if s.size else 1)).sum():].T


def _solve(pr):
    try: pr.solve(solver=cp.CLARABEL)
    except cp.error.SolverError: pr.solve(solver=cp.SCS, eps=1e-9, max_iters=100000)


def decide(ga, dirs):
    """ga: Kossakowski matrix; dirs: list of (d_theta, d_gamma) spanning D. Returns (identifiable, number of steps, smallest margin)."""
    ev, V = np.linalg.eigh(ga); U = V[:, ev < 1e-9 * max(1, ev[-1])]; D = list(dirs); steps, margin = 0, np.inf
    while True:
        if not D: return True, steps, margin
        k = U.shape[1]
        if k == 0: return False, steps, margin                                    # directions that act on the range only
        K = [U.conj().T @ g @ U for _, g in D]; Bk = herm(k)
        C = np.array([[np.trace(B @ x).real for B in Bk] for x in K])
        t, y = cp.Variable(), cp.Variable(len(D))                                 # (a)
        X = sum(y[i] * real(x) for i, x in enumerate(K)); _solve(p := cp.Problem(cp.Maximize(t), [(X + X.T) / 2 - t * np.eye(2 * k) >> 0, cp.norm(y) <= 1]))
        if t.value > 1e-5:
            d = sum(c * g for c, (_, g) in zip(y.value, D)); eps = next(e for e in 10.0 ** -np.arange(0, 12) if np.linalg.eigvalsh(ga + e * d)[0] > -1e-15)
            return False, steps, min(margin, t.value)
        N = null(C); z = cp.Variable(N.shape[1]); w = cp.Variable(k * k)              # (b), with Z of maximal rank: the largest W <= 1 with Z >= W >= 0
        M = sum((N @ z)[i] * real(B) for i, B in enumerate(Bk)); W = sum(w[i] * real(B) for i, B in enumerate(Bk)); sym = lambda X: (X + X.T) / 2
        _solve(cp.Problem(cp.Maximize(cp.trace(W)), [sym(W) >> 0, sym(np.eye(2 * k) - W) >> 0, sym(M - W) >> 0, cp.norm(z) <= 1e3]))
        Z = sum(c * B for c, B in zip(N @ z.value, Bk)); e, W = np.linalg.eigh(Z); pos = e > 0.5
        assert pos.any() and abs(C @ np.array([np.trace(B @ Z).real for B in Bk])).max() < 1e-6 * np.linalg.norm(Z) and np.abs(e[~pos]).max(initial=0) < 1e-2, e
        margin = min(margin, e[pos].min()); G = U @ W[:, pos]                      # d_gamma G = 0 from now on
        A = np.stack([np.concatenate([(g @ G).real.ravel(), (g @ G).imag.ravel()]) for _, g in D], 1); Q = null(A, 1e-6)
        D = [(sum(q * a for q, (a, _) in zip(c, D)), sum(q * g for q, (_, g) in zip(c, D))) for c in Q.T]; U = U @ W[:, ~pos]; steps += 1
