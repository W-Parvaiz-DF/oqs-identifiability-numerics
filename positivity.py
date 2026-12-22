"""Positivity step: the reconstruction of Theorem 1 restricted to gamma >= 0, in the norm of Theorem 1,
min ||(A, beta)(theta, gamma) - (A-hat, beta-hat)||_L^2  s.t.  gamma >= 0.
Solved directly with cvxpy, and with pysparsepmi (certified lower bound) for verification."""
import numpy as np, cvxpy as cp
import ml

n, N = ml.n, ml.N
W = np.concatenate([np.ones(n * n), np.sqrt(N) * np.ones(n)])          # ||(A, beta)||_L weights
BW = W[:, None] * ml.Bmap                                              # p -> weighted (A, beta)
HBr = np.array([B.real for B in ml.MOD.HB]); HBi = np.array([B.imag for B in ml.MOD.HB])


def project_cvxpy(qhat):
    p = cp.Variable(ml.NA)
    g = p[n:]
    GR = cp.reshape(HBr.reshape(len(HBr), -1).T @ g, (n, n), order='C')
    GI = cp.reshape(HBi.reshape(len(HBi), -1).T @ g, (n, n), order='C')
    big = cp.bmat([[GR, -GI], [GI, GR]])
    obj = cp.sum_squares(BW @ p - W * qhat[:ml.NA])
    prob = cp.Problem(cp.Minimize(obj), [(big + big.T) / 2 >> 0])
    prob.solve(solver=cp.CLARABEL)
    return p.value, prob.value


def project_pspmi(qhat, **opts):
    import pysparsepmi as psp
    v = psp.polyvar(ml.NA)
    zero = psp.Polynomial.zero(ml.NA)
    resid = zero
    target = W * qhat[:ml.NA]
    for r in range(ml.NA):
        row = BW[r]; nz = np.flatnonzero(np.abs(row) > 1e-14)
        e = zero + (-target[r])
        for i in nz: e = e + v[i] * float(row[i])
        resid = resid + e * e
    Gm = [[zero for _ in range(2 * n)] for _ in range(2 * n)]
    for k in range(len(HBr)):
        R, I = HBr[k], HBi[k]
        for a in range(n):
            for b in range(n):
                if R[a, b]:
                    Gm[a][b] = Gm[a][b] + v[n + k] * float(R[a, b]); Gm[a + n][b + n] = Gm[a + n][b + n] + v[n + k] * float(R[a, b])
                if I[a, b]:
                    Gm[a + n][b] = Gm[a + n][b] + v[n + k] * float(I[a, b]); Gm[a][b + n] = Gm[a][b + n] + v[n + k] * float(-I[a, b])
    K = psp.PolyMatrix(Gm, nvars=ml.NA)
    return psp.pmi_optimize([[resid]], ineqs=[K], order=1, **opts)


# ---------------------------------------------------------------- restriction to the known support of gamma (local dissipation)
def _support():
    """Indices of single-qubit basis elements sigma_a x 1 and 1 x sigma_b in the basis F of two_qubit_sampling."""
    P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    blocks = [[], []]
    for j, Fj in enumerate(ml.tqs.F):
        for a in range(1, 4):
            if np.allclose(Fj, np.kron(P[a], P[0]) / 2): blocks[0].append(j)
            if np.allclose(Fj, np.kron(P[0], P[a]) / 2): blocks[1].append(j)
    return blocks


BLOCKS = _support()
_HB = ml.MOD.HB
_keep = [i for i, B in enumerate(_HB) if any(np.all(np.abs(B[np.ix_([r for r in range(n) if r not in blk], range(n))]) < 1e-15) and np.all(np.abs(B[np.ix_(range(n), [r for r in range(n) if r not in blk])]) < 1e-15) for blk in BLOCKS)]
R = np.zeros((ml.NA, n + len(_keep)))
R[:n, :n] = np.eye(n)
for c, i in enumerate(_keep): R[n + i, n + c] = 1
NR = R.shape[1]


def _block_mats(pr, lib):
    """Real embeddings of the two 3x3 Hermitian blocks of gamma (lib: cvxpy or numpy expressions)."""
    out = []
    for blk in BLOCKS:
        idx = [c for c, i in enumerate(_keep) if np.any(np.abs(_HB[i][np.ix_(blk, blk)]) > 0)]
        out.append((blk, idx))
    return out


def project_support_cvxpy(qhat):
    pr = cp.Variable(NR)
    cons = []
    for blk in BLOCKS:
        GR = 0; GI = 0
        for c, i in enumerate(_keep):
            Bsub = _HB[i][np.ix_(blk, blk)]
            if np.any(np.abs(Bsub) > 0):
                GR = GR + pr[n + c] * Bsub.real; GI = GI + pr[n + c] * Bsub.imag
        big = cp.bmat([[GR, -GI], [GI, GR]]); cons.append((big + big.T) / 2 >> 0)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(BW @ R @ pr - W * qhat[:ml.NA])), cons)
    prob.solve(solver=cp.CLARABEL)
    return R @ pr.value, prob.value


def project_support_pspmi(qhat, **opts):
    import pysparsepmi as psp
    v = psp.polyvar(NR); zero = psp.Polynomial.zero(NR)
    M = BW @ R; target = W * qhat[:ml.NA]
    resid = zero
    for r in range(ml.NA):
        nz = np.flatnonzero(np.abs(M[r]) > 1e-14)
        e = zero + (-target[r])
        for i in nz: e = e + v[i] * float(M[r, i])
        resid = resid + e * e
    ineqs = []
    for blk in BLOCKS:
        k = len(blk); G = [[zero for _ in range(2 * k)] for _ in range(2 * k)]
        for c, i in enumerate(_keep):
            Bsub = _HB[i][np.ix_(blk, blk)]
            for a in range(k):
                for b in range(k):
                    re, im = Bsub[a, b].real, Bsub[a, b].imag
                    if re: G[a][b] = G[a][b] + v[n + c] * float(re); G[a + k][b + k] = G[a + k][b + k] + v[n + c] * float(re)
                    if im: G[a + k][b] = G[a + k][b] + v[n + c] * float(im); G[a][b + k] = G[a][b + k] + v[n + c] * float(-im)
        ineqs.append(psp.PolyMatrix(G, nvars=NR))
    return psp.pmi_optimize([[resid]], ineqs=ineqs, order=1, **opts)
