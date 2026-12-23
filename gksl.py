"""Generic GKSL <-> coherence-vector machinery (orthonormal traceless Hermitian basis F)."""
import numpy as np


def herm_basis(n):
    """Orthonormal (Frobenius) real basis of Herm(n)."""
    B = []
    for j in range(n):
        E = np.zeros((n, n), complex); E[j, j] = 1; B.append(E)
    for j in range(n):
        for k in range(j + 1, n):
            E = np.zeros((n, n), complex); E[j, k] = E[k, j] = 1 / np.sqrt(2); B.append(E)
            E = np.zeros((n, n), complex); E[j, k] = -1j / np.sqrt(2); E[k, j] = 1j / np.sqrt(2); B.append(E)
    return B


class Model:
    def __init__(self, F):
        self.F = F; self.n = len(F); self.N = F[0].shape[0]
        self.HB = herm_basis(self.n)
        self.dim = self.n + self.n ** 2
        # Atilde for each basis parameter: theta_i then gamma basis elements
        self.basis = np.array([self._aug(*self._unit(i)) for i in range(self.dim)])   # (dim, n+1, n+1)

    def _unit(self, i):
        th = np.zeros(self.n); ga = np.zeros((self.n, self.n), complex)
        if i < self.n: th[i] = 1
        else: ga = self.HB[i - self.n]
        return th, ga

    def gen(self, th, ga, Hextra=None):
        F = self.F
        H = sum(t * f for t, f in zip(th, F))
        if Hextra is not None: H = H + Hextra
        K = sum(ga[j, k] * F[k] @ F[j] for j in range(self.n) for k in range(self.n) if ga[j, k] != 0) if np.any(ga) else 0 * H
        def L(r):
            out = -1j * (H @ r - r @ H) - 0.5 * (K @ r + r @ K)
            for j in range(self.n):
                for k in range(self.n):
                    if ga[j, k] != 0: out = out + ga[j, k] * F[j] @ r @ F[k]
            return out
        return L

    def _aug(self, th, ga, Hextra=None):
        L = self.gen(th, ga, Hextra); n, N, F = self.n, self.N, self.F
        At = np.zeros((n + 1, n + 1))
        for k in range(n):
            Lk = L(F[k]); At[:n, k] = [np.trace(F[j] @ Lk).real for j in range(n)]
        L0 = L(np.eye(N) / N); At[:n, n] = [np.trace(F[j] @ L0).real for j in range(n)]
        return At

    def coords(self, th, ga):
        """Parameter vector p = (theta, real coordinates of gamma)."""
        return np.concatenate([th, [np.trace(B.conj().T @ ga).real for B in self.HB]])

    def unpack(self, p):
        th = p[:self.n]; ga = sum(c * B for c, B in zip(p[self.n:], self.HB))
        return th, ga

    def Atilde(self, p):
        return np.tensordot(p, self.basis, axes=1)

    def N_control(self, Hk):
        """Augmented bilinear matrix of a known control Hamiltonian Hk."""
        z = np.zeros(self.n); zg = np.zeros((self.n, self.n), complex)
        return self._aug(z, zg, Hextra=Hk)

    def state(self, rho):
        return np.append([np.trace(f @ rho).real for f in self.F], 1.0)


def reach_space(A, Ns, b, tol=1e-6):
    """Orthonormal basis of the smallest subspace that contains b and is invariant under A and all Ns.
    A singular value counts as zero below tol. Each step divides rounding errors by the smallest singular value it keeps, so a
    very small tol lets rounding errors grow into false directions: on the two-qubit example, 1e-9 gives wrong ranks for some
    initial states, while 1e-7 to 1e-4 agree with exact arithmetic for all 36 in theorem4/exact_ranks.py."""
    mats = [A] + list(Ns)
    Q = b[:, None] / np.linalg.norm(b)
    while True:
        cand = np.hstack([Q] + [M @ Q for M in mats])
        U, s, _ = np.linalg.svd(cand, full_matrices=False)
        r = int(np.sum(s > tol * s[0]))
        Qn = U[:, :r]
        if r == Q.shape[1]: return Qn
        Q = Qn


def null_space(M, tol=1e-7):
    U, s, Vt = np.linalg.svd(M)
    r = int(np.sum(s > tol * (s[0] if s.size else 1)))
    return Vt[r:].T
