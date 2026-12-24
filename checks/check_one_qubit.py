"""Checks the proof that one qubit never needs two reductions (k <= 1). The states of a trajectory span {(x, 1): x in an affine set of Bloch
vectors}; up to a rotation this is a plane or a line at distance s < 1 from the centre. A second reduction needs gamma of rank 1 and a
unit vector u with u^+ d u = 0 for all d in D whose D_1 = {d in D: d u = 0} is not {0}.
Plane: every such u has D_1 = {0}. Line, s > 0: D_1 has dimension 2, and w^+ d w = 0 on D_1 for exactly two directions w orthogonal to u, i.e.
for gamma ~ v v^+ with v = (sqrt(1-s^2), 0, s) or v = (1, i s, 0). Neither keeps the line invariant for any Hamiltonian. (A line through the
centre or a single point: a rotation about it leaves the data unchanged, so (i) fails.)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import least_squares
from gksl import Model, null_space
P = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]
m = Model([p / np.sqrt(2) for p in P]); r2 = np.sqrt(2)


def directions(V):
    D = null_space(np.stack([B @ V for B in m.basis], -1).reshape(-1, m.dim)); return D, [m.unpack(D[:, i])[1] for i in range(D.shape[1])]


def zeros(G, Q, tries=40):
    """Unit vectors w = Q c with w^+ g w = 0 for all g in G, up to a phase."""
    k, out = Q.shape[1], []
    for r in range(tries):
        w = lambda x: Q @ (x[:k] + 1j * x[k:]); q = least_squares(lambda x: np.r_[[(w(x).conj() @ g @ w(x)).real for g in G], np.linalg.norm(w(x)) - 1], np.random.default_rng(r).normal(size=2 * k), xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if q.cost < 1e-20 and not any(abs(abs(np.vdot(w(q.x), o)) - 1) < 1e-6 for o in out): out.append(w(q.x))
    return out


def kernel_dim(G, u): M = np.stack([np.r_[(g @ u).real, (g @ u).imag] for g in G], 1); return len(G) - np.linalg.matrix_rank(M, tol=1e-6), M


for s in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95):
    top = np.array([0, 0, s / r2, 1.0]); c = np.sqrt(1 - s * s)
    _, G = directions(np.stack([[1, 0, 0, 0], [0, 1, 0, 0], top], 1)); us = zeros(G, np.eye(3))
    print(f"s = {s}: plane, dim D = {len(G)}, dim D_1 = {sorted({int(kernel_dim(G, u)[0]) for u in us})}", end=" | ")
    V = np.stack([[1, 0, 0, 0], top], 1); D, G = directions(V); worst, dims = np.inf, set()
    for u in zeros(G, np.eye(3)):
        assert min(abs(abs(np.vdot(u, np.array([-s, 1j, e * c]) / r2)) - 1) for e in (1, -1)) < 1e-6
        d1, M = kernel_dim(G, u); dims.add(int(d1)); G1 = [sum(a * g for a, g in zip(q, G)) for q in null_space(M).T]; Q = np.linalg.svd(u.conj()[None])[2][1:].conj().T
        ws = zeros(G1, Q); assert len(ws) == 2
        for w in ws:
            v = np.cross(u.conj(), w.conj()); v /= np.linalg.norm(v); known = [np.array([e * c, 0, s]) for e in (1, -1)] + [np.array([1, 1j * s, 0]) / np.sqrt(1 + s * s)]
            assert min(abs(abs(np.vdot(v, k)) - 1) for k in known) < 1e-5
            A = m.Atilde(m.coords(np.zeros(3), np.outer(v, v.conj()))); pr = np.eye(4) - V @ np.linalg.pinv(V)      # best Hamiltonian for an invariant line
            X = np.stack([(pr @ B @ V).ravel() for B in m.basis[:3]], 1); y = -(pr @ A @ V).ravel(); worst = min(worst, np.linalg.norm(X @ np.linalg.lstsq(X, y, rcond=None)[0] - y))
    print(f"line, dim D = {len(G)}, dim D_1 = {sorted(dims)}, distance from an invariant line at least {worst:.3f}")
