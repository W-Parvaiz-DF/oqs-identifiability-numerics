"""Test of Theorem 4 (short version; Sec. IV of the extended version): (theta, gamma) is identifiable over gamma' >= 0
if and only if the spectrahedron {p + d : d in L, gamma + d_gamma >= 0} is the single point p, with L the directions that
the data do not distinguish. (i) rank test on the kernel of gamma, (ii) semidefinite program. If positivity restores identifiability, (ii) has no
strictly feasible point and solvers can return a small positive value, so the decision itself is made by decide.py."""
import sys, pathlib
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).resolve().parent)]      # shared modules
import numpy as np, cvxpy as cp
from gksl import Model, reach_space, null_space
from decide import decide


def physical_test(model, p, Ns, b, verbose=False):
    n = model.n
    At = model.Atilde(p)
    QV = reach_space(At, Ns, b)
    r = QV.shape[1]
    # L = {d : Atilde(d) QV = 0}
    Mlin = np.stack([Bi @ QV for Bi in model.basis], axis=-1).reshape(-1, model.dim)
    NL = null_space(Mlin)
    dimL = NL.shape[1]
    th, ga = model.unpack(p)
    w, U = np.linalg.eigh(ga)
    U0 = U[:, np.abs(w) < 1e-9 * max(1, np.abs(w).max())]
    k0 = U0.shape[1]
    if dimL == 0:
        return dict(rank=r, dimL=0, face=0, sdp=0.0, physical=True, hermitian=True)
    # gamma-parts of the basis of L, as Hermitian matrices
    G = [sum(c * B for c, B in zip(NL[n:, i], model.HB)) for i in range(dimL)]
    # (i) directions inside the face: d_gamma U0 = 0
    if k0 > 0:
        Mface = np.stack([np.concatenate([(Gi @ U0).real.ravel(), (Gi @ U0).imag.ravel()]) for Gi in G], axis=-1)
        face = null_space(Mface).shape[1]
    else:
        face = dimL
    if face > 0 or k0 == 0:
        return dict(rank=r, dimL=dimL, face=face, sdp=None, physical=False, hermitian=False)
    # (ii) SDP: max tr(U0^H d_gamma U0) s.t. d in L, gamma + d_gamma >= 0, ||z|| <= 1
    z = cp.Variable(dimL)
    Re = [G_.real for G_ in G]; Im = [G_.imag for G_ in G]
    DR = sum(z[i] * Re[i] for i in range(dimL)); DI = sum(z[i] * Im[i] for i in range(dimL))
    big = cp.bmat([[ga.real + DR, -(ga.imag + DI)], [ga.imag + DI, ga.real + DR]])
    obj = sum(z[i] * np.trace(U0.conj().T @ G[i] @ U0).real for i in range(dimL))
    prob = cp.Problem(cp.Maximize(obj), [(big + big.T) / 2 >> 0, cp.norm(z) <= 1])
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
    val = prob.value
    if verbose: print('  status', prob.status)
    ok, steps, _ = decide(ga, [model.unpack(NL[:, i]) for i in range(dimL)])      # the decision does not compare val with zero
    return dict(rank=r, dimL=dimL, face=0, sdp=val, physical=ok, steps=steps, hermitian=False)
