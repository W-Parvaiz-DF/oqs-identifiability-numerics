"""Undriven |0+>: an explicit second physical parameter set (gamma' >= 0) with the same trajectory, found by the
semidefinite program of Theorem 4."""
import numpy as np, cvxpy as cp, warnings, sys, pathlib
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
from gksl import Model, reach_space, null_space
from scipy.linalg import expm
import two_qubit_sampling as tqs
m = Model(tqs.F)
th = np.array([np.trace(f @ tqs.H0).real for f in tqs.F])
ga = np.zeros((15, 15), complex)
for rate, J in tqs.JUMPS:
    c = np.array([np.trace(f @ J) for f in tqs.F]); ga += rate * np.outer(c, c.conj())
p = m.coords(th, ga)
k0, k1 = np.array([1, 0]), np.array([0, 1]); kp = (k0 + k1) / np.sqrt(2)
psi = np.kron(k0, kp); b = m.state(np.outer(psi, psi.conj()))
At = m.Atilde(p); QV = reach_space(At, [], b)
NL = null_space(np.stack([Bi @ QV for Bi in m.basis], -1).reshape(-1, m.dim))
G = [sum(c * B for c, B in zip(NL[15:, i], m.HB)) for i in range(NL.shape[1])]
w, U = np.linalg.eigh(ga); U0 = U[:, np.abs(w) < 1e-9]
z = cp.Variable(NL.shape[1])
DR = sum(z[i] * G[i].real for i in range(len(G))); DI = sum(z[i] * G[i].imag for i in range(len(G)))
big = cp.bmat([[ga.real + DR, -(ga.imag + DI)], [ga.imag + DI, ga.real + DR]])
obj = sum(z[i] * np.trace(U0.conj().T @ G[i] @ U0).real for i in range(len(G)))
cp.Problem(cp.Maximize(obj), [(big + big.T) / 2 >> 0, cp.norm(z) <= 1]).solve(solver=cp.SCS, eps=1e-10, max_iters=400000)
d = NL @ z.value
for t in [1.0, 0.5]:
    pp = p + t * d
    th2, ga2 = m.unpack(pp)
    ev = np.linalg.eigvalsh(ga2)
    At2 = m.Atilde(pp)
    # trajectories from b
    X1 = [b]; X2 = [b]
    P1 = expm(At * 0.5); P2 = expm(At2 * 0.5)
    for k in range(200): X1.append(P1 @ X1[-1]); X2.append(P2 @ X2[-1])
    diff = np.abs(np.array(X1) - np.array(X2)).max()
    print(f"t={t}: min eig gamma' {ev.min():.2e}, |p'-p| {np.linalg.norm(t*d):.3f}, |gamma'-gamma|_F {np.linalg.norm(ga2-ga):.3f}, max traj diff {diff:.2e}, max|Im lam|dt {np.abs(np.linalg.eigvals(At2).imag).max()*0.5:.3f}")
