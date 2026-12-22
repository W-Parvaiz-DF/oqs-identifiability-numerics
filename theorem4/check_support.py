"""Dimension of the indistinguishable directions of Theorem 4 once the support of gamma (two local 3x3 blocks) is known."""
import numpy as np, warnings, sys, pathlib
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
from gksl import Model, reach_space, null_space
import two_qubit_sampling as tqs
m = Model(tqs.F)
th = np.array([np.trace(f @ tqs.H0).real for f in tqs.F])
ga = np.zeros((15, 15), complex)
for rate, J in tqs.JUMPS:
    c = np.array([np.trace(f @ J) for f in tqs.F]); ga += rate * np.outer(c, c.conj())
p = m.coords(th, ga)
k0, k1 = np.array([1, 0]), np.array([0, 1]); kp = (k0 + k1) / np.sqrt(2)
supp = np.abs(ga) > 1e-12
blocks = [(0, 1, 2), (3, 7, 11)]
print("support blocks of gamma:", blocks)
# coordinates of parameter space: theta (15) + real coords of Herm(15) in basis m.HB
# a direction d is in the support subspace if its gamma part vanishes outside the blocks
mask = np.zeros((15, 15), bool)
for b_ in blocks:
    mask[np.ix_(b_, b_)] = True
for name, psi in [("|0+>", np.kron(k0, kp)), ("|00>", np.kron(k0, k0))]:
    b = m.state(np.outer(psi, psi.conj()))
    At = m.Atilde(p); QV = reach_space(At, [], b)
    NL = null_space(np.stack([Bi @ QV for Bi in m.basis], -1).reshape(-1, m.dim))   # basis of D (columns)
    # constraints: gamma part of d outside the mask must vanish
    rows = []
    for i in range(NL.shape[1]):
        G = sum(c * B for c, B in zip(NL[15:, i], m.HB))
        rows.append(np.concatenate([G[~mask].real, G[~mask].imag]))
    C = np.array(rows).T            # (#outside entries*2, dimD)
    ker = null_space(C) if C.size else np.eye(NL.shape[1])
    print(name, "dim D =", NL.shape[1], " dim(D ∩ support) =", ker.shape[1])
    if ker.shape[1]:
        dd = NL @ ker
        ths = dd[:15]; print("  theta-parts norm:", np.round(np.linalg.norm(ths, axis=0), 3))
