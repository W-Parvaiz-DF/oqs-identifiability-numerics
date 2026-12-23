"""Theorem 4 for undriven |00> and |0+> in exact (rational) arithmetic: dim V, dim D, condition (i), and D restricted to the known
support of gamma. Takes about 3 minutes."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
import numpy as np, ml
from fractions import Fraction as Fr
from exact_ranks import rational as q, matvec as mv, exact_reach
n = 15; F = ml.tqs.F
def fr(x): return Fr(float(x)).limit_denominator(10000)
# rational real basis of Herm(15): E_jj, E_jk+E_kj, i(E_kj - E_jk)-type
HB = []
for j in range(n):
    E = np.zeros((n, n), complex); E[j, j] = 1; HB.append(E)
for j in range(n):
    for k in range(j + 1, n):
        E = np.zeros((n, n), complex); E[j, k] = E[k, j] = 1; HB.append(E)
        E = np.zeros((n, n), complex); E[j, k] = -1j; E[k, j] = 1j; HB.append(E)
basis = []
for i in range(n):
    t = np.zeros(n); t[i] = 1; basis.append(ml.MOD._aug(t, np.zeros((n, n), complex)))
for G in HB: basis.append(ml.MOD._aug(np.zeros(n), G))
Bq = [q(B[:n]) for B in basis]
err = max(np.abs(np.array([[float(x) for x in r] for r in b]) - B[:n]).max() for b, B in zip(Bq, basis)); print("rationalisation error", err)
def nullspace_dim_and_rows(rows, ncol):
    """echelon form; returns rank and the reduced rows"""
    ech = []
    for v in rows:
        v = list(v)
        for p, r in ech:
            if v[p]:
                c = v[p]; v = [x - c * y if y else x for x, y in zip(v, r)]
        p = next((i for i, x in enumerate(v) if x), None)
        if p is not None: ech.append((p, [x / v[p] if x else x for x in v]))
    return len(ech), ech
A = q(ml.A0); ga = ml.ga_true
gr = [[(fr(ga[i, j].real), fr(ga[i, j].imag)) for j in range(n)] for i in range(n)]
blk = [(0, 1, 2), (3, 7, 11)]; L = set(sum(blk, ())) ; out = [j for j in range(n) if j not in L]
assert np.abs(ga[out]).max() < 1e-15 and np.linalg.matrix_rank(ga) == 6      # ker gamma = span(e_j, j outside the two blocks)
k0 = ml.k0; kp = (ml.k0 + ml.k1) / np.sqrt(2)
for nm, psi in [("|00>", np.kron(k0, k0)), ("|0+>", np.kron(k0, kp))]:
    V = [v for _, v in exact_reach([A], q(ml.state(psi)[None])[0])]
    rows = []
    for v in V:
        cols = [mv(B, v) for B in Bq]
        rows += [[cols[d][i] for d in range(240)] for i in range(n)]
    rk, ech = nullspace_dim_and_rows(rows, 240)
    # condition (i): additionally d_gamma e_j = 0 for j in ker gamma  -> coordinates touching rows 'out' vanish
    touch = [n + i for i, G in enumerate(HB) if np.any(np.abs(G[:, out]) > 0)]
    offsup = [n + i for i, G in enumerate(HB) if not any(np.all(np.abs(np.delete(G, b, 0)) == 0) for b in blk)]
    def add(idx): 
        e = [r for _, r in ech]
        for t in idx: u = [Fr(0)] * 240; u[t] = Fr(1); e.append(u)
        return nullspace_dim_and_rows(e, 240)[0]
    print(nm, "dim V", len(V), "dim D", 240 - rk, "| (i): dim{d in D, d_gamma U0 = 0} =", 240 - add(touch), "| D cap local blocks:", 240 - add(offsup), flush=True)
