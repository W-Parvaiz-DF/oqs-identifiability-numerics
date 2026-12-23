"""Ranks of the reachability matrices of the two-qubit example in exact (rational) arithmetic, for the 36 products of Pauli
eigenstates, without control, with one drive and with both; compared with the floating-point ranks of gksl.reach_space."""
import sys, pathlib, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
import numpy as np
from fractions import Fraction
import ml
from gksl import reach_space


def rational(M):
    """All matrix entries of the example are rational with small denominators (checked below)."""
    return [[Fraction(float(x)).limit_denominator(10000) for x in row] for row in np.atleast_2d(M)]


def matvec(M, v):
    return [sum(a * b for a, b in zip(row, v) if a and b) for row in M]


def exact_reach(mats, b):
    """Echelon basis [(pivot, row)] of the smallest subspace that contains b and is invariant under mats."""
    basis, todo = [], [b]
    while todo:
        v = list(todo.pop())
        for p, row in basis:
            if v[p]:
                c = v[p]; v = [x - c * y for x, y in zip(v, row)]
        p = next((i for i, x in enumerate(v) if x), None)
        if p is None: continue
        v = [x / v[p] for x in v]
        basis.append((p, v)); todo += [matvec(M, v) for M in mats]
    return basis


if __name__ == "__main__":
    err = max(np.abs(np.array([[float(x) for x in r] for r in rational(M)]) - M).max() for M in [ml.A0] + ml.DRIVE[1:])
    print(f"largest difference between the rational and the floating-point matrices: {err:.1e}")
    k0, k1, r = ml.k0, ml.k1, 1 / np.sqrt(2)
    one = {"0": k0, "1": k1, "+": (k0 + k1) * r, "-": (k0 - k1) * r, "+i": (k0 + 1j * k1) * r, "-i": (k0 - 1j * k1) * r}
    settings = {"no control": [], "drive 1": ml.DRIVE[1:2], "drive 2": ml.DRIVE[2:3], "both drives": ml.DRIVE[1:]}
    found, wrong = {}, 0
    for a, b in itertools.product(one, one):
        x = ml.state(np.kron(one[a], one[b]))
        for name, D in settings.items():
            rank = len(exact_reach([rational(M) for M in [ml.A0] + D], rational(x)[0]))
            found.setdefault((name, rank), []).append(f"|{a},{b}>")
            wrong += reach_space(ml.A0, D, x).shape[1] != rank
    for (name, rank), states in found.items(): print(f"{name}: rank {rank} for {len(states)} states", "" if len(states) == 36 else " ".join(states))
    print("floating-point ranks that differ from the exact ones:", wrong, "of", len(settings) * 36)
