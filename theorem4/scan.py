"""Conditions (i) and (ii) of Theorem 4 for the undriven two-qubit example from all 36 products of single-qubit states, decided step by
step (decide.py) instead of comparing a solver value with zero. Takes a few minutes."""
import sys, pathlib, itertools
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).resolve().parent)]
import numpy as np, ml
from gksl import reach_space, null_space
from decide import decide
M = ml.MOD; r = 2 ** -0.5
KET = {"0": (1, 0), "1": (0, 1), "+": (r, r), "-": (r, -r), "+i": (r, 1j * r), "-i": (r, -1j * r)}
if __name__ == "__main__":
    for a, b in itertools.product(KET, KET):
        psi = np.kron(KET[a], KET[b]); V = reach_space(ml.A0, [], ml.state(psi)); rank = V.shape[1]
        if rank == 16: print(f"|{a},{b}>: rank 16, identifiable", flush=True); continue
        D = null_space(np.stack([B @ V for B in M.basis], -1).reshape(-1, M.dim))
        ok, steps, margin = decide(ml.ga_true, [M.unpack(D[:, i]) for i in range(D.shape[1])])
        print(f"|{a},{b}>: rank {rank}, dim D {D.shape[1]}, {'identifiable' if ok else 'not identifiable'}, {steps} reductions, smallest margin {margin:.1e}", flush=True)
