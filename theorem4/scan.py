"""Theorem 4 for the undriven two-qubit model from the 36 products of Pauli eigenstates."""
import numpy as np, warnings, sys, pathlib, itertools
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
from gksl import Model
from theorem4 import physical_test
import two_qubit_sampling as tqs
m = Model(tqs.F)
th = np.array([np.trace(f @ tqs.H0).real for f in tqs.F])
ga = np.zeros((15, 15), complex)
for rate, J in tqs.JUMPS:
    c = np.array([np.trace(f @ J) for f in tqs.F]); ga += rate * np.outer(c, c.conj())
p = m.coords(th, ga)
k0, k1 = np.array([1, 0], complex), np.array([0, 1], complex)
one = {"0": k0, "1": k1, "+": (k0 + k1) / np.sqrt(2), "-": (k0 - k1) / np.sqrt(2), "+i": (k0 + 1j * k1) / np.sqrt(2), "-i": (k0 - 1j * k1) / np.sqrt(2)}
rows = []
for a, bname in itertools.product(one, one):
    psi = np.kron(one[a], one[bname])
    r = physical_test(m, p, [], m.state(np.outer(psi, psi.conj())))
    rows.append((f"|{a},{bname}>", r['rank'], r['hermitian'], r['physical'], r['face'], r['sdp']))
for row in rows: print(row)
print("rescued (rank<16 but physical):", [r[0] for r in rows if r[1] < 16 and r[3]])
