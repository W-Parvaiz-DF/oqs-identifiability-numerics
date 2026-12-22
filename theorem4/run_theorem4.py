"""Theorem 4 on the qubit example and on the two-qubit model, for several initial states with and without drives."""
import numpy as np, warnings, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
warnings.filterwarnings("ignore")
from gksl import Model
from theorem4 import physical_test
# ---------- qubit sanity check
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
Fq = [X / np.sqrt(2), Y / np.sqrt(2), Z / np.sqrt(2)]
mq = Model(Fq)
w = 1.0
p = mq.coords(np.array([0, 0, w / 2 * np.sqrt(2)]), np.zeros((3, 3)))
plus = np.array([1, 1]) / np.sqrt(2)
print("qubit, H=w sz/2, gamma=0, |+>:", physical_test(mq, p, [], mq.state(np.outer(plus, plus))))
# ---------- two-qubit model of Sec. 5
import two_qubit_sampling as tqs
m = Model(tqs.F)
th = np.array([np.trace(f @ tqs.H0).real for f in tqs.F])
ga = np.zeros((15, 15), complex)
for rate, J in tqs.JUMPS:
    c = np.array([np.trace(f @ J) for f in tqs.F])      # J = sum c_j F_j (traceless)
    ga += rate * np.outer(c, c.conj())
p = m.coords(th, ga)
print("check Atilde vs tqs.A0:", np.abs(m.Atilde(p) - tqs.A0).max(), " rank gamma:", np.linalg.matrix_rank(ga, 1e-9))
k0, k1 = np.array([1, 0]), np.array([0, 1]); kp = (k0 + k1) / np.sqrt(2); ki = (k0 + 1j * k1) / np.sqrt(2)
def ket(*v): 
    s = v[0]
    for x in v[1:]: s = np.kron(s, x)
    return s
states = {"|00>": ket(k0, k0), "|01>": ket(k0, k1), "|0+>": ket(k0, kp), "|+0>": ket(kp, k0), "|++>": ket(kp, kp),
          "|+i+>": ket(ki, kp), "Bell Phi+": (ket(k0, k0) + ket(k1, k1)) / np.sqrt(2), "Bell Psi+": (ket(k0, k1) + ket(k1, k0)) / np.sqrt(2)}
Nx = [m.N_control(h) for h in tqs.H_DRIVE]
Nz = [m.N_control(np.kron(Z, I2)), m.N_control(np.kron(I2, Z))]
for name, psi in states.items():
    b = m.state(np.outer(psi, psi.conj()))
    print(f"{name:10s} undriven:", physical_test(m, p, [], b), "| z-drives:", physical_test(m, p, Nz, b) if name in ("|00>", "|01>") else "")
print("|00> x-drive 1:", physical_test(m, p, Nx[:1], m.state(np.outer(states['|00>'], states['|00>']))))
