"""Checks of the remarks on Theorem 2 (Result 2 of the extended version), on the two-qubit example:
1. sigma_x and sigma_y controls on both qubits give a full-rank reachability matrix from |00> for every (theta, gamma);
2. with known controls the spectral bound is not needed: distinct eigenvalues of every one-step map, trivial commutant;
3. the bound on the error of the one-step map in terms of the errors of the samples;
4. with unknown controls, spanning states before driven intervals do not determine the undriven generator (one qubit)."""
import sys, pathlib
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).resolve().parents[1] / "theorem4")]
import numpy as np, ml
from scipy.linalg import expm
from gksl import Model, reach_space
from exact_ranks import rational, exact_reach
rng = np.random.default_rng(0); n = ml.n; X, Y, I = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.eye(2); Z = np.diag([1., -1]).astype(complex)
b = ml.state(np.kron(ml.k0, ml.k0))

N = [ml.MOD.N_control(np.kron(X, I)), ml.MOD.N_control(np.kron(Y, I)), ml.MOD.N_control(np.kron(I, X)), ml.MOD.N_control(np.kron(I, Y))]
print("1. exact rank from |00> with the controls alone (theta = 0, gamma = 0):", len(exact_reach([rational(M) for M in N], rational(b)[0])), "| with sigma_x only:", len(exact_reach([rational(N[0]), rational(N[2])], rational(b)[0])))
ranks = set()
for _ in range(200):
    L = rng.normal(size=(15, rng.integers(1, 4))) + 1j * rng.normal(size=(15, 1)); ranks.add(reach_space(ml.MOD.Atilde(ml.MOD.coords(rng.normal(size=15), L @ L.conj().T / 15)), N, b).shape[1])
print("   ranks for 200 random (theta, gamma):", ranks)

gaps = [np.abs(w[:, None] - w + 10 * np.eye(16)).min() for w in (np.linalg.eigvals(expm((ml.A0 + D) * ml.DT)) for D in ml.DRIVE)]
B = [ml.A0[:n, :n]] + [D[:n, :n] for D in ml.DRIVE[1:]]; s = np.linalg.svd(np.vstack([np.kron(np.eye(n), M) - np.kron(M.T, np.eye(n)) for M in B]), compute_uv=False)
print("2. smallest distance between eigenvalues of each one-step map:", np.round(gaps, 4), "| dimension of the commutant of {A, N_1, N_2}:", int((s < 1e-9).sum()))

W = np.diag([1.] * 15 + [.5]); Wi = np.linalg.inv(W); Phi = W @ expm(ml.A0 * ml.DT) @ Wi; ratio = 0
for _ in range(300):
    seq = ml.tqs.pulse_sequence(rng.integers(150, 801), [0, 1, 2], rng); x = ml.simulate(seq, b); y = ml.measure(x, 10 ** rng.uniform(5, 9), rng); i = np.flatnonzero(seq == 0)
    Xm, Em, Ep = W @ x[i].T, W @ (y - x)[i].T, W @ (y - x)[i + 1].T; smin = np.linalg.svd(Xm, compute_uv=False)[-1]
    if np.linalg.norm(Em, 2) >= smin: continue
    err = np.linalg.norm((Phi @ Xm + Ep) @ np.linalg.pinv(Xm + Em) - Phi); ratio = max(ratio, err * (smin - np.linalg.norm(Em, 2)) / (np.linalg.norm(Ep) + np.linalg.norm(Phi, 2) * np.linalg.norm(Em)))
print("3. largest error divided by its bound:", round(ratio, 3), "(at most 1)")

m = Model([X / 2 ** .5, Y / 2 ** .5, Z / 2 ** .5]); g = np.zeros((3, 3), complex); g[0, 0] = .3; plus = np.array([1, 1]) / 2 ** .5
gen = lambda H: m.Atilde(m.coords(np.array([np.trace(f @ H).real for f in m.F]), g)); drive = expm(gen((X + Z) / 2) * .5)
def record(delta):
    x = [m.state(np.outer(plus, plus))]
    for M in (expm(gen(delta * X / 2) * .5),) + (drive,) * 4: x.append(M @ x[-1])
    return np.array(x)
r1, r2 = record(.4), record(-1.1)
print("4. two undriven Hamiltonians, same record: largest difference", np.abs(r1 - r2).max(), "| rank of the states before driven intervals:", np.linalg.matrix_rank(r1[1:5], tol=1e-9))
