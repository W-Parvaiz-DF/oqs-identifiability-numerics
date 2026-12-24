"""Bias of every protocol when the readout error is not calibrated (exact data, weights of S = 1e6, K = 800, medians over 10 pulse sequences).
Each qubit is read out wrongly with probability p0 (true 0) or p1 (true 1) after the basis change, so <sigma_a> is measured as
(1 - p0 - p1) <sigma_a> + p1 - p0, and products accordingly. A symmetric error (p0 = p1) commutes with local drives, so all protocols see
exactly the generator T A T^-1; with all parameters free their bias is therefore the same.
usage: python readout.py [NUMBER OF SEQUENCES]"""
import sys, numpy as np, ml, fits as f, runs
from two_qubit_sampling import pulse_sequence
n, K, S = ml.n, 800, 1e6
P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
LAB = [next((a, b) for a in range(4) for b in range(4) if np.allclose(F, np.kron(P[a], P[b]) / 2)) for F in ml.tqs.F]


def readout(p0, p1):
    """Augmented matrix T that maps the true to the measured coordinates x_j = <P_j>/2."""
    e, d = 1 - p0 - p1, p1 - p0; T = np.zeros((n + 1, n + 1)); T[n, n] = 1
    for j, (a, b) in enumerate(LAB):
        T[j, j] = e ** ((a > 0) + (b > 0))
        if a and b: T[j, LAB.index((a, 0))] = T[j, LAB.index((0, b))] = e * d; T[j, n] = d * d / 2
        else: T[j, n] = d / 2
    return T


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 10; seqs = [pulse_sequence(K, [0, 1, 2], np.random.default_rng([31, r])) for r in range(R)]; tot = (K + 1) * S / 16
    for name, p0, p1 in (("0.1%, symmetric", .001, .001), ("1%, symmetric", .01, .01), ("0.5% for 0, 1.5% for 1", .005, .015)):
        T = readout(p0, p1)
        for mod in ("free", "blocks"):
            U = f.Traj([0] * K, [0], mod); out = {"undriven": f.errors(U.p(U.fit(f.simulate([0] * K, f.XPP, (1., 1.)) @ T.T, S, U.z_true(f.XPP))[0]))}; dr, ru = [], []
            for s in seqs:
                Y = f.simulate(s, f.X00, (1., 1.)) @ T.T; D = f.Traj(s, [0, 1, 2], mod, True); dr.append(f.errors(D.p(D.fit(Y, S, D.z_true(f.X00))[0])))
                Q = runs.Runs(s, mod, 1); ru.append(f.errors(Q.fit(Y, S, np.linalg.lstsq(Q.T, ml.p_true, rcond=None)[0])[0]))
            out["driven"], out["u = 0 only"] = np.median(dr, 0), np.median(ru, 0)
            for meas in (True, False):
                Q = f.Tomo(mod, meas); Q.S0, Q.S1 = tot / 2, tot / 2 if meas else tot; X = ml.PREPS @ T.T if meas else ml.PREPS
                out["tomography, inputs " + ("measured" if meas else "known")] = f.errors(Q.fit(X, (Q.Phi @ ml.PREPS.T).T @ T.T))
            for k, (a, b) in out.items(): print(f"{name:24s} {mod:6s} {k:28s} theta {a:.1e} gamma {b:.3f}", flush=True)
