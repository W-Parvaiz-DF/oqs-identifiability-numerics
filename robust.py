"""Bias of the fits when the model is slightly wrong (exact data, weights of S = 1e6, K = 800, medians over pulse sequences):
linear drift of the parameters over the acquisition, finite rise time, timing jitter, tilted drive axis. Errors are relative to the
time-averaged parameters. usage: python robust.py [NUMBER OF SEQUENCES, default 10] > data/robust.txt"""
import numpy as np, ml, fits as f, sys
from scipy.linalg import expm
n, DT, K, S = ml.n, ml.DT, 800, 1e6
H_part = ml.MOD.coords(ml.th_true, np.zeros((n, n), complex)); D_part = ml.MOD.coords(np.zeros(n), ml.ga_true)
A_H, A_D = ml.MOD.Atilde(H_part), ml.MOD.Atilde(D_part)
def A_at(tau, dH, dG): return A_H * (1 + dH * (tau - 0.5)) + A_D * (1 + dG * (tau - 0.5))
gl_x, gl_w = np.polynomial.legendre.leggauss(6); gl_t, gl_w = (gl_x + 1) / 2, gl_w / 2
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(12); gh_w = gh_w / gh_w.sum()
def traj(A, seq, x0, D=None):
    D = D or ml.DRIVE; PR = [expm((A + D[c]) * DT) for c in range(3)]; xs = [x0]
    for c in seq: xs.append(PR[c] @ xs[-1])
    return np.array(xs)
def drift(seq, x0, dH, dG, order):
    if order == "interleaved": return sum(w * traj(A_at(t, dH, dG), seq, x0) for t, w in zip(gl_t, gl_w))
    # sequential: sample k is taken at time k/K of the acquisition; second-order Taylor in tau is exact enough, use 9 nodes and interpolate
    ts = np.linspace(0, 1, 9); X = np.array([traj(A_at(t, dH, dG), seq, x0) for t in ts]); L = np.array([[np.prod([(k / K - ts[m]) / (ts[j] - ts[m]) for m in range(9) if m != j]) for j in range(9)] for k in range(K + 1)])
    return np.einsum('kj,jka->ka', L, X)
def rise(seq, x0, tr, sub=40):
    a = np.zeros(2); x = x0; xs = [x0]; h = DT / sub; dec = np.exp(-h / tr); cache = {}
    for c in seq:
        tgt = np.array([c == 1, c == 2], float)
        for _ in range(sub):
            am = tgt + (a - tgt) * tr / h * (1 - dec); a = tgt + (a - tgt) * dec       # mean amplitude over the substep
            key = tuple(np.round(am, 10)); 
            if key not in cache: cache[key] = expm((ml.A0 + am[0] * ml.DRIVE[1] + am[1] * ml.DRIVE[2]) * h)
            x = cache[key] @ x
        xs.append(x)
    return np.array(xs)
def jitter(seq, x0, sj):
    G = [ml.A0 + ml.DRIVE[c] for c in range(3)]; PR = [expm(g * DT) for g in G]; I = np.eye(n + 1); Gm, Hm = {}, {}
    for c in range(3):
        for d in range(3):
            if c == d: continue
            ops = [expm(-G[d] * s * sj) @ expm(G[c] * s * sj) for s in gh_x]
            Gm[c, d] = sum(w * o for w, o in zip(gh_w, ops)); Hm[c, d] = sum(w * (o if s < 0 else I) for w, o, s in zip(gh_w, ops, gh_x))
    y = x0; xs = [x0]
    for k, c in enumerate(seq):
        if k and seq[k - 1] != c: xs[-1] = Hm[seq[k - 1], c] @ y; y = Gm[seq[k - 1], c] @ y
        y = PR[c] @ y; xs.append(y)
    return np.array(xs)
def tilt(seq, x0, phi):
    Yd = [ml.MOD.N_control(np.kron(ml.tqs.Y, np.eye(2))), ml.MOD.N_control(np.kron(np.eye(2), ml.tqs.Y))]
    D = [ml.DRIVE[0], np.cos(phi) * ml.DRIVE[1] + np.sin(phi) * Yd[0], np.cos(phi) * ml.DRIVE[2] + np.sin(phi) * Yd[1]]
    return traj(ml.A0, seq, x0, D)


if __name__ == "__main__":
    cases = {"none": lambda s: traj(ml.A0, s, f.X00), "drift 1% H, 10% rates, sequential": lambda s: drift(s, f.X00, .01, .1, "sequential"), "drift 1% H, 10% rates, interleaved": lambda s: drift(s, f.X00, .01, .1, "interleaved"),
             "drift 0.1% H, 10% rates, sequential": lambda s: drift(s, f.X00, .001, .1, "sequential"),
             "rise time 0.05 dt": lambda s: rise(s, f.X00, .05 * DT), "rise time 0.01 dt": lambda s: rise(s, f.X00, .01 * DT), "jitter 0.02 dt": lambda s: jitter(s, f.X00, .02 * DT), "jitter 0.005 dt": lambda s: jitter(s, f.X00, .005 * DT), "axis tilt 0.01 rad": lambda s: tilt(s, f.X00, .01)}
    seqs = [ml.tqs.pulse_sequence(K, [0, 1, 2], np.random.default_rng([31, r])) for r in range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)]
    for nm, fn in cases.items():
        for m in ("free", "blocks"):
            row = []
            for fa in (False, True):
                e = []
                for s in seqs:
                    T = f.Traj(s, [0, 1, 2], m, fa); z, c2 = T.fit(fn(s), S, T.z_true(f.X00)); e.append((*f.errors(T.p(z)), c2 ))
                row.append(np.median(e, 0))
            print(f"{nm:36s} {m:6s} | amplitudes known: theta {row[0][0]:.2e} gamma {row[0][1]:.2e} chi2/dof {row[0][2]:.2f} | fitted: theta {row[1][0]:.2e} gamma {row[1][1]:.2e} chi2/dof {row[1][2]:.2f}", flush=True)
    # tomography under the same drift: preparation m at time m/16 of the acquisition, or interleaved
    for dH, dG in [(.01, .1)]:
        for order in ("sequential", "interleaved"):
            for m in ("free", "blocks"):
                Q = f.Tomo(m, False); X = ml.PREPS
                Y1 = np.array([(expm(A_at((i + .5) / 16, dH, dG)) @ X[i]) if order == "sequential" else sum(w * expm(A_at(t, dH, dG)) @ X[i] for t, w in zip(gl_t, gl_w)) for i in range(16)])
                Q.S0 = Q.S1 = (K + 1) * S / 16; a, b = f.errors(Q.fit(X, Y1)); print(f"tomography, drift {dH:.0%} H, {dG:.0%} rates, {order:11s} {m:6s} theta {a:.2e} gamma {b:.2e}")
