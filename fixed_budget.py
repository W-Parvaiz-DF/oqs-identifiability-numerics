"""Accuracy when the number of samples K is optimized at a fixed number of preparations, 15 x 801 x 1e6 = 1.2e10.
Bounds for K = 5...800 (median over 12 pulse sequences), then fits near the best K (50 realizations; amplitudes fitted if driven)."""
import numpy as np, fits as f, ml
from scipy.linalg import logm
n = ml.n; TOTAL = 801 * 1e6
UNDRIVEN, DRIVEN = ([0], f.XPP, False), ([0, 1, 2], f.X00, True)


def starts(T, Y):
    """Linear estimates (average over settings, then each setting with several truncations)."""
    out = [T.start(Y)]
    for c in T.levels:
        idx = np.flatnonzero(T.seq == c)
        if len(idx) < 5: continue
        Z0, Z1 = Y[idx].T, Y[idx + 1].T
        for rc in (1e-6, 1e-4, 1e-3, 1e-2, 3e-2):
            q = ml.q_of(logm(np.eye(n + 1) + (Z1 - Z0) @ np.linalg.pinv(Z0, rcond=rc)).real / ml.DT - ml.DRIVE[c])
            out.append(np.concatenate([np.linalg.lstsq(ml.Bmap @ T.T, q, rcond=None)[0], Y[0, :n], [1., 1.] if T.fa else []]))
    return out


print("bounds, relative error of gamma")
for model in ("free", "blocks"):
    for name, (levels, x0, fa) in (("undriven", UNDRIVEN), ("driven", DRIVEN)):
        row = []
        for K in (5, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 400, 800):
            v = []
            for s in range(12 if fa else 1):
                try: v.append(f.Traj(ml.tqs.pulse_sequence(K, levels, np.random.default_rng([62, K, s])), levels, model, fa).crb(TOTAL / (K + 1), x0)[1])
                except np.linalg.LinAlgError: v.append(np.inf)
            row.append(f"K={K}: {np.median(v):.4f}")
        print(f"  {model}, {name}:", ", ".join(row), flush=True)
print("fits, root-mean-square relative errors")
for name, (levels, x0, fa), model, K in (("undriven", UNDRIVEN, "free", 100), ("driven", DRIVEN, "free", 150), ("undriven", UNDRIVEN, "blocks", 20), ("driven", DRIVEN, "blocks", 40)):
    S = TOTAL / (K + 1); E, B, failed = [], [], 0
    for r in range(50):
        rng = np.random.default_rng([71, K, int(fa), r]); seq = ml.tqs.pulse_sequence(K, levels, rng)
        while len(set(seq)) < len(levels): seq = ml.tqs.pulse_sequence(K, levels, rng)          # every setting must occur
        T = f.Traj(seq, levels, model, fa); Y = ml.measure(f.simulate(seq, x0, (1.01, 1.01) if fa else (1., 1.)), S, rng)
        best = (np.inf, None); limit = 1.3 + 3 * np.sqrt(2 / (15 * (K + 1) - T.npar))
        for z0 in starts(T, Y):
            z, c = T.fit(Y, S, z0)
            if c < best[0]: best = (c, z)
            if c < limit: break
        failed += best[0] > limit; E.append(f.errors(T.p(best[1]))); B.append(T.crb(S, x0))
    e, b = np.sqrt(np.mean(np.square(E), 0)), np.sqrt(np.mean(np.square(B), 0))
    print(f"  {model}, {name}, K={K}, S={S:.1e}: theta {e[0]:.2e} (bound {b[0]:.2e}), gamma {e[1]:.4f} (bound {b[1]:.4f}), local minima left {failed}", flush=True)
