"""Noise-free sweep with the estimator of Theorem 2 (settings whose data have full rank), and K* (any setting)."""
import numpy as np, ml
REPS = 50
K_LIST = [16, 18, 20, 22, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 150, 200, 300, 500, 800]
kp = (ml.k0 + ml.k1) / np.sqrt(2)
PROTO = {"auto00": ([0], ml.state(np.kron(ml.k0, ml.k0))), "autopp": ([0], ml.state(np.kron(kp, kp))),
         "drive1": ([0, 1], ml.state(np.kron(ml.k0, ml.k0))), "drive2": ([0, 1, 2], ml.state(np.kron(ml.k0, ml.k0)))}
def summ(e): e = np.asarray(e); return np.median(e), np.percentile(e, 25), np.percentile(e, 75)
out = {"K": np.array(K_LIST)}
for name, (levels, x0) in PROTO.items():
    rng = np.random.default_rng(0)
    th, ga = [], []
    for K in K_LIST:
        et, eg = [], []
        for _ in range(REPS):
            seq = ml.tqs.pulse_sequence(K, levels, rng)
            Y = ml.simulate(seq, x0)
            q = np.concatenate([ml.q_of(ml.linear_any(Y, seq, levels)), np.zeros(ml.n)])
            a, b = ml.rel_errs(q); et.append(a); eg.append(b)
        th.append(summ(et)); ga.append(summ(eg))
    # K*: median over REPS sequences of the first K at which some setting has full-rank data (tolerance 1e-9)
    rng = np.random.default_rng(1); ks = []
    for _ in range(REPS):
        seq = ml.tqs.pulse_sequence(800, levels, rng); Y = ml.simulate(seq, x0); kk = np.inf
        for K in range(ml.n + 1, 801):
            ok = False
            for c in levels:
                idx = np.flatnonzero(seq[:K] == c)
                if len(idx) >= ml.n + 1:
                    s = np.linalg.svd(Y[idx].T, compute_uv=False)
                    if s[ml.n] > 1e-9: ok = True; break
            if ok: kk = K; break
        ks.append(kk)
    ks = np.array(ks); kstar = np.median(ks) if np.isfinite(np.median(ks)) else -1
    out[f"{name}_th"], out[f"{name}_ga"], out[f"{name}_kstar"] = np.array(th), np.array(ga), kstar
    print(name, "K* (any setting) =", kstar, " IQR", np.percentile(ks[np.isfinite(ks)], [25, 75]) if np.isfinite(ks).any() else None, flush=True)
np.savez("data/free.npz", **out)
