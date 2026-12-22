"""K at which ANY setting (Theorem 2) vs EVERY setting (the estimator of paper_figures.py) has full-rank data.
Same sequences as two_qubit_sampling.first_identifiable_K (seed + 1, REPEATS sequences)."""
import numpy as np, warnings
import paper_figures as pf
import two_qubit_sampling as tqs
warnings.filterwarnings("ignore")
tqs.REPEATS, tqs.K_LIST = pf.REPEATS, pf.K_LIST
def thresholds(levels, state, seed=0):
    tqs.z0 = pf.STATES[state]
    rng = np.random.default_rng(seed + 1)
    out = {"any": [], "all": []}
    for _ in range(tqs.REPEATS):
        seq = tqs.pulse_sequence(max(tqs.K_LIST), levels, rng)
        Zt = tqs.simulate(seq)
        def full(K, c):
            idx = np.flatnonzero(seq[:K] == c)
            return len(idx) > 0 and np.linalg.matrix_rank(Zt[:, idx], tol=1e-9) == tqs.n + 1
        for mode, agg in (("any", any), ("all", all)):
            ok = lambda K: agg(full(K, c) for c in levels if np.any(seq[:K] == c)) if mode == "all" else any(full(K, c) for c in levels)
            if not ok(len(seq)):
                out[mode].append(np.inf); continue
            lo, hi = tqs.n, len(seq)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if ok(mid) else (mid, hi)
            out[mode].append(hi)
    return {m: (np.median(v), np.percentile(v, 25), np.percentile(v, 75)) for m, v in out.items()}
for key in ["drive1", "drive2"]:
    _, levels, state, _, _ = pf.PROTOCOLS[key]
    print(key, thresholds(levels, state))
