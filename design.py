"""How much could the driven protocol gain from a better design? Cramer-Rao bounds of gamma at a fixed number of preparations
(15 x 801 x 1e6) over the pulse amplitude, the length of the pulse segments, the sampling interval and the number of samples; the best
designs are repeated with 12 pulse sequences. Only designs that satisfy the spectral bound for the true parameters count."""
import itertools, numpy as np, ml, fits as f
TOTAL = 801 * 1e6


def sequence(K, w, rng):
    s = []
    while len(s) < K: s += [rng.choice([0, 1, 2])] * rng.integers(w[0], w[1] + 1)
    return np.array(s[:K])


def bound(model, amp, w, dt, K, seeds):
    f.DT, v = dt, []
    for r in range(seeds):
        T = f.Traj(sequence(K, w, np.random.default_rng([5, r])), [0, 1, 2], model, True); T.D = [ml.DRIVE[0], amp * ml.DRIVE[1], amp * ml.DRIVE[2]]
        v.append(T.crb(TOTAL / (K + 1), f.X00)[1])
    f.DT = 0.5; return np.median(v)


alias = lambda amp, dt: max(np.abs(np.linalg.eigvals(ml.A0 + amp * d).imag).max() for d in ml.DRIVE) * dt < np.pi
if __name__ == "__main__":
    for model in ("free", "blocks"):
        print(model, "paper's design: K=800 %.4f, K=200 %.4f, K=100 %.4f" % tuple(bound(model, 1, (1, 5), .5, K, 12) for K in (800, 200, 100)), flush=True)
        res = sorted((bound(model, a, w, dt, K, 2), a, w, dt, K) for a, w, dt, K in itertools.product((.5, 1, 2, 4), ((1, 1), (1, 5), (3, 8)), (.25, .5, 1.), (50, 100, 200, 400)) if alias(a, dt))
        for v, a, w, dt, K in sorted((bound(model, *r[1:], 12), *r[1:]) for r in res[:6]): print(f"   amplitude {a}, segments {w}, interval {dt}, K = {K}: {v:.4f}", flush=True)
