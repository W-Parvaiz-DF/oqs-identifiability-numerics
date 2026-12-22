"""Process-tomography baseline at S = 1e6: dependence on the evolution time tau and on an unmodelled preparation error."""
import numpy as np, ml

rng = np.random.default_rng(1)
for K in [100, 800]:
    for tau in [0.5, 1.0]:
        e = np.array([ml.rel_errs(ml.baseline((K + 1) * 1e6 / 16, tau, rng)) for _ in range(20)])
        print(f"K={K} tau={tau}: median theta {np.median(e[:, 0]):.2e} gamma {np.median(e[:, 1]):.2e}")
rng = np.random.default_rng(2)
for eps in [0.0, 0.001, 0.01]:
    for K in [100, 800]:
        e = np.array([ml.rel_errs(ml.baseline_spam((K + 1) * 1e6 / 16, 1.0, rng, eps)) for _ in range(20)])
        print(f"eps={eps} K={K}: median theta {np.median(e[:, 0]):.2e} gamma {np.median(e[:, 1]):.2e}")
