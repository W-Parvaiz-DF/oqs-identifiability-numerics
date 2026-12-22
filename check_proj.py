"""Why projecting the biased tomography estimate onto gamma >= 0 (known support) raises the gamma error: the
projection lowers the error of (A, beta) in the norm of Theorem 1, not that of gamma. K = 800, S = 1e6, 1% preparation error."""
import numpy as np, ml, positivity as P
rng = np.random.default_rng(5)
K, S = 800, 1e6
qtrue = np.concatenate([ml.q_of(ml.A0), np.zeros(ml.n)])
def Lerr(q):  # ||(A,beta) error||_L, weighted
    return np.linalg.norm(P.W * (q[:ml.NA] - qtrue[:ml.NA]))
for r in range(5):
    qbs = ml.baseline_spam((K + 1) * S / 16, 1.0, rng, 0.01)
    ps, _ = P.project_support_cvxpy(qbs)
    th, ga = ml.MOD.unpack(ps)
    gn = np.linalg.norm(ml.ga_true)
    print(f"L-err before {Lerr(qbs):.3e} after {np.linalg.norm(P.BW @ ps - P.W*qtrue[:ml.NA]):.3e} | gamma err before {ml.rel_errs(qbs)[1]:.3e} after {np.linalg.norm(ga-ml.ga_true)/gn:.3e}")
