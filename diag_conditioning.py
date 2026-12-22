"""Conditioning numbers quoted in Sec. V: norm of the Frechet derivative of the logarithm of each one-step map,
and the median smallest singular value of the data matrices at selected K."""
import warnings, numpy as np
from scipy.linalg import expm_frechet
import two_qubit_sampling as tqs
import paper_figures as pf
warnings.filterwarnings("ignore")
n1 = tqs.n + 1
def logcond(c):
    G = tqs.GEN[c] * tqs.DT
    K = np.zeros((n1*n1, n1*n1))
    for k in range(n1*n1):
        E = np.zeros(n1*n1); E[k] = 1; E = E.reshape(n1, n1)
        K[:, k] = expm_frechet(G, E, compute_expm=False).ravel()
    s = np.linalg.svd(K, compute_uv=False)
    return 1/s[-1]          # ||L_log(Phi_c)||_2 (Frobenius-induced)
for c in range(3):
    print("setting", c, "||L_log|| =", round(logcond(c), 3), " /dt =", round(logcond(c)/tqs.DT, 3))
rng = np.random.default_rng(0)
for key in ["autopp", "drive2"]:
    _, levels, state, _, _ = pf.PROTOCOLS[key]
    tqs.z0 = pf.STATES[state]
    for K in [16, 23, 100, 800]:
        mins = []
        for r in range(50):
            seq = tqs.pulse_sequence(K, levels, rng) if len(levels) > 1 else np.zeros(K, int)
            Zt = tqs.simulate(seq)
            sv = []
            for c in levels:
                idx = np.flatnonzero(seq == c)
                if len(idx) == 0: sv.append(0.0); continue
                sv.append(np.linalg.svd(Zt[:, idx], compute_uv=False)[-1] if len(idx) >= n1 else 0.0)
            mins.append(min(sv))
            if len(levels) == 1: break
        print(key, "K", K, "median min_c sigma_min(X-^(c)) =", f"{np.median(mins):.3g}")
