"""Positivity imposed after estimation: driven |00>, K = 800, S = 1e6, all 240 parameters and both amplitudes fitted (same realizations as
sweep.py), then the projection onto gamma >= 0 in the norm of Theorem 1, without and with the known support of gamma. The second problem is
also solved with pysparsepmi, whose first relaxation certifies the optimal value. Prints root-mean-square relative errors."""
import numpy as np, ml, fits as f, positivity as P
K, S, REPS = 800, 1e6, 50; levels, x0 = f.PROTO["driven"]
rng = np.random.default_rng([29, 1, K, int(np.log10(S))]); E = {"fit": [], "gamma >= 0": [], "gamma >= 0, known support": []}; neg, gap = [], []
for r in range(REPS):
    seq = ml.tqs.pulse_sequence(K, levels, rng); ml.measure(f.simulate(seq, x0), S, rng)         # keeps the random stream of sweep.py
    Y = ml.measure(f.simulate(seq, x0, (1.01, 1.01)), S, rng); T = f.Traj(seq, levels, "free", True)
    z, chi2 = T.fit(Y, S, T.start(Y)); p = T.p(z); q = np.concatenate([ml.Bmap @ p, np.zeros(ml.n)])
    pf, _ = P.project_cvxpy(q); ps, vs = P.project_support_cvxpy(q)
    for k, v in zip(E, (p, pf, ps)): E[k].append(f.errors(v))
    neg.append(np.linalg.eigvalsh(ml.MOD.unpack(p)[1])[0])
    if r < 5: gap.append(abs(P.project_support_pspmi(q, solver="SCS", eps=1e-9, max_iters=200000).value - vs) / vs)
    print(r, f"chi2/dof {chi2:.2f}", {k: np.round(v[-1], 5).tolist() for k, v in E.items()}, flush=True)
for k, v in E.items(): e = np.sqrt(np.mean(np.square(v), 0)); print(f"{k}: theta {e[0]:.2e}, gamma {e[1]:.4f}")
print(f"smallest eigenvalue of the fitted gamma: median {np.median(neg):.4f}, negative in {np.mean(np.array(neg) < 0):.0%}; largest relative gap to the certified value {max(gap):.1e}")
