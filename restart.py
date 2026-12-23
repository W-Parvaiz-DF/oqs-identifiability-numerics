"""Repeats the realizations of sweep.py whose fit stopped at a local minimum (residual chi2/dof > 1.3), from other starting points:
the estimate from each single setting, and the 'blocks' fit. usage: python restart.py driven 1e6; reads data/sweep_*.npz, writes data/final_*.npz"""
import sys, numpy as np, ml, fits as f
from scipy.linalg import logm
name, S = sys.argv[1], float(sys.argv[2]); fn = f"data/sweep_{name}_S{int(S)}.npz"; d = dict(np.load(fn)); pid = ["undriven", "driven", "drivenpp"].index(name)
levels, x0 = f.PROTO[name]; n = ml.n
def starts(T, Y, extra):
    out = [np.concatenate([e, Y[0, :n], [1.0, 1.0] if T.fa else []]) for e in extra]
    for c in levels:
        idx = np.flatnonzero(T.seq == c)
        if len(idx) < 8: continue
        Z0, Z1 = Y[idx].T, Y[idx + 1].T
        for rc in (1e-15, 1e-4, 1e-3, 1e-2):
            q = ml.q_of(logm(np.eye(n + 1) + (Z1 - Z0) @ np.linalg.pinv(Z0, rcond=rc)).real / ml.DT - ml.DRIVE[c])
            out.append(np.concatenate([np.linalg.lstsq(ml.Bmap @ T.T, q, rcond=None)[0], Y[0, :n], [1.0, 1.0] if T.fa else []]))
    return out
for i, K in enumerate(d["K"]):
    keys = [k for k in ("blocks_exact", "blocks_fitted", "free_exact", "free_fitted") if k + "_chi2" in d]
    bad = sorted({r for k in keys for r in np.flatnonzero(d[k + "_chi2"][i] > 1.3)})
    if not bad: print(K, "no failures"); continue
    rng = np.random.default_rng([29, pid, K, int(np.log10(S))]); done = 0
    for r in range(max(bad) + 1):
        seq = ml.tqs.pulse_sequence(K, levels, rng); Y = {"exact": ml.measure(f.simulate(seq, x0), S, rng)}
        if name != "undriven": Y["fitted"] = ml.measure(f.simulate(seq, x0, (1.01, 1.01)), S, rng)
        if r not in bad: continue
        for a in Y:
            pb = None
            for m in ("blocks", "free"):
                k = f"{m}_{a}"
                T = f.Traj(seq, levels, m, a == "fitted"); best = (d[k + "_chi2"][i, r], None)
                if best[0] > 1.3:
                    for z0 in starts(T, Y[a], [T.T.T @ pb] if pb is not None and m == "free" else []):
                        z, c = T.fit(Y[a], S, z0)
                        if c < best[0]: best = (c, z)
                        if c < 1.3: break
                    if best[1] is not None: d[k + "_err"][i, r] = f.errors(T.p(best[1])); d[k + "_chi2"][i, r] = best[0]; done += 1
                    if m == "blocks" and best[1] is not None: pb = T.p(best[1])
                elif m == "blocks":
                    z, _ = T.fit(Y[a], S, T.start(Y[a])); pb = T.p(z)
    left = {k: int((d[k + "_chi2"][i] > 1.3).sum()) for k in keys}
    print(K, "restarted", done, "still failing", left, {k: (np.sqrt(np.mean(d[k + '_err'][i] ** 2, 0)) / np.sqrt(np.mean(d[k + '_crb'][i] ** 2, 0))).round(2).tolist() for k in keys}, flush=True)
np.savez(fn.replace("sweep_", "final_"), **d)
