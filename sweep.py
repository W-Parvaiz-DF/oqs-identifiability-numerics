"""Fits and Cramer-Rao bounds against K. usage: python sweep.py PROTOCOL SHOTS   (undriven | driven | drivenpp | tomography) (1e6 | 1e4);
writes data/sweep_PROTOCOL_SSHOTS.npz. For driven 1e6, run restart.py afterwards.
Per K: relative errors (theta, gamma) of 50 realizations (new noise and, if driven, new pulses) and sqrt(CRB)."""
import sys, time, numpy as np
import ml, fits as f
name, S = sys.argv[1], float(sys.argv[2]); REPS = 50; KS = [100, 150, 200, 300, 500, 800] if S > 1e5 or sys.argv[1] == 'tomography' else [200, 800]
pid = ["undriven", "driven", "drivenpp", "tomography"].index(name); out = {"K": np.array(KS)}
if name == "tomography":
    cases = [(m, me) for m in ("free", "blocks") for me in (False, True)]
else:
    levels, x0 = f.PROTO[name]
    cases = [(m, "exact") for m in ("free", "blocks")]
    if name != "undriven": cases += [(m, a) for m in ("free", "blocks") for a in ("off", "fitted")]     # true amplitudes 1% above the assumed ones
E = {c: np.full((len(KS), REPS, 2), np.nan) for c in cases}; B = {c: np.full((len(KS), REPS, 2), np.nan) for c in cases}; C2 = {c: np.full((len(KS), REPS), np.nan) for c in cases}
for i, K in enumerate(KS):
    t0 = time.time(); rng = np.random.default_rng([29, pid, K, int(np.log10(S))])
    for r in range(REPS):
        if name == "tomography":
            Stot = (K + 1) * S / 16
            for m, me in cases:
                Q = f.Tomo(m, me); E[m, me][i, r] = f.errors(Q.fit(*Q.data(Stot, rng))); B[m, me][i, r] = Q.crb(Stot) if r == 0 else B[m, me][i, 0]
            continue
        seq = ml.tqs.pulse_sequence(K, levels, rng)
        Y = {"exact": ml.measure(f.simulate(seq, x0), S, rng)}
        if name != "undriven": Y["off"] = Y["fitted"] = ml.measure(f.simulate(seq, x0, (1.01, 1.01)), S, rng)
        for m, a in cases:
            if a == "off" and K != 800: continue                       # the miscalibrated fit is only reported at K = 800
            T = f.Traj(seq, levels, m, a == "fitted")
            try:
                z, c2 = T.fit(Y[a], S, T.start(Y[a])); E[m, a][i, r] = f.errors(T.p(z)); C2[m, a][i, r] = c2
            except Exception as ex: print("fail", K, r, m, a, ex)
            if a != "off": B[m, a][i, r] = T.crb(S, x0)
    print(f"{name} S={S:.0e} K={K} {time.time()-t0:.0f}s |", "; ".join(f"{m},{a}: med g {np.nanmedian(E[m,a][i,:,1]):.4f} rmse/crb {np.sqrt(np.nanmean(E[m,a][i]**2,0)/np.nanmean(B[m,a][i]**2,0)).round(2)}" for m, a in cases), flush=True)
    for c in cases: out[f"{c[0]}_{c[1]}_err"], out[f"{c[0]}_{c[1]}_crb"], out[f"{c[0]}_{c[1]}_chi2"] = E[c], B[c], C2[c]
    np.savez(f"data/sweep_{name}_S{int(S)}.npz", **out)
print("done")
