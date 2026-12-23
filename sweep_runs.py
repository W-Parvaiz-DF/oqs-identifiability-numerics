"""Undriven intervals only (first one after each pulse dropped), |00>, both drives. True pulses: amplitude 1% high, exponential edges
with time constant 0.05 dt, none of it known to the estimator. usage: python sweep_runs.py SHOTS (1e6 | 1e4); writes data/sweep_runs_S*.npz"""
import sys, numpy as np, ml, fits as f, runs, robust as rb
REPS = 50; KS = [100, 150, 200, 300, 500, 800]; S = float(sys.argv[1]); out = {"K": np.array(KS)}
old = [d.copy() for d in ml.DRIVE]
for m in ("free", "blocks"): out[m + "_err"], out[m + "_crb"] = np.full((len(KS), REPS, 2), np.nan), np.full((len(KS), REPS, 2), np.nan)
for i, K in enumerate(KS):
    rng = np.random.default_rng([29, 9, K, int(np.log10(S))])
    for r in range(REPS):
        seq = ml.tqs.pulse_sequence(K, [0, 1, 2], rng)
        ml.DRIVE[:] = [old[0], 1.01 * old[1], 1.01 * old[2]]; xs = rb.rise(seq, f.X00, .05 * ml.DT); ml.DRIVE[:] = old
        Y = ml.measure(xs, S, rng)
        for m in ("free", "blocks"):
            R = runs.Runs(seq, m, 1)
            if R.nsamp - len(R.runs) < 16: continue
            p, _ = R.fit(Y, S, R.start(Y)); out[m + "_err"][i, r] = f.errors(p); out[m + "_crb"][i, r] = R.crb(xs, S)
    print(f"runs S={S:.0e} K={K}", {m: (np.nanmedian(out[m + '_err'][i], 0).round(5), np.sqrt(np.nanmean(out[m + '_err'][i] ** 2, 0) / np.nanmean(out[m + '_crb'][i] ** 2, 0)).round(2)) for m in ("free", "blocks")}, flush=True)
    np.savez(f"data/sweep_runs_S{int(S)}.npz", **out)
