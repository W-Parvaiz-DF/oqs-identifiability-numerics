"""Fit to the intervals without a pulse: bias from the tail of the pulses, and Cramer-Rao bound (S = 1e6), against the number of intervals
dropped after each pulse. K = 800, exponential edges with the given time constant, 4 pulse sequences."""
import numpy as np, ml, fits as f, runs, robust as rb
for edge in (0.05, 0.2):
    for drop in (0, 1, 2):
        out = []
        for model in ("free", "blocks"):
            bias, bound = [], []
            for r in range(4):
                seq = ml.tqs.pulse_sequence(800, [0, 1, 2], np.random.default_rng([91, r])); x = rb.rise(seq, f.X00, edge * ml.DT); R = runs.Runs(seq, model, drop)
                bias.append(f.errors(R.fit(x, 1e6, R.start(x))[0])[1]); bound.append(R.crb(f.simulate(seq, f.X00), 1e6)[1])
            out.append(f"{model}: bias of gamma {np.median(bias):.1e}, bound {np.sqrt(np.mean(np.square(bound))):.3f}")
        print(f"edges {edge} dt, {drop} dropped | " + " | ".join(out), flush=True)
