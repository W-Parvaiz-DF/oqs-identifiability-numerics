"""Fits to the undriven system with known support of gamma at K = 800, S = 1e4. The least-squares estimate is too poor there to start from,
so the fits start from the true parameters. Writes data/undriven_support_K800_S10000.npz."""
import numpy as np, ml, fits as f
K, S = 800, 1e4; T = f.Traj([0] * K, [0], "blocks"); x = f.simulate([0] * K, f.XPP); E = []
for r in range(50):
    Y = ml.measure(x, S, np.random.default_rng([97, r])); E.append(f.errors(T.p(T.fit(Y, S, T.z_true(f.XPP))[0])))
E = np.array(E); crb = np.array(T.crb(S, f.XPP)); np.savez("data/undriven_support_K800_S10000.npz", err=E, crb=crb)
print("relative error of (theta, gamma):", np.sqrt((E ** 2).mean(0)), " bound:", crb)
