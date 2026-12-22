"""Shot-noise sweep: ML (initialised by the linear estimate), Cramer-Rao bound, and the equal-budget baseline.
usage: python sweep_noise.py PROTOCOL   (autopp | drive2pp | drive2); writes data/noise_PROTOCOL.npz"""
import sys, time, numpy as np
import ml
REPS = 20
KN = [30, 40, 50, 70, 100, 150, 200, 300, 500, 800]
kp = (ml.k0 + ml.k1) / np.sqrt(2)
PROTO = {"autopp": ([0], ml.state(np.kron(kp, kp))),
         "drive2pp": ([0, 1, 2], ml.state(np.kron(kp, kp))),
         "drive2": ([0, 1, 2], ml.state(np.kron(ml.k0, ml.k0)))}
name = sys.argv[1]
levels, x0 = PROTO[name]
out = {}
for S, Ks in [(1e6, KN), (1e4, [800])]:
    E_lin, E_ml, E_crb, E_base, E_bspam, NFEV = [], [], [], [], [], []
    for K in Ks:
        rng = np.random.default_rng([{"autopp": 1, "drive2pp": 2, "drive2": 3}[name], K, int(np.log10(S))])
        el, em, ec, eb, es, nf = [], [], [], [], [], []
        t0 = time.time()
        for r in range(REPS):
            seq = ml.tqs.pulse_sequence(K, levels, rng)
            Y = ml.measure(ml.simulate(seq, x0), S, rng)
            q0 = np.concatenate([ml.q_of(ml.linear_estimate(Y, seq, levels)), Y[0, :ml.n]])
            el.append(ml.rel_errs(q0))
            q, sol = ml.ml_fit(Y, seq, levels, S, q0)
            em.append(ml.rel_errs(q)); nf.append(sol.nfev)
            ec.append(ml.crb(seq, levels, S, x0))
            eb.append(ml.rel_errs(ml.baseline((K + 1) * S / 16, 1.0, rng)))
            es.append(ml.rel_errs(ml.baseline_spam((K + 1) * S / 16, 1.0, rng, 0.01)))
        E_lin.append(el); E_ml.append(em); E_crb.append(ec); E_base.append(eb); E_bspam.append(es); NFEV.append(nf)
        print(f"{name} S={S:.0e} K={K}: ML gamma med {np.median(np.array(em)[:,1]):.3e} CRB {np.median(np.array(ec)[:,1]):.3e} base {np.median(np.array(eb)[:,1]):.3e} ({time.time()-t0:.0f}s)", flush=True)
    tag = f"S{int(S)}"
    out.update({f"{tag}_K": np.array(Ks), f"{tag}_lin": np.array(E_lin), f"{tag}_ml": np.array(E_ml), f"{tag}_crb": np.array(E_crb),
                f"{tag}_base": np.array(E_base), f"{tag}_bspam": np.array(E_bspam), f"{tag}_nfev": np.array(NFEV)})
np.savez(f"data/noise_{name}.npz", **out)
print("done", name)
