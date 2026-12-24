"""Maximum-likelihood fits with gamma >= 0 imposed in the fit and all 240 parameters free, for every protocol.
Gauss-Newton with a semidefinite constraint: each step is a semidefinite program in (theta, gamma), the initial states and pulse
amplitudes are eliminated, and the step is shortened if the residual grows. The result does not depend on the start (see --starts).
usage: python positive.py PROTOCOL K SHOTS REPS [--starts]   (undriven | driven | runs | tomography_measured | tomography_known);
writes data/positive_PROTOCOL_KK_SSHOTS.npz with the errors of the free and of the constrained fit."""
import sys, numpy as np, cvxpy as cp, ml, fits as f, runs, robust as rb
n, NA = ml.n, ml.NA
HR = np.array([np.block([[B.real, -B.imag], [B.imag, B.real]]) for B in ml.MOD.HB]).reshape(len(ml.MOD.HB), -1)


def constrained(resjac, z, iters=12):
    """min |r(z)|^2 over z = (p, nuisance) with gamma(p) >= 0; resjac(z, True) returns r and its Jacobian."""
    r, J = resjac(z, True); cost = None
    for _ in range(iters):
        Jp, Jn = J[:, :NA], J[:, NA:]; Q = np.linalg.qr(Jn)[0]; A, c = Jp - Q @ (Q.T @ Jp), r - Q @ (Q.T @ r)
        d = 1 / np.linalg.norm(A, axis=0); Qa, Ra = np.linalg.qr(A * d); x = cp.Variable(NA)
        G = cp.reshape(HR.T @ (z[n:NA] + cp.multiply(d, x)[n:]), (2 * n, 2 * n), order="C")
        prob = cp.Problem(cp.Minimize(cp.sum_squares(Ra @ x + Qa.T @ c)), [(G + G.T) / 2 >> 0])
        try: prob.solve(solver=cp.CLARABEL)
        except cp.error.SolverError: prob.solve(solver=cp.SCS, eps=1e-8, max_iters=50000)
        step = np.zeros(len(z)); step[:NA] = d * x.value
        if Jn.shape[1]: step[NA:] = -np.linalg.lstsq(Jn, r + Jp @ step[:NA], rcond=None)[0]
        t = 1.0
        while True:
            new = z + t * step; rn = resjac(new, False)[0]; cn = rn @ rn
            if cost is None or cn <= cost * (1 + 1e-12) or t < 1e-3: break
            t /= 2
        done = cost is not None and cost - cn < 1e-4; z, cost = new, cn
        if done: break
        r, J = resjac(z, True)
    return z, cost


def problem(name, K, S, rng):
    """One realization: residual function, free fit and true parameters z."""
    if name in ("undriven", "driven"):
        levels, x0 = f.PROTO[name]; drv = name == "driven"; seq = ml.tqs.pulse_sequence(K, levels, rng)
        while len(set(seq)) < len(levels): seq = ml.tqs.pulse_sequence(K, levels, rng)
        if K == 800 and drv: ml.measure(f.simulate(seq, x0), S, rng)                    # keeps the random stream of sweep.py
        Y = ml.measure(f.simulate(seq, x0, (1.01, 1.01) if drv else (1., 1.)), S, rng); T = f.Traj(seq, levels, "free", drv); sig = ml.sigma(Y, S)
        def resjac(z, deriv):
            x, J = T.run(z, deriv); return ((x - Y[:, :n]) / sig).ravel(), (J / sig[:, :, None]).reshape(-1, T.npar) if deriv else None
        z_true = T.z_true(x0)
        if name == "undriven" and S < 1e5: return resjac, None, z_true                  # the free fit does not converge reliably here
        return resjac, T.fit(Y, S, T.start(Y))[0], z_true
    if name == "runs":
        old = [d.copy() for d in ml.DRIVE]; seq = ml.tqs.pulse_sequence(K, [0, 1, 2], rng)
        ml.DRIVE[:] = [old[0], 1.01 * old[1], 1.01 * old[2]]; xs = rb.rise(seq, f.X00, .05 * ml.DT); ml.DRIVE[:] = old
        Y = ml.measure(xs, S, rng); R = runs.Runs(seq, "free", 1); sig = ml.sigma(Y, S)
        return (lambda z, deriv: R.parts(z, Y, sig, deriv)), R.fit(Y, S, R.start(Y))[0], ml.p_true.copy()
    measured = name == "tomography_measured"; Q = f.Tomo("free", measured); Y0, Y1 = Q.data((K + 1) * S / 16, rng)
    s1 = ml.sigma(Y1, Q.S1); s0 = ml.sigma(Y0, Q.S0); p = Q.fit(Y0, Y1)
    def resjac(z, deriv):
        B, M = Q.model(z, False); r = ((M - Y1[:, :n]) / s1).ravel()
        if measured: r = np.concatenate([r, ((B - Y0[:, :n]) / s0).ravel()])
        if not deriv: return r, None
        J0, J1 = Q.model(z, True); J = (J1 / s1[:, :, None]).reshape(-1, Q.npar)
        return r, np.vstack([J, (J0 / s0[:, :, None]).reshape(-1, Q.npar)]) if measured else J
    x = (Y0[:, :n].ravel(), ml.PREPS[:, :n].ravel()) if measured else (np.zeros(0),) * 2
    return resjac, np.concatenate([p, x[0]]), np.concatenate([ml.p_true, x[1]])


if __name__ == "__main__":
    name, K, S, reps = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); starts = "--starts" in sys.argv
    NAMES = ["undriven", "driven", "runs", "tomography_measured", "tomography_known"]
    seed = [29, NAMES.index(name), K, int(np.log10(S))] if name in NAMES[:2] and K == 800 and S in (1e6, 1e4) else [83, NAMES.index(name), K, int(S)]
    rng = np.random.default_rng(seed); free, pos, neg = [], [], []
    for r in range(reps):
        resjac, z0, z_true = problem(name, K, S, rng); has_free = z0 is not None; z, cost = constrained(resjac, z0 if has_free else z_true)
        free.append(f.errors(z0[:NA]) if has_free else (np.nan, np.nan)); pos.append(f.errors(z[:NA])); extra = ""
        neg.append(np.linalg.eigvalsh(ml.MOD.unpack(z0[:NA])[1])[0] if has_free else np.nan)
        if starts: z2, c2 = constrained(resjac, z_true.copy()); extra = f", from the true parameters: gamma {f.errors(z2[:NA])[1]:.5f}, cost difference {c2 - cost:.1e}"
        print(r, f"free {free[-1][0]:.2e} {free[-1][1]:.4f} | gamma >= 0 {pos[-1][0]:.2e} {pos[-1][1]:.4f}{extra}", flush=True)
    rms = lambda v: np.sqrt(np.mean(np.square(v), 0)); a, b = rms(free), rms(pos)
    print(f"{name} K={K} S={S:.2e}: free theta {a[0]:.2e} gamma {a[1]:.4f} | gamma >= 0 theta {b[0]:.2e} gamma {b[1]:.4f} | smallest eigenvalue of the free estimate: median {np.median(neg):.1e}, negative in {np.mean(np.array(neg) < 0):.0%}")
    np.savez(f"data/positive_{name}_K{K}_S{int(S)}.npz", free=free, positive=pos, smallest_eigenvalue=neg)
