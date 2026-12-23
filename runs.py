"""Estimator that needs no model of the controls (Corollary 5): only runs of undriven intervals, each with its own unknown initial state.
skip = number of undriven intervals discarded after a driven one (lets the tail of the pulse decay). Variable projection: the samples are
linear in the initial states, which are eliminated run by run."""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
import ml, fits as f
n, NA, DT = ml.n, ml.NA, ml.DT


def runs_of(seq, skip):
    out, k = [], 0
    while k < len(seq):
        if seq[k] != 0: k += 1; continue
        j = k
        while j < len(seq) and seq[j] == 0: j += 1
        a = k + (skip if k else 0)
        if j - a >= 1: out.append((a, j))
        k = j
    return out


class Runs:
    def __init__(self, seq, model, skip=0):
        self.runs = runs_of(seq, skip); self.T = f.MODELS[model]; self.k = self.T.shape[1]
        self.E = np.tensordot((ml.Bmap @ self.T).T, ml.EDIRS, axes=1)
        self.L = max(b - a for a, b in self.runs); self.nsamp = sum(b - a + 1 for a, b in self.runs)

    def props(self, z, deriv):
        X = np.tensordot(z, self.E, axes=1) * DT
        big = np.zeros((self.k if deriv else 1, 2 * (n + 1), 2 * (n + 1))); big[:, :n + 1, :n + 1] = X; big[:, n + 1:, n + 1:] = X
        if deriv: big[:, :n + 1, n + 1:] = self.E * DT
        Ex = expm(big); Ph, dPh = Ex[0, :n + 1, :n + 1], Ex[:, :n + 1, n + 1:]
        G, dG = [np.eye(n + 1)], [np.zeros((self.k, n + 1, n + 1))]
        for _ in range(self.L):
            if deriv: dG.append(dPh @ G[-1] + Ph @ dG[-1])
            G.append(Ph @ G[-1])
        return G, dG

    def parts(self, z, Y, sig, deriv):
        G, dG = self.props(z, deriv); rs, Js = [], []
        for a, b in self.runs:
            m = b - a + 1; W = 1 / sig[a:b + 1].ravel()
            A = np.vstack([G[i][:n, :n] for i in range(m)]) * W[:, None]; c = np.concatenate([G[i][:n, n] for i in range(m)]) * W
            y = Y[a:b + 1, :n].ravel() * W; Q, Rr = np.linalg.qr(A); b0 = np.linalg.solve(Rr, Q.T @ (y - c))
            r = A @ b0 + c - y; rs.append(r)
            if deriv:
                x = np.append(b0, 1.0); D = np.vstack([np.einsum('iab,b->ai', dG[i][:, :n], x) for i in range(m)]) * W[:, None]
                Js.append(D - Q @ (Q.T @ D))
        return np.concatenate(rs), (np.vstack(Js) if deriv else None)

    def fit(self, Y, S, z0):
        sig = ml.sigma(Y, S)
        s = least_squares(lambda z: self.parts(z, Y, sig, False)[0], z0, jac=lambda z: self.parts(z, Y, sig, True)[1], method='lm', max_nfev=80, xtol=1e-12, ftol=1e-12)
        return self.T @ s.x, 2 * s.cost / (self.nsamp * n - self.k - n * len(self.runs))

    def start(self, Y):
        idx = np.concatenate([np.arange(a, b) for a, b in self.runs]); Z0, Z1 = Y[idx].T, Y[idx + 1].T
        from scipy.linalg import logm
        q = ml.q_of(logm(np.eye(n + 1) + (Z1 - Z0) @ np.linalg.pinv(Z0)).real / DT)
        return np.linalg.lstsq(ml.Bmap @ self.T, q, rcond=None)[0]

    def crb(self, xs, S):
        z = np.linalg.lstsq(self.T, ml.p_true, rcond=None)[0]; J = self.parts(z, xs, ml.sigma(xs, S), True)[1]
        return f.bound(J, self.T)


if __name__ == "__main__":
    import robust as rb, time
    K, S = 800, 1e6
    for r in range(3):
        rng = np.random.default_rng([41, r]); seq = ml.tqs.pulse_sequence(K, [0, 1, 2], rng)
        xs = f.simulate(seq, f.X00); xr = rb.rise(seq, f.X00, .05 * DT)
        for m in ("free", "blocks"):
            for skip in (0, 1):
                t = time.time(); R = Runs(seq, m, skip); Y = ml.measure(xs, S, rng); Yr = ml.measure(xr, S, rng)
                p, c = R.fit(Y, S, R.start(Y)); pr, cr = R.fit(Yr, S, R.start(Yr)); pb, _ = R.fit(xr, S, R.start(xr))
                print(r, m, "skip", skip, f"runs {len(R.runs)} samples {R.nsamp} | exact pulses", np.round(f.errors(p), 5), f"chi2 {c:.2f} crb", np.round(R.crb(xs, S), 5), "| rise 0.05 dt", np.round(f.errors(pr), 5), f"chi2 {cr:.2f}, bias", np.round(f.errors(pb), 5), f"{time.time()-t:.1f}s", flush=True)
