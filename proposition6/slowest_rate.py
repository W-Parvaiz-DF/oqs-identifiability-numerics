"""How slow can the error be when only gamma >= 0 ensures identifiability? 1,800 one-qubit models: a grid of Hamiltonians, one or two noise
terms and initial states. Each is decided with theorem4/decide.py, which also returns the number k of reductions: the error is
O(eps^(1/2^k)) (Proposition 6), i.e. S^(-1/4) for k = 1. With --rates it also computes the rate directly for every model that is identifiable
only through positivity: the smallest data error eps that allows a distance delta along D scales as delta^q, and q = 2 is S^(-1/4)
(about 20 minutes)."""
import sys, pathlib, itertools, warnings
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).resolve().parents[1] / "theorem4")]
import numpy as np, cvxpy as cp
from collections import Counter
from scipy.optimize import minimize
from gksl import Model, reach_space, null_space
from decide import decide, real
warnings.filterwarnings("ignore")
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex)
m = Model([X / np.sqrt(2), Y / np.sqrt(2), Z / np.sqrt(2)]); n = 3; g = 0.2; HR = [real(B) for B in m.HB]; r2 = 2 ** -.5
noise = {"x": (1, 0, 0), "z": (0, 0, 1), "x+z": (1, 0, 1), "damping z": (1, 1j, 0), "damping y": (1, 0, 1j), "damping x": (0, 1, 1j),
         "x+iy/2": (1, .5j, 0), "x+iz/2": (1, 0, .5j), "tilted": (1, 1j, 1)}
hams = {"0": (0, 0, 0), "x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "x+z": (1, 0, 1)}
starts0 = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1), "mixed": (0, 0, 0), "x+z": (r2, 0, r2), "x/2": (.5, 0, 0)}


def exponent(ga, D, deltas=(0.08, 0.04, 0.02)):
    """q in eps_min(delta) ~ delta^q; for each direction u in D a convex problem, minimized over u."""
    G0 = real(ga); e, base = cp.Variable(m.dim), cp.Parameter(m.dim); d = base + e
    prob = cp.Problem(cp.Minimize(cp.norm(e)), [G0 + sum(d[n + i] * HR[i] for i in range(9)) >> 0, D.T @ e == 0])
    def f(u, dl):
        base.value = D @ (u / np.linalg.norm(u)) * dl
        try: prob.solve(solver=cp.CLARABEL)
        except Exception:
            try: prob.solve(solver=cp.SCS, eps=1e-10, max_iters=50000)
            except Exception: return 1.0
        return prob.value if prob.value is not None and np.isfinite(prob.value) else 1.0
    out, rng, last = [], np.random.default_rng(1), None
    for dl in deltas:
        starts = [rng.normal(size=D.shape[1]) for _ in range(30)] + ([last] if last is not None else [])
        order = sorted((f(u, dl), k) for k, u in enumerate(starts))
        best = min((minimize(f, starts[k], args=(dl,), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-14, maxiter=300)) for _, k in order[:3]), key=lambda r: r.fun)
        last = best.x / np.linalg.norm(best.x); out.append(best.fun)
    return np.log(out[-1] / out[-2]) / np.log(deltas[-1] / deltas[-2])


if __name__ == "__main__":
    count, margins, q = Counter(), [], []
    for (hn, h), terms, (bn, r) in itertools.product(hams.items(), [(k,) for k in noise] + list(itertools.combinations(noise, 2)), starts0.items()):
        ga = sum(g * np.outer(noise[k], np.conj(noise[k])) / np.vdot(noise[k], noise[k]).real for k in terms).astype(complex)
        V = reach_space(m.Atilde(m.coords(np.array(h, float) / np.sqrt(2), ga)), [], np.append(np.array(r) / np.sqrt(2), 1.0))
        if V.shape[1] == 4: count["full rank"] += 1; continue
        D = null_space(np.stack([B @ V for B in m.basis], -1).reshape(-1, m.dim)); ok, k, mar = decide(ga, [m.unpack(D[:, i]) for i in range(D.shape[1])])
        margins += [mar] if np.isfinite(mar) else []; count[f"identifiable only through positivity, k = {k}" if ok else "not identifiable"] += 1
        if ok and "--rates" in sys.argv: q.append(exponent(ga, D)); print(f"H = {hn}, noise {', '.join(terms)}, start {bn}: q = {q[-1]:.2f}", flush=True)
    for key, c in count.items(): print(f"{c:5d}  {key}")
    print(f"smallest margin of any decision: {min(margins):.1e}")
    if q: print(f"q between {min(q):.2f} and {max(q):.2f} (2 means S^(-1/4))")
