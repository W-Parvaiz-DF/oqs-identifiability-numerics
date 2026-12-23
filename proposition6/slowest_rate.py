"""How slow can the error be when only gamma >= 0 ensures identifiability? One qubit, a grid of Hamiltonians, one or two noise terms and
initial states. For every case that is identifiable only through positivity, checks the condition of Proposition 6 for the rate
S^(-1/4). Where it fails, computes the rate directly: the smallest data error eps that allows a distance delta along D scales as
delta^q, so the parameter error scales as eps^(1/q), i.e. S^(-1/(2q)); q = 2 is S^(-1/4). Takes about 10 minutes."""
import sys, pathlib, itertools, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
import numpy as np, cvxpy as cp
from scipy.optimize import minimize
from gksl import Model, herm_basis, reach_space, null_space
warnings.filterwarnings("ignore")
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex)
m = Model([X / np.sqrt(2), Y / np.sqrt(2), Z / np.sqrt(2)]); n = 3; g = 0.2
real = lambda A: np.block([[A.real, -A.imag], [A.imag, A.real]])
HR = [real(B) for B in m.HB]


def solve(problem):
    try: problem.solve(solver=cp.CLARABEL)
    except cp.error.SolverError: problem.solve(solver=cp.SCS, eps=1e-10, max_iters=200000)


def indistinguishable(V):
    """Basis (columns) of D, the parameter directions that the data do not see."""
    return null_space(np.stack([B @ V for B in m.basis], -1).reshape(-1, m.dim))


def conditions(ga, D):
    """(i), the margin of the condition of Proposition 6 (positive: it holds), and the maximum in (ii)."""
    G = [sum(c * B for c, B in zip(D[n:, i], m.HB)) for i in range(D.shape[1])]
    ev, U = np.linalg.eigh(ga); U0 = U[:, ev < 1e-9]; k = U0.shape[1]
    if k == 0: return False, None, None
    face = np.stack([np.concatenate([(x @ U0).real.ravel(), (x @ U0).imag.ravel()]) for x in G], -1)
    if null_space(face).shape[1]: return False, None, None
    K = [U0.conj().T @ x @ U0 for x in G]; HK = herm_basis(k)
    # is there Z > 0 with Tr(Z x) = 0 for all kernel blocks x?
    Nz = null_space(np.array([[np.trace(B @ x).real for B in HK] for x in K])); margin = -1.0
    if Nz.shape[1]:
        t, z = cp.Variable(), cp.Variable(Nz.shape[1]); M = sum((Nz @ z)[i] * real(HK[i]) for i in range(len(HK)))
        pr = cp.Problem(cp.Maximize(t), [(M + M.T) / 2 - t * np.eye(2 * k) >> 0, cp.trace(M) == 2]); solve(pr)
        margin = t.value if t.value is not None else -1.0
    y = cp.Variable(len(G)); M = real(ga) + sum(y[i] * real(G[i]) for i in range(len(G)))
    pr = cp.Problem(cp.Maximize(sum(y[i] * np.trace(K[i]).real for i in range(len(G)))), [(M + M.T) / 2 >> 0, cp.norm(y) <= 1]); solve(pr)
    return True, margin, pr.value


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


noise = {"x": (1, 0, 0), "z": (0, 0, 1), "x+z": (1, 0, 1), "damping z": (1, 1j, 0), "damping y": (1, 0, 1j), "damping x": (0, 1, 1j),
         "x+iy/2": (1, .5j, 0), "x+iz/2": (1, 0, .5j), "tilted": (1, 1j, 1)}
hams = {"0": (0, 0, 0), "x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "x+z": (1, 0, 1)}
starts0 = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1), "mixed": (0, 0, 0), "x+z": (.7071, 0, .7071), "x/2": (.5, 0, 0)}
if __name__ == "__main__":
    count = {}; q = []
    for (hn, h), terms, (bn, r) in itertools.product(hams.items(), [(k,) for k in noise] + list(itertools.combinations(noise, 2)), starts0.items()):
        ga = sum(g * np.outer(noise[k], np.conj(noise[k])) / np.vdot(noise[k], noise[k]).real for k in terms).astype(complex)
        V = reach_space(m.Atilde(m.coords(np.array(h, float) / np.sqrt(2), ga)), [], np.append(np.array(r) / np.sqrt(2), 1.0))
        if V.shape[1] == 4: key = "full rank"
        else:
            D = indistinguishable(V); ok, margin, top = conditions(ga, D)
            if not ok: key = "not identifiable: (i) fails"
            elif top > 1e-5: key = "not identifiable: (ii) fails"
            elif margin > 1e-5: key = "identifiable through positivity, S^(-1/4) by the condition of Proposition 6"
            else:
                key = "identifiable through positivity, condition not met"; q.append(exponent(ga, D)); print(f"H = {hn}, noise {', '.join(terms)}, start {bn}: q = {q[-1]:.2f}", flush=True)
        count[key] = count.get(key, 0) + 1
    for key, c in count.items(): print(f"{c:4d}  {key}")
    print(f"condition not met: q between {min(q):.2f} and {max(q):.2f} (2 means S^(-1/4))")
