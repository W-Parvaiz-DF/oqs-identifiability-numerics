"""Cramer-Rao bound of gamma for the tomography baseline against its evolution time, at the budget of K = 800, S = 1e6: one evolution time,
and the budget split equally between two or three times (units of 1/omega_1)."""
import itertools, numpy as np, ml, fits as f
TOTAL = 801 * 1e6 / 16


def bound(taus, model, measured):
    T = f.MODELS[model]; share = 0.5 if measured else 0.0; rows = []
    for tau in taus:
        Q = f.Tomo(model, measured, tau); z = np.linalg.lstsq(T, ml.p_true, rcond=None)[0]
        if measured: z = np.concatenate([z, ml.PREPS[:, :ml.n].ravel()])
        J0, J1 = Q.model(z, True); rows.append((J1 / ml.sigma((Q.Phi @ ml.PREPS.T).T, TOTAL * (1 - share) / len(taus))[:, :, None]).reshape(-1, Q.npar))
    if measured: rows.append((J0 / ml.sigma(ml.PREPS, TOTAL * share)[:, :, None]).reshape(-1, Q.npar))
    return f.bound(np.vstack(rows), T)[1]


for model in ("free", "blocks"):
    for measured in (True, False):
        print(model, "inputs measured" if measured else "inputs known"); print("   one time:", ", ".join(f"{t}: {bound((t,), model, measured):.4f}" for t in (0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4)))
        for k in (2, 3): v, t = min((bound(t, model, measured), t) for t in itertools.combinations((0.5, 1, 1.5, 2, 3, 4, 6, 8), k)); print(f"   best {k} times: {t}: {v:.4f}", flush=True)
