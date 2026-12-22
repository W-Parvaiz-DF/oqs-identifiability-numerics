"""K = 800 details on the same realizations as sweep_noise.py: positivity step (full support, cvxpy; known
support, pysparsepmi with the certified bound), the error expected from the CRB, and a fixed preparation error.
usage: python final_k800.py PROTOCOL SHOTS   (e.g. drive2 1e6); writes data/k800_PROTOCOL_SSHOTS.npy"""
import sys, numpy as np, ml, positivity as P
name = sys.argv[1]; S = float(sys.argv[2])
REPS = 20; K = 800
kp = (ml.k0 + ml.k1) / np.sqrt(2)
PROTO = {"autopp": ([0], ml.state(np.kron(kp, kp))), "drive2pp": ([0, 1, 2], ml.state(np.kron(kp, kp))),
         "drive2": ([0, 1, 2], ml.state(np.kron(ml.k0, ml.k0)))}
levels, x0 = PROTO[name]
rng = np.random.default_rng([{"autopp": 1, "drive2pp": 2, "drive2": 3}[name], K, int(np.log10(S))])
rows = []
for r in range(REPS):
    seq = ml.tqs.pulse_sequence(K, levels, rng)
    Y = ml.measure(ml.simulate(seq, x0), S, rng)
    qb = ml.baseline((K + 1) * S / 16, 1.0, rng); qbs = ml.baseline_spam((K + 1) * S / 16, 1.0, rng, 0.01)   # same draws as sweep_noise.py
    q0 = np.concatenate([ml.q_of(ml.linear_estimate(Y, seq, levels)), Y[0, :ml.n]])
    q, _ = ml.ml_fit(Y, seq, levels, S, q0)
    th, ga = ml.params_from_q(q)
    e_ml = ml.rel_errs(q)
    pf, rf = P.project_cvxpy(q); _, gaf = ml.MOD.unpack(pf)
    ps, rs = P.project_support_cvxpy(q); ths, gas = ml.MOD.unpack(ps)
    cert = P.project_support_pspmi(q, solver="SCS", eps=1e-9, max_iters=200000).value if r < 5 else np.nan
    # error of (A, beta) expected from the CRB, in the norm of Theorem 1
    Fi = ml.fisher(seq, levels, S, x0); C = np.linalg.inv(Fi)[:ml.NA, :ml.NA]
    expect = np.trace(np.diag(P.W) @ C @ np.diag(P.W))
    gn = np.linalg.norm(ml.ga_true)
    # the same support + positivity projection applied to the baselines
    pb, _ = P.project_support_cvxpy(qb); thb, gab = ml.MOD.unpack(pb)
    pbs, _ = P.project_support_cvxpy(qbs); thbs, gabs = ml.MOD.unpack(pbs)
    eb, ebs = ml.rel_errs(qb), ml.rel_errs(qbs)
    # fixed preparation error for the single-preparation protocol: depolarized initial state, separate rng
    if name == "drive2":
        rng2 = np.random.default_rng([9, r, int(np.log10(S))])
        x0d = x0.copy(); x0d[:ml.n] *= 0.99
        Yd = ml.measure(ml.simulate(seq, x0d), S, rng2)
        qd0 = np.concatenate([ml.q_of(ml.linear_estimate(Yd, seq, levels)), Yd[0, :ml.n]])
        qd, _ = ml.ml_fit(Yd, seq, levels, S, qd0); edep = ml.rel_errs(qd)
        pd, _ = P.project_support_cvxpy(qd); thd, gad = ml.MOD.unpack(pd)
        edep = (*edep, np.linalg.norm(thd - ml.th_true) / np.linalg.norm(ml.th_true), np.linalg.norm(gad - ml.ga_true) / gn)
    else:
        edep = (np.nan,) * 4
    rows.append([e_ml[0], e_ml[1], np.linalg.eigvalsh(ga).min(), np.linalg.norm(gaf - ml.ga_true) / gn,
                 np.linalg.norm(ths - ml.th_true) / np.linalg.norm(ml.th_true), np.linalg.norm(gas - ml.ga_true) / gn, rf, rs, cert, expect,
                 eb[0], eb[1], np.linalg.norm(thb - ml.th_true) / np.linalg.norm(ml.th_true), np.linalg.norm(gab - ml.ga_true) / gn,
                 ebs[0], ebs[1], np.linalg.norm(thbs - ml.th_true) / np.linalg.norm(ml.th_true), np.linalg.norm(gabs - ml.ga_true) / gn,
                 *edep])
    print(r, np.round(rows[-1], 5), flush=True)
rows = np.array(rows)
np.save(f"data/k800_{name}_S{int(S)}.npy", rows)
med = np.nanmedian(rows, axis=0)
lab = ["ML th", "ML ga", "min eig", "PSD ga", "supp th", "supp ga", "resid full", "resid supp", "cert", "expected",
       "base th", "base ga", "base supp th", "base supp ga", "spam th", "spam ga", "spam supp th", "spam supp ga", "dep th", "dep ga", "dep supp th", "dep supp ga"]
print("MEDIAN", name, S, " | ".join(f"{a} {b:.3e}" for a, b in zip(lab, med)), "| frac neg eig", np.mean(rows[:, 2] < 0))
