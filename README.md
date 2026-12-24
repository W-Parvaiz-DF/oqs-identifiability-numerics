# Identifiability numerics: driven two-qubit system

Code for the numerical examples of
*Identifiability of Driven and Undriven Lindblad Dynamics from Sampled Data*
(W. Parvaiz, J. Aspman, A. Wodecki, G. Korpas, J. Mareček).

- **Extended version:** arXiv:2501.05270, Sec. V, Figs. 1–3.
- **Short version:** the journal version, Sec. 5, whose only figure is `fig_results.pdf`.

Two coupled qubits with local decay, excitation and dephasing are probed with σx pulses and full state tomography at
uniformly spaced times. From the samples the code

1. estimates the Hamiltonian parameters θ and the Kossakowski matrix γ, by least squares and a matrix logarithm or by
   maximum likelihood (ML), with all 240 parameters free, with γ ⪰ 0 imposed, or with the known support of γ (33 parameters);
2. does so with known, estimated or entirely unknown pulses;
3. compares the errors with the Cramér–Rao bound (CRB) and with process tomography at the same number of preparations;
4. tests identifiability of physical parameters (γ ⪰ 0) with a rank test and a semidefinite program.

## Install

```bash
pip install -r requirements.txt
```

This also installs [pysparsepmi](https://github.com/jmarecek/pysparsepmi) from GitHub, so `git` must be available.
Only `positive.py`, `projection.py`, `theorem4/` and `proposition6/` need more than numpy, scipy and matplotlib.

Run every script from the root of the repository, e.g. `python theorem4/run_theorem4.py`. Figures are written to the
current folder; `figures/` holds the versions used in the papers, and `data/` the saved results they are drawn from.
Setting `OPENBLAS_NUM_THREADS=1` makes the sweeps faster.

## Files

**Model (used by everything else)**

| File | Purpose |
| --- | --- |
| `two_qubit_sampling.py` | Model, pulses, simulation, shot noise, least-squares estimator. Running it gives quick-look figures. |
| `gksl.py` | General conversion between (θ, γ) and the coherence-vector system, reachable subspace, null space. |
| `ml.py` | Parameter vectors, shot noise, linear estimates, input states of the tomography baseline. |
| `fits.py` | ML fits with exact Jacobians and their CRBs: trajectories (pulse amplitudes known or fitted) and tomography (input states known or measured), free or with known support. |
| `runs.py` | ML fit that uses only the intervals without a pulse and needs no model of the pulses. |

**Least-squares estimator: Figs. 1–2 of the extended version**

| File | Purpose | Time |
| --- | --- | --- |
| `paper_figures.py` | `fig1_controls` and `fig2_shots`. Results are cached in `paper_data.npz`; delete it to recompute. | 1 min |
| `compute_pp.py` | The driven \|++⟩ curves of Fig. 2 → `data/pp_data.npz`. | 1 min |
| `log_branch_stats.py` | How often the noisy one-step maps have no real principal logarithm. | 1 min |
| `sweep_free.py` | Exact data, using only settings with full-rank data: errors and K\* → `data/free.npz`. | under 1 min |
| `kstar_any.py` | K\* when one setting, or every setting, must have full-rank data. | seconds |
| `diag_conditioning.py` | Smallest singular values of the data and the conditioning of the logarithm. | seconds |

**Maximum likelihood and tomography: Fig. 3 and Tables I and II of the extended version, Fig. 1 and Table 1 of the short version**

| File | Purpose | Time |
| --- | --- | --- |
| `sweep.py PROTOCOL SHOTS` | Fits and CRBs against K → `data/sweep_*.npz`. Used with `undriven 1e6`, `driven 1e6`, `driven 1e4`, `tomography 1e6` and `tomography 1e4`. | 2–40 min each |
| `restart.py driven 1e6` | After `sweep.py driven 1e6`: repeats the few fits that stopped at a local minimum → `data/final_*.npz`. | seconds |
| `sweep_runs.py SHOTS` | Fit to the intervals without a pulse (`1e6` and `1e4`). | 3 min each |
| `positive.py PROTOCOL K SHOTS REPS` | The same fits with γ ⪰ 0 imposed in the fit (all parameters free), by Gauss–Newton steps with a semidefinite constraint → `data/positive_*.npz`. With `--starts` it also starts from the true parameters, to check that the result does not depend on the start. The saved files list all combinations used. | 1–15 min each |
| `print_results.py` | The tables, from the saved data. | seconds |
| `fig_results.py`, `fig_ext_ml.py` | The figure of the short version, and Fig. 3 of the extended version. | seconds |
| `undriven_support.py` | The one case that the sweeps do not cover: undriven, known support, S = 1e4. | 1 min |
| `robust.py` | Bias from drift, rise time, timing jitter and a tilted drive axis; output in `data/robust.txt`. | 20 min |
| `readout.py` | Bias of every protocol from an uncalibrated readout error; output in `data/readout.txt`. | 10 min |
| `design.py` | Cramér–Rao bounds of the driven protocol over pulse amplitude, segment length, sampling interval and K; output in `data/design.txt`. | 5 min |
| `fixed_budget.py` | Best K at a fixed number of preparations. | 4 min |
| `tomography_time.py` | Tomography against its evolution time, and with two or three times. | 1 min |
| `dropped_intervals.py` | Fit without pulses against the number of intervals dropped after each pulse. | 3 min |
| `projection.py`, `positivity.py` | Positivity imposed after estimation, with a certified optimal value from pysparsepmi. | 5 min |

**Physical parameters: Theorem 4 of the short version, Result 3 of the extended version (`theorem4/`)**

| File | Purpose |
| --- | --- |
| `theorem4.py` | The test: a rank condition on the kernel of γ, then a semidefinite program. The decision is made by `decide.py`. |
| `decide.py` | Decides both conditions by reducing the cone step by step, without comparing a solver value with zero. Also returns the number of steps k of Proposition 6. |
| `run_theorem4.py` | The qubit example and the two-qubit model from several initial states. |
| `verify_0p.py` | Undriven \|0+⟩: a second physical parameter set with the same trajectory. |
| `check_support.py` | The same question when the support of γ is known. |
| `scan.py` | All 36 products of Pauli eigenstates, with the margin of every decision (3 min). |
| `exact_ranks.py` | Ranks of the reachability matrices in rational arithmetic, for the same 36 states. |
| `exact_theorem4.py` | The dimensions in Theorem 4 in rational arithmetic (3 min). |

**Effect of noise when only positivity ensures identifiability: Proposition 6 of the short version, Result 4 of the extended version (`proposition6/`)**

| File | Purpose |
| --- | --- |
| `exact_family.py` | The exact calculation that attains S^(−1/4) for σx noise. |
| `width.py` | The test without a rank decision, on one qubit: the largest projection onto 𝒟 of the physical parameters within the shot noise falls as S^(−1/2) or as S^(−1/4). |
| `check_width.py` | The same distances without linearization, with separate GKSL code (4 min). |
| `slowest_rate.py` | 1,800 one-qubit models: identifiability and the number of steps k (3 min). With `--rates`, also the rate itself for every model that is identifiable only through positivity. |
| `constrained_ml.py` | Fits with γ ⪰ 0 to simulated shot noise: the error falls as S^(−1/2) for γ = 0 and as S^(−1/4) for σx noise (15 min). |
| `off_boundary.py` | The ambiguity when γ is moved off the boundary of the cone by η is √(5aη). |
| `qubit_model.py` | The one-qubit model used by the scripts in this folder. |

**Checks of the proofs (`checks/`)**

| File | Purpose |
| --- | --- |
| `kappa.py` | Singular values and condition number of M for N = 2, 3, 4. |
| `checks_theorem1.py` | Norm identities in the proof of Theorem 1. |
| `checks_theorem2.py` | Remarks on Theorem 2: controls that give full rank for all parameters, aliasing with known controls, the error bound for the one-step map, and why unknown controls need undriven intervals. |
| `checks_eigenvalue_bound.py` | The bound \|Im λ\| ≤ Δ_H + (1 − 1/N)‖Im γ‖₁ on 1,200 random systems and on the example. |
| `check_one_qubit.py` | The proof that one qubit never needs more than one step (k ≤ 1). |
| `check_unknown_controls.py` | One driven trajectory determines the parameters and both control Hamiltonians. Uses its own GKSL code. |

## Model and protocol

- **Model.** The Hamiltonian is written in a frame rotating at the drive frequency, so ω_k are detunings.
  - Units of ω₁: ω₂ = 1.3, δ = 0.2.
  - Qubit 1: (g⁻, g⁺, gᶻ) = (0.05, 0.01, 0.02). Qubit 2: (0.03, 0.02, 0.04).
- **Initial state and drives.** The initial state is |00⟩ or |++⟩. The drives are H_k = σx on qubit k.
- **Pulses.**
  - Amplitude 1, with at most one drive on at a time.
  - The setting (off, drive 1 or drive 2) is drawn uniformly at random for consecutive segments of 1–5 sampling intervals.
  - Sampling interval Δt = 0.5. Pulses switch only at sampling times.
- **Measurement.** Each of the 15 Pauli expectation values is estimated from S shots (binomial noise), with a fresh
  preparation per time point.
- **Least-squares estimator**, for each pulse setting:
  1. Least squares for the one-step map. Below full rank this is the minimum-norm update Φ = 1 + (X₊ − X₋)X₋⁺, which
     acts as the identity on directions not yet reached.
  2. Principal matrix logarithm. If Φ has eigenvalues on the negative real axis, the logarithm is complex and its real
     part is used.
  3. Subtract the known drive term.

  Then average over settings and compute (θ, γ) = M⁻¹(A, β).
- **ML estimator.** The model output is fitted to all samples at once, with weights from the shot-noise variance.
  - Unknowns: the initial state (15), the two pulse amplitudes if the system is driven, and either all 240 entries of (θ, γ)
    ("free") or θ and the two 3×3 blocks of γ ("blocks", 33 parameters). `positive.py` fits all 240 entries subject to γ ⪰ 0.
  - Levenberg–Marquardt starts from the least-squares estimate, and from other starting points if the residual exceeds the
    noise.
  - The simulated amplitudes are 1% higher than the nominal ones that the fit starts from.
- **Fit without pulses.** Only the runs of intervals without a pulse are used, each with its own unknown initial state and
  without the first interval after a pulse. The simulated pulses have exponential edges with time constant 0.05 Δt.
- **Tomography.** 16 product states evolve without control for τ = 1. They are known, or unknown and measured with half of the
  budget. The total number of preparations, 15(K + 1)S, is the same as for a trajectory.
- **K\*.** The first K at which the data have rank 16, with singular values below 1e-9 treated as zero; median over 50
  pulse sequences. Figs. 1–2 of the extended version require this of every setting, the short version of one setting.
- **Statistics.** 50 realizations per point. Least squares and exact data: median and interquartile range. ML and tomography:
  root-mean-square error.

## Reproducibility

All randomness comes from `numpy.random.default_rng` with fixed seeds, set in each script. Rerunning the scripts from a clean install
on the same machine reproduces every file in `data/` to rounding error; other package versions or linear-algebra
libraries can change the last digits. Fonts in the figures depend on those installed on the system.

Tested with Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11, cvxpy 1.10, clarabel 0.11, scs 3.4 and pysparsepmi 0.1.0
(the commit pinned in `requirements.txt`).

## Changes in v1.2

- `positive.py`: fits with γ ⪰ 0 imposed in the fit, for every protocol. Figures and tables updated; the figure of the short version shows θ and γ,
  for S = 10⁶ and 10⁴.
- `theorem4/decide.py`: the test of Theorem 4 no longer compares a solver value with zero. The old comparison missed 40 of the 1,800 one-qubit models
  (pure amplitude damping): 182, not 142, are identifiable only through positivity. The results for two qubits do not change.
- New: `readout.py`, `design.py`, `undriven_support.py`, `dropped_intervals.py`, `proposition6/exact_family.py`, `constrained_ml.py` and `off_boundary.py`,
  `checks/checks_theorem2.py` and `check_one_qubit.py`; tomography at several evolution times; sharper eigenvalue bound.

## Changes in v1.1

- New estimators and comparisons: known support of γ, estimated or unknown pulses, tomography that measures its input states, model
  errors, fixed budget. They replace the earlier maximum-likelihood sweeps and the comparison with a 1% preparation error.
- New: `theorem4/`, `proposition6/` and `checks/`.
- `gksl.reach_space` uses a tolerance of 1e-6. The earlier 1e-9 let rounding errors grow and gave wrong ranks for some initial
  states; the new values agree with exact arithmetic (`theorem4/exact_ranks.py`).

## Citation

If you use this code, please cite the paper (arXiv:2501.05270).
