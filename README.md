# Identifiability numerics: driven two-qubit system

<<<<<<< HEAD
Code for the numerical example of
*Identifiability of Driven and Undriven Lindblad Dynamics from Sampled Data*
(W. Parvaiz, J. Aspman, A. Wodecki, G. Korpas, J. Marecek), arXiv:2501.05270.

"Extended version" below means the arXiv paper (Sec. V, Figs. 1–3); "short version" means the shorter
journal version, whose single results figure is `fig_results.pdf`.
=======
Code for the numerical example (Sec. V, Figs. 1–2) of
*Identifiability of Driven and Undriven Lindblad Dynamics from Sampled Data*
(W. Parvaiz, J. Aspman, A. Wodecki, G. Korpas, J. Marecek), arXiv:2501.05270.

>>>>>>> ff8cea9c2419592d32870342c3d38864e2f55676

Two coupled qubits with local decay, excitation and dephasing are probed with σx pulses and full state
tomography at uniformly spaced times. From the samples the code

1. estimates the system matrix, by least squares and a matrix logarithm or by maximum likelihood (ML);
2. reconstructs the Hamiltonian parameters θ and the Kossakowski matrix γ with M⁻¹;
3. compares the errors with the Cramér–Rao bound (CRB) and with process tomography at the same number of shots;
4. tests identifiability of physical parameters (γ ⪰ 0) with a rank test and a semidefinite program.

## Install

```bash
pip install -r requirements.txt
```

This also installs [pysparsepmi](https://github.com/jmarecek/pysparsepmi) from GitHub, so `git` must be available.
Only `positivity.py`, `final_k800.py`, `check_proj.py` and `theorem4/` need more than numpy, scipy and matplotlib.

Run every script from the root of the repository, e.g. `python theorem4/run_theorem4.py`. Figures are written to the
current folder; `figures/` holds the versions used in the papers, and `data/` the saved results they are drawn from.

## Files

**Model (used by everything else)**

| File | Purpose |
| --- | --- |
| `two_qubit_sampling.py` | Model, structure constants and M, pulses, simulation, shot noise, least-squares estimator, sweep. Running it gives quick-look figures. |
| `gksl.py` | General conversion between (θ, γ) and the coherence-vector system, reachable subspace, null space. |

**Least-squares estimator: Figs. 1–2 of the extended version**

| File | Purpose | Time |
| --- | --- | --- |
| `paper_figures.py` | `fig1_controls` and `fig2_shots`. Results are cached in `paper_data.npz`; delete it to recompute. | 1 min |
| `compute_pp.py` | The driven \|++⟩ curves of Fig. 2 → `data/pp_data.npz`. | 1 min |
| `log_branch_stats.py` | How often the noisy one-step maps have no real principal logarithm. | 1 min |
| `kstar_any.py` | K\* when one setting, or every setting, must have full-rank data. | seconds |
| `diag_conditioning.py` | Smallest singular values of the data and the conditioning of the logarithm. | seconds |

**Maximum likelihood, CRB, baseline and positivity: Fig. 3 of the extended version, figure of the short version**

| File | Purpose | Time |
| --- | --- | --- |
| `ml.py` | ML fit with exact Jacobians, Fisher information and CRB, process-tomography baseline. | module |
| `positivity.py` | Projection onto γ ⪰ 0, in general and with the known support of γ (cvxpy and pysparsepmi). | module |
| `sweep_free.py` | Exact data: errors and K\* → `data/free.npz`. | under 1 min |
| `sweep_noise.py PROTOCOL` | Shot noise: ML, CRB and baseline → `data/noise_PROTOCOL.npz`. `PROTOCOL` is `autopp` (undriven \|++⟩), `drive2` (both drives, \|00⟩) or `drive2pp` (both drives, \|++⟩). | 6–20 min |
| `final_k800.py PROTOCOL SHOTS` | K = 800: positivity step and preparation error → `data/k800_*.npy`. Used with `drive2 1e6`, `drive2 1e4` and `drive2pp 1e6`. | 1–3 min |
| `rmse_vs_crb.py` | Root-mean-square ML error against √CRB, from the saved sweeps. | seconds |
| `baseline_checks.py` | Baseline against evolution time and preparation error. | seconds |
| `check_proj.py` | Why the projection can raise the γ error of a biased estimate. | seconds |
| `fig_results.py` | `fig_results`, the figure of the short version. | seconds |
| `fig_ext_ml.py` | `fig3_ml`, Fig. 3 of the extended version. | seconds |

**Physical parameters (`theorem4/`; numbering of the short version)**

| File | Purpose |
| --- | --- |
| `theorem4.py` | The test: a rank condition on the kernel of γ, then a semidefinite program. |
| `run_theorem4.py` | The qubit example and the two-qubit model from several initial states. |
| `verify_0p.py` | Undriven \|0+⟩: a second physical parameter set with the same trajectory. |
| `check_support.py` | The same question when the support of γ is known. |
| `scan.py` | All 36 products of Pauli eigenstates. |

**Checks of the proofs (`checks/`)**

| File | Purpose |
| --- | --- |
| `kappa.py` | Singular values and condition number of M for N = 2, 3, 4. |
| `checks_theorem1.py` | Norm identities in the proof of Theorem 1. |
| `checks_spectral_bound.py` | Eigenvalue bound for each pulse setting. |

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

  Then average over settings and compute (θ, γ) = M⁻¹(A, β). `sweep_free.py` uses only the settings whose data have full
  rank.
- **ML estimator.** The model output is fitted to all samples at once, over the generator (240 parameters) and the
  initial state (15), with weights from the shot-noise variance. Levenberg–Marquardt starts from the least-squares
  estimate. No logarithm is taken.
- **Baseline.** 16 known product states evolve without control for τ = 1 and are measured by full tomography, with
  (K + 1)S/16 shots per expectation value, so that the total number of shots matches the single-trajectory experiment.
  A variant depolarizes each preparation by an unmodelled 1%.
- **K\*.** The first K at which the data have rank 16, with singular values below 1e-9 treated as zero; median over 50
  pulse sequences. Figs. 1–2 of the extended version require this of every setting, the short version of one setting.
- **Statistics.** Median and interquartile range over 50 pulse sequences per K (least squares, exact data) or 20
  realizations (ML).

## Reproducibility

All randomness comes from `numpy.random.default_rng` with fixed seeds, set in each script. Rerunning the scripts from a clean install
on the same machine reproduces every file in `data/` to rounding error; other package versions or linear-algebra
libraries can change the last digits. Fonts in the figures depend on those installed on the system.

Tested with Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11, cvxpy 1.10, clarabel 0.11, scs 3.4 and pysparsepmi 0.1.0
(the commit pinned in `requirements.txt`).

## Citation

If you use this code, please cite the paper (arXiv:2501.05270).
