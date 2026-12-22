"""Two-qubit example: rank from random pure states without dissipation, and the eigenvalue bound
|Im lambda| <= (spread of H) + Tr(gamma), times dt, for every pulse setting."""
import numpy as np, warnings, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
warnings.filterwarnings("ignore")
import two_qubit_sampling as tqs
N, n = 4, 15
rng=np.random.default_rng(3)
# closed-system augmented generator (gamma = 0)
def aug_closed(H):
    At=np.zeros((n+1,n+1))
    for k in range(n):
        At[:n,k]=[np.trace(Fj@(-1j*(H@tqs.F[k]-tqs.F[k]@H))).real for Fj in tqs.F]
    return At
A0c=aug_closed(tqs.H0)
ranks=[]
for _ in range(20):
    psi=rng.normal(size=4)+1j*rng.normal(size=4); psi/=np.linalg.norm(psi)
    b=np.append([np.trace(f@np.outer(psi,psi.conj())).real for f in tqs.F],1.0)
    Kr=np.column_stack([np.linalg.matrix_power(A0c,k)@b for k in range(n+1)])
    s=np.linalg.svd(Kr,compute_uv=False); ranks.append(int(np.sum(s>1e-9*s[0])))
print("closed-system Krylov ranks (random pure states):", sorted(set(ranks)))
print("multiplicity of eigenvalue 0 of closed A~:", int(np.sum(np.abs(np.linalg.eigvals(A0c))<1e-9)))
# spectral bounds per setting
gam_trace = sum(2*(gm+gp)*2 + 2*gz for (gm,gp,gz) in [(0.05,0.01,0.02),(0.03,0.02,0.04)])
Hs=[tqs.H0]+[tqs.H0+tqs.ALPHA*h for h in tqs.H_DRIVE]
for c,(H,G) in enumerate(zip(Hs,tqs.GEN)):
    E=np.linalg.eigvalsh(H); spread=E.max()-E.min()
    lam=np.linalg.eigvals(G)
    print(f"setting {c}: spread={spread:.4f} bound (spread+Tr)dt={(spread+gam_trace)*tqs.DT:.4f} true max|Im|dt={np.abs(lam.imag).max()*tqs.DT:.4f}")
print("Tr gamma =", gam_trace, " pi/2.06 =", np.pi/2.06)
