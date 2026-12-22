"""Numerical checks of the norm identities used in the proof of Theorem 1 (random theta, gamma; N = 2, 3, 4)."""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from kappa import ggm, gen, herm_basis
rng=np.random.default_rng(1)
# 1. ||L||_HS^2 formula and ||t||_HS^2
for N in [2,3,4]:
    F=ggm(N); n=len(F); I=np.eye(N)
    th=rng.normal(size=n); X=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); ga=(X+X.conj().T)/2
    L=gen(F,th,ga,N)
    B=[I/np.sqrt(N)]+F
    Lm=np.array([[np.trace(B[a]@L(B[b])) for b in range(N*N)] for a in range(N*N)])
    K=sum(ga[j,k]*F[k]@F[j] for j in range(n) for k in range(n))
    t=np.array([np.trace(F[a]@K) for a in range(n)])
    pred=2*N*th@th+np.linalg.norm(ga)**2+np.trace(ga).real**2+(N/2)*np.sum(t.real**2)
    W=np.array([[np.trace(F[a]@F[k]@F[j]) for j in range(n) for k in range(n)] for a in range(n)])
    print(f"N={N}: |L|^2 {np.linalg.norm(Lm)**2:.6f} pred {pred:.6f}  max|Im t| {np.abs(t.imag).max():.1e}  |t|_HS^2 {np.sum(np.abs(W)**2):.4f} vs (n^2-n)/N {(n*n-n)/N:.4f}")
# 2. qubit normalisation: A^(D) diagonal for diagonal gamma, basis sigma/sqrt2
F=ggm(2); N=2  # ggm(2): [X/sqrt2, Y/sqrt2, Z/sqrt2]
for i in range(3):
    ga=np.zeros((3,3),complex); ga[i,i]=1
    L=gen(F,np.zeros(3),ga,2)
    A=np.array([[np.trace(F[j]@L(F[k])).real for k in range(3)] for j in range(3)])
    print("gamma_",i,"-> diag A", np.round(np.diag(A),3))
