"""Eigenvalue bound |Im lambda| <= Delta_H + (1 - 1/N) ||Im gamma||_1: random systems with N = 2, 3, 4 (Hermitian and physical gamma) and each pulse
setting of the example. "old" is the weaker bound with ||gamma||_1."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))      # shared modules in the repo root
import numpy as np, itertools
from scipy.linalg import eigvals
def ggm(N):
    B=[]
    for j in range(N):
        for k in range(j+1,N):
            E=np.zeros((N,N),complex);E[j,k]=E[k,j]=1;B.append(E/np.sqrt(2));E=np.zeros((N,N),complex);E[j,k]=-1j;E[k,j]=1j;B.append(E/np.sqrt(2))
    for l in range(1,N):
        D=np.zeros((N,N),complex);D[:l,:l]=np.eye(l);D[l,l]=-l;B.append(D/np.sqrt(l*(l+1)))
    return np.array(B)
rng=np.random.default_rng(0)
def liou(H,ga,F):
    N=len(H);I=np.eye(N);K=np.einsum('jk,kab,jbc->ac',ga,F,F)
    return -1j*(np.kron(I,H)-np.kron(H.T,I))+np.einsum('jk,kab,jcd->bcad',ga,F,F).reshape(N*N,N*N) - .5*(np.kron(I,K)+np.kron(K.T,I))
for N in (2,3,4):
    F=ggm(N);n=len(F);r1=r2=0;viol=0
    for t in range(400):
        X=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        if t%2: ga=(X+X.conj().T)/2*rng.uniform(0,2)                      # Hermitian, indefinite
        else: Y=X[:,:rng.integers(1,n+1)]; ga=Y@Y.conj().T/n              # physical, low rank
        H=np.einsum('j,jab',rng.normal(size=n)*rng.uniform(0,2),F);e=np.linalg.eigvalsh(H);L=liou(H,ga,F)
        # check L against the definition on a random matrix
        if t<3:
            R=rng.normal(size=(N,N))+0j;K=np.einsum('jk,kab,jbc->ac',ga,F,F);d=-1j*(H@R-R@H)+np.einsum('jk,jab,bc,kcd->ad',ga,F,R,F)-.5*(K@R+R@K);assert np.allclose((L@R.T.ravel()).reshape(N,N).T,d)
        im=np.abs(eigvals(L).imag).max();new=e[-1]-e[0]+(1-1/N)*np.abs(np.linalg.eigvalsh(1j*ga.imag)).sum();old=e[-1]-e[0]+np.abs(np.linalg.eigvalsh(ga)).sum()
        viol+=im>new+1e-9;r1=max(r1,im/new);r2=max(r2,im/old)
    print(f"N={N}: violations {viol}/400, largest |Im|/bound: new {r1:.3f}, old {r2:.3f}")
import ml
g=ml.ga_true;ns=np.abs(np.linalg.eigvalsh(1j*g.imag)).sum()
for c,Hd in enumerate([0]+ml.tqs.H_DRIVE):
    e=np.linalg.eigvalsh(ml.tqs.H0+Hd);print(f"example, setting {c}: old {(e[-1]-e[0]+np.trace(g).real)*.5:.3f} new {(e[-1]-e[0]+.75*ns)*.5:.3f} true {np.abs(np.linalg.eigvals(ml.tqs.GEN[c]).imag).max()*.5:.3f}")
