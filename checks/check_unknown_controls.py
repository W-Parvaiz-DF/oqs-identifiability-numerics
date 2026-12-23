"""Independent check with its own GKSL code: one exact driven trajectory determines (theta, gamma) and both unknown control Hamiltonians
(Corollary 5 of the short version). Also prints the eigenvalues of the 3x3 blocks of gamma, which are positive definite."""
import numpy as np, itertools
from scipy.linalg import expm, logm
P=[np.eye(2),np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1]).astype(complex)]
F=[np.kron(P[a],P[b])/2 for a,b in itertools.product(range(4),repeat=2) if a or b]; n=15; I4=np.eye(4)
sm=np.array([[0,0],[1,0]],complex); sp=sm.T
def gen(H,J):
    def L(r): return -1j*(H@r-r@H)+sum(g*(A@r@A.conj().T-.5*(A.conj().T@A@r+r@A.conj().T@A)) for g,A in J)
    A=np.zeros((16,16)); A[:15,:15]=[[np.trace(F[j]@L(F[k])).real for k in range(15)] for j in range(15)]; A[:15,15]=[np.trace(F[j]@L(I4/4)).real for j in range(15)]; return A
k=lambda A,q: np.kron(A,P[0]) if q==0 else np.kron(P[0],A)
H0=.5*k(P[3],0)+.65*k(P[3],1)+.2*(k(sp,0)@k(sm,1)+k(sm,0)@k(sp,1))
J=[]
for q,(gm,gp,gz) in enumerate([(.05,.01,.02),(.03,.02,.04)]): J+=[(2*gm,k(sm,q)),(2*gp,k(sp,q)),(gz/2,k(P[3],q))]
rng=np.random.default_rng(0); Hd=[]
for q in range(2):
    a=rng.normal(size=3); a/=np.linalg.norm(a); Hd.append(1.07*sum(x*k(P[i+1],q) for i,x in enumerate(a))+.1*np.kron(P[1],P[3]))       # arbitrary, "unknown" controls
A=[gen(H0,J),gen(H0+Hd[0],J),gen(H0+Hd[1],J)]; dt=.5
print("strip condition:",[round(np.abs(np.linalg.eigvals(a).imag).max()*dt,2) for a in A],"< pi")
r0=np.zeros((4,4)); r0[0,0]=1; x=np.array([np.trace(f@r0).real for f in F]+[1.])
seq=[]; 
while len(seq)<120: seq+=[int(rng.integers(3))]*int(rng.integers(1,4))
X=[x]
for c in seq: X.append(expm(A[c]*dt)@X[-1])
X=np.array(X).T; seq=np.array(seq); est=[]
for c in range(3):
    i=np.flatnonzero(seq==c); est.append(logm(X[:,i+1]@np.linalg.pinv(X[:,i])).real/dt); print(f"setting {c}: {len(i)} intervals, rank {np.linalg.matrix_rank(X[:,i],tol=1e-9)}, error of the generator {np.abs(est[c]-A[c]).max():.1e}")
# recover H_k from the difference, without having used it
for q in range(2):
    D=est[q+1]-est[0]; M=np.array([gen(f,[])[:15,:15].ravel() for f in F]).T; h=np.linalg.lstsq(M,D[:15,:15].ravel(),rcond=None)[0]
    print(f"H_{q+1} recovered, error {np.linalg.norm(sum(a*f for a,f in zip(h,F))-(Hd[q]-np.trace(Hd[q])/4*I4)):.1e}")
g=np.zeros((15,15),complex)
for r,Aj in J: c=np.array([np.trace(f@Aj) for f in F]); g+=r*np.outer(c,c.conj())
b=[[i for i,f in enumerate(F) if any(np.allclose(f,k(P[a],q)/2) for a in (1,2,3))] for q in range(2)]
print("blocks:",[np.linalg.eigvalsh(g[np.ix_(z,z)]).round(3).tolist() for z in b],"rank gamma",np.linalg.matrix_rank(g,tol=1e-10))
