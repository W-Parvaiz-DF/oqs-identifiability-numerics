"""Independent check of width.py for pure sigma_x noise, without linearization and with its own GKSL code: the largest distance along D of
physical parameters (gamma' = L L^dagger) whose samples differ from the exact ones by at most one standard deviation in total."""
import numpy as np, qubit_model as Q
from scipy.linalg import expm
from scipy.optimize import minimize
X=np.array([[0,1],[1,0]],complex)/2**.5;Y=np.array([[0,-1j],[1j,0]])/2**.5;Z=np.diag([1.,-1]).astype(complex)/2**.5;F=[X,Y,Z]
def aug(th,ga):
    H=sum(a*f for a,f in zip(th,F));K=sum(ga[j,k]*F[k]@F[j] for j in range(3) for k in range(3));A=np.zeros((4,4))
    L=lambda r:-1j*(H@r-r@H)-.5*(K@r+r@K)+sum(ga[j,k]*F[j]@r@F[k] for j in range(3) for k in range(3))
    for k in range(3): A[:3,k]=[np.trace(f@L(F[k])).real for f in F]
    A[:3,3]=[np.trace(f@L(np.eye(2)/2)).real for f in F];return A
def samples(th,ga,b):
    P=expm(aug(th,ga)*.5);x=np.append(b,1.);o=[x[:3]]
    for _ in range(40): x=P@x;o.append(x[:3])
    return np.array(o)
th0=np.array([0,0,1/2**.5]);g0=np.diag([.1,0,0]).astype(complex);b0=np.array([1/2**.5,0,0]);x0=samples(th0,g0,b0)
m=Q.m;p0=m.coords(th0,g0);D=Q.null_space(np.stack([B@Q.reach_space(m.Atilde(p0),[],Q.b) for B in m.basis],-1).reshape(-1,m.dim))
from width import largest_distance
for S in (1e6,1e8):
    w=largest_distance(g0,S,-.25)
    sg=np.sqrt(np.maximum(1-2*x0**2,1/S)/(2*S))
    def un(z):
        L=np.zeros((3,3),complex);L[np.tril_indices(3)]=z[3:9]*np.array([1,S**-.25,S**-.25,S**-.25,S**-.25,S**-.25]);L[1,0]+=1j*z[9]*S**-.25;L[2,0]+=1j*z[10]*S**-.25;L[2,1]+=1j*z[11]*S**-.25;L[0,0]+=.1**.5
        return th0+z[:3]*S**-.25,L@L.conj().T,b0+z[12:15]*S**-.5
    def parts(z):
        th,ga,b=un(z);d=m.coords(th,ga)-p0;return np.linalg.norm(D.T@d),np.linalg.norm((samples(th,ga,b)-x0)/sg)
    best=0
    for r in range(12):
        z0=np.random.default_rng(r).normal(size=15)*.2
        s=minimize(lambda z:-parts(z)[0]/w,z0,constraints=[dict(type="ineq",fun=lambda z:1-parts(z)[1]**2)],method="SLSQP",options=dict(maxiter=400,ftol=1e-10))
        a,e=parts(s.x)
        if e<1.001: best=max(best,a)
    print(f"S={S:.0e}: largest distance along D {best:.3e}; width.py {w:.3e}",flush=True)
