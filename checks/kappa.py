"""Theorem 1: singular values of the parametrization M for N = 2, 3, 4, unweighted and in the generator norm
||(A, beta)||^2 = ||A||_F^2 + N ||beta||^2, in which the condition number is N."""
import numpy as np
def ggm(N):
    """Orthonormal generalized Gell-Mann basis of traceless Hermitian NxN (Tr FjFk = delta)."""
    B=[]
    for j in range(N):
        for k in range(j+1,N):
            E=np.zeros((N,N),complex); E[j,k]=E[k,j]=1; B.append(E/np.sqrt(2))
            E=np.zeros((N,N),complex); E[j,k]=-1j; E[k,j]=1j; B.append(E/np.sqrt(2))
    for l in range(1,N):
        D=np.zeros((N,N),complex); D[:l,:l]=np.eye(l); D[l,l]=-l; B.append(D/np.sqrt(l*(l+1)))
    return B
def gen(F,theta,gamma,N):
    H=sum(t*f for t,f in zip(theta,F))
    def L(r):
        out=-1j*(H@r-r@H)
        for j in range(len(F)):
            for k in range(len(F)):
                if gamma[j,k]!=0:
                    out+=gamma[j,k]*(F[j]@r@F[k]-0.5*(F[k]@F[j]@r+r@F[k]@F[j]))
        return out
    return L
def herm_basis(n):
    B=[]
    for j in range(n):
        E=np.zeros((n,n),complex); E[j,j]=1; B.append(E)
    for j in range(n):
        for k in range(j+1,n):
            E=np.zeros((n,n),complex); E[j,k]=E[k,j]=1/np.sqrt(2); B.append(E)
            E=np.zeros((n,n),complex); E[j,k]=-1j/np.sqrt(2); E[k,j]=1j/np.sqrt(2); B.append(E)
    return B
for N in [2,3,4]:
    F=ggm(N); n=len(F); I=np.eye(N)
    cols=[]
    params=[('t',i) for i in range(n)]+[('g',G) for G in herm_basis(n)]
    for kind,p in params:
        th=np.zeros(n); ga=np.zeros((n,n),complex)
        if kind=='t': th[p]=1
        else: ga=p
        L=gen(F,th,ga,N)
        A=np.array([[np.trace(F[j]@L(F[k])) for k in range(n)] for j in range(n)])
        b=np.array([np.trace(F[j]@L(I/N)) for j in range(n)])
        assert np.abs(A.imag).max()<1e-12 and np.abs(b.imag).max()<1e-12
        cols.append(np.concatenate([A.real.ravel(), b.real]))
    M=np.array(cols).T
    W=np.concatenate([np.ones(n*n), np.sqrt(N)*np.ones(n)])
    s=np.linalg.svd(M,compute_uv=False); sw=np.linalg.svd(W[:,None]*M,compute_uv=False)
    print(f"N={N}: unweighted smin={s.min():.4f} smax={s.max():.4f} | HS-weighted smin={sw.min():.4f} smax={sw.max():.4f} kappa={sw.max()/sw.min():.4f}")
