"""A fixed-dimensional version of the two-clock regressor. No train-by-train matrix."""
import math
import numpy as np
from scipy.linalg import cho_solve, cho_factor, solve_triangular
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from model import arr, features, Estimate

def inner(x, y):
    return np.einsum('ij,ij->i',x,y)

class Basis:
    """Incomplete Cholesky of 1+RBF. Select the largest remaining diagonal."""
    def __init__(self, x, rank):
        self.scale=StandardScaler().fit(x)
        X=self.scale.transform(x)
        n,d=X.shape
        self.width=2*d
        L=np.zeros((n,min(rank,n)))
        residual=np.full(n,2.)
        ids=[]
        for i in range(L.shape[1]):
            j=int(residual.argmax())
            if residual[j] <= 1.e-11:
                break
            col=1+np.exp(-cdist(X,X[j:j+1],'sqeuclidean').ravel()/self.width)
            if i:
                col-=L[:,:i]@L[j,:i]
            L[:,i]=col/np.sqrt(residual[j])
            residual-=L[:,i]**2
            residual[j]=0
            ids.append(j)
        self.centers=X[ids].copy()
        self.factor=np.tril(L[ids,:len(ids)])
    def __call__(self,x):
        K=1+np.exp(-cdist(self.scale.transform(x),self.centers,'sqeuclidean')/self.width)
        return solve_triangular(self.factor,K.T,lower=True,check_finite=False).T

def greedy(B,Q,eligible,k,noise=.02):
    """Maximize total variance drop for the compact covariance B Q B.T.
    Cache the diagonals of S and S squared. Each step uses matrix-vector products.
    """
    valid=eligible.astype(bool).copy()
    if k>valid.sum() or k<0:
        raise ValueError('Reading budget outside the eligible rows')
    if k==0:
        return np.empty(0,dtype=int)
    Q=Q.copy()
    W=B@Q
    diag=inner(W,B)
    norm=inner(W@(B.T@B),W)
    picked=[]
    for _ in range(k):
        j=int(np.argmax(np.where(valid,norm/(noise+diag),-np.inf)))
        valid[j]=False
        picked.append(j)
        u=Q@B[j]
        col=B@u
        denom=noise+col[j]
        # diag((S-cc'/d)^2) = diag(S^2)-2c*(Sc)/d+c^2(c'c)/d^2.
        product=B@(Q@(B.T@col))
        norm+=col*((col@col/denom)*col-2*product)/denom
        diag-=col*col/denom
        Q-=np.outer(u,u)/denom
    return np.asarray(picked,dtype=int)

class Compact:
    def __init__(self,x,rank=32,noise=.02):
        if rank<1 or noise<=0 or len(x)==0 or x.setup.nunique()!=1:
            raise ValueError('Supply one setup, a positive rank and positive penalty.')
        self.noise=noise
        self.setup=x.setup.iloc[0]
        self.scale=np.median(arr(x.joules)/arr(x.seconds))
        self.basis=[Basis(f,rank) for f in features(x)]
        A,B,t,s=self.project(x)
        self.dim=A.shape[1]
        cf=cho_factor(A.T@A+self.noise*np.eye(self.dim),check_finite=False)
        self.Q=self.noise*cho_solve(cf,np.eye(self.dim),check_finite=False)
        self.beta=cho_solve(cf,A.T@(arr(x.joules)/(t*self.scale)-1),check_finite=False)
    def project(self,x):
        if not x.setup.eq(self.setup).all():
            raise ValueError('Configuration mismatch')
        t=arr(x.seconds)
        s=arr(x.part_seconds)/t
        a,b=[q(f) for q,f in zip(self.basis,features(x))]
        A=np.column_stack([s[:,None]*a,(1-s)[:,None]*b])
        B=(s*(1-s))[:,None]*np.column_stack([a,-b])
        return A,B,t,s
    def choose(self,x,fraction=.1,limit=None):
        eligible=x.part_joules.notna().to_numpy()
        k=math.ceil(fraction*eligible.sum()) if limit is None else limit
        return greedy(self.project(x)[1],self.Q,eligible,k,self.noise)
    def observe(self,A,y):
        """Rank-one Gaussian updates. State size is independent of history length."""
        for row,target in zip(A,y,strict=True):
            u=self.Q@row
            denom=self.noise+row@u
            self.beta+=u*((target-row@self.beta)/denom)
            self.Q-=np.outer(u,u)/denom
    def totals(self,x):
        A,_,t,_=self.project(x)
        self.observe(A,arr(x.joules)/(self.scale*t)-1)
    def phases(self,x,ix):
        if len(ix):
            z=x.iloc[ix]
            if not np.isfinite(arr(z.part_joules)).all():
                raise ValueError('A selected phase reading is missing')
            _,B,t,s=self.project(z)
            self.observe(B,(arr(z.part_joules)-s*arr(z.joules))/(self.scale*t))
    def predict(self,z):
        A,B,t,s=self.project(z)
        E=t*self.scale*np.maximum(1+A@self.beta,1e-8)
        return Estimate(E,np.clip(s*E+t*self.scale*(B@self.beta),0,E))
