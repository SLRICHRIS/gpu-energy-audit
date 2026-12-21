"""Energy regression from two clocks. No test measurements enter the features or the counter policy."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass
import math
def arr(x): return x.to_numpy(dtype=float)
def features(x,precision=True,reuse=True):
    t,a=arr(x.seconds),arr(x.part_seconds)
    i,o=arr(x.input_tokens),arr(x.output_tokens)
    if 'fresh_tokens' in x:
        f=arr(x.fresh_tokens) if reuse else i
        byte_scale=arr(x.cache_bits)/16 if precision else 1.
        first=np.column_stack([np.log(i),np.log1p(f),np.log(a),np.log((1+f)/a)])
        second=np.column_stack([np.log(i*byte_scale),np.log(o/(t-a))])
    else:
        first=second=np.column_stack([np.log(t),np.log(i/t),np.log(o/t),a/t])
    return first,second
def gram(x,z,length=1.):
    sc=StandardScaler().fit(x)
    X=sc.transform(x)
    Z=sc.transform(z)
    return 1+np.exp(-cdist(Z,X,'sqeuclidean')/(2*x.shape[1]*length**2))
def blocks(k1,k2,s,r):
    # Maps first/second power functions to average power and the clock contrast.
    def times(A,B,K):return A[:,None]*K*B[None,:]
    u=s*(1-s);v=r*(1-r)
    return (times(r,s,k1)+times(1-r,1-s,k2),times(r,u,k1)-times(1-r,u,k2),
            times(v,s,k1)-times(v,1-s,k2),times(v,u,k1+k2))

def pick(S,eligible,budget,noise,policy='trace',rng=None):
    """Greedy reduction in latent training contrast variance, conditional on total readings."""
    indices=np.flatnonzero(eligible)
    if policy=='random':
        return rng.choice(indices,size=budget,replace=False)
    G=S.copy()
    keep=eligible.copy()
    choices=[]
    for _ in range(budget):
        score=np.einsum('ij,ij->j',G,G)/(G.diagonal()+noise) if policy=='trace' else G.diagonal().copy()
        i=int(np.argmax(np.where(keep,score,-np.inf)))
        col=G[:,i].copy()
        G-=np.outer(col,col)/(G[i,i]+noise)
        choices.append(i)
        keep[i]=False
    return np.array(choices,dtype=int)

@dataclass
class Estimate:
    total:np.ndarray
    part:np.ndarray
    @property
    def share(self):return self.part/self.total

class TwoClocks:
    """Fit per serving setup. Uses all training totals, and reads only chosen part counters."""
    def __init__(self,x,z,noise=.02,length=1.,precision=True,reuse=True):
        assert x.setup.nunique()==1 and z.setup.nunique()==1 and x.setup.iloc[0]==z.setup.iloc[0]
        t=arr(x.seconds)
        s=arr(x.part_seconds)/t
        self.t=arr(z.seconds)
        self.r=arr(z.part_seconds)/self.t
        self.scale=np.median(arr(x.joules)/t)
        self.noise=noise
        self.s=s
        self.eligible=x.part_joules.notna().to_numpy()
        A,B=features(x,precision,reuse)
        C,D=features(z,precision,reuse)
        self.K1,self.K2=gram(A,A,length),gram(B,B,length)
        K,L,_,H=blocks(self.K1,self.K2,s,s)
        U,V,W,Y=blocks(gram(A,C,length),gram(B,D,length),s,self.r)
        fix=cho_factor(K+noise*np.eye(len(x)))
        co=cho_solve(fix,L)
        self.S=H-L.T@co
        self.prior=H
        self.P=V-U@co
        self.Q=Y-W@co
        w=cho_solve(fix,arr(x.joules)/t/self.scale-1)
        self.mu=1+U@w
        self.d=W@w
        self.hhat=L.T@w
    def choose(self,fraction=.1,policy='trace',rng=None):
        m=self.eligible.sum()
        k=math.ceil(fraction*m)
        if k==0:return np.empty(0,dtype=int)
        if k==m:return np.flatnonzero(self.eligible)
        if policy=='prior':
            return pick(self.prior,self.eligible,k,self.noise,'trace')
        return pick(self.S,self.eligible,k,self.noise,policy,rng)
    def predict(self,x,indices):
        p=self.mu.copy();h=self.d.copy()
        if len(indices):
            k=indices
            train=x.iloc[k]
            delta=(arr(train.part_joules)-self.s[k]*arr(train.joules))/arr(train.seconds)/self.scale
            w=cho_solve(cho_factor(self.S[np.ix_(k,k)]+self.noise*np.eye(len(k))),delta-self.hhat[k])
            p+=self.P[:,k]@w
            h+=self.Q[:,k]@w
        E=self.t*self.scale*np.maximum(p,1e-8)
        A=np.clip(self.r*E+self.t*self.scale*h,0,E)
        return Estimate(E,A)
