"""All models use the same train/test partitions. No response columns are used as features."""
import numpy as np
from scipy.optimize import nnls
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from scipy.linalg import cho_solve,cho_factor
from model import Estimate,arr,features,gram,TwoClocks
from prepare import SEED

def columns(x):
    cols=['input_tokens','output_tokens','seconds','part_seconds','setup']
    if 'fresh_tokens' in x:cols+=['fresh_tokens','cache_bits']
    return x[cols].copy()
def design(x):
    # A scalar total model has access to both transformed clocks and the mixing weight.
    u,v=features(x)
    t=arr(x.seconds)
    y=u if 'fresh_tokens' not in x else np.c_[u,v,arr(x.part_seconds)/t]
    base=np.column_stack([np.log(arr(x.input_tokens)),np.log(arr(x.output_tokens)),np.log(t)])
    if 'fresh_tokens' in x:base=np.c_[base,np.log1p(arr(x.fresh_tokens))]
    return y,base

def baselines(x,z,ix):
    t=arr(x.seconds);T=arr(z.seconds)
    s=arr(x.part_seconds)/t;r=arr(z.part_seconds)/T
    j=arr(x.joules)
    p=j/t;scale=np.median(p)
    a,b=design(x);A,B=design(z)
    out={}
    def save(name,E,q=r):
        E=np.maximum(E,1e-8)
        out[name]=Estimate(E,E*np.clip(q,0,1))
    def ridge(X,Z,y):
        norm=StandardScaler().fit(X)
        return np.exp(Ridge(alpha=.1).fit(norm.transform(X),np.log(y)).predict(norm.transform(Z)))
    n=arr(x.input_tokens)+arr(x.output_tokens)
    N=arr(z.input_tokens)+arr(z.output_tokens)
    save('token_rate',N*np.median(j/n))
    save('median_watts',T*scale)
    save('ridge_tokens',ridge(b[:,[i for i in range(b.shape[1]) if i!=2]],B[:,[i for i in range(B.shape[1]) if i!=2]],j))
    save('ridge_timed',ridge(b,B,j))
    save('ridge_power',T*ridge(a,A,p))
    beta=nnls(np.c_[s,1-s],p)[0]
    joint=r*beta[0]+(1-r)*beta[1]
    save('two_constant',T*joint,r*beta[0]/joint)
    for method,model in [('random_forest',RandomForestRegressor),('extra_trees',ExtraTreesRegressor)]:
        def trees(X,Z,Y):
            return model(n_estimators=150,random_state=SEED,n_jobs=1).fit(X,Y).predict(Z)
        E=T*np.exp(trees(a,A,np.log(p)))
        h=0.
        if len(ix):
            h=trees(a[ix],A,arr(x.part_joules.iloc[ix])/j[ix]-s[ix])
        save(method,E,r+h)
    # Scalar kernel with an independent, directly supervised correction to the time share.
    def krr(X,Z,y):
        return gram(X,Z)@cho_solve(cho_factor(gram(X,X)+.02*np.eye(len(X))),y)
    E=T*scale*(1+krr(a,A,p/scale-1))
    h=0.
    if len(ix):
        h=krr(a[ix],A,arr(x.part_joules.iloc[ix])/j[ix]-s[ix])
    save('independent',E,r+h)
    # Same kernel as the proposed model, but learn the composition separately from totals.
    U,V=features(x);W,Y=features(z)
    h=0.
    if len(ix):
        q=s[ix]*(1-s[ix]);Q=r*(1-r)
        G=gram(U,U)[np.ix_(ix,ix)]+gram(V,V)[np.ix_(ix,ix)]
        R=gram(U,W)[:,ix]+gram(V,Y)[:,ix]
        g=arr(x.part_joules.iloc[ix])/j[ix]-s[ix]
        alpha=cho_solve(cho_factor(q[:,None]*G*q[None,:]+.02*np.eye(len(ix))),g)
        h=Q*(R@(q*alpha))
    save('separate_contrast',E,r+h)
    return out
