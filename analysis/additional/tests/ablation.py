"""Effect of uncached training totals on the 33 November starts.
The 47 observed phase labels and input scaling stay fixed. No new labels, no tuning.
Run with the working directory as argument.
"""
import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
kit=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(kit))
from model import blocks,features,gram
from compare import columns
out=Path(__file__).resolve().parent
def load(f):
    return pd.read_csv(kit/'results'/f,float_precision='round_trip')
d=load('Calls_966.csv').query("setup=='H100_x2'").copy()
d['start']=d.record.eq(d.groupby('sequence').record.transform('min'))
x=d.query("month=='October'").reset_index(drop=True)
z=d.query("month=='November'").reset_index(drop=True)
start=z.start.to_numpy()
no_cache=x.cached_tokens.eq(0).to_numpy()
assert len(x)==467 and no_cache.sum()==87 and len(z)==297 and start.sum()==33
sel=load('picks.csv').query("study=='calls'").sort_values('order')
idx=x.index[x.key.isin(sel.key)].to_numpy()
assert len(idx)==47 and not no_cache[idx].any()
a,b=features(columns(x))
c,d2=features(columns(z))
t=x.seconds.to_numpy();s=x.part_seconds.to_numpy()/t
r=z.part_seconds.to_numpy()/z.seconds.to_numpy()
K,L,_,H=blocks(gram(a,a),gram(b,b),s,s)
P,Q,R,S=blocks(gram(a,c),gram(b,d2),s,r)
D=np.block([[K,L[:,idx]],[L[:,idx].T,H[np.ix_(idx,idx)]]])+.02*np.eye(len(x)+len(idx))
MP=np.column_stack([P,Q[:,idx]])
MH=np.column_stack([R,S[:,idx]])
h=(x.part_joules.to_numpy()[idx]-s[idx]*x.joules.to_numpy()[idx])/t[idx]
watts=x.joules.to_numpy()/t
m=len(x)
phase=m+np.arange(len(idx))
def fit(keep,scale):
    assert keep[idx].all()
    ii=np.flatnonzero(keep)
    norm=np.median(watts[ii]) if scale is None else scale
    jj=np.r_[ii,phase]
    y=np.r_[watts[ii]/norm-1,h/norm]
    u=cho_solve(cho_factor(D[np.ix_(jj,jj)]),y)
    q=np.clip(r+(MH[:,jj]@u)/np.maximum(1+MP[:,jj]@u,1e-8),0,1)
    return q
all_rows=np.ones(m,bool)
anchor=np.median(watts[idx]) # Common to every fit. Uses only totals accompanying the 47 phase labels.
assert anchor>0
unlabelled_cached=np.flatnonzero(~no_cache & ~np.isin(np.arange(m),idx))
rng=np.random.default_rng(2026)
masks=[('all',0,all_rows),('omit_uncached',0,~no_cache)]
for j in range(100):
    keep=all_rows.copy()
    keep[rng.choice(unlabelled_cached,size=no_cache.sum(),replace=False)]=False
    masks.append(('omit_random_cached',j,keep))
predictions=[]
for name,j,keep in masks:
    for norm,v in [('retained_median',None),('fixed_labelled_median',anchor)]:
        q=fit(keep,v)
        predictions.append((name,j,norm,keep.sum(),q))
# Check the original fit, then evaluate all alternatives on fixed November calls.
pred=load('predictions.csv').query("study=='calls'").set_index('key').loc[z.key]
np.testing.assert_allclose(predictions[0][-1],pred.joint_share,atol=1e-10)
truth=(z.part_joules/z.joules).to_numpy()
records=[]
for name,j,norm,n,q in predictions:
    delta=abs(q-truth)
    for k,mask in [('first',start),('later',~start)]:
        records.append(dict(condition=name,replicate=j,normalization=norm,retained_totals=int(n),phase_labels=47,block=k,n=int(mask.sum()),share_pp=100*delta[mask].mean(),metered_J=np.mean((z.joules.to_numpy()*delta)[mask])))
tab=pd.DataFrame(records)
tab.to_csv(out/'ablation_trials.csv',index=False)
g=tab.groupby(['normalization','block','condition']).agg(repetitions=('share_pp','size'),mean_pp=('share_pp','mean'),min_pp=('share_pp','min'),max_pp=('share_pp','max'),mean_J=('metered_J','mean'))
g.to_csv(out/'ablation_summary.csv')
print(g.round(3).to_string())
