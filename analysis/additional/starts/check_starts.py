"""Trace-selection call attribution diagnostic. Supply the directory of the current run."""
from pathlib import Path
import os,sys
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
kit=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
sys.path.insert(0,str(kit))
import numpy as np
import pandas as pd
from model import TwoClocks
from compare import baselines, columns
from balanced import predict, GRID, DEFAULT

def load(name):
    return pd.read_csv(kit/name,float_precision='round_trip')
d=load('results/Calls_966.csv').query('setup=="H100_x2"').copy()
d['start']=d.groupby('sequence').record.transform('min').eq(d.record)
d['miss']=d.cached_tokens.eq(0)
x=d[d.month.eq('October')].reset_index(drop=True)
z=d[d.month.eq('November')].reset_index(drop=True)
n=len(z)
first=z.start.to_numpy()
assert len(x)==467 and n==297 and np.sum(first)==33
assert (z.start==z.miss).all()
Z=columns(z)
m=TwoClocks(x,Z)
ix=m.choose()
saved=load('results/picks.csv').query('study=="calls"').sort_values('order')
assert x.iloc[ix].key.tolist()==saved.key.tolist() and len(ix)==47
x.loc[~x.index.isin(ix),'part_joules']=np.nan
print('Train, selected, test:')
for s in (x,x.iloc[ix],z):
 print(s.groupby(['mode','start','miss'],dropna=False).size().to_string())
print(z[z.start].groupby(['position','cache_bits']).size())
q={}
q['time']=(z.part_seconds/z.seconds).to_numpy()
offset=(x.part_joules/x.joules-x.part_seconds/x.seconds).mean()
q['mean']=np.clip(q['time']+offset,0,1)
base=baselines(x,Z,ix)
for name in ('random_forest','extra_trees','independent','separate_contrast','two_constant'):
 q[name]=base[name].share
q['joint']=predict(x,Z,DEFAULT,True)[1]
q['uncoupled']=predict(x,Z,DEFAULT,False)[1]
q['no_parts']=predict(x.assign(part_joules=np.nan),Z,DEFAULT,True)[1]
for k,b in [('joint',ix),('no_parts',np.empty(0,dtype=int))]:
 np.testing.assert_allclose(q[k],m.predict(x,b).share,atol=1e-9)
cv=load('validation/tune/validation_results.csv').query('selection=="trace" and method=="separate_cv"').iloc[0]
par=GRID[cv.share_index]
q['separate_cv']=predict(x,Z,par,True)[1]
q['uncoupled_cv_matched']=predict(x,Z,par,False)[1]
q['no_parts_cv_matched']=predict(x.assign(part_joules=np.nan),Z,par,True)[1]
pred=load('results/predictions.csv').query('study=="calls"').set_index('key').loc[z.key]
for name in ('random_forest','extra_trees','independent','separate_contrast','two_constant','joint','no_parts'):
 np.testing.assert_allclose(q[name],pred[name+'_share'],atol=1e-9)
# Sensitivity checks, retaining the same 47 phase labels but using fewer training totals.
for mask,label in [(~x.start,'no_start_train'),(~x.miss,'no_miss_train')]:
 train=x.loc[mask].copy()
 assert train.part_joules.count()==47
 q[label]=predict(train,Z,DEFAULT,True)[1]

Q=pd.DataFrame(q)
A,E=z.part_joules,z.joules
err=Q.sub(A/E,axis=0)
errPP=100*err.abs()
errJ=err.abs().mul(E,axis=0)
np.testing.assert_allclose(errPP['uncoupled'],load('results/paired_calls.csv').set_index('key').loc[z.key,'uncoupled_share'],atol=1e-8)
np.testing.assert_allclose(errPP['separate_cv'].mean(),cv.share_pp,atol=1e-8)
rows=[]
for group,mask in [('first',first),('later',~first),('all',np.ones(n,dtype=bool))]:
 for model in Q:
  rows.append(dict(group=group,n=int(mask.sum()),model=model,share_pp=errPP[model][mask].mean(),metered_J=errJ[model][mask].mean(),joint_lower_error=int((errPP.joint[mask]<errPP[model][mask]).sum()),signed_pp=100*err[model][mask].mean()))
scores=pd.DataFrame(rows)
print(scores.round(5).to_string(index=False))
print('First by length, pp')
print(errPP.loc[first].groupby(z.position).mean().round(4).to_string())
print('By bits:')
print(errPP.groupby([z.start,z.cache_bits]).mean().round(4).to_string())
print('First average time share, true energy share, selected mean correction:',q['time'][first].mean(),(A/E)[first].mean(),offset)
scores.to_csv(out/'trace_starts.csv',index=False)
pd.concat([z[['key','position','cache_bits','start','joules','part_joules']],Q.add_suffix('_share')],axis=1).to_csv(out/'trace_predictions.csv',index=False)
