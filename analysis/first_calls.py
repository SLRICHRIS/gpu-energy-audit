"""Check whether tuning changes the comparison on the first calls in Table III."""
from tree_cv import draws, tune, x, z, models, out, scores, kernel_grid
import numpy as np
import pandas as pd
from balanced import DEFAULT, predict
from compare import columns
idx, = [k for policy,rep,k in draws if policy=='trace']
assert (x.iloc[idx].cached_tokens>0).all()
train=x.copy()
train.loc[~train.index.isin(idx),'part_joules']=np.nan
best=kernel_grid[scores[0,:,1].argmin()]
qs={}
for label,modelsettings in [('fixed',DEFAULT),('share_cv',best)]:
    for flag in (False,True):
        qs[('coupled_' if flag else 'uncoupled_')+label]=predict(train,columns(z),modelsettings,flag)[1]
for model in models:
    k,loss,q=tune(model,idx,'share')
    qs[model+'_fixed']=q[0]
    qs[model+'_share_cv']=q[k]
truth=(z.part_joules/z.joules).to_numpy()
first=z.groupby('sequence').record.transform('min').eq(z.record).to_numpy()
assert first.sum()==33 and np.array_equal(first,z.cached_tokens.to_numpy()==0)
rows=[]
for name,q in qs.items():
    for part,mask in [('first',first),('later',~first),('all',np.ones(len(z),dtype=bool))]:
        rows.append(dict(method=name,subset=part,n=int(mask.sum()),error_pp=100*np.mean(np.abs(q[mask]-truth[mask]))))
summary=pd.DataFrame(rows)
summary.to_csv(out/'first_call_checks.csv',index=False)
print(summary.pivot(index='method',columns='subset',values='error_pp').round(5).to_string())
