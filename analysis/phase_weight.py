"""Assess 47 vs 467 readings on October held-out workload groups and the November replay.
Run from the run directory after run.py.
"""
import os, sys
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from balanced import data, tune, predict
from compare import columns
out=Path('results')
d=data('Calls_966').query('setup=="H100_x2"')
x=d.query('month=="October"').reset_index(drop=True)
z=d.query('month=="November"').reset_index(drop=True)
assert (len(x),len(z))==(467,297) and set(x.key).isdisjoint(z.key)
picks=data('picks').query('study=="calls"').sort_values("order").key.tolist()
assert len(picks)==47
folds=list(GroupKFold(n_splits=5,shuffle=True,random_state=2026).split(x,groups=x.group))
rows=[]
def record(budget,block,z,en,q,params,method):
    E=z.joules.to_numpy()
    A=z.part_joules.to_numpy()
    # Only the selected October phase readings are used when checking the CV fold errors.
    mape=100*(en/E-1)
    for region,ix in [('all',np.ones(len(E),bool))]+([(str(bits)+'-bit',z.cache_bits.to_numpy()==bits) for bits in [8,16]] if block=='November' else []):
        rows.append(dict(budget=budget,test=block,stratum=region,setting=method,
          length=params[0],variance=params[1],total_noise=params[2],phase_noise=params[3],
          n=int(ix.sum()),MAPE=np.abs(mape[ix]).mean(),signed_percent=mape[ix].mean(),overestimated=int((mape[ix]>0).sum()),
          phase_count=int(np.isfinite(A[ix]).sum()),share_pp=100*np.nanmean(np.abs(q[ix]-A[ix]/E[ix]))))
for m in [47,467]:
    xx=x.copy()
    if m==47: xx.loc[~xx.key.isin(picks),'part_joules']=np.nan
    assert xx.part_joules.count()==m
    grid,params=tune(xx)
    grid.to_csv(out/f'phase_weight_grid_{m}.csv',index=False)
    best=tuple(grid.loc[grid.total.idxmin(),['length','second_variance','total_noise','contrast_noise']])
    share_best=tuple(grid.loc[grid.share.idxmin(),['length','second_variance','total_noise','contrast_noise']])
    for settings,name in [((1.,1.,.02,h),'fixed') for h in [.005,.02,.08]]+[(best,'CV total'),(share_best,'CV share'),(params,'joint CV')]:
        en,q=np.zeros(len(x)),np.zeros(len(x))
        for a,b in folds:
            assert set(x.group.iloc[a]).isdisjoint(x.group.iloc[b])
            en[b],q[b]=predict(xx.iloc[a],columns(xx.iloc[b]),settings)
        record(m,'October grouped CV',xx,en,q,settings,name)
        if name=='CV share':
            np.testing.assert_allclose(rows[-1]['share_pp'],grid.share.min())
        if name=='CV total':
            np.testing.assert_allclose(rows[-1]['MAPE'],grid.total.min())
        pr,sh=predict(xx,columns(z),settings)
        record(m,'November',z,pr,sh,settings,name)
r=pd.DataFrame(rows)
r.to_csv(out/'phase_weight_checks.csv',index=False)
print(r.query('stratum=="all"').round(5).to_string(index=False))
assert np.allclose(r.query('stratum=="all" and test=="November" and setting=="fixed" and phase_noise==0.02').MAPE,[5.85,7.27],atol=.005)
