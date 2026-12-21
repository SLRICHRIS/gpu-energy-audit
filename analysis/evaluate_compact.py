"""Reproduce the compact approximation results and the time-ordered updates."""
from run import datasets, splits, columns, TwoClocks, RESULT
from repeats import stamps
from compact import Compact
import numpy as np
import pandas as pd
from copy import deepcopy

RANKS=(8,16,32,64)
def fit(x,z,rank):
    if rank:
        model=Compact(x,rank=rank)
        ix=model.choose(x)
        model.phases(x,ix)
        return model.predict(z),ix,model.dim
    model=TwoClocks(x,z)
    ix=model.choose()
    return model.predict(x,ix),ix,0

def scores(frame,levels):
    d=frame.copy()
    d['total_mape']=100*abs(d.predicted_J/d.joules-1)
    d['split_pp']=100*abs(d.predicted_share-d.part_joules/d.joules)
    d['phase_MAE_J']=.5*(abs(d.predicted_share*d.predicted_J-d.part_joules)+
                           abs((1-d.predicted_share)*d.predicted_J-(d.joules-d.part_joules)))
    return d.groupby(levels,sort=False,as_index=False).agg(n=('key','size'),phases=('part_joules','count'),
        total_mape=('total_mape','mean'),split_pp=('split_pp','mean'),phase_MAE_J=('phase_MAE_J','mean'))

def compare_ranks(a,b):
    rows=[];choices=[]
    for study,fold,tr,te in splits(a,b):
        if study not in ['jobs','calls']:continue
        for setup,test in te.groupby('setup'):
            x=tr[tr.setup==setup].reset_index(drop=True)
            z=columns(test)
            for r in (0,*RANKS):
                pred,ix,dim=fit(x,z,r)
                d=test[['key','setup','joules','part_joules']].copy()
                d=d.assign(study=study,fold=fold,rank_per_phase=r,dimension=dim,
                       predicted_J=pred.total,predicted_share=pred.share)
                rows.append(d)
                for j,i in enumerate(ix):
                    choices.append(dict(study=study,fold=fold,setup=setup,rank_per_phase=r,order=j+1,key=x.key.iloc[i]))
    all_rows=pd.concat(rows,ignore_index=True)
    summary=scores(all_rows,['study','rank_per_phase'])
    all_rows.to_csv(RESULT/'compact_predictions.csv',index=False)
    pd.DataFrame(choices).to_csv(RESULT/'compact_choices.csv',index=False)
    summary.to_csv(RESULT/'compact_scores.csv',index=False)
    print(summary.round(5).to_string(index=False))

def online(b):
    x=b[(b.month=='October')&(b.setup=='H100_x2')].reset_index(drop=True)
    z=stamps(b[b.month=='November']).sort_values('t0').reset_index(drop=True)
    initial=Compact(x,32)
    initial.phases(x,initial.choose(x))
    records=[]
    for mode in ['frozen','totals','periodic','first','greedy','fixed_split']:
        learner=deepcopy(initial)
        latest=-np.inf
        for block,(seq,g) in enumerate(z.groupby('sequence',sort=False),1):
            assert len(g)==9 and latest<g.t0.min()
            latest=(g.t0+g.seconds).max()
            y=learner.predict(columns(g))
            if mode=="fixed_split":
                from model import Estimate
                y=Estimate(y.total,y.total*initial.predict(columns(g)).share)
            d=g[['key','sequence','position','cache_bits','t0','joules','part_joules']].copy()
            d=d.assign(block=block,policy=mode,predicted_J=y.total,predicted_share=y.share)
            ix=[]
            if mode!='frozen':
                learner.totals(g)
                if mode=='periodic':ix=np.flatnonzero(g.index.to_numpy()%10==0)
                if mode=='first':ix=[0]
                if mode=='greedy':ix=learner.choose(g,limit=1)
                learner.phases(g,ix)
            d['revealed_after_block']=np.isin(np.arange(len(d)),ix)
            records.append(d)
    d=pd.concat(records,ignore_index=True)
    summ=scores(d,['policy']).merge(d.groupby('policy').revealed_after_block.sum().rename('additional_phases').reset_index())
    d.to_csv(RESULT/'online_predictions.csv',index=False)
    summ.to_csv(RESULT/'online_scores.csv',index=False)
    scores(d,['policy','cache_bits']).to_csv(RESULT/'online_precision.csv',index=False)
    print(summ.round(5).to_string(index=False))

if __name__=='__main__':
    a,b,_=datasets()
    compare_ranks(a,b)
    online(b)
