"""Fixed training counts, matched length coverage. No new models, hardware data or tuning."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from itertools import combinations
import numpy as np
import pandas as pd
from prepare import RESULT,datasets
from model import TwoClocks
from compare import columns,baselines

def designs(train):
    rep=train.sequence.str.rsplit('_',n=1).str[-1].astype(int)
    short=train.position<=65536
    pos=np.sort(train.loc[short,'position'].unique())
    assert len(pos)==5 and (train.groupby('sequence').size()==9).all()
    yield 'short',-1,(),train[short]
    for r in sorted(rep.unique()):
        for comb in combinations(pos,3):
            drop=short & (rep==r) & train.position.isin(comb)
            add=~short & (rep==r)
            assert add.sum()==drop.sum()==27
            x=train[(short & ~drop)|add]
            assert x.position.nunique()==8
            yield 'mixed',r,comb,x

def study():
    _,b,_=datasets()
    train=b[(b.month=='October') & (b.setup=='H100_x2') & (b['mode']=='append')]
    test=b[b.month=='November'].copy()
    assert set(train.key).isdisjoint(test.key)
    z=columns(test)
    subsets={'long':test.position>=131072,'short':test.position<=65536,'all':test.position.notna()}
    assert subsets['long'].sum()==135 and subsets['short'].sum()==162
    stats=[];keys=[];predictions=[]
    for run,(label,r,comb,x) in enumerate(designs(train)):
        x=x.reset_index(drop=True)
        assert len(x)==135 and x.sequence.nunique()==15
        fit=TwoClocks(x,z)
        ix=fit.choose()
        assert len(ix)==14
        controls=baselines(x,z,ix)
        models={k:controls[k] for k in ['independent','extra_trees','separate_contrast']}
        models['joint']=fit.predict(x,ix)
        models['no_parts']=fit.predict(x,fit.choose(0))
        selections=x[['key','sequence','position']].copy()
        selections['design']=run
        selections['selected']=selections.index.isin(ix)
        keys.append(selections)
        pred=test[['key','position','cache_bits','joules','part_joules']].copy()
        pred['design']=run
        for method,o in models.items():
            pred[method+'_J']=o.total;pred[method+'_share']=o.share
            y=test.joules.to_numpy()
            q=(test.part_joules/test.joules).to_numpy()
            for sub,mask in subsets.items():
                use=mask.to_numpy()
                stats.append(dict(design=run,training=label,rep=r,dropped_positions='+'.join(str(int(u)) for u in comb),
                  method=method,subset=sub,n=use.sum(),mape=100*abs(o.total[use]/y[use]-1).mean(),
                  share_pp=100*abs(o.share[use]-q[use]).mean(),
                  signed_bias_pct=100*(o.total[use].sum()/y[use].sum()-1),
                  mae_wh=abs(o.total[use]-y[use]).mean()/3600))
        predictions.append(pred)
    assert run==30
    s=pd.DataFrame(stats)
    ag=s.groupby(['training','method','subset'])[['mape','share_pp','signed_bias_pct','mae_wh']].agg(['mean','min','max'])
    ag.columns=['_'.join(c) for c in ag.columns]
    s.to_csv(RESULT/'coverage_designs.csv',index=False)
    ag.to_csv(RESULT/'coverage_summary.csv')
    pd.concat(keys,ignore_index=True).to_csv(RESULT/'coverage_members.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(RESULT/'coverage_predictions.csv',index=False)
    print(ag.iloc[:,:8].round(4).to_string())
if __name__=='__main__':study()
