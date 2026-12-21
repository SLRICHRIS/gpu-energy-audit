"""Replication entry point. Recreate the two tables and fit every evaluation split independently."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from prepare import *
from compare import *
from model import *
from sklearn.model_selection import GroupKFold
from pathlib import Path
import pandas as pd
import numpy as np
from collections import defaultdict
from time import perf_counter
N_RANDOM=100
BUDGETS=[0,.01,.05,.1,.25,.5,1]
def splits(a,b):
    for k in range(1,6):
        yield 'jobs',k,a[a.fold!=k],a[a.fold==k]
    o=b[b.month=='October'];n=b[b.month=='November']
    yield 'calls',1,o,n
    for part in ['High','Low']:
        yield 'to_'+part,1,a[a.resource!=part],a[a.resource==part]
    groups=GroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    for k,(i,j) in enumerate(groups.split(o,groups=o.group),1):
        yield 'october',k,o.iloc[i],o.iloc[j]
    tr=o[(o['mode']=='append')&(o.position<=65536)&(o.setup=='H100_x2')]
    te=n[n.position>=131072]
    assert len(tr)==len(te)==135
    yield 'long_context',1,tr,te

def run():
    RESULT.mkdir(exist_ok=True)
    a,b,excluded=datasets()
    for d,name in zip([a,b,excluded],['Jobs_500','Calls_966','excluded']):
        d.to_csv(RESULT/(name+'.csv'),index=False)
    rows=[];policies=[];selected=[];counts=[]
    grid=GRID
    pool=np.random.default_rng(SEED)
    start=perf_counter()
    for study,fold,tr,te in splits(a,b):
        print(study,fold,len(tr),len(te),'elapsed',round(perf_counter()-start,1),flush=True)
        assert set(tr.key).isdisjoint(te.key)
        if study!='calls':assert set(tr.group).isdisjoint(te.group)
        if 'month' in tr:assert set(tr.sequence).isdisjoint(te.sequence)
        for setup,test in te.groupby('setup'):
            x=tr[tr.setup==setup].reset_index(drop=True);z=columns(test)
            assert len(x)>0
            main=TwoClocks(x,z)
            ix=main.choose()
            N=int(main.eligible.sum())
            counts.append(dict(study=study,fold=fold,setup=setup,n_train=len(x),n_eligible=N,
                               n_selected=len(ix),n_test=len(test),n_test_split=test.part_joules.count()))
            for order,ind in enumerate(ix,1):
                selected.append(dict(study=study,fold=fold,setup=setup,order=order,key=x.iloc[ind].key))
            models=baselines(x,z,ix)
            models['joint']=main.predict(x,ix)
            models['no_parts']=main.predict(x,main.choose(0))
            models['all_parts']=main.predict(x,main.choose(1))
            for name in ['prior','max']:
                models[name]=main.predict(x,main.choose(.1,name))
            if 'fresh_tokens' in x:
                for name,kw in [('no_bits',dict(precision=False)),('no_reuse',dict(reuse=False))]:
                    m=TwoClocks(x,z,**kw)
                    models[name]=m.predict(x,m.choose())
            if study in ['jobs','calls']:
                for name,kw in [('narrow',dict(length=.5)),('wide',dict(length=2.)),
                                ('noise_low',dict(noise=.005)),('noise_high',dict(noise=.08))]:
                    m=TwoClocks(x,z,**kw)
                    models[name]=m.predict(x,m.choose())
                for f in BUDGETS:
                    if f not in (0,.1,1):
                        models['budget_'+str(int(f*100))]=main.predict(x,main.choose(f))
            j=arr(test.joules);q=arr(test.part_joules)/j
            for seed in range(N_RANDOM):
                rand=main.predict(x,main.choose(.1,'random',pool))
                loss_total=100*abs(rand.total/j-1)
                loss_part=100*abs(rand.share-q)
                policies.append(dict(study=study,fold=fold,setup=setup,repeat=seed,n_total=len(test),
                                n_parts=np.isfinite(q).sum(),total_loss=loss_total.sum(),part_loss=np.nansum(loss_part)))
            preds=test[['key','setup','group','joules','part_joules','seconds','part_seconds','total_tokens']].copy()
            preds['study']=study;preds['fold']=fold
            if 'cache_bits' in test:
                preds['cache_bits']=test.cache_bits
                preds['unit']=test.position.astype(str) if study!='october' else test.group
                cols=['setup','input_tokens','output_tokens','fresh_tokens']
                preds['seen_counts']=pd.MultiIndex.from_frame(test[cols]).isin(pd.MultiIndex.from_frame(x[cols]))
            else:preds['unit']=test.group
            extra={}
            for name,p in models.items():
                assert (p.total>0).all() and (p.share>=0).all() and (p.share<=1).all()
                extra[name+'_J']=p.total;extra[name+'_share']=p.share
            preds=pd.concat([preds,pd.DataFrame(extra,index=preds.index)],axis=1)
            preds['measured_based_gCO2e']=j*grid/3.6e6
            preds['joint_gCO2e']=models['joint'].total*grid/3.6e6
            rows.append(preds)
    for y,name in zip([pd.concat(rows,ignore_index=True),pd.DataFrame(policies),pd.DataFrame(selected),pd.DataFrame(counts)],
                      ['predictions','random_draws','picks','split_sizes']):
        y.to_csv(RESULT/(name+'.csv'),index=False)
    from assess import report
    report()
    from export import export
    export()
if __name__=='__main__':run()
