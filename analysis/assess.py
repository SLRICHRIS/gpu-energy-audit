"""Metrics, stress tests, budget curves, random counter draws and grouped paired intervals."""
from prepare import *
import numpy as np
import pandas as pd
def losses(d,name,task):
    if task=='total':return 100*abs(d[name+'_J']/d.joules-1)
    return 100*abs(d[name+'_share']-d.part_joules/d.joules)
def score(d,m):
    j=d.joules
    e=d[m+'_J'];err=abs(e-j)
    t=losses(d,m,'total');s=losses(d,m,'part')
    return dict(n=len(d),mape=t.mean(),median=t.median(),p90=t.quantile(.9),mae_wh=err.mean()/3600,
        weighted_pct=100*err.sum()/j.sum(),bias_pct=100*(e.sum()/j.sum()-1),part_n=s.count(),part_pp=s.mean(),
        part_p90=s.quantile(.9),measured_wh=j.sum()/3600,predicted_wh=e.sum()/3600)
def report():
    d=pd.read_csv(RESULT/'predictions.csv')
    out=[];repeat=[];ci=[]
    draw=pd.read_csv(RESULT/'random_draws.csv')
    ran=draw.groupby(['study','repeat'])[['total_loss','part_loss','n_total','n_parts']].sum().reset_index()
    ran['mape']=ran.total_loss/ran.n_total;ran['part_pp']=ran.part_loss/ran.n_parts
    ran.to_csv(RESULT/'random_summary.csv',index=False)
    rng=np.random.default_rng(SEED)
    for study,g in d.groupby('study',sort=False):
        models=[i[:-2] for i in g if i.endswith('_J') and not g[i].isna().all()]
        subsets={'all':g}
        if study in ['jobs','october']:
            subsets.update({'fold_'+str(k):h for k,h in g.groupby('fold')})
        if study in ['calls','long_context']:
            subsets.update({'bits_'+str(int(k)):h for k,h in g.groupby('cache_bits')})
            subsets.update({'position_'+str(k):h for k,h in g.groupby('unit')})
            subsets.update({'seen_'+str(k):h for k,h in g.groupby('seen_counts')})
        if study=='jobs':subsets.update({k:h for k,h in g.groupby('setup')})
        for subset,h in subsets.items():
            for m in models:
                assert h[m+'_J'].notna().all()
                out.append(dict(study=study,subset=subset,model=m,**score(h,m)))
        if study not in ['jobs','calls']:continue
        # Ratio of sums, resampling a whole language group or a whole starting length.
        uid,ix=np.unique(g.unit,return_inverse=True)
        samples=rng.multinomial(len(uid),[1/len(uid)]*len(uid),size=20000)
        for task in ('total','part'):
            a=losses(g,'joint',task)
            counts=np.bincount(ix,weights=a.notna().astype(float))
            size=samples@counts
            for m in models:
                delta=a-losses(g,m,task)
                sums=np.bincount(ix,weights=delta.fillna(0))
                sims=(samples@sums)[size>0]/size[size>0]
                lo,hi=np.quantile(sims,[.025,.975])
                ci.append(dict(study=study,task=task,reference=m,delta=delta.mean(),low=lo,high=hi,
                             groups=(counts>0).sum(),draws=len(sims),better_groups=((sums<0)&(counts>0)).sum()))
    table=pd.DataFrame(out)
    table.to_csv(RESULT/'metrics.csv',index=False)
    pd.DataFrame(ci).to_csv(RESULT/'paired_intervals.csv',index=False)
    print(table.query('subset=="all" and study in ["jobs","calls"]')[['study','model','mape','mae_wh','part_pp','weighted_pct']].round(4).to_string(index=False))
    print(ran.groupby('study')[['mape','part_pp']].agg(['mean','std']).round(4))
if __name__=='__main__':report()
