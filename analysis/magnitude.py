"""Analyze allocation in joules. Measured totals are used only in the explicitly labelled allocation mode."""
import numpy as np
import pandas as pd
from itertools import product
from prepare import RESULT
def read(n):return pd.read_csv(RESULT/(n+'.csv'))
def estimates(x):
    for name in ['no_parts','extra_trees','joint']:
        yield name,x[name+'_J'].to_numpy(),x[name+'_share'].to_numpy()
    yield 'tree_total_joint_share',x.extra_trees_J.to_numpy(),x.joint_share.to_numpy()
    for name in ['no_parts','extra_trees','joint']:
        yield 'meter_plus_'+name,x.joules.to_numpy(),x[name+'_share'].to_numpy()

def score(x,m,e,q):
    y=x.joules.to_numpy();a=x.part_joules.to_numpy()
    use=np.isfinite(a)
    mape=100*abs(e/y-1).mean() if not m.startswith('meter_plus') else np.nan
    ea=np.mean(abs((e*q-a)[use]));eb=np.mean(abs((e*(1-q)-(y-a))[use]))
    return dict(model=m,total_n=len(x),phase_n=use.sum(),total_mape=mape,split_pp=100*abs((q-a/y)[use]).mean(),
                first_mae_J=ea,rest_mae_J=eb,mean_phase_mae_J=(ea+eb)/2)
def analyze():
    p=read('predictions'); c=read('coverage_predictions')
    z=p.query('study=="calls"').merge(read('Calls_966')[['key','sequence','position']],validate='one_to_one')
    rows=[];stats=[];contrasts=[]
    for key,x in z.groupby('sequence'):
        assert len(x)==9
        A=x.part_joules.sum();B=x.joules.sum()-A
        for m,e,q in estimates(x):
            a=(e*q).sum(); b=e.sum()-a
            rows.append(dict(sequence=key,start=x.position.iloc[0],bits=x.cache_bits.iloc[0],model=m,
             true_first_J=A,true_rest_J=B,estimated_first_J=a,estimated_rest_J=b,
             first_abs_J=abs(a-A),rest_abs_J=abs(b-B),mean_abs_J=(abs(a-A)+abs(b-B))/2,
             share_abs_pp=100*abs(a/(a+b)-A/(A+B)),larger_correct=int((a>b)==(A>B))))
    r=pd.DataFrame(rows); r.to_csv(RESULT/'magnitude_sequences.csv',index=False)
    names=['first_abs_J','rest_abs_J','mean_abs_J','share_abs_pp']
    seq=r.groupby('model')[names].mean()
    seq['larger_correct']=r.groupby('model').larger_correct.sum()
    seq.to_csv(RESULT/'magnitude_summary.csv')
    print(seq.round(4).to_string())
    for f in names:
        tab=r.pivot(index=['start','sequence'],columns='model',values=f)
        for mode in ['','meter_plus_']:
            delta=tab[mode+'no_parts']-tab[mode+'joint']
            h=delta.groupby(level=0).agg(['sum','size']).to_numpy()
            combos=np.array(list(product(range(len(h)),repeat=len(h))))
            t=h[combos].sum(axis=1)
            q=np.quantile(t[:,0]/t[:,1],[.025,.975])
            contrasts.append(dict(mode=mode or 'estimated',metric=f,drop=delta.mean(),low=q[0],high=q[1],
                                  wins=(delta>0).sum(),lengths_improved=(h[:,0]>0).sum(),resamples=len(combos)))
    dif=pd.DataFrame(contrasts);dif.to_csv(RESULT/'magnitude_paired.csv',index=False);print(dif.round(4).to_string(index=False))
    for study,x in p.groupby('study'):
        for m,e,q in estimates(x):
            stats.append(dict(training=study,design=-1,subset='all',**score(x,m,e,q)))
    for j,g in c.groupby('design'):
        for subset,x in [('all',g),('short',g[g.position<=65536]),('long',g[g.position>=131072])]:
            for m,e,q in estimates(x):
                stats.append(dict(training='mixed' if j else 'short_fit',design=j,subset=subset,**score(x,m,e,q)))
    df=pd.DataFrame(stats);df.to_csv(RESULT/'composition_designs.csv',index=False)
    out=df.drop(columns='design').groupby(['training','subset','model']).mean()
    out.to_csv(RESULT/'composition_summary.csv')
    print(out.reset_index().query('training in ["mixed","short_fit"] and subset=="long" or training in ["calls","jobs"]').round(4).to_string(index=False))
if __name__=='__main__':analyze()
