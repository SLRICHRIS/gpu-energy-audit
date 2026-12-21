"""Training-only grid search with a fixed phase-reading budget (Section IV).
Run this from the extracted analysis directory after run.py. Defaults and the
grid are held constant across the five outer language folds and the date split.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from sklearn.model_selection import GroupKFold
from model import features,gram,blocks,arr,TwoClocks
from compare import columns
P=Path('results')
def data(name):
    return pd.read_csv(P/(name+'.csv'),float_precision='round_trip')
DEFAULT=(1.,1.,.02,.02)
GRID=list(product([.5,1.,2.],[.5,1.,2.],[.0002,.002,.02,.2],[.0002,.002,.02,.2]))
keys=['length','second_variance','total_noise','contrast_noise']

def predict(x,z,params,coupled=True):
    # Only nonmissing training phase readings are admitted to the joint system.
    ell,rho,lp,lh=params
    u,v=features(x)
    w,b=features(z)
    t,T=arr(x.seconds),arr(z.seconds)
    s,r=arr(x.part_seconds)/t,arr(z.part_seconds)/T
    j=np.flatnonzero(x.part_joules.notna().values)
    e=arr(x.joules)
    ref=np.median(e/t)
    y=np.r_[e/t/ref-1,(arr(x.part_joules)[j]-s[j]*e[j])/t[j]/ref]
    K,L,_,H=blocks(gram(u,u,ell),rho*gram(v,v,ell),s,s)
    A,B,C,D=blocks(gram(u,w,ell),rho*gram(v,b,ell),s,r)
    if not coupled:
        L[:]=0
        B[:]=0
        C[:]=0
    mat=np.block([[K+lp*np.eye(len(x)),L[:,j]],[L.T[j],H[np.ix_(j,j)]+lh*np.eye(len(j))]])
    a=cho_solve(cho_factor(mat),y)
    power=np.maximum(1+np.c_[A,B[:,j]]@a,1e-8)
    contrast=np.c_[C,D[:,j]]@a
    return power*T*ref,np.clip(r+contrast/power,0,1)

def tune(x):
    ix=list(GroupKFold(n_splits=5,shuffle=True,random_state=2026).split(x,groups=x.group))
    splits=[(x.iloc[i],columns(x.iloc[j]),arr(x.joules)[j],arr(x.part_joules)[j]/arr(x.joules)[j]) for i,j in ix]
    assert all(set(x.group.iloc[i]).isdisjoint(set(x.group.iloc[j])) for i,j in ix)
    # With no available shares, the contrast penalty has no effect.
    losses=[]
    for par in GRID:
        if not x.part_joules.notna().any() and par[-1]!=.02:continue
        ae=aq=0.
        for a,z,E,q in splits:
            en,sh=predict(a,z,par)
            ae+=np.abs(en/E-1).sum()
            aq+=np.nansum(np.abs(sh-q))
        losses.append([*par,100*ae/len(x),100*aq/max(1,x.part_joules.count())])
    cv=pd.DataFrame(losses,columns=keys+['total','share'])
    base=cv[(cv[keys]==DEFAULT).all(axis=1)].iloc[0]
    cv['loss']=cv.total/base.total
    if x.part_joules.count():
        cv['loss']=(cv.loss+cv.share/base.share)/2
    return cv,tuple(cv.loc[cv.loss.idxmin(),keys].values)

def main():
    picks=data('picks')
    saved=data('predictions')
    rows=[];table=[]
    for study,df,folds in [('calls',data('Calls_966'),[1]),('jobs',data('Jobs_500'),range(1,6))]:
        for f in folds:
            test=df.month.eq('November') if study=='calls' else df.fold.eq(f)
            for config,z in df[test].groupby('setup'):
                x=df[~test & df.setup.eq(config)].copy()
                pilot=TwoClocks(x,columns(x.iloc[:1]))
                B=pilot.choose()
                selected=x.iloc[B].key.to_list()
                assert selected==picks[(picks.study==study)&(picks.fold==f)&(picks.setup==config)].sort_values('order').key.to_list()
                x.loc[~x.key.isin(selected),'part_joules']=np.nan
                assert x.part_joules.count()==len(selected)
                cv,best=tune(x)
                table.append(cv.assign(study=study,fold=f,setup=config,chosen=cv.loss==cv.loss.min()))
                print(study,f,config,len(B),best,flush=True)
                truth=saved[(saved.study==study)&(saved.fold==f)&(saved.setup==config)].set_index('key').loc[z.key]
                for method,par in [('fixed',DEFAULT),('balanced',best),('matched_uncoupled',best)]:
                    en,q=predict(x,columns(z),par,method!='matched_uncoupled')
                    if method=='fixed':
                        np.testing.assert_allclose(en,arr(truth.joint_J),rtol=1e-9)
                        np.testing.assert_allclose(q,arr(truth.joint_share),atol=1e-9)
                    E=arr(z.joules); A=arr(z.part_joules)
                    rows.append(pd.DataFrame(dict(study=study,fold=f,setup=config,key=z.key,method=method,
                        estimate_J=en,estimate_share=q,mape=100*abs(en/E-1),share_pp=100*abs(q-A/E),
                        phase_metered_J=abs(E*q-A),phase_predicted_J=(abs(en*q-A)+abs(en*(1-q)-(E-A)))/2)))
    cv=pd.concat(table,ignore_index=True)
    cv.to_csv(P/'balanced_cv.csv',index=False)
    out=pd.concat(rows,ignore_index=True)
    out.to_csv(P/'balanced_predictions.csv',index=False)
    print(out.groupby(['study','method'])[['mape','share_pp','phase_metered_J','phase_predicted_J']].mean().to_string())
if __name__=='__main__':
    main()
