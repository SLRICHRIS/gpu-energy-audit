"""Choose a total-energy estimator strictly inside each training partition."""
from run import datasets, columns, splits, SEED, RESULT
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from compact import Compact
from compare import design
from windows import load
from variable import source

def cases():
    a,b,_=datasets()
    for study,fold,tr,te in splits(a,b):
        if study not in ('jobs','calls'):continue
        for setup,g in te.groupby('setup'):
            yield study,fold,tr.loc[tr.setup==setup].reset_index(drop=True),g.reset_index(drop=True)
    w=load()
    h=w[w.setup=='H100_x2']
    yield 'windows',1,h[h.month=='October'].reset_index(drop=True),h[h.month=='November'].reset_index(drop=True)
    yield 'gemma',1,source('alpaca'),source('codefeedback').dropna(subset=['input_tokens']).reset_index(drop=True)

def inner_folds(study,x):
    if study in ['jobs','calls']:
        for tr,va in GroupKFold(n_splits=5).split(x,groups=x.group):
            yield tr,va
    else:
        group=x.position if study=='windows' else pd.qcut(x.output_tokens,5,labels=False)
        for level in sorted(group.unique()):
            yield np.flatnonzero(group!=level),np.flatnonzero(group==level)

def straight(x,z):
    line=LinearRegression().fit(x[['seconds']],x.joules)
    return np.maximum(1.e-8,line.predict(z[['seconds']]))

def choose(study,train):
    # Whitelist training features, totals and the training grouping key.
    x=columns(train)
    x['joules']=train.joules
    if study in ['jobs','calls']:x['group']=train.group
    elif study=='windows':x['position']=train.position
    folds=[]
    for f,(a,b) in enumerate(inner_folds(study,x),1):
        z=columns(x.iloc[b])
        tr=x.iloc[a]
        row=pd.DataFrame(dict(which=b,inner=f,truth_J=x.joules.to_numpy()[b],
                              line_J=straight(tr,z),compact_J=Compact(tr,32).predict(z).total))
        folds.append(row)
    pred=pd.concat(folds,ignore_index=True)
    pred['key']=train.key.to_numpy()[pred.which]
    assert len(pred)==len(train) and pred.which.is_unique
    for method in ('line','compact'):
        pred[method+'_ape']=100*abs(pred[method+'_J']/pred.truth_J-1)
    detail=pred.groupby('inner',sort=True).agg(n=('key','size'),line=('line_ape','mean'),compact=('compact_ape','mean')).reset_index()
    detail['gain']=detail.line-detail.compact
    delta=detail.gain.mean()
    se=detail.gain.std(ddof=1)/np.sqrt(len(detail))
    action='compact' if delta>se else 'line'
    return dict(n_train=len(x),folds=len(detail),line_mape=detail.line.mean(),
                compact_mape=detail.compact.mean(),gain=delta,paired_se=se,
                choice=action,lower_mean='compact' if delta>0 else 'line'),detail,pred

def fit(x,z,pick):
    # No response columns provided in z. One phase-reading set serves both choices.
    p=straight(x,z)
    m=Compact(x,32)
    before=m.predict(z).total
    ix=m.choose(x)
    m.phases(x,ix)
    after=m.predict(z)
    A=design(x)[0]
    B=design(z)[0]
    scale=StandardScaler().fit(A)
    E=x.joules.to_numpy()
    t=x.seconds.to_numpy()
    T=z.seconds.to_numpy()
    resid=(E-straight(x,x))/t
    correction=Ridge(alpha=.1).fit(scale.transform(A),resid).predict(scale.transform(B))
    tree=ExtraTreesRegressor(n_estimators=150,random_state=SEED,n_jobs=1).fit(A,np.log(E/t))
    out=dict(line=p,compact=after.total,compact_totals=before,
             extra_trees=T*np.exp(tree.predict(B)),residual=np.maximum(1.e-8,p+T*correction))
    out['routed']=out[pick['choice']]
    out['lower_mean']=out[pick['lower_mean']]
    out['routed_totals']=before if pick['choice']=='compact' else p
    for v in out.values():assert (v>0).all() and np.isfinite(v).all()
    return out,after.share if len(ix) else np.full(len(z),np.nan),ix

def run():
    actions=[];detail=[];inner=[];outer=[];selections=[]
    for name,fold,x,y in cases():
        assert set(x.key).isdisjoint(y.key)
        meta=dict(study=name,fold=fold,setup=x.setup.iloc[0])
        pick,partial,raw=choose(name,x)
        preds,q,ix=fit(x,columns(y),pick)
        actions.append(dict(**meta,**pick,n_selected=len(ix),n_test=len(y)))
        selections.extend(dict(**meta,order=i+1,key=x.key.iloc[j]) for i,j in enumerate(ix))
        detail.append(partial.assign(**meta))
        inner.append(raw.assign(**meta))
        outer.append(y[['key','joules','part_joules']].copy().assign(
            **meta,choice=pick['choice'],share=q,**{c+'_J':v for c,v in preds.items()}))
    s=pd.DataFrame(actions)
    s.to_csv(RESULT/'route_decisions.csv',index=False)
    pd.DataFrame(selections).to_csv(RESULT/'route_picks.csv',index=False)
    pd.concat(detail,ignore_index=True).to_csv(RESULT/'route_folds.csv',index=False)
    pd.concat(inner,ignore_index=True).to_csv(RESULT/'route_inner.csv',index=False)
    allpred=pd.concat(outer,ignore_index=True)
    allpred.to_csv(RESULT/'route_predictions.csv',index=False)
    rows=[]
    for study,d in allpred.groupby('study',sort=False):
        for key in preds:
            total=d[key+'_J']
            err=total-d.joules
            per_phase=None
            if key=='routed' and d.part_joules.notna().any():
                per_phase=.5*((d.share*total-d.part_joules).abs()+((1-d.share)*total-d.joules+d.part_joules).abs()).mean()
            rows.append(dict(study=study,method=key,n=len(d),mape=100*(err.abs()/d.joules).mean(),
                             mae_J=err.abs().mean(),bias_pct=100*err.sum()/d.joules.sum(),
                             phase_mae_J=per_phase))
    score=pd.DataFrame(rows)
    score.to_csv(RESULT/'route_scores.csv',index=False)
    print(s.groupby(['study','choice']).size())
    print(s.tail(3).round(5).to_string(index=False))
    print(score.pivot(index='study',columns='method',values='mape').round(5).to_string())

if __name__=='__main__':run()
