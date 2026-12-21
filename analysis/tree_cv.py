"""Training-only tuning for the two tree comparators on H100 calls.

Run in the replication kit after validation/tune/trees.py and additional/hybrid/hybrid.py.
The 100 random draws and the fixed trace set are the original training identifiers.
No November response is used to fit models or choose settings. Models have 150 trees.
Each fit is single-threaded. Independent draws may run on up to four CPU processes.
Set TREE_WORKERS=1 for serial execution.
"""
from pathlib import Path
import os,sys
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode=True
for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from compare import design,columns
from balanced import GRID as kernel_grid, predict as kernel_predict

root=Path(__file__).resolve().parent
out=root/'results'
folds_dir=root/'validation'/'tune'
def read(f): return pd.read_csv(f,float_precision='round_trip')
data=read(out/'Calls_966.csv').query("setup=='H100_x2'")
x=data[data.month=='October'].reset_index(drop=True)
z=data[data.month=='November'].reset_index(drop=True)
assert len(x)==467 and len(z)==297 and set(x.key).isdisjoint(z.key)
xx=design(columns(x))[0]
zz=design(columns(z))[0]
assert xx.shape==(467,7) and zz.shape==(297,7)
s=(x.part_seconds/x.seconds).to_numpy()
r=(z.part_seconds/z.seconds).to_numpy()
e_train=x.joules.to_numpy()
secs=x.seconds.to_numpy()
secs_test=z.seconds.to_numpy()
y_power=np.log(e_train/secs)
cv=GroupKFold(n_splits=5,shuffle=True,random_state=2026)
fold_id=np.full(len(x),-1)
for f,(train,val) in enumerate(cv.split(x,groups=x.group)):
    assert set(x.group.iloc[train]).isdisjoint(x.group.iloc[val])
    fold_id[val]=f
assert (fold_id>=0).all()
# Defaults first for deterministic tie breaking.
grid=[(leaf,nfeat) for leaf in [1,3] for nfeat in [7,4,2]]
models={'random_forest':RandomForestRegressor,'extra_trees':ExtraTreesRegressor}
selections=read(folds_dir/'selections.csv')
selections=selections[selections.selection.isin(['uniform','trace'])]
draws=[]
for (policy,rep),sel in selections.groupby(['selection','repeat']):
    idx=sel.row.to_numpy()
    assert len(idx)==len(set(idx))==47 and (sel.share_validation==1).all()
    assert x.key.iloc[idx].tolist()==sel.key.tolist()
    draws.append((policy,rep,idx))
assert len(draws)==101
scores=np.load(folds_dir/'validation_scores.npy')
assert scores.shape==(202,144,2)
np.testing.assert_allclose(read(folds_dir/'grid.csv'),kernel_grid)
def model(which,k):
    leaf,nfeat=grid[k]
    return models[which](n_estimators=150,random_state=2026,n_jobs=1,
                         max_features=nfeat,min_samples_leaf=leaf)
def tune(which,idx,kind):
    """Pool all held-out errors within target. No response outside idx enters."""
    total=kind=='total'
    y=y_power[idx] if total else x.part_joules.iloc[idx].to_numpy()/e_train[idx]-s[idx]
    assert np.isfinite(y).all()
    losses=[]
    preds={}
    for k in range(len(grid)):
        pred=np.full(len(idx),np.nan)
        for f in range(5):
            val=fold_id[idx]==f
            if not val.any(): continue
            trn=~val
            m=model(which,k).fit(xx[idx[trn]],y[trn])
            pred[val]=m.predict(xx[idx[val]])
        assert np.isfinite(pred).all()
        if total:
            loss=100*np.abs(secs[idx]*np.exp(pred)/e_train[idx]-1).mean()
        else:
            qhat=np.clip(s[idx]+pred,0,1)
            loss=100*np.abs(qhat-(s[idx]+y)).mean()
        losses.append(loss)
    best=int(np.argmin(losses))
    for k in sorted({best,0}):
        p=model(which,k).fit(xx[idx],y).predict(zz)
        preds[k]=secs_test*np.exp(p) if total else np.clip(r+p,0,1)
    return best,losses,preds

def tree_phase_bound(totals, measured):
    """Lower bound on mean absolute error per phase for any division of a fitted total.

    On each call the two signed phase errors sum to the error in total energy.
    The triangle inequality gives half the absolute total error as a lower bound.
    Both forests use the same fitted total across all 100 draws.
    """
    rows = []
    for name, (best, _, predictions) in totals.items():
        mae = float(np.mean(np.abs(predictions[best] - measured)))
        rows.append(dict(method=name + '_tuned', calls=len(measured),
                         total_MAE_J=mae, phase_MAE_lower_bound_J=0.5 * mae))
    bounds = pd.DataFrame(rows)
    bounds.to_csv(out/'tree_phase_bound.csv',index=False)
    print(bounds.round(5).to_string(index=False))

def work(item):
    policy,rep,idx=item
    answers={name:tune(name,idx,'share') for name in models}
    # Complementary estimate for the hybrid sharing the kernel's tuned total.
    trn=x.copy()
    trn.loc[~trn.index.isin(idx),'part_joules']=np.nan
    cv_ix=0 if policy=='trace' else 2+2*rep
    best=scores[cv_ix,:,0].argmin()
    energy=kernel_predict(trn,columns(z),kernel_grid[best])[0]
    return policy,rep,answers,energy

def run():
    workers=max(1,min(4,int(os.environ.get('TREE_WORKERS',str(os.cpu_count() or 1)))))
    print('Workers:',workers,flush=True)
    if workers==1:
        items=[work(j) for j in draws]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            items=[]
            for j,item in enumerate(pool.map(work,draws),1):
                items.append(item)
                if j%10==0: print('Completed',j,'of',len(draws),'reading sets',flush=True)
    totals={name:tune(name,np.arange(len(x)),'total') for name in models}
    # Total targets are unchanged across phase draws. Reuse their pooled CV.
    losses=[]
    def save(which,result,kind,policy,rep):
        best,values,_=result
        for k,v in enumerate(values):
            leaf,features=grid[k]
            losses.append(dict(method=which,target=kind,selection=policy,repeat=rep,
                setting=k,min_samples_leaf=leaf,max_features=features,cv_error=v,selected=int(k==best)))
    for which,t in totals.items(): save(which,t,'total','all',-1)
    fixed=[]
    for policy,rep,answers,kernel_energy in items:
        for which,answer in answers.items():
            save(which,answer,'share',policy,rep)
            en,_,te=totals[which]
            iq,_,tq=answer
            fixed.extend([(policy,rep,which,te[0],tq[0]),
                          (policy,rep,which+'_tuned',te[en],tq[iq]),
                          (policy,rep,'kernel_'+which+'_tuned_share',kernel_energy,tq[iq])])
    fl=pd.DataFrame(losses)
    fl.to_csv(out/'tree_cv_losses.csv',index=False)
    pd.DataFrame(dict(key=x.key,group=x.group,fold=fold_id)).to_csv(out/'tree_cv_folds.csv',index=False)
    print('Selected combinations',fl[fl.selected.eq(1)].groupby(['target','method','selection','setting']).size())
    # All predictions are now fixed. Read held-out energies solely for scoring.
    E=z.joules.to_numpy()
    tree_phase_bound(totals,E)
    A=z.part_joules.to_numpy()
    rows=[]
    errors={}
    mx=['mape','share_pp','metered_J','predicted_J']
    for sel,rep,name,pr,q in fixed:
        diffs=dict(mape=100*np.abs(pr/E-1),share_pp=100*np.abs(q-A/E),
                   metered_J=np.abs(E*q-A),predicted_J=.5*(np.abs(pr*q-A)+np.abs(pr*(1-q)-(E-A))))
        np.testing.assert_allclose(pr*q+pr*(1-q),pr)
        if sel=='uniform': errors[rep,name]=diffs
        rows.append(dict(selection=sel,repeat=rep,method=name,**{k:v.mean() for k,v in diffs.items()}))
    df=pd.DataFrame(rows)
    for path,cols,n in [(folds_dir/'trees.csv',mx[1:3],202),(root/'additional/hybrid/hybrid_draws.csv',mx,101)]:
        prev=read(path).rename(columns={'model':'method'})
        m=df.merge(prev,on=['selection','repeat','method'],validate='one_to_one',suffixes=('_new','_ref'))
        assert len(m)==n
        for k in cols:
            np.testing.assert_allclose(m[k+'_new'],m[k+'_ref'],rtol=1e-10,atol=1e-10)
    df.to_csv(out/'tree_cv_draws.csv',index=False)
    summary=df.groupby(['selection','method'])[mx].mean()
    summary.to_csv(out/'tree_cv_summary.csv')
    print(summary.round(5).to_string())
    # Paired replicate differences, positive when the tuned kernel reduces error.
    prior=np.load(root/'additional'/'hybrid'/'losses.npz')
    g=pd.get_dummies(z.group,dtype=float).to_numpy()
    assert g.shape==(297,6)
    rng=np.random.default_rng(2026)
    wg=rng.multinomial(6,np.full(6,1/6),size=20000)
    wd=rng.multinomial(100,np.full(100,.01),size=20000)/100
    n=wg@g.sum(axis=0)
    def boot(loss): return ((wd@(loss@g))*wg).sum(axis=1)/n
    pairs=[]
    for name in df.method.unique():
        for metric in mx:
            y=np.stack([errors[i,name][metric] for i in range(100)])
            a=prior['separate_cv_'+metric]
            diff=y-a
            dy=boot(y)
            da=boot(a)
            row=dict(method='separate_cv',versus=name,metric=metric,
                     kernel=a.mean(),comparator=y.mean(),reduction=diff.mean(),
                     reduction_pct=100*(1-a.mean()/y.mean()),
                     draw_wins=int((diff.mean(axis=1)>0).sum()),
                     length_wins=int(((diff@g).mean(axis=0)>0).sum()))
            row['lo'],row['hi']=np.quantile(dy-da,[.025,.975])
            row['lo_pct'],row['hi_pct']=np.quantile(100*(1-da/dy),[.025,.975])
            pairs.append(row)
    comp=pd.DataFrame(pairs)
    comp.to_csv(out/'tree_cv_pairs.csv',index=False)
    print(comp.round(5).to_string(index=False))
    old=comp.query("versus=='extra_trees' and metric=='predicted_J'").iloc[0]
    ref=read(root/'additional/hybrid/comparisons.csv').query("method=='separate_cv' and versus=='extra_trees' and metric=='predicted_J'").iloc[0]
    np.testing.assert_allclose([old.reduction,old.lo,old.hi],[-ref.delta,-ref.delta_upper,-ref.delta_lower])
    print('Defaults, draws and paired bootstrap independently matched.')
if __name__=='__main__':run()
