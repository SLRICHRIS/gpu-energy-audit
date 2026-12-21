"""Evaluate a diagnostic hybrid combining Extra Trees phase share with the kernel's separately tuned total.
Usage: python hybrid.py /path/to/run
No new hyperparameter search; use original archive's training-only fold losses.
"""
import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from balanced import predict,DEFAULT,GRID
from compare import columns,design
out=Path(__file__).resolve().parent
T=root/'validation'/'tune'
def read(p): return pd.read_csv(p,float_precision='round_trip')
calls=read(root/'results'/'Calls_966.csv').query('setup=="H100_x2"')
x=calls[calls.month=='October'].reset_index(drop=True)
z=calls[calls.month=='November'].reset_index(drop=True)
assert len(x)==467 and len(z)==297 and set(x.key).isdisjoint(z.key)
scores=np.load(T/'validation_scores.npy')
selections=read(T/'selections.csv')
assert scores.shape==(202,144,2)
assert np.allclose(read(T/'grid.csv'),np.array(GRID))
rng=np.random.default_rng(2026)
for row in read(root/'results'/'split_sizes.csv').query("study=='jobs'").itertuples():
    for _ in range(100): rng.choice(int(row.n_eligible),int(row.n_selected),replace=False)
xx=design(columns(x))[0]; zz=design(columns(z))[0]
s=(x.part_seconds/x.seconds).to_numpy();r=(z.part_seconds/z.seconds).to_numpy()
tree_total=z.seconds.to_numpy()*np.exp(ExtraTreesRegressor(n_estimators=150,random_state=2026,n_jobs=1).fit(xx,np.log(x.joules/x.seconds)).predict(zz))
fixed=GRID.index(DEFAULT)
items=[]
for ri in range(-1,100):
    selector='trace' if ri<0 else 'uniform'
    repeat=max(0,ri)
    sub=selections[(selections.selection==selector)&(selections.repeat==repeat)]
    idx=sub.row.to_numpy()
    if ri>=0: np.testing.assert_equal(idx,rng.choice(467,47,replace=False))
    else: assert x.key.iloc[idx].tolist()==read(root/'results'/'picks.csv').query("study=='calls'").sort_values('order').key.tolist()
    assert x.key.iloc[idx].tolist()==sub.key.tolist()
    masked=x.copy()
    masked.loc[~masked.index.isin(idx),'part_joules']=np.nan
    assert masked.part_joules.count()==len(set(idx))==47
    cv=scores[0 if ri<0 else 2+2*ri]
    ie,iq=cv.argmin(axis=0);ib=np.mean(cv/cv[fixed],axis=1).argmin()
    fits={k:predict(masked,columns(z),GRID[k]) for k in {ie,iq,ib,fixed}}
    y=masked.part_joules.iloc[idx].to_numpy()/masked.joules.iloc[idx].to_numpy()-s[idx]
    tree=ExtraTreesRegressor(n_estimators=150,random_state=2026,n_jobs=1).fit(xx[idx],y)
    qt=np.clip(r+tree.predict(zz),0,1)
    for method,en,q in [('fixed',*fits[fixed]),('joint_cv',*fits[ib]),('separate_cv',fits[ie][0],fits[iq][1]),('tune_total_fix_share',fits[ie][0],fits[fixed][1]),('extra_trees',tree_total,qt),('hybrid',fits[ie][0],qt)]:
        items.append((selector,repeat,method,en,q))
E=z.joules.to_numpy()
A=z.part_joules.to_numpy()
B=E-A
errors={}
rows=[]
for sel,draw,name,pr,q in items:
    diffs=dict(mape=100*np.abs(pr/E-1),share_pp=100*np.abs(q-A/E),metered_J=np.abs(E*q-A),predicted_J=.5*(np.abs(pr*q-A)+np.abs(pr*(1-q)-B)))
    assert np.allclose(pr*q+pr*(1-q),pr)
    errors[(sel,draw,name)]=diffs
    rows.append(dict(selection=sel,repeat=draw,method=name,**{k:v.mean() for k,v in diffs.items()}))
data=pd.DataFrame(rows)
mx=['mape','share_pp','metered_J','predicted_J']
for path,metrics in [(T/'trees.csv',mx[1:3]),(T/'validation_results.csv',mx)]:
    d=read(path).rename(columns={'model':'method'})
    ref=data.merge(d,on=['selection','repeat','method'],suffixes=('_new','_ref'),validate='one_to_one')
    assert len(ref)==(101 if len(metrics)==2 else 404)
    for k in metrics:
        np.testing.assert_allclose(ref[k+'_new'],ref[k+'_ref'],rtol=1e-10,atol=1e-10)
print('All 101 ET and 404 kernel rows matched with tolerance 1e-10.')
data.to_csv(out/'hybrid_draws.csv',index=False)
print(data.groupby(['selection','method'])[mx].mean().round(5))
print(data.query('selection=="uniform"').groupby('method').predicted_J.quantile([.1,.5,.9]).unstack().round(3))
rng=np.random.default_rng(2026)
G=pd.get_dummies(z.group,dtype=float).to_numpy()
assert G.shape==(297,6)
Wg=rng.multinomial(6,np.full(6,1/6),size=20000)
Wd=rng.multinomial(100,np.full(100,.01),size=20000)/100.
N=Wg@G.sum(axis=0)
def percall(name,metric):
    return np.stack([errors[('uniform',d,name)][metric] for d in range(100)])
np.savez_compressed(out/'losses.npz',**{name+'_'+key:percall(name,key) for name in data.method.unique() for key in mx})
rows=[]
for method,other,key in [('hybrid',name,'predicted_J') for name in ['separate_cv','tune_total_fix_share','extra_trees','joint_cv','fixed']]+[(m,'extra_trees',k) for m in ['fixed','separate_cv'] for k in ['metered_J','share_pp']]:
    diff=percall(method,key)-percall(other,key)
    diff_draw=diff.mean(axis=1)
    diff_group=diff@G
    measures={'draw_only':Wd@diff_draw,'length_only':(Wg@diff_group.mean(axis=0))/N,'crossed':((Wd@diff_group)*Wg).sum(axis=1)/N}
    row=dict(method=method,versus=other,loss=key,delta=diff.mean(),wins=int((diff_draw<0).sum()),length_wins=int((diff_group.mean(axis=0)<0).sum()))
    for tag,v in measures.items(): row[tag+'_lo'],row[tag+'_hi']=np.quantile(v,[.025,.975])
    rows.append(row)
summary=pd.DataFrame(rows); print(summary.round(4).to_string(index=False))
summary.to_csv(out/'hybrid_intervals.csv',index=False)
