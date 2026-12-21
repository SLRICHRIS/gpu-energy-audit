"""Optional exploratory comparisons on the same 297 calls and 100 draws. Run after hybrid.py."""
from pathlib import Path
import sys,os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
d=np.load(out/'losses.npz')
Z=pd.read_csv(Path(sys.argv[1])/'results'/'Calls_966.csv').query("month=='November'").reset_index(drop=True)
rng=np.random.default_rng(2026)
w=rng.integers(0,100,size=(20000,100))
sets=[('fixed','extra_trees','metered_J'),('hybrid','separate_cv','predicted_J'),('hybrid','tune_total_fix_share','predicted_J'),('hybrid','extra_trees','predicted_J'),('tune_total_fix_share','extra_trees','predicted_J'),('separate_cv','extra_trees','predicted_J')]
for a,b,m in sets:
    x,y=d[a+'_'+m],d[b+'_'+m]
    x1=x.mean(axis=1);y1=y.mean(axis=1)
    print(a,b,m,'reduction',1-x.mean()/y.mean(),'wins',sum(x1<y1),'mean',x.mean(),y.mean(),'largest',x1.max(),y1.max())
    for q in [.5,.9]:
        vals=np.quantile(x1[w],q,axis=1)-np.quantile(y1[w],q,axis=1)
        print('q',q, 'diff',np.quantile(x1,q)-np.quantile(y1,q),'interval',np.quantile(vals,[.025,.975]))
    print('LO-length-out range', np.quantile([(x-y)[:,(Z.group!=g).to_numpy()].mean() for g in Z.group.unique()],[0,1]))
G=pd.get_dummies(Z.group,dtype=float).to_numpy()
rng=np.random.default_rng(2026)
Wg=rng.multinomial(6,np.full(6,1/6),size=20000)
Wd=rng.multinomial(100,np.full(100,.01),size=20000)/100.
N=Wg@G.sum(axis=0)
rows=[]
for a,b,m in sets:
    x,y=d[a+'_'+m],d[b+'_'+m]
    X=((Wd@(x@G))*Wg).sum(axis=1)/N
    Y=((Wd@(y@G))*Wg).sum(axis=1)/N
    diff=x-y
    row=dict(method=a,versus=b,metric=m,delta=diff.mean(),reduction_pct=100*(1-x.mean()/y.mean()),draw_wins=int((diff.mean(axis=1)<0).sum()),length_wins=int(((diff@G).mean(axis=0)<0).sum()))
    row['delta_lower'],row['delta_upper']=np.quantile(X-Y,[.025,.975])
    row['pct_lower'],row['pct_upper']=np.quantile(100*(1-X/Y),[.025,.975])
    row['leave_one_length_out_min'],row['leave_one_length_out_max']=np.quantile([diff[:,(Z.group!=g).to_numpy()].mean() for g in Z.group.unique()],[0,1])
    rows.append(row)
df=pd.DataFrame(rows)
df.to_csv(out/'comparisons.csv',index=False)
print(df.round(4).to_string(index=False))
