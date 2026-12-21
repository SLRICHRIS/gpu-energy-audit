"""Length-clustered sensitivity of the first-call comparison. Run after check_starts.py."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from itertools import product
out=Path(__file__).resolve().parent
p=pd.read_csv(out.parent/'starts'/'trace_predictions.csv',float_precision='round_trip')
assert len(p)==297 and p.start.sum()==33
assert p.position.nunique()==6
draws=np.array(list(product(range(6),repeat=6)))
assert len(draws)==46656
results=[]
for label,mask in [('first',p.start),('later',~p.start),('all',p.start.notna())]:
    f=p.loc[mask]
    actual=f.part_joules/f.joules
    bylength=pd.get_dummies(f.position,dtype=float)
    n=bylength.sum(axis=0).to_numpy()
    for a,b in [('joint','uncoupled'),('joint','no_parts'),('joint','extra_trees'),('joint','mean'),('separate_cv','uncoupled_cv_matched'),('separate_cv','extra_trees')]:
        # Positive values favour the first model. Resample only starting lengths.
        delta=100*((f[b+'_share']-actual).abs()-(f[a+'_share']-actual).abs()).to_numpy()
        sums=delta@bylength.to_numpy()
        bootstrap=sums[draws].sum(axis=1)/n[draws].sum(axis=1)
        lo,hi=np.percentile(bootstrap,[2.5,97.5])
        drop=(sums.sum()-sums)/(n.sum()-n)
        results.append(dict(subset=label,n_calls=len(delta),model=a,comparator=b,improvement_pp=delta.mean(),lo_pp=lo,hi_pp=hi,better_calls=int((delta>0).sum()),better_lengths=int((sums>0).sum()),min_omit_length=drop.min(),max_omit_length=drop.max()))
tab=pd.DataFrame(results)
tab.to_csv(out/'paired_starts.csv',index=False)
print(tab.round(4).to_string(index=False))
