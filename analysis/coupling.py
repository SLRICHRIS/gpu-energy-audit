import pandas as pd, numpy as np
from scipy.spatial.distance import cdist
from pathlib import Path
res=Path('results')
def data(f):
    return pd.read_csv(res/(f+'.csv'), float_precision='round_trip')
pred=data('predictions')
picks=data('picks')
def kernel(A,B):
    A,B=np.array(A).T,np.array(B).T
    sd=np.std(A,axis=0)
    sd[sd<1e-12]=1
    return 1+np.exp(-cdist(B/sd,A/sd,metric='sqeuclidean')/(2*len(sd)))
def feat(d,study):
    I,O,T,t=(d[c].values for c in ('input_tokens','output_tokens','seconds','part_seconds'))
    if study=='calls':
        F,b=d.fresh_tokens.values,d.cache_bits.values
        return ([np.log(I),np.log1p(F), np.log(t), np.log((1+F)/t)],[np.log(I*b/16),np.log(O/(T-t))])
    return ([np.log(T),np.log(I/T),np.log(O/T),t/T],)*2
def comp(x,y,b,h,study):
    sx=x.part_seconds.values/x.seconds.values
    sy=y.part_seconds.values/y.seconds.values
    x1=np.r_[sx,(sx*(1-sx))[b]]
    x2=np.r_[1-sx,-(sx*(1-sx))[b]]
    y1=np.r_[sy, (sy*(1-sy))[h]]
    y2=np.r_[1-sy, -(sy*(1-sy))[h]]
    C=np.r_[np.arange(len(x)),b]
    R=np.r_[np.arange(len(y)),h]
    a,c=feat(x,study)
    r,f=feat(y,study)
    return np.outer(y1,x1)*kernel(a,r)[np.ix_(R,C)]+np.outer(y2,x2)*kernel(c,f)[np.ix_(R,C)]
def check(study):
    dat=data('Calls_966' if study=='calls' else 'Jobs_500').set_index('key')
    all_err=[]
    for fold in ([1] if study=='calls' else range(1,6)):
        tests=dat[(dat.month=='November') if study=='calls' else (dat.fold==fold)]
        trains=dat[(dat.month=='October') if study=='calls' else (dat.fold!=fold)]
        for setup,z in tests.groupby('setup'):
            x=trains[trains.setup==setup]
            n=len(x)
            m=len(z)
            ix=picks[(picks.study==study)&(picks.fold==fold)&(picks.setup==setup)].sort_values('order').key
            b=x.index.get_indexer(ix)
            assert np.all(b>=0)
            D=comp(x,x,b,b,study)+np.eye(n+len(b))*.02
            W=comp(x,z,b,np.arange(m),study)
            base=np.median(x.joules/x.seconds)
            H=((x.part_joules-x.part_seconds/x.seconds*x.joules)/(base*x.seconds)).values[b]
            target=np.r_[x.joules/(x.seconds*base)-1,H]
            expected=pred[(pred.study==study)&(pred.fold==fold)&(pred.setup==setup)].set_index('key').loc[z.index]
            err=pd.DataFrame({'unit':(z.position.astype(str) if study=='calls' else z.group)})
            for variant in ('joint','uncoupled'):
                if variant=='uncoupled':
                    D[:n,n:]=D[n:,:n]=0
                    W[:m,n:]=W[m:,:n]=0
                out=W@np.linalg.solve(D,target)
                energy=base*z.seconds*np.maximum(1+out[:m],1e-8)
                frac=(z.part_seconds/z.seconds+z.seconds*base*out[m:]/energy).clip(0,1)
                np.testing.assert_allclose(energy,expected.joint_J if variant=='joint' else expected.no_parts_J,rtol=1e-9)
                if variant=='joint': np.testing.assert_allclose(frac,expected.joint_share,atol=1e-9)
                err[variant+'_mape']=100*abs(energy/z.joules-1)
                err[variant+'_share']=100*abs(frac-z.part_joules/z.joules)
            all_err.append(err)
    scores=pd.concat(all_err)
    print(study, scores.mean(numeric_only=True),scores.count())
    print('groups',scores.unit.nunique())
    if study=='calls':print(scores.groupby('unit').mean())
    rng=np.random.default_rng(2026)
    for name in ('mape','share'):
        gain=scores['uncoupled_'+name]-scores['joint_'+name]
        grp=gain.groupby(scores.unit).agg(['sum','count'])
        n=len(grp)
        draws=rng.multinomial(n,np.full(n,1/n),size=20000)
        print('uncoupled minus joint',name,gain.mean(),np.quantile((draws@grp['sum'].values)/(draws@grp['count'].values), [.025,.975]), 'win count', (gain>0).sum(), 'group count', (grp['sum']>0).sum())
    scores.to_csv('results/paired_'+study+'.csv')
for s in ['calls','jobs']:
    check(s)
