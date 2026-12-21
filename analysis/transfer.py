"""Target calibration curves with observed totals, never target phase labels."""
from run import datasets,columns,RESULT,BASE
from compact import Compact
from sklearn.linear_model import Ridge,LinearRegression
from scipy.optimize import nnls
from copy import deepcopy
import json
import numpy as np
import pandas as pd

BUDGETS=(4,8,16,32,64,128,256,467)

def inputs(b):
    files={f:[json.loads(s)['t0'] for s in (BASE/'source/cache_raw'/f).read_text().splitlines()]
           for f in b.source_file.unique()}
    order=b.assign(t0=[files[f][i-1] for f,i in zip(b.source_file,b.record)]).sort_values('t0')
    octo=order[order.month=='October']
    src=octo[octo.setup=='H100_x1'].reset_index(drop=True)
    tr=octo[octo.setup=='H100_x2'].reset_index(drop=True)
    te=order[order.month=='November'].reset_index(drop=True)
    assert (len(src),len(tr),len(te))==(202,467,297)
    assert (src.t0+src.seconds).max()<tr.t0.min() and (tr.t0+tr.seconds).max()<te.t0.min()
    assert te.setup.eq('H100_x2').all() and tr.t0.is_unique
    return src,tr,te

def clean(x):
    return columns(x).assign(joules=x.joules.to_numpy(),part_joules=np.nan)

def design(x):
    s=(x.part_seconds/x.seconds).to_numpy()
    return np.c_[s,s*np.log1p(x.fresh_tokens/65536),
                   (1-s)*np.log1p(x.input_tokens*x.cache_bits/(16*65536))]

def source_predict(m,z):
    return m.predict(columns(z).assign(setup='H100_x1'))

def fit_source(src):
    m=Compact(src)
    ix=m.choose(src)
    m.phases(src,ix)
    return m,ix

def predict(m,x,z):
    """The target calibration and evaluation matrices have a strict column allowlist."""
    x=clean(x)
    z=columns(z)
    n=len(x)
    assert not x.part_joules.notna().any()
    t,T=x.seconds.to_numpy(),z.seconds.to_numpy()
    j=x.joules.to_numpy()
    y=np.log(j/t)
    p0=source_predict(m,x).total*2/t
    p1=source_predict(m,z).total*2/T
    a,A=design(x),design(z)
    out={'direct':p1*T,'scalar':p1*T*np.exp(np.mean(y-np.log(p0)))}
    reg_sets={'calibrated':[0,1,2,3],'fixed_slope':[0,1,2],'clock_only':[0,3]}
    aug=np.c_[a,np.log(p0)]
    test=np.c_[A,np.log(p1)]
    coeff=[]
    for label,idx in reg_sets.items():
        reg=Ridge(alpha=.02).fit(aug[:,idx],y-np.log(p0))
        out[label]=p1*T*np.exp(reg.predict(test[:,idx]))
        b=np.zeros(4)
        b[idx]=reg.coef_
        coeff.append(dict(n=n,method=label,intercept=reg.intercept_,clock=b[0],fresh=b[1],
                           context=b[2],extra_source_log=b[3]))
    out['local_ridge']=T*np.exp(Ridge(alpha=.02).fit(a,y).predict(A))
    out['local_median']=T*np.median(j/t)
    out['local_affine']=np.maximum(1e-8,LinearRegression().fit(t[:,None],j).predict(T[:,None]))
    b=nnls(np.c_[a[:,0],1-a[:,0]],j/t)[0]
    out['local_two_power']=T*(A[:,0]*b[0]+(1-A[:,0])*b[1])
    out['local_compact']=Compact(x).predict(z).total
    adapt=deepcopy(m)
    adapt.totals(x.assign(setup='H100_x1',joules=j/2))
    out['source_update']=2*source_predict(adapt,z).total
    assert all(np.isfinite(v).all() and min(v)>0 for v in out.values())
    return out,coeff

def score(z,outputs):
    e=z.joules.to_numpy()
    rows=[]
    for name,p in outputs.items():
        for col in ['all','cache_bits','position']:
            groups=[('all',np.arange(len(z)))] if col=='all' else z.groupby(col).indices.items()
            for level,ix in groups:
                a=p[ix]-e[ix]
                rows.append(dict(method=name,subset=col,level=level,count=len(ix),
                                 mape_pct=100*np.mean(abs(a/e[ix])),mae_J=np.mean(abs(a)),
                                 bias_pct=100*a.sum()/e[ix].sum(),predicted_Wh=p[ix].sum()/3600,
                                 measured_Wh=e[ix].sum()/3600))
    return rows

def matched(first,z,idx):
    # The 4-row total-only fit needs at most four feature columns per phase.
    # Vectorized local controls reduce 10,626 repeat fits to small linear systems.
    from model import features
    t=first.seconds.to_numpy()[idx]
    j=first.joules.to_numpy()[idx]
    T=z.seconds.to_numpy()
    y=z.joules.to_numpy()
    def loss(pred):
        return 100*np.mean(abs(pred/y-1),axis=1)
    power=j/t
    med=np.median(power,axis=1)
    out={'local_median':loss(T[None,:]*med[:,None])}
    tx=t-t.mean(axis=1,keepdims=True)
    slope=(j*tx).sum(axis=1)/(tx*tx).sum(axis=1)
    out['local_affine']=loss(np.maximum(1e-8,j.mean(axis=1)[:,None]+slope[:,None]*(T[None,:]-t.mean(axis=1)[:,None])))
    a=design(first)[idx]
    A=design(z)
    centered=a-a.mean(axis=1,keepdims=True)
    mean_log=np.mean(np.log(power),axis=1)
    mtx=centered.transpose(0,2,1)
    coef=np.linalg.solve(mtx@centered+.02*np.eye(3),mtx@np.log(power)[:,:,None])
    y0=mean_log-(a.mean(axis=1)*coef[:,:,0]).sum(axis=1)
    out['local_ridge']=loss(np.exp(y0[:,None]+coef[:,:,0]@A.T)*T)
    s=a[:,:,0]
    r=A[:,0]
    M=np.stack([s,1-s],axis=2)
    mt=M.transpose(0,2,1)
    rhs=(mt@power[:,:,None])
    b=np.linalg.solve(mt@M,rhs)[:,:,0]
    for i in [0,1]:
        mask=b[:,i]<0
        b[mask,i]=0
        c=1-i
        b[mask,c]=rhs[mask,c,0]/(M[:,:,c]**2).sum(axis=1)[mask]
    out['local_two_power']=loss((b[:,0,None]*r+b[:,1,None]*(1-r))*T)
    fx=features(first)
    fz=features(z)
    scores=[]
    for start in range(0,len(idx),128):
        ix=slice(start,start+128)
        n=len(idx[ix])
        K=np.zeros((n,4,4))
        H=np.zeros((n,len(z),4))
        for f,g,tx,tz in zip(fx,fz,[s,1-s],[r,1-r]):
            X=f[idx[ix]]
            sd=X.std(axis=1,keepdims=True)
            sd[sd<1.e-14]=1.
            def kernel(Y):
                return 1+np.exp(-np.sum(((X[:,None,:,:]-Y[:,:,None,:])/sd[:,None,:,:])**2,axis=3)/(2*f.shape[1]))
            K+=kernel(X)*tx[ix,:,None]*tx[ix,None,:]
            H+=kernel(g[None,:,:])*tz[None,:,None]*tx[ix,None,:]
        w=np.linalg.solve(K+.02*np.eye(4),(power[ix]/med[ix,None]-1)[:,:,None])
        scores.extend(loss(T*med[ix,None]*np.maximum(1.e-8,1+(H@w)[:,:,0])))
    out['local_compact']=np.array(scores)
    return out

def sensitivity(model,tr,te):
    from itertools import combinations
    first=tr.iloc[:24]
    assert first['mode'].eq('sweep').all() and first.cached_tokens.eq(0).all()
    L=first.group.str.split('_').str[-1].astype(int).to_numpy()
    j=first.joules.to_numpy()
    idx=np.array(list(combinations(range(len(first)),4)))
    ratio=np.log(j/(2*source_predict(model,first).total))
    factor=np.exp(ratio[idx].mean(axis=1))
    pred=2*source_predict(model,te).total
    e=te.joules.to_numpy()
    raw=100*np.mean(abs(pred/e-1))
    mape=np.array([100*np.mean(abs(a*pred/e-1)) for a in factor])
    consecutive=idx[:,-1]-idx[:,0]==3
    subsets=dict(all_sets=np.ones(len(idx),bool),contiguous=consecutive,
      disjoint=consecutive&(idx[:,0]%4==0),source_range=L[idx].max(axis=1)<=65536,
      same_lengths=(np.sort(L[idx],axis=1)==np.sort(L[:4])).all(axis=1))
    records=pd.DataFrame(idx+1,columns=['order1','order2','order3','order4'])
    records=records.assign(factor=factor,mape_pct=mape,beats_direct=mape<raw,
                     calibration_Wh=j[idx].sum(axis=1)/3600,**subsets)
    controls=matched(first,te,idx)
    for name,errors in controls.items():
        records[name]=errors
    records.to_csv(RESULT/'transfer_four_sets.csv',index=False)
    matched_scores=[]
    for subset,mask in subsets.items():
        for name,values in controls.items():
            matched_scores.append(dict(subset=subset,method=name,count=mask.sum(),
                 median_mape=np.median(values[mask]),scalar_wins=(mape[mask]<values[mask]).sum(),
                 scalar_ties=(mape[mask]==values[mask]).sum()))
    paired=pd.DataFrame(matched_scores)
    paired.to_csv(RESULT/'transfer_four_controls.csv',index=False)
    print(paired[paired.subset.isin(['source_range','all_sets'])].round(4).to_string(index=False))
    sums=[]
    for name,mask in subsets.items():
        values=mape[mask]
        sums.append(dict(subset=name,count=mask.sum(),beats_direct=(values<raw).sum(),
               minimum=values.min(),q25=np.quantile(values,.25),median=np.median(values),
               q75=np.quantile(values,.75),maximum=values.max()))
    summary=pd.DataFrame(sums)
    summary.to_csv(RESULT/'transfer_four_summary.csv',index=False)
    print(summary.round(3).to_string(index=False))
    print(records[records.disjoint][['order1','factor','mape_pct','calibration_Wh']].round(4).to_string(index=False))

def main():
    src,tr,te=inputs(datasets()[1])
    model,ix=fit_source(src)
    assert len(ix)==21
    src.iloc[ix][['key','t0']].to_csv(RESULT/'transfer_source_picks.csv',index=False)
    records=tr[['key','t0','mode','cached_tokens','joules','seconds']].copy()
    records['order']=np.arange(1,1+len(tr))
    records['cumulative_Wh']=records.joules.cumsum()/3600
    records['direct_J']=2*source_predict(model,tr).total
    records['cumulative_s']=tr.seconds.cumsum()
    records['scalar_gain']=np.exp(np.log(records.joules/records.direct_J).expanding().mean())
    records.to_csv(RESULT/'transfer_calibration.csv',index=False)
    sensitivity(model,tr,te)
    pred=[];summary=[];coef=[]
    for n in (0,*BUDGETS):
        x=tr.iloc[:n]
        prior=source_predict(model,te)
        if n:
            out,params=predict(model,x,columns(te))
            coef+=params
        else:out={'direct':prior.total*2}
        d=te[['key','cache_bits','position','joules']].assign(n=n,source_share=prior.share)
        for k,p in out.items():
            d[k+'_J']=p
        pred.append(d)
        for row in score(te,out):
            row.update(n=n,cached_count=x.cached_tokens.gt(0).sum(),calibration_Wh=x.joules.sum()/3600)
            summary.append(row)
    pd.DataFrame(coef).to_csv(RESULT/'transfer_coefficients.csv',index=False)
    pd.concat(pred,ignore_index=True).to_csv(RESULT/'transfer_predictions.csv',index=False)
    report=pd.DataFrame(summary)
    report.to_csv(RESULT/'transfer_scores.csv',index=False)
    print(report[report.subset=='all'].pivot(index='method',columns='n',values='mape_pct').round(3).to_string())
    print(report[(report.method=='calibrated')&(report.subset=='cache_bits')].pivot(index='level',columns='n',values='mape_pct').round(3).to_string())
if __name__=='__main__':main()
