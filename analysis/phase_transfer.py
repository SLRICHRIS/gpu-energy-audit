"""Exhaustively vary repeat at each of five common prompt lengths. Offline comparison only."""
from transfer import inputs,fit_source,clean
from run import datasets,RESULT,columns
from compact import Compact
from scipy.optimize import nnls
import numpy as np
import pandas as pd
from itertools import product

def design(m,x,ratio):
    y=m.predict(columns(x).assign(setup=m.setup))
    return np.c_[y.part,y.total-y.part]*ratio/x.seconds.to_numpy()[:,None]

def estimators(A,D,C,T,watts):
    a=nnls(A,watts)[0]
    two=D@a
    single=np.dot(A.sum(1),watts)/np.dot(A.sum(1),A.sum(1))
    q=D[:,0]/D.sum(1)
    return a,{'direct':(D.sum(1),q),'one_power_gain':(D.sum(1)*single,q),
          'two_gains':(two,D[:,0]*a[0]/two),'two_gains_frozen_share':(two,q),
          'time_powers':(T@nnls(C,watts)[0],T[:,0]*nnls(C,watts)[0][0]/(T@nnls(C,watts)[0]))}
def clocks(x):
    f=x.part_seconds.to_numpy()/x.seconds.to_numpy()
    return np.c_[f,1-f]
def run():
    a,b,nov=inputs(datasets()[1])
    shared=sorted(set(a.loc[a['mode']=='sweep','group']) & set(b.loc[b['mode']=='sweep','group']),key=lambda v:int(v.split('_')[-1]))
    rows=[];testrows=[];calrows=[]
    for direction,src,tr,ratio in [('1_to_2',a,b,2.),('2_to_1',b,a,.5)]:
        srcfit,_=fit_source(src)
        no=Compact(src)
        eligible=[tr[tr.group==v].sort_values('t0').index.to_numpy() for v in shared]
        assert all(len(v)==3 for v in eligible)
        tests={'October':tr[tr['mode']!='sweep']}
        if direction=='1_to_2':tests['November']=nov
        X=columns(tr)
        P=design(srcfit,X,ratio);N=design(no,X,ratio);F=clocks(X)
        y=tr.joules.to_numpy()/tr.seconds.to_numpy()
        for session,test in tests.items():
            z=columns(test)
            D=design(srcfit,z,ratio);E=design(no,z,ratio);T=clocks(z)
            time=z.seconds.to_numpy()
            totals=test.joules.to_numpy()
            realpart=test.part_joules.to_numpy()
            for repeats in product(range(3),repeat=len(shared)):
                idx=np.array([v[i] for v,i in zip(eligible,repeats)])
                watts=y[idx]
                co,methods=estimators(P[idx],D,F[idx],T,watts)
                base=nnls(N[idx],watts)[0]
                methods['no_source_phases']=(E@base,E[:,0]*base[0]/(E@base))
                t=X.seconds.to_numpy()[idx]
                slope,offset=np.linalg.lstsq(np.c_[t,np.ones(len(t))],watts*t,rcond=None)[0]
                methods['time_line']=(np.maximum(1e-8,slope*time+offset)/time,T[:,0])
                combo=''.join(str(i+1) for i in repeats)
                ident=dict(direction=direction,session=session,choice=combo)
                if session=='October':
                    calrows.append(dict(direction=direction,choice=combo,factor_prompt=co[0],factor_reply=co[1],
                                      local_Wh=tr.joules.to_numpy()[idx].sum()/3600,condition=np.linalg.cond(P[idx]),
                                      **{v:tr.key.iloc[h] for v,h in zip(shared,idx)}))
                for method,(power,q) in methods.items():
                    pred=power*time
                    assert np.isfinite(q).all() and np.all(q>=-1e-10) and np.all(q<=1+1e-10) and (pred>0).all()
                    e=pred*q-realpart
                    v=pred-totals
                    rows.append(dict(**ident,method=method,n=len(test),mape=100*abs(v/totals).mean(),
                              split=100*abs(q-realpart/totals).mean(),bias_pct=100*v.sum()/totals.sum(),
                              phase_J=.5*(abs(e).mean()+abs(v-e).mean()),total_mae_J=abs(v).mean()))
                    if len(set(repeats))==1 and method=='two_gains':
                        testrows.append(test[['key','joules','part_joules']].assign(**ident,predicted_J=pred,predicted_share=q))
    d=pd.DataFrame(rows)
    d.to_csv(RESULT/'phase_transfer_combinations.csv',index=False)
    pd.DataFrame(calrows).to_csv(RESULT/'phase_transfer_calibrations.csv',index=False)
    pd.concat(testrows,ignore_index=True).to_csv(RESULT/'phase_transfer_predictions.csv',index=False)
    score=d.groupby(['direction','session','method'],as_index=False).agg(median_mape=('mape','median'),
        low=('mape','min'),high=('mape','max'),mean_mape=('mape','mean'),split_median=('split','median'),phase_MAE_median_J=('phase_J','median'))
    score.to_csv(RESULT/'phase_transfer_summary.csv',index=False)
    print(score.round(4).to_string(index=False))
if __name__=='__main__':run()
