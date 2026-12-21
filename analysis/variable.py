"""External total-energy test on numeric Gemma 7B measurements from Husom et al."""
from run import BASE, RESULT, GRID, SEED, columns
from compact import Compact
from compare import design
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
def source(name):
    r=pd.read_csv(BASE/'source'/'husom'/(name+'.csv'))
    assert r.model_name.eq('gemma:7b').all()
    assert r.start_time.is_unique
    assert (r.energy_consumption_llm_gpu+r.energy_consumption_llm_cpu-r.energy_consumption_llm_total).abs().max()<1e-14
    x=pd.DataFrame(dict(key=name+'_'+r.record.astype(str),record=r.record,setup='gemma7b_laptop2',
        set_name=name,start=r.start_time,end=r.end_time,input_tokens=r.prompt_token_length,
        output_tokens=r.response_token_length,seconds=r.total_duration/1e9,
        part_seconds=(r.total_duration-r.response_duration)/1e9,
        joules=r.energy_consumption_llm_gpu*3.6e6,part_joules=np.nan,
        cpu_Wh=r.energy_consumption_llm_cpu*1000,gpu_Wh=r.energy_consumption_llm_gpu*1000,
        monitoring_Wh=r.energy_consumption_monitoring*1000))
    x['sum_Wh']=x.cpu_Wh+x.gpu_Wh
    x['sum_scenario_gCO2e']=x.sum_Wh*GRID/1000
    x['gpu_scenario_gCO2e']=x.gpu_Wh*GRID/1000
    assert (x.seconds>x.part_seconds).all() and x.part_seconds.gt(0).all()
    assert x.joules.gt(0).all() and x.output_tokens.gt(0).all() and x.input_tokens.dropna().gt(0).all()
    return x
def fit_totals(x,z):
    t=x.seconds.to_numpy()
    T=z.seconds.to_numpy()
    j=x.joules.to_numpy()
    watts=j/t
    L=x.input_tokens+x.output_tokens
    M=z.input_tokens+z.output_tokens
    a,b=design(x)
    A,B=design(z)
    s=x.part_seconds.to_numpy()/t
    r=z.part_seconds.to_numpy()/T
    sc=StandardScaler().fit(b)
    beta=nnls(np.c_[s,1-s],watts)[0]
    tree=ExtraTreesRegressor(n_estimators=150,random_state=SEED,n_jobs=1).fit(a,np.log(watts))
    out={'token_rate':np.asarray(M*np.median(j/L)),'median_watts':T*np.median(watts),
        'timed_ridge':np.exp(Ridge(alpha=.1).fit(sc.transform(b),np.log(j)).predict(sc.transform(B))),
        'affine_time':np.maximum(1e-8,LinearRegression().fit(t[:,None],j).predict(T[:,None])),
        'two_constant':T*(r*beta[0]+(1-r)*beta[1]),
        'extra_trees':T*np.exp(tree.predict(A)),
        'compact':Compact(x,32).predict(z).total}
    for k,v in out.items():assert np.isfinite(v).all() and (v>0).all(),k
    return out
def main():
    x=source('alpaca')
    y=source('codefeedback')
    assert pd.to_datetime(x.end,format='mixed',utc=True).max()<pd.to_datetime(y.start,format='mixed',utc=True).min()
    y[y.input_tokens.isna()][['key','record']].assign(reason='missing_prompt_count').to_csv(RESULT/'variable_excluded.csv',index=False)
    y=y[y.input_tokens.notna()].reset_index(drop=True)
    assert len(x)==x.input_tokens.count()==5099 and len(y)==3388
    assert y.output_tokens.nunique()==600 and y.output_tokens.min()==1 and y.output_tokens.max()==1973
    out=fit_totals(x,columns(y))
    s=[]
    for key,d in [('all',y),('1-128',y[y.output_tokens<=128]),('129-256',y[y.output_tokens.between(129,256)]),
                  ('257-512',y[y.output_tokens.between(257,512)]),('513+',y[y.output_tokens>512]),
                  ('above_train_max',y[y.output_tokens>x.output_tokens.max()])]:
        for method,p in out.items():
            e=p[d.index]
            err=e-d.joules
            s.append(dict(subset=key,method=method,n=len(d),mape=100*abs(err/d.joules).mean(),mae_J=abs(err).mean(),
                bias_pct=100*err.sum()/d.joules.sum(),measured_Wh=d.gpu_Wh.sum(),predicted_Wh=e.sum()/3600))
    for k,v in out.items():y[k+'_J']=v
    y['predicted_gpu_gCO2e']=y.compact_J*GRID/3.6e6
    y['predicted_gpu_plus_recorded_cpu_gCO2e']=y.predicted_gpu_gCO2e+y.cpu_Wh*GRID/1000
    y['credit']='Adapted from E. J. Husom et al. (2024), https://huggingface.co/datasets/ejhusom/llm-inference-energy-consumption'
    y['license']='https://creativecommons.org/licenses/by-sa/4.0/'
    y.drop(columns='part_joules').to_csv(RESULT/'variable_predictions.csv',index=False)
    scores=pd.DataFrame(s)
    scores.to_csv(RESULT/'variable_scores.csv',index=False)
    print(scores.pivot(columns='method',index='subset',values='mape').round(4).to_string())
    print(scores[scores.subset=='all'].round(4).to_string(index=False))
    totals=[]
    for g in (x,y):
        totals.append(dict(group=g.set_name.iloc[0],n=len(g),min_output=g.output_tokens.min(),max_output=g.output_tokens.max(),
            lengths=g.output_tokens.nunique(),gpu_Wh=g.gpu_Wh.sum(),cpu_Wh=g.cpu_Wh.sum(),
            sum_Wh=g.sum_Wh.sum(),monitoring_Wh=g.monitoring_Wh.sum(),grid=GRID,gpu_gCO2e=g.gpu_scenario_gCO2e.sum(),
            cpu_gCO2e=g.cpu_Wh.sum()*GRID/1000,sum_gCO2e=g.sum_scenario_gCO2e.sum()))
    totals=pd.DataFrame(totals)
    totals.to_csv(RESULT/'variable_carbon.csv',index=False)
    print(totals.round(5).to_string(index=False))
if __name__=='__main__':main()
