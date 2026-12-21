"""Ordered append replay emulation using recorded repeats, with prefix cost accounting."""
from run import datasets,TwoClocks,columns,RESULT
from prepare import BASE,GRID
import pandas as pd
import numpy as np
import json
def stamps(b):
    p=BASE/'source/cache_raw'
    rows=[]
    for name,g in b.groupby('source_file'):
        lines=(p/name).read_text().splitlines()
        for i in g.itertuples():
            r=json.loads(lines[i.record-1])
            rows.append(dict(key=i.key,t0=r['t0'],rep=r['rep'],turn=r['k']))
    return b.merge(pd.DataFrame(rows),on='key',validate='one_to_one')
def run_repeat():
    _,b,_=datasets()
    a=stamps(b[(b.month=='October')&(b['mode']=='append')].copy())
    scores=[];allrows=[];testpred=[]
    for setup,g in a.groupby('setup'):
        ordered=['position','turn']
        parts=[g[g.rep==k].sort_values(ordered).reset_index(drop=True) for k in range(3)]
        plan,x,z=parts
        for f in [x,z]:
            assert np.array_equal(plan[ordered].values,f[ordered].values)
            assert not f.duplicated(ordered).any()
        assert (plan.t0+plan.seconds).max()<x.t0.min() and (x.t0+x.seconds).max()<z.t0.min()
        # The selection uses the initial pass only. No phase joules are revealed on that pass.
        plan_copy=plan.copy()
        plan_copy['part_joules']=0.
        picker=TwoClocks(plan_copy,columns(plan_copy))
        ix=picker.choose()
        # Match by starting length and within-sequence turn, never by energy.
        x['chosen']=x.index.isin(ix)
        last=x[x.chosen].groupby('position').turn.max()
        x['prefix']=x.turn<=x.position.map(last)
        assert (x.loc[ix,'prefix']).all()
        fit=TwoClocks(x,columns(z))
        variants={'no_parts':fit.choose(0),'scheduled':ix,'all_parts':fit.choose(1)}
        evals=z[['setup','key','position','turn','joules','part_joules']].copy()
        for name,indices in variants.items():
            res=fit.predict(x,indices)
            evals[name+'_J']=res.total;evals[name+'_share']=res.share
            scores.append(dict(setup=setup,policy=name,ntrain=len(x),nread=len(indices),ntest=len(z),
                 total_mape=100*abs(res.total/z.joules-1).mean(),split_pp=100*abs(res.share-z.part_joules/z.joules).mean(),
                 first_mae_J=abs(res.part-z.part_joules).mean(),rest_mae_J=abs(res.total-res.part-z.joules+z.part_joules).mean()))
        testpred.append(evals)
        detail=x[['key','setup','position','turn','seconds','joules','input_tokens','fresh_tokens','chosen','prefix']].copy()
        detail['plan_key']=plan.key;detail['test_key']=z.key
        detail['plan_input_tokens']=plan.input_tokens
        detail['test_input_tokens']=z.input_tokens
        allrows.append(detail)
    d=pd.concat(allrows,ignore_index=True)
    r=pd.DataFrame(scores)
    d.to_csv(RESULT/'repeat_members.csv',index=False)
    r.to_csv(RESULT/'repeat_scores.csv',index=False)
    pd.concat(testpred,ignore_index=True).to_csv(RESULT/'repeat_predictions.csv',index=False)
    expenses=[]
    for setup,x in d.groupby('setup'):
        for what,g in [('recorded_pass',x),('chosen_only',x[x.chosen]),('prefixes',x[x.prefix])]:
            expenses.append(dict(setup=setup,portion=what,calls=len(g),seconds=g.seconds.sum(),gross_gpu_Wh=g.joules.sum()/3600,
                            scenario_gpu_gCO2e=g.joules.sum()*GRID/3.6e6,energy_pct=100*g.joules.sum()/x.joules.sum()))
    budget=pd.DataFrame(expenses)
    budget.to_csv(RESULT/'repeat_work.csv',index=False)
    print(r.round(4).to_string(index=False))
    print(budget.round(4).to_string(index=False))
    print(d[d.chosen][['setup','position','turn','plan_input_tokens','input_tokens']].to_string(index=False))
if __name__=='__main__':run_repeat()
