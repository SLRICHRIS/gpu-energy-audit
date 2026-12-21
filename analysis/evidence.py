"""Additional diagnostics for the same held-out predictions. No refitting or new thresholds."""
import numpy as np
import pandas as pd
from prepare import RESULT
from assess import losses
read=lambda name:pd.read_csv(RESULT/(name+'.csv'))
def summarize():
    p=read('predictions')
    ablations=[]
    for study in ['jobs','calls']:
        z=p[p.study==study].copy()
        z['block']=z.fold if study=='jobs' else z.unit
        z=z[z.part_joules.notna()].copy()
        for block,g in [('all',z),*list(z.groupby('block'))]:
            a,b,c=[losses(g,i,'part') for i in ('no_parts','joint','all_parts')]
            ablations.append(dict(study=study,block=block,n=len(g),errors_reduced=int((a>b).sum()),
                totals_only_pp=a.mean(),selected_pp=b.mean(),all_pp=c.mean(),relative_drop_pct=100*(1-b.mean()/a.mean()),
                fraction_of_full_improvement_pct=100*(a.mean()-b.mean())/(a.mean()-c.mean())))
    effects=pd.DataFrame(ablations)
    effects.to_csv(RESULT/'phase_gains.csv',index=False)
    print(effects.round(4).to_string(index=False))
    x=p[p.study=='calls'].merge(read('Calls_966')[['key','sequence','position','record','fresh_tokens','cached_tokens']],on='key',validate='one_to_one')
    assert len(x)==297 and x.sequence.nunique()==33
    methods=['token_rate','median_watts','ridge_timed','extra_trees','independent','separate_contrast','no_parts','joint','all_parts']
    rows=[];events=[]
    for k,g in x.groupby('sequence'):
        g=g.sort_values('record')
        assert len(g)==9 and g.position.nunique()==g.cache_bits.nunique()==1
        v=g.iloc[:2]
        first,second=v.iloc[0],v.iloc[1]
        rate=g.part_joules.sum()/g.joules.sum()
        case=dict(sequence=k,start=first.position,cache_bits=int(first.cache_bits))
        events.append(dict(**case,first=first.key,next=second.key,token_change=second.total_tokens-first.total_tokens,
          measured_change_J=second.joules-first.joules,seconds_change=second.seconds-first.seconds,
          predicted_change_J=second.joint_J-first.joint_J))
        for m in methods:
            energy=g[m+'_J']
            estimate=(energy*g[m+'_share']).sum()/energy.sum()
            rows.append(dict(**case,model=m,phase_share=rate,estimate=estimate,absolute_error_pp=100*abs(estimate-rate),
                                correct=(estimate>.5)==(rate>.5)))
    d=pd.DataFrame(rows)
    out=d.groupby('model').agg(sequences=('sequence','size'),correct=('correct','sum'),mae_pp=('absolute_error_pp','mean'))
    print(out.round(4));print(d[(d.model=='joint')&(~d.correct)])
    d.to_csv(RESULT/'sequence_predictions.csv',index=False)
    out.to_csv(RESULT/'sequence_scores.csv')
    e=pd.DataFrame(events)
    e.to_csv(RESULT/'opening_pairs.csv',index=False)
    print('Token increases',sum(e.token_change>0),'energy drops',sum(e.measured_change_J<0),'elapsed time gets direction',sum(e.seconds_change*e.measured_change_J>0),'joint gets direction',sum(e.predicted_change_J*e.measured_change_J>0))
    print(pd.crosstab(e.start,e.measured_change_J<0))
if __name__=='__main__':summarize()
