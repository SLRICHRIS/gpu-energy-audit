"""Retrospective concurrent-window validation, scored against whole-window meters."""
import json
from itertools import product
import numpy as np
import pandas as pd
from prepare import files,RESULT
from compare import columns,baselines
from model import TwoClocks

def load():
    rows=[]
    for f in files('cache_raw','.jsonl'):
        data=[json.loads(line) for line in f.read_text().splitlines()]
        used=set()
        for i,w in enumerate(data):
            if w['mode']!='conc_window':
                continue
            start=i-w['n_calls']
            assert start>=0 and used.isdisjoint(range(start,i))
            used.update(range(start,i))
            nested=data[start:i]
            assert all(r['mode']=='conc' and not r['prefill_J'] and not r['decode_J'] and
                       r['output_tokens']==256 and
                       all(w[k]==r[k] for k in ['rep','n_conc','position','condition'])
                       for r in nested)
            assert len(set(r['session'] for r in nested))==w['n_conc']
            assert sum(r['server_prompt_tokens'] for r in nested)==w['prompt_tokens']
            assert sum(r['server_prompt_tokens']-r['server_cached_tokens'] for r in nested)==w['new_tokens']
            assert sum(r['output_tokens'] for r in nested)==w['output_tokens']
            assert min(r['t0'] for r in nested)>=w['t0']
            assert max(r['t0']+r['ttft_s']+r['decode_s'] for r in nested)<=w['t0']+w['window_s']
            busy=sum(r['ttft_s']+r['decode_s'] for r in nested)
            assert np.isclose(busy,w['busy_s'])
            s=sum(r['ttft_s'] for r in nested)/busy
            assert 0<s<1
            rows.append(dict(key=f.stem+'__'+str(i+1),source_file=f.name,record=i+1,
                             setup='H100_x'+str(len(w['window_J'])),
                             month='October' if '20261031' in f.name else 'November',
                             start=w['t0'],end=w['t0']+w['window_s'],position=w['position'],
                             n_conc=w['n_conc'],n_calls=w['n_calls'],rep=w['rep'],condition=w['condition'],
                             fresh_tokens=w['new_tokens'],input_tokens=w['prompt_tokens'],
                             output_tokens=w['output_tokens'],cache_bits=8 if 'kvfp8' in f.name else 16,
                             seconds=w['window_s'],busy_seconds=busy,clock_share=s,part_seconds=s*w['window_s'],
                             joules=sum(w['window_J'].values()),part_joules=np.nan,
                             credit='Adapted from Sreenivasa (2026) https://github.com/MEKHALA/cached-context-energy',
                             data_license='https://creativecommons.org/licenses/by/4.0/'))
        assert used==set(i for i,v in enumerate(data) if v['mode']=='conc')
    win=pd.DataFrame(rows).sort_values('start').reset_index(drop=True)
    assert len(win)==84 and win.n_calls.sum()==2880 and win.key.is_unique
    assert np.all(win.start.values[1:]>=win.end.values[:-1])
    return win

def metrics(yhat,t):
    return 100*abs(yhat/t-1)

def evaluate(win):
    two=win[win.setup=='H100_x2']
    train=two[two.month=='October'].reset_index(drop=True)
    test=two[two.month=='November'].reset_index(drop=True)
    assert len(train)==24 and len(test)==52 and train.end.max()<test.start.min()
    assert set(train.n_conc)=={4,16} and set(test.n_conc)=={4,8,16}
    assert train.part_joules.isna().all()
    z=columns(test)
    m=TwoClocks(train,z)
    selected=m.choose()
    assert len(selected)==0
    pred={k:v.total for k,v in baselines(train,z,selected).items()}
    pred['mean_watts']=z.seconds.to_numpy()*(train.joules/train.seconds).mean()
    pred['two_clocks']=m.predict(train,selected).total
    # Independent fit of ridge weights on average power only.
    s=train.clock_share.to_numpy()
    r=test.clock_share.to_numpy()
    U=s[:,None]*s[None,:]*m.K1+(1-s[:,None])*(1-s[None,:])*m.K2
    from model import features,gram
    A,B=features(train)
    C,D=features(z)
    V=r[:,None]*s[None,:]*gram(A,C)+(1-r[:,None])*(1-s[None,:])*gram(B,D)
    power=(train.joules/train.seconds).to_numpy()
    scale=np.median(power)
    weight=np.linalg.solve(U+.02*np.eye(len(train)),power/scale-1)
    assert np.allclose(scale*test.seconds.to_numpy()*np.maximum(1e-8,1+V@weight),pred['two_clocks'])
    for k,v in pred.items():
        test[k+'_J']=v
    scores=[]; spans=[]; paired=[]
    for subset,group in [('all',test)]+[(str(n),g) for n,g in test.groupby('n_conc')]:
        for c in ['n_conc','n_calls','position','input_tokens','fresh_tokens','output_tokens',
                  'seconds','clock_share','part_seconds','cache_bits']:
            a,b=train[c].min(),train[c].max()
            spans.append(dict(subset=subset,feature=c,training_min=a,training_max=b,
                         test_min=group[c].min(),test_max=group[c].max(),
                         test_count=len(group),below=int((group[c]<a).sum()),above=int((group[c]>b).sum())))
        t=group.joules.to_numpy()
        e=metrics(group.two_clocks_J.to_numpy(),t)
        for k in pred:
            j=group[k+'_J'].to_numpy()
            err=metrics(j,t)
            gap=err-e
            scores.append(dict(subset=subset,method=k,windows=len(group),calls=group.n_calls.sum(),
                              mape_pct=err.mean(),mae_J=abs(j-t).mean(),
                              signed_aggregate_pct=100*(j.sum()/t.sum()-1),
                              two_clocks_gain_pp=gap.mean(),
                              two_clocks_wins=int((gap>0).sum()),ties=int((gap==0).sum())))
            if subset=='8' and k!='two_clocks':
                for (_,r),ek,em,d in zip(group.iterrows(),err,e,gap):
                    paired.append(dict(key=r.key,position=r.position,rep=r.rep,condition=r.condition,
                                      comparator=k,comparator_ape_pct=ek,two_clocks_ape_pct=em,gain_pp=d))
    return test,pd.DataFrame(scores),pd.DataFrame(spans),pd.DataFrame(paired)

def paired_check(pairs,scores):
    """Group the 16 held-out eight-way windows by the four starting lengths."""
    out=[]
    for k,g in pairs.groupby('comparator'):
        assert len(g)==16 and g.key.nunique()==16
        assert sorted(g.groupby('position').size())==[4,4,4,4]
        assert g.groupby(['position','rep','condition']).size().eq(1).all()
        score=scores.loc[(scores.subset=='8') & (scores.method==k)].iloc[0]
        assert np.isclose(score.two_clocks_gain_pp,g.gain_pp.mean())
        assert score.two_clocks_wins==int((g.gain_pp>0).sum())
        lengths=g.groupby('position').gain_pp.mean().to_numpy()
        reps=g.groupby('rep').gain_pp.mean().to_numpy()
        grouped=np.array([np.mean(x) for x in product(lengths,repeat=4)])
        assert len(grouped)==256 and np.isclose(grouped.mean(),g.gain_pp.mean())
        low,high=np.percentile(grouped,[2.5,97.5])
        out.append(dict(comparator=k,gain_pp=g.gain_pp.mean(),window_wins=int((g.gain_pp>0).sum()),
                        lengths_favoring_two_clocks=int((lengths>0).sum()),
                        pass0_gain_pp=reps[0],pass1_gain_pp=reps[1],
                        grouped_lower_pp=low,grouped_upper_pp=high,ordered_resamples=len(grouped)))
    return pd.DataFrame(out)

if __name__=='__main__':
    win=load()
    test,scores,spans,pairs=evaluate(win)
    grouped=paired_check(pairs,scores)
    # Change the held-out responses and verify identical predictions, including all comparators.
    modified=win.copy()
    modified.loc[modified.month=='November','joules']*=2
    control=evaluate(modified)[0]
    preds=[c for c in test if c.endswith('_J')]
    assert len(preds)==12 and np.allclose(test[preds].to_numpy(),control[preds].to_numpy())
    for k,x in [('eight_groups',grouped),('records',win),('predictions',test),('scores',scores),('ranges',spans),('eight_pairs',pairs)]:
        x.to_csv(RESULT/('window_'+k+'.csv'),index=False)
    print(scores.pivot(index='method',columns='subset',values='mape_pct').round(3))
    print(scores[(scores.method.isin(['mean_watts','median_watts','two_constant'])) & (scores.subset=='8')])
    print(spans[spans.subset=='8'].to_string(index=False))
