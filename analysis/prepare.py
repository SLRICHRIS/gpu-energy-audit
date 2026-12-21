"""Verify the archived sources, then derive the two tables without joining their units."""
from pathlib import Path
import json,ast,hashlib
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
BASE=Path(__file__).resolve().parent
RESULT=BASE/'results'
SEED=2026
GRID=598
def files(folder,ext):
    parent=BASE/'source'/folder
    for name,sha,url in json.loads((parent/'manifest.json').read_text()):
        p=parent/name
        x=p.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()==sha
        if name.endswith(ext):yield p

def jobs():
    rows=[]
    for f in files('raw','.csv'):
        c=f.stem.removeprefix('belebele_canonical_')
        z=pd.read_csv(f)
        if 'resource_level' in z:
            levels=dict(zip(z.language,z.resource_level))
            names=dict(zip(z.language,z.language_name))
        for n,r in z.iterrows():
            J=r.whole_gpu_energy_J
            if str(J).startswith('{'):J=sum(ast.literal_eval(J).values())
            rows.append(dict(key=c+'__'+r.language,setup=c,language=r.language,group=r.language.split('_')[0],
                             n_completed=r.completed,input_tokens=int(r.total_input_tokens),output_tokens=int(r.total_output_tokens),
                             seconds=r.duration,part_seconds=r.steady_state_duration,joules=float(J),
                             part_joules=r.get('steady_energy_J',np.nan),source_file=f.name,record=n+1))
    allrows=pd.DataFrame(rows)
    allrows['resource']=allrows.language.map(levels)
    allrows['language_name']=allrows.language.map(names)
    d=allrows[allrows.n_completed==900].copy().reset_index(drop=True)
    assert len(allrows)==506 and len(d)==500 and d.part_joules.count()==378
    assert d.groupby('group').resource.nunique().eq(1).all() and d.group.nunique()==115
    k=GroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    for n,(_,ix) in enumerate(k.split(d,groups=d.group),1):d.loc[ix,'fold']=n
    d['fold']=d.fold.astype(int)
    d['credit']='Adapted from Deng et al. (2026) https://github.com/MichiganNLP/language-energy-divide'
    d['data_license']='https://creativecommons.org/licenses/by-sa/4.0/'
    return d,allrows[allrows.n_completed!=900]

def calls():
    rows=[]
    for f in files('cache_raw','.jsonl'):
        for n,line in enumerate(f.read_text().splitlines(),1):
            x=json.loads(line)
            mode=x['mode']
            if mode not in ('append','agent','sweep'):continue
            s='October' if '20261031' in f.name else 'November'
            precision=8 if 'kvfp8' in f.name else 16
            assert set(x['prefill_J'])==set(x['decode_J'])
            p=sum(x['prefill_J'].values())
            j=p+sum(x['decode_J'].values())
            context=x['server_prompt_tokens']
            cached=x['server_cached_tokens']
            a=x['ttft_s']
            t=a+x['decode_s']
            level=x.get('position',x.get('target_len',x.get('n_turns')))
            group=mode+'_'+str(level)
            sequence=f.stem+'_'+group+'_'+str(x['rep'])+('_'+x['condition'] if mode=='agent' else '')
            rows.append(dict(key=f.stem+'__'+str(n),setup='H100_x'+str(len(x['prefill_J'])),group=group,
                             sequence=sequence,position=x.get('position',np.nan),mode=mode,month=s,cache_bits=precision,
                             input_tokens=context,cached_tokens=cached,fresh_tokens=context-cached,output_tokens=x['output_tokens'],
                             seconds=t,part_seconds=a,joules=j,part_joules=p,source_file=f.name,record=n))
    d=pd.DataFrame(rows)
    assert d.month.value_counts().to_dict()=={'October':669,'November':297} and d.output_tokens.eq(256).all()
    assert d[d.month=='November'].groupby('sequence').size().eq(9).all() and d.fresh_tokens.ge(0).all()
    d['credit']='Adapted from Sreenivasa (2026) https://github.com/MEKHALA/cached-context-energy'
    d['data_license']='https://creativecommons.org/licenses/by/4.0/'
    return d
def datasets(grid=GRID):
    a,excluded=jobs()
    b=calls()
    for d in [a,b]:
        assert d.key.is_unique and d.seconds.gt(d.part_seconds).all() and d.part_seconds.gt(0).all()
        assert d.joules.gt(0).all() and d.part_joules.dropna().ge(0).all() and (d.part_joules.dropna()<=d.loc[d.part_joules.notna(),'joules']).all()
        d['total_tokens']=d.input_tokens+d.output_tokens
        d['measured_gpu_Wh']=d.joules/3600
        d['scenario_gCO2e_per_kWh']=grid
        d['scenario_gpu_gCO2e']=d.joules*grid/3.6e6
    return a,b,excluded
if __name__=='__main__':
    RESULT.mkdir(exist_ok=True)
    for z,file in zip(datasets(),['Jobs_500.csv','Calls_966.csv','excluded.csv']):
        z.to_csv(RESULT/file,index=False)
        print(file,len(z))
