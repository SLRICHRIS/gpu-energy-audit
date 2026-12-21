"""Descriptive, post hoc checks for Tables IV and VI. Run from the research folder."""
from pathlib import Path
import numpy as np
import pandas as pd
from model import TwoClocks,features,gram,blocks
from compare import columns

root = Path('results')
def load(name):
    return pd.read_csv(root/(name+'.csv'),float_precision='round_trip')

jobs = load('Jobs_500').set_index('key')
picks = load('picks').query("study=='jobs'")
pred = load('predictions').set_index('key')
expected = load('paired_jobs').set_index('key')
rows = []
for (setup,fold), z in jobs.groupby(['setup','fold']):
    if not z.part_joules.notna().any():
        continue
    x = jobs[(jobs.fold!=fold)&(jobs.setup==setup)]
    keys = picks.loc[picks.fold.eq(fold)&picks.setup.eq(setup)].sort_values('order').key
    k = x.index.get_indexer(keys)
    assert (k>=0).all()
    m = TwoClocks(x,columns(z))
    p = pred.loc[pred.study.eq("jobs")].loc[z.index]
    A,B = features(x)
    C,D = features(z)
    _,_,_,Y = blocks(gram(A,C),gram(B,D),m.s,m.r)
    delta = (x.part_joules.iloc[k].values-m.s[k]*x.joules.iloc[k].values)/x.seconds.iloc[k].values/m.scale
    unc_h = Y[:,k]@np.linalg.solve(m.prior[np.ix_(k,k)]+m.noise*np.eye(len(k)),delta)
    coupled_h = m.d + m.Q[:,k]@np.linalg.solve(m.S[np.ix_(k,k)]+m.noise*np.eye(len(k)), delta-m.hhat[k])
    row = z[['setup','fold','group']].copy()
    # Retain one predicted component while varying the other in the share formula.
    for key,h,E in [('uncoupled',unc_h,p.no_parts_J),('change_total',unc_h,p.joint_J),
                    ('change_contrast',coupled_h,p.no_parts_J),('coupled',coupled_h,p.joint_J)]:
        q = (m.r+h*z.seconds*m.scale/E).clip(0,1)
        row[key+'_signed_pp'] = 100*(q-z.part_joules/z.joules)
        row[key+'_abs_pp'] = row[key+'_signed_pp'].abs()
    np.testing.assert_allclose(row.uncoupled_abs_pp,expected.loc[z.index].uncoupled_share,atol=1e-8)
    np.testing.assert_allclose(row.coupled_abs_pp,expected.loc[z.index].joint_share,atol=1e-8)
    rows.append(row)
r = pd.concat(rows)
r['difference_pp'] = r.coupled_abs_pp-r.uncoupled_abs_pp
assert len(r)==378
print('Job errors and change in pp')
print(r.filter(regex='_abs_pp|difference_pp').mean())
g = r.groupby('setup')
breakdown = g.agg(n=('difference_pp','size'),before=('uncoupled_abs_pp','mean'),after=('coupled_abs_pp','mean'),
                  before_signed=('uncoupled_signed_pp','mean'),after_signed=('coupled_signed_pp','mean'),
                  net=('difference_pp','sum'))
breakdown['fraction_of_net_change'] = breakdown.net/r.difference_pp.sum()
print(breakdown.to_string())
r.to_csv(root/'job_coupling_diagnostic.csv')
c = pred.loc[pred.study.eq('calls')].copy()
assert len(c)==297
for key,method in [('trace','joint'),('full','all_parts')]:
    c[key+'_signed_pct'] = 100*(c[method+'_J']/c.joules-1)
    c[key+'_abs_pct'] = c[key+'_signed_pct'].abs()
    c[key+'_share_pp'] = 100*(c[method+'_share']-c.part_joules/c.joules).abs()
c['share_improved'] = c.full_share_pp<c.trace_share_pp
c['total_worsened'] = c.full_abs_pct>c.trace_abs_pct
c['raised_overestimate'] = (c.all_parts_J>c.joint_J)&(c.joint_J>c.joules)
c = c[['cache_bits','unit','trace_signed_pct','full_signed_pct','trace_abs_pct','full_abs_pct',
       'trace_share_pp','full_share_pp','share_improved','total_worsened','raised_overestimate']]
print('Calls, 47 selected readings vs all 467 at the same settings')
print(c[['share_improved','total_worsened','raised_overestimate']].sum())
for key in ['cache_bits','unit']:
    print(c.groupby(key)[['trace_abs_pct','full_abs_pct','trace_share_pp','full_share_pp']].mean())
c.to_csv(root/'call_readings_diagnostic.csv')

# Compare both models using the same settings selected for the joint kernel.
# This isolates coupling at those settings. It is not independent tuning of both fits.
breakdown.to_csv(root/'job_by_configuration.csv')
models=load('balanced_predictions').query("study=='jobs'").pivot(index='key',columns='method',values='share_pp').loc[r.index]
np.testing.assert_allclose(models.fixed,r.coupled_abs_pp)
rows=[]
for label,unc,cou in [('fixed',r.uncoupled_abs_pp,r.coupled_abs_pp),('joint-selected',models.matched_uncoupled,models.balanced)]:
    diff=cou-unc
    g=diff.groupby(r.group).agg(['sum','count'])
    n=len(g)
    weights=np.random.default_rng(2026).multinomial(n,np.full(n,1./n),size=20000)
    low,high=np.quantile((weights@g['sum'].to_numpy())/(weights@g['count'].to_numpy()),[.025,.975])
    rows.append(dict(settings=label,jobs=len(r),languages=n,uncoupled_pp=unc.mean(),coupled_pp=cou.mean(),change_pp=diff.mean(),lo=low,hi=high))
job_summary=pd.DataFrame(rows)
job_summary.to_csv(root/'job_coupling_summary.csv',index=False)
print(job_summary.to_string(index=False))
