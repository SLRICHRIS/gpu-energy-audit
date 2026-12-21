"""Run after the tuning, tree and baseline scripts. Check a sample of grouped validation
scores against the direct joint solver and report paired comparisons."""

from pathlib import Path
import os
import sys
sys.dont_write_bytecode = True
for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
kit = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(kit))

from balanced import predict, GRID
from compare import columns
out = Path(__file__).resolve().parent
t = out / 'tune'
b = out / 'baselines'
ll = pd.read_csv(t / 'validation_results.csv')
sel = pd.read_csv(t / 'selections.csv')
scores = np.load(t / 'validation_scores.npy')
x = pd.read_csv(
    kit / 'results' / 'Calls_966.csv',
    float_precision='round_trip'
).query("setup=='H100_x2' and month=='October'").reset_index(drop=True)

for index, (ds, r) in enumerate(ll[['selection', 'repeat']].drop_duplicates().itertuples(index=False, name=None)):
    if r not in (0, 49, 99):
        continue
    frame = sel[(sel.selection == ds) & (sel.repeat == r)]
    x0 = x.copy()
    x0.loc[~x0.key.isin(frame.key), 'part_joules'] = np.nan
    val = x0.key.isin(frame.loc[frame.share_validation == 1, 'key']).values
    design = ll[(ll.selection == ds) & (ll.repeat == r)]
    for ix in set(design.energy_index) | set(design.share_index):
        pp = ee = 0
        for i, j in GroupKFold(n_splits=5, shuffle=True, random_state=2026).split(x0, groups=x0.group):
            p, q = predict(x0.iloc[i], columns(x0.iloc[j]), GRID[ix])
            y = x0.joules.to_numpy()[j]
            ee += np.sum(abs(p / y - 1)) * 100 / len(x0)
            pp += np.sum(abs(q - x0.part_joules.to_numpy()[j] / y)[val[j]]) * 100 / val.sum()
        np.testing.assert_allclose([ee, pp], scores[index, ix], atol=1e-07)

print('Cross-check of grouped training errors using direct solver passed.')
z = ll.query("selection=='uniform'").copy()
z = z[['repeat', 'method', 'share_pp', 'metered_J', 'mape', 'predicted_J']]
a = pd.read_csv(b / 'draw_metrics.csv').query("selection=='random' and block=='all'").rename(columns={'phase_mae_J': 'metered_J'})
c = pd.read_csv(t / 'trees.csv').query("selection=='uniform'").rename(columns={'model': 'method'})
np.testing.assert_allclose(
    a.query("method=='joint'").share_pp,
    z.query("method=='fixed'").share_pp,
    atol=1e-08
)
metrics = ['repeat', 'method', 'share_pp', 'metered_J']
o = pd.concat([z, a[a.method != 'joint'][metrics], c[metrics]], ignore_index=True)
assert o.groupby('method').repeat.nunique().eq(100).all()

summary = o.groupby('method')[['share_pp', 'metered_J', 'mape', 'predicted_J']].mean()
for metric in ['share_pp', 'metered_J']:
    pivot = o.pivot(index='repeat', columns='method', values=metric)
    for method in ['fixed', 'separate_cv']:
        summary[method + '_better_' + metric] = pivot.gt(pivot[method], axis=0).sum(axis=0)

summary['metered_J_median'] = o.groupby('method').metered_J.median()
summary['metered_J_p90'] = o.groupby('method').metered_J.quantile(.9)
summary.to_csv(out / 'matched_random.csv')
print(summary.round(5).to_string())

rows = []

for (policy, method), d in ll.groupby(['selection', 'method']):
    row = dict(policy=policy, method=method, draws=len(d))
    for metric in ['mape', 'share_pp', 'metered_J', 'predicted_J']:
        row[metric + '_mean'] = d[metric].mean()
        for q in [0.1, 0.5, 0.9]:
            row[metric + '_p' + str(round(q * 100))] = d[metric].quantile(q)
    rows.append(row)

pd.DataFrame(rows).to_csv(out / 'tuning_summary.csv', index=False)
