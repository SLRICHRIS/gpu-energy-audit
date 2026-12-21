"""Score each tree baseline on the same 100 samples, once validation.py has run."""

import os
import sys
from pathlib import Path
for n in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[n] = '1'

sys.dont_write_bytecode = True
out = Path(__file__).resolve().parent
kit = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(kit))

from compare import columns, design
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
d = pd.read_csv(kit / 'results' / 'Calls_966.csv', float_precision='round_trip').query('setup=="H100_x2"')

x = d[d.month.eq('October')].reset_index(drop=True)
z = d[d.month.eq('November')].reset_index(drop=True)

mask = pd.read_csv(out / 'selections.csv')
# Regenerate the original draw sequence independently. A repeated draw number
# is insufficient if the random seed or earlier draws have changed.
rng = np.random.default_rng(2026)
for row in pd.read_csv(kit / 'results' / 'split_sizes.csv').query("study=='jobs'").itertuples():
    for _ in range(100):
        rng.choice(int(row.n_eligible), size=int(row.n_selected), replace=False)
for repeat in range(100):
    expected = rng.choice(len(x), 47, replace=False)
    selected = mask.loc[(mask.selection == 'uniform') & (mask.repeat == repeat), 'row']
    np.testing.assert_array_equal(selected.to_numpy(), expected)
trace = pd.read_csv(kit / 'results' / 'picks.csv').query("study=='calls'").sort_values('order')
assert mask.loc[mask.selection == 'trace', 'key'].tolist() == trace.key.tolist()

a = design(columns(x))[0]
b = design(columns(z))[0]
s = (x.part_seconds / x.seconds).values
t = (z.part_seconds / z.seconds).values
q = (z.part_joules / z.joules).values
results = []

for (ds, r), sel in mask[mask.selection.isin(['uniform', 'trace'])].groupby(['selection', 'repeat']):
    idx = sel.row.to_numpy()
    assert x.iloc[idx].key.tolist() == sel.key.tolist() and len(set(idx)) == 47
    y = (x.part_joules.iloc[idx] / x.joules.iloc[idx]).values - s[idx]
    for name, model in [('random_forest', RandomForestRegressor), ('extra_trees', ExtraTreesRegressor)]:
        fit = model(n_estimators=150, random_state=2026, n_jobs=1).fit(a[idx], y)
        pred = np.clip(t + fit.predict(b), 0, 1)
        results.append(dict(
            model=name,
            selection=ds,
            repeat=r,
            share_pp=100 * abs(pred - q).mean(),
            metered_J=(abs(pred - q) * z.joules.values).mean()
        ))

df = pd.DataFrame(results)
print(df.groupby(['selection', 'model'])[['share_pp', 'metered_J']].mean())
df.to_csv(out / 'trees.csv', index=False)
