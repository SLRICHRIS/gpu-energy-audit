"""Compare offsets and linear corrections for the same phase readings.
Run via reproduce.py. This script checks every uniform draw against run.py.
"""

from pathlib import Path
import os
import sys
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
OUT = Path(__file__).resolve().parent
KIT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(KIT))

from model import TwoClocks
from compare import columns, design


def read(name):
    return pd.read_csv(KIT / 'results' / (name + '.csv'), float_precision='round_trip')

picks = read('picks')
saved = read('predictions')

calls = read('Calls_966').query('setup=="H100_x2"').copy()
calls['first'] = calls.record.eq(calls.groupby('sequence').record.transform('min'))
calls['miss'] = calls.cached_tokens.eq(0)
calls['turn'] = calls.groupby('sequence').record.rank(method='first').astype(int)
x = calls.query('month=="October"').reset_index(drop=True)
z = calls.query('month=="November"').reset_index(drop=True)

assert len(x) == 467 and len(z) == 297 and (not set(x.sequence) & set(z.sequence))
assert z.groupby('sequence').size().eq(9).all() and (z['first'] == z.miss).all()
assert x['first'].sum() == 50 and x.miss.sum() == 87


def values(z):
    return z.part_seconds.to_numpy() / z.seconds.to_numpy()


def actual(z):
    return z.part_joules.to_numpy() / z.joules.to_numpy()


def controls(x, z, b, model):
    # The training labels are indexed once, prior to fitting any control.
    lab = x.iloc[b]
    target = actual(lab) - values(lab)
    r = values(z)

    def q(d):
        return np.clip(r + d, 0, 1)
    shares = dict(time=r, mean=q(target.mean()), joint=model.predict(x, b).share)
    if 'first' in x:
        for name in ('first', 'miss'):
            g = lab[name].to_numpy()
            # Defined fallback on unseen strata: assign by time, with no learned offset.
            adjustment = np.array([target[g == v].mean() if (g == v).any() else 0.0 for v in (False, True)])
            shares[name + '_offset'] = q(adjustment[z[name].to_numpy().astype(int)])
    # Identical phase features to the archived forest. Standardize on labeled training cases.
    X = design(columns(lab))[0]
    Z = design(columns(z))[0]
    scale = StandardScaler().fit(X)
    X, Z = (scale.transform(X), scale.transform(Z))

    def ols(X, Z):
        coef, res, rank, svals = np.linalg.lstsq(X, target - target.mean(), rcond=1e-12)
        return (q(target.mean() + Z @ coef), rank)
    shares['OLS'], rank = ols(X, Z)
    shares['ridge_0.1'] = q(Ridge(alpha=0.1).fit(X, target).predict(Z))
    if 'first' in x:
        # October gives log(I*b/16)=log I and feature 3=1-2 (zero-based).
        # Drop redundant features to assess extrapolation on November's 8-bit cache.
        use = [0, 1, 2, 5, 6]
        shares['OLS_nonredundant'], _ = ols(X[:, use], Z[:, use])
    return (shares, rank)


def predict_selected(study, fold, x, z):
    name = x.setup.iloc[0]
    p = picks.loc[(picks.study == study) & (picks.fold == fold) & (picks.setup == name)].sort_values('order')
    model = TwoClocks(x, columns(z))
    b = model.choose()
    assert x.iloc[b].key.tolist() == p.key.tolist()
    truth = saved.query('study==@study and fold==@fold and setup==@name').set_index('key').loc[z.key]
    shares, rank = controls(x, z, b, model)
    np.testing.assert_allclose(shares['joint'], truth.joint_share, atol=1e-10)
    for method in ['random_forest', 'no_parts']:
        shares[method] = truth[method + '_share'].to_numpy()
    return (z.assign(**shares), list(shares), model, b, rank)


def metrics(z, names, block, seq=False):
    e = z.joules.to_numpy()
    err = z[names].to_numpy() * e[:, None] - z.part_joules.to_numpy()[:, None]
    if seq:
        j = pd.factorize(z.sequence)[0]
        e = np.bincount(j, weights=e)
        err = np.column_stack([np.bincount(j, weights=v) for v in err.T])
    return pd.DataFrame(dict(
        block=block,
        method=names,
        n=len(e),
        share_pp=100 * np.mean(abs(err / e[:, None]), axis=0),
        phase_mae_J=np.mean(abs(err), axis=0),
        phase_bias_J=err.mean(0)
    ))


def by_part(z, names):
    return pd.concat([
        metrics(z, names, 'all'),
        metrics(z.loc[z['first']], names, 'first'),
        metrics(z.loc[~z['first']], names, 'later'),
        metrics(z, names, 'sequence', True)
    ])

z0, names, model, b, rank = predict_selected('calls', 1, x, z)
assert len(b) == 47 and (not x.iloc[b]['first'].any()) and (not x.iloc[b].miss.any())
print('selected', x.iloc[b]['mode'].value_counts().to_dict(), 'OLS rank excluding intercept', rank)
print('time split first', z0.loc[z0['first'], 'key'].size)
z0[[
    'key',
    'turn',
    'sequence',
    'position',
    'joules',
    'part_joules',
    *names
]].to_csv(OUT / 'call_controls.csv', index=False)
main = by_part(z0, names)
turns = pd.concat([metrics(v, names, k) for k, v in z0.groupby('turn')])
turns.to_csv(OUT / 'turn_metrics.csv', index=False)
contr = []

for label, row in [('all', z0), ('first', z0.loc[z0['first']]), ('later', z0.loc[~z0['first']])]:
    for comparator in ['mean', 'time', 'first_offset', 'OLS', 'no_parts', 'random_forest']:
        d = np.abs(actual(row) - row[comparator].to_numpy()) - np.abs(actual(row) - row.joint.to_numpy())
        contr.append(dict(
            block=label,
            control=comparator,
            n=len(d),
            wins=(d > 0).sum(),
            gain_pp=100 * d.mean(),
            sum_pp=100 * d.sum(),
            gain_J=np.mean(d * row.joules)
        ))

dif = pd.DataFrame(contr)
dif.to_csv(OUT / 'joint_vs_controls.csv', index=False)
print(dif.to_string(index=False))

jobs = read('Jobs_500')
out = []
for fold in range(1, 6):
    for setup, te in jobs.loc[(jobs.fold == fold) & jobs.part_joules.notna()].groupby('setup'):
        tr = jobs.loc[(jobs.fold != fold) & (jobs.setup == setup)].reset_index(drop=True)
        assert not set(tr.group) & set(te.group)
        pred, labels, _, _, _ = predict_selected('jobs', fold, tr, te)
        out.append(pred)

jo = pd.concat(out)
assert len(jo) == jo.key.nunique() == 378
jo[['key', 'setup', 'fold', 'joules', 'part_joules', *labels]].to_csv(OUT / 'job_controls.csv', index=False)
main = pd.concat([main, metrics(jo, labels, 'jobs')])
main.to_csv(OUT / 'control_metrics.csv', index=False)
print(main.to_string(index=False))

# Reproduce all 100 matched random draws used by run.py, including its previous jobs draws.
draws = []

rng = np.random.default_rng(2026)
for _, row in read('split_sizes').query('study=="jobs"').iterrows():
    for _ in range(100):
        rng.choice(int(row.n_eligible), size=int(row.n_selected), replace=False)

arch = read('random_draws').query('study=="calls"').sort_values('repeat')

for policy in ['random', 'stratified']:
    if policy == 'stratified':
        rng = np.random.default_rng(2026)
    for k in range(100):
        if policy == 'random':
            ix = model.choose(0.1, 'random', rng)
        else:
            ix = np.r_[
                rng.choice(np.flatnonzero(x['first']), 5, replace=False),
                rng.choice(np.flatnonzero(~x['first']), 42, replace=False)
            ]
        shares, _ = controls(x, z, ix, model)
        if policy == 'random':
            np.testing.assert_allclose(
                100 * np.sum(abs(shares['joint'] - actual(z))),
                arch.iloc[k].part_loss,
                atol=1e-08
            )
        d = by_part(z.assign(**shares), list(shares))
        draws.append(d.assign(
            selection=policy,
            repeat=k,
            starts=x.iloc[ix]['first'].sum(),
            misses=x.iloc[ix].miss.sum()
        ))

draws = pd.concat(draws, ignore_index=True)
draws.to_csv(OUT / 'draw_metrics.csv', index=False)

summary = draws.groupby(['selection', 'block', 'method']).agg(
    share_pp=('share_pp', 'mean'),
    median_pp=('share_pp', 'median'),
    phase_mae_J=('phase_mae_J', 'mean'),
    min_start=('starts', 'min'),
    max_start=('starts', 'max')
).reset_index()
summary.to_csv(OUT / 'draw_summary.csv', index=False)
print(summary[summary.block == 'all'].to_string(index=False))
pairs = []
for (p, g), t in draws.groupby(['selection', 'block']):
    for metric in ('share_pp', 'phase_mae_J'):
        v = t.pivot(index='repeat', columns='method', values=metric)
        for control in v.columns.drop('joint'):
            d = v[control] - v.joint
            pairs.append(dict(
                selection=p,
                block=g,
                metric=metric,
                comparator=control,
                draws=len(d),
                joint_wins=(d > 0).sum(),
                mean_drop=d.mean(),
                relative_drop_pct=100 * d.mean() / v[control].mean()
            ))

pd.DataFrame(pairs).to_csv(OUT / 'comparison_draws.csv', index=False)
