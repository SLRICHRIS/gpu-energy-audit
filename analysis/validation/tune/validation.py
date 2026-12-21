"""Tune energy and share using only October data, then score on November.
Run via reproduce.py. All selection rules have a budget of 47 readings.
A validation fold excludes the entire workload group of each scored reading.
The conditional covariance formulation allows many masks to share a factorization.
"""

import os
import sys
from pathlib import Path
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

sys.dont_write_bytecode = True
folder = Path(__file__).resolve().parent
extra = len(sys.argv) > 3 and sys.argv[3] == 'extra'
if extra:
    folder = folder.parent / 'sensitivity'
    folder.mkdir(exist_ok=True)

kit = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(kit))

from balanced import GRID, DEFAULT, predict, keys
import numpy as np
import pandas as pd
from model import features, arr, gram, blocks, TwoClocks, pick
from compare import columns
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import GroupKFold
rep = int(sys.argv[2]) if len(sys.argv) > 2 else 100


def load(s):
    return pd.read_csv(kit / 'results' / (s + '.csv'), float_precision='round_trip')

d = load('Calls_966').query("setup=='H100_x2'")

x = d[d.month.eq('October')].reset_index(drop=True)
z = d[d.month.eq('November')].reset_index(drop=True)

assert len(x) == 467 and len(z) == 297 and set(x.key).isdisjoint(z.key)
pilot = TwoClocks(x, columns(x.head(1)))
B = pilot.choose()
assert x.iloc[B].key.tolist() == load('picks').query("study=='calls'").sort_values('order').key.tolist()

# The main run advances the same random generator through all preceding
# multilingual samples. A separate optional seed supports sensitivity checks.
rng = np.random.default_rng(20261221 if extra else 2026)
if not extra:
    for r in load('split_sizes').query("study=='jobs'").itertuples():
        for _ in range(100):
            rng.choice(int(r.n_eligible), size=int(r.n_selected), replace=False)

largest = pilot.choose(policy='max')
# Each entry contains the policy, draw number, fitted labels and scored labels.
designs = [('trace', 0, B, B), ('maxvar', 0, largest, largest)]

# Random: cross-fit all 47. Mixed: reserve 10 random choices, collect 37 among the remaining
# by trace. Use only the random ten's out-of-fold share errors to choose share parameters.
for r in range(rep):
    u = rng.choice(len(x), 47, replace=False)
    designs.append(('uniform', r, u, u))
    v = u[:10]
    eligible = np.ones(len(x), bool)
    eligible[v] = False
    selected = pick(pilot.S, eligible, 37, 0.02)
    designs.append(('mixed', r, np.r_[v, selected], v))

idx = np.array([a[2] for a in designs])
assert all((len(set(a)) == 47 for a in idx))
score = np.zeros((len(designs), len(x)), bool)
for j, (_, _, _, v) in enumerate(designs):
    score[j, v] = True

pd.DataFrame(
    [(ds, r, i, x.key.iloc[i], int(score[j, i])) for j, (ds, r, u, v) in enumerate(designs) for i in u],
    columns=['selection', 'repeat', 'row', 'key', 'share_validation']
).to_csv(folder / 'selections.csv', index=False)


def evaluate(i, j):
    """Return this group fold’s contributions to total and share error."""
    a = x.iloc[i]
    b = columns(x.iloc[j])
    U, V = features(a)
    W, Y = features(b)
    t = arr(a.seconds)
    s = arr(a.part_seconds) / t
    E = arr(a.joules)
    P0 = float(np.median(E / t))
    p = E / t / P0 - 1
    T = arr(b.seconds)
    r = arr(b.part_seconds) / T
    m = len(i)
    # Slot m is a dummy index for readings in held-out groups. The zero-padded
    # system gives each excluded reading exactly zero influence on the fit.
    rows = np.full(len(x), m)
    rows[i] = np.arange(m)
    sel = rows[idx]
    live = sel != m
    # Only selected labels from training groups enter the phase target.
    h = np.zeros_like(sel, dtype=float)
    observed = sel[live]
    h[live] = (arr(a.part_joules)[observed] - s[observed] * E[observed]) / t[observed] / P0
    assert set(x.group.iloc[i]).isdisjoint(x.group.iloc[j])
    target = arr(x.joules)[j]
    qtrue = arr(x.part_joules)[j] / target
    # Cache the kernel and total-only conditional matrices by their parameters.
    # Only the final 47 by 47 solve changes with the contrast noise variance.
    out = np.zeros((len(designs), len(GRID), 2))
    previous = None
    for k, (ell, rho, lp, lh) in enumerate(GRID):
        if previous is None or previous[:2] != (ell, rho):
            g1, g2, h1, h2 = (gram(U, U, ell), gram(V, V, ell), gram(U, W, ell), gram(V, Y, ell))
        if previous != (ell, rho, lp):
            previous = (ell, rho, lp)
            K, L, _, H = blocks(g1, rho * g2, s, s)
            A, B1, C, D = blocks(h1, rho * h2, s, r)
            c = cho_factor(K + lp * np.eye(m))
            w = cho_solve(c, p)
            LL = cho_solve(c, L)
            pred0 = 1 + A @ w
            pred1 = C @ w
            M = np.pad(H - L.T @ LL, ((0, 1), (0, 1)))
            err = h - np.r_[L.T @ w, 0.0][sel]
            SA = M[sel[:, :, None], sel[:, None, :]]
            B2 = np.pad((B1 - A @ LL).T, ((0, 1), (0, 0)))[sel]
            D2 = np.pad((D - C @ LL).T, ((0, 1), (0, 0)))[sel]
        alpha = np.linalg.solve(SA + np.eye(47) * lh, err[:, :, None])[:, :, 0]
        power = np.maximum(1e-08, pred0 + np.einsum('ij,ijk->ik', alpha, B2))
        contrast = pred1 + np.einsum('ij,ijk->ik', alpha, D2)
        Ehat = power * P0 * T
        qhat = np.clip(r + contrast / power, 0, 1)
        out[:, k, 0] = 100 * np.abs(Ehat / target - 1).sum(axis=1) / len(x)
        out[:, k, 1] = 100 * (score[:, j] * np.abs(qhat - qtrue)).sum(axis=1) / score.sum(axis=1)
    return out

g = GroupKFold(n_splits=5, shuffle=True, random_state=2026)

cv = np.zeros((len(designs), len(GRID), 2))

for fold, (i, j) in enumerate(g.split(x, groups=x.group)):
    cv += evaluate(i, j)
    print('completed fold', fold, flush=True)

ref = load('balanced_cv').query("study=='calls'")
np.testing.assert_allclose(cv[0], ref[['total', 'share']].values, atol=1e-07)
np.savetxt(folder / 'grid.csv', np.array(GRID), header=','.join(keys), delimiter=',', comments='')
np.save(folder / 'validation_scores.npy', cv)

rows = []
fixed = GRID.index(DEFAULT)
answers = []

for index, (ds, repeat, ids, valids) in enumerate(designs):
    train = x.copy()
    train.loc[~train.index.isin(ids), 'part_joules'] = float('nan')
    assert train.part_joules.count() == 47
    ixE, ixQ = cv[index].argmin(axis=0)
    both = (cv[index] / cv[index, fixed]).mean(axis=1).argmin()
    preds = {k: predict(train, columns(z), GRID[k]) for k in set([fixed, ixE, ixQ, both])}
    for label, ie, iq in [
        ('fixed', fixed, fixed),
        ('joint_cv', both, both),
        ('separate_cv', ixE, ixQ),
        ('tune_total_fix_share', ixE, fixed)
    ]:
        pr, qs = (preds[ie][0], preds[iq][1])
        answers.append((ds, repeat, label, ie, iq, len(valids), pr, qs))

# All predictions fixed before test metrics.
E = arr(z.joules)
A = arr(z.part_joules)
for ds, repeat, label, ie, iq, nval, pr, qs in answers:
    jper = (np.abs(pr * qs - A) + np.abs(pr * (1 - qs) - (E - A))) / 2
    rows.append(dict(
        selection=ds,
        repeat=repeat,
        method=label,
        energy_index=ie,
        share_index=iq,
        nval=nval,
        mape=100 * np.abs(pr / E - 1).mean(),
        share_pp=100 * np.abs(qs - A / E).mean(),
        metered_J=np.abs(E * qs - A).mean(),
        predicted_J=jper.mean()
    ))

r = pd.DataFrame(rows)
if not extra and rep == 100:
    matched = r.query("selection=='uniform' and method=='fixed'").sort_values('repeat')
    saved = load('random_summary').query("study=='calls'").sort_values('repeat')
    np.testing.assert_allclose(matched.share_pp, saved.part_pp, atol=1e-09)
    np.testing.assert_allclose(matched.mape, saved.mape, atol=1e-09)

r.to_csv(folder / 'validation_results.csv', index=False)
print(r.head(8).round(5).to_string(index=False))
print(r.groupby(['selection', 'method'])[['mape', 'share_pp', 'metered_J', 'predicted_J']].mean().round(4).to_string())
print(r.groupby(['selection', 'method']).share_pp.quantile([0.1, 0.5, 0.9]).unstack().round(4).to_string())
