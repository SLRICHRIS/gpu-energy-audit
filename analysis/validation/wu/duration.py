"""Recheck Table VII's Wu-style regression on the original call splits.

Run python duration.py --kit PATH_TO_EXTRACTED_SUPPLEMENT --output OUTDIR
or run from the run directory without --kit. This script uses the provided
call data and source extracts, does not modify them, and needs numpy/pandas.
All coefficients are fit by unregularized least squares on training calls only.
All fits are through the origin except the affine-time baseline. The duration
coefficient is unconstrained and is not a measurement of idle power.
"""

from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd


def h100(root):
    df = pd.read_csv(root / 'results' / 'Calls_966.csv').query("setup=='H100_x2'").copy()
    active = {}
    for name in df.source_file.unique():
        file = root / 'source' / 'cache_raw' / name
        for n, line in enumerate(file.read_text().splitlines(), 1):
            r = json.loads(line)
            if r['mode'] not in ('append', 'sweep', 'agent'):
                continue
            gross, act = [sum((sum(r[p + suffix].values()) for p in ('prefill', 'decode'))) for suffix in ('_J', '_active_J')]
            active[name, n] = (gross, act)
    assert len(active) == len(df)
    pairs = np.array([active[row.source_file, row.record] for row in df.itertuples()])
    np.testing.assert_allclose(df.joules, pairs[:, 0])
    df['active'] = pairs[:, 1]
    assert (df.active > 0).all()
    df['idle_watts'] = (df.joules - df.active) / df.seconds
    assert df.groupby('source_file').idle_watts.std().max() < 1e-08
    print('Implied idle watts by H100 source from recorded gross minus active energy')
    print(df.groupby('source_file').idle_watts.agg(['size', 'mean']).to_string())
    assert df.output_tokens.eq(256).all()
    return (df[df.month.eq('October')], df[df.month.eq('November')])


def gemma(root, name):
    r = pd.read_csv(root / 'source' / 'husom' / (name + '.csv'))
    assert r.model_name.eq('gemma:7b').all()
    return pd.DataFrame(dict(
        input_tokens=r.prompt_token_length,
        output_tokens=r.response_token_length,
        seconds=r.total_duration / 1000000000.0,
        joules=r.energy_consumption_llm_gpu * 3600000.0
    )).dropna(subset=['input_tokens'])


def X(df):
    i, o, t = (df[k].to_numpy(float) for k in ['input_tokens', 'output_tokens', 'seconds'])
    return np.column_stack([i, o, i * o + 0.5 * o ** 2, t, np.ones(len(df))])


def fit(x, z, y):
    # Column scaling as in baselines.py. Preserve the rank for fixed replies.
    scale = x.max(axis=0)
    beta, _, rank, _ = np.linalg.lstsq(x / scale, y, rcond=None)
    return (z @ (beta / scale), rank, beta / scale)


def main(root, output):
    raw = pd.read_csv(root / 'results' / 'baseline_totals.csv')
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, (tr, te) in [
        ('H100', h100(root)),
        ('Gemma', (gemma(root, 'alpaca'), gemma(root, 'codefeedback')))
    ]:
        assert (len(tr), len(te)) == {'H100': (467, 297), 'Gemma': (5099, 3388)}[ds]
        u, v = (X(tr), X(te))

        def score(name, mode, p, j, rank, watts=np.nan):
            y = te[mode].to_numpy(float)
            rows.append(dict(
                dataset=ds,
                target=mode,
                model=name,
                n_train=len(tr),
                n_test=len(te),
                features=len(j),
                rank=rank,
                MAPE_pct=100 * np.mean(np.abs(p / y - 1)),
                MAE_J=np.mean(np.abs(p - y)),
                bias_pct=100 * (p.sum() / y.sum() - 1),
                duration_coefficient_W=watts,
                nonpositive_predictions=(p <= 0).sum()
            ))
        designs = {
            'tokens': [0, 1],
            'Wu_terms': [0, 1, 2],
            'time_and_intercept': [3, 4],
            'tokens_plus_time': [0, 1, 3],
            'Wu_terms_plus_time': [0, 1, 2, 3]
        }
        for target in ['joules', 'active'] if ds == 'H100' else ['joules']:
            recorded = {}
            for name, k in designs.items():
                pred, rank, beta = fit(u[:, k], v[:, k], tr[target].to_numpy(float))
                if name == 'time_and_intercept':
                    pred = np.maximum(pred, 1e-08)
                if 2 in k and ds == 'H100':
                    assert rank == len(k) - 1
                    np.testing.assert_allclose(
                        pred,
                        recorded['tokens_plus_time' if 3 in k else 'tokens'],
                        rtol=1e-10
                    )
                else:
                    assert rank == len(k)
                recorded[name] = pred
                score(name, target, pred, k, rank, beta[k.index(3)] if 3 in k else np.nan)
                if name in ('tokens', 'Wu_terms') and target == 'joules':
                    orig = raw[raw.dataset.eq(ds) & raw.terms.eq(len(k))].iloc[0]
                    np.testing.assert_allclose(rows[-1]['MAPE_pct'], orig.total_mape_pct)
                if name == 'Wu_terms' and target == 'active':
                    # Sensitivity translating the active prediction back to measured gross
                    # joules. Use only the October idle rate, never test energy as a feature.
                    watts = tr.idle_watts.mean()
                    score(
                        'active_Wu_plus_train_idle',
                        'joules',
                        pred + watts * v[:, 3],
                        k + [3],
                        rank,
                        watts
                    )
    out = pd.DataFrame(rows)
    out['target'] = out.target.map({'joules': 'gross_GPU_J', 'active': 'above_idle_GPU_J'})
    out.to_csv(output / 'duration_scores.csv', index=False)
    print(out.to_string(index=False))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit', type=Path, default=Path.cwd())
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    main(a.kit, a.output)
