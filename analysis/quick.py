"""Re-fit the fixed model, using only the raw data and one set of phase readings."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from prepare import datasets
from variable import source
from compare import columns
from model import TwoClocks

def main():
    jobs, calls, _ = datasets()
    train = calls.query("setup=='H100_x2' and month=='October'").reset_index(drop=True)
    test = calls.query("setup=='H100_x2' and month=='November'").reset_index(drop=True)
    assert (len(train), len(test)) == (467, 297)
    assert set(train.sequence).isdisjoint(test.sequence)
    assert set(train.key).isdisjoint(test.key)
    x = columns(test)
    model = TwoClocks(train, x)
    selected = model.choose()
    assert len(set(selected)) == 47 and train.loc[selected, 'cached_tokens'].gt(0).all()
    baseline = model.predict(train, selected)
    # Perturb withheld phase readings. The chosen rows and predictions must stay fixed.
    changed = train.copy()
    mask = ~changed.index.isin(selected)
    changed.loc[mask, 'part_joules'] = 0.731 * changed.loc[mask, 'joules']
    alternate = TwoClocks(changed, x)
    np.testing.assert_array_equal(selected, alternate.choose())
    rerun = alternate.predict(changed, selected)
    np.testing.assert_allclose(rerun.total, baseline.total)
    np.testing.assert_allclose(rerun.share, baseline.share)
    np.testing.assert_allclose(baseline.share * test.joules + (1 - baseline.share) * test.joules, test.joules)
    assert np.all((0 <= baseline.share) & (baseline.share <= 1))
    calls_pp = 100 * np.mean(np.abs(baseline.share - test.part_joules/test.joules))
    np.testing.assert_allclose(calls_pp, 1.82, atol=0.005, rtol=0)
    # Each language is held out in exactly one fold, along with all of its scripts.
    predictions = pd.Series(index=jobs.index, dtype=float)
    for fold in range(1, 6):
        held_out = jobs[jobs.fold == fold]
        tr = jobs[jobs.fold != fold]
        assert set(tr.group).isdisjoint(held_out.group)
        for setup, part in held_out.groupby('setup'):
            local = tr[tr.setup == setup].reset_index(drop=True)
            fit = TwoClocks(local, columns(part))
            predictions.loc[part.index] = fit.predict(local, fit.choose()).total
    assert len(predictions) == 500 and predictions.notna().all()
    measured, estimated = jobs.joules.sum() / 3.6e6, predictions.sum() / 3.6e6
    err = 100 * abs(estimated / measured - 1)
    np.testing.assert_allclose([measured, estimated], [76.454, 76.546], atol=0.0005, rtol=0)
    np.testing.assert_allclose(err, 0.12, atol=0.005, rtol=0)
    earlier = source('alpaca')
    later = source('codefeedback').dropna(subset=['input_tokens'])
    assert (len(earlier), len(later), later.output_tokens.nunique()) == (5099,3388,600)
    assert pd.to_datetime(earlier.end, utc=True,format='mixed').max() < pd.to_datetime(later.start,utc=True,format='mixed').min()
    out = Path('quick')
    out.mkdir(exist_ok=True)
    train.loc[selected,['key','cached_tokens']].to_csv(out/'selected.csv', index=False)
    jobs[['key','fold','setup','joules']].assign(estimate_joules=predictions).to_csv(out/'jobs.csv',index=False)
    test[['key','joules','part_joules']].assign(share=baseline.share).to_csv(out/'calls.csv',index=False)
    result = dict(training_calls=len(train), selected_readings=len(selected), evaluation_calls=len(test),
                  call_share_mae_pp=float(calls_pp), jobs=len(jobs), measured_kWh=float(measured),
                  estimated_kWh=float(estimated), aggregate_error_pct=float(err),
                  gemma_train=len(earlier), gemma_evaluation=len(later))
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f"PASS   {len(selected)} selected readings. Hidden readings do not change the predictions.")
    print(f"PASS   {len(test)} evaluation calls. Phase allocations sum to each measured total.")
    print(f"PASS   {len(jobs)} jobs in five language folds. Aggregate error {err:.3f}%.")
    print(f"PASS   {len(later):,} complete later Gemma calls. Training ends before evaluation starts.")

if __name__ == '__main__':
    main()
