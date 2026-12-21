"""Cross-check the matched comparisons from the saved predictions and scores.

Run from the run directory using python verify_comparisons.py. This script
does not train models or change any files. Use reproduce.py for a full rerun.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'

def read(name):
    return pd.read_csv(RESULTS / (name + '.csv'), float_precision='round_trip')

def near(values, printed, decimals):
    np.testing.assert_allclose(values, printed, atol=0.5 * 10 ** (-decimals), rtol=0)

def main():
    starts = read('first_call_checks').pivot(index='method',columns='subset',values='error_pp')
    near(starts.loc[['uncoupled_fixed','coupled_fixed','uncoupled_share_cv','coupled_share_cv',
                     'random_forest_share_cv','extra_trees_share_cv'], ['first','later']].to_numpy(),
         [[8.91,1.15],[1.30,1.89],[8.81,1.25],[1.98,2.94],[11.61,1.38],[11.08,1.37]],2)
    near(100*(1-starts.loc['coupled_fixed','first']/starts.loc['uncoupled_fixed','first']),85.4,1)

    records = read('call_readings_diagnostic')
    assert len(records) == 297 and records.share_improved.sum() == 224 and records.raised_overestimate.sum() == 284
    estimates = read('phase_weight_checks').query("test=='November' and stratum=='all'")
    fixed = estimates.query("setting=='fixed' and phase_noise==0.02").sort_values('budget')
    best = estimates.query("setting=='CV total'").sort_values('budget')
    assert best.budget.tolist() == fixed.budget.tolist() == [47,467]
    near(fixed.MAPE,[5.85,7.27],2)
    near(fixed.share_pp,[1.82,1.44],2)
    near(best.MAPE,[2.33,2.32],2)
    np.testing.assert_allclose(best.phase_noise,[.02,.2])

    jobs = read('job_coupling_diagnostic')
    assert len(jobs)==378
    near([jobs.uncoupled_abs_pp.mean(),jobs.coupled_abs_pp.mean()],[.366,.398],3)
    change = jobs.coupled_abs_pp-jobs.uncoupled_abs_pp
    near(100*change[jobs.setup.eq('Qwen3-8B')].sum()/change.sum(),72,0)
    print('Matched first-call errors, phase-reading budgets and job attribution.')

    # Each search must pick its minimum pooled training loss.
    scores = read('tree_cv_losses')
    groups = ['target','method','selection','repeat']
    by_group = scores.groupby(groups)
    assert len(by_group)==204 and (by_group.size()==6).all()
    assert (by_group.selected.sum()==1).all()
    winners = scores.loc[scores.selected==1].set_index(groups).sort_index()
    np.testing.assert_allclose(winners.cv_error,by_group.cv_error.min().sort_index())

    # The H100 date split is fixed, so total-only forest fits do not vary across draws.
    metrics=['mape','share_pp','metered_J','predicted_J']
    trees=read('tree_cv_draws').query("selection=='uniform'")
    assert trees.groupby('method').repeat.nunique().eq(100).all()
    tree_means=trees.groupby('method')[metrics].mean()
    near(tree_means.loc[['random_forest_tuned','extra_trees_tuned','kernel_extra_trees_tuned_share']].to_numpy(),
         [[10.57,1.39,33.09,84.47],[10.26,1.35,26.80,77.82],[2.51,1.35,26.80,37.80]],2)
    source=ROOT/'additional'/'hybrid'
    base=pd.read_csv(source/'hybrid_draws.csv',float_precision='round_trip')
    model=base.query("selection=='uniform' and method=='separate_cv'").sort_values('repeat')
    near(model[metrics].mean(),[2.51,1.76,29.48,39.62],2)
    pairs=read('tree_cv_pairs').query("metric=='predicted_J'").set_index('versus')
    limits=read('tree_phase_bound').set_index('method')
    for key,reduction,lower_bound in [('extra_trees_tuned',49.1,66.22),('random_forest_tuned',53.1,68.08)]:
        values=trees.loc[trees.method==key].sort_values('repeat')
        assert len(values)==len(model)==100
        np.testing.assert_array_equal(values.repeat,model.repeat)
        assert (values.predicted_J.to_numpy()>model.predicted_J.to_numpy()).all()
        gap=100*(1-model.predicted_J.mean()/values.predicted_J.mean())
        near(gap,reduction,1)
        np.testing.assert_allclose(gap,pairs.loc[key,'reduction_pct'])
        assert pairs.loc[key,'draw_wins']==100 and pairs.loc[key,'length_wins']==6
        bound=limits.loc[key,'phase_MAE_lower_bound_J']
        near(bound,lower_bound,2)
        np.testing.assert_allclose(bound,.5*limits.loc[key,'total_MAE_J'])
        assert (values.predicted_J>=bound-1e-10).all()
    near(pairs.loc['extra_trees_tuned',['reduction','lo','hi']].astype(float),[38.20,29.43,50.66],2)
    print('Matched training choices, tree and kernel scores, paired comparisons and phase error bounds.')

    sums=read('aggregate_energy').query("scope=='all' and model=='joint'")
    assert len(sums)==1
    near(sums.aggregate_error_pct.iloc[0],0.12,2)
    print('Matched the aggregate energy check over 500 jobs.')

if __name__=='__main__':
    main()
