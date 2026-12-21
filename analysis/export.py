"""Join held-out predictions to source rows without combining incompatible observations."""
from prepare import *
from assess import losses

def export():
    p=pd.read_csv(RESULT/'predictions.csv')
    tables={'GPU_Jobs_500':('Jobs_500',['jobs']), 'GPU_Calls_966_Phases':('Calls_966',['october','calls'])}
    for name,(src,tests) in tables.items():
        x=pd.read_csv(RESULT/(src+'.csv'))
        d=p[p.study.isin(tests)][['key','study','fold','joint_J','joint_share']].copy()
        d=d.rename(columns={'study':'validation','joint_J':'predicted_joules','joint_share':'predicted_phase_share','fold':'validation_fold'})
        x=x.drop(columns=['fold'],errors='ignore').merge(d,on='key',validate='one_to_one',how='left')
        assert x.predicted_joules.notna().all() and x.key.is_unique
        # A split is excluded when its setup has no eligible training phase measurements.
        if src=='Jobs_500':x.loc[x.setup=='Qwen3-8B_0shot','predicted_phase_share']=np.nan
        x['measured_phase_share']=x.part_joules/x.joules
        x['predicted_gpu_Wh']=x.predicted_joules/3600
        x['predicted_scenario_gpu_gCO2e']=x.predicted_joules*GRID/3.6e6
        x['scenario_phase_gCO2e']=x.part_joules*GRID/3.6e6
        x['predicted_scenario_phase_gCO2e']=x.predicted_phase_share*x.predicted_scenario_gpu_gCO2e
        x['total_abs_error_pct']=100*abs(x.predicted_joules/x.joules-1)
        x['phase_abs_error_pp']=100*abs(x.predicted_phase_share-x.measured_phase_share)
        first=['key','setup','validation','input_tokens','output_tokens','total_tokens','seconds','part_seconds',
               'measured_gpu_Wh','predicted_gpu_Wh','scenario_gCO2e_per_kWh','scenario_gpu_gCO2e','predicted_scenario_gpu_gCO2e',
               'total_abs_error_pct','measured_phase_share','predicted_phase_share','phase_abs_error_pp',
               'scenario_phase_gCO2e','predicted_scenario_phase_gCO2e']
        x=x[first+[i for i in x.columns if i not in first]]
        x.to_csv(RESULT/(name+'.csv'),index=False)
    rows=[]
    for k in ('jobs','calls','october','to_Low','to_High','long_context'):
        d=p[p.study==k]
        for m in ('joint','no_parts','all_parts','independent','separate_contrast','extra_trees'):
            true=d.part_joules*GRID/3.6e6
            pred=d[m+'_share']*d[m+'_J']*GRID/3.6e6
            rows.append(dict(study=k,model=m,n_all=len(d),n_split=true.count(),grid_gCO2e_per_kWh=GRID,
                measured_based_gCO2e=(d.joules*GRID/3.6e6).sum(),estimated_gCO2e=(d[m+'_J']*GRID/3.6e6).sum(),
                phase_mae_gCO2e=abs(pred-true).mean(),mape_pct=losses(d,m,'total').mean(),share_mae_pp=losses(d,m,'part').mean()))
    pd.DataFrame(rows).to_csv(RESULT/'carbon_metrics.csv',index=False)
    print('Wrote the two evaluation tables and carbon metrics.')
if __name__=='__main__':export()
