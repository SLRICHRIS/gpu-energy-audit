"""Audit comparisons, sensitivity, and make the vector plots in Figures 2 and 4."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[name]='1'
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from model import TwoClocks,arr
from compare import columns
from balanced import data,P
out=Path('diagnostics')
out.mkdir(exist_ok=True)
a=data('Calls_966')
x=a[a.month.eq('October') & a.setup.eq('H100_x2')].reset_index(drop=True)
z=a[a.month.eq('November')].reset_index(drop=True)
ref=TwoClocks(x,columns(z)); index=ref.choose()
k=data('picks')
assert k[k.study.eq('calls')].key.tolist()==x.iloc[index].key.tolist()
scores=[]
for size in [47,467]:
    for noise in [.005,.02,.08]:
        ref.noise=noise
        pred=ref.predict(x,index if size==47 else np.arange(467))
        scores.append([size,noise,100*abs(pred.total/arr(z.joules)-1).mean(),100*abs(pred.share-arr(z.part_joules)/arr(z.joules)).mean()])
print(pd.DataFrame(scores,columns=['n','lambda_h','MAPE','share']))
pred=data('predictions')
p=pred[pred.study.eq('calls')].set_index('key').loc[z.key].copy()
assert len(p)==297
p['length']=p.unit.astype(float).astype(int)
p['sequence']=z.sequence.values
p['turn']=p.groupby('sequence').cumcount()+1
assert p.sequence.nunique()==33 and p.turn.max()==9
d=data('balanced_predictions')
b=d[d.study.eq('calls') & d.method.eq('balanced')].set_index('key').loc[p.index]
p['fixed']=abs(100*(p.joint_J/p.joules-1))
p['cv']=b.mape
p['time_signed']=p.part_seconds/p.seconds*p.joules-p.part_joules
p['fixed_signed']=p.joint_share*p.joules-p.part_joules
p['cv_total_fixed_share']=(abs(b.estimate_J*p.joint_share-p.part_joules)+abs(b.estimate_J*(1-p.joint_share)-(p.joules-p.part_joules)))/2
print('CV totals with fixed shares, MAE per phase J',p.cv_total_fixed_share.mean())
p[['sequence','length','turn','fixed','cv','time_signed','fixed_signed','cv_total_fixed_share']].to_csv(P/'call_diagnostics.csv')
bylength=p.groupby('length')[['fixed','cv']].mean()
byturn=p.groupby('turn')[['time_signed','fixed_signed']].mean()
print(bylength,byturn,sep='\n')
print('CV total wins', (p.cv<p.fixed).sum())
for group,rows in p.groupby('cache_bits'):
    print('cache', group,len(rows), *(100*(rows[name+'_share']-rows.part_joules/rows.joules).abs().mean() for name in ['no_parts','joint']))
for study in ['calls','jobs']:
    g=pred[pred.study.eq(study)].copy()
    g=g.merge(data('baseline_offsets'),on=['study','fold','setup'],how='left')
    g['mean_share']=(g.part_seconds/g.seconds+g.mean_correction_pp/100).clip(0,1)
    for name in ['no_parts','mean']:
        gain=100*((g[name+'_share']-g.part_joules/g.joules).abs()-(g.joint_share-g.part_joules/g.joules).abs())
        groups=gain.groupby(g.unit if study=='calls' else g.group).agg(['sum','count'])
        n=len(groups)
        draws=np.random.default_rng(2026).multinomial(n,np.full(n,1/n),size=20000)
        print(study, name, 'share error reduction, pp',gain.mean(),np.quantile(draws@groups['sum']/(draws@groups['count']), [.025,.975]),'groups',n,'calls or jobs improved', (gain>0).sum())
    draws=data('random_draws')
    r=draws[draws.study.eq(study)].groupby('repeat')[['n_total','n_parts','total_loss','part_loss']].sum()
    m=r.total_loss/r.n_total
    s=r.part_loss/r.n_parts
    print(study,'Random mean total/share, draws better on each metric',m.mean(),s.mean(),(m<100*(g.joint_J/g.joules-1).abs().mean()).sum(),(s<100*(g.joint_share-g.part_joules/g.joules).abs().mean()).sum())
mpl.rcParams.update({'font.family':'Liberation Serif','font.size':8.25,'text.color':'#123453','axes.labelcolor':'#123453','xtick.color':'#284564','ytick.color':'#284564','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9aaebe','axes.linewidth':.6,'pdf.fonttype':42,'xtick.major.size':2.2,'ytick.major.size':2.2,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.width':.5,'ytick.major.width':.5})
blue,orange,green='#0064C9','#bb5100','#00786A'
def panel(width,height,box):
    f=plt.figure(figsize=(width,height))
    ax=f.add_axes(box)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#d9e5ee',lw=.65)
    return f,ax
def key(ax):
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False,ncol=2,handlelength=1.6,handletextpad=.4,columnspacing=1.1,borderaxespad=0,borderpad=0,fontsize=8.25)
f,ax=panel(3.48,1.76,[.119,.247,.866,.629])
i=np.arange(6)
for col,delta,c,t in [('fixed',-.193,blue,'Fixed fit'),('cv',.193,green,'Grouped validation')]:
    ax.bar(i+delta,bylength[col],.36,color=c,label=t)
    for j,y in enumerate(bylength[col]):ax.text(j+delta,y+.14,format(y,'.1f'),ha='center',va='bottom',fontsize=7.6,color=c)
ax.set_xticks(i,[f'{x:,}' for x in bylength.index],fontsize=7.9)
ax.set(xlim=(-.54,5.54),ylim=(0,10),yticks=[0,2,4,6,8,10],ylabel='Total MAPE (%)',xlabel='Starting context length (tokens)')
ax.yaxis.labelpad=1
key(ax)
f.savefig(out/'lengths.pdf')
f,ax=panel(3.48,1.58,[.165,.274,.81,.573])
for col,style,c,t in [('time_signed','o-',orange,'Time split'),('fixed_signed','D--',blue,'Joint fit')]:
    ax.plot(byturn.index,byturn[col],style,color=c,lw=1.15,ms=3.6,label=t)
ax.axhline(0,color='#628096',lw=.6,zorder=0)
ax.set(xticks=range(1,10),xlim=(.7,9.3),ylim=(-550,160),yticks=[-500,-300,-100,100],xlabel='Call number within a sequence',ylabel='Signed error (J)')
ax.yaxis.labelpad=.5
key(ax)
f.savefig(out/'turns.pdf')
