"""Measure training, selection, and prediction end to end. Run as a standalone program."""
from evaluate_compact import fit, RANKS, datasets, columns, RESULT
import tracemalloc, gc, platform
from time import perf_counter
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_info,threadpool_limits

def trial(x,z,r,trace):
    gc.collect()
    if trace:tracemalloc.start()
    start=perf_counter()
    pred,ix,dim=fit(x,z,r)
    ms=1e3*(perf_counter()-start)
    if trace:
        peak=tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return dict(rank_per_phase=r,dim=dim,train=len(x),test=len(z),chosen=len(ix),
                measure='MiB' if trace else 'ms',value=peak/1048576 if trace else ms)

def main():
    b=datasets()[1]
    x=b[(b.month=='October')&(b.setup=='H100_x2')].reset_index(drop=True)
    z=columns(b[b.month=='November'])
    cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor()
    runs=[]
    with threadpool_limits(limits=1):
        assert all(row['num_threads']==1 for row in threadpool_info())
        variants=[0,*RANKS]
        for r in variants:trial(x,z,r,False)
        for trace,n in [(False,15),(True,3)]:
            for i in range(n):
                j=i%len(variants)
                for r in variants[j:]+variants[:j]:
                    runs.append(dict(trial=i+1,cpu=cpu,**trial(x,z,r,trace)))
    a=pd.DataFrame(runs)
    s=a.groupby(['rank_per_phase','dim','measure'],as_index=False).value.agg(['count','median','min','max'])
    a.to_csv(RESULT/'benchmark_trials.csv',index=False)
    s.to_csv(RESULT/'benchmark_summary.csv',index=False)
    print(cpu,s.to_string(index=False),sep='\n')
if __name__=='__main__':main()
