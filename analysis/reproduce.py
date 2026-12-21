"""Run all analyses from the included source measurements."""
import os
from pathlib import Path
from subprocess import run
import sys

if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    os.environ.pop("PYTHONOPTIMIZE", None)
    Path('results').mkdir(exist_ok=True)
    for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[name]='1'
    # Timing trials depend on the host CPU. Run benchmark_compact.py separately if needed.
    for item in ('run', 'check', 'baselines', 'coupling', 'likelihood', 'balanced',
                 'diagnostic', 'evidence', 'coverage_study', 'magnitude', 'repeats',
                 'windows', 'variable', 'evaluate_compact', 'route', 'phase_transfer', 'aggregate'):
        print(f'Running {item}.py', flush=True)
        run([sys.executable, item+'.py'], check=True)
    run([sys.executable, 'validation/run_validation.py'], check=True)
    run([sys.executable, 'additional/run_checks.py', '.'], check=True)
    # hybrid.py in additional/run_checks.py creates the matched loss arrays
    # used in the paired comparison with tuned Random Forest and Extra Trees.
    for item in ('first_calls', 'explain', 'phase_weight', 'tree_cv', 'verify_comparisons'):
        print(f'Running {item}.py', flush=True)
        run([sys.executable, '-B', item+'.py'], check=True)
    print('Analysis complete. See results/, validation/ and additional/ for scores and diagnostics/ for the two intermediate plots.')
