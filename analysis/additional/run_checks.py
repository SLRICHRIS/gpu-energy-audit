"""Run the first-call, removal and fixed-tree comparisons."""
from pathlib import Path
import os,sys,subprocess
if len(sys.argv)!=2:
    raise SystemExit('Usage: python run_checks.py PATH_TO_RUN')
base=Path(__file__).resolve().parent
kit=Path(sys.argv[1]).resolve()
if not (kit/'validation/tune/validation_scores.npy').exists():
    raise SystemExit('Supply the working directory with validation/ and results/ inside it.')
for script in ['starts/check_starts.py','tests/paired_starts.py','tests/ablation.py','hybrid/hybrid.py','hybrid/diagnostics.py']:
    subprocess.run([sys.executable,'-B',str(base/script),str(kit)],check=True,cwd=base)
print('Completed first-call, removal, hybrid and uncertainty checks.')
