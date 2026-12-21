"""Run an isolated CPU reproduction without reading any saved predictions."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import tempfile
from zipfile import ZipFile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_inputs():
    expected = {}
    for item in (ROOT / "requirements.txt").read_text().splitlines():
        if item.strip():
            name, pin = item.strip().split("==")
            expected[name] = pin
    try:
        actual = {name:md.version(name) for name in expected}
    except md.PackageNotFoundError as e:
        raise SystemExit(f"{e}. Install requirements.txt first.") from e
    if actual != expected:
        raise SystemExit("Install the pinned packages first with python -m pip install -r requirements.txt\n"
                         + str({k:(actual[k],v) for k,v in expected.items() if actual[k]!=v}))
    hashes = {}
    for line in (ROOT / 'data' / 'SHA256SUMS').read_text().splitlines():
        checksum, name = line.split()
        if sha(ROOT / 'data' / name) != checksum:
            raise ValueError(f"Input checksum mismatch for {name}")
        hashes[name] = checksum
    if set(hashes) != {'raw.zip', 'husom.zip', 'cache_raw.zip'}:
        raise ValueError("Three input archives required.")
    return actual, hashes

def setup(work, hashes):
    for p in sorted((ROOT/'analysis').rglob('*.py')):
        dest = work / p.relative_to(ROOT/'analysis')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    for name in hashes:
        with ZipFile(ROOT/'data'/name) as z:
            for info in z.infolist():
                parts = Path(info.filename).parts
                if len(parts)!=2 or parts[0]!=Path(name).stem or '..' in parts:
                    raise ValueError(f"Unexpected archive member {info.filename}")
                dest=work/'source'/info.filename
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_bytes(z.read(info))
    shutil.copyfile(ROOT/'data'/'README.md',work/'source'/'README.md')
    shutil.copyfile(ROOT/'requirements.txt',work/'requirements.txt')
    shutil.copyfile(ROOT/'graphs'/'render.py',work/'render.py')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['quick','full'], default='quick')
    parser.add_argument('--out', type=Path, help='New output directory. Default is a fresh folder under runs/.')
    args = parser.parse_args()
    versions, hashes = check_inputs()
    if args.out:
        work = args.out.resolve()
        if work.exists():
            raise SystemExit(f"Output already exists. Pick a new folder to preserve {work}")
        work.mkdir(parents=True)
    else:
        runs = ROOT/'runs'
        runs.mkdir(exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=args.mode+'-',dir=runs))
    start = time.monotonic()
    env = dict(os.environ,PYTHONHASHSEED='2026',PYTHONDONTWRITEBYTECODE='1',
               MPLBACKEND='Agg',PYTHONUNBUFFERED='1',PYTHONUTF8='1')
    env.pop('PYTHONOPTIMIZE', None)
    for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[var] = '1'
    env.setdefault('TREE_WORKERS',str(min(4,os.cpu_count() or 1)))
    log = work/'run.log'
    print(f"Working directory  {work}",flush=True)
    record = dict(mode=args.mode, seed=2026,started_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(), packages=versions, workers=env['TREE_WORKERS'],
                  inputs=hashes, stages=[], status='running')
    def save(status):
        record.update(status=status,seconds=round(time.monotonic()-start,2))
        (work/'run.json').write_text(json.dumps(record, indent=2)+'\n')
    def run(*args):
        t0=time.monotonic()
        print(f"Starting  {args[0]}", flush=True)
        with log.open('a',encoding='utf-8') as out:
            proc = subprocess.Popen([sys.executable,'-B','-u',*map(str,args)],cwd=work,env=env,
                                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
            for line in proc.stdout:
                out.write(line)
                out.flush()
                if args[0]!='reproduce.py' or line.startswith(('Running ', 'Matched ', 'completed fold','Completed ','Analysis complete')):
                    print(line.rstrip(),flush=True)
            if proc.wait():
                print(log.read_text(encoding='utf-8')[-2200:],file=sys.stderr)
                raise RuntimeError(f"{args[0]} failed. See {log}")
        record['stages'].append(dict(script=args[0],seconds=round(time.monotonic()-t0,2)))
        save('running')
    save('running')
    try:
        setup(work,hashes)
        record['code'] = {p.relative_to(work).as_posix():sha(p) for p in sorted(work.rglob('*.py'))}
        run('quick.py')
        if args.mode=='full':
            run('reproduce.py')
            run('tables.py')
            with (work / "tables/verification.csv").open(encoding="utf-8", newline="") as fp:
                checks = list(csv.DictReader(fp))
            counts = Counter(r["table"] for r in checks)
            keys = {(r["table"], r["row"], r["metric"]) for r in checks}
            expected = {"I":12, "II":20, "III":18, "IV":24, "V":38, "VI":81, "VII":15}
            if (counts != expected or len(keys) != 208
                    or any(r["passed"] != "True" for r in checks)):
                raise RuntimeError("Expected 208 distinct passing entries in tables/verification.csv")
            record["table_checks"] = dict(counts)
            record["numerical_checks_passed"] = len(keys)
            run('render.py','--analysis',work,'--out',work/'graphs')
            for ext in ('svg','pdf','png'):
                if len(list((work/'graphs').glob('*.'+ext)))!=6:
                    raise RuntimeError(f"Missing {ext} chart")
        save('passed')
        print("PASS  "+args.mode+" run. See "+str(work/'run.json'))
    except BaseException:
        save('failed')
        raise

if __name__=='__main__':
    main()
