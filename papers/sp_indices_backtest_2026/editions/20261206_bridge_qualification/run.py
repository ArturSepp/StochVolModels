"""Re-run the bridge wheel qualification off-checkout from the paper archive."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from paired import read
from prepare_control import restore
from funded_replay import replay
from qualify import qualify
from export_evidence import export


def run(p,out,workers,reference_python):
    if out.is_relative_to(p) or p.is_relative_to(out):raise ValueError('Choose a fresh independent output directory')
    out.mkdir(parents=True,exist_ok=False)
    old=p/'editions/20261206_review_stage7'
    bridge=p/'editions/20261206_upper_bridge'
    wheel=bridge/'wheels'/read(bridge/'wheel.json')['wheel']
    sys.path.insert(0,str(p/'replication'))
    from accumulator_inputs import verify_wheel
    verify_wheel(wheel,installed=True)
    env=os.environ | dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        NUMBA_CACHE_DIR=str(out/'numba'),MPLCONFIGDIR=str(out/'mpl'))
    def call(label,script,*args):
        with (out/(label+'.log')).open('wb') as f:
            subprocess.run([sys.executable,'-IBu',str(script),*map(str,args)],cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    restore(p,out/'control')
    call('suite',HERE/'run_suite.py',p,out/'verified-suite',workers)
    for mode in ('pilot','fee','exposures'):
        call(mode,old/'run_qualification.py',mode,p,old/'control',out/'control',out,wheel)
    subprocess.run([str(reference_python),'-IBu',str(HERE/'reference.py'),str(p),str(out/'pilot/fixtures'),
                    str(out/'reference')],cwd=out,env=env,check=True)
    call('bridge',bridge/'run.py','--project',p,'--out',out/'bridge','--workers',min(workers,3))
    call('frozen',p/'editions/20261206_logsv_adi/verify_frozen.py',p,out/'frozen.json')
    replay(p,out/'control',out/'fee',out/'history')
    qualify(p,out,out/'checks/qualification.json')
    export(p,out,out/'paper-evidence')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=5)
    ap.add_argument('--reference-python',type=Path,default=Path(sys.prefix).parent/'dev8-final/Scripts/python.exe')
    a=ap.parse_args();run(a.project.resolve(),a.out.resolve(),a.workers,a.reference_python.resolve())

