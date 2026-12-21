"""Run each Stage 7 check using the installed candidate, off the source checkout."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from importlib.metadata import version
HERE=Path(__file__).resolve().parent
DAYS=('2010-10-29','2020-03-31','2026-10-30')

def run(mode,p,active,control,out,wheel):
    from importlib.util import find_spec
    assert Path(find_spec('stochvolmodels').origin).resolve().is_relative_to(Path(sys.prefix))
    assert version('stochvolmodels')==wheel.name.split('-')[1]
    work=out/mode;work.mkdir(exist_ok=True,parents=True)
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='2',MPLBACKEND='Agg',
        MPLCONFIGDIR=str(work/'mpl'),NUMBA_CACHE_DIR=str(work/'numba'))
    def call(label,*args,allow_paper=False):
        cmd=[sys.executable,'-Bsu' if allow_paper else '-IBu',*map(str,args)]
        with (work/(label+'.log')).open('wb') as log:
            subprocess.run(cmd,env=env,cwd=work,stdout=log,stderr=subprocess.STDOUT,check=True)
    if mode=='suite':
        call('full','-m','pytest','--pyargs','stochvolmodels','-p','no:cacheprovider','-vv','-ra','--durations=16','--junitxml=full.xml')
    elif mode=='pilot':
        driver=p/'replication/validation_candidates/20261128/stage6/estimated_6m_qualification/code/pilot.py'
        text=driver.read_text(encoding='utf8')
        needle='"candidate":"2.21.0.dev7"'
        assert text.count(needle)==1
        target=work/'pilot.py';target.write_text(text.replace(needle,'"candidate":"'+version('stochvolmodels')+'"'),encoding='utf8')
        base=['--paper',p,'--fixtures',work/'fixtures','--wheel',wheel]
        call('prepare',target,'prepare',*base)
        call('fresh',target,'price',*base,'--out',work/'fresh','--mc')
        call('partial',target,'price',*base,'--out',work/'restart','--date','2010-10-29','--date','2014-04-11')
        shutil.copyfile(work/'restart/manifest.json',work/'restart-1.json')
        for label in (2,3):
            call('resume'+str(label),target,'price',*base,'--out',work/'restart')
            shutil.copyfile(work/'restart/manifest.json',work/('restart-'+str(label)+'.json'))
    elif mode=='fee':
        call('prepare',HERE/'adapter.py',active,control,work,wheel)
        published=HERE/'driver/price_fee.py'
        if published.exists() and published.read_bytes()!=(work/'price_fee.py').read_bytes():
            raise ValueError('Public fee driver differs from the reviewed version')
        env['PYTHONPATH']=str(p/'replication')
        for step in ('quotes','endpoints'):
            call(step,work/'price_fee.py',step,p/'replication',work,'--workers','6',allow_paper=True)
        call('independent',HERE/'independent_fee.py',p,work,allow_paper=True)
    elif mode=='forward':
        call('forward',HERE/'forward_parity.py',active,p,work/'forward.json')
    else:
        for day in DAYS:call(day,HERE/'dated_checks.py',p,work,mode,day)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('suite','pilot','fee','forward','calibration','exposures'))
    for name in ('project','active','control','out','wheel'):ap.add_argument(name,type=Path)
    a=ap.parse_args();run(a.mode,a.project,a.active,a.control,a.out,a.wheel)

