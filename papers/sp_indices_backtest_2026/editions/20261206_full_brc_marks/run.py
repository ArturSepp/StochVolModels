"""Run the full bridge-candidate BRC repricing and funded replay in separate candidate folders."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--project',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path);a.add_argument('--workers',type=int,default=12)
    v=a.parse_args();p,out=v.project.resolve(),v.out.resolve()
    if out.is_relative_to(p) or p.is_relative_to(out) or v.workers<1:raise ValueError('Use a separate output directory and positive worker count')
    out.mkdir(parents=True,exist_ok=True)
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
    os.environ['NUMBA_CACHE_DIR']=str(out/'cache');os.environ['MPLCONFIGDIR']=str(out/'mpl')
    sys.path[:0]=[str(Path(__file__).resolve().parent),str(p/'replication'),str(p/'editions/20261206_logsv_adi')]
    from verify_frozen import verify
    from price_brc import run,write
    from brc_units import build
    import funded_brc,coupon_check,acceptance
    before=verify(p)
    run(p,out/'pricing',v.workers)
    full=Path(mkdtemp(prefix='brc-book-',dir=out));book=full/'units';ev=out/'evidence'
    build(p,out/'pricing',book,min(v.workers,6))
    funded_brc.run(p,out/'pricing',book,full/'funding',ev)
    coupon_check.check(p,ev)
    after=verify(p)
    if before!=after:raise ValueError('Frozen inventory changed during repricing')
    write(ev/'frozen.json',after)
    acceptance.certify(p,ev)
    print('Full candidate ledgers:',full,'; signed comparison:',ev/'qualification.json',flush=True)

