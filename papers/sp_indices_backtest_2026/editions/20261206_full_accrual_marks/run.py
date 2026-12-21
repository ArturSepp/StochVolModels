"""Reprice the entire main-case live accrual book and rebuild its funded indices."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args()
    p,out=args.project.resolve(),args.out.resolve()
    if out.is_relative_to(p) or p.is_relative_to(out) or args.workers<1:
        raise ValueError('Choose a separate output directory and at least one worker')
    out.mkdir(parents=True,exist_ok=True)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['NUMBA_CACHE_DIR']=str(out/'numba')
    os.environ['MPLCONFIGDIR']=str(out/'mpl')
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from price_marks import run,write,read
    from mark_comparison import compare_marks
    from funded_history import replay
    from qualification import certify
    sys.path.insert(0,str(p/'editions/20261206_logsv_adi'))
    from verify_frozen import verify
    before=verify(p)
    run(p,out/'pricing',args.workers)
    evidence=out/'evidence'
    compare_marks(p,out/'pricing',evidence)
    # The expensive operation is checkpointed. Build books in a new directory on each replay.
    book=Path(mkdtemp(dir=out,prefix='funded-'))/'book'
    replay(p,out/'pricing',evidence,book)
    print('Full replay ledgers:',book)
    after=verify(p)
    if before!=after:raise ValueError('Frozen inventory changed during the replay')
    write(evidence/'frozen.json',after)
    q=certify(p,evidence)
    print('Completed',q['daily']['rows'],'funded observations. Qualification:',evidence/'qualification.json')

