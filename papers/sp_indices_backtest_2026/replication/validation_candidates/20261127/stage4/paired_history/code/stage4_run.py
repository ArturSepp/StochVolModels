"""Run the paired candidate from the paper checkout with the external Python 3.12 environment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.workers<1:
        p.error("workers must be positive")
    env_root=Path(r"C:\Python\StochVolModels312")
    if Path(sys.prefix).resolve()!=env_root.resolve() or sys.version_info[:2]!=(3,12):
        p.error("use C:/Python/StochVolModels312/Scripts/python.exe")
    code=Path(__file__).resolve().parent
    rep=next(p for p in code.parents if (p/"svm_results/run_manifest.json").exists())
    runtime=env_root/"paper-runtime"
    def call(wheel,script,*args):
        package=runtime/"sp_indices_dev5" if wheel=="brc" else rep/".accumulator_work/runtime"
        paths=[package,runtime/"sp_indices_pinned_deps",rep,code]
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONDONTWRITEBYTECODE="1",
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1",
                 MPLCONFIGDIR=str(Path(tempfile.gettempdir())/"sp_indices_stage3_mpl"),
                 NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/"sp_indices_stage3_numba"))
        subprocess.run([sys.executable,"-B",code/script,*map(str,args)],env=env,cwd=rep.parent,check=True)
    call("brc","stage4_books.py","fit","--workers",args.workers)
    for case in ("baseline","substitution_90d"):
        call("brc","stage4_books.py",case,"--workers",args.workers)
        call("acc","stage4_accrual.py",case,"--workers",args.workers)
        for kind in ("brc","accrual"):
            call("acc","stage4_recovery.py",case,kind,"--workers",args.workers)
        call("acc","stage4_indices.py",case)
        for kind in ("brc","accrual","indices"):
            call("brc" if kind=="brc" else "acc","stage4_resume.py",case,kind)
    call("acc","stage4_fixed_terms.py","--workers",args.workers)
    call("acc","stage4_compare.py")
    call("acc","stage4_controls.py")
    call("acc","stage4_verify_comparison.py")
    call("acc","stage4_report.py")


if __name__=="__main__":
    main()
