"""Rerun Stage 5 in empty staging using the pinned external role environments and the cached Bloomberg extract."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main(a):
    p=a.project.resolve();out=a.out.resolve();base=a.env_root.resolve()
    if out.is_relative_to(p) or p.is_relative_to(out):raise ValueError("Choose a fresh external output folder")
    if "onedrive" in str(base).lower():raise ValueError("Use the external pinned Python environments")
    out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMBA_CACHE_DIR=str(out/".cache"),MPLCONFIGDIR=str(out/".mpl"))
    def execute(role,script,*args,worker=False):
        py=base/role/"Scripts/python.exe"
        head=[py,"-IBSu",p/"replication/_matf_classic_worker.py",p/"replication/rosaa_snapshot",base/"figures/Lib/site-packages"] if worker else [py,"-IBu"]
        subprocess.run([*head,script,*args],env=env,check=True)
    archive=a.archive or p/"private/review_stage5_20261206/numerical_run.zip"
    pins=json.loads((HERE/"inputs.json").read_bytes())
    with archive.open("rb") as stream:assert hashlib.file_digest(stream,"sha256").hexdigest()==pins["numerical_archive"]
    with zipfile.ZipFile(archive) as z:(out/"stock_gross_return.csv").write_bytes(z.read("stock_gross_return.csv"))
    execute("figures",HERE/"covered.py",p,out)
    def fit(args):execute("fit",HERE/"matf.py",p,out,*args,worker=True)
    jobs=[["annual"],["covered"]]+[["boot","--offset",str(i),"--count","100"] for i in range(0,400,100)]
    jobs.extend([["covered","--offset",str(i),"--count","200"] for i in (0,200)])
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fit,jobs))
    execute("fit",HERE/"check_fit.py",p,out,worker=True)
    execute("frontier",HERE/"portfolios.py",p,out,worker=True)
    execute("figures",HERE/"exhibits.py",out,out/"evidence")
    # Compare independently regenerated tabular evidence, accounting for insignificant solver round-off.
    execute("figures",HERE/"compare.py",HERE/"evidence",out/"evidence")
    if a.controls:
        execute("figures",p/"replication/rebuild_matf_classic.py","--out",out/"controls","--fit-python",base/"fit/Scripts/python.exe","--frontier-python",base/"frontier/Scripts/python.exe","--plot-python",base/"figures/Scripts/python.exe")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--project",type=Path,default=HERE.parents[1]);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--env-root",type=Path,required=True);ap.add_argument("--archive",type=Path);ap.add_argument("--controls",action="store_true")
    main(ap.parse_args())

