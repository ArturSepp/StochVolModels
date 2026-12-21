"""Run every installed test with an independent temp, cache and report directory per worker."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

def main(project,folder,n,index):
    old=project/'editions/20261206_review_stage7/installed_suite.py'
    spec=importlib.util.spec_from_file_location('suite_inventory',old)
    inventory=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inventory)
    if index is not None:
        os.environ['PYTEST_ADDOPTS']='--basetemp="'+str(folder/f'tmp-{index}')+'"'
        return inventory.worker(folder,n,index)
    folder.mkdir(parents=True,exist_ok=False)
    def run(i):
        env=os.environ | dict(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                NUMBA_NUM_THREADS='2',MPLBACKEND='Agg',MPLCONFIGDIR=str(folder/f'mpl-{i}'),
                NUMBA_CACHE_DIR=str(folder/f'numba-{i}'))
        args=[sys.executable,'-IBu',str(Path(__file__).resolve()),str(project),str(folder),str(n),'--index',str(i)]
        with (folder/f'part-{i}.log').open('wb') as stream:
            return subprocess.run(args,cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
    with ThreadPoolExecutor(max_workers=n) as pool:
        codes=list(pool.map(run,range(n)))
    return inventory.merge(folder,n,codes)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path);parser.add_argument('folder',type=Path)
    parser.add_argument('workers',type=int);parser.add_argument('--index',type=int)
    args=parser.parse_args()
    sys.exit(main(args.project.resolve(),args.folder.resolve(),args.workers,args.index))

