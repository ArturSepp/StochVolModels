"""Collect the compact qualification evidence; the frozen histories stay in their dated locations."""
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired import read,sha,write

def export(p,w,ev):
    bridge=p/'editions/20261206_upper_bridge'
    stage7=p/'editions/20261206_review_stage7'
    ev.mkdir(parents=True,exist_ok=True)
    def copy(src,name):
        destination=ev/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,destination)
    for path,name in [('verified-suite/full.xml','installed/full.xml'),('verified-suite/coverage.json','installed/coverage.json'),
            ('checks/qualification.json','qualification.json'),('checks/paired_counts.csv','paired_counts.csv'),
            ('checks/paired.json','paired.json'),('history/funded.json','funded.json'),('history/histories.csv','histories.csv'),
            ('bridge/acceptance.json','bridge.json'),('frozen.json','frozen.json'),('fee/independent.json','fee_marks.json')]:
        copy(w/path,name)
    for f in (w/'verified-suite').glob('collection-*.json'):copy(f,'installed/'+f.name)
    for name in ('prices.csv','history_flags.csv','independent_mc.csv','group_hashes.json','manifest.json'):
        copy(w/'pilot/fresh'/name,'pricing/'+name)
        copy(w/'reference/prices'/name,'reference/'+name)
    copy(w/'pilot/fixtures/manifest.json','fixtures/manifest.json')
    copy(w/'reference/fixtures/manifest.json','reference/fixtures/manifest.json')
    for f in (w/'pilot').glob('restart-*.json'):copy(f,'pricing/'+f.name)
    for f in (w/'exposures').glob('exposures-*.json'):copy(f,'exposures/'+f.name)
    inputs=[bridge/'wheel.json',bridge/'wheels'/read(bridge/'wheel.json')['wheel'],bridge/'verification.json',
        bridge/'qualification.json',bridge/'manifest.json',bridge/'evidence/acceptance.json',stage7/'qualification.json',
        stage7/'run_qualification.py',stage7/'installed_suite.py',stage7/'private_files.json',
        stage7/'dependencies.txt',stage7/'evidence/installed-complete/full.xml',stage7/'evidence/installed-complete/coverage.json',
        p/'private/review_stage7_20261206/fee_control.zip',p/'replication/whole_paper/frozen_inventory_20261206.json',
        p/'replication/validation_candidates/20261203/embedded_fee_2pct/manifest.json',
        p/'replication/validation_candidates/20261203/embedded_fee_2pct/estimated_6m/daily.parquet',
        p/'replication/validation_candidates/20261203/embedded_fee_2pct/code/replay_fee.py',
        p/'replication/validation_candidates/20261127/stage5/paired_exhibits/code/cash_books.py']
    write(ev/'inputs.json',{'inputs':{f.relative_to(p).as_posix():sha(f) for f in inputs}})
if __name__=='__main__':export(*map(Path,sys.argv[1:]))

