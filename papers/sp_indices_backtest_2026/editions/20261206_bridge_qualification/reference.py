"""Run the accepted wheel on the candidate's exact six-date fixture manifest."""
import argparse
from importlib.metadata import version
from pathlib import Path
import json
import subprocess
import sys

def run(project,fixtures,out):
    if version('stochvolmodels')!='2.21.0.dev8+stage7.1':
        raise ValueError('Run the reference with the accepted Stage 7 interpreter')
    wheel,=(project/'private/review_stage7_20261206').glob('*.whl')
    src=project/'replication/validation_candidates/20261128/stage6/estimated_6m_qualification/code/pilot.py'
    original=src.read_text(encoding='utf8')
    token='"candidate":"2.21.0.dev7"'
    if original.count(token)!=1:raise ValueError('Reference driver changed')
    out.mkdir(parents=True,exist_ok=False)
    driver=out/'pilot.py'
    driver.write_text(original.replace(token,'"candidate":"'+version('stochvolmodels')+'"'),encoding='utf8')
    local=out/'fixtures'
    args=['--paper',str(project),'--fixtures',str(local),'--wheel',str(wheel)]
    with (out/'reference.log').open('wb') as log:
        subprocess.run([sys.executable,'-IBu',str(driver),'prepare',*args],cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
        # The signed builder/version tuple belongs to its own wheel. All pricing inputs must be identical.
        def get_fixture(path):
            record=json.loads((path/'manifest.json').read_bytes())
            assert record['identity'].pop('builder_wheel')
            assert record['identity'].pop('fixture_builder')
            return record
        if get_fixture(local)!=get_fixture(fixtures):
            raise ValueError('Dated fixtures, input lineage or pricing-code digests differ')
        subprocess.run([sys.executable,'-IBu',str(driver),'price',*args,'--out',str(out/'prices'),'--mc'],
            cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('project','fixtures','out'):parser.add_argument(k,type=Path)
    a=parser.parse_args();run(a.project.resolve(),a.fixtures.resolve(),a.out.resolve())

