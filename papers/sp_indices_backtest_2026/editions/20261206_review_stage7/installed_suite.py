"""Distribute the complete installed collection and prove every node ID has one terminal result."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve()
def worker(folder,n,i):
    import pytest
    class Partition:
        def pytest_collection_modifyitems(self,session,config,items):
            ids=[x.nodeid for x in items]
            assert len(ids)==len(set(ids))
            kept=sorted(items[i::n],key=lambda x: 'test_bitcoin_calibration_cost_comparison' in x.nodeid)
            selected={x.nodeid for x in kept}
            other=[x for x in items if x.nodeid not in selected]
            (folder/f'collection-{i}.json').write_text(json.dumps(dict(all=ids,selected=[x.nodeid for x in kept])))
            config.hook.pytest_deselected(items=other)
            items[:]=kept
    return pytest.main(['--pyargs','stochvolmodels','-p','no:cacheprovider','-vv','-ra','--durations=16',
                       '--junitxml='+str(folder/f'part-{i}.xml')],plugins=[Partition()])
def run(folder,n):
    folder=folder.resolve();folder.mkdir(exist_ok=True,parents=True)
    def invoke(i):
        env=os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='2',
             MPLBACKEND='Agg',MPLCONFIGDIR=str(folder/f'mpl-{i}'),NUMBA_CACHE_DIR=str(folder/f'numba-{i}'))
        with (folder/f'part-{i}.log').open('wb') as log:
            return subprocess.run([sys.executable,'-IBu',ROOT,folder,str(n),str(i)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    with ThreadPoolExecutor(max_workers=n) as pool:codes=list(pool.map(invoke,range(n)))
    return merge(folder,n,codes)
def merge(folder,n,codes=None):
    root=ET.Element('testsuites');used=[];expected=None;module_skips=None;results=[]
    def identity(nodeid):
        prefix,bracket,params=nodeid.partition('[')
        file,*names=prefix.split('::')
        return ('.'.join([file.removesuffix('.py').replace('/','.'),*names[:-1]]),names[-1]+bracket+params)
    for i in range(n):
        inventory=json.loads((folder/f'collection-{i}.json').read_bytes())
        if expected is None:expected=inventory['all']
        assert expected==inventory['all']
        used.extend(inventory['selected'])
        xml=ET.parse(folder/f'part-{i}.xml').getroot()
        skip={};cases=[]
        for suite in xml:
            for case in list(suite.findall('testcase')):
                sk=case.find('skipped')
                if not case.get('classname') and sk is not None and sk.get('message')=='collection skipped':
                    skip[case.get('name')]=sk.text
                    if i:
                        suite.remove(case)
                else:cases.append((case.get('classname'),case.get('name')))
            for key,el in [('tests','testcase'),('errors','testcase/error'),('failures','testcase/failure'),('skipped','testcase/skipped')]:
                suite.set(key,str(len(suite.findall(el))))
            root.append(suite)
        if module_skips is None:module_skips=skip
        assert skip==module_skips, 'native module-skip inventories differ'
        assert sorted(cases)==sorted(map(identity,inventory['selected'])), 'JUnit differs from selected cases'
        results.append(int(any(int(s.get(k)) for s in xml for k in ('failures','errors'))))
    assert len(used)==len(set(used)) and set(used)==set(expected)
    ET.ElementTree(root).write(folder/'full.xml',encoding='utf8',xml_declaration=True)
    if codes is not None:assert results==codes
    (folder/'coverage.json').write_text(json.dumps(dict(workers=n,selected=len(used),installed_collection=len(expected),collection_skips=len(module_skips),status=results)))
    return max(results)
if __name__=='__main__':
    path=Path(sys.argv[1]);n=int(sys.argv[2])
    if len(sys.argv)==4 and sys.argv[3]=='merge':sys.exit(merge(path,n))
    sys.exit(worker(path,n,int(sys.argv[3])) if len(sys.argv)==4 else run(path,n))

