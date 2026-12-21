"""Verify installed-suite coverage, legacy and bridge pricing, funded exposures and index replay."""
from collections import Counter
from importlib import metadata
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired import read,sha,write,compare

def suite_status(path):
    data={}
    for row in ET.parse(path).getroot().findall('.//testcase'):
        key=(row.get('classname',''),row.get('name'))
        status=next((tag for tag in ('failure','error','skipped') if row.find(tag) is not None),'passed')
        if key in data:raise ValueError('Repeated JUnit identity '+str(key))
        if status=='skipped' and row.find(status).get('message')=='collection skipped' and not key[0]:
            status='module_skip'
        data[key]=status
    return data

def qualify(p,w,target):
    stage7=p/'editions/20261206_review_stage7'
    bridge=p/'editions/20261206_upper_bridge'
    prereq=read(stage7/'qualification.json')
    assert prereq['status']=='pass' and read(bridge/'qualification.json')['status']=='pass'
    sys.path.insert(0,str(p/'replication'))
    from accumulator_inputs import verify_wheel
    wheel=read(bridge/'wheel.json')
    current=verify_wheel(bridge/'wheels'/wheel['wheel'],installed=True)
    assert current['wheel_sha256']==wheel['sha256']
    for line in (stage7/'dependencies.txt').read_text().strip().splitlines():
        name,pin=line.split('==')
        assert metadata.version(name)==pin,(name,pin,metadata.version(name))
    old=stage7/'evidence/installed-complete'
    new=w/'verified-suite'
    assert sha(old/'full.xml')==prereq['installed_suite']['junit_sha256']
    a,b=suite_status(new/'full.xml'),suite_status(old/'full.xml')
    assert all(a.get(k)==v for k,v in b.items())
    difference=sorted(set(a)-set(b))
    assert len(difference)==2 and all('test_directional_bridge' in k[0] and a[k]=='passed' for k in difference)
    counts=Counter(a.values()); coverage=read(new/'coverage.json')
    assert not counts['failure'] and not counts['error'] and not any(coverage['status'])
    assert coverage['selected']==coverage['installed_collection']==counts['passed']+counts['skipped']
    assert coverage['collection_skips']==counts['module_skip']
    # Check independently that the partition covers each collected test exactly once.
    inventories=[read(new/f'collection-{i}.json') for i in range(coverage['workers'])]
    selected=[k for x in inventories for k in x['selected']]
    assert all(x['all']==inventories[0]['all'] for x in inventories)
    assert len(selected)==len(set(selected))==coverage['selected'] and set(selected)==set(inventories[0]['all'])
    previous_ids=set(read(old/'collection-0.json')['all'])
    assert previous_ids<set(selected) and len(set(selected)-previous_ids)==2
    paired=compare(p,w/'pilot',w/'checks')
    simulation=w/'bridge'
    expected={f.name:sha(f) for f in (bridge/'evidence').glob('*') if f.is_file()}
    actual={f.name:sha(f) for f in simulation.glob('*') if f.is_file()}
    assert expected==actual,'The three-date bridge evidence differs'
    directional=read(simulation/'acceptance.json')
    assert directional['status']=='pass' and not directional['failed']
    exposures=[]
    for file in sorted((stage7/'evidence/exposures').glob('exposures-*.json')):
        original=read(file); trial=read(w/'exposures'/file.name)
        assert trial==original and trial['parallel_bump']['passed']
        assert abs(trial['brc_issue_pv_per_face']-.98)<1e-10
        exposures.append(file.stem.removeprefix('exposures-'))
    assert len(exposures)==3
    independent=read(w/'fee/independent.json')
    assert independent==read(stage7/'evidence/fee/independent.json') and len(independent)==6 and all(x['passed'] for x in independent)
    main=read(w/'history/funded.json')
    frozen=read(w/'frozen.json')
    series=read(bridge/'verification.json')['series']
    assert main['status']=='pass' and series==frozen['series']==main['main_case']
    assert main['flags']==frozen['flags'] and frozen['files_verified']==3362
    result=dict(status='pass',wheel=current,main_case=series,installed_suite=dict(passed=counts['passed'],
        skipped=counts['skipped'],module_skips=counts['module_skip'],failed=counts['failure'],errors=counts['error'],
        collected=coverage['selected'],matched_prior_cases=len(previous_ids),new_passing_tests=sorted(set(selected)-previous_ids),
        junit_sha256=sha(new/'full.xml'),control_junit_sha256=sha(old/'full.xml')),
        pilot=paired,directional=dict(contracts=directional['contracts'],checks=directional['checks'],
            markets=9,all_output_files_identical=len(expected),pairs_per_market=directional['pairs_per_market']),
        fee_marks=main['prices'],independent_fee_marks=len(independent),brc_exposure_dates=exposures,
        funded=main,frozen=frozen)
    target.parent.mkdir(parents=True,exist_ok=True)
    write(target,result)
    return result
if __name__=='__main__':qualify(*map(Path,sys.argv[1:]))

