"""Verify the evidence used by the typesetter, allowing JUnit timings to vary on a repeat."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

def read(p):return json.loads(p.read_bytes())

def statuses(path):
    results={}
    for c in ET.parse(path).getroot().findall('.//testcase'):
        ident=(c.get('classname',''),c.get('name'))
        if ident in results:raise ValueError('Duplicate JUnit test '+str(ident))
        results[ident]=next((tag for tag in ('skipped','error','failure') if c.find(tag) is not None),'passed')
    return results

def check(evidence,canonical,sha):
    receipt=read(evidence/'qualification.json')
    if receipt['status']!='pass' or sha(evidence/'installed/full.xml')!=receipt['installed_suite']['junit_sha256']:
        raise ValueError('The qualification receipt or JUnit digest differs')
    for filename,digest in receipt['pilot']['candidate_outputs'].items():
        if sha(evidence/'pricing'/filename)!=digest:raise ValueError('Pricing output mismatch '+filename)
    for filename,digest in receipt['pilot']['fresh_reference_outputs'].items():
        if sha(evidence/'reference'/filename)!=digest:raise ValueError('Reference output mismatch '+filename)
    for prefix,label in (('','candidate'),('reference/','reference')):
        if sha(evidence/(prefix+'fixtures/manifest.json'))!=receipt['pilot'][label+'_fixture_sha256']:
            raise ValueError('Fixture manifest mismatch for '+label)
    expected=read(canonical/'qualification.json')
    for row in (expected,receipt):
        row['installed_suite'].pop('junit_sha256')
    if receipt!=expected or statuses(evidence/'installed/full.xml')!=statuses(canonical/'installed/full.xml'):
        raise ValueError('Qualification outcomes differ from the reviewed evidence')
    for name in ('inputs.json','histories.csv','paired_counts.csv','bridge.json','funded.json','fee_marks.json','frozen.json'):
        if sha(evidence/name)!=sha(canonical/name):raise ValueError('Evidence differs at '+name)

