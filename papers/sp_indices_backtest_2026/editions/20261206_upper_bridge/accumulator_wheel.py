"""Verify the installed library against the candidate wheel and its recorded hash."""
import json,sys
from pathlib import Path
from build_candidate import digest

def verify_candidate(project, edition):
    receipt=json.loads((edition/'wheel.json').read_bytes())
    wheel=edition/'wheels'/receipt['wheel']
    if digest(wheel)!=receipt['sha256']:raise ValueError('Candidate wheel mismatch')
    sys.path.insert(0,str(project/'replication'))
    from accumulator_inputs import verify_wheel
    return verify_wheel(wheel,installed=True)

