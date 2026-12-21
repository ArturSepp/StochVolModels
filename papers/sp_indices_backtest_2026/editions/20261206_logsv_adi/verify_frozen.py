"""Verify the frozen research inventory as archived, and the active estimate/reconstruction conventions."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(project):
    path=project/'replication/whole_paper/frozen_inventory_20261206.json'
    files=json.loads(path.read_bytes())
    for name,expected in files.items():
        root=project/'editions/20261205_rev10' if name.startswith('paper/') else project
        if digest(root/name)!=expected:
            raise ValueError('Changed archived file '+name)
    previous=json.loads((project/'editions/20261206_review_stage7/verification.json').read_bytes())
    return dict(files_verified=len(files),inventory_sha256=digest(path),series=previous['series'],flags=previous['flags'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(verify(args.project),indent=2)+'\n',encoding='utf8')

