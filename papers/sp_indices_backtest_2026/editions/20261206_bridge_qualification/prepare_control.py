"""Restore the sealed Stage 7 fee control to a private run directory."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def restore(project, target):
    stage=project/'editions/20261206_review_stage7'
    archive=project/'private/review_stage7_20261206/fee_control.zip'
    expected=json.loads((stage/'private_files.json').read_bytes())[archive.name]
    if digest(archive)!=expected:
        raise ValueError('Fee control archive hash differs')
    target.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as inputs:
        for item in inputs.infolist():
            path=(target/item.filename).resolve()
            if not path.is_relative_to(target.resolve()) or item.is_dir():
                raise ValueError(item.filename)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(inputs.read(item))
    return expected


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path);parser.add_argument('target',type=Path)
    args=parser.parse_args()
    print(restore(args.project,args.target))

