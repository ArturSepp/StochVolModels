"""Materialise an isolated, hash-checked study from Git sources and two private input archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def child(root, key):
    dest = (root / key).resolve()
    if not dest.is_relative_to(root) or dest == root or ':' in key or '\\' in key or '..' in key.split('/'):
        raise ValueError(f'Invalid study path {key}')
    return dest


def checked_sources(lock):
    for key, expected in lock['sources'].items():
        path = child(ROOT, key)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Wrong or missing source {key}. Restore the matching Git checkout.')
        compile(path.read_bytes(), key, 'exec')


def install_file(src, path, expected):
    if path.exists():
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Changed file {path}. Select an unused -Work directory.')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.partial')
    if pending.is_symlink():
        raise ValueError(pending)
    with pending.open('wb') as dest:
        shutil.copyfileobj(src, dest)
    if digest(pending) != expected:
        raise ValueError(f'Incorrect content for {path}')
    pending.replace(path)


def prepare(private, work):
    lock = json.loads((HERE/'release.json').read_bytes())
    checked_sources(lock)
    print('Checked', len(lock['sources']), 'versioned source files')
    if private is None:
        return
    if work is None or work.is_relative_to(ROOT) or work.is_relative_to(private) or work.is_relative_to(Path('C:/Python')):
        raise ValueError('Provide a short, private -Work path outside the repository, input and Python folders.')
    project = (work/'study').resolve()
    if project.parent != work or len(str(project)) > 56:
        raise ValueError('Use a short, independent -Work folder to avoid Windows path limits.')
    for name, expected in lock['archives'].items():
        archive = private/name
        if not archive.is_file() or digest(archive) != expected:
            raise ValueError(f'Missing or incomplete private input {archive}. Check the OneDrive download and release.')
    seen = set()
    for name in lock['archives']:
        with zipfile.ZipFile(private/name) as z:
            inventory = json.loads(z.read('desktop_inventory.json'))
            if set(z.namelist()) != set(inventory) | {'desktop_inventory.json'} or len(z.namelist()) != len(inventory)+1:
                raise ValueError(name)
            for key, expected in inventory.items():
                path = child(project, key)
                if path in seen:
                    raise ValueError(f'Duplicate input {key}')
                seen.add(path)
                if key in lock['sources']:
                    if lock['sources'][key] != expected:
                        raise ValueError(f'Git and archive disagree on {key}')
                    continue
                with z.open(key) as stream:
                    install_file(stream, path, expected)
        print('Verified', name, 'and', len(inventory), 'members')
    # The programs being qualified come from the checkout, including those also archived in 22.
    for key, expected in lock['sources'].items():
        path = child(project, key)
        seen.add(path)
        with child(ROOT, key).open('rb') as stream:
            install_file(stream, path, expected)
    extra = [f for f in project.rglob('*') if f.is_file() and f not in seen]
    if extra:
        raise ValueError(f'Unexpected file in isolated study {extra[0]}. Choose a new -Work folder.')
    record = dict(revision=lock['revision'], archives=lock['archives'], files=len(seen),
                  sources=len(lock['sources']), manifest=digest(HERE/'release.json'), python=sys.version)
    (work/'prepared.json').write_text(json.dumps(record, indent=2), encoding='utf8')
    print(f'Verified {len(seen)} files in {project}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private', type=Path)
    parser.add_argument('--work', type=Path)
    opts = parser.parse_args()
    prepare(opts.private.resolve() if opts.private else None, opts.work.resolve() if opts.work else None)
