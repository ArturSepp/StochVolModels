"""Build the bridge-only candidate from the hash-verified Stage 7 library source."""
import argparse, hashlib, json, os, shutil, subprocess, sys, zipfile
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = '2.21.0.dev9+bridge.1'
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def build(project, out):
    archive = project/'private/review_stage7_20261206/stage7-wheel-source.zip'
    pred = project/'editions/20261206_review_stage7'
    assert digest(archive)==json.loads((pred/'private_files.json').read_bytes())[archive.name]
    for line in (pred/'build-dependencies.txt').read_text().strip().splitlines():
        dist, pin=line.split('==')
        assert version(dist)==pin
    out.mkdir(parents=True,exist_ok=False)
    source=out/'source'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target=(source/name).resolve()
            if not target.is_relative_to(source.resolve()):raise ValueError(name)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(name))
    for name in ('pyproject.toml','src/stochvolmodels/__init__.py','CITATION.cff','README.md'):
        path=source/name
        if path.is_file():
            before=path.read_bytes()
            path.write_bytes(before.replace(b'2.21.0.dev8+stage7.1',VERSION.encode()))
    shutil.copyfile(HERE/'_barrier_monitoring.py', source/'src/stochvolmodels/pricers/_barrier_monitoring.py')
    shutil.copyfile(HERE/'test_directional_bridge.py', source/'src/stochvolmodels/tests/test_directional_bridge.py')
    with (out/'build.log').open('wb') as stream:
        subprocess.run([sys.executable,'-Im','build','--wheel','--no-isolation','--outdir',str(out/'dist'),str(source)],
            env=os.environ|{'SOURCE_DATE_EPOCH':'1796515200'},stdout=stream,stderr=subprocess.STDOUT,check=True)
    wheel,=(out/'dist').glob('*.whl')
    assert VERSION in wheel.name
    old,=(archive.parent).glob('*.whl')
    with zipfile.ZipFile(old) as a,zipfile.ZipFile(wheel) as b:
        aa={i for i in a.namelist() if i.startswith('stochvolmodels/')}
        bb={i for i in b.namelist() if i.startswith('stochvolmodels/')}
        assert aa<=bb and bb-aa=={'stochvolmodels/tests/test_directional_bridge.py'}
        changed=sorted(i for i in aa if a.read(i)!=b.read(i))
        assert 'stochvolmodels/pricers/_barrier_monitoring.py' in changed
        assert set(changed)<= {'stochvolmodels/__init__.py','stochvolmodels/pricers/_barrier_monitoring.py'}
    (out/'wheel.json').write_text(json.dumps(dict(wheel=wheel.name,sha256=digest(wheel),
        prior=old.name,prior_sha256=digest(old),source_archive_sha256=digest(archive),
        changed_existing_modules=changed,added_files=sorted(bb-aa)),indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('project',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args();build(args.project.resolve(),args.output.resolve())

