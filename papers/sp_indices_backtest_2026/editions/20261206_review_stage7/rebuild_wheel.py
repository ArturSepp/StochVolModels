"""Rebuild the wheel from the paper's standalone source archive and locked Windows build tools."""
import hashlib,json,os,shutil,subprocess,sys,zipfile
from pathlib import Path
LOCK={'build':'1.6.1','setuptools':'84.2.1','wheel':'0.48.0','packaging':'26.3','pyproject-hooks':'1.3.3','colorama':'0.4.6'}
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def rebuild(private,out,packages):
    archive=private/'stage7-wheel-source.zip';wheel,=private.glob('*.whl')
    target=out/'source-rebuild';target.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            f=(target/name).resolve()
            if not f.is_relative_to(target.resolve()):raise ValueError(name)
            f.parent.mkdir(exist_ok=True,parents=True)
            f.write_bytes(z.read(name))
    env=os.environ.copy();env.update(SOURCE_DATE_EPOCH='1796515200',PYTHONPATH=str(packages))
    query='import json,sys;from importlib.metadata import version;print(json.dumps({k:version(k) for k in sys.argv[1:]}))'
    installed=json.loads(subprocess.check_output([sys.executable,'-Bs','-c',query,*LOCK],env=env))
    if installed!=LOCK:raise ValueError(dict(expected=LOCK,installed=installed))
    with (out/'wheel-build.log').open('wb') as log:
        subprocess.run([sys.executable,'-Bsu','-m','build','--wheel','--no-isolation','--outdir',out/'rebuilt-dist',target],
            env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    if sha(wheel)!=sha(out/'rebuilt-dist'/wheel.name):raise ValueError('Rebuilt wheel differs')
    for name in ('stage7-wheel-source.zip','stage7-source.bundle'):shutil.copyfile(private/name,out/name)
    (out/'dist').mkdir(exist_ok=True);shutil.copyfile(wheel,out/'dist'/wheel.name)
    print('Rebuilt',wheel.name,sha(wheel))
if __name__=='__main__':rebuild(*map(Path,sys.argv[1:]))

