"""Compare the live research checkout and selected scenario artifacts with their frozen receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(rep, out):
    stages=rep/"validation_candidates/20261127"
    handoff=rep.parent/"desktop_handoff"
    archive=handoff/"baseline_20261127.zip"
    expected=archive.with_suffix(".sha256").read_text().split()[0]
    assert sha(archive)==expected
    root=handoff.parents[3]
    revised={str((rep/f).relative_to(root).as_posix()) for f in ("README.md","run_local.py")}
    changed={}
    with ZipFile(archive) as z:
        entries=json.loads(z.read("HANDOFF_MANIFEST.json"))["files"]
        for item in entries:
            name=item["path"]
            live=sha(root/name)
            if live!=item["sha256"]:
                assert name in revised and hashlib.sha256(z.read(name)).hexdigest()==item["sha256"],name
                changed[name]=dict(current=live,laptop=item["sha256"])
    assert set(changed)==revised
    stage_hashes={}
    for name, field, private in (("stage4/paired_history","files","frozen"),
                                 ("stage5/paired_exhibits","outputs","replication_inputs")):
        folder=stages/name
        m=read(folder/"manifest.json")
        for base, group in ((folder,field),(rep,private)):
            for path, digest in m[group].items():
                assert sha(base/path)==digest,path
        stage_hashes[name]=dict(manifest=sha(folder/"manifest.json"),outputs=len(m[field]),
                                frozen_inputs=len(m[private]))
    assert read(stages/"stage5/paired_exhibits/manifest.json")["stage4_manifest_sha256"]==stage_hashes["stage4/paired_history"]["manifest"]
    wheels={w.name:sha(w) for w in sorted((rep/"wheels").glob("*.whl"))}
    assert set(wheels.values())=={
        "7001dfc404fdeb720a72f6485df6953b5a047879ad7d3dd723133f19e76c3cbb",
        "ddc4a5894caed2507f43d93f05f63acb89fbcf9a1af9d9878dc712f2e5294b81",
        "310e6424710c2a2691d8240ff84f0b111a762b4a8c4bbe2069356cd0c1bf6203"}
    receipt=dict(archive_sha256=expected,original_files=len(entries),unchanged=len(entries)-len(changed),
                 updates=changed,wheels=wheels,stages=stage_hashes)
    (out/"integrity.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rep",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    check(a.rep.resolve(),a.out.resolve())
