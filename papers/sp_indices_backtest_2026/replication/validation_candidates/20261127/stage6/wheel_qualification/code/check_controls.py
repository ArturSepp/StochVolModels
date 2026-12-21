"""Confirm that a wrong wheel, a changed exhibit and a stale checkpoint are detected."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory


def run(rep,out):
    sys.path.extend([str(rep),str(Path(__file__).resolve().parent)])
    from accumulator_inputs import verify_wheel
    from qualification_pilot import read, validate
    cases={}

    def expect(name, action):
        try:
            action()
        except ValueError as exc:
            cases[name]=str(exc)
        else:
            raise ValueError("Negative control failed: "+name)

    other,=(rep/"wheels").glob("*dev5-*")
    expect("wrong_installed_wheel", lambda:verify_wheel(other,installed=True))
    with TemporaryDirectory() as tmp:
        scratch=Path(tmp)
        folder=scratch/"outputs"
        cache=scratch/"cache"
        shutil.copytree(out/"runs/clean",folder)
        manifest=read(folder/"manifest.json")
        shutil.copytree(manifest["work"],cache)
        manifest["work"]=str(cache)
        (folder/"manifest.json").write_text(json.dumps(manifest))
        validate(folder)
        table=folder/"prices.csv"
        original=table.read_bytes()
        table.write_bytes(original+b"\n")
        expect("changed_price_table",lambda:validate(folder))
        table.write_bytes(original)
        ticket=manifest["checkpoints"][0]["key"]
        checkpoint=cache/ticket[:2]/(ticket+".json")
        record=read(checkpoint)
        record["payload"]["issue"]["unexpected"]={}
        checkpoint.write_text(json.dumps(record))
        expect("changed_checkpoint",lambda:validate(folder))
    (out/"negative_controls.json").write_text(json.dumps(cases,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rep",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.rep.resolve(),a.out.resolve())
