"""Replay the historical independent-seed NKY skew/quanto checks with candidate PDE strikes."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def main(rep, out, wheel):
    stage3 = rep/"validation_candidates/20261127/stage3/baseline_90d_pilot"
    sys.path.extend([str(rep),str(stage3/"code")])
    from accumulator_inputs import verify_wheel
    import check_stage3_mc as mc
    from qualification_pilot import validate, sha

    result = validate(out/"runs/candidate")
    installed = verify_wheel(wheel,installed=True)
    assert installed == result["spec"]["identity"]["wheel"]
    target = out/"mc"
    target.mkdir(exist_ok=True)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for name in ("inputs","accrual_baseline","accrual_substitution","mc"):
            (work/name).mkdir()
        for entry in result["checkpoints"]:
            ticket = entry["key"]
            cp = json.loads((Path(result["work"])/ticket[:2]/(ticket+".json")).read_bytes())
            task = cp["identity"]
            day, leg = task["day"],task["leg"]
            if task["engine"] != "accrual" or day not in mc.PILOTS:
                continue
            shutil.copyfile(stage3/"inputs"/(day+".json"),work/"inputs"/(day+".json"))
            (work/("accrual_"+leg)/(day+".json")).write_text(json.dumps(dict(values=cp["payload"]["issue"])))
            for seed in mc.SEEDS:
                mc.job((work,day,"NKY",leg,seed))
                name = f"{day}_NKY_{leg}_{seed}.json"
                fresh=json.loads((work/"mc"/name).read_bytes())
                old=json.loads((stage3/"mc"/name).read_bytes())
                assert len(fresh)==len(old)==4
                for row, frozen in zip(fresh, old, strict=True):
                    assert row.keys()==frozen.keys()
                    for k in row:
                        if isinstance(row[k],float):
                            np.testing.assert_allclose(row[k],frozen[k],rtol=1e-10,atol=1e-9,err_msg=k)
                        else:
                            assert row[k]==frozen[k],(name,k)
                    assert row["strike_within_mc_allowance"] and row["pv_within_mc_allowance"]
                shutil.copyfile(work/"mc"/name,target/name)
                print(day,leg,seed,flush=True)
    files={p.name:dict(candidate=sha(p),reference=sha(stage3/"mc"/p.name)) for p in sorted(target.glob("2*.json"))}
    assert len(files)==8
    (target/"receipt.json").write_text(json.dumps(dict(wheel=installed,files=files,rows=32,
        seeds=mc.SEEDS,paths=mc.PATHS,refinements=[0,1],helper_sha256=sha(Path(mc.__file__)),
        runner_sha256=sha(Path(__file__))), indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("rep","out","wheel"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    # Isolated Python excludes the script directory. Admit only this paper helper.
    sys.path.append(str(Path(__file__).resolve().parent))
    main(a.rep.resolve(),a.out.resolve(),a.wheel.resolve())
