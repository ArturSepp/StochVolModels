"""Inspect declared chain-date overrides and try dated lists, retaining native responses."""
import argparse
import importlib.util
import json
from pathlib import Path
import blpapi

def run(project,out):
    script=project/"replication/validation_candidates/20261127/stage1/desktop_20261127T141613244845Z/probe_dated_nky_forwards_atm.py"
    spec=importlib.util.spec_from_file_location("bbg_prior",script)
    prior=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    dates=sorted(f.name[:10] for f in out.glob("*_fixed.json"))
    session=blpapi.Session()
    try:
        if not session.start() or not all(session.openService(v) for v in ("//blp/refdata","//blp/apiflds")):
            raise ConnectionError("Desktop session failed")
        def save(name,obj):
            (out/(name+".json")).write_text(json.dumps(obj,default=str),encoding="utf-8")
        fields=["OPT_CHAIN","CHAIN_TICKERS","CHAIN_DATE","SINGLE_DATE_OVERRIDE",
                "IMPLIED_VOLATILITY_SURFACE_EOD","END_OF_DAY_IMPLIED_FORWARD_PRICE"]
        metadata=prior.request(session,"//blp/apiflds","FieldInfoRequest",fields,{})
        save("chain_dictionary",metadata)
        info={item["fieldInfo"]["mnemonic"]:item for m in metadata["responses"] for item in m["fieldData"] if "fieldInfo" in item}
        ov={v["id"]:v["fieldInfo"]["mnemonic"] for v in info.values()}
        for day in dates:
            for name in ("OPT_CHAIN","CHAIN_TICKERS"):
                options=info.get(name,{}).get("fieldInfo",{}).get("overrides",[])
                key=next((ov[k] for k in options if ov.get(k) in ("CHAIN_DATE","SINGLE_DATE_OVERRIDE")),None)
                if key:
                    save(day+"_"+name,prior.request(session,"//blp/refdata","ReferenceDataRequest",
                         [name],{key:day.replace("-","")}))
            save(day+"_bval",prior.request(session,"//blp/refdata","ReferenceDataRequest",
                 fields[-2:],{"REFERENCE_DATE":day.replace("-","")}))
    finally:
        session.stop()

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.project,args.out)

