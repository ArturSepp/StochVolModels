"""Read-only, bounded Desktop survey. Retain exact responses in local research storage."""
import argparse
import csv
from datetime import date, datetime, timezone
import importlib.util
import json
from pathlib import Path

import blpapi

DATES = ("2010-10-29", "2014-04-10", "2014-04-11", "2020-03-24",
         "2026-09-15", "2026-09-16", "2026-09-17", "2026-09-18",
         "2026-09-28", "2026-09-29", "2026-09-30", "2026-10-01",
         "2026-10-02", "2026-10-30")
# Regular SQ dates are discovery candidates. Confirm historical listing and maturity independently.
MONTHS = {"2010-10": ("2011-03-11","2011-04-08","2011-05-13","2011-06-10"),
          "2014-04": ("2014-09-12","2014-10-10","2014-11-14","2014-12-12"),
          "2020-03": ("2020-09-11","2020-10-09","2020-12-11"),
          "2026-09": ("2027-03-12","2027-04-09"),
          "2026-10": ("2027-03-12","2027-04-09","2027-05-14")}
NODES = (80,90,100,110,120)

def collect(project, out):
    home = project / "replication/validation_candidates/20261127/stage1/desktop_20261127T141613244845Z"
    spec = importlib.util.spec_from_file_location("prior", home/"probe_dated_nky_forwards_atm.py")
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    fixed = json.loads((home/"request_receipt.json").read_bytes())["fields"]
    with (project/"replication/.market_cache/market.csv").open() as f:
        spots = {r["date"]:float(r["NKY"]) for r in csv.DictReader(f) if r["date"] in DATES}
    out.mkdir(parents=True,exist_ok=False)
    session = blpapi.Session()
    try:
        if not session.start() or not session.openService("//blp/refdata"):
            raise ConnectionError("Local Desktop reference service unavailable")
        def save(label, kind, fields, day=None, names=("NKY Index",), overrides=None):
            payload = prior.request(session,"//blp/refdata",kind,fields,overrides or {},day,names)
            (out/(label+".json")).write_text(json.dumps(payload,default=str),encoding="utf-8")
        for day in DATES:
            prefix = day+"_"
            historical = "HistoricalDataRequest"
            reference = "ReferenceDataRequest"
            save(prefix+"fixed",historical,fixed+["PX_LAST"],day)
            save(prefix+"surface",reference,["EOD_IMPLIED_VOLATILITY_SURFACE","END_OF_DAY_IMPLIED_FORWARD_PRICE"],
                 overrides={"REFERENCE_DATE":day.replace("-",""),"IVOL_SURFACE_SOURCE":"BVOL"})
            save(prefix+"forward",historical,["IVOL_MONEYNESS","IVOL_IMPLIED_FORWARD"],day,
                 overrides={"IVOL_MATURITY":"MATURITY_6THM","IVOL_MONEYNESS_LEVEL":"MONEY_LVL_100_0"})
            months = MONTHS[day[:7]]
            futures = []
            options = []
            for month in months:
                exp = date.fromisoformat(month)
                fut_month = "FGHJKMNQUVXZ"[exp.month-1]+exp.strftime("%y")
                futures.extend([root+fut_month+" Index" for root in ("NK","NO")])
                # Round strikes and neighbours are a bounded search, not a complete exchange chain.
                step = 250 if spots[day]<40000 else 1000
                strikes = {round(spots[day]*k/100/step)*step+offset*step
                           for k in NODES for offset in (-1,0,1)}
                options.extend(f"NKY {exp:%m/%d/%y} {cp}{strike} Index"
                               for strike in sorted(strikes) for cp in "CP")
            save(prefix+"futmeta",reference,["SECURITY_NAME","EXCH_CODE","CRNCY","FUTURES_VALUATION_DATE"],names=futures)
            save(prefix+"futures",historical,["PX_OFFICIAL_CLOSE","PX_SETTLE","PX_LAST","VOLUME"],day,futures)
            for i in range(0,len(options),80):
                names=options[i:i+80]
                save(prefix+f"spec{i}",reference,["OPT_EXPIRE_DT","OPT_STRIKE_PX","OPT_PUT_CALL",
                     "OPT_UNDL_TICKER","EXCH_CODE","CRNCY","OPT_EXER_TYP"],names=names)
                save(prefix+f"quotes{i}",historical,["PX_BID","PX_ASK","PX_OFFICIAL_CLOSE",
                     "PX_LAST","PX_SETTLE","VOLUME"],day,names)
            print(day,"completed",flush=True)
    finally:
        session.stop()

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    collect(args.project,args.out)

