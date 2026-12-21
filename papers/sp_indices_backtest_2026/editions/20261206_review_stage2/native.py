"""Identify historical Osaka contracts and sample synchronized quotes through the closing auction."""
import argparse
from datetime import datetime,timedelta
import importlib.util
import json
from pathlib import Path
import blpapi

def rows(path):
    for msg in json.loads(path.read_bytes())["responses"]:
        sec=msg.get("securityData",[])
        yield from sec if isinstance(sec,list) else [sec]

def run(project,out):
    hist=project/"replication/validation_candidates/20261127/stage1/desktop_20261127T141613244845Z"
    spec=importlib.util.spec_from_file_location("prior",hist/"probe_dated_nky_forwards_atm.py")
    prior=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    session=blpapi.Session()
    try:
        if not session.start() or not session.openService("//blp/refdata"):
            raise ConnectionError("Desktop unavailable")
        def save(name,body):
            (out/(name+".json")).write_text(json.dumps(body,default=str),encoding="utf-8")
        for chain in sorted(out.glob("*_OPT_CHAIN.json")):
            day=chain.name[:10]
            ids=[v["Security Description"] for s in rows(chain) for v in s.get("fieldData",{}).get("OPT_CHAIN",[])]
            # All launch IDs, plus a bounded sample of other dates whose regular SQ calendar is
            # absent from the local exchange archive. Verify the returned exchange on every row.
            if day<"2021":
                selected=ids if day=="2010-10-29" else ids[::24]
                for i in range(0,len(selected),100):
                    if (out/(day+"_historical_ids"+str(i)+".json")).exists():
                        continue
                    result=prior.request(session,"//blp/refdata","ReferenceDataRequest",
                            ["SECURITY_DES","OPT_EXPIRE_DT","EXCH_CODE","CRNCY","OPT_UNDL_TICKER"],
                            {},securities=selected[i:i+100])
                    save(day+"_historical_ids"+str(i),result)
            options={}
            for file in out.glob(day+"_spec*.json"):
                for s in rows(file):
                    f=s.get("fieldData",{})
                    if f.get("EXCH_CODE")=="OSE" and f.get("OPT_UNDL_TICKER")=="NKY":
                        options[s["security"]]=f
            dated={s["security"] for f in out.glob(day+"_quotes*.json") for s in rows(f)
                   if any("PX_SETTLE" in v for v in s.get("fieldData",[]))}
            spot=next(v["PX_LAST"] for s in rows(out/(day+"_fixed.json")) for v in s["fieldData"])
            known=sorted({f["OPT_EXPIRE_DT"] for ticker,f in options.items() if ticker in dated})
            if day<"2021":
                verified={s.get("fieldData",{}).get("OPT_EXPIRE_DT") for file in out.glob(day+"_historical_ids*.json")
                          for s in rows(file) if s.get("fieldData",{}).get("EXCH_CODE")=="OSE"}
                if day!="2010-10-29":
                    known=[k for k in known if k in verified]
                # Launch contract histories and the dated membership response disagree.
                # Check the traded-month candidates without treating the bracket as verified.
            horizon=(datetime.fromisoformat(day)+timedelta(days=180)).date().isoformat()
            before=[x for x in known if x<=horizon]
            after=[x for x in known if x>horizon]
            if not (before and after):
                continue
            # The legacy half-hour window spans the pre-J-GATE close as well.
            close=day+("T06:15:00" if day<"2021" else "T06:45:00")
            end=datetime.fromisoformat(close)
            for exp in (max(before),min(after)):
                names=[n for n,f in options.items() if f["OPT_EXPIRE_DT"]==exp and n in dated]
                k=min({options[n]["OPT_STRIKE_PX"] for n in names},key=lambda x:abs(x-spot))
                for n in sorted(n for n in names if options[n]["OPT_STRIKE_PX"]==k):
                    target=day+"_tick_"+exp+"_"+options[n]["OPT_PUT_CALL"]
                    if (out/(target+".json")).exists():
                        continue
                    req=session.getService("//blp/refdata").createRequest("IntradayTickRequest")
                    req.set("security",n)
                    req.set("startDateTime",end-timedelta(minutes=30))
                    req.set("endDateTime",end+timedelta(seconds=1))
                    for typ in ("BID","ASK","TRADE"): req.append("eventTypes",typ)
                    q=blpapi.EventQueue()
                    session.sendRequest(req,eventQueue=q)
                    data=[]
                    while True:
                        ev=q.nextEvent(20000)
                        if ev.eventType()==blpapi.Event.TIMEOUT: raise TimeoutError(n)
                        data.extend(m.toPy() for m in ev)
                        if ev.eventType() in (blpapi.Event.RESPONSE,blpapi.Event.REQUEST_STATUS): break
                    save(target,dict(security=n,request=str(req),responses=data))
            print(day,known,flush=True)
    finally:
        session.stop()

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    run(args.project,args.out)

