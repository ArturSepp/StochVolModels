"""Cache gross total-return index levels for the three physical share baskets."""
import sys,time
from pathlib import Path
import blpapi
import pandas as pd

def fetch(out):
    opts=blpapi.SessionOptions()
    opts.setServerHost("localhost")
    opts.setServerPort(8194)
    s=blpapi.Session(opts)
    if not s.start(): raise RuntimeError("Bloomberg Desktop is unavailable")
    rows=[]
    try:
        if not s.openService("//blp/refdata"): raise RuntimeError("No refdata service")
        r=s.getService("//blp/refdata").createRequest("HistoricalDataRequest")
        for name in ("SPX","SX5E","NKY"): r.append("securities",name+" Index")
        r.append("fields","TOT_RETURN_INDEX_GROSS_DVDS")
        r.set("startDate","20101025")
        r.set("endDate","20261130")
        s.sendRequest(r)
        until=time.monotonic()+120
        while time.monotonic()<until:
            ev=s.nextEvent(2000)
            for m in ev:
                if m.hasElement("securityData"):
                    data=m.getElement("securityData")
                    for item in data.getElement("fieldData").values():
                        if item.hasElement("TOT_RETURN_INDEX_GROSS_DVDS"):
                            rows.append((item.getElementAsDatetime("date"),data.getElementAsString("security").split()[0],
                                         item.getElementAsFloat("TOT_RETURN_INDEX_GROSS_DVDS")))
            if ev.eventType()==blpapi.Event.RESPONSE:break
        else:raise TimeoutError("Incomplete historical response")
    finally:s.stop()
    df=pd.DataFrame(rows,columns=["date","asset","level"]).pivot(index="date",columns="asset",values="level")
    print(df.count(),flush=True)
    assert set(df)=={"SPX","SX5E","NKY"} and df.count().min()>3600
    out.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(out)
if __name__=="__main__":fetch(Path(sys.argv[1]))

