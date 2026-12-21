"""Create point-in-time monthly study jobs from the frozen pricing and fee books."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

def run(project,out):
    rep=project/"replication"
    sys.path.insert(0,str(rep))
    from svm_brc_inputs import NAMES,FWD_COLS,load_market,forward_curve
    e=rep/"validation_candidates/20261128/estimated_6m_replay/estimated_6m"
    b=rep/"validation_candidates/20261203/embedded_fee_2pct/estimated_6m"
    market=load_market(e/"market_cache")
    issues=pd.read_parquet(b/"brc_issues.parquet")
    lineage=pd.read_csv(e/"smile_lineage.csv").set_index("date")
    rolled=pd.read_parquet(b/"rolls.parquet").query("composition=='individual' and basis=='cash_backed'")
    rolled["date"]=rolled.date.astype(str)
    size=rolled.set_index(["series","contract"]).issued_size
    daily=pd.read_parquet(b/"daily.parquet").query("composition=='individual' and basis=='cash_backed' and series=='medium_70'")
    daily=daily.assign(date=daily.date.astype(str)).set_index("date")
    book=pd.read_parquet(e/"brc_position_values.parquet")
    book=book.set_index(["date","series","issue"])
    last=str(market.panel.index[-1].date())
    days=sorted(set(issues.day)|{last})
    manifest=json.loads((e/"fit_manifest.json").read_bytes())
    db=sqlite3.connect((e/"checkpoints/replay.sqlite3").resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    risk=np.load(next((e/"checkpoints").glob("weekly_risk*")))
    out.mkdir(exist_ok=True,parents=True)
    origin=issues.set_index(["day","label"])
    jobs=[]
    for day in days:
        snap=market.panel.loc[day]
        data=market.raw.loc[day]
        fx=json.loads(db.execute("SELECT data FROM fits WHERE key=? AND day=?",(manifest["fit_key"],day)).fetchone()[0])
        marks=json.loads(db.execute("SELECT data FROM marks WHERE key=? AND day=?",(manifest["price_key"],day)).fetchone()[0])
        rows=marks["rows"]
        live=[]
        # The last close has no issuance. The contractual grid is shared with all live vintages.
        for r in rows:
            if r["fixing"]<=day or r["touch"]=="unresolved": continue
            issue=r["issue"]; label=r["label"]
            if (issue,label) not in origin.index: continue
            q=origin.loc[issue,label]
            weight=float(size.get((label,issue),0) or 0)
            existing=(day,label,issue) in book.index
            live.append(dict(issue=issue,label=label,fixing=r["fixing"],payment=r["payment"],touch=r["touch"],
                        original=market.raw.loc[issue,list(NAMES)].tolist(),df=r["df"],
                        archive_redemption=r["redemption"],width=r["width_bp"],issued=bool(q.issued),units=weight,
                        report_unit=float(book.loc[(day,label,issue),"unit_pv"]) if existing else None))
        end=max((pd.Timestamp(s["fixing"])-pd.Timestamp(day)).days for s in live)
        times,fwds=forward_curve(snap,end)
        i=np.searchsorted(risk["days"],np.datetime64(day),side="right")-1
        assert i>=0 and str(risk["days"][i])<=day
        quotes={n:{str(t):{str(k):float((snap if t==180 and k in (80,90,100,110,120) else data).get(f"{n}_{t}_{k}",np.nan))
                    for k in (50,60,70,80,90,100,110,120,140)} for t in (90,180,360)} for n in NAMES}
        bookrow=daily.loc[day]
        jobs.append(dict(day=day,terminal=day==last,regime=lineage.at[day,"nky_input_basis"],fits=fx,
             times=times.tolist(),forwards=fwds.tolist(),quotes=quotes,rate=float(snap.rate),
             correlation=risk["correlation"][i].tolist(),fx=risk["fx_vol"][i].tolist(),quanto=risk["equity_fx"][i].tolist(),
             risk_day=str(risk["days"][i]),live=live,lines=int(bookrow.funded_lines),cash=float(bookrow.cash),
             nav=float(bookrow.nav),reconstructed=bool(bookrow.nav_reconstructed),
             return_uses_recovery=None if pd.isna(bookrow.return_uses_recovery) else bool(bookrow.return_uses_recovery)))
    db.close()
    assert len(jobs)==194 and len(issues)==772
    (out/"jobs.json").write_text(json.dumps(jobs,separators=(",",":")),encoding="utf8")
    print("Prepared",len(days)-1,"roll dates and final close")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("project",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.project,a.out)

