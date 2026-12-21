"""Rebuild missing unit marks from each candidate's post-close holdings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from audit_stress_marks import brc_values, repaired_fit
from accumulator_inputs import marginal_model
from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState
from stochvolmodels.pricers.accumulator import AccumulatorPdeConfig, value_accumulator
from svm_brc_risk import cached_risk
from stage4_accrual import inputs
from stage4_books import ROOT, BASE, ALT, REP, NAMES, file_hash, read, ro, verify_runtime, write


def frame(root, name):
    return pd.read_parquet(root / (name + ".parquet"))


def recovery_inputs(root, product):
    if product == "brc":
        pos = frame(root, "brc_positions")
        gaps = pos.loc[(pos.day < pos.payment) & pos.report_value.isna(), ["day","label","issue","status"]]
        gaps = gaps.rename(columns={"day":"date","label":"product"})
    else:
        pos = frame(root, "accrual_allocations").query("issued_notional > 0")
        funded = pos[["trade_id","maturity"]].drop_duplicates()
        marks = frame(root, "accrual_marks").merge(funded,on="trade_id",validate="m:1")
        gaps = marks.loc[marks.value.isna() & (marks.date < marks.maturity), ["trade_id","date","status"]].copy()
        gaps["date"] = gaps.date.dt.strftime("%Y-%m-%d")
        gaps["product"] = gaps.trade_id.str.split("_").str[-1]
        gaps = gaps.rename(columns={"trade_id":"issue"})
    arch = pd.read_csv(REP/"recovered_history/recovery_marks.csv",float_precision="round_trip")
    keys = ["date","product","issue"]
    g = gaps.merge(arch.drop(columns="status"),how="left",on=keys,validate="1:1")
    allowed = pd.Series(True,index=g.index)
    if root == ALT:
        same_day = pd.read_csv(ALT/"smile_lineage.csv").set_index("date").same_effective_inputs
        allowed = g.date.map(same_day)
        if product == "accrual":
            # Calendars, closes, notional and native state evolution are fixed.
            # An identical strike on the same issue/asset/direction gives identical terms.
            q = frame(root,"accrual_issues").set_index("trade_id")
            b = frame(BASE,"accrual_issues").set_index("trade_id")
            cols = ["strike_ratio","notional","spot","barrier","maturity","scheduled_fixings","issued"]
            identical = q[cols].eq(b[cols]).all(axis=1) & q.issued & b.issued
            allowed = (allowed | ~g.issue.str.contains("_NKY_")) & g.issue.map(identical)
    tolerance = g.width_bp.between(0,1) if product=="brc" else g.pv_change_bp.between(0,0.25)
    reuse = allowed & g.mark.notna() & tolerance
    good = g.loc[reuse].assign(method="matched_frozen_unit")
    return good, g.loc[~reuse,keys+["status"]]


def price_day(job):
    day, product, row, fits, coverage, tasks, extra = job
    date = pd.Timestamp(day)
    results, fit_logs = [], []
    names = NAMES if product == "brc" else {t[1].asset_id for t in tasks}
    failures = {}
    for name in names:
        try:
            check = coverage.loc[(date,name)]
            if not check[["spot_ok","forwards_ok","smile_ok","discount_ok","quanto_ok"]].all():
                raise ValueError("missing market input")
            if fits[name]["status"] != "ok":
                fits[name], log = repaired_fit(row,name,"three_anchors")
                fit_logs.append(dict(date=day,**log))
                coverage.at[(date,name),"inputs_ok"] = True
        except (ValueError, ArithmeticError) as exc:
            failures[name] = str(exc)
    if product == "brc":
        risk, snapshot, holdings, original = extra
        def solve(held):
            if failures:
                raise ValueError(str(failures))
            return brc_values(date,row,fits,risk,snapshot,held,original,dict.fromkeys(held.label,0.0))[1]
        try:
            results = solve(holdings)
        except (ValueError, ArithmeticError):
            for i, h in holdings.iterrows():
                try:
                    results.extend(solve(holdings.loc[[i]]))
                except (ValueError, ArithmeticError) as exc:
                    results.append(dict(product=h.label,issue=h.issue,mark=None,error=str(exc)))
    else:
        for tid, terms, state, strike, maturity, fixed_pv in tasks:
            rec = dict(product=terms.direction.value,issue=tid)
            try:
                if terms.asset_id in failures:
                    raise ValueError(failures[terms.asset_id])
                model = marginal_model(SimpleNamespace(panel=row.to_frame().T),{date:fits},coverage,
                                       date,terms.asset_id,maturity+pd.Timedelta(days=1))
                dfs = np.exp(-row.rate*(terms.payment_times[state.outstanding_payments(terms)]-state.elapsed))
                kw=dict(strike_ratio=strike,discount_factors=dfs,discount_currency="USD")
                value=value_accumulator(terms,state,model,**kw)
                if value.status=="uncertified":
                    value=value_accumulator(terms,state,model,config=AccumulatorPdeConfig(max_refinements=4),**kw)
                if value.status!="ok":
                    raise ValueError(str(value.status))
                if np.isfinite(fixed_pv):
                    np.testing.assert_allclose(value.fixed_unpaid_pv,fixed_pv,atol=1e-11)
                rec.update(mark=value.value,pv_change_bp=value.diagnostics.pv_change_bp,pde_nodes=value.diagnostics.nodes)
            except (ValueError,ArithmeticError) as exc:
                rec.update(mark=None,error=str(exc))
            results.append(rec)
    return day,results,fit_logs


def jobs(root,product,gaps):
    h=inputs(root)
    if product=="brc":
        risk=cached_risk(h.market,root/"checkpoints")
        cfg=read(root/"brc_receipt.json")
        db=ro((REP/".svm_work" if root==BASE else root/"checkpoints")/"replay.sqlite3")
        held=frame(root,"brc_issues").query("issued").rename(columns={"day":"issue"})
    else:
        q=frame(root,"accrual_issues").set_index("trade_id")
        marks=frame(root,"accrual_marks").set_index(["trade_id","date"])
    for day,g in gaps.groupby("date",sort=True):
        date=pd.Timestamp(day)
        tasks=[]; extra=None
        if product=="brc":
            snap=json.loads(db.execute("select data from marks where key=? and day=?",(cfg["price_key"],day)).fetchone()[0])["rows"]
            orig={r["issue"]:h.market.raw.loc[r["issue"],list(NAMES)].to_numpy(float) for r in snap}
            holdings=g.rename(columns={"product":"label"})[["issue","label"]].merge(held,on=["issue","label"],validate="1:1")
            extra=(risk[max(d for d in risk if d<=date)],snap,holdings,orig)
        else:
            for tid in g.issue:
                leg=q.loc[tid]
                sched=h.schedule(leg.issue,leg["name"])
                terms=sched.terms(leg["name"],AccumulatorDirection(leg.side),leg.spot,leg.notional)
                native=sched.fixings[sched.fixings<=date]
                closes=h.closes[leg["name"]+"_PX_LAST"].reindex(native).to_numpy()
                state,_=AccumulatorState.at_issue(terms,str(leg.issue.date())).advance(
                    terms,asof=day,elapsed=(date-leg.issue).days/365,closes=closes,strike_ratio=leg.strike_ratio)
                assert not state.stopped and state.history_complete
                tasks.append((tid,terms,state,leg.strike_ratio,sched.fixings[-1],marks.at[(tid,date),"fixed_unpaid_pv"]))
        yield day,product,h.market.panel.loc[date].copy(),dict(h.fits[date]),h.coverage.loc[[date]].copy(),tasks,extra
    if product=="brc":
        db.close()


def run(root,product,workers):
    verify_runtime("accrual")
    good,gaps=recovery_inputs(root,product)
    source=root/("brc_positions.parquet" if product=="brc" else "accrual_marks.parquet")
    files=[source,root/(product+"_issues.parquet"),ROOT/"spec.json",REP/"audit_stress_marks.py",
           REP/"recovered_history/recovery_marks.csv",__file__]
    ident=sha256("".join(file_hash(f) for f in files).encode()).hexdigest()
    dest=root/"checkpoints"/("recovery_"+product)/ident
    dest.mkdir(parents=True,exist_ok=True)
    days=sorted(gaps.date.unique())
    missing=[d for d in days if not (dest/(d+".json")).exists()]
    print(product,"certified unit hits",len(good),"other units",len(gaps),"pending dates",len(missing),flush=True)
    if missing:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            from concurrent.futures import FIRST_COMPLETED,wait
            todo=iter(jobs(root,product,gaps[gaps.date.isin(missing)]))
            pending=set(); done=0
            while True:
                while len(pending)<2*workers:
                    job=next(todo,None)
                    if job is None: break
                    pending.add(pool.submit(price_day,job))
                if not pending: break
                finished,pending=wait(pending,return_when=FIRST_COMPLETED)
                for future in finished:
                    day,values,logs=future.result()
                    write(dest/(day+".json"),dict(day=day,units=values,fits=logs))
                    done+=1
                    if done%25==0: print(product,"recovery dates",done,"/",len(missing),flush=True)
    vals=[]; fits=[]
    for day in days:
        rec=read(dest/(day+".json"))
        vals.extend(dict(**{k:v for k,v in r.items() if k!="status"},date=day,
                         method="candidate_reprice" if r.get("mark") is not None else "unresolved") for r in rec["units"])
        fits.extend(rec["fits"])
    if vals:
        fresh=gaps.merge(pd.DataFrame(vals),on=["date","issue","product"],validate="1:1")
        assert len(fresh)==len(gaps)
        good=pd.concat([good,fresh],ignore_index=True)
    good.sort_values(["date","product","issue"]).to_parquet(root/(product+"_recovery.parquet"),index=False)
    pd.DataFrame(fits,columns=["date","name","method","max_adjustment_iv_bp","refined_error_iv_bp"]).to_csv(root/(product+"_recovery_fits.csv"),index=False)
    print(product,good.method.value_counts().to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("leg",choices=[BASE.name,ALT.name])
    p.add_argument("product",choices=["brc","accrual"]);p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();run(ROOT/a.leg,a.product,a.workers)
