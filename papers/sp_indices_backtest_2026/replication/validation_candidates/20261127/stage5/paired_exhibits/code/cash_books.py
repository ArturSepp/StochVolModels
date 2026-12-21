"""Fund the two Stage 4 scenarios with either idle USD cash or observed BIL returns."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REP = next(p for p in ROOT.parents if (p / "recovered_history/daily_indices.csv").is_file())
PARENT = REP / "validation_candidates/20261127/stage4/paired_history"
CASES = ("baseline", "substitution_90d")
SERIES = {"low_60": "BRC 60", "medium_70": "BRC 70", "high_80": "BRC 80", "maturity_70": "BRC 70M",
          "accumulator_low": "Acc 0.5x", "accumulator_medium": "Acc 1.0x", "accumulator_high": "Acc 1.5x",
          "decumulator_low": "Dec 0.5x", "decumulator_medium": "Dec 1.0x", "decumulator_high": "Dec 1.5x"}
LEVERAGE = {"low": .5, "medium": 1., "high": 1.5}
NAMES = ["SPX", "SX5E", "NKY"]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str),encoding="utf-8")


def verify_source():
    m=json.loads((PARENT/"manifest.json").read_text())
    assert m["qualified_nky_dates"]==0 and m["qualified_six_month"]=="pending"
    for name, value in m["files"].items():
        if digest(PARENT/name)!=value:
            raise ValueError(f"Stage 4 source changed: {name}")
    for name, value in m["frozen"].items():
        assert digest(REP/name)==value, name
    return m


def events_by_day(frame):
    return {pd.Timestamp(day):list(rows.itertuples(index=False)) for day,rows in frame.groupby("date")}


def source_book(case,series):
    root=PARENT/case
    def read(name): return pd.read_parquet(root/(name+".parquet"))
    if series in list(SERIES)[:4]:
        q=read("brc_issues").query("label==@series").rename(columns={"day":"date"})
        q["contract"]=q.date
        q["eligible"]=q.issued
        q["asset"]=0
        p=read("brc_payments").query("label==@series").rename(columns={"day":"date","issue":"contract"})
        p["payout"]=p.coupon+p.observed_redemption
        v=read("brc_position_values").query("series==@series").rename(columns={"issue":"contract"})
        lev=None
    else:
        side,tier=series.split("_")
        q=read("accrual_allocations").query("composition=='individual' and side==@side and tier==@tier").rename(columns={"trade_id":"contract"})
        q["eligible"]=q.quote_status.eq("ok")
        q["asset"]=q.name.map(dict(zip(NAMES,range(3))))
        p=read("accrual_payments").rename(columns={"trade_id":"contract","payment_date":"date"})
        p=p[p.contract.isin(q.contract)].copy()
        p["payout"]=p.payment/100
        v=read("accrual_unit_values").rename(columns={"trade_id":"contract"}).merge(q[["contract","maturity"]],on="contract",validate="m:1")
        v=v[v.date<v.maturity].copy()
        v["unit_pv"]/=100
        lev=LEVERAGE[tier]
    q["date"]=pd.to_datetime(q.date)
    v["date"]=pd.to_datetime(v.date)
    assert not v.duplicated(["date","contract"]).any()
    return events_by_day(q),events_by_day(p),v[["contract","date","unit_pv","unit_reconstructed"]],lev


def replay(days, rates, issues, payments, marks, leverage):
    """Interest belongs to yesterday's settled cash. Today's payments precede today's roll."""
    cells=1 if leverage is None else 3
    cash=np.full((12,cells),100/(12*cells))
    contracts={}; ledger=[]; rolls=[]
    for day,r in zip(days,rates,strict=True):
        opening=cash.sum()
        positive=cash.clip(min=0)
        deficit=float(-cash.clip(max=0).sum())
        interest=float(positive.sum()*r)
        cash+=positive*r
        paid=spent=0.
        for event in payments.get(day,()):
            size,slot,asset=contracts[event.contract]
            amt=size*event.payout
            cash[slot,asset]+=amt
            paid+=amt
        if day in issues:
            slot=day.month-1
            capital=cash[slot].sum()
            if capital>0 and cells>1:
                cash[slot]=capital/cells
            for q in issues[day]:
                size=0.
                if q.eligible and capital>0:
                    size=capital if leverage is None else capital*leverage/3
                contracts[q.contract]=(size,slot,q.asset)
                if leverage is None:
                    cash[slot,0]-=size
                    spent+=size
                rolls.append((day,q.contract,capital,size))
        ledger.append((opening,positive.sum(),deficit,interest,0.,paid,spent,cash.sum()))
    result=pd.DataFrame(ledger,index=days,columns=["opening_cash","eligible_cash","opening_deficit","cash_return_dollars","financing_charge","settlements","principal_invested","cash"])
    np.testing.assert_allclose(result.cash,result.opening_cash+result.cash_return_dollars+result.settlements-result.principal_invested,atol=2e-12)
    sizes={k:x[0] for k,x in contracts.items()}
    positions=marks.assign(size=marks.contract.map(sizes))
    positions=positions[positions["size"]>0].copy()
    assert positions.unit_pv.notna().all()
    positions["pv"]=positions.unit_pv*positions["size"]
    groups=positions.groupby("date")
    result["position_value"]=groups.pv.sum().reindex(days,fill_value=0.).astype(float)
    result["funded_lines"]=groups.size().reindex(days,fill_value=0)
    result["reconstructed_units"]=groups.unit_reconstructed.sum().reindex(days,fill_value=0).astype(int)
    result["nav"]=result.cash+result.position_value
    result["daily_return"]=result.nav.pct_change(fill_method=None)
    result["nav_reconstructed"]=result.reconstructed_units.gt(0)
    flags=result.nav_reconstructed
    result["return_uses_recovery"]=(flags|flags.shift(fill_value=False)).astype("boolean").where(result.daily_return.notna())
    return result.rename_axis("date"),pd.DataFrame(rolls,columns=["date","contract","opening_slot_capital","issued_size"])


def run():
    verify_source()
    level=pd.read_csv(ROOT/"inputs/bil_total_return.csv",parse_dates=["date"],index_col="date").BIL_TR
    assert level.index.is_unique and level.index.is_monotonic_increasing and level.gt(0).all()
    for case in CASES:
        out=ROOT/case;out.mkdir(exist_ok=True)
        src=pd.read_csv(PARENT/case/"daily_indices.csv",parse_dates=["date"],dtype={"return_uses_recovery":"boolean"}).set_index(["series","date"])
        days=src.loc["low_60"].index
        observed=level.reindex(days)
        assert observed.notna().all()
        rates=observed.pct_change(fill_method=None).fillna(0.)
        cash_only,_=replay(days,rates,{},{},pd.DataFrame(columns=["contract","date","unit_pv","unit_reconstructed"]),None)
        np.testing.assert_allclose(cash_only.nav,100*observed/observed.iloc[0],atol=1e-10)
        all_daily=[];all_rolls=[];checks=[]
        for series in SERIES:
            inputs=source_book(case,series)
            for mode in ("zero_carry","cash_backed"):
                daily,rolls=replay(days,np.zeros(len(days)) if mode=="zero_carry" else rates,*inputs)
                if mode=="zero_carry":
                    prior=src.loc[series]
                    for name in ("cash","nav","daily_return","reconstructed_units"):
                        np.testing.assert_allclose(daily[name],prior[name],rtol=1e-12,atol=2e-10,equal_nan=True)
                    for name in ("nav_reconstructed","return_uses_recovery"):
                        pd.testing.assert_series_equal(daily[name],prior[name])
                    checks.append(dict(series=series,max_zero_rate_error=float((daily.nav-prior.nav).abs().max())))
                    # Use the certified Stage 4 floats, including round-off and both flags.
                    daily[["nav","daily_return"]]=prior[["nav","daily_return"]]
                all_daily.append(daily.assign(series=series,basis=mode))
                all_rolls.append(rolls.assign(series=series,basis=mode))
        all_daily=pd.concat(all_daily).reset_index()
        all_daily["nky_qualified"]=False
        all_daily.to_parquet(out/"daily.parquet",index=False)
        pd.concat(all_rolls).to_parquet(out/"rolls.parquet",index=False)
        save_json(out/"cash_audit.json",dict(zero_rate=checks,cash_only_max_error=float((cash_only.nav-100*observed/observed.iloc[0]).abs().max()),missing_cash_closes=0,
                  deficit_book_days=int(all_daily.query("basis=='cash_backed'").opening_deficit.gt(1e-12).sum()),
                  max_deficit=float(all_daily.opening_deficit.max()),financing_rate=0.0))
        print(case,"cash and zero-carry books reconciled",flush=True)


if __name__=="__main__":
    run()
