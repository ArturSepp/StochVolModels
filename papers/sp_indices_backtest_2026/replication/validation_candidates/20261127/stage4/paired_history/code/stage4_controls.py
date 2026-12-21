"""Verify the regional controls, quote decisions and contractual calendars independently."""
import numpy as np
import pandas as pd
from stage4_accrual import inputs
from stage4_books import ROOT,BASE,ALT,write
from stage4_indices import check
from stage4_recovery import frame


def verify():
    h=inputs(BASE)
    cutoff=h.dates.max()
    receipts=[]
    for root in (BASE,ALT):
        q=frame(root,"accrual_issues");e=frame(root,"accrual_events")
        assert q.issued.equals(q.quote_status.eq("ok"))
        assert q.loc[q.issued,"strike_ratio"].notna().all()
        brc=frame(root,"brc_issues")
        assert brc.issued.equals(brc.status.eq("ok")) and brc.units[~brc.issued].eq(0).all()
        allocated=frame(root,"accrual_allocations")
        assert allocated.loc[allocated.issued_notional.gt(0),"quote_status"].eq("ok").all()
        fixing={tid:g for tid,g in e[e.event=="fixing"].groupby("trade_id")}
        payment={tid:g for tid,g in e[e.event=="payment"].groupby("trade_id")}
        counted=0
        for (issue,name),g in q[q.issued].groupby(["issue","name"]):
            schedule=h.schedule(issue,name)
            use=schedule.fixings<=cutoff
            native=schedule.fixings[use]
            mapped=schedule.payments.take(schedule.pay_index[use])
            actual_dates=schedule.payments[schedule.payments<=cutoff]
            for r in g.itertuples():
                assert r.scheduled_fixings==len(schedule.fixings) and r.maturity==schedule.fixings[-1]
                f=fixing[r.trade_id].sort_values("date")
                np.testing.assert_array_equal(f.date.to_numpy(dtype="datetime64[ns]"),native.to_numpy(dtype="datetime64[ns]"))
                np.testing.assert_array_equal(f.payment_date.to_numpy(dtype="datetime64[ns]"),mapped.to_numpy(dtype="datetime64[ns]"))
                paid=payment.get(r.trade_id,pd.DataFrame(columns=["date"]))
                np.testing.assert_array_equal(paid.date.to_numpy(dtype="datetime64[ns]"),actual_dates.to_numpy(dtype="datetime64[ns]"))
                counted+=1
        receipts.append(dict(scenario=root.name,accepted_schedules=counted,scheduled_quotes=len(q),
                             available_quotes=int(q.issued.sum()),rejected_quotes=int((~q.issued).sum())))
    def regional(root,table):
        d=frame(root,"accrual_"+table)
        keys=["trade_id","date"] if table=="marks" else ["trade_id"]
        return d[~d.trade_id.str.contains("_NKY_")].set_index(keys).sort_index()
    counts={}
    for table in ("issues","marks"):
        b,a=regional(BASE,table),regional(ALT,table)
        assert b.index.equals(a.index)
        pd.testing.assert_series_equal(a.valuation_key,b.valuation_key,check_dtype=False)
        fields=["strike_ratio","par_pv"] if table=="issues" else ["value","future_fixings_pv","fixed_unpaid_pv"]
        for field in fields: check(a[field],b[field])
        counts[table]=dict(rows=len(b),full_key_matches=int(b.valuation_key.notna().sum()))
    unchanged=pd.read_csv(ALT/"smile_lineage.csv").query("same_effective_inputs").date
    common=[]
    for root in (BASE,ALT):
        pos=frame(root,"brc_position_values")
        common.append(pos[pos.date.isin(unchanged)].set_index(["date","issue","series"])[["unit_redemption","status"]])
    paired=common[0].join(common[1],how="inner",lsuffix="_b",rsuffix="_a")
    assert paired.status_b.equals(paired.status_a)
    error=check(paired.unit_redemption_b,paired.unit_redemption_a)
    write(ROOT/"source_and_calendar_audit.json",dict(schedules=receipts,regional_controls=counts,
        common_brc_positions_on_identical_inputs=len(paired),max_unit_redemption_difference=error))


if __name__=="__main__":
    verify()
