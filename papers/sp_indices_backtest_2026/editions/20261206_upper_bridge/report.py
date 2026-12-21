"""Acceptance and comparison tables for the paired monitoring experiment."""
import csv,json
from pathlib import Path
import numpy as np

def summarize(out):
    records=[]; checks=[]; actuals={}
    def gate(trade,label,error,limit):
        v=float(abs(error));limit=float(limit)
        checks.append(dict(trade_id=trade,check=label,absolute_error=v,tolerance=limit,passed=v<=limit))
        actuals[label]=max(v,actuals.get(label,0.))
    for f in sorted(out.glob('????-??-??_*.json')):
        for r in json.loads(f.read_bytes()):
            trade=r['trade_id']
            disc,cont,mc=r['pde_close'],r['pde_cont'],r['mc']
            assert cont['ko']>=disc['ko'] and mc['paired_ko']['value']>0
            gap=cont['strike']-r['archived_strike']
            row={k:r[k] for k in ('day','name','side','direction','trade_id','quote_basis','barrier','fixings','pairs')}
            row.update(close_strike=r['archived_strike'],continuous_strike=cont['strike'],strike_change_bp=1e4*gap,
                close_pv=r['close_pv'],continuous_pv_at_close_strike=cont['pv_at_archived'],
                pv_change=cont['pv_at_archived']-r['close_pv'],pde_close_ko=disc['ko'],pde_continuous_ko=cont['ko'])
            gate(trade,'archived_strike_bp',1e4*(disc['strike']-r['archived_strike']),2.)
            gate(trade,'archived_pv',disc['pv_at_archived']-r['close_pv'],.01)
            for kind,ref,old in [('close',disc,r['coarse_close']),('continuous',cont,r['coarse_cont'])]:
                sim=mc[kind]
                gate(trade,'pde_strike_grid_bp',1e4*(old['strike']-ref['strike']),2.)
                gate(trade,'pde_value_grid',old['pv_at_archived']-ref['pv_at_archived'],.012)
                gate(trade,'pde_ko_grid_pp',100*(old['ko']-ref['ko']),.07)
                gate(trade,'pde_fee_target',ref['pv_at_own']+2,1e-7)
                gate(trade,'pde_negative_mass',ref['negative_mass'],1e-7)
                for key,control,allowance in [('ko',ref['ko'],.0006),('pv',ref['pv_at_archived'],.012)]:
                    model=sim[key]
                    gate(trade,'mc_'+key,model['value']-control,4*model['se']+allowance)
                    time=sim[key+'_time_step']
                    gate(trade,'time_step_'+key,time['value'],4*time['se']+allowance)
                    row['mc_'+kind+'_'+key]=model['value'];row['mc_'+kind+'_'+key+'_se']=model['se']
                gate(trade,'mc_strike_bp',1e4*(sim['strike']-ref['strike']),1e4*4*sim['strike_se']+2.)
                row['mc_'+kind+'_strike']=sim['strike'];row['mc_'+kind+'_strike_se_bp']=1e4*sim['strike_se']
            at_own=mc['continuous']['pv_at_continuous_pde_strike']
            gate(trade,'bridge_value_at_requoted_strike',at_own['value']+2.,4*at_own['se']+.012)
            if r.get('wide_cont'):
                wide=r['wide_cont']
                gate(trade,'domain_strike_bp',1e4*(wide['strike']-cont['strike']),1.)
                gate(trade,'domain_pv',wide['pv_at_archived']-cont['pv_at_archived'],.005)
            for name,ref,scale,allowance in [('ko',cont['ko']-disc['ko'],100.,.06),
                                               ('pv',cont['pv_at_archived']-disc['pv_at_archived'],1.,.012)]:
                pair=mc['paired_'+name]
                row['paired_'+name+'_change']=pair['value']*scale
                row['paired_'+name+'_se']=pair['se']*scale
                gate(trade,'paired_'+name,(pair['value']-ref)*scale,4*pair['se']*scale+allowance)
            row['paired_strike_change_bp']=1e4*(mc['continuous']['strike']-mc['close']['strike'])
            row['paired_strike_se_bp']=1e4*mc['paired_strike_se']
            gate(trade,'paired_strike_bp',row['paired_strike_change_bp']-1e4*(cont['strike']-disc['strike']),
                 4*row['paired_strike_se_bp']+2.)
            records.append(row)
    assert len(records)==18 and len({r['trade_id'] for r in records})==18
    records.sort(key=lambda r:(r['day'],('SPX','SX5E','NKY').index(r['name']),r['side']))
    for name,rows in [('comparison',records),('checks',checks)]:
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    failed=[c for c in checks if not c['passed']]
    result=dict(status='fail' if failed else 'pass',contracts=len(records),checks=len(checks),failed=failed,
                pairs_per_market=records[0]['pairs'],max_absolute_error=actuals)
    (out/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    if failed:raise ValueError(failed)
    return result

