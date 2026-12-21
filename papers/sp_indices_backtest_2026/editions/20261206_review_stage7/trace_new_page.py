"""Add source pointers for the incremental page; earlier result pages retain their Stage 6 index."""
import csv
import json
import sys
from pathlib import Path
edition=Path(sys.argv[1])
r=json.loads((edition/'qualification.json').read_bytes())
with (edition/'page49_trace.csv').open('w',encoding='utf8',newline='') as f:
    rows=csv.writer(f);rows.writerow(['page','display_item','reported','units','source','calculation'])
    def trace(label,value,units,file,calc):rows.writerow([49,label,value,units,file,calc])
    for day,v in r['funded_exposures'].items():
        file='evidence/exposures/exposures-'+day+'.json'
        trace(day+' live notes',v['positions'],'positions',file,'positions')
        for n,a in enumerate(v['per_name']):
            trace(day+' '+a['name'],f"{a['spot']:.3f}",'equity elasticity',file,f'per_name[{n}].spot')
        trace(day+' simultaneous rise',f"{v['parallel_delta']:.3f}",'equity elasticity',file,'parallel_delta')
        trace(day+' sampling error',f"{v['parallel_se']:.3f}",'equity elasticity',file,'parallel_se')
        trace(day+' parallel volatility',f"{100*sum(x['vega_1pct_nav'] for x in v['per_name']):.2f}",'% of NAV for +1 vol point',file,'100 * sum(per_name[].vega_1pct_nav)')
        trace(day+' MATF equity beta',f"{v['equity_beta']:.3f}" if v['equity_beta'] is not None else 'Unavailable','factor beta',file,'equity_beta; beta_cutoff identifies as-of fit')
    for label,value,units,field in [('pricing pilot',r['pilot']['rows'],'rows','pilot.rows'),('issue strikes',r['fee']['quotes']['rows'],'quotes','fee.quotes.rows'),('endpoint marks',r['fee']['marks']['rows'],'marks','fee.marks.rows'),
        ('eligible closes',r['forward']['eligible_sessions'],'sessions','forward.eligible_sessions'),('roll/name/horizon checks',r['forward']['native_roll_name_horizons'],'cases','forward.native_roll_name_horizons'),
        ('two-expiry passes',r['two_expiry_accepted'],'fits','two_expiry_accepted'),('independent vanillas',r['vanilla_prices_passed'],'prices','vanilla_prices_passed')]:
        trace(label,value,units,'qualification.json',field)

