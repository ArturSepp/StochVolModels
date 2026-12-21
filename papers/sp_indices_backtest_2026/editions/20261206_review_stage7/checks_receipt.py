"""Verify the installed-wheel suite and independent paper gates against immutable controls."""
import argparse,hashlib,json,sqlite3,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8')
def suite(path):
    root=ET.parse(path).getroot()
    cases=root.findall('.//testcase');bad=[x.attrib['name'] for x in cases if x.find('failure') is not None or x.find('error') is not None]
    skip=[dict(name=x.attrib['name'],reason=x.find('skipped').get('message',''),detail=(x.find('skipped').text or '').strip())
          for x in cases if x.find('skipped') is not None]
    modules=sum(x['reason']=='collection skipped' for x in skip)
    return dict(passed=len(cases)-len(skip)-len(bad),skipped=len(skip)-modules,collection_skips=modules,failed=len(bad),failures=bad,skip_details=skip,
                collected=len(cases)-modules,junit_records=len(cases),junit_sha256=sha(path))
def run(p,out,control,baseline,old_suite,target):
    wheel,=list((out/'dist').glob('*.whl'));base=out/'pilot';trial=base/'fresh';restart=base/'restart'
    assert sha(out/'rebuilt-dist'/wheel.name)==sha(wheel)
    old=baseline/'runs/candidate'
    prior=read(baseline/'acceptance.json')
    archived_wheel=p/'replication/validation_candidates/20261127/stage6/wheel_qualification/dist/stochvolmodels-2.21.0.dev7-py3-none-any.whl'
    assert sha(archived_wheel)==read(old/'manifest.json')['identity']['wheel']['wheel_sha256']
    key='checkpoint';a=pd.read_csv(trial/'prices.csv');b=pd.read_csv(old/'prices.csv')
    assert len(a)==len(b)==98 and list(a)==list(b)
    pd.testing.assert_frame_equal(a.drop(columns=key),b.drop(columns=key),check_exact=True)
    current=read(trial/'manifest.json')
    assert current['identity']['wheel']['wheel_sha256']==sha(wheel)
    assert set(a[key])==set(x['key'] for x in current['tasks'])
    assert set(b[key])==set(x['key'] for x in read(old/'manifest.json')['tasks'])
    for f in ('prices.csv','history_flags.csv','group_hashes.json'):
        assert sha(trial/f)==sha(restart/f),f
    for f in ('history_flags.csv','group_hashes.json','independent_mc.csv'):
        assert sha(trial/f)==sha(old/f),f
    snapshots=[read(base/f'restart-{i}.json') for i in (1,2,3)]
    assert [(v['new'],v['reused']) for v in snapshots]==[(4,0),(8,4),(0,12)]
    mc=pd.read_csv(trial/'independent_mc.csv');assert len(mc)==16 and mc[['strike_within_mc_allowance','pv_within_mc_allowance']].all().all()
    flags=pd.read_csv(trial/'history_flags.csv')
    assert {'nky_estimated','nav_reconstructed','return_uses_recovery'}.issubset(flags.columns)
    assert not flags.qualified_nky_date.any()
    db=lambda root:sqlite3.connect((root/'fee.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    errors={}
    with db(out/'fee') as new,db(control) as ref:
        for name,keys,n in [('quotes',['trade_id','market_id'],1466),('marks',['trade_id','market_id','strike'],243)]:
            values=[pd.read_sql_query('select * from '+name,c).set_index(keys).sort_index() for c in (new,ref)]
            x,y=values;assert x.index.is_unique and y.index.is_unique and len(x)==n
            # Require every designated endpoint, not just a subset of the archived mark table.
            source=pd.read_parquet(control/('quote_jobs.parquet' if name=='quotes' else 'mark_jobs.parquet'))
            if name=='marks':source=source[source.priority]
            assert x.index.equals(source.set_index(keys).sort_index().index)
            pd.testing.assert_frame_equal(x,y.loc[x.index],check_exact=True)
            errors[name]=dict(rows=n,maximum_absolute_difference=0.)
    fee=read(out/'fee/independent.json');assert len(fee)==6 and all(x['passed'] for x in fee)
    nums={};funded={}; independent=[];fits=[]
    for day in ('2010-10-29','2020-03-31','2026-10-30'):
        rows=read(out/'calibration'/('calibration-'+day+'.json'));nums[day]=rows
        for x in rows:
            assert x['one_status']=='ok' and x['one_node_difference']<1e-7
            fits.append((day,x['name'],x['two_status']))
            independent.extend(z for z in x.get('independent_vanillas',[]))
        d=read(out/'exposures'/('exposures-'+day+'.json'));funded[day]=d
        assert d['parallel_bump']['passed'] and all(x['spot_step']['passed'] and x['vega_step']['passed'] for x in d['per_name'])
        assert abs(d['other_carrying_value'])<1e-6 and abs(d['brc_issue_pv_per_face']-.98)<1e-10
    assert len(independent)==6*sum(k=='ok' for _,_,k in fits) and all(x['passed'] for x in independent)
    assert [row for row in fits if row[2]!='ok']==[('2020-03-31','NKY','ill_conditioned')]
    forward=read(out/'forward/forward.json')
    assert (forward['forwards']['eligible_sessions'],forward['forwards']['native_roll_name_horizons'])==(3749,3474)
    raw=next((f for f in (out/'installed-complete/full.xml',out/'suite/full.xml',out/'parallel-suite/full.xml') if f.is_file()),None)
    test=suite(raw) if raw else dict(status='running',failed=0)
    if raw and (raw.parent/'coverage.json').exists():
        coverage=read(raw.parent/'coverage.json')
        assert test['collected']==coverage['installed_collection']==coverage['selected']
        test['collection_coverage']=coverage
    old=suite(old_suite) if old_suite.exists() else dict(scope='archived paired pilot suite',passed=prior['installed_tests_passed'],failed=0,skipped=len(prior['installed_tests_skipped']))
    if raw:
        assert test['collected']==1943
        if 'collected' in old:assert test['collected']==old['collected']+7
    inv=read(p/'replication/whole_paper/frozen_inventory_20261206.json')
    for rel,expected in inv.items():
        actual=(p/'editions/20261205_rev10'/rel) if rel.startswith('paper/') else p/rel
        if sha(actual)!=expected:raise ValueError('Changed frozen file '+rel)
    src=p/'private/review_stage3_20261206/numerical_run.zip'
    report=dict(status='running' if not raw else ('pass' if not test['failed'] else 'failed_full_suite'),
        case=read(p/'editions/20261206_review_stage6/verification.json')['series'],frozen_files=len(inv),inputs=dict(
        pilot_zip_sha256=sha(src),archived_dev7_wheel_sha256=sha(archived_wheel),dev7_acceptance_sha256=sha(baseline/'acceptance.json'),adopted_beta_sha256=sha(p/'editions/20261206_review_stage5/evidence/annual_estimates.csv'),
        stage6_fee_inputs={k:sha(control/k) for k in ('market.pkl','mapping.pkl','quote_jobs.parquet','mark_jobs.parquet','fee.sqlite')}),
        wheel=dict(name=wheel.name,sha256=sha(wheel),source_bundle_sha256=sha(out/'stage7-source.bundle'),source_commit='0e9275a61f464740ab60034ae6ae617d2f98d01f',
        base_commit='5ef133be8e2b08bd85aed169d30c71a22a052bea',standalone_source_sha256=sha(out/'stage7-wheel-source.zip'),source_rebuild_byte_identical=True),installed_suite=test,dev7_suite=old,
        pilot=dict(dates=current['dates'],rows=len(a),paired_difference=0.,independent_mc_rows=len(mc),flags=len(flags),official_qualified_dates=0,
            restart_new_reused=[[v['new'],v['reused']] for v in snapshots],raw_sha256={f:sha(trial/f) for f in ('prices.csv','history_flags.csv','group_hashes.json','independent_mc.csv')}),
        forward=forward['forwards'],fee=errors,accrual_delta=fee,three_date_fits=nums,funded_exposures=funded,
        two_expiry_accepted=sum(k=='ok' for _,_,k in fits),vanilla_prices_passed=len(independent),
        separate_work=['Coupon schedules and autocall observations pending desk terms','LogSV ADI three-date comparison','Upper-barrier bridge qualification'])
    dump(target,report)
if __name__=='__main__':
    import sys
    run(*map(Path,sys.argv[1:]))

