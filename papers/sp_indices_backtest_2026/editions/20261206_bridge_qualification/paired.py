"""Pair the fresh bridge run with the signed Stage 7 pricing control and verify the restart."""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')


def compare(project, run, out):
    old=project/'editions/20261206_review_stage7'
    ref=old/'evidence/pilot'
    bridge=project/'editions/20261206_upper_bridge'
    candidate=read(bridge/'wheel.json')
    receipt=read(old/'qualification.json')
    files=receipt['pilot']['raw_sha256']
    for f,digest in files.items():
        if sha(ref/f)!=digest:raise ValueError('Changed control '+f)
    a,b=[pd.read_csv(folder/'prices.csv',dtype=str,keep_default_na=False) for folder in
         (run/'fresh',ref)]
    assert len(a)==len(b)==98 and a.columns.equals(b.columns)
    pd.testing.assert_frame_equal(a.drop(columns='checkpoint'),b.drop(columns='checkpoint'),check_exact=True)
    fresh=read(run/'fresh/manifest.json'); prior=read(ref/'manifest.json')
    assert fresh['identity']['wheel']['wheel_sha256']==candidate['sha256']
    assert prior['identity']['wheel']['wheel_sha256']==candidate['prior_sha256']
    assert fresh['dates']==prior['dates'] and len(fresh['dates'])==6
    for key in ('paths','seed','python','versions'):
        assert fresh['identity'][key]==prior['identity'][key]
    live=run.parent/'reference/prices'
    live_manifest=read(live/'manifest.json')
    shared_identity=dict(fresh['identity'])
    shared_identity['wheel']=prior['identity']['wheel']
    trial_fixture=read(run/'fixtures/manifest.json')
    ref_fixture=read(run.parent/'reference/fixtures/manifest.json')
    for fixture,identity in ((trial_fixture,fresh),(ref_fixture,live_manifest)):
        assert fixture['identity'].pop('builder_wheel')==identity['identity']['wheel']
        assert fixture['identity'].pop('fixture_builder')
    assert trial_fixture==ref_fixture
    reference_fixture_sha=sha(run.parent/'reference/fixtures/manifest.json')
    shared_identity['fixture_manifest']=reference_fixture_sha
    assert fresh['identity']['fixture_manifest']==sha(run/'fixtures/manifest.json')
    assert live_manifest['identity']==prior['identity']
    assert all(sha(live/name)==digest for name,digest in files.items())
    assert live_manifest['identity']==shared_identity
    assert live_manifest['dates']==fresh['dates'] and live_manifest['new']==fresh['new']==12
    assert live_manifest['reused']==fresh['reused']==0
    control_prices=pd.read_csv(live/'prices.csv',dtype=str,keep_default_na=False)
    pd.testing.assert_frame_equal(a.drop(columns='checkpoint'),control_prices.drop(columns='checkpoint'),check_exact=True)
    assert set(control_prices.checkpoint)=={task['key'] for task in live_manifest['tasks']}
    assert set(control_prices.checkpoint).isdisjoint(a.checkpoint)
    for name in ('group_hashes.json','history_flags.csv','independent_mc.csv'):
        assert sha(run/'fresh'/name)==sha(live/name)
    for frame,manifest in ((a,fresh),(b,prior)):
        assert set(frame.checkpoint)=={task['key'] for task in manifest['tasks']}
    assert set(a.checkpoint).isdisjoint(b.checkpoint)
    for name in ('prices.csv','history_flags.csv','group_hashes.json'):
        assert sha(run/'fresh'/name)==sha(run/'restart'/name)
    for name in ('history_flags.csv','group_hashes.json','independent_mc.csv'):
        assert sha(run/'fresh'/name)==sha(ref/name)
    resumes=[read(run/f'restart-{i}.json') for i in (1,2,3)]
    counts=[(r['new'],r['reused']) for r in resumes]
    assert counts==[(4,0),(8,4),(0,12)]
    mc=pd.read_csv(run/'fresh/independent_mc.csv')
    assert len(mc)==16 and mc[['pv_within_mc_allowance','strike_within_mc_allowance']].all().all()
    flags=pd.read_csv(run/'fresh/history_flags.csv')
    assert all(c in flags for c in ('nky_estimated','nav_reconstructed','return_uses_recovery')) and not flags.qualified_nky_date.any()
    table=a.groupby(['date','engine','kind','status'],as_index=False).size().rename(columns={'size':'identical_records'})
    out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/'paired_counts.csv',index=False)
    res=dict(status='pass',records=len(a),dates=fresh['dates'],accruals=int(a.engine.eq('accrual').sum()),
        brcs=int(a.engine.eq('brc').sum()),matched_columns=len(a.columns)-1,mc_checks=len(mc),
        flag_rows=len(flags),restart_new_reused=counts,same_wheel_checkpoints=0,
        candidate_version=candidate['wheel'].split('-')[1],candidate_sha256=candidate['sha256'],
        control_sha256=candidate['prior_sha256'],seed=fresh['identity']['seed'],paths=fresh['identity']['paths'],
        candidate_fixture_sha256=fresh['identity']['fixture_manifest'],reference_fixture_sha256=reference_fixture_sha,
        common_fixture_files=trial_fixture['files'],
        fresh_reference_outputs={f:sha(live/f) for f in files},
        candidate_outputs={f:sha(run/'fresh'/f) for f in files})
    write(out/'paired.json',res)
    return res

if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))

