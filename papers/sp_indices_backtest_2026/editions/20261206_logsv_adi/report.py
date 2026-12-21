"""Tabulate signed investor PV per USD 100 and strike differences in basis points of spot."""
import csv
import json
from pathlib import Path
from inputs import DAYS, NAMES, SIDES


def read(path):
    return json.loads(path.read_bytes())


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(out):
    comparisons, surfaces, simulation = [], [], []
    for day in DAYS:
        for name in NAMES:
            key = day + '_' + name + '.json'
            fine, final, sim, fresh = [read(out / group / key) for group in ('fine','finer','mc','local')]
            base = read(out / 'base' / key)
            fit, native = final['fit'], final['native']
            s0, v, rho = fit['params']
            surfaces.append(dict(day=day, name=name, quote_basis=final['quote_basis'], sigma0=s0,
                total_volvol=v, rho=rho, rho_at_bound=bool(fit['active_bounds'][2]),
                fx_loading=final['fx_loading'], fit_rms_iv_bp=fit['fit_rms_iv_bp'],
                max_fit_iv_bp=fit['max_fit_iv_bp'], adi_fourier_iv_bp=native['fourier_gap_iv_bp'],
                adi_market_iv_bp=native['market_gap_iv_bp'], native_forward_error=abs(native['forward']-1),
                native_mass_error=abs(native['mass']-1), native_negative_mass=native['negative']))
            for i, side in enumerate(SIDES):
                row, prior, coarse = (entry['rows'][i] for entry in (final, fine, base))
                assert row['side'] == prior['side'] == sim['legs'][i] == side
                assert sim['strikes'][i] == [row['local_strike'],row['adi_strike']]
                rec = dict(day=day,name=name,side=side,trade_id=fresh[i]['trade_id'],quote_basis=final['quote_basis'])
                rec.update({k:v for k,v in row.items() if k!='side'})
                rec.update(pv_change_at_local=row['adi_pv_at_local']-row['local_pv_at_local'],
                    fresh_local_strike_gap_bp=1e4*(fresh[i]['ratio']-row['local_strike']),
                    fresh_local_target_residual=fresh[i]['target_residual'],
                    coarse_to_fine_strike_bp=prior['delta_strike_bp']-coarse['delta_strike_bp'],
                    fine_to_final_strike_bp=row['delta_strike_bp']-prior['delta_strike_bp'],
                    fine_to_final_pv=row['adi_pv_at_local']-prior['adi_pv_at_local'],
                    wide_strike_bp=None,wide_pv=None,looser_bound_strike_bp=None)
                if day=='2020-03-31':
                    wide = read(out/'wide'/key)['rows'][i]
                    rec.update(wide_strike_bp=wide['delta_strike_bp']-row['delta_strike_bp'],
                               wide_pv=wide['adi_pv_at_local']-row['adi_pv_at_local'])
                if any(fit['active_bounds']):
                    other=read(out/'bound'/key)['rows'][i]
                    rec['looser_bound_strike_bp']=other['delta_strike_bp']-row['delta_strike_bp']
                comparisons.append(rec)
                for j,label in enumerate(('local','adi')):
                    test=dict(day=day,name=name,side=side,strike_basis=label,antithetic_pairs=sim['groups'])
                    test.update({k:sim[k][i][j] for k in ('mc_pv','mc_se','adi_minus_mc','timestep_change','timestep_se','within_allowance')})
                    simulation.append(test)

    def peak(rows, key):
        return max(abs(r[key]) for r in rows if r[key] is not None)
    flat = read(out/'flat.json')
    checks = {}
    def at_most(label, actual, limit):
        checks[label] = dict(maximum=actual,limit=limit,passed=actual<=limit)
    at_most('fresh_local_strike_bp',peak(comparisons,'fresh_local_strike_gap_bp'),1e-5)
    at_most('local_target_residual',max(abs(r['local_pv_at_local']+2) for r in comparisons),1e-7)
    at_most('adi_target_residual',max(abs(r['adi_pv_at_adi']+2) for r in comparisons),1e-7)
    at_most('final_grid_strike_bp',peak(comparisons,'fine_to_final_strike_bp'),5.)
    at_most('final_grid_pv',peak(comparisons,'fine_to_final_pv'),.025)
    at_most('wide_domain_strike_bp',peak(comparisons,'wide_strike_bp'),2.)
    at_most('wide_domain_pv',peak(comparisons,'wide_pv'),.01)
    at_most('flat_limit_strike_bp',peak(flat,'strike_gap_bp'),2.)
    at_most('flat_limit_pv',peak(flat,'pv_gap'),.01)
    at_most('negative_mass',max(peak(comparisons,'negative_mass'),peak(surfaces,'native_negative_mass')),1e-7)
    at_most('mass_error',max(peak(comparisons,'mass_error'),peak(surfaces,'native_mass_error')),1e-9)
    at_most('native_forward_error',peak(surfaces,'native_forward_error'),1e-4)
    at_most('native_adi_fourier_iv_bp',peak(surfaces,'adi_fourier_iv_bp'),5.)
    at_most('smile_residual_iv_bp',peak(surfaces,'max_fit_iv_bp'),50.)
    at_most('mc_allowance_fraction',max(abs(r['adi_minus_mc'])/(4*r['mc_se']+.025) for r in simulation),1.)
    at_most('mc_time_allowance_fraction',max(abs(r['timestep_change'])/(4*r['timestep_se']+.025) for r in simulation),1.)
    assert all(r['within_allowance'] for r in simulation)
    ranges={}
    for side in SIDES:
        rows=[r for r in comparisons if r['side']==side]
        ranges[side]={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in ('delta_strike_bp','pv_change_at_local')}
    passed = all(c['passed'] for c in checks.values())
    acceptance=dict(status='pass' if passed else 'fail',contracts=len(comparisons),markets=len(surfaces),
        cross_checks=len(simulation),checks=checks,side_ranges=ranges,mc_max_se=peak(simulation,'mc_se'),
        mc_max_difference=peak(simulation,'adi_minus_mc'),mc_max_timestep_change=peak(simulation,'timestep_change'),
        mc_max_z=max(abs(r['adi_minus_mc'])/r['mc_se'] for r in simulation))
    for stem,rows in [('comparison',comparisons),('calibration',surfaces),('simulation',simulation)]:
        save_csv(out/(stem+'.csv'),rows)
    (out/'acceptance.json').write_text(json.dumps(acceptance,indent=2,allow_nan=False)+'\n',encoding='utf8')
    if not passed:
        raise ValueError({k:v for k,v in checks.items() if not v['passed']})
    return acceptance

