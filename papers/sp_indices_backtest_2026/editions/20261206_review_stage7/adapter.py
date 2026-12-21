"""Make the active fee driver from the pinned Stage 6 driver, preserving its archived copy."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

PUBLIC_QUOTE = '''
def quote_job(job):
    tid, i, gross = job
    terms, issue, maturity = TERMS[tid]
    model = model_for(i, (maturity - issue).days)
    discounts = np.exp(-SNAPSHOTS[i][5] * terms.payment_times)
    quote = engine.quote_accumulator_strike(
        terms, model, target_pv=-FEE * terms.notional, reference_strike_ratio=gross,
        discount_factors=discounts, discount_currency="USD",
        config=engine.AccumulatorPdeConfig(max_refinements=4),
    )
    if quote.status != "ok" or abs(quote.par_residual) >= 1e-8:
        raise ValueError(f"Uncertified fee quote {job}: {quote}")
    direction = 1 if terms.direction.value == "accumulator" else -1
    if (quote.strike_ratio - gross) * direction <= 0:
        raise ValueError(f"Wrong fee direction {job}")
    d = quote.diagnostics
    return tid, i, quote.strike_ratio, quote.par_residual, d.pv_change_bp, d.strike_change_bp, d.nodes, quote.reference_pv
'''
def run(source, control, out, wheel):
    out.mkdir(exist_ok=True, parents=True)
    text=(source/'fees/price_fee.py').read_text(encoding='utf8')
    a=text.index('\ndef quote_job('); b=text.index('\ndef mark_job(',a)
    text=(text[:a]+PUBLIC_QUOTE+'\n'+text[b:]).replace('from market_conventions import extend_forwards','from stochvolmodels.models.basket import extend_forward_curve as extend_forwards').replace('from scipy.optimize import brentq\n','')
    (out/'price_fee.py').write_text(text,encoding='utf8')
    for k in ('market.pkl','mapping.pkl','quote_jobs.parquet','mark_jobs.parquet'):
        if not (out/k).exists(): shutil.copyfile(control/k,out/k)
        assert hashlib.file_digest((out/k).open('rb'),'sha256').digest()==hashlib.file_digest((control/k).open('rb'),'sha256').digest()
    (out/'wheel.json').write_text(json.dumps(dict(version=wheel.name.split('-')[1],wheel_sha256=hashlib.file_digest(wheel.open('rb'),'sha256').hexdigest())))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

