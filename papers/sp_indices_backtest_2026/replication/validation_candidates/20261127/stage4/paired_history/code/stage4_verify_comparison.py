"""Restart the original-term revaluation and rebuild the cross-scenario comparison."""
from stage4_books import ALT,ROOT,file_hash,write
from stage4_compare import attribution,paired_flags,pilot_check,statistics
from stage4_fixed_terms import run as fixed_terms


def verify():
    fixed=ALT/"fixed_old_terms_accrual_marks.parquet"
    compare=[ROOT/name for name in ("performance_and_coverage.csv","scenario_differences.csv","paired_reconstruction_flags.csv",
             "pilot_reconciliation.json","vintage_issues_and_cash.csv","daily_vintage_attribution.parquet",
             "daily_attribution.csv","attribution_audit.json")]
    def checksums(): return {p.relative_to(ROOT).as_posix():file_hash(p) for p in [fixed,*compare]}
    before=checksums()
    fixed_terms(2)
    statistics();paired_flags();pilot_check();attribution()
    after=checksums()
    assert before==after, [name for name in before if before[name]!=after[name]]
    write(ROOT/"comparison_resume.json",dict(matched=len(after),before=before,after=after))
    print(len(after),"comparison and counterfactual outputs byte-identical",flush=True)


if __name__=="__main__":
    verify()
