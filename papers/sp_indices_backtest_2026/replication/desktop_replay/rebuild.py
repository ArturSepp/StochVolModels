"""Run only in the isolated, offline pricing environment created by run.py."""
import json
from pathlib import Path
import shutil
import sys

import pandas as pd


def rebuild(project, output):
    accrual = project / "editions/20261206_full_accrual_marks"
    brc = project / "editions/20261206_full_brc_marks"
    sys.path[:0] = [str(accrual), str(brc), str(project / "replication"),
                    str(project / "editions/20261206_logsv_adi")]
    from verify_frozen import verify
    import price_brc
    import price_marks
    from funded_history import DAILY_KEY, replay

    frozen = verify(project)
    if frozen != price_brc.read(brc / "evidence/frozen.json"):
        raise ValueError("Study inventory or historical conventions changed")
    market, dates, notes, risk, identity = price_brc.load_sources(project)
    if identity != price_brc.read(brc / "evidence/strict_identity.json"):
        raise ValueError("The BRC pricing inputs differ from revision 22")
    jobs = sum(1 for _ in price_brc.jobs(project, market, dates, notes, risk, identity))
    if jobs != len(dates):
        raise ValueError("Incomplete BRC market and calibration history")
    pricing = output / "pricing"
    accrual_inputs = price_marks.prepare(project, pricing)
    evidence = output / "evidence"
    evidence.mkdir()
    for filename in ("marks.json", "candidate_marks.parquet"):
        shutil.copyfile(accrual / "evidence" / filename, evidence / filename)
    print(f"Rebuilding funded accounts from {jobs:,} BRC dates and "
          f"{accrual_inputs['jobs']:,} saved accrual valuations.")
    receipt = replay(project, pricing, evidence, output / "book")
    if any(v["differing_cells"] for v in receipt["compared"].values()):
        raise ValueError(f"Daily ledger differences. See {evidence / 'replay.json'}")
    daily = pd.read_parquet(evidence / "funded_histories.parquet").set_index(DAILY_KEY).sort_index()
    target = pd.read_parquet(brc / "evidence/funded_histories.parquet").set_index(DAILY_KEY).sort_index()
    pd.testing.assert_frame_equal(daily, target, check_exact=True)
    case = frozen["series"]
    main = daily.xs((case["composition"], case["basis"]), level=["composition", "basis"])
    if not main.index.is_unique or len(main) != 37490 or main.nav.isna().any():
        raise ValueError("Incomplete funded history")
    main.to_csv(output / "daily.csv")
    main.nav.unstack("series").to_csv(output / "nav.csv")
    summary = dict(scenario=case, wheel=identity["wheel"], saved_accrual_marks=accrual_inputs["jobs"],
                   brc_market_dates=jobs, frozen_files=frozen["files_verified"],
                   daily=receipt["compared"], accounting=receipt["accounting_mismatches"])
    (output / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Matched {len(main):,} main-case rows and all {len(daily):,} funded rows exactly.")


if __name__ == "__main__":
    rebuild(*map(Path, sys.argv[1:]))
