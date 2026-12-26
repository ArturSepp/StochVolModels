"""Fixed-parameter density comparison for the IJTAF paper."""

from pathlib import Path

import pytest


@pytest.mark.repository_only
@pytest.mark.slow
def test_ijtaf_fixed_parameter_density_comparison(monkeypatch):
    """Replay the tracked paper cross-check on its original strike arrays."""
    root = Path(__file__).resolve().parents[4]
    if not (root / "papers/logsv_model_with_quadratic_drift_ijtaf_2023").is_dir():
        pytest.skip("The IJTAF replication is available in the source checkout")
    monkeypatch.syspath_prepend(str(root))
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
        run_checks,
    )

    spy, btc = run_checks.run_local(run_checks.Locals.DENSITY)
    assert spy["case"] == "published_spy_12d"
    assert sum(len(q["strikes"]) for q in btc["quotes"]) == 49
    assert all("difference_in_full_price_spreads" in q for q in btc["quotes"])
