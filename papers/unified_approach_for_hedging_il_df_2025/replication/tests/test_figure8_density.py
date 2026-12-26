"""Repository-only regressions for the stochastic-volatility paper PDE replays."""

import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[4]
pytestmark = [
    pytest.mark.repository_only,
    pytest.mark.slow,
    pytest.mark.skipif(not (ROOT / "papers").is_dir(), reason="requires the paper checkout"),
]


def test_figure8_density_replay(monkeypatch):
    monkeypatch.syspath_prepend(
        str(ROOT / "papers/unified_approach_for_hedging_il_df_2025/replication")
    )
    from figure8_density import compare_figure8

    from verify_replication import quadrature

    report = compare_figure8(quadrature)
    assert len(report["log_range"]) == 19 and len(report["strikes_over_forward"]) == 31
    assert [case["params"]["volvol"] for case in report["cases"]] == [1.0, 2.0, 3.0]
    for case in report["cases"]:
        for name in ("coarse", "fine", "time_refined", "wide_domain"):
            assert len(case["grids"][name]["protection_apr"]) == 19
            assert len(case["grids"][name]["implied_vols"]) == 31
        assert np.all(np.asarray(case["grids"]["fine"]["protection_apr"]) > 0.0)
    json.dumps(report, allow_nan=False)
