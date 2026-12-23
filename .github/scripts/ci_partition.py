"""Select disjoint Windows jobs from pytest's original slow regression collection.

Use after the existing -m, -k and --ignore filters. PDE, LSV and their replays took
about half the measured time. Keep RoughLogSV with the default group so unfamiliar
modules run automatically. Preserve pytest's item order within each process.
"""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest


PDE_MODULES = frozenset(
    {
        "test_accumulator_pde.py",
        "test_logsv_pde_pricer.py",
        "test_lsv_fixed_point.py",
        "test_lsv_jump_pde.py",
        "test_lsv_mc.py",
        "test_lsv_parametric.py",
        "test_lsv_production_stress.py",
        "test_pde_logsv.py",
        "test_pde_paper_replays.py",
    }
)
GROUPS = ("regressions", "regressions-pde")


def owner(nodeid: str) -> str:
    """Use the module name alone, even when a parameter contains a slash or filename."""
    module = PurePosixPath(nodeid.partition("::")[0]).name
    return "regressions-pde" if module in PDE_MODULES else "regressions"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--svm-group", choices=GROUPS, required=True, help="Windows regression group")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Partition the filtered inventory and report deselections through pytest."""
    group = config.getoption("--svm-group")
    selected, excluded = [], []
    for item in items:
        (selected if owner(item.nodeid) == group else excluded).append(item)
    if not selected or not excluded:
        raise pytest.UsageError(f"Empty Windows regression partition for {group}")
    config.hook.pytest_deselected(items=excluded)
    items[:] = selected
