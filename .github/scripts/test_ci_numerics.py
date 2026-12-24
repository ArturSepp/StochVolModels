"""Regression checks for isolated numerical comparisons with the real pytest reporter.

The paired diagnostic must fail on any change of selection, outcome, environment or
recorded number. The deliberate BLAS sensitivity probe still checks every outcome.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

import ci_numerics as diag
import ci_source

DOC = ci_source.DOCS + "::test_example[price]"
SOURCE = "src/stochvolmodels/tests/test_pde_unsplit.py::test_refinement[0.0]"


def sample(nodes: list[str]) -> dict:
    return {
        "ids": nodes,
        "results": {
            k: dict(
                setup={"outcome": "passed"},
                call={"outcome": "passed"},
                teardown={"outcome": "passed"},
                properties=[["price", "1.000000000000001"]],
            )
            for k in nodes
        },
        "skips": {"optional.py": "optional import missing"},
        "warnings": [],
        "runtime": {"cpu": "example", "blas": {"numpy": {"threads": 1}, "scipy": {"threads": 1}}},
        "coverage": {"file.py": [[1, 2], [3], []]},
    }


@pytest.mark.parametrize(
    "key", ["ids", "number", "skip", "failure", "backend", "coverage", "warning", "missing"]
)
def test_exact_comparison_fails_closed(key: str) -> None:
    first = sample([DOC, SOURCE])
    other = deepcopy(first)
    row = other["results"][SOURCE]
    if key == "ids":
        other["ids"].reverse()
    if key == "number":
        row["properties"][0][1] = "1.000000000000002"
    if key == "skip":
        other["skips"].clear()
    if key == "failure":
        row["call"]["outcome"] = "failed"
    if key == "backend":
        other["runtime"]["blas"]["numpy"]["threads"] = 4
    if key == "coverage":
        other["coverage"]["file.py"] = [[1, 3], [2], []]
    if key == "warning":
        other["warnings"].append([SOURCE, "UserWarning", "new warning"])
    if key == "missing":
        del other["results"][SOURCE]
    with pytest.raises(ValueError):
        diag.compare(first, other, split=True)
    diag.compare(first, deepcopy(first), split=True)


def test_probe_only_varies_blas_threads_and_reports_every_delta() -> None:
    x = sample([SOURCE])
    y = deepcopy(x)
    for lib in y["runtime"]["blas"].values():
        lib["threads"] = 4
    y["results"][SOURCE]["properties"][0][1] = "1.0"
    assert diag.compare(x, y, split=False, probe=True) == [SOURCE]
    y["runtime"]["cpu"] = "different"
    with pytest.raises(ValueError):
        diag.compare(x, y, split=False, probe=True)
    y["runtime"]["cpu"] = "example"
    y["results"][SOURCE]["call"]["outcome"] = "failed"
    with pytest.raises(ValueError):
        diag.compare(x, y, split=False, probe=True)


def test_windows_partition_preserves_each_group_order() -> None:
    slow = "src/stochvolmodels/tests/test_lsv_mc.py::test_replay"
    other = SOURCE + "-other"
    expected = [SOURCE, slow, other]
    parts = {"regressions": [SOURCE, other], "regressions-pde": [slow]}
    diag.verify_selection(expected, parts, slow=True)
    for bad in ([], [other, SOURCE], [SOURCE, slow, other], [SOURCE, SOURCE]):
        with pytest.raises(ValueError):
            diag.verify_selection(expected, dict(parts, regressions=bad), slow=True)


def test_runtime_probe_reads_both_loaded_blas_libraries() -> None:
    info = diag.runtime()
    assert info["cpu"] and info["features"] and info["numba_threads"] > 0
    assert set(info["blas"]) == {"numpy", "scipy"}
    for lib in info["blas"].values():
        assert lib["kernel"] and lib["threads"] >= 1 and len(lib["sha256"]) == 64


def test_branch_only_and_single_install() -> None:
    import yaml

    repo = Path(__file__).resolve().parents[2]
    wf = yaml.load(
        (repo / ".github/workflows/numerical-diagnostics.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert wf["on"] == {"push": {"branches": ["diagnostics/p7-same-runner-*"]}}
    assert wf["permissions"] == {"contents": "read"}
    job = wf["jobs"]["compare"]
    assert job["strategy"]["fail-fast"] == "false"
    assert {x["profile"] for x in job["strategy"]["matrix"]["include"]} == {
        "windows-source",
        "linux-source",
        "windows-regressions",
    }
    steps = job["steps"]
    inventory = json.loads((repo / ".github/oss-checks.json").read_text())["workflow_inventory"]
    assert [s.get("name", s.get("uses")) for s in steps] == inventory["numerical-diagnostics"][
        "compare"
    ]
    assert sum("uv sync --locked" in s.get("run", "") for s in steps) == 1
    assert all("continue-on-error" not in s for s in steps)
    assert steps[-1]["if"] == "${{ !cancelled() }}"


def test_report_requires_both_blas_and_correct_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Consume the on-disk evidence format and reject a stale artifact or missing backend."""
    for k in ("GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
        monkeypatch.setenv(k, "1")
    row = sample([SOURCE])
    info = row["runtime"] | {"numba_threads": 1}
    report = dict(
        revision="1", run="1", attempt="1", results=row["results"], collection_skips={}, warnings=[]
    )
    (tmp_path / "all.xml").write_text(
        '<testsuites><testsuite tests="1"><testcase time="1"/></testsuite></testsuites>'
    )
    diag.store(tmp_path / "all.json", [SOURCE])
    for backend, attempt, valid in (
        ({}, "1", False),
        (info["blas"], "2", False),
        (info["blas"], "1", True),
    ):
        (tmp_path / "all-runtime.json").write_text(json.dumps(info | {"blas": backend}))
        (tmp_path / "all-report.json").write_text(json.dumps(report | {"attempt": attempt}))
        if valid:
            assert diag.read_worker(tmp_path, "all", 1)["ids"] == [SOURCE]
        else:
            with pytest.raises(ValueError):
                diag.read_worker(tmp_path, "all", 1)


def test_probe_does_not_accept_missing_values() -> None:
    x = sample([SOURCE])
    y = deepcopy(x)
    for lib in y["runtime"]["blas"].values():
        lib["threads"] = 4
    y["results"][SOURCE]["properties"].clear()
    with pytest.raises(ValueError):
        diag.compare(x, y, split=False, probe=True)


def test_comparison_failure_retains_later_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A bad split fails the job after saving the reverse order and thread experiment."""
    visits = []
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setattr(diag, "inputs", lambda: {"profile": "windows-source"})

    def execute(folder: Path, **kwargs) -> dict:
        assert diag.os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
        visits.append(folder.name)
        row = sample([DOC, SOURCE])
        if folder.name == "four-threads":
            assert kwargs["threads"] == 4 and not kwargs["split"]
            for lib in row["runtime"]["blas"].values():
                lib["threads"] = 4
            row["results"][DOC]["properties"][0][1] = "2.0"
        if folder.name == "split-1":
            row["results"][SOURCE]["properties"][0][1] = "1.0"
        return row

    monkeypatch.setattr(diag, "execute", execute)
    monkeypatch.setattr(diag.os, "environ", diag.os.environ.copy())
    with pytest.raises(ValueError, match="Comparison failed"):
        diag.run_local(diag.Locals.COMPARE)
    assert visits == ["control-1", "split-1", "split-2", "control-2", "four-threads"]
    summary = json.loads((tmp_path / "svm-paired/comparison.json").read_text())
    assert list(summary["failures"]) == ["split-1"]
    assert summary["changed_with_blas_threads"] == [DOC]
