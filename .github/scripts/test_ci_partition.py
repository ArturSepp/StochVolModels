"""Compare real pytest selections and exercise both consumers of the Windows matrix.

Fresh processes observe each environment's own collection-time skips. Compare complete
node IDs, including parameters, so equivalent counts cannot conceal a missing case.
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

from ci_partition import GROUPS, owner


ROOT = Path(__file__).resolve().parents[2]
TESTS = "src/stochvolmodels/tests"
DOCS = f"{TESTS}/test_docs_examples.py"
BITCOIN = f"{TESTS}/test_fourier_calibration.py::test_bitcoin_calibration_cost_comparison"
MODES = ["legacy", "controlled", "gradient", "params5-controlled", "params5-gradient"]


def workflow(name: str) -> dict:
    import yaml

    path = ROOT / ".github/workflows" / f"{name}.yml"
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def jobs(name: str) -> dict:
    return workflow(name)["jobs"]


def collect(args: list[str], group: str | None = None) -> list[str]:
    """Collect IDs from pytest without executing test bodies or inheriting local options."""
    env = dict(os.environ, PYTHONPATH=".github/scripts", PYTEST_ADDOPTS="")
    if group:
        env["PYTEST_ADDOPTS"] = f"-p ci_partition --svm-group={group}"
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only"]
    result = subprocess.run(
        [*cmd, "-o", "addopts=", "-q", *args], cwd=ROOT, env=env, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    ids = [line for line in lines if line.startswith(TESTS + "/") and "::" in line]
    assert ids
    return ids


def check_cover(expected: list[str], parts: list[list[str]]) -> None:
    """Reject empty, missing, unexpected and multiply assigned cases."""
    assert expected and all(parts)
    counts = Counter(node for part in parts for node in part)
    assert counts == Counter(expected)
    assert all(count == 1 for count in counts.values())


def test_actual_partitions_and_slow_assignments() -> None:
    baseline = collect(
        ["-m", "slow", f"--ignore={DOCS}", "-k", "not test_bitcoin_calibration_cost_comparison"]
    )
    steps = jobs("windows-numerical")["numerical"]["steps"]
    step = next(s for s in steps if s.get("name") == "Run numerical regressions")
    # Keep all selection arguments from the actual job. Omit reporting options.
    args = shlex.split(step["run"].split(" pytest ")[1])
    selection = [arg for arg in args if not arg.startswith(("-v", "--junitxml=", "--durations="))]
    parts = [collect(selection, group) for group in GROUPS]
    check_cover(baseline, parts)
    for group, part in zip(GROUPS, parts, strict=True):
        assert part == [node for node in baseline if owner(node) == group]

    examples = jobs("ci")["linux-slow-doc-examples"]["strategy"]["matrix"]["case"]
    docs = [f"{DOCS}::test_documentation_script_case[{case}]" for case in examples]
    calibrations = [f"{BITCOIN}[{mode}]" for mode in MODES]
    check_cover(collect(["-m", "slow"]), [*parts, docs, calibrations])


@pytest.mark.parametrize(
    "parts",
    [
        [["a"], ["b"]],
        [["a", "b"], ["b", "c"]],
        [["a", "b"], ["c", "new"]],
        [["a", "b", "c"], []],
    ],
)
def test_invalid_assignment_fails(parts: list[list[str]]) -> None:
    with pytest.raises(AssertionError):
        check_cover(["a", "b", "c"], parts)


def test_module_ownership_and_new_cases() -> None:
    assert owner(f"{TESTS}/test_pde_paper_replays.py::test_case[new]") == "regressions-pde"
    assert owner(f"{TESTS}/test_lsv_mc.py::test_case[other.py]") == "regressions-pde"
    assert owner(f"{TESTS}/test_rough_logsv_kernel_fit.py::test_fit") == "regressions"
    assert owner(f"{TESTS}/test_new.py::test_case[x/test_lsv_mc.py]") == "regressions"


def test_matrix_and_revision_fallback() -> None:
    """Dispatched historical tags must not have to contain a later selector plugin."""
    job = jobs("windows-numerical")["numerical"]
    strategy = job["strategy"]
    assert strategy["fail-fast"] == "false"
    matrix = strategy["matrix"]
    assert matrix["case"] == ["regressions", *MODES]
    predicate = "inputs.split_regressions && inputs.revision == github.sha"
    manual = workflow("ci")["on"]["workflow_dispatch"]["inputs"]
    reusable = workflow("windows-numerical")["on"]["workflow_call"]["inputs"]
    assert manual["split_windows_regressions"]["default"] == "false"
    assert reusable["split_regressions"]["default"] == "false"
    with_args = jobs("ci")["windows-numerical"]["with"]
    # A manual Required checks call inherits workflow_dispatch but not the
    # standalone CI pilot input. Never forward an empty string to the Boolean input.
    assert with_args["split_regressions"] == (
        "${{ github.event_name == 'workflow_dispatch' && "
        "inputs.split_windows_regressions || false }}"
    )
    assert "split_regressions" not in jobs("release")["windows-numerical"]["with"]
    assert predicate in matrix["include"]
    same, different = map(json.loads, re.findall(r"'([^']+)'", matrix["include"]))
    assert same == [{"case": "regressions-pde"}] and different == []
    assert job["steps"][0]["with"]["ref"] == "${{ inputs.revision }}"
    steps = {s.get("name"): s for s in job["steps"]}
    regression = steps["Run numerical regressions"]
    assert regression["if"] == "startsWith(matrix.case, 'regressions')"
    options = regression["env"]["PYTEST_ADDOPTS"]
    assert predicate in regression["env"]["PYTHONPATH"]
    assert predicate in options and "'-p ci_partition --svm-group={0}', matrix.case" in options
    assert "|| ''" in options
    bitcoin = steps["Run the full Bitcoin calibration case"]
    assert "!startsWith(matrix.case, 'regressions')" in bitcoin["if"]
    assert f"{BITCOIN}[$env:SVM_CALIBRATION_CASE]" in bitcoin["run"]


@pytest.mark.parametrize("failed", GROUPS)
def test_failed_partition_blocks_required_checks_and_publication(failed: str) -> None:
    """Propagate the matrix failure through both reusable workflow callers."""
    ci, release, required = jobs("ci"), jobs("release"), jobs("required")
    for caller, revision in ((ci, "github.sha"), (release, "needs.validate.outputs.sha")):
        job = caller["windows-numerical"]
        assert job["uses"] == "./.github/workflows/windows-numerical.yml"
        assert job["with"]["revision"] == "${{ " + revision + " }}"
        assert "continue-on-error" not in job
    assert release["validate"]["outputs"]["sha"] == "${{ steps.identity.outputs.sha }}"
    assert release["windows-numerical"]["needs"] == "validate"
    assert "continue-on-error" not in jobs("windows-numerical")["numerical"]

    results = {case: "failure" if case == failed else "success" for case in (*GROUPS, *MODES)}
    numerical = "success" if set(results.values()) == {"success"} else "failure"
    publish = release["publish"]
    assert publish["if"] == "needs.validate.outputs.publish == 'true'"
    # Without a status override GitHub requires every dependency to succeed.
    upstream = {"validate": "success", "windows-numerical": numerical}
    assert not all(upstream[dep] == "success" for dep in publish["needs"])
    assert "needs.windows-numerical.result == 'success'" in release["release-page"]["if"]

    assert required["ci"]["uses"] == "./.github/workflows/ci.yml"
    needs = {dep: {"result": "success"} for dep in required["required"]["needs"]}
    needs["preflight"]["outputs"] = {"dependencies": "true"}
    assert "ci" in needs and "continue-on-error" not in required["ci"]
    needs["ci"]["result"] = numerical
    gate = subprocess.run(
        [sys.executable, ".github/oss_checks.py", "gate"],
        cwd=ROOT,
        env=dict(os.environ, OSS_NEEDS=json.dumps(needs)),
        text=True,
        capture_output=True,
    )
    assert gate.returncode != 0 and "ci: failure" in gate.stderr + gate.stdout
