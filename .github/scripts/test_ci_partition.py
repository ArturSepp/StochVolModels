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
from xml.etree import ElementTree as ET

import pytest

from ci_partition import GROUPS, owner
import ci_source as source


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
    command = step["run"].replace("${{ env.EVIDENCE_ARGS }}", "")
    args = shlex.split(command.split(" pytest ")[1])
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
    assert owner(f"{TESTS}/test_logsv_pde_pricer.py::test_case[new]") == "regressions-pde"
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
    assert job["env"]["PYTHONPATH"] == (
        "${{ inputs.revision == github.sha && (inputs.split_regressions || inputs.record_evidence) "
        "&& '.github/scripts' || '' }}"
    )
    assert predicate in options and "'-p ci_partition --svm-group={0}', matrix.case" in options
    assert "|| ''" in options
    bitcoin = steps["Run the full Bitcoin calibration case"]
    assert "!startsWith(matrix.case, 'regressions')" in bitcoin["if"]
    assert f"{BITCOIN}[$env:SVM_CALIBRATION_CASE]" in bitcoin["run"]


@pytest.mark.parametrize("failed", (*GROUPS, *MODES))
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

    assert "windows-numerical" in release["release-page"]["needs"]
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


def test_timing_artifacts_cover_the_selected_revision() -> None:
    """Both control and pilot retain evidence. Historical releases need no new plugin."""
    workflow_name = "windows-numerical"
    ci = jobs("ci")
    assert ci[workflow_name]["with"]["record_evidence"] == "true"
    assert "record_evidence" not in jobs("release")[workflow_name]["with"]
    shared = workflow(workflow_name)
    assert shared["on"]["workflow_call"]["inputs"]["record_evidence"]["default"] == "false"
    windows = shared["jobs"]["numerical"]
    assert windows["env"]["SVM_SOURCE_IDS"] == "pytest-ids.json"
    assert windows["env"]["EVIDENCE_ARGS"] == (
        "${{ inputs.record_evidence && inputs.revision == github.sha && '-p ci_source' || '' }}"
    )
    steps = {step.get("name"): step for step in windows["steps"]}
    for step in (steps["Run numerical regressions"], steps["Run the full Bitcoin calibration case"]):
        assert "${{ env.EVIDENCE_ARGS }}" in step["run"]
        assert "--durations=30 -o junit_family=xunit1 --junitxml=pytest-timings.xml" in step["run"]
    for job in [windows, ci["linux-slow-doc-examples"], ci["linux-source"], ci["windows-source"]]:
        upload = next(s for s in job["steps"] if s.get("name") == "Retain pytest timings")
        assert "!cancelled()" in upload["if"]
        assert "github.run_attempt" in upload["with"]["name"]
        assert upload["with"]["if-no-files-found"] == "error"
        paths = upload["with"]["path"].splitlines()
        assert {"pytest-ids.json", "pytest-report.json", "pytest-timings.xml"} <= set(paths)
        if job is not windows:
            step = next(s for s in job["steps"] if "-p ci_source" in s.get("run", ""))
            assert step["env"]["SVM_SOURCE_IDS"] == "pytest-ids.json"
            assert step["env"]["PYTHONPATH"] == ".github/scripts"


def test_timing_manifest_separates_collection_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run a small real matrix, including an import skip and a skipped parameter."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / ".github/scripts"))
    Path("test_absent.py").write_text(
        "import pytest\npytest.skip('module absent', allow_module_level=True)\n"
    )
    Path("test_lsv_mc.py").write_text(
        "def test_pde(record_property): record_property('error', 0.125)\n"
    )
    Path("test_new.py").write_text(
        "import pytest\n@pytest.mark.parametrize('x',[0,1])\n"
        "def test_new(x):\n    if not x: pytest.skip('optional')\n"
    )
    selections = {}
    outcomes = {}
    for group in ("original", *GROUPS):
        monkeypatch.setenv("SVM_SOURCE_IDS", f"{group}-ids.json")
        args = [] if group == "original" else ["-p", "ci_partition", f"--svm-group={group}"]
        subprocess.run([sys.executable, "-m", "pytest", "-p", "ci_source", *args], check=True)
        ids = json.loads(Path(f"{group}-ids.json").read_text())
        report = json.loads(Path(f"{group}-report.json").read_text())
        assert list(report["results"]) == ids
        assert report["collection_skips"] == {"test_absent.py": "Skipped: module absent"}
        selections[group] = ids
        outcomes[group] = report["results"]
    check_cover(selections["original"], [selections[g] for g in GROUPS])
    assert outcomes["original"] == outcomes[GROUPS[0]] | outcomes[GROUPS[1]]
    assert outcomes["original"]["test_lsv_mc.py::test_pde"]["properties"] == [["error", "0.125"]]
    case = outcomes["original"]["test_new.py::test_new[0]"]
    assert case["call"]["reason"] == "Skipped: optional"


def test_real_source_selections() -> None:
    """Use the real pytest filters, including new and reclassified examples."""
    original = collect(["-m", "not slow"])
    assert source.selection("control") == ["-m", "not slow"]
    assert source.selection("docs") == ["-m", "not slow", DOCS]
    assert source.selection("source") == ["-m", "not slow", f"--ignore={DOCS}"]
    parts = {name: collect(source.selection(name)) for name in ("docs", "source")}
    check_cover(original, list(parts.values()))
    source.verify_ids(original, parts)
    assert f"{DOCS}::test_every_inventoried_script_defines_cases" in parts["docs"]
    assert all(node.partition("::")[0] == DOCS for node in parts["docs"])
    source.check_inventory(ROOT)


def test_source_inventory_and_marker_changes(tmp_path: Path) -> None:
    """An omitted mapping could shrink both the control and its partitions."""
    script = "examples/docs/new.py"
    for name in (script, "examples/getting_started/quickstart.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    inventory = tmp_path / "scripts/docs_inventory.json"
    inventory.parent.mkdir()
    pages = {"start": {"example": "examples/getting_started/quickstart.py"}}
    inventory.write_text(json.dumps({"pages": pages}))
    with pytest.raises(ValueError, match="inventory"):
        source.check_inventory(tmp_path)
    pages["new"] = {"example": script}
    inventory.write_text(json.dumps({"pages": pages}))
    source.check_inventory(tmp_path)

    first, new = (f"{DOCS}::test_documentation_script_case[{c}]" for c in ("first", "new"))
    other = f"{TESTS}/test_new.py::test_case[{DOCS}]"
    source.verify_ids([first, other], {"docs": [first], "source": [other]})
    source.verify_ids([first, new, other], {"docs": [first, new], "source": [other]})
    for stale in ([first], [new, first], [first, first], [first, new, other], []):
        with pytest.raises(ValueError):
            source.verify_ids([first, new, other], {"docs": stale, "source": [other]})
    with pytest.raises(ValueError):
        source.verify_ids([first, other], {"docs": [first, new], "source": [other]})


@pytest.mark.parametrize("failed", ["docs", "source"])
def test_pilot_waits_for_both_children(failed: str) -> None:
    from threading import Barrier

    rendezvous = Barrier(2, timeout=10)
    finished = []

    def worker(group: str) -> None:
        rendezvous.wait()
        if group == failed:
            raise subprocess.CalledProcessError(1, group)
        finished.append(group)

    with pytest.raises(subprocess.CalledProcessError):
        source.run_groups(worker)
    assert finished == [group for group in ("source", "docs") if group != failed]


def test_pilot_rejects_incomplete_evidence(tmp_path: Path) -> None:
    report = tmp_path / "pytest.xml"
    with pytest.raises(FileNotFoundError):
        source.check_xml(report, 1)
    report.write_text("<testsuites>")
    with pytest.raises(ET.ParseError):
        source.check_xml(report, 1)
    report.write_text('<testsuites><testsuite tests="1"><testcase/></testsuite></testsuites>')
    source.check_xml(report, 1)
    with pytest.raises(ValueError):
        source.check_xml(report, 2)
    report.write_text(
        '<testsuites><testsuite tests="1"><testcase><failure/></testcase></testsuite></testsuites>'
    )
    with pytest.raises(ValueError):
        source.check_xml(report, 1)


def test_pilot_validates_raw_coverage(tmp_path: Path) -> None:
    from coverage import CoverageData

    path = tmp_path / "raw"
    with pytest.raises(FileNotFoundError):
        source.check_coverage(path, "sha:1:docs")
    data = CoverageData(basename=str(path))
    data.set_context("sha:1:docs")
    data.add_lines({str(ROOT / "src/stochvolmodels/__init__.py"): {1}})
    data.write()
    source.check_coverage(path, "sha:1:docs")
    for key in ("other:1:docs", "sha:2:docs", "sha:1:source"):
        with pytest.raises(ValueError):
            source.check_coverage(path, key)


def test_source_pilot_is_standalone_and_opt_in() -> None:
    ci = workflow("ci")
    assert ci["on"]["workflow_dispatch"]["inputs"]["split_source_tests"]["default"] == "false"
    assert "split_source_tests" not in ci["on"]["workflow_call"]["inputs"]
    assert "split_source_tests" not in jobs("required")["ci"]["with"]
    for name in ("linux-source", "windows-source"):
        steps = {s.get("name"): s for s in ci["jobs"][name]["steps"]}
        label = (
            "Run authoritative source tests with coverage"
            if name == "linux-source"
            else "Run fast source tests"
        )
        step = steps[label]
        assert step["env"]["SPLIT_SOURCE"] == (
            "${{ github.event_name == 'workflow_dispatch' && inputs.split_source_tests || false }}"
        )
        assert "python .github/scripts/ci_source.py" in step["run"]
        assert 'pytest -m "not slow"' in step["run"]
        upload = steps["Retain pytest timings"]
        assert "!cancelled()" in upload["if"]
        assert "source-timings" in upload["with"]["path"]
        assert upload["with"]["if-no-files-found"] == "error"
    for name, job in ci["jobs"].items():
        if name not in ("linux-source", "windows-source"):
            assert "ci_source.py" not in str(job)


def test_real_pilot_and_coverage_union(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither process can pass the combined coverage threshold on its own."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    for name in ("scripts", "examples/docs", "examples/getting_started", TESTS):
        Path(name).mkdir(parents=True)
    Path("pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath=["src"]\ntestpaths=["src/stochvolmodels/tests"]\n'
        '[tool.coverage.run]\nomit=["*/tests/*"]\n[tool.coverage.report]\nfail_under=100\n'
    )
    example = "examples/docs/new.py"
    Path(example).touch()
    Path("scripts/docs_inventory.json").write_text(
        json.dumps(
            {
                "pages": {
                    "a": {"example": example},
                    "b": {"example": "examples/getting_started/quickstart.py"},
                }
            }
        )
    )
    Path("src/stochvolmodels/__init__.py").write_text(
        "def pick(flag):\n    if flag:\n        return 1\n    return 2\n"
    )
    module = "from stochvolmodels import pick\n"
    Path(DOCS).write_text(module + "def test_docs():\n    assert pick(True) == 1\n")
    other = Path(TESTS) / "test_other.py"
    other.write_text(module + "def test_source():\n    assert pick(False) == 2\n")
    report = tmp_path / "coverage.json"
    source.run_split(tmp_path / "good", tmp_path / "cache", report)
    total = json.loads(report.read_text())["totals"]
    assert total["covered_lines"] == total["num_statements"] == 4
    with pytest.raises(FileExistsError):
        source.run_split(tmp_path / "good", tmp_path / "cache", report)
    other.write_text("def test_other():\n    assert False\n")
    with pytest.raises(subprocess.CalledProcessError):
        source.run_split(tmp_path / "failed", tmp_path / "cache", None)
    assert (tmp_path / "failed/docs.xml").is_file()
