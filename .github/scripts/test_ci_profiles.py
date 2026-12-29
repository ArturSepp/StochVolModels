"""Test SVM event selection, offline compatibility installs and publication prerequisites.

Use the actual workflow inputs and matrix producer. Simulated prior run records
never authorize skipping work. Resolver and release tests make no network requests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess
from types import SimpleNamespace

import pytest

import ci_profiles as profiles
from ci_routes import COMPONENTS


ROOT = Path(__file__).resolve().parents[2]
LOCKED = {"3.11", "3.12", "3.13", "3.14"}
LIVE = LOCKED - {"3.12"}
DAILY = "37 3 * * 1-6"
WEEKLY = "37 3 * * 0"
PLATFORMS = {
    "linux-pde-reference",
    "windows-source",
    "windows-numerical",
    "linux-slow-doc-examples",
    "macos-source-smoke",
    "wheel",
}


def workflow(name: str) -> dict:
    import yaml

    path = ROOT / ".github/workflows" / f"{name}.yml"
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def defaults(trigger: str) -> dict:
    options = workflow("ci")["on"][trigger]["inputs"]
    assert all(o["type"] == "boolean" for o in options.values())
    return {k: v["default"] == "true" for k, v in options.items()}


@pytest.mark.parametrize(
    "profile, expected",
    [
        ("pull_request", 0), ("manual", 0), ("manual-full", 0),
        (DAILY, 0), (WEEKLY, 0), ("standalone", 1),
    ],
)
def test_macos_profile(profile: str, expected: int) -> None:
    """Schedules and Required omit macOS. A standalone dispatch keeps source tests."""
    ci = workflow("ci")
    caller = workflow("required")["jobs"]["ci"]
    assert caller["uses"] == "./.github/workflows/ci.yml"
    assert "macos_quickstart" not in caller["with"]
    assert not defaults("workflow_call")["macos_quickstart"]
    assert defaults("workflow_dispatch")["macos_source"]
    mac = ci["jobs"]["macos-source-smoke"]
    assert mac["if"] == (
        "inputs.macos_only || "
        "(inputs.locked_verification && (inputs.macos_quickstart || inputs.macos_source))"
    )
    scheduled = profile in {s["cron"] for s in ci["on"]["schedule"]}
    trigger = "workflow_dispatch" if profile == "standalone" else "workflow_call"
    inputs = {} if scheduled else defaults(trigger)
    enabled = inputs.get("macos_only", False) or (
        inputs.get("locked_verification", False)
        and (inputs.get("macos_quickstart", False) or inputs.get("macos_source", False))
    )
    assert int(enabled) == expected
    for name in (
        "ci", "examples", "required", "windows-numerical", "docs", "static", "replication", "audit"
    ):
        for job in workflow(name)["jobs"].values():
            if job != mac:
                assert "macos" not in job.get("runs-on", "")
                assert "macos" not in str(job.get("strategy", {}))
    assert mac["runs-on"] == "macos-latest" and "continue-on-error" not in mac
    steps = {step.get("name"): step for step in mac["steps"]}
    assert all("continue-on-error" not in step for step in mac["steps"])
    for label in (
        "Sync core environment", "Validate Colab mirror", "Run canonical offline example"
    ):
        assert steps[label]["if"] == "inputs.macos_only || inputs.macos_quickstart"
    assert "examples/getting_started/quickstart.py" in steps["Run canonical offline example"]["run"]
    assert 'pytest -m "not slow"' in steps["Run fast source tests"]["run"]
    assert "!cancelled()" in steps["Run fast source tests"]["if"]


def test_weekly_macos_workflow() -> None:
    """The weekly and manual caller runs only the shared macOS job."""
    weekly = workflow("macos")
    assert set(weekly["on"]) == {"schedule", "workflow_dispatch"}
    assert weekly["on"]["schedule"] == [{"cron": "17 6 * * 0"}]
    assert weekly["jobs"] == {
        "macos": {"uses": "./.github/workflows/ci.yml", "with": {"macos_only": "true"}}
    }
    assert defaults("workflow_call")["macos_only"] is False
    assert "macos_only" not in defaults("workflow_dispatch")
    assert "macos_only" not in workflow("required")["jobs"]["ci"]["with"]
    ci = workflow("ci")
    assert ci["jobs"]["macos-source-smoke"]["runs-on"] == "macos-latest"
    for name in ("ci", "required", "release"):
        assert "macos.yml" not in json.dumps(workflow(name))
    for name, job in ci["jobs"].items():
        if name != "macos-source-smoke":
            assert job["if"].startswith("${{ !inputs.macos_only ")


@pytest.mark.parametrize("trigger", ["workflow_call", "workflow_dispatch"])
def test_split_defaults(trigger: str) -> None:
    options = defaults(trigger)
    for key in ("split_source_tests", "split_research_floor", "split_windows_regressions"):
        assert options.get(key) is True
        assert key not in workflow("required")["jobs"]["ci"]["with"]
    assert workflow("windows-numerical")["on"]["workflow_call"]["inputs"][
        "split_regressions"
    ]["default"] == "true"


@pytest.mark.parametrize(
    "name",
    [
        "ci", "docs", "examples", "joss-paper", "release", "replication", "required",
        "windows-numerical", "macos",
    ],
)
def test_one_numerical_thread(name: str) -> None:
    definition = workflow(name)
    for library in ("OPENBLAS", "OMP", "MKL", "NUMBA", "NUMEXPR"):
        key = library + "_NUM_THREADS"
        assert definition["env"].get(key) == "1"
        for job in definition["jobs"].values():
            for scope in (job, *job.get("steps", [])):
                assert scope.get("env", {}).get(key, "1") == "1"


def test_workflow_inventory_matches_steps_and_callers() -> None:
    settings = json.loads((ROOT / ".github/oss-checks.json").read_text(encoding="utf-8"))
    for name, inventory in settings["workflow_inventory"].items():
        jobs = workflow(name)["jobs"]
        assert inventory == {
            key: [job["uses"]] if "uses" in job else [
                step.get("name", step.get("uses")) for step in job["steps"]
            ]
            for key, job in jobs.items()
        }, name


@pytest.fixture
def outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    matrix, summary = tmp_path / "outputs", tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(matrix))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    return matrix, summary


def selected(output: Path) -> set[tuple[str, str]]:
    if not output.exists():
        return set()
    name, data = output.read_text(encoding="utf-8").strip().split("=", 1)
    assert name == "sources"
    rows = json.loads(data)["include"]
    pairs = {(r["profile"], r["python-version"]) for r in rows}
    assert len(rows) == len(pairs)
    return pairs


@pytest.mark.parametrize(
    ("locked", "live", "floors"),
    [
        (True, False, False),
        (True, False, True),
        (False, True, False),
        (False, False, True),
        (False, True, True),
        (True, True, False),
        (True, True, True),
    ],
)
def test_manual_profiles(
    outputs: tuple[Path, Path], locked: bool, live: bool, floors: bool
) -> None:
    options = defaults("workflow_dispatch")
    assert options == dict(
        locked_verification=True,
        live_dependencies=False,
        lowest_direct=True,
        macos_source=True,
        split_windows_regressions=True,
        split_source_tests=True,
        split_research_floor=True,
    )
    options.update(locked_verification=locked, live_dependencies=live, lowest_direct=floors)
    profiles.plan("workflow_dispatch", {}, options)
    matrix, summary = outputs
    expected = {("locked", v) for v in LOCKED if locked} | {("live", v) for v in LIVE if live}
    assert selected(matrix) == expected
    report = summary.read_text(encoding="utf-8")
    assert ("fresh pip wheel" in report) == locked
    assert report.count("lowest-direct 3.11") == (2 if floors else 0)


@pytest.mark.parametrize(
    ("event", "full"),
    [
        ("pull_request", False),
        ("workflow_dispatch", False),
        ("workflow_dispatch", True),
    ],
)
def test_required_profiles(outputs: tuple[Path, Path], event: str, full: bool) -> None:
    caller = workflow("required")
    assert caller["on"]["workflow_dispatch"]["inputs"]["full_profile"]["default"] == "false"
    assert caller["jobs"]["ci"]["with"] == {
        "locked_verification": "true",
        "live_dependencies": (
            "${{ github.event_name == 'workflow_dispatch' && inputs.full_profile }}"
        ),
        "lowest_direct": "${{ github.event_name == 'workflow_dispatch' }}",
    }
    assert "ci" in caller["jobs"]["required"]["needs"]
    assert "audit" in caller["jobs"]["required"]["needs"]
    options = defaults("workflow_call")
    assert options["locked_verification"] and not options["live_dependencies"]
    options.update(live_dependencies=full, lowest_direct=event == "workflow_dispatch")
    profiles.plan(event, {}, options)
    assert selected(outputs[0]) == (
        {("locked", v) for v in LOCKED} | {("live", v) for v in LIVE if full}
    )
    assert ("lowest-direct" in outputs[1].read_text()) == (event == "workflow_dispatch")


@pytest.mark.parametrize(
    ("event", "flags"),
    [
        ("workflow_dispatch", {}),
        ("workflow_dispatch", {"lowest_direct": True, "split_research_floor": "false"}),
        ("workflow_dispatch", {"locked_verification": True, "split_research_floor": 1}),
        ("schedule", {"split_research_floor": "true"}),
        ("workflow_dispatch", {"live_dependencies": "false"}),
        ("workflow_dispatch", {"lowest_direct": True, "split_windows_regressions": "true"}),
        ("workflow_dispatch", {"live_dependencies": True, "split_source_tests": "true"}),
        ("workflow_dispatch", {"live_dependencies": True, "macos_quickstart": True}),
        ("pull_request", {"locked_verification": True, "live_dependencies": True}),
        ("pull_request", {"locked_verification": True, "lowest_direct": True}),
        ("pull_request", {"live_dependencies": True}),
    ],
)
def test_invalid_requests(outputs: tuple[Path, Path], event: str, flags: dict) -> None:
    options = dict(locked_verification=False, live_dependencies=False, lowest_direct=False)
    with pytest.raises(ValueError):
        profiles.plan(event, {}, options | flags)
    assert not outputs[0].exists()


@pytest.fixture
def prior() -> dict:
    return dict(
        source_run=100,
        status="success",
        sha="a" * 40,
        platform="Linux",
        architecture="x86_64",
        python="3.12.14",
        lock="b" * 64,
        extras="research",
        installer="uv 0.14.0",
        workflow="ci.yml",
        definition="c" * 64,
        fixtures="d" * 64,
        coverage="full",
        age_hours=1,
        trusted=True,
    )


@pytest.mark.parametrize(
    "difference",
    [
        None,
        {},
        {"age_hours": 72},
        {"status": "failure"},
        {"trusted": False},
        {"sha": "e" * 40},
        {"architecture": "arm64"},
        {"platform": "macOS"},
        {"lock": "f" * 64},
        {"python": "3.13"},
        {"installer": "uv 0.12.0"},
        {"extras": "core"},
        {"definition": "e" * 64},
        {"fixtures": "f" * 64},
        {"coverage": "partial"},
        {"source_run": None},
        {"workflow": "pull_request"},
    ],
)
def test_schedule_never_trusts_prior_evidence(
    outputs: tuple[Path, Path], prior: dict, difference: dict | None
) -> None:
    # Even a matching prior run is advisory while the reuse window is zero.
    payload = {"schedule": DAILY}
    if difference is not None:
        payload["evidence"] = prior | difference
    profiles.plan("schedule", payload, {})
    assert selected(outputs[0]) == {("locked", "3.12")} | {("live", v) for v in LIVE}
    summary = outputs[1].read_text()
    assert "maximum age 0 h" in summary and "fresh pip wheel" in summary
    assert "lowest-direct 3.11 core" in summary and "lowest-direct 3.11 research" in summary


@pytest.mark.parametrize("cron", [WEEKLY, "unknown"])
def test_unconditional_backstop(outputs: tuple[Path, Path], cron: str) -> None:
    profiles.plan("schedule", {"schedule": cron}, {})
    assert selected(outputs[0]) == ({("locked", v) for v in LOCKED} | {("live", v) for v in LIVE})
    summary = outputs[1].read_text()
    assert "full backstop" in summary and summary.count("lowest-direct 3.11") == 2


def test_scheduler_and_profiles_are_wired_to_the_gate() -> None:
    ci = workflow("ci")
    assert ci["on"]["schedule"] == [{"cron": DAILY}, {"cron": WEEKLY}]
    assert "concurrency" not in ci
    jobs = ci["jobs"]
    assert (
        set(jobs)
        == COMPONENTS["ci"]
        == PLATFORMS | {"linux-source", "stack-policy", "lowest-dependencies"}
    )
    outputs = ci["on"]["workflow_call"]["outputs"]
    assert outputs["job_results"]["value"] == (
        "${{ inputs.macos_quickstart && toJSON(jobs) || '' }}"
    )
    assert outputs["job_results_without_macos"]["value"] == (
        "${{ !inputs.macos_quickstart && toJSON(jobs) || '' }}"
    )
    for job in PLATFORMS - {"macos-source-smoke"}:
        assert jobs[job]["if"] == (
            "${{ !inputs.macos_only && (github.event_name == 'schedule' || "
            "inputs.locked_verification) }}"
        )
    stack = jobs["stack-policy"]
    assert stack["if"] == "${{ !inputs.macos_only }}"
    assert stack["outputs"]["sources"] == "${{ steps.profiles.outputs.sources }}"
    step = next(s for s in stack["steps"] if s.get("id") == "profiles")
    assert step["env"]["PROFILE_INPUTS"] == "${{ toJSON(inputs) }}"
    assert step["run"].endswith("ci_profiles.py plan")
    source = jobs["linux-source"]
    assert source["needs"] == "stack-policy"
    assert source["if"] == (
        "${{ !inputs.macos_only && !cancelled() && (github.event_name == 'schedule' || "
        "inputs.locked_verification || inputs.live_dependencies) }}"
    )
    assert source["strategy"]["matrix"] == "${{ fromJSON(needs.stack-policy.outputs.sources) }}"
    assert source["strategy"]["fail-fast"] == "false"
    steps = {s.get("name"): s for s in source["steps"]}
    primary = steps["Sync locked primary environment"]
    assert primary["if"] == "matrix.python-version == '3.12'"
    assert "--group test --extra research --locked" in primary["run"]
    assert "matrix.profile" in steps["Retain pytest timings"]["with"]["name"]
    for label in (
        "Run authoritative source tests with coverage",
        "Verify portable PDE fixtures and Black prices",
        "Enforce stable coverage scope",
    ):
        assert steps[label]["if"] == "matrix.python-version == '3.12'"
    other = steps["Sync the selected Linux test environment"]
    assert other["if"] == "matrix.python-version != '3.12'"
    assert "matrix.profile" in other["run"] and "env.LIVE_UPGRADE_ARGS" in other["run"]
    assert "uv sync --group test --locked" in other["run"]
    assert "RUNNER_TEMP" in steps["Isolate live resolution"]["run"]
    floor = jobs["lowest-dependencies"]
    assert floor["if"] == (
        "${{ !inputs.macos_only && (github.event_name == 'schedule' || inputs.lowest_direct) }}"
    )
    assert floor["strategy"]["matrix"]["extras"] == ["", "--extra research"]
    scripts = "\n".join(s.get("run", "") for s in floor["steps"])
    for command in (
        "--python 3.11 --resolution lowest-direct",
        "env.LIVE_UPGRADE_ARGS",
        "matrix.extras",
        "uv pip freeze",
        "--check-root",
        "ci_profiles.py floor",
    ):
        assert command in scripts
    wheel = "\n".join(s.get("run", "") for s in jobs["wheel"]["steps"])
    for command in (
        "uv build --sdist",
        "pip install dist/*.whl",
        "pip check",
        "record fresh-pip-core",
        "--pyargs stochvolmodels",
        "check_sdist_contents.py",
        "check_wheel_contents.py",
    ):
        assert command in wheel


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("extra", [None, "", "--extra research"])
def test_resolver_preserves_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: str | None, fail: bool
) -> None:
    args = shlex.split(workflow("ci")["env"]["LIVE_UPGRADE_ARGS"])
    assert args == ["--upgrade", "--upgrade-package", "fonttools!=4.69.0"]
    if extra is not None:
        args += ["--python", "3.11", "--resolution", "lowest-direct", *shlex.split(extra)]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "simulated"))
    lock = tmp_path / "uv.lock"
    original = b"original\r\n"
    lock.write_bytes(original)
    calls = []

    def fake_sync(cmd: list[str], *, check: bool) -> None:
        calls.append(cmd)
        assert check
        lock.write_bytes(b"experimental")
        if fail:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fake_sync)
    monkeypatch.setattr(profiles.sys, "argv", ["ci_profiles.py", "resolve", *args])
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            profiles.main()
    else:
        profiles.main()
    assert calls == [["uv", "sync", "--group", "test", *args]]
    assert lock.read_bytes() == original
    if extra is not None:
        resolution = json.loads((profiles.FLOOR / "resolution.json").read_text())
        assert resolution["passed"] is not fail and resolution["seconds"] >= 0
        with pytest.raises(FileExistsError):
            profiles.main()
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path.parent))
    with pytest.raises(ValueError):
        profiles.resolve(args)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "profile", ["locked-test-research", "lowest-direct-core", "live-test", "fresh-pip-core"]
)
def test_version_report(
    outputs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    root = outputs[0].parent
    monkeypatch.chdir(root)
    Path("floor-timings").mkdir()
    (root / "uv.lock").write_bytes(b"original")
    for name, value in dict(
        GITHUB_WORKSPACE=str(root), GITHUB_RUN_ATTEMPT="1", GITHUB_RUN_ID="123", GITHUB_SHA="a" * 40
    ).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "uv 0.14.0")
    monkeypatch.setattr(profiles.metadata, "version", lambda _: "26.2.1")
    package = SimpleNamespace(name="numpy", version="2.0.0", origin="sensitive")
    monkeypatch.setattr(profiles.metadata, "distributions", lambda: [package])
    profiles.record(profile)
    report = outputs[1].read_text(encoding="utf-8")
    installer = "pip 26.2.1" if profile == "fresh-pip-core" else "uv 0.14.0"
    for token in [
        profile,
        platform.machine(),
        platform.system(),
        platform.python_version(),
        hashlib.sha256(b"original").hexdigest(),
        installer,
        "numpy==2.0.0",
        "a" * 40,
    ]:
        assert token in report
    assert "sensitive" not in report and str(root) not in report


@pytest.mark.parametrize("fail", [True, False])
def test_timed_root_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    monkeypatch.setattr(profiles, "FLOOR", tmp_path)
    monkeypatch.setattr(profiles.sys, "argv", ["ci_profiles.py", "--check-root"])

    def probe(cmd: list[str], *, check: bool) -> None:
        assert check and cmd == [
            profiles.sys.executable,
            ".github/scripts/check_stack_imports.py",
            "--check-root",
        ]
        if fail:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", probe)
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            profiles.main()
    else:
        profiles.main()
    assert json.loads((tmp_path / "probe.json").read_text())["passed"] is not fail


def test_junit_times_replay_on_newer_interpreters() -> None:
    """Reconstruct the left-to-right accumulation used by the Python 3.11 floors."""
    from xml.etree import ElementTree as ET

    rows = [ET.Element("testcase", time="0.1") for _ in range(10)]
    expected = 0.0
    for row in rows:
        expected += float(row.attrib["time"])
    assert profiles.junit_seconds(rows) == expected


def test_floor_repeats_only_matching_collection_warnings() -> None:
    """A separate docs process can initialize plotting again at the first example."""
    from ci_source import DOCS

    original = ["", "PyparsingDeprecationWarning", "deprecated method"]
    repeat = [DOCS + "::test_example", *original[1:]]
    profiles.compare_warnings([original], [original, repeat], True)
    for candidate in (
        [repeat],
        [original, repeat, repeat],
        [original, [repeat[0], repeat[1], "new message"]],
        [original, ["test_other.py::test_model", *repeat[1:]]],
        [original, [repeat[0], "UserWarning", repeat[2]]],
    ):
        with pytest.raises(ValueError, match="warnings"):
            profiles.compare_warnings([original], candidate, True)
    with pytest.raises(ValueError, match="warnings"):
        profiles.compare_warnings([original], [original, repeat], False)


@pytest.mark.parametrize("split", [True, False])
def test_floor_split_is_research_only(outputs: tuple[Path, Path], split: bool) -> None:
    options = defaults("workflow_dispatch")
    assert options["split_research_floor"] and defaults("workflow_call")["split_research_floor"]
    options.update(locked_verification=False, split_research_floor=split)
    profiles.plan("workflow_dispatch", {}, options)
    assert not selected(outputs[0])
    summary = outputs[1].read_text()
    mode = "split" if split else "unsplit"
    assert "lowest-direct 3.11 core" in summary
    assert f"lowest-direct 3.11 research ({mode})" in summary

    steps = workflow("ci")["jobs"]["lowest-dependencies"]["steps"]
    commands = "\n".join(s.get("run", "") for s in steps)
    assert commands.count("ci_profiles.py resolve") == 1
    assert "uv run" not in commands and "uv sync" not in commands
    assert steps[-2]["env"]["SPLIT_RESEARCH_FLOOR"] == (
        "${{ matrix.extras == '--extra research' && "
        "(github.event_name == 'schedule' || inputs.split_research_floor) }}"
    )
    assert all('"$UV_PROJECT_ENVIRONMENT/bin/python"' in s["run"] for s in steps[-4:-1])
    upload = steps[-1]
    assert "!cancelled()" in upload["if"]
    assert (
        "matrix.extras" in upload["with"]["name"] and "github.run_attempt" in upload["with"]["name"]
    )
    assert upload["with"]["path"] == "floor-timings/"
    assert upload["with"]["if-no-files-found"] == "error"


@pytest.mark.parametrize("name", ["qis", "mpmath", "Option_Chain.Analytics"])
def test_reject_research_in_core(name: str) -> None:
    with pytest.raises(ValueError, match="research dependencies"):
        profiles.check_extras("lowest-direct-core", [name + "==1"])
    with pytest.raises(ValueError, match="research dependencies"):
        profiles.check_extras("lowest-direct-research", [name + "==1"])


@pytest.mark.parametrize("extra", ["core", "research"])
def test_floor_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: str) -> None:
    """Run real pytest children after a simulated install, including collection skips."""
    import ci_source

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    Path("scripts").mkdir()
    Path("scripts/docs_inventory.json").write_text(
        json.dumps({"pages": {"quick": {"example": "examples/getting_started/quickstart.py"}}})
    )
    docs = Path(ci_source.DOCS)
    docs.parent.mkdir(parents=True)
    docs.write_text("import pytest\ndef test_example(): pytest.skip('needs optional extra')\n")
    docs.with_name("test_skipped.py").write_text(
        "import pytest\npytest.skip('absent', allow_module_level=True)\n"
    )
    docs.with_name("test_model.py").write_text(
        "import pytest\n@pytest.mark.parametrize('n', [1, 2])\n"
        "def test_value(n, record_property): record_property('value', n)\n"
        "@pytest.mark.slow\ndef test_slow(): assert False\n"
    )
    Path("uv.lock").write_bytes(b"original")
    profile = "lowest-direct-" + extra
    packages = ["numpy==2"]
    if extra == "research":
        packages += ["qis==6", "mpmath==1", "option-chain-analytics==6"]
    monkeypatch.setattr(profiles, "installed", lambda: packages)
    calls = []
    run = subprocess.run

    def track(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert args[0] == profiles.sys.executable and "pytest" in args
        assert args[args.index("-m", 2) + 1] == "not slow"
        calls.append(args)
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", track)
    for label, split in (("control", False), ("candidate", extra == "research")):
        monkeypatch.setenv("GITHUB_RUN_ID", "123" if label == "control" else "124")
        # Different checkout paths must not make the same skip reason look different.
        if label == "candidate":
            checkout = tmp_path / "second"
            checkout.mkdir()
            for source in [
                docs,
                docs.with_name("test_skipped.py"),
                docs.with_name("test_model.py"),
                Path("scripts/docs_inventory.json"),
                Path("uv.lock"),
            ]:
                (checkout / source).parent.mkdir(parents=True, exist_ok=True)
                (checkout / source).write_bytes(source.read_bytes())
            monkeypatch.chdir(checkout)
        folder = tmp_path / label
        folder.mkdir()
        monkeypatch.setattr(profiles, "FLOOR", folder)
        profiles.timed("resolution", lambda: None)
        profiles.timed("probe", lambda: None)
        profiles.write_environment(
            profile, packages, "uv 0.14", hashlib.sha256(b"original").hexdigest()
        )
        profiles.run_floor("true" if split else "false")
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["docs_count"] == 1 and summary["selected"] == 3
        assert 0 <= summary["docs_share"] <= 1
        assert set(summary["groups"]) == ({"docs", "source", "control"} if split else {"all"})
        if extra == "core":
            with pytest.raises(ValueError):
                profiles.run_floor("true")
    assert len(calls) == (4 if extra == "research" else 2)
    before, after = tmp_path / "control", tmp_path / "candidate"
    profiles.compare_floors(before, after)
    with pytest.raises(ValueError, match="Repeated"):
        profiles.compare_floors(before, before)
    group = "docs" if extra == "research" else "all"
    report = after / "tests" / f"{group}-report.json"
    data = json.loads(report.read_text())
    assert "needs optional extra" in str(data["results"])
    if extra == "research":
        # The two processes compile common Numba functions independently.
        source = after / "tests/source-report.json"
        original = {
            file: file.read_bytes() for file in (before / "tests/all-report.json", report, source)
        }
        for file, raw in original.items():
            body = json.loads(raw)
            node = next(iter(body["results"]))
            body["warnings"].append([node, "NumbaPendingDeprecationWarning", "reflected list"])
            file.write_text(json.dumps(body))
        profiles.compare_floors(before, after)
        body = json.loads(source.read_bytes())
        body["warnings"][-1][-1] = "unexpected"
        source.write_text(json.dumps(body))
        with pytest.raises(ValueError, match="warnings"):
            profiles.compare_floors(before, after)
        for file, raw in original.items():
            file.write_bytes(raw)
    for file, key, value in [
        (after / "environment.json", "packages", ["numpy==3"]),
        (after / "environment.json", "profile", "wrong"),
        (after / "environment.json", "sha", "b" * 40),
        (after / "tests" / f"{group}-time.json", "revision", "stale"),
        (after / "probe.json", "passed", False),
        (report, "results", {}),
    ]:
        original = file.read_bytes()
        file.write_text(json.dumps(json.loads(original) | {key: value}))
        with pytest.raises(ValueError):
            profiles.compare_floors(before, after)
        file.write_bytes(original)
    for group, token in [
        (group, "needs optional extra"),
        ("source" if extra == "research" else "all", '"value"'),
    ]:
        file = after / "tests" / f"{group}-report.json"
        original = file.read_text()
        assert token in original
        file.write_text(original.replace(token, '"changed"' if token.startswith('"') else "other"))
        with pytest.raises(ValueError):
            profiles.compare_floors(before, after)
        file.write_text(original)
    profiles.compare_floors(before, after)
    report.unlink()
    with pytest.raises(FileNotFoundError):
        profiles.compare_floors(before, after)


@pytest.mark.parametrize("trigger", ["push", "workflow_dispatch"])
def test_release_remains_independent(trigger: str) -> None:
    release = workflow("release")
    if trigger == "push":
        assert release["on"][trigger]["tags"] == ["v*"]
    else:
        assert release["on"][trigger]["inputs"]["tag"]["required"] == "true"
    jobs = release["jobs"]
    assert not any(job.get("uses") == "./.github/workflows/ci.yml" for job in jobs.values())
    validation = jobs["validate"]
    scripts = "\n".join(step.get("run", "") for step in validation["steps"])
    for command in (
        "checkout --tag",
        "uv sync --locked --group test",
        "uv sync --locked --extra docs",
        "import stochvolmodels",
        "artifacts --tag",
    ):
        assert command in scripts
    assert scripts.count("uv build --sdist") == scripts.count("uv build --wheel") == 1
    windows = jobs["windows-numerical"]
    assert windows["needs"] == "validate" and windows["with"] == {
        "revision": "${{ needs.validate.outputs.sha }}"
    }
    assert windows["uses"] == "./.github/workflows/windows-numerical.yml"
    publish = jobs["publish"]
    assert publish["environment"]["name"] == "pypi"
    assert publish["if"] == "needs.validate.outputs.publish == 'true'"
    assert set(publish["needs"]) == {"validate", "windows-numerical"}
    for dep in publish["needs"]:
        assert "continue-on-error" not in jobs[dep]
    groups = workflow("windows-numerical")["jobs"]["numerical"]
    assert "continue-on-error" not in groups
    cases = groups["strategy"]["matrix"]["case"]
    assert len(cases) == 6
    for failed in ("validate", *cases, None):
        results = {"validate": failed != "validate", "windows-numerical": failed not in cases}
        assert all(results[job] for job in publish["needs"]) == (failed is None)
