"""Exercise SVM change classification on real Git trees and both required gate checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from ci_routes import COMPONENTS, changes as read_changes, check_component, classify, prose_edit

ROOT = Path(__file__).resolve().parents[2]
ROUTER = ROOT / ".github/scripts/ci_routes.py"
GATE = ROOT / ".github/oss_checks.py"
PROFILE = json.loads((ROOT / ".github/oss-checks.json").read_text(encoding="utf-8"))
LINK = "[Citation](https://example.org/project#citation)\n"
UPDATED = LINK.replace("#citation", "#user-content-citation")


def git(*args: str) -> str:
    """Run Git only in the temporary repository selected by the fixture."""
    return subprocess.check_output(["git", *args], text=True).strip()


def commit(changes: dict[str, str | None], *parents: str) -> str:
    """Create a local fixture tree, including two-parent PR merge snapshots."""
    for name, text in changes.items():
        path = Path(name)
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    git("add", "-A", "--", ".")
    args = [part for parent in parents for part in ("-p", parent)]
    revision = git("commit-tree", git("write-tree"), *args, "-m", "fixture")
    git("update-ref", "HEAD", revision)
    return revision


@pytest.fixture
def base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Keep the user's checkout, Git configuration and workflow outputs untouched."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE"):
        monkeypatch.delenv(name, raising=False)
    git("init", "-q")
    git("config", "user.name", "CI fixture")
    git("config", "user.email", "fixture@example.org")
    return commit(
        {
            "docs/index.md": LINK,
            "README.md": "Read the guide.\n",
            "examples/getting_started/quickstart.py": "print(1)\n",
            "examples/getting_started/quickstart_colab.ipynb": "{}\n",
            "src/tests/reference.csv": "price\n1\n",
            "uv.lock": "version = 1\n",
        }
    )


def pull(base: str, head: str) -> dict:
    """Supply GitHub's event revisions separately from the checked-out merge."""
    return {"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}


def route(base: str, changes: dict[str, str | None]):
    head = commit(changes, base)
    merge = commit({}, base, head)
    return classify("pull_request", pull(base, head), merge)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"docs/index.md": UPDATED}, "prose"),
        ({"README.md": "Read the updated guide.\n"}, "prose"),
        ({"examples/getting_started/quickstart.py": "print(2)\n"}, "quickstart"),
        ({"examples/getting_started/quickstart_colab.ipynb": '{"cells":[]}\n'}, "quickstart"),
        ({"examples/docs/calibration.py": "fit()\n"}, "full"),
        ({"examples/other.ipynb": "{}"}, "full"),
        ({"README.md": "vanilla_price=0.197698\n"}, "full"),
        ({"docs/index.md": "```{include} ../file\n```\n"}, "full"),
        ({"docs/index.md": "    print('changed')\n"}, "full"),
        ({"docs/index.md": UPDATED, "examples/getting_started/quickstart.py": "x=0"}, "full"),
        ({"src/tests/reference.csv": None}, "full"),
        ({"inputs/calibration.csv": "sigma\n0.15\n"}, "full"),
        ({"validation/pde_reference/input.csv": "data"}, "full"),
        ({"paper.bib": "changed"}, "full"),
        ({"uv.lock": "version = 2"}, "full"),
        ({".github/scripts/ci_routes.py": "changed"}, "full"),
        ({".github/workflows/required.yml": "changed"}, "full"),
        ({"file with spaces": "unknown"}, "full"),
        ({"docs/index.md": ":::{include} other.md\n"}, "full"),
        ({}, "full"),
    ],
)
def test_routes(base, changes, expected):
    assert route(base, changes).proposed == expected


@pytest.mark.parametrize(
    "fence",
    [
        "```python\n{}\n```",
        "~~~python\n{}\n~~~",
        ":::{{code-block}}\n{}\n:::",
        "---\n{}\n---",
        "$$\n{}\n$$",
    ],
)
def test_unchanged_delimiters_do_not_make_code_prose(base, fence):
    start = commit({"README.md": fence.format("before")}, base)
    assert route(start, {"README.md": fence.format("after")}).proposed == "full"


def test_old_content_and_both_names_are_checked(base):
    start = commit({"README.md": "vanilla_price=0.197698\n"}, base)
    assert route(start, {"README.md": "New explanation.\n"}).proposed == "full"
    edit = {"uv.lock": None, "CONTRIBUTING.md": "version = 1\n"}
    result = route(git("rev-parse", "HEAD"), edit)
    assert result.proposed == "full" and result.audit
    assert set(result.paths) == {"uv.lock", "CONTRIBUTING.md"}


def test_ambiguous_prose_is_full():
    assert not prose_edit("[0.197698](https://example.org)", "[corrected](https://example.org)")
    assert not prose_edit("`open\nbefore\nend`", "`open\nafter\nend`")
    assert not prose_edit("text\x00\nbefore", "text\x00\nafter")


def test_truncated_diff_cannot_be_a_proposal(monkeypatch):
    monkeypatch.setattr("ci_routes.git", lambda *args: b":100644 100644 a b M\0README.md")
    with pytest.raises(ValueError, match="Truncated"):
        read_changes("base", "head")


def test_unusual_paths_stay_separate(monkeypatch):
    raw = b":100644 100644 a b M\0README.md\0:000000 100644 0 c A\0notes\tand\nlines\0"
    monkeypatch.setattr("ci_routes.git", lambda *args: raw)
    assert set(read_changes("base", "head")) == {"README.md", "notes\tand\nlines"}


def test_complete_pr_range_and_event_identity(base):
    first = commit({"src/pricer.py": "changed"}, base)
    head = commit({"docs/index.md": UPDATED}, first)
    merge = commit({}, base, head)
    observed = classify("pull_request", pull(base, head), merge)
    assert observed.proposed == "full"
    assert set(observed.paths) == {"src/pricer.py", "docs/index.md"}


def test_untrusted_or_non_pr_range_is_never_prose(base):
    head = commit({"docs/index.md": UPDATED}, base)
    merge = commit({}, base, head)
    event = pull(base, head)
    assert classify("pull_request", event, merge).proposed == "prose"
    for trigger in ("workflow_dispatch", "schedule", "push"):
        assert classify(trigger, event, merge).proposed == "full"
    for wrong in ({}, pull("f" * 40, head), pull(base, base), pull("HEAD^", head)):
        assert classify("pull_request", wrong, merge).proposed == "full"
    assert classify("pull_request", event, head).proposed == "full"
    modified = commit({"code.py": "merge resolution"}, base, head)
    assert classify("pull_request", event, modified).proposed == "full"


def run_gate(needs: dict) -> subprocess.CompletedProcess:
    """Run the same two commands as Required checks with synthetic job outcomes."""
    env = dict(os.environ, OSS_NEEDS=json.dumps(needs))
    for args in ([GATE, "gate", "--repo", ROOT], [ROUTER, "verify"]):
        result = subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True)
        if result.returncode:
            return result
    return result


@pytest.fixture
def observed(base, tmp_path, monkeypatch):
    head = commit({"uv.lock": "changed"}, base)
    merge = commit({}, base, head)
    payload = tmp_path / "event.json"
    payload.write_text(json.dumps(pull(base, head)), encoding="utf-8")
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(payload))
    monkeypatch.setenv("GITHUB_SHA", merge)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    result = subprocess.run(
        [sys.executable, ROUTER, "observe"], check=True, capture_output=True, text=True
    )
    assert "uv.lock" in result.stdout and "full" in result.stdout
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert outputs == {"proposed": "full", "dependencies": "true"}
    needs = {key: {"result": "success"} for key in PROFILE["required_jobs"] + ["audit"]}
    needs["preflight"]["outputs"] = outputs
    for component, names in COMPONENTS.items():
        jobs = {name: {"result": "success"} for name in names}
        if component == "ci":
            jobs["lowest-dependencies"]["result"] = "skipped"
        needs[component]["outputs"] = {"job_results": json.dumps(jobs)}
    assert run_gate(needs).returncode == 0
    return needs


@pytest.mark.parametrize("result", ["missing", "skipped", "cancelled", "failure"])
def test_required_and_dependency_results(observed, result):
    for job in ("ci", "audit"):
        original = observed[job].copy()
        if result == "missing":
            del observed[job]
        else:
            observed[job]["result"] = result
        failure = run_gate(observed)
        assert failure.returncode and job in failure.stderr + failure.stdout
        observed[job] = original


def test_forged_classification_cannot_hide_audit(observed):
    outputs = observed["preflight"]["outputs"]
    outputs["proposed"] = "prose"
    assert run_gate(observed).returncode != 0
    outputs.update(proposed="full", dependencies="false")
    observed["audit"]["result"] = "skipped"
    assert run_gate(observed).returncode != 0


@pytest.mark.parametrize("component", ["ci", "examples"])
def test_incomplete_component_is_rejected(observed, component):
    outputs = observed[component]["outputs"]
    outputs.clear()
    assert run_gate(observed).returncode != 0
    outputs["job_results"] = "{}"
    assert run_gate(observed).returncode != 0


@pytest.mark.parametrize("component", ["ci", "examples"])
def test_component_never_hides_a_missing_or_unsuccessful_job(component):
    results = {name: {"result": "success"} for name in COMPONENTS[component]}
    check_component(component, results, "workflow_dispatch")
    for name in results:
        for status in ("failure", "skipped", "cancelled"):
            with pytest.raises(ValueError, match=name):
                check_component(
                    component, results | {name: {"result": status}}, "workflow_dispatch"
                )
        with pytest.raises(ValueError, match="missing"):
            check_component(
                component, {k: v for k, v in results.items() if k != name}, "workflow_dispatch"
            )


@pytest.mark.parametrize("event", ["pull_request", "workflow_dispatch"])
def test_required_without_macos_checks_every_result(observed, monkeypatch, event):
    outputs = observed["ci"]["outputs"]
    jobs = json.loads(outputs.pop("job_results"))
    if event == "workflow_dispatch":
        monkeypatch.setenv("GITHUB_EVENT_NAME", event)
        jobs["lowest-dependencies"]["result"] = "success"
    jobs["macos-source-smoke"]["result"] = "skipped"
    outputs["job_results_without_macos"] = json.dumps(jobs)
    assert run_gate(observed).returncode == 0
    for job in jobs:
        wrong = "success" if jobs[job]["result"] == "skipped" else "skipped"
        for result in ("cancelled", "failure", wrong):
            with pytest.raises(ValueError, match=job):
                check_component("ci", jobs | {job: {"result": result}}, event, macos=False)
        with pytest.raises(ValueError, match="missing"):
            check_component("ci", {k: v for k, v in jobs.items() if k != job}, event, macos=False)
    failure = jobs | {"windows-numerical": {"result": "failure"}}
    outputs["job_results_without_macos"] = json.dumps(failure)
    assert run_gate(observed).returncode != 0
    outputs["job_results_without_macos"] = json.dumps(jobs)
    outputs["job_results"] = json.dumps(jobs | {"macos-source-smoke": {"result": "success"}})
    assert run_gate(observed).returncode != 0


def test_inapplicable_floor_cannot_hide_a_failure(observed):
    outputs = observed["ci"]["outputs"]
    jobs = json.loads(outputs["job_results"])
    jobs["lowest-dependencies"]["result"] = "failure"
    outputs["job_results"] = json.dumps(jobs)
    assert run_gate(observed).returncode != 0


def test_prose_observation_preserves_full_checks(observed, monkeypatch):
    # Create a real follow-up PR with just a link change.
    start = git("rev-parse", "HEAD")
    head = commit({"docs/index.md": UPDATED}, start)
    merge = commit({}, start, head)
    monkeypatch.setenv("GITHUB_SHA", merge)
    Path(os.environ["GITHUB_EVENT_PATH"]).write_text(json.dumps(pull(start, head)))
    observed["preflight"]["outputs"] = {"proposed": "prose", "dependencies": "false"}
    observed["audit"]["result"] = "skipped"
    result = run_gate(observed)
    assert result.returncode == 0 and "audit" in result.stdout
    summary = json.loads(result.stdout.splitlines()[0])
    assert summary["execution_mode"] == "observe"
    assert summary["proposed"] == "prose" and "ci" in summary["executing"]
    observed["audit"]["result"] = "failure"
    assert run_gate(observed).returncode != 0
    observed["audit"]["result"] = "skipped"
    observed["ci"]["result"] = "skipped"
    assert run_gate(observed).returncode != 0


def test_manual_dispatch_requires_full_even_for_prose(observed, monkeypatch):
    head = commit({"README.md": "Follow this guide.\n"}, git("rev-parse", "HEAD"))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_SHA", head)
    observed["preflight"]["outputs"] = {"proposed": "full", "dependencies": "false"}
    observed["audit"]["result"] = "skipped"
    # The PR fixture omits the floor jobs. A dispatch must actually run them.
    assert run_gate(observed).returncode != 0
    outputs = observed["ci"]["outputs"]
    jobs = json.loads(outputs["job_results"])
    jobs["lowest-dependencies"]["result"] = "success"
    outputs["job_results"] = json.dumps(jobs)
    assert run_gate(observed).returncode == 0
    observed["preflight"]["outputs"]["proposed"] = "prose"
    assert run_gate(observed).returncode != 0
