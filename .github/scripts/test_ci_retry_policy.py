"""Offline replay of SVM runner shortages, mixed failures and overlapping notifications.

The compact fixtures keep the actual unsuccessful job IDs, gate diagnostics and
macOS wait times. Unrelated successes are represented by a single passing job.
The fake exposes no network transport. Its Actions run records persist on disk.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
from threading import Barrier

import pytest

from ci_retry_policy import GitHub, Report, observe, main


REPO = "ArturSepp/StochVolModels"
SOURCE = "ci / macos-source-smoke"
QUICK = "examples / quickstart (macos-latest)"
FAILURE = {
    "annotation_level": "failure",
    "message": "The job was not acquired by Runner of type hosted even after multiple attempts",
}
NOTICE = {
    "annotation_level": "notice",
    "message": "Due to capacity constraints, jobs targeting macOS arm64 runners "
    "may experience longer queue times.",
}
EXIT = {"annotation_level": "failure", "message": "Process completed with exit code 1."}

# Source and quickstart job IDs and queue seconds (None means success), then gate and log.
ATTEMPTS = [
    (158476153057, 919, 158476152983, 1041, 158494488934, "ci: abandoned; examples: abandoned"),
    (158495191842, None, 158495192939, 901, 158510789849, "examples: abandoned"),
    (158511543149, None, 158511473355, 1243, 158524793800, "examples: abandoned"),
    (158526975292, None, 158526876353, None, 158533177741, ""),
]
MIXED = (158451661426, 1149, 158451661033, None, 158472259238, "ci: abandoned; docs: failure")


class FakeGitHub(GitHub):
    """Serve paginated GET responses, including the persistent observer history."""

    def __init__(self, state: Path, attempt: int = 1, mixed: bool = False) -> None:
        super().__init__(101, 1)
        self.state = state
        run_id = 51293872023 if mixed else 51301111783
        self.head = (
            "0d8928990d900e95236d8db0e9224be7c57c3f43"
            if mixed
            else "7d5605cadc53b467dbcab0b1ce942180877d1011"
        )
        self.run = dict(
            id=run_id,
            name="Required checks",
            path=".github/workflows/required.yml",
            workflow_id=363189457,
            event="workflow_dispatch",
            head_branch="main",
            status="completed",
            head_sha=self.head,
            run_attempt=attempt,
            conclusion="success" if attempt == 4 else "failure",
            repository={"full_name": REPO},
            head_repository={"full_name": REPO},
            created_at="2026-12-23T09:44:34Z",
            pull_requests=[],
        )
        self.workflow = {
            "id": 363189457,
            "name": "Required checks",
            "path": ".github/workflows/required.yml",
        }
        self.pull = dict(
            number=70,
            state="open",
            head=dict(sha=self.head, ref="feature", repo={"full_name": REPO}),
            base=dict(ref="main", repo={"full_name": REPO}),
        )
        self.waits: list[int] = []
        self.unavailable = ""
        self.count_error = 0
        self.annotations: dict[int, list[dict]] = {}
        source, delay, quick, wait, gate, message = MIXED if mixed else ATTEMPTS[attempt - 1]
        self.source = self.job(source, SOURCE, delay)
        self.quick = self.job(quick, QUICK, wait)
        self.gate = self.job(gate, "Required checks")
        self.docs = self.job(158451660817 if mixed else 158476152718, "docs / docs")
        if mixed:
            self.docs.update(
                conclusion="failure",
                steps=[{"name": "Check documentation links", "conclusion": "failure"}],
            )
        if message:
            self.gate.update(
                conclusion="failure",
                steps=[
                    {
                        "name": "Fail closed unless every applicable component passed",
                        "conclusion": "failure",
                    }
                ],
            )
        self.annotations[gate] = [EXIT]
        self.log = f"2026-12-23T10:12:57Z OSS check failed: Required checks did not pass: {message}"
        self.jobs = [
            self.source,
            self.quick,
            self.gate,
            self.docs,
            dict(self.job(31, "audit"), conclusion="skipped"),
        ]
        if not self.state.exists():
            self.records(101)

    def records(self, *ids: int) -> None:
        title = f"Observe Required checks run {self.run['id']}"
        self.state.write_text(
            json.dumps([dict(id=i, run_number=i, display_title=title) for i in ids]),
            encoding="utf-8",
        )

    def job(self, job_id: int, name: str, delay: int | None = None) -> dict:
        job = dict(
            id=job_id,
            name=name,
            status="completed",
            run_id=self.run["id"],
            run_attempt=self.run["run_attempt"],
            head_sha=self.head,
            conclusion="success",
        )
        if delay is not None:
            created = datetime(2026, 12, 23, 9, 44, 35, tzinfo=timezone.utc)
            job.update(
                conclusion="cancelled",
                labels=["macos-latest"],
                steps=[],
                runner_id=0,
                runner_name="",
                runner_group_id=0,
                runner_group_name="",
                created_at=created.isoformat(),
                started_at=created.isoformat(),
                completed_at=(created + timedelta(seconds=delay)).isoformat(),
                check_run_url=f"https://api.github.com/repos/{REPO}/check-runs/{job_id}",
            )
            self.annotations[job_id] = [FAILURE, NOTICE]
        return job

    def read(self, path: str, *flags: str) -> str:
        if self.unavailable and self.unavailable in path:
            raise PermissionError("sensitive response")
        if path == f"actions/runs/{self.run['id']}":
            return json.dumps(self.run)
        if path == "actions/workflows/required.yml":
            return json.dumps(self.workflow)
        if path == "branches/main":
            return json.dumps({"commit": {"sha": self.head}})
        if path == f"actions/jobs/{self.gate['id']}/logs":
            return self.log
        assert flags == ("--paginate", "--slurp")
        if path.startswith("commits/"):
            return json.dumps([[self.pull]])
        if path.startswith("check-runs/"):
            return json.dumps([self.annotations[int(path.split("/")[1])]])
        if path.startswith("actions/workflows/ci-retry-observer.yml/runs?"):
            rows = json.loads(self.state.read_text(encoding="utf-8"))
            return json.dumps([{"workflow_runs": rows, "total_count": len(rows)}])
        assert path == (
            f"actions/runs/{self.run['id']}/attempts/{self.run['run_attempt']}/jobs?per_page=100"
        )
        return json.dumps(
            [
                {"total_count": len(self.jobs) + self.count_error, "jobs": page}
                for page in (self.jobs[:3], self.jobs[3:])
            ]
        )

    def result(self) -> Report:
        return observe(self, deepcopy(self.run), self.waits.append)

    def as_pr(self) -> None:
        self.run.update(event="pull_request", head_branch="feature")
        self.jobs.append(
            dict(
                self.job(
                    32,
                    "ci / lowest direct dependencies "
                    "(Python 3.11, ${{ (matrix.extras || 'core') }})",
                ),
                conclusion="skipped",
            )
        )


@pytest.fixture
def api(tmp_path: Path) -> FakeGitHub:
    return FakeGitHub(tmp_path / "observer.json")


@pytest.mark.parametrize(
    "title",
    [
        "Required checks · locked + clean wheel",
        "Required checks · locked + clean wheel + floors",
        "Required checks · locked + clean wheel + live + floors",
    ],
)
def test_profile_title_does_not_hide_required_checks(api: FakeGitHub, title: str) -> None:
    if title.endswith("wheel"):
        api.as_pr()
    api.run.update(name=title, display_title=title)
    assert api.result().proposal
    # The webhook and the run API can use different representations of the name.
    event = dict(api.run, name="Required checks")
    assert observe(api, event, api.waits.append).proposal


@pytest.mark.parametrize(
    "change",
    [{"id": 1}, {"path": ".github/workflows/release.yml"}, {"name": "Publish package"}],
)
def test_profile_title_cannot_replace_workflow_identity(api: FakeGitHub, change: dict) -> None:
    title = "Required checks · locked + clean wheel + live + floors"
    api.run.update(name=title, display_title=title)
    api.workflow.update(change)
    assert not api.result().proposal and not api.waits


def test_four_attempts(tmp_path: Path) -> None:
    reports = [FakeGitHub(tmp_path / "history", n).result() for n in range(1, 5)]
    assert [r.proposal for r in reports] == [
        "rerun failed jobs and their dependent gate",
        "",
        "",
        "",
    ]
    assert [r.confirmed for r in reports] == [
        {158476153057: 919, 158476152983: 1041},
        {158495192939: 901},
        {158511473355: 1243},
        {},
    ]
    assert [r.waited for r in reports] == [30, 0, 0, 0]
    assert all("Repeated shortage" in r.reason for r in reports[1:3])
    assert [bool(r.remaining) for r in reports] == [True, True, True, False]
    assert all("reports success" not in r.reason for r in reports[:3])
    assert "reports success" in reports[3].reason


def test_mixed_link_and_shortage(tmp_path: Path) -> None:
    result = FakeGitHub(tmp_path / "history", mixed=True).result()
    assert result.confirmed == {158451661426: 1149}
    assert not result.proposal and not result.waited
    assert "docs / docs" in result.summary()
    assert "/runs/51293872023/job/158451660817" in result.summary()


def test_combined_macos_job_on_pr(api: FakeGitHub) -> None:
    api.as_pr()
    api.jobs.remove(api.quick)
    api.log = api.log.removesuffix("; examples: abandoned")
    api.annotations[api.source["id"]] = [FAILURE]
    result = api.result()
    assert result.proposal == "rerun job 158476153057 and its dependent gate"
    assert api.waits == [30] and result.remaining.keys() == {158476153057, 158494488934}
    assert "/runs/51301111783/job/158476153057" in result.summary()


@pytest.mark.parametrize(
    "change",
    [
        {"runner_name": "runner"},
        {"runner_id": 3},
        {"runner_group_id": 2},
        {"steps": [{"name": "Install", "started_at": "2026-12-23T10:00:00Z"}]},
        {"labels": ["self-hosted"]},
        {"name": "ci / macos-source-smoke extra"},
        {"status": "queued"},
        {"conclusion": "failure"},
        {"conclusion": "timed_out"},
        {"run_attempt": 3},
        {"head_sha": "f" * 40},
        {"run_id": 22},
        {"check_run_url": "other"},
    ],
)
def test_reject_unverified_job(api: FakeGitHub, change: dict) -> None:
    api.source.update(change)
    assert not api.result().proposal


@pytest.mark.parametrize("key", ["steps", "runner_id", "runner_name", "labels", "completed_at"])
def test_missing_metadata(api: FakeGitHub, key: str) -> None:
    del api.source[key]
    assert not api.result().proposal


@pytest.mark.parametrize(
    "annotations",
    [
        [],
        [NOTICE],
        [EXIT],
        [dict(FAILURE, annotation_level="notice")],
        [dict(FAILURE, message=FAILURE["message"] + " maybe")],
        *[
            [FAILURE, dict(FAILURE, message=reason)]
            for reason in (
                "User cancelled",
                "Concurrency cancellation",
                "Billing limit",
                "Authentication failed",
            )
        ],
    ],
)
def test_reject_unrecognized_annotations(api: FakeGitHub, annotations: list[dict]) -> None:
    api.annotations[api.quick["id"]] = annotations
    assert not api.result().proposal


@pytest.mark.parametrize(
    "update",
    [
        {"event": "release"},
        {"event": "push"},
        {"event": "schedule"},
        {"event": "pull_request_target"},
        {"path": ".github/workflows/release.yml"},
        {"name": "Publish to PyPI"},
        {"path": ".github/workflows/audit.yml"},
        {"head_branch": "v2.21.0"},
        {"head_repository": {"full_name": "fork/repo"}},
        {"status": "in_progress"},
        {"conclusion": "cancelled"},
        {"conclusion": "success"},
    ],
)
def test_reject_run(api: FakeGitHub, update: dict) -> None:
    api.run.update(update)
    report = api.result()
    assert not report.proposal and "reports success" not in report.reason


@pytest.mark.parametrize(
    ("name", "verdict"),
    [
        ("pytest assertion", "failure"),
        ("numerical mismatch", "failure"),
        ("installer", "failure"),
        ("audit / audit", "failure"),
        ("other job", "cancelled"),
        ("ci / linux", "timed_out"),
        ("docs / docs", "skipped"),
        ("other", "neutral"),
        ("untrusted$(text)", "failure"),
    ],
)
def test_reject_any_other_issue(api: FakeGitHub, name: str, verdict: str) -> None:
    api.docs.update(name=name, conclusion=verdict)
    report = api.result()
    assert not report.proposal and not report.waited
    assert "untrusted" not in report.summary()


@pytest.mark.parametrize("problem", ["log", "annotation", "step", "missing", "success", "count"])
def test_gate_attribution(api: FakeGitHub, problem: str) -> None:
    if problem == "log":
        api.log += "; docs: failure"
    elif problem == "annotation":
        api.annotations[api.gate["id"]] = [FAILURE]
    elif problem == "step":
        api.gate["steps"].append({"name": "checkout", "conclusion": "failure"})
    elif problem == "missing":
        api.jobs.remove(api.gate)
    elif problem == "success":
        api.gate.update(conclusion="success")
    else:
        api.count_error = 1
    assert not api.result().proposal


@pytest.mark.parametrize(
    "field", ["attempt", "pending", "branch", "pr", "closed", "number", "base"]
)
def test_change_during_delay(api: FakeGitHub, field: str) -> None:
    if field in ("pr", "closed", "number", "base"):
        api.as_pr()

    def change(seconds: int) -> None:
        api.waits.append(seconds)
        if field == "attempt":
            api.run.update(run_attempt=2)
        elif field == "pending":
            api.run.update(status="queued")
        elif field == "branch":
            api.head = "f" * 40
        elif field == "pr":
            api.pull["head"]["sha"] = "a" * 40
        elif field == "base":
            api.pull["base"]["ref"] = "other"
        elif field == "closed":
            api.pull["state"] = "closed"
        else:
            api.pull["number"] += 1

    result = observe(api, deepcopy(api.run), change)
    assert api.waits == [30] and not result.proposal


def test_failed_recheck_cannot_generate_a_later_proposal(api: FakeGitHub) -> None:
    def lose_access(seconds: int) -> None:
        api.waits.append(seconds)
        api.unavailable = "actions/runs/"

    result = observe(api, deepcopy(api.run), lose_access)
    assert result.error and not result.proposal and api.waits == [30]
    assert "/job/158476153057" in result.summary()
    api.records(101, 102)
    duplicate = FakeGitHub(api.state)
    duplicate.observer_id = 102
    assert not duplicate.result().proposal and not duplicate.waits


def test_late_notification(api: FakeGitHub) -> None:
    old = deepcopy(api.run)
    api.run["run_attempt"] += 1
    assert not observe(api, old, api.waits.append).proposal and not api.waits


def test_concurrent_notifications_and_restart(api: FakeGitHub) -> None:
    api.records(102, 101)
    barrier = Barrier(2)

    def deliver(observer_id: int) -> Report:
        worker = FakeGitHub(api.state)
        worker.observer_id = observer_id
        barrier.wait(timeout=5)
        return worker.result()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(deliver, [101, 102]))
    assert [bool(r.proposal) for r in results] == [True, False]
    restarted = FakeGitHub(api.state)
    restarted.observer_attempt = 2
    assert not restarted.result().proposal
    restarted.records()
    assert not api.result().proposal


@pytest.mark.parametrize(
    "endpoint",
    [
        "check-runs",
        "logs",
        "actions/workflows/ci-retry-observer.yml",
        "actions/workflows/required.yml",
        "branches/main",
    ],
)
def test_denied_read(api: FakeGitHub, endpoint: str) -> None:
    api.unavailable = endpoint
    result = api.result()
    assert result.error and not result.proposal
    assert "sensitive" not in result.summary()
    if endpoint not in {"branches/main", "actions/workflows/required.yml"}:
        assert "/job/158476153057" in result.summary()


def test_api_failure_reaches_workflow(api: FakeGitHub, monkeypatch: pytest.MonkeyPatch) -> None:
    event = api.state.with_name("event")
    summary = api.state.with_name("summary")
    event.write_text(json.dumps({"action": "completed", "workflow_run": api.run}), encoding="utf-8")
    for key, value in dict(
        GITHUB_EVENT_NAME="workflow_run",
        GITHUB_REPOSITORY=REPO,
        GITHUB_RUN_ID="101",
        GITHUB_RUN_ATTEMPT="1",
        GITHUB_EVENT_PATH=str(event),
        GITHUB_STEP_SUMMARY=str(summary),
    ).items():
        monkeypatch.setenv(key, value)

    def fail(args: list[str], **kwargs: object) -> None:
        assert args[:6] == ["gh", "api", "--hostname", "github.com", "--method", "GET"]
        assert not kwargs.get("shell")
        raise subprocess.CalledProcessError(1, args, stderr="private error")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 1
    text = summary.read_text(encoding="utf-8")
    assert "No retry submitted" in text and "private error" not in text
