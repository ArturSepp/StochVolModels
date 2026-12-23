"""Diagnose macOS allocation failures in completed SVM Required checks runs.

The default-branch observer uses only GitHub GET requests. Job names, annotations
and logs are data, never commands. Reports contain fixed text and validated IDs.
A proposal is for manual review and cannot submit a retry or change a verdict.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import time


REPO = "ArturSepp/StochVolModels"
GATE = "Required checks"
GATE_STEP = "Fail closed unless every applicable component passed"
MAC = {"ci / macos-source-smoke": "ci", "examples / quickstart (macos-latest)": "examples"}
PR_FLOOR = "ci / lowest direct dependencies (Python 3.11, ${{ (matrix.extras || 'core') }})"
SHORTAGE = "The job was not acquired by Runner of type hosted even after multiple attempts"
CAPACITY = (
    "Due to capacity constraints, jobs targeting macOS arm64 runners may experience "
    "longer queue times."
)
WAIT_SECONDS = 30


class Refusal(Exception):
    """A fixed diagnostic safe to include in the step summary."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise Refusal(reason)


def number(value: int) -> int:
    require(type(value) is int and value > 0, "Invalid run, attempt or job ID.")
    return value


@dataclass
class GitHub:
    """Use the runner's authenticated CLI with a fixed repository and read-only method."""

    observer_id: int
    observer_attempt: int

    def read(self, path: str, *flags: str) -> str:
        return subprocess.run(
            [
                "gh",
                "api",
                "--hostname",
                "github.com",
                "--method",
                "GET",
                *flags,
                f"repos/{REPO}/{path}",
            ],
            check=True,
            capture_output=True,
            encoding="utf-8",
            timeout=20,
        ).stdout

    def get(self, path: str) -> dict:
        return json.loads(self.read(path))

    def items(self, path: str, key: str = "") -> list[dict]:
        separator = "&" if "?" in path else "?"
        pages = json.loads(self.read(path + separator + "per_page=100", "--paginate", "--slurp"))
        if not key:
            return [row for page in pages for row in page]
        rows = [row for page in pages for row in page[key]]
        require(
            bool(pages) and all(page["total_count"] == len(rows) for page in pages),
            "Incomplete GitHub result set.",
        )
        return rows

    def first_observer(self, run: dict) -> bool:
        """Use durable Actions run records under the per-source-run concurrency group.

        Only the first observer run for this source ID can propose anything. An
        observer rerun, a duplicate delivery or a missing record fails closed.
        """
        if self.observer_attempt != 1:
            return False
        since = datetime.fromisoformat(run["created_at"]).date()
        records = self.items(
            "actions/workflows/ci-retry-observer.yml/runs"
            f"?event=workflow_run&created=%3E%3D{since}",
            "workflow_runs",
        )
        title = f"Observe Required checks run {run['id']}"
        matches = [
            (number(r["run_number"]), number(r["id"]))
            for r in records
            if r["display_title"] == title
        ]
        return bool(matches) and min(matches)[1] == self.observer_id


@dataclass
class Report:
    """Keep a recommendation distinct from the result of the actual gate."""

    run_id: int
    attempt: int
    sha: str
    remaining: dict[int, str] = field(default_factory=dict)
    confirmed: dict[int, int] = field(default_factory=dict)
    pull_number: int | None = None
    waited: int = 0
    reason: str = ""
    proposal: str = ""
    error: bool = False

    def summary(self) -> str:
        url = f"https://github.com/{REPO}/actions/runs/{self.run_id}"
        lines = [
            f"### [Required checks {self.run_id}]({url}/attempts/{self.attempt})",
            f"Revision `{self.sha}` · attempt {self.attempt} · recheck delay {self.waited} s",
            "",
            self.reason,
            "",
            f"Manual proposal — {self.proposal or 'none'}. No retry submitted.",
            "Only Required checks can establish success.",
            "",
            "Remaining checks",
        ]
        for job_id, name in self.remaining.items():
            evidence = ""
            if job_id in self.confirmed:
                evidence = (
                    f" — cancelled after {self.confirmed[job_id]} s waiting, no runner, "
                    "no steps, hosted acquisition failure confirmed"
                )
            lines.append(f"- [{name} ({job_id})]({url}/job/{job_id}){evidence}")
        if not self.remaining:
            lines.append("- See the original run for its verdict.")
        return "\n".join(lines)


def current(client: GitHub, event: dict, report: Report) -> dict:
    """Check the latest attempt and live head, never a stale attempt endpoint alone."""
    run = client.get(f"actions/runs/{report.run_id}")
    fields = (
        "id",
        "workflow_id",
        "path",
        "event",
        "head_branch",
        "head_sha",
        "run_attempt",
        "status",
        "conclusion",
    )
    require(
        all(run[k] == event[k] for k in fields) and run["status"] == "completed",
        "Stale notification or a newer attempt is pending.",
    )
    # GitHub can put the profile-specific run-name in the run's name field.
    # Authenticate the workflow by its registration, independently of the title.
    workflow = client.get("actions/workflows/required.yml")
    names = (GATE, run.get("display_title", GATE))
    require(
        workflow["path"] == run["path"] == ".github/workflows/required.yml"
        and workflow["name"] == GATE
        and number(workflow["id"]) == run["workflow_id"]
        and run["name"] in names
        and event["name"] in names
        and run["repository"]["full_name"] == run["head_repository"]["full_name"] == REPO,
        "Unrecognized workflow or repository.",
    )
    if run["event"] == "workflow_dispatch":
        require(
            run["head_branch"] == "main"
            and client.get("branches/main")["commit"]["sha"] == report.sha,
            "Not the current main revision.",
        )
    else:
        require(run["event"] == "pull_request", "Unsupported event.")
        # workflow_run.pull_requests can be empty even on same-repository PRs.
        pulls = client.items(f"commits/{report.sha}/pulls")
        matches = [
            p["number"]
            for p in pulls
            if p["state"] == "open"
            and p["base"]["repo"]["full_name"] == REPO
            and p["base"]["ref"] == "main"
            and p["head"]["repo"]["full_name"] == REPO
            and p["head"]["ref"] == run["head_branch"]
            and p["head"]["sha"] == report.sha
        ]
        require(
            len(matches) == 1
            and report.pull_number in (None, matches[0])
            and (
                not event["pull_requests"]
                or matches == [p["number"] for p in event["pull_requests"]]
            ),
            "No unique current pull request for this revision.",
        )
        report.pull_number = number(matches[0])
    return run


def confirm_shortage(client: GitHub, job: dict) -> int:
    """Return queue time only for the exact unassigned hosted-runner signature."""
    job_id = job["id"]
    require(
        job["conclusion"] == "cancelled"
        and job["labels"] == ["macos-latest"]
        and job["runner_id"] == job["runner_group_id"] == 0
        and job["runner_name"] == job["runner_group_name"] == ""
        and job["steps"] == []
        and job["check_run_url"] == f"https://api.github.com/repos/{REPO}/check-runs/{job_id}",
        "Unconfirmed cancellation, runner assignment or execution.",
    )
    annotations = client.items(f"check-runs/{job_id}/annotations")
    messages = sorted((a["annotation_level"], a["message"]) for a in annotations)
    failure = [("failure", SHORTAGE)]
    require(
        messages in (failure, failure + [("notice", CAPACITY)]),
        "Missing acquisition failure or unexpected annotations.",
    )
    wait = datetime.fromisoformat(job["completed_at"]) - datetime.fromisoformat(job["created_at"])
    require(wait.total_seconds() >= 0, "Invalid queue timestamps.")
    return int(wait.total_seconds())


def check_gate(client: GitHub, gate: dict, components: set[str]) -> None:
    """A failed exit code alone cannot attribute the gate to runner shortages."""
    failed = [s["name"] for s in gate["steps"] if s["conclusion"] != "success"]
    require(
        gate["conclusion"] == "failure" and failed == [GATE_STEP],
        "Unexpected gate result or failed step.",
    )
    annotations = client.items(f"check-runs/{gate['id']}/annotations")
    require(
        [(a["annotation_level"], a["message"]) for a in annotations]
        == [("failure", "Process completed with exit code 1.")],
        "Unexpected gate annotations.",
    )
    log = client.read(f"actions/jobs/{gate['id']}/logs")
    prefix = "OSS check failed: Required checks did not pass: "
    diagnostics = [
        line.partition(" ")[2] for line in log.splitlines() if "OSS check failed:" in line
    ]
    expected = "; ".join(f"{component}: abandoned" for component in sorted(components))
    require(diagnostics == [prefix + expected], "Gate failure was not solely due to the shortage.")


def evaluate(client: GitHub, event: dict, report: Report, sleep: Callable[[int], None]) -> None:
    run = current(client, event, report)
    jobs = client.items(f"actions/runs/{report.run_id}/attempts/{report.attempt}/jobs", "jobs")
    by_name = {j["name"]: j for j in jobs}
    require(
        len({number(j["id"]) for j in jobs}) == len(by_name) == len(jobs)
        and GATE in by_name
        and "ci / macos-source-smoke" in by_name,
        "Missing or ambiguous jobs.",
    )
    allowed_skips = {"audit"}
    if run["event"] == "pull_request":
        allowed_skips.add(PR_FLOOR)
    for job in jobs:
        require(
            job["run_id"] == report.run_id
            and job["run_attempt"] == report.attempt
            and job["head_sha"] == report.sha
            and job["status"] == "completed",
            "Incomplete or mismatched job evidence.",
        )
        name = job["name"]
        if job["conclusion"] == "success" or (
            job["conclusion"] == "skipped" and name in allowed_skips
        ):
            continue
        report.remaining[job["id"]] = (
            name if name in MAC or name in (GATE, "docs / docs", "audit") else "Other check"
        )

    if run["conclusion"] == "success" and not report.remaining:
        report.reason = "GitHub reports success for the replacement and gate."
        return
    require(run["conclusion"] == "failure", "Cancelled or unsupported workflow conclusion.")
    for name, job in by_name.items():
        if name in MAC and job["id"] in report.remaining:
            report.confirmed[job["id"]] = confirm_shortage(client, job)
    require(bool(report.confirmed), "No confirmed macOS allocation failure.")
    gate = by_name[GATE]
    require(
        report.remaining.keys() == report.confirmed.keys() | {gate["id"]},
        "Another check failed, was skipped or was cancelled. Review the original run.",
    )
    check_gate(client, gate, {MAC[report.remaining[i]] for i in report.confirmed})
    require(report.attempt == 1, "Repeated shortage. No further retry for this run.")
    require(client.first_observer(run), "Duplicate notification or missing observer record.")
    sleep(WAIT_SECONDS)
    report.waited = WAIT_SECONDS
    current(client, event, report)
    report.reason = "Only confirmed hosted-runner shortages and the dependent gate remain."
    if len(report.confirmed) == 1:
        report.proposal = f"rerun job {next(iter(report.confirmed))} and its dependent gate"
    else:
        report.proposal = "rerun failed jobs and their dependent gate"


def observe(client: GitHub, event: dict, sleep: Callable[[int], None] = time.sleep) -> Report:
    """Fail closed on incomplete reads, without printing logs, tokens or job text."""
    sha = event["head_sha"]
    require(bool(re.fullmatch("[0-9a-f]{40}", sha)), "Invalid revision.")
    report = Report(number(event["id"]), number(event["run_attempt"]), sha)
    try:
        evaluate(client, event, report, sleep)
    except Refusal as exc:
        report.reason = str(exc)
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError):
        report.reason = "GitHub read failed or evidence incomplete. Review manually."
        report.error = True
    return report


def main() -> None:
    """Only the trusted workflow_run controller can write its own summary."""
    require(
        os.environ["GITHUB_EVENT_NAME"] == "workflow_run"
        and os.environ["GITHUB_REPOSITORY"] == REPO,
        "Unexpected observer context.",
    )
    payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    require(payload["action"] == "completed", "Unexpected notification.")
    client = GitHub(int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"]))
    report = observe(client, payload["workflow_run"])
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as output:
        print(report.summary(), file=output)
    if report.error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
