"""Structured quarantine for suppressed guard scenarios (rat #105).

Source: Software Engineering at Google, ch. 23, "Keeping it green" and
"Failure management", as recorded in the issue: a failing test may be
suppressed only when tagged with a bug filed to the owning team; the
framework queries the bug tracker and prompts cleanup once a tagged
test actually passes for a configured duration (metric: MTTCU, mean
time to clean up); flake-tagged tests are the single exception to the
cleanup prompt. Disabling by commenting out is the named failure mode.
Evidence: established for the mechanism; the record shape, states, and
reconciliation rules below are this unit's design, pinned by tests.

The contract: suppression is a structured, bug-linked record, never a
commented-out scenario. A quarantine record without a bug reference,
an owner, a reason, and a sustained-pass threshold is invalid at load
and at construction, so an untracked suppression fails loudly instead
of silently skipping. Every run reconciles each record against the
tracker before running checks: a closed bug lifts the suppression and
the scenario re-runs as an active check in the same cycle, with no
human step. A quarantined scenario still runs every cycle (that is how
sustained passes are observed), but its outcome is reported in the
quarantined bucket and never counts toward the green total, whether
it passes or fails. Passing for ``sustained_pass_threshold``
consecutive runs emits a cleanup prompt; flake-tagged records are
exempt from the prompt but still require a bug reference and owner.

Boundaries, stated plainly:
- The tracker is a lookup from bug reference to ``BugState``.
  ``GitHubTracker`` is the shipped adapter: it resolves
  ``owner/repo#N`` references against the GitHub API and maps every
  transport or parse failure to ``BugState.UNKNOWN``. An unknown
  state keeps the suppression in force, emits no cleanup prompt,
  and blocks a green reading, because an unverified suppression is
  exactly the silent skip this lifecycle exists to prevent.
- Streaks persist in a JSON file via ``load_streak_entries`` and
  ``save_streak_entries``; the ``quarantine-audit`` CLI loads them before
  the run and saves them after, and CI runs that CLI against the
  repo's ``quarantine.json`` records file on every change, so
  reconciliation happens in a real run, not only in tests. A caller
  that drops the streak file restarts the sustained count rather
  than fabricating one.
- A check that raises is a failing check, active or quarantined. A
  check that returns a non-bool is a programming error and raises,
  because coercing it would invent a verdict.
- ``run_quarantined_chaos_suite`` wires the lifecycle to the real
  guard-absence chaos battery: each ``ChaosScenario`` is a check
  whose pass is its declared-cell result. The generic ``run_suite``
  is the same lifecycle over caller-supplied check callables.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path

from mcp_guard.guard_absence import (
    AbsencePolicy,
    ChaosScenario,
    build_default_scenarios,
    run_scenario,
)

__all__ = [
    "BugState",
    "CheckResult",
    "CheckStatus",
    "GitHubTracker",
    "QuarantineRecord",
    "StreakEntry",
    "SuiteReport",
    "load_quarantine_records",
    "load_streak_entries",
    "main",
    "parse_quarantine_record",
    "run_quarantined_chaos_suite",
    "run_suite",
    "save_streak_entries",
]


class BugState(str, Enum):
    """Tracker state of a quarantine record's linked bug.

    UNKNOWN is the lookup-could-not-answer state. It never lifts a
    suppression and never prompts cleanup.
    """

    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class CheckStatus(str, Enum):
    """Typed outcome bucket for one check in one suite run.

    QUARANTINED is its own bucket: a quarantined check is neither a
    pass nor a failure of the suite, and never enters the green
    total. Its underlying outcome is carried on the result.
    """

    PASSED = "passed"
    FAILED = "failed"
    QUARANTINED = "quarantined"


def _require_text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _require_threshold(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("sustained_pass_threshold must be an integer")  # noqa: TRY004 - validation failures are ValueError by contract
    if value < 1:
        raise ValueError("sustained_pass_threshold must be at least 1")
    return value


@dataclass(frozen=True)
class QuarantineRecord:
    """One suppressed check, bug-linked and owned.

    Every field is required. There is no way to construct a record
    that suppresses a check without naming the bug, the owner, and
    the reason, which is the whole point of the lifecycle.
    """

    check_id: str
    bug_ref: str
    owner: str
    reason: str
    sustained_pass_threshold: int
    flake: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "check_id", _require_text(self.check_id, "check_id"))
        object.__setattr__(self, "bug_ref", _require_text(self.bug_ref, "bug_ref"))
        object.__setattr__(self, "owner", _require_text(self.owner, "owner"))
        object.__setattr__(self, "reason", _require_text(self.reason, "reason"))
        _require_threshold(self.sustained_pass_threshold)
        if not isinstance(self.flake, bool):
            raise ValueError("flake must be a boolean")  # noqa: TRY004 - validation failures are ValueError by contract

    def to_record(self) -> dict[str, object]:
        """Wire form, using the issue's field names."""
        return {
            "check": self.check_id,
            "bug_ref": self.bug_ref,
            "owner": self.owner,
            "reason": self.reason,
            "sustained_pass_threshold": self.sustained_pass_threshold,
            "flake": self.flake,
        }


_RECORD_KEYS = frozenset(
    {"check", "bug_ref", "owner", "reason", "sustained_pass_threshold", "flake"}
)
_REQUIRED_KEYS = _RECORD_KEYS - {"flake"}


def parse_quarantine_record(record: Mapping[str, object]) -> QuarantineRecord:
    """Parse one quarantine record at load; invalid means loud.

    Missing or unknown keys, a missing bug reference or owner, and
    wrong-typed values all raise. An untracked suppression therefore
    fails the load instead of silently skipping its scenario.
    """
    if not isinstance(record, Mapping):
        raise ValueError("quarantine record must be an object")  # noqa: TRY004 - parse failures are ValueError by contract
    unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
    if unknown:
        raise ValueError(f"unknown quarantine record keys: {', '.join(unknown)}")
    missing = sorted(key for key in _REQUIRED_KEYS if key not in record)
    if missing:
        raise ValueError(f"quarantine record missing keys: {', '.join(missing)}")
    check_id = record["check"]
    bug_ref = record["bug_ref"]
    owner = record["owner"]
    reason = record["reason"]
    threshold = record["sustained_pass_threshold"]
    flake = record.get("flake", False)
    if not isinstance(check_id, str):
        raise ValueError("check must be a string")  # noqa: TRY004 - parse failures are ValueError by contract
    if not isinstance(bug_ref, str):
        raise ValueError("bug_ref must be a string")  # noqa: TRY004 - parse failures are ValueError by contract
    if not isinstance(owner, str):
        raise ValueError("owner must be a string")  # noqa: TRY004 - parse failures are ValueError by contract
    if not isinstance(reason, str):
        raise ValueError("reason must be a string")  # noqa: TRY004 - parse failures are ValueError by contract
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise ValueError("sustained_pass_threshold must be an integer")  # noqa: TRY004 - parse failures are ValueError by contract
    if not isinstance(flake, bool):
        raise ValueError("flake must be a boolean")  # noqa: TRY004 - parse failures are ValueError by contract
    return QuarantineRecord(
        check_id=check_id,
        bug_ref=bug_ref,
        owner=owner,
        reason=reason,
        sustained_pass_threshold=threshold,
        flake=flake,
    )


@dataclass(frozen=True)
class CheckResult:
    """One check's outcome in one run, with its quarantine context."""

    check_id: str
    status: CheckStatus
    passed: bool
    quarantine: QuarantineRecord | None
    bug_state: BugState | None
    lifted: bool
    streak_after: int
    cleanup_prompt: bool

    def __post_init__(self) -> None:
        if not isinstance(self.status, CheckStatus):
            raise ValueError("status must be a CheckStatus")  # noqa: TRY004 - validation failures are ValueError by contract
        if not isinstance(self.passed, bool):
            raise ValueError("passed must be a boolean")  # noqa: TRY004 - validation failures are ValueError by contract
        if self.status is CheckStatus.PASSED and not self.passed:
            raise ValueError("a PASSED result must have passed")
        if self.status is CheckStatus.FAILED and self.passed:
            raise ValueError("a FAILED result must not have passed")
        if self.bug_state is not None and not isinstance(self.bug_state, BugState):
            raise ValueError("bug_state must be a BugState or None")
        if self.quarantine is not None and self.quarantine.check_id != self.check_id:
            raise ValueError("quarantine record must bind to the result check")
        if self.status is CheckStatus.QUARANTINED:
            if self.quarantine is None:
                raise ValueError("a QUARANTINED result must carry its record")
            if self.bug_state not in (BugState.OPEN, BugState.UNKNOWN):
                raise ValueError("a QUARANTINED result needs an open or unknown bug")
        if (
            self.status is not CheckStatus.QUARANTINED
            and self.quarantine is not None
            and not self.lifted
        ):
            raise ValueError("an active result with a record must be lifted")
        if self.lifted and self.bug_state is not BugState.CLOSED:
            raise ValueError("only a closed bug lifts a quarantine")
        if self.cleanup_prompt:
            if self.status is not CheckStatus.QUARANTINED or self.quarantine is None:
                raise ValueError("only a quarantined check prompts cleanup")
            if not self.passed or self.quarantine.flake:
                raise ValueError("a cleanup prompt needs a sustained non-flake pass")
            if self.streak_after < self.quarantine.sustained_pass_threshold:
                raise ValueError("a cleanup prompt needs the threshold streak")
        if isinstance(self.streak_after, bool) or not isinstance(self.streak_after, int):
            raise ValueError("streak_after must be an integer")  # noqa: TRY004 - validation failures are ValueError by contract
        if self.streak_after < 0:
            raise ValueError("streak_after must be non-negative")


@dataclass(frozen=True)
class SuiteReport:
    """One suite run: quarantined listed separately, never green.

    ``green_total`` counts active passes only. ``is_green`` requires
    no active failure and no unverified suppression (a quarantined
    check whose tracker state is UNKNOWN); a verified quarantine
    does not break green, it is reported next to it.
    """

    results: tuple[CheckResult, ...]

    def __post_init__(self) -> None:
        if not self.results:
            raise ValueError("a suite report covers at least one result")
        ids = [result.check_id for result in self.results]
        if len(set(ids)) != len(ids):
            raise ValueError("suite results must carry unique check ids")

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.status is CheckStatus.PASSED)

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if r.status is CheckStatus.FAILED)

    @property
    def quarantined_count(self) -> int:
        return sum(1 for r in self.results if r.status is CheckStatus.QUARANTINED)

    @property
    def green_total(self) -> int:
        """Passes that count toward green: active passes only."""
        return self.passed_count

    @property
    def quarantined(self) -> tuple[CheckResult, ...]:
        return tuple(r for r in self.results if r.status is CheckStatus.QUARANTINED)

    @property
    def lifted(self) -> tuple[CheckResult, ...]:
        """Suppressions lifted this run by a closed bug."""
        return tuple(r for r in self.results if r.lifted)

    @property
    def cleanup_prompts(self) -> tuple[str, ...]:
        """Check ids whose sustained passes prompt quarantine removal."""
        return tuple(r.check_id for r in self.results if r.cleanup_prompt)

    @property
    def tracker_unknown_count(self) -> int:
        return sum(
            1
            for r in self.results
            if r.status is CheckStatus.QUARANTINED and r.bug_state is BugState.UNKNOWN
        )

    @property
    def is_green(self) -> bool:
        # A suite with zero active passes never reads green, even if
        # every check is quarantined: green_total 0 is not green.
        return self.passed_count > 0 and self.failed_count == 0 and self.tracker_unknown_count == 0

    def to_dict(self) -> dict[str, object]:
        """JSON report: quarantined listed separately, prompts named."""
        return {
            "total": self.total,
            "passed": self.passed_count,
            "failed": self.failed_count,
            "quarantined": self.quarantined_count,
            "green_total": self.green_total,
            "is_green": self.is_green,
            "tracker_unknown": self.tracker_unknown_count,
            "cleanup_prompts": [
                {
                    "check": r.check_id,
                    "bug_ref": r.quarantine.bug_ref if r.quarantine else None,
                    "owner": r.quarantine.owner if r.quarantine else None,
                    "streak": r.streak_after,
                }
                for r in self.results
                if r.cleanup_prompt
            ],
            "lifted": [r.check_id for r in self.lifted],
            "results": [
                {
                    "check": r.check_id,
                    "status": r.status.value,
                    "passed": r.passed,
                    "bug_state": r.bug_state.value if r.bug_state else None,
                    "lifted": r.lifted,
                    "streak": r.streak_after,
                    "cleanup_prompt": r.cleanup_prompt,
                }
                for r in self.results
            ],
        }

    def next_streaks(self) -> dict[str, int]:
        """Streaks to persist for still-quarantined checks."""
        return {r.check_id: r.streak_after for r in self.quarantined}


def _run_check(check_id: str, check: Callable[[], bool]) -> bool:
    try:
        outcome = check()
    except Exception:  # noqa: BLE001 - a crashing check is a failing check, never a skip
        return False
    if not isinstance(outcome, bool):
        raise ValueError(f"check {check_id} must return a bool")  # noqa: TRY004 - validation failures are ValueError by contract
    return outcome


def run_suite(
    checks: Mapping[str, Callable[[], bool]],
    quarantines: tuple[QuarantineRecord, ...],
    tracker: Callable[[str], BugState],
    prior_streaks: Mapping[str, int],
) -> SuiteReport:
    """Run one suite cycle with tracker-reconciled quarantine.

    Reconciliation happens before any check runs: each quarantine
    record's bug is looked up, a closed bug lifts the suppression
    for this same cycle, and an unknown state keeps the suppression
    unverified (suite not green, no cleanup prompt). Quarantined
    checks still run so sustained passes are observed; their streak
    increments on a pass and resets on a failure or crash.
    """
    if not checks:
        raise ValueError("cannot run an empty suite")
    for check_id, check in checks.items():
        if _require_text(check_id, "check_id") != check_id:
            raise ValueError(f"check_id {check_id!r} must not carry padding")
        if not callable(check):
            raise ValueError(f"check {check_id} must be callable")  # noqa: TRY004 - validation failures are ValueError by contract
    records: dict[str, QuarantineRecord] = {}
    for candidate in quarantines:
        if not isinstance(candidate, QuarantineRecord):
            raise ValueError("quarantines must be QuarantineRecord values")  # noqa: TRY004 - validation failures are ValueError by contract
        if candidate.check_id in records:
            raise ValueError(f"duplicate quarantine for check {candidate.check_id}")
        if candidate.check_id not in checks:
            raise ValueError(f"quarantine names unknown check {candidate.check_id}")
        records[candidate.check_id] = candidate
    for check_id, streak in prior_streaks.items():
        # Streaks for checks no longer quarantined are pruned, not
        # rejected: removing a record after a cleanup prompt is the
        # normal end of the lifecycle and must not break the next run.
        if isinstance(streak, bool) or not isinstance(streak, int) or streak < 0:
            raise ValueError(f"prior streak for {check_id} must be a non-negative integer")

    streaks = {cid: prior_streaks.get(cid, 0) for cid in records}
    bug_states: dict[str, BugState] = {}
    by_bug_ref: dict[str, BugState] = {}
    for check_id, rec in records.items():
        if rec.bug_ref not in by_bug_ref:
            try:
                state = tracker(rec.bug_ref)
            except Exception:  # noqa: BLE001 - a tracker that raises cannot answer: UNKNOWN, never a lift
                state = BugState.UNKNOWN
            if not isinstance(state, BugState):
                raise ValueError(f"tracker must return a BugState for {rec.bug_ref}")
            by_bug_ref[rec.bug_ref] = state
        bug_states[check_id] = by_bug_ref[rec.bug_ref]

    results: list[CheckResult] = []
    for check_id, check in checks.items():
        record = records.get(check_id)
        passed = _run_check(check_id, check)
        if record is None:
            results.append(
                CheckResult(
                    check_id=check_id,
                    status=CheckStatus.PASSED if passed else CheckStatus.FAILED,
                    passed=passed,
                    quarantine=None,
                    bug_state=None,
                    lifted=False,
                    streak_after=0,
                    cleanup_prompt=False,
                )
            )
            continue
        state = bug_states[check_id]
        if state is BugState.CLOSED:
            results.append(
                CheckResult(
                    check_id=check_id,
                    status=CheckStatus.PASSED if passed else CheckStatus.FAILED,
                    passed=passed,
                    quarantine=record,
                    bug_state=state,
                    lifted=True,
                    streak_after=0,
                    cleanup_prompt=False,
                )
            )
            continue
        streak = streaks[check_id] + 1 if passed else 0
        prompt = (
            passed
            and not record.flake
            and state is BugState.OPEN
            and streak >= record.sustained_pass_threshold
        )
        results.append(
            CheckResult(
                check_id=check_id,
                status=CheckStatus.QUARANTINED,
                passed=passed,
                quarantine=record,
                bug_state=state,
                lifted=False,
                streak_after=streak,
                cleanup_prompt=prompt,
            )
        )
    return SuiteReport(results=tuple(results))


def run_quarantined_chaos_suite(
    scenarios: tuple[ChaosScenario, ...],
    quarantines: tuple[QuarantineRecord, ...],
    tracker: Callable[[str], BugState],
    prior_streaks: Mapping[str, int],
    policy: AbsencePolicy | None,
) -> SuiteReport:
    """Run the guard-absence chaos battery under quarantine.

    Each scenario is a check whose pass is its declared-cell result,
    so a suppressed chaos scenario is reconciled, streaked, and
    reported exactly like any other quarantined check.
    """
    if not scenarios:
        raise ValueError("cannot run an empty scenario battery")
    ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("scenario ids must be unique")
    checks: dict[str, Callable[[], bool]] = {
        scenario.scenario_id: partial(_scenario_passed, scenario, policy) for scenario in scenarios
    }
    return run_suite(checks, quarantines, tracker, prior_streaks)


def _scenario_passed(scenario: ChaosScenario, policy: AbsencePolicy | None) -> bool:
    return run_scenario(scenario, policy=policy).passed


_BUG_REF_RE = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)#([0-9]+)$")


class GitHubTracker:
    """Tracker adapter resolving ``owner/repo#N`` via the GitHub API.

    Every failure mode maps to UNKNOWN: a malformed reference, a
    transport error, a non-200 answer, or a payload without a
    recognizable state. UNKNOWN never lifts a suppression, so a
    tracker outage cannot silently un-suppress or green a suite.
    ``fetch_json`` is injectable so tests never touch the network;
    the default fetch is stdlib urllib against api.github.com, with
    ``GITHUB_TOKEN`` honored when present in the environment.
    """

    def __init__(
        self,
        fetch_json: Callable[[str], Mapping[str, object]] | None,
    ) -> None:
        self._fetch_json = fetch_json if fetch_json is not None else _github_fetch_json

    def __call__(self, bug_ref: str) -> BugState:
        match = _BUG_REF_RE.match(bug_ref)
        if match is None:
            return BugState.UNKNOWN
        owner, repo, number = match.groups()
        url = f"https://api.github.com/repos/{owner}/{repo}/issues/{number}"
        try:
            payload = self._fetch_json(url)
        except Exception:  # noqa: BLE001 - any tracker failure is UNKNOWN, never a lift
            return BugState.UNKNOWN
        state = payload.get("state")
        if state == "open":
            return BugState.OPEN
        if state == "closed":
            return BugState.CLOSED
        return BugState.UNKNOWN


def _github_fetch_json(url: str) -> Mapping[str, object]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "mcp-guard-quarantine",
    }
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    # Fixed https://api.github.com URL built from a regex-validated
    # owner/repo#N reference; no caller-controlled scheme or host.
    with urllib.request.urlopen(request, timeout=30) as response:  # nosec B310
        payload: object = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("tracker payload must be a JSON object")  # noqa: TRY004 - parse failures are ValueError by contract
    return payload


def load_quarantine_records(path: Path) -> tuple[QuarantineRecord, ...]:
    """Load the records file: a JSON list of quarantine records.

    An invalid record fails the load loudly; there is no partial
    load that suppresses some checks and drops others silently.
    """
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("quarantine records file must hold a JSON list")  # noqa: TRY004 - parse failures are ValueError by contract
    records: list[QuarantineRecord] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("each quarantine record must be a JSON object")  # noqa: TRY004 - parse failures are ValueError by contract
        records.append(parse_quarantine_record(item))
    return tuple(records)


@dataclass(frozen=True)
class StreakEntry:
    """Persisted sustained-pass streak, bound to its bug reference.

    Binding matters: replacing a record with a new bug for the same
    check must not inherit the old suppression's streak, so an entry
    whose bug_ref differs from the current record is pruned at load.
    """

    streak: int
    bug_ref: str

    def __post_init__(self) -> None:
        if isinstance(self.streak, bool) or not isinstance(self.streak, int):
            raise ValueError("streak must be an integer")  # noqa: TRY004 - validation failures are ValueError by contract
        if self.streak < 0:
            raise ValueError("streak must be non-negative")
        _require_text(self.bug_ref, "bug_ref")


def load_streak_entries(path: Path) -> dict[str, StreakEntry]:
    """Load persisted streak entries; a missing file starts at zero."""
    if not path.exists():
        return {}
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("streaks file must hold a JSON object")  # noqa: TRY004 - parse failures are ValueError by contract
    entries: dict[str, StreakEntry] = {}
    for check_id, raw in data.items():
        if not isinstance(raw, dict):
            raise ValueError(f"streak entry for {check_id} must be an object")  # noqa: TRY004 - parse failures are ValueError by contract
        streak = raw.get("streak")
        bug_ref = raw.get("bug_ref")
        if isinstance(streak, bool) or not isinstance(streak, int):
            raise ValueError(f"streak for {check_id} must be an integer")  # noqa: TRY004 - parse failures are ValueError by contract
        if not isinstance(bug_ref, str):
            raise ValueError(f"bug_ref for {check_id} must be a string")  # noqa: TRY004 - parse failures are ValueError by contract
        entries[str(check_id)] = StreakEntry(streak=streak, bug_ref=bug_ref)
    return entries


def save_streak_entries(path: Path, entries: Mapping[str, StreakEntry]) -> None:
    """Persist streak entries atomically: write beside, then replace."""
    payload = {
        check_id: {"streak": entry.streak, "bug_ref": entry.bug_ref}
        for check_id, entry in entries.items()
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: Sequence[str]) -> int:
    """Run the chaos battery under the repo's quarantine records.

    Usage: quarantine-audit --records quarantine.json
    --streaks quarantine-streaks.json --tracker github|none

    Prints the suite report as JSON, cleanup prompts included with
    owner and bug ref. Exit 0 when green, 1 when not green (the
    report still prints), 2 on input errors. Streaks are loaded
    before the run and saved after it, so sustained-pass counting
    survives across runs. ``--tracker none`` reconciles nothing:
    every record reads UNKNOWN and a quarantined suite cannot read
    green, which is the honest offline behavior.
    """
    args = list(argv)
    options: dict[str, str] = {}
    while args:
        flag = args.pop(0)
        if flag not in ("--records", "--streaks", "--tracker") or not args:
            print(f"quarantine-audit: bad argument {flag!r}", file=sys.stderr)
            return 2
        options[flag] = args.pop(0)
    if set(options) != {"--records", "--streaks", "--tracker"}:
        print(
            "usage: quarantine-audit --records FILE --streaks FILE --tracker github|none",
            file=sys.stderr,
        )
        return 2
    if options["--tracker"] not in ("github", "none"):
        print("quarantine-audit: --tracker must be github or none", file=sys.stderr)
        return 2
    records_path = Path(options["--records"])
    streaks_path = Path(options["--streaks"])
    try:
        records = load_quarantine_records(records_path)
        entries = load_streak_entries(streaks_path)
    except (OSError, ValueError) as error:
        print(f"quarantine-audit input error: {error}", file=sys.stderr)
        return 2
    tracker: Callable[[str], BugState]
    if options["--tracker"] == "github":
        tracker = GitHubTracker(None)
    else:
        tracker = _unknown_tracker
    # An entry only counts for the record it was bound to: a new bug
    # for the same check starts its sustained count from zero, and
    # entries for removed records are pruned.
    streaks = {
        record.check_id: entries[record.check_id].streak
        for record in records
        if record.check_id in entries and entries[record.check_id].bug_ref == record.bug_ref
    }
    try:
        report = run_quarantined_chaos_suite(
            build_default_scenarios(), records, tracker, streaks, None
        )
    except ValueError as error:
        print(f"quarantine-audit input error: {error}", file=sys.stderr)
        return 2
    by_check = {record.check_id: record for record in records}
    next_entries = {
        check_id: StreakEntry(streak=streak, bug_ref=by_check[check_id].bug_ref)
        for check_id, streak in report.next_streaks().items()
    }
    try:
        save_streak_entries(streaks_path, next_entries)
    except OSError as error:
        print(f"quarantine-audit streak save error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    _surface_prompts(report)
    return 0 if report.is_green else 1


def _surface_prompts(report: SuiteReport) -> None:
    """Deliver cleanup and removal prompts where owners will see them.

    In GitHub Actions each prompt becomes a warning annotation on
    the run and a line in the job summary, naming check, owner, and
    bug ref. Outside Actions the prompts print to stderr, so a
    local run cannot bury them in the JSON report either.
    """
    lines: list[str] = []
    for result in report.results:
        if result.cleanup_prompt and result.quarantine is not None:
            lines.append(
                f"quarantine cleanup prompt: {result.check_id} passed "
                f"{result.streak_after} consecutive runs; owner "
                f"{result.quarantine.owner}, bug {result.quarantine.bug_ref}; "
                "remove the quarantine record or close the bug"
            )
        if result.lifted and result.quarantine is not None:
            lines.append(
                f"quarantine lifted: {result.check_id} bug "
                f"{result.quarantine.bug_ref} is closed; owner "
                f"{result.quarantine.owner}, remove the quarantine record"
            )
    if not lines:
        return
    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for line in lines:
        if in_actions:
            # Workflow commands are read from stdout by the runner.
            print(f"::warning title=quarantine::{line}")
        else:
            print(line, file=sys.stderr)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if in_actions and summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as summary:
                summary.write("## Quarantine prompts\n\n")
                for line in lines:
                    summary.write(f"- {line}\n")
        except OSError:
            pass


def _unknown_tracker(bug_ref: str) -> BugState:
    return BugState.UNKNOWN
