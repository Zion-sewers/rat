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
- The tracker is a caller-supplied lookup from bug reference to
  ``BugState``. This module does not talk to a tracker, and a lookup
  that cannot answer returns ``BugState.UNKNOWN``: the suppression
  stays in force, no cleanup prompt is emitted, and the suite does
  not read green, because an unverified suppression is exactly the
  silent skip this lifecycle exists to prevent.
- Streaks are caller-persisted state. The report carries the streaks
  to persist for the next run; this module stores nothing between
  runs, so a caller that drops the streaks restarts the sustained
  count rather than fabricating one.
- A check that raises is a failing check, active or quarantined. A
  check that returns a non-bool is a programming error and raises,
  because coercing it would invent a verdict.
- ``run_quarantined_chaos_suite`` wires the lifecycle to the real
  guard-absence chaos battery: each ``ChaosScenario`` is a check
  whose pass is its declared-cell result. The generic ``run_suite``
  is the same lifecycle over caller-supplied check callables.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import partial

from mcp_guard.guard_absence import AbsencePolicy, ChaosScenario, run_scenario

__all__ = [
    "BugState",
    "CheckResult",
    "CheckStatus",
    "QuarantineRecord",
    "SuiteReport",
    "parse_quarantine_record",
    "run_quarantined_chaos_suite",
    "run_suite",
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
    missing = sorted(key for key in _RECORD_KEYS if key not in record)
    if missing:
        raise ValueError(f"quarantine record missing keys: {', '.join(missing)}")
    check_id = record["check"]
    bug_ref = record["bug_ref"]
    owner = record["owner"]
    reason = record["reason"]
    threshold = record["sustained_pass_threshold"]
    flake = record["flake"]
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
        if self.status is CheckStatus.QUARANTINED and self.quarantine is None:
            raise ValueError("a QUARANTINED result must carry its record")
        if self.lifted and self.bug_state is not BugState.CLOSED:
            raise ValueError("only a closed bug lifts a quarantine")
        if self.cleanup_prompt and self.status is not CheckStatus.QUARANTINED:
            raise ValueError("only a quarantined check prompts cleanup")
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
        return self.failed_count == 0 and self.tracker_unknown_count == 0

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
    for check_id in checks:
        _require_text(check_id, "check_id")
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
        if check_id not in records:
            raise ValueError(f"prior streak for non-quarantined check {check_id}")
        if isinstance(streak, bool) or not isinstance(streak, int) or streak < 0:
            raise ValueError(f"prior streak for {check_id} must be a non-negative integer")

    streaks = {cid: prior_streaks.get(cid, 0) for cid in records}
    bug_states: dict[str, BugState] = {}
    for check_id, rec in records.items():
        state = tracker(rec.bug_ref)
        if not isinstance(state, BugState):
            raise ValueError(f"tracker must return a BugState for {rec.bug_ref}")  # noqa: TRY004 - validation failures are ValueError by contract
        bug_states[check_id] = state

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
