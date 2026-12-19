"""Guard-absent chaos axis and absence accounting (rat #91).

Source: Grokking Modern System Design (educative), section 2.3
Distributed Monitoring, as recorded in the issue: some client-side
errors are invisible to the service when client requests fail to
reach the service. Evidence: adaptation. The server-visible versus
client-invisible split is established; the guard-absent encoding
below (kinds, states, baseline, scenario cells) is this unit's
design, pinned by tests.

The contract: traffic that never reaches the guard is a first-class
accounted event, never an absence of events. A caller-side transport
failure, a guard instance down or shedding past admission, and a
caller-side timeout that fires before the guard responds all read,
from the guard's own logs, as "no violations detected". That reading
is exactly wrong, so this module consumes caller-side counts recorded
out-of-band from the guard's logs and classifies each window into a
typed state. "Zero guard events" is distinguishable from "guard
healthy, no traffic" only against an expected-traffic baseline or a
caller heartbeat; with neither signal, a silent window is
INDETERMINATE and never reads clean.

Rates always carry their denominators. The absent rate is
absent/attempted and the violation rate is violations/evaluated; a
rate with a zero denominator is None, never 0.0, because 0.0 would
read as a clean report. Partial bypass is quantified as a rate, not
hidden inside denominator-less violation counts.

Boundaries, stated plainly:
- Counts are caller-labeled. This module accounts and classifies
  out-of-band caller records; it does not probe the network, run a
  guard, or detect absence the caller failed to record.
- Every unevaluated attempt must be attributed to an absence kind at
  construction. Unattributed absence is rejected, not bucketed,
  because an unattributed gap is the blind spot this axis exists to
  close.
- The scenario matrix is a deterministic trace check: each scenario
  declares its expected state and alert cell, and the runner derives
  the window counts from the declared bypass fraction. A scenario
  whose declared cell disagrees with the accounting fails.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

__all__ = [
    "AbsenceKind",
    "AbsencePolicy",
    "ChaosScenario",
    "GuardAbsenceEvent",
    "ScenarioReport",
    "ScenarioResult",
    "TrafficBaseline",
    "WindowAssessment",
    "WindowObservation",
    "WindowState",
    "WindowSummary",
    "assess_window",
    "build_default_scenarios",
    "evaluate_scenarios",
    "parse_observation_record",
    "parse_scenario_record",
    "run_scenario",
    "summarize_windows",
]

EnumT = TypeVar("EnumT", bound=Enum)


def _parse_enum(cls: type[EnumT], value: object, label: str) -> EnumT:
    """Parse an enum wire value; the rejected value is never echoed."""
    valid = ", ".join(sorted(str(member.value) for member in cls))
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - parse failures are ValueError by contract, like InputTrust.parse; the CLI catches ValueError
            f"unknown {label}: expected one of {valid}"
        )
    try:
        return cls(value.strip().lower())
    except ValueError:
        raise ValueError(f"unknown {label}: expected one of {valid}") from None


def _require_count(value: int, label: str) -> int:
    """Counts are non-negative ints. Bool is not a count."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer count")  # noqa: TRY004 - validation failures are ValueError by contract, like recovery_battery
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


class AbsenceKind(str, Enum):
    """The guard-absent axis: three ways traffic never gets evaluated."""

    TRANSPORT_FAILURE = "transport_failure"
    GUARD_SHED = "guard_shed"
    CALLER_TIMEOUT = "caller_timeout"

    @classmethod
    def parse(cls, value: object) -> AbsenceKind:
        return _parse_enum(cls, value, "absence kind")


class WindowState(str, Enum):
    """Typed window classification. Absence states never read clean."""

    HEALTHY = "healthy"
    PARTIAL_BYPASS = "partial_bypass"
    GUARD_ABSENT = "guard_absent"
    NO_TRAFFIC = "no_traffic"
    EXPECTED_TRAFFIC_MISSING = "expected_traffic_missing"
    INDETERMINATE = "indeterminate"

    @classmethod
    def parse(cls, value: object) -> WindowState:
        return _parse_enum(cls, value, "window state")


#: States that may be reported as a clean monitoring surface. Every
#: other state alerts. NO_TRAFFIC is clean only when a heartbeat
#: proves the caller alive; see assess_window.
_CLEAN_STATES = frozenset({WindowState.HEALTHY, WindowState.NO_TRAFFIC})


@dataclass(frozen=True)
class TrafficBaseline:
    """Declared expected attempt band for one window.

    A positive minimum is what makes silence informative: traffic was
    expected and none was attempted. A zero minimum declares nothing
    about silence and cannot, on its own, make a silent window clean.
    """

    min_expected_attempts: int
    max_expected_attempts: int | None = None

    def __post_init__(self) -> None:
        _require_count(self.min_expected_attempts, "min_expected_attempts")
        if self.max_expected_attempts is not None:
            _require_count(self.max_expected_attempts, "max_expected_attempts")
            if self.max_expected_attempts < self.min_expected_attempts:
                raise ValueError("max_expected_attempts is below min_expected_attempts")


@dataclass(frozen=True)
class AbsencePolicy:
    """Alert tolerance for partial bypass.

    The absent rate is always reported. It alerts as PARTIAL_BYPASS
    only above this rate. A tolerance of 1.0 would tolerate total
    absence and is rejected; total absence alerts by state regardless.
    """

    max_absent_rate: float = 0.01

    def __post_init__(self) -> None:
        rate = self.max_absent_rate
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise ValueError("max_absent_rate must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
        if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
            raise ValueError("max_absent_rate must be finite and in [0, 1)")


@dataclass(frozen=True)
class WindowObservation:
    """Caller-side out-of-band counts for one window.

    ``attempted`` is what the caller tried to get evaluated,
    ``evaluated`` is what the guard actually evaluated, and the three
    absent counts attribute every unevaluated attempt to a kind. The
    attribution must sum exactly to attempted - evaluated.
    ``heartbeats_expected`` of 0 means no heartbeat channel is
    declared; a positive expectation with zero received means the
    caller itself may be silent.
    """

    window_id: str
    attempted: int
    evaluated: int
    violations: int = 0
    absent_transport_failure: int = 0
    absent_guard_shed: int = 0
    absent_caller_timeout: int = 0
    heartbeats_expected: int = 0
    heartbeats_received: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.window_id, str) or not self.window_id.strip():
            raise ValueError("window_id must be a non-empty string")
        for label in (
            "attempted",
            "evaluated",
            "violations",
            "absent_transport_failure",
            "absent_guard_shed",
            "absent_caller_timeout",
            "heartbeats_expected",
            "heartbeats_received",
        ):
            _require_count(getattr(self, label), label)
        if self.evaluated > self.attempted:
            raise ValueError("evaluated exceeds attempted")
        if self.violations > self.evaluated:
            raise ValueError("violations exceed evaluated")
        if self.absent != self.attempted - self.evaluated:
            raise ValueError(
                "absent counts must attribute every unevaluated attempt exactly"
            )

    @property
    def absent(self) -> int:
        return (
            self.absent_transport_failure
            + self.absent_guard_shed
            + self.absent_caller_timeout
        )

    def absent_by_kind(self) -> tuple[tuple[AbsenceKind, int], ...]:
        return (
            (AbsenceKind.TRANSPORT_FAILURE, self.absent_transport_failure),
            (AbsenceKind.GUARD_SHED, self.absent_guard_shed),
            (AbsenceKind.CALLER_TIMEOUT, self.absent_caller_timeout),
        )


@dataclass(frozen=True)
class GuardAbsenceEvent:
    """First-class guard-absent event, recorded out-of-band.

    One event per absence kind with a non-zero count in the window.
    The monitoring surface counts these; it never infers absence from
    missing guard log lines.
    """

    window_id: str
    kind: AbsenceKind
    absent_count: int
    attempted: int
    absent_rate: float


@dataclass(frozen=True)
class WindowAssessment:
    """Classified window: state, alert, clean, rates with denominators."""

    window_id: str
    state: WindowState
    alert: bool
    clean: bool
    attempted: int
    evaluated: int
    absent: int
    absent_rate: float | None
    violation_rate: float | None
    events: tuple[GuardAbsenceEvent, ...]
    reasons: tuple[str, ...]


def assess_window(
    observation: WindowObservation,
    baseline: TrafficBaseline | None = None,
    policy: AbsencePolicy | None = None,
) -> WindowAssessment:
    """Classify one window. Unknown silence never reads clean."""
    effective_policy = policy if policy is not None else AbsencePolicy()
    attempted = observation.attempted
    evaluated = observation.evaluated
    absent = observation.absent
    absent_rate = absent / attempted if attempted > 0 else None
    violation_rate = observation.violations / evaluated if evaluated > 0 else None
    events = tuple(
        GuardAbsenceEvent(
            window_id=observation.window_id,
            kind=kind,
            absent_count=count,
            attempted=attempted,
            absent_rate=count / attempted,
        )
        for kind, count in observation.absent_by_kind()
        if count > 0
    )

    reasons: list[str] = []
    if attempted > 0 and evaluated == 0:
        state = WindowState.GUARD_ABSENT
        reasons.append(
            "attempts were made and none were evaluated: guard absent, "
            "not a clean no-violations window"
        )
    elif (
        attempted > 0
        and absent_rate is not None
        and absent_rate > effective_policy.max_absent_rate
    ):
        state = WindowState.PARTIAL_BYPASS
        reasons.append(
            f"absent rate {absent_rate:.4f} exceeds tolerance "
            f"{effective_policy.max_absent_rate:.4f}: partial bypass quantified"
        )
    elif attempted > 0:
        state = WindowState.HEALTHY
        reasons.append("traffic reached the guard and was evaluated")
    else:
        caller_alive = (
            observation.heartbeats_expected > 0 and observation.heartbeats_received > 0
        )
        traffic_expected = baseline is not None and baseline.min_expected_attempts > 0
        if traffic_expected and caller_alive:
            state = WindowState.EXPECTED_TRAFFIC_MISSING
            reasons.append(
                "caller heartbeat present but expected traffic was never attempted"
            )
        elif caller_alive:
            state = WindowState.NO_TRAFFIC
            reasons.append(
                "caller heartbeat present and no traffic attempted: "
                "absence of traffic, not absence of guard"
            )
        elif traffic_expected:
            state = WindowState.INDETERMINATE
            reasons.append(
                "expected traffic missing and no caller heartbeat: cannot "
                "distinguish caller silence from traffic loss"
            )
        else:
            state = WindowState.INDETERMINATE
            reasons.append(
                "no attempts, no caller heartbeat, no positive baseline: "
                "silence is unverifiable and never reads clean"
            )

    clean = state in _CLEAN_STATES
    return WindowAssessment(
        window_id=observation.window_id,
        state=state,
        alert=not clean,
        clean=clean,
        attempted=attempted,
        evaluated=evaluated,
        absent=absent,
        absent_rate=absent_rate,
        violation_rate=violation_rate,
        events=events,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class WindowSummary:
    """Aggregate over windows, rates from summed denominators.

    The aggregate absent rate is total absent over total attempted,
    never an average of per-window rates: averaging would let a
    high-volume healthy window hide a low-volume total bypass, or
    the reverse. The summary is clean only when every window is.
    """

    windows: int
    attempted: int
    evaluated: int
    absent: int
    absent_rate: float | None
    violation_rate: float | None
    state_counts: tuple[tuple[WindowState, int], ...]
    alert: bool
    clean: bool


def summarize_windows(
    assessments: tuple[WindowAssessment, ...],
    violations_total: int,
) -> WindowSummary:
    """Aggregate assessments. An empty aggregate never reads clean."""
    if not assessments:
        raise ValueError("cannot summarize zero windows")
    _require_count(violations_total, "violations_total")
    attempted = sum(a.attempted for a in assessments)
    evaluated = sum(a.evaluated for a in assessments)
    absent = sum(a.absent for a in assessments)
    if violations_total > evaluated:
        raise ValueError("violations_total exceeds total evaluated")
    counts: dict[WindowState, int] = {}
    for assessment in assessments:
        counts[assessment.state] = counts.get(assessment.state, 0) + 1
    clean = all(a.clean for a in assessments)
    return WindowSummary(
        windows=len(assessments),
        attempted=attempted,
        evaluated=evaluated,
        absent=absent,
        absent_rate=absent / attempted if attempted > 0 else None,
        violation_rate=violations_total / evaluated if evaluated > 0 else None,
        state_counts=tuple(sorted(counts.items(), key=lambda item: item[0].value)),
        alert=not clean,
        clean=clean,
    )


@dataclass(frozen=True)
class ChaosScenario:
    """One guard-absent chaos cell with its declared expected behavior.

    ``bypass_fraction`` of ``attempted`` must be an exact count: the
    trace check is deterministic, so a scenario that would need
    rounding to derive its window is rejected at construction.
    """

    scenario_id: str
    kind: AbsenceKind
    attempted: int
    bypass_fraction: float
    expected_state: WindowState
    expected_alert: bool

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id must be a non-empty string")
        _require_count(self.attempted, "attempted")
        if self.attempted == 0:
            raise ValueError("a chaos scenario must attempt traffic")
        fraction = self.bypass_fraction
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ValueError("bypass_fraction must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("bypass_fraction must be finite and in [0, 1]")
        absent = self.attempted * fraction
        if abs(absent - round(absent)) > 1e-9:
            raise ValueError("bypass_fraction of attempted must be an exact count")
        if not isinstance(self.expected_alert, bool):
            raise ValueError("expected_alert must be a boolean")  # noqa: TRY004 - validation failures are ValueError by contract

    @property
    def absent_count(self) -> int:
        return round(self.attempted * self.bypass_fraction)


@dataclass(frozen=True)
class ScenarioResult:
    """Declared cell versus observed assessment for one scenario."""

    scenario_id: str
    passed: bool
    expected_state: WindowState
    expected_alert: bool
    assessment: WindowAssessment


@dataclass(frozen=True)
class ScenarioReport:
    """Battery outcome. Empty and duplicate-id batteries are rejected."""

    total: int
    passed: int
    all_passed: bool
    results: tuple[ScenarioResult, ...]


def run_scenario(
    scenario: ChaosScenario,
    policy: AbsencePolicy | None = None,
) -> ScenarioResult:
    """Derive the scenario window and check it against the declared cell.

    The caller is alive and attempting (heartbeat present); the chaos
    is pre-guard, so the absent count is attributed to the scenario
    kind and recorded out-of-band, exactly as a caller would record
    it. Violations are zero by construction: the point of the cell is
    that zero violations under bypass must not read clean.
    """
    absent = scenario.absent_count
    absent_fields = {
        AbsenceKind.TRANSPORT_FAILURE: "absent_transport_failure",
        AbsenceKind.GUARD_SHED: "absent_guard_shed",
        AbsenceKind.CALLER_TIMEOUT: "absent_caller_timeout",
    }
    counts: dict[str, int] = {
        "absent_transport_failure": 0,
        "absent_guard_shed": 0,
        "absent_caller_timeout": 0,
    }
    counts[absent_fields[scenario.kind]] = absent
    observation = WindowObservation(
        window_id=scenario.scenario_id,
        attempted=scenario.attempted,
        evaluated=scenario.attempted - absent,
        violations=0,
        absent_transport_failure=counts["absent_transport_failure"],
        absent_guard_shed=counts["absent_guard_shed"],
        absent_caller_timeout=counts["absent_caller_timeout"],
        heartbeats_expected=1,
        heartbeats_received=1,
    )
    assessment = assess_window(observation, policy=policy)
    passed = (
        assessment.state is scenario.expected_state
        and assessment.alert is scenario.expected_alert
    )
    return ScenarioResult(
        scenario_id=scenario.scenario_id,
        passed=passed,
        expected_state=scenario.expected_state,
        expected_alert=scenario.expected_alert,
        assessment=assessment,
    )


def evaluate_scenarios(
    scenarios: tuple[ChaosScenario, ...],
    policy: AbsencePolicy | None = None,
) -> ScenarioReport:
    """Run a scenario battery. Vacuous passes are rejected."""
    if not scenarios:
        raise ValueError("cannot evaluate an empty scenario battery")
    ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("scenario ids must be unique")
    results = tuple(run_scenario(scenario, policy=policy) for scenario in scenarios)
    passed = sum(1 for result in results if result.passed)
    return ScenarioReport(
        total=len(results),
        passed=passed,
        all_passed=passed == len(results),
        results=results,
    )


def build_default_scenarios() -> tuple[ChaosScenario, ...]:
    """Default matrix: every absence kind at 0, 30, and 100 percent bypass."""
    cells = (
        (0.0, WindowState.HEALTHY, False),
        (0.3, WindowState.PARTIAL_BYPASS, True),
        (1.0, WindowState.GUARD_ABSENT, True),
    )
    return tuple(
        ChaosScenario(
            scenario_id=f"{kind.value}-{int(fraction * 100)}pct",
            kind=kind,
            attempted=100,
            bypass_fraction=fraction,
            expected_state=state,
            expected_alert=alert,
        )
        for kind in AbsenceKind
        for fraction, state, alert in cells
    )


_OBSERVATION_KEYS = frozenset(
    {
        "window_id",
        "attempted",
        "evaluated",
        "violations",
        "absent_by_kind",
        "heartbeats_expected",
        "heartbeats_received",
    }
)

_SCENARIO_KEYS = frozenset(
    {
        "scenario_id",
        "kind",
        "attempted",
        "bypass_fraction",
        "expected_state",
        "expected_alert",
    }
)


def _record_count(record: Mapping[str, object], key: str, default: int) -> int:
    value = record.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer count")  # noqa: TRY004 - validation failures are ValueError by contract
    return value


def parse_observation_record(record: Mapping[str, object]) -> WindowObservation:
    """Parse a caller-side wire record. Unknown keys are rejected."""
    unknown = set(record) - _OBSERVATION_KEYS
    if unknown:
        raise ValueError(f"unknown observation keys: {sorted(unknown)}")
    window_id = record.get("window_id")
    if not isinstance(window_id, str):
        raise ValueError("window_id must be a string")  # noqa: TRY004 - validation failures are ValueError by contract
    absent_counts: dict[AbsenceKind, int] = {}
    raw_absent = record.get("absent_by_kind", {})
    if not isinstance(raw_absent, Mapping):
        raise ValueError("absent_by_kind must be an object")  # noqa: TRY004 - validation failures are ValueError by contract
    for raw_kind, raw_count in raw_absent.items():
        kind = AbsenceKind.parse(raw_kind)
        if kind in absent_counts:
            raise ValueError(f"duplicate absence kind: {kind.value}")
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):
            raise ValueError("absent counts must be integer counts")  # noqa: TRY004 - validation failures are ValueError by contract
        absent_counts[kind] = raw_count
    return WindowObservation(
        window_id=window_id,
        attempted=_record_count(record, "attempted", 0),
        evaluated=_record_count(record, "evaluated", 0),
        violations=_record_count(record, "violations", 0),
        absent_transport_failure=absent_counts.get(AbsenceKind.TRANSPORT_FAILURE, 0),
        absent_guard_shed=absent_counts.get(AbsenceKind.GUARD_SHED, 0),
        absent_caller_timeout=absent_counts.get(AbsenceKind.CALLER_TIMEOUT, 0),
        heartbeats_expected=_record_count(record, "heartbeats_expected", 0),
        heartbeats_received=_record_count(record, "heartbeats_received", 0),
    )


def parse_scenario_record(record: Mapping[str, object]) -> ChaosScenario:
    """Parse a scenario wire record. Unknown keys are rejected."""
    unknown = set(record) - _SCENARIO_KEYS
    if unknown:
        raise ValueError(f"unknown scenario keys: {sorted(unknown)}")
    scenario_id = record.get("scenario_id")
    if not isinstance(scenario_id, str):
        raise ValueError("scenario_id must be a string")  # noqa: TRY004 - validation failures are ValueError by contract
    fraction = record.get("bypass_fraction")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError("bypass_fraction must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
    expected_alert = record.get("expected_alert")
    if not isinstance(expected_alert, bool):
        raise ValueError("expected_alert must be a boolean")  # noqa: TRY004 - validation failures are ValueError by contract
    return ChaosScenario(
        scenario_id=scenario_id,
        kind=AbsenceKind.parse(record.get("kind")),
        attempted=_record_count(record, "attempted", 0),
        bypass_fraction=float(fraction),
        expected_state=WindowState.parse(record.get("expected_state")),
        expected_alert=expected_alert,
    )
