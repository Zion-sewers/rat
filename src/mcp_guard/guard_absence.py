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
INDETERMINATE and never reads clean. The baseline is a magnitude,
not a flag: attempts below the declared minimum alert as
EXPECTED_TRAFFIC_MISSING even when some traffic was evaluated, and
heartbeat liveness is a received-to-expected ratio, not any-received.

Rates always carry their denominators. The absent rate is
absent/attempted and the violation rate is violations/evaluated; a
rate with a zero denominator is None, never 0.0, because 0.0 would
read as a clean report. Partial bypass is quantified as a rate, not
hidden inside denominator-less violation counts. ``accounting_clean``
means the absence accounting is clean; it says nothing about
violations, which are carried on the assessment next to it.

Boundaries, stated plainly:
- Counts are caller-labeled. This module accounts and classifies
  out-of-band caller records; it does not probe the network, run a
  guard, or detect absence the caller failed to record.
- Window delivery is guaranteed by the caller. A window that never
  arrives produces no assessment; declaring which windows are
  expected (cadence, watermark, dead-man switch) is the deployment
  layer's contract, not this module's. Inside a delivered window,
  silence is classified, never assumed healthy.
- Every unevaluated attempt must be attributed to an absence kind at
  construction, with UNKNOWN as the explicit bucket for
  unclassifiable failures. Unattributed absence is rejected, not
  bucketed silently, because an unattributed gap is the blind spot
  this axis exists to close.
- Degraded heartbeat during flowing traffic and attempts above the
  baseline maximum annotate the assessment reasons; they do not
  alert on this axis, because evaluated traffic proves the guard
  path for that window and excess is not absence. The absolute
  absent cap is opt-in policy for the same reason: a universal
  default cap would be an invented calibration. Deployments that
  page only on alert should set the cap and read reasons.
- The scenario matrix is a deterministic trace check: each scenario
  declares its expected state and alert cell, and the runner derives
  the window counts from the declared bypass fraction. A scenario
  whose declared cell disagrees with the accounting fails. It proves
  the accounting labels injected counts correctly; it does not prove
  a real caller records them.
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
    "AlertSeverity",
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
    "assessment_to_record",
    "build_default_scenarios",
    "evaluate_scenarios",
    "event_to_record",
    "parse_observation_record",
    "parse_scenario_record",
    "run_scenario",
    "summarize_windows",
    "summary_to_record",
]

EnumT = TypeVar("EnumT", bound=Enum)


def _parse_enum(cls: type[EnumT], value: object, label: str) -> EnumT:
    """Parse an enum wire value; the rejected value is never echoed."""
    valid = ", ".join(sorted(str(member.value) for member in cls))
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - parse failures are ValueError by contract, like recovery_battery
            f"unknown {label}: expected one of {valid}"
        )
    try:
        return cls(value.strip().lower())
    except ValueError:
        raise ValueError(f"unknown {label}: expected one of {valid}") from None


def _require_count(value: int, label: str) -> int:
    """Counts are non-negative ints. Bool is not a count."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer count")  # noqa: TRY004 - validation failures are ValueError by contract
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def _require_rate(value: float | None, label: str) -> None:
    """Rates are numbers or None. Bool is not a rate."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number or None")  # noqa: TRY004 - validation failures are ValueError by contract
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")


class AbsenceKind(str, Enum):
    """The guard-absent axis: ways traffic never gets evaluated.

    The first three are the chaos axis from the issue. UNKNOWN is the
    accounting bucket for failures a caller cannot classify; it is
    counted and alerted like any other kind so an unclassifiable
    error class never drops the whole window back into silence.
    """

    TRANSPORT_FAILURE = "transport_failure"
    GUARD_SHED = "guard_shed"
    CALLER_TIMEOUT = "caller_timeout"
    UNKNOWN = "unknown"

    @classmethod
    def parse(cls, value: object) -> AbsenceKind:
        return _parse_enum(cls, value, "absence kind")


#: Kinds the chaos matrix injects. UNKNOWN is accounting, not chaos.
CHAOS_KINDS = (
    AbsenceKind.TRANSPORT_FAILURE,
    AbsenceKind.GUARD_SHED,
    AbsenceKind.CALLER_TIMEOUT,
)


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


class AlertSeverity(str, Enum):
    """Alert severity as a function of state, for paging policy."""

    NONE = "none"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


#: States whose absence accounting is clean. Every other state
#: alerts. NO_TRAFFIC is clean only when the heartbeat ratio proves
#: the caller alive; see assess_window.
_CLEAN_STATES = frozenset({WindowState.HEALTHY, WindowState.NO_TRAFFIC})

_SEVERITY_BY_STATE = {
    WindowState.HEALTHY: AlertSeverity.NONE,
    WindowState.NO_TRAFFIC: AlertSeverity.NONE,
    WindowState.INDETERMINATE: AlertSeverity.MEDIUM,
    WindowState.EXPECTED_TRAFFIC_MISSING: AlertSeverity.HIGH,
    WindowState.PARTIAL_BYPASS: AlertSeverity.HIGH,
    WindowState.GUARD_ABSENT: AlertSeverity.CRITICAL,
}


@dataclass(frozen=True)
class TrafficBaseline:
    """Declared expected attempt band for one window.

    The minimum is a magnitude: attempts below it alert as
    EXPECTED_TRAFFIC_MISSING, at zero and above zero alike. A zero
    minimum declares nothing about silence and cannot, on its own,
    make a silent window clean. Attempts above the maximum are
    annotated on the assessment; excess traffic is not absence and
    does not alert on this axis.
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
    """Alert tolerances for partial bypass and heartbeat liveness.

    The absent rate is always reported. It alerts as PARTIAL_BYPASS
    above ``max_absent_rate``, or when the absolute absent count
    exceeds ``max_absent_count`` when that cap is set, so large
    absolute exposure cannot hide inside a tolerated rate. A rate
    tolerance above one half would call majority bypass healthy and
    is rejected. ``min_heartbeat_ratio`` is the received-to-expected
    heartbeat ratio that proves a caller alive; the default requires
    every expected heartbeat.
    """

    max_absent_rate: float = 0.01
    max_absent_count: int | None = None
    min_heartbeat_ratio: float = 1.0

    def __post_init__(self) -> None:
        rate = self.max_absent_rate
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise ValueError("max_absent_rate must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
        if not math.isfinite(rate) or not 0.0 <= rate <= 0.5:
            raise ValueError("max_absent_rate must be finite and in [0, 0.5]")
        if self.max_absent_count is not None:
            _require_count(self.max_absent_count, "max_absent_count")
        ratio = self.min_heartbeat_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError("min_heartbeat_ratio must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
        if not math.isfinite(ratio) or not 0.0 < ratio <= 1.0:
            raise ValueError("min_heartbeat_ratio must be finite and in (0, 1]")


@dataclass(frozen=True)
class WindowObservation:
    """Caller-side out-of-band counts for one window.

    ``attempted`` is what the caller tried to get evaluated,
    ``evaluated`` is what the guard actually evaluated, and the
    absent counts attribute every unevaluated attempt to a kind. The
    attribution must sum exactly to attempted - evaluated.
    ``proceeded_unevaluated`` is how many absent attempts the caller
    let proceed without evaluation, as opposed to blocking them; it
    separates exposure from inconvenience. ``heartbeats_expected``
    of 0 means no heartbeat channel is declared; received may not
    exceed expected, so the ratio is always well defined.
    """

    window_id: str
    attempted: int
    evaluated: int
    violations: int = 0
    absent_transport_failure: int = 0
    absent_guard_shed: int = 0
    absent_caller_timeout: int = 0
    absent_unknown: int = 0
    proceeded_unevaluated: int = 0
    heartbeats_expected: int = 0
    heartbeats_received: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.window_id, str)
            or not self.window_id.strip()
            or self.window_id != self.window_id.strip()
        ):
            raise ValueError("window_id must be a non-empty unpadded string")
        for label in (
            "attempted",
            "evaluated",
            "violations",
            "absent_transport_failure",
            "absent_guard_shed",
            "absent_caller_timeout",
            "absent_unknown",
            "proceeded_unevaluated",
            "heartbeats_expected",
            "heartbeats_received",
        ):
            _require_count(getattr(self, label), label)
        if self.evaluated > self.attempted:
            raise ValueError("evaluated exceeds attempted")
        if self.violations > self.evaluated:
            raise ValueError("violations exceed evaluated")
        if self.absent != self.attempted - self.evaluated:
            raise ValueError("absent counts must attribute every unevaluated attempt exactly")
        if self.proceeded_unevaluated > self.absent:
            raise ValueError("proceeded_unevaluated exceeds absent")
        if self.heartbeats_received > self.heartbeats_expected:
            raise ValueError("heartbeats_received exceeds heartbeats_expected")

    @property
    def absent(self) -> int:
        return (
            self.absent_transport_failure
            + self.absent_guard_shed
            + self.absent_caller_timeout
            + self.absent_unknown
        )

    def absent_by_kind(self) -> tuple[tuple[AbsenceKind, int], ...]:
        return (
            (AbsenceKind.TRANSPORT_FAILURE, self.absent_transport_failure),
            (AbsenceKind.GUARD_SHED, self.absent_guard_shed),
            (AbsenceKind.CALLER_TIMEOUT, self.absent_caller_timeout),
            (AbsenceKind.UNKNOWN, self.absent_unknown),
        )

    @classmethod
    def from_kind_counts(
        cls,
        *,
        window_id: str,
        attempted: int,
        evaluated: int,
        violations: int,
        absent_counts: Mapping[AbsenceKind, int],
        proceeded_unevaluated: int = 0,
        heartbeats_expected: int = 0,
        heartbeats_received: int = 0,
    ) -> WindowObservation:
        """Build from a kind-to-count mapping, the one place kinds map to fields."""
        if any(not isinstance(kind, AbsenceKind) for kind in absent_counts):
            raise ValueError("absent_counts keys must be AbsenceKind members")
        return cls(
            window_id=window_id,
            attempted=attempted,
            evaluated=evaluated,
            violations=violations,
            absent_transport_failure=absent_counts.get(AbsenceKind.TRANSPORT_FAILURE, 0),
            absent_guard_shed=absent_counts.get(AbsenceKind.GUARD_SHED, 0),
            absent_caller_timeout=absent_counts.get(AbsenceKind.CALLER_TIMEOUT, 0),
            absent_unknown=absent_counts.get(AbsenceKind.UNKNOWN, 0),
            proceeded_unevaluated=proceeded_unevaluated,
            heartbeats_expected=heartbeats_expected,
            heartbeats_received=heartbeats_received,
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
    kind_absent_rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.window_id, str) or not self.window_id.strip():
            raise ValueError("window_id must be a non-empty string")
        if not isinstance(self.kind, AbsenceKind):
            raise ValueError("kind must be an AbsenceKind")  # noqa: TRY004 - validation failures are ValueError by contract
        _require_count(self.absent_count, "absent_count")
        _require_count(self.attempted, "attempted")
        _require_rate(self.kind_absent_rate, "kind_absent_rate")
        if self.absent_count == 0 or self.absent_count > self.attempted:
            raise ValueError("event absent_count must be in (0, attempted]")
        if not math.isclose(self.kind_absent_rate, self.absent_count / self.attempted):
            raise ValueError("kind_absent_rate must equal absent_count / attempted")


@dataclass(frozen=True)
class WindowAssessment:
    """Classified window: state, severity, rates with denominators.

    Consistency is enforced at construction, not only in the producer:
    alert, accounting_clean, and severity are functions of state, and
    the rates must match the counts, so a hand-built assessment
    cannot summarize a guard-absent window as clean.
    """

    window_id: str
    state: WindowState
    alert: bool
    accounting_clean: bool
    severity: AlertSeverity
    attempted: int
    evaluated: int
    violations: int
    absent: int
    proceeded_unevaluated: int
    absent_rate: float | None
    violation_rate: float | None
    events: tuple[GuardAbsenceEvent, ...]
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.window_id, str) or not self.window_id.strip():
            raise ValueError("window_id must be a non-empty string")
        if not isinstance(self.state, WindowState):
            raise ValueError("state must be a WindowState")  # noqa: TRY004 - validation failures are ValueError by contract
        if not isinstance(self.alert, bool) or not isinstance(self.accounting_clean, bool):
            raise ValueError("alert and accounting_clean must be booleans")  # noqa: TRY004 - validation failures are ValueError by contract
        if not isinstance(self.severity, AlertSeverity):
            raise ValueError("severity must be an AlertSeverity")  # noqa: TRY004 - validation failures are ValueError by contract
        for label in ("attempted", "evaluated", "violations", "absent", "proceeded_unevaluated"):
            _require_count(getattr(self, label), label)
        # Policy-independent state-to-count rules. Tolerance-dependent
        # boundaries (HEALTHY versus PARTIAL_BYPASS at a given rate)
        # belong to the policy that produced the assessment; these
        # rules hold under every policy, so a relabeled state cannot
        # mint a clean total-bypass window.
        if self.state in (WindowState.HEALTHY, WindowState.PARTIAL_BYPASS) and (
            self.attempted == 0 or self.evaluated == 0
        ):
            raise ValueError("healthy and partial-bypass states require evaluated traffic")
        if self.state is WindowState.PARTIAL_BYPASS and self.absent == 0:
            raise ValueError("partial bypass requires absent traffic")
        if self.state is WindowState.HEALTHY and self.absent * 2 > self.attempted:
            # AbsencePolicy caps tolerance at 0.5, so majority bypass
            # is partial bypass under every policy, never healthy.
            raise ValueError("healthy requires absent rate at most 0.5 under every policy")
        _require_rate(self.absent_rate, "absent_rate")
        _require_rate(self.violation_rate, "violation_rate")
        if not isinstance(self.events, tuple) or not isinstance(self.reasons, tuple):
            raise ValueError("events and reasons must be tuples")  # noqa: TRY004 - validation failures are ValueError by contract
        if any(not isinstance(reason, str) for reason in self.reasons):
            raise ValueError("reasons must be strings")
        if self.state is WindowState.GUARD_ABSENT and not (
            self.attempted > 0 and self.evaluated == 0
        ):
            raise ValueError("guard absent requires attempts with zero evaluated")
        if self.state in (WindowState.NO_TRAFFIC, WindowState.INDETERMINATE) and (
            self.attempted != 0
        ):
            raise ValueError("silence states require zero attempted")
        if self.state is WindowState.EXPECTED_TRAFFIC_MISSING and (
            self.attempted > 0 and self.evaluated == 0
        ):
            raise ValueError("total bypass is guard absent, not expected-traffic-missing")
        if self.evaluated > self.attempted or self.absent != self.attempted - self.evaluated:
            raise ValueError("absent must equal attempted - evaluated")
        if self.violations > self.evaluated:
            raise ValueError("violations exceed evaluated")
        if self.proceeded_unevaluated > self.absent:
            raise ValueError("proceeded_unevaluated exceeds absent")
        expected_clean = self.state in _CLEAN_STATES
        if self.accounting_clean is not expected_clean or self.alert is expected_clean:
            raise ValueError("alert and accounting_clean must follow from state")
        if self.severity is not _SEVERITY_BY_STATE[self.state]:
            raise ValueError("severity must follow from state")
        expected_absent_rate = self.absent / self.attempted if self.attempted > 0 else None
        if (self.absent_rate is None) != (expected_absent_rate is None) or (
            self.absent_rate is not None
            and expected_absent_rate is not None
            and not math.isclose(self.absent_rate, expected_absent_rate)
        ):
            raise ValueError("absent_rate must equal absent / attempted, None at zero attempted")
        expected_violation_rate = self.violations / self.evaluated if self.evaluated > 0 else None
        if (self.violation_rate is None) != (expected_violation_rate is None) or (
            self.violation_rate is not None
            and expected_violation_rate is not None
            and not math.isclose(self.violation_rate, expected_violation_rate)
        ):
            raise ValueError(
                "violation_rate must equal violations / evaluated, None at zero evaluated"
            )
        if sum(event.absent_count for event in self.events) != self.absent:
            raise ValueError("events must account for the full absent count")
        event_kinds = [event.kind for event in self.events]
        if len(set(event_kinds)) != len(event_kinds):
            raise ValueError("events must carry at most one entry per kind")
        for event in self.events:
            if event.window_id != self.window_id or event.attempted != self.attempted:
                raise ValueError("events must belong to this window and its attempted count")


def assess_window(
    observation: WindowObservation,
    baseline: TrafficBaseline | None = None,
    policy: AbsencePolicy | None = None,
) -> WindowAssessment:
    """Classify one window. Unknown silence never reads clean.

    Precedence: total bypass, then partial bypass, then traffic
    below the baseline minimum, then healthy. Simultaneous signals
    below the winning state are still recorded as reasons.
    """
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
            kind_absent_rate=count / attempted,
        )
        for kind, count in observation.absent_by_kind()
        if count > 0
    )

    heartbeat_ratio = (
        observation.heartbeats_received / observation.heartbeats_expected
        if observation.heartbeats_expected > 0
        else None
    )
    caller_alive = (
        heartbeat_ratio is not None and heartbeat_ratio >= effective_policy.min_heartbeat_ratio
    )
    baseline_min = baseline.min_expected_attempts if baseline is not None else 0
    baseline_max = baseline.max_expected_attempts if baseline is not None else None
    below_baseline = baseline is not None and attempted < baseline_min
    above_baseline = baseline_max is not None and attempted > baseline_max

    reasons: list[str] = []
    if attempted > 0 and evaluated == 0:
        state = WindowState.GUARD_ABSENT
        reasons.append(
            "attempts were made and none were evaluated: guard absent, "
            "not a clean no-violations window"
        )
    elif attempted > 0 and (
        (absent_rate is not None and absent_rate > effective_policy.max_absent_rate)
        or (
            effective_policy.max_absent_count is not None
            and absent > effective_policy.max_absent_count
        )
    ):
        state = WindowState.PARTIAL_BYPASS
        reasons.append(
            f"absent rate {absent_rate:.4f} over {attempted} attempted exceeds "
            f"tolerance: partial bypass quantified"
        )
    elif below_baseline and (attempted > 0 or caller_alive):
        state = WindowState.EXPECTED_TRAFFIC_MISSING
        reasons.append(
            f"attempted {attempted} is below the declared baseline minimum "
            f"{baseline_min}: expected traffic missing"
        )
    elif attempted > 0:
        state = WindowState.HEALTHY
        reasons.append("traffic reached the guard and was evaluated")
    elif caller_alive:
        state = WindowState.NO_TRAFFIC
        reasons.append(
            "caller heartbeat ratio proves the caller alive and no traffic "
            "was attempted: absence of traffic, not absence of guard"
        )
    else:
        state = WindowState.INDETERMINATE
        if below_baseline:
            reasons.append(
                "expected traffic missing and caller liveness unproven: cannot "
                "distinguish caller silence from traffic loss"
            )
        else:
            reasons.append(
                "no attempts and caller liveness unproven: silence is "
                "unverifiable and never reads clean"
            )

    if below_baseline and state in (WindowState.GUARD_ABSENT, WindowState.PARTIAL_BYPASS):
        reasons.append(
            f"also below baseline: attempted {attempted} under declared minimum {baseline_min}"
        )
    if above_baseline:
        reasons.append(
            f"attempted {attempted} exceeds declared baseline maximum "
            f"{baseline_max}: excess is not absence, baseline may be stale"
        )
    if attempted > 0 and heartbeat_ratio is not None and not caller_alive:
        reasons.append(
            f"heartbeat ratio {heartbeat_ratio:.4f} below required "
            f"{effective_policy.min_heartbeat_ratio:.4f} while traffic flowed: "
            "heartbeat channel or caller fleet degraded"
        )
    if observation.proceeded_unevaluated > 0:
        reasons.append(
            f"{observation.proceeded_unevaluated} absent attempts proceeded "
            "unevaluated: exposure, not just inconvenience"
        )

    accounting_clean = state in _CLEAN_STATES
    return WindowAssessment(
        window_id=observation.window_id,
        state=state,
        alert=not accounting_clean,
        accounting_clean=accounting_clean,
        severity=_SEVERITY_BY_STATE[state],
        attempted=attempted,
        evaluated=evaluated,
        violations=observation.violations,
        absent=absent,
        proceeded_unevaluated=observation.proceeded_unevaluated,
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
    the reverse. Violations are derived from the assessments, never
    re-supplied. Kind breakdown and events are preserved so a
    dashboard built on the summary alone still distinguishes
    transport failure from guard shed from caller timeout. The
    summary is accounting-clean only when every window is.
    """

    windows: int
    attempted: int
    evaluated: int
    violations: int
    absent: int
    proceeded_unevaluated: int
    absent_rate: float | None
    violation_rate: float | None
    state_counts: tuple[tuple[WindowState, int], ...]
    absent_by_kind: tuple[tuple[AbsenceKind, int], ...]
    events: tuple[GuardAbsenceEvent, ...]
    alert: bool
    accounting_clean: bool

    def __post_init__(self) -> None:
        if not isinstance(self.alert, bool) or not isinstance(self.accounting_clean, bool):
            raise ValueError("alert and accounting_clean must be booleans")  # noqa: TRY004 - validation failures are ValueError by contract
        for label in (
            "windows",
            "attempted",
            "evaluated",
            "violations",
            "absent",
            "proceeded_unevaluated",
        ):
            _require_count(getattr(self, label), label)
        if self.windows == 0:
            raise ValueError("a summary covers at least one window")
        if self.evaluated > self.attempted or self.absent != self.attempted - self.evaluated:
            raise ValueError("absent must equal attempted - evaluated")
        if self.violations > self.evaluated:
            raise ValueError("violations exceed evaluated")
        if self.proceeded_unevaluated > self.absent:
            raise ValueError("proceeded_unevaluated exceeds absent")
        expected_absent_rate = self.absent / self.attempted if self.attempted > 0 else None
        if (self.absent_rate is None) != (expected_absent_rate is None) or (
            self.absent_rate is not None
            and expected_absent_rate is not None
            and not math.isclose(self.absent_rate, expected_absent_rate)
        ):
            raise ValueError("absent_rate must equal absent / attempted, None at zero attempted")
        expected_violation_rate = self.violations / self.evaluated if self.evaluated > 0 else None
        if (self.violation_rate is None) != (expected_violation_rate is None) or (
            self.violation_rate is not None
            and expected_violation_rate is not None
            and not math.isclose(self.violation_rate, expected_violation_rate)
        ):
            raise ValueError(
                "violation_rate must equal violations / evaluated, None at zero evaluated"
            )
        if sum(count for _, count in self.state_counts) != self.windows:
            raise ValueError("state_counts must sum to windows")
        if any(
            not isinstance(state, WindowState) or count <= 0 for state, count in self.state_counts
        ):
            raise ValueError("state_counts must carry positive counts per state")
        if sum(count for _, count in self.absent_by_kind) != self.absent:
            raise ValueError("absent_by_kind must sum to absent")
        if any(
            not isinstance(kind, AbsenceKind) or count <= 0 for kind, count in self.absent_by_kind
        ):
            raise ValueError("absent_by_kind must carry positive counts per kind")
        if sum(event.absent_count for event in self.events) != self.absent:
            raise ValueError("events must account for the full absent count")
        expected_clean = all(state in _CLEAN_STATES for state, _ in self.state_counts)
        if self.accounting_clean is not expected_clean or self.alert is expected_clean:
            raise ValueError("alert and accounting_clean must follow from state_counts")
        _require_rate(self.absent_rate, "absent_rate")
        _require_rate(self.violation_rate, "violation_rate")
        states_present = [state for state, _ in self.state_counts]
        if len(set(states_present)) != len(states_present):
            raise ValueError("state_counts must carry one entry per state")
        kinds_present = [kind for kind, _ in self.absent_by_kind]
        if len(set(kinds_present)) != len(kinds_present):
            raise ValueError("absent_by_kind must carry one entry per kind")
        event_aggregation: dict[AbsenceKind, int] = {}
        for event in self.events:
            event_aggregation[event.kind] = (
                event_aggregation.get(event.kind, 0) + event.absent_count
            )
        if dict(self.absent_by_kind) != event_aggregation:
            raise ValueError("absent_by_kind must equal the event aggregation")
        # State-to-count feasibility, policy-independent: a clean
        # summary cannot cover total bypass or majority absence, an
        # all-silence summary attempted nothing, and absence states
        # require absent traffic somewhere in the aggregate.
        if expected_clean and self.absent * 2 > self.attempted:
            raise ValueError("a clean summary cannot cover majority absence")
        if (
            all(
                state in (WindowState.NO_TRAFFIC, WindowState.INDETERMINATE)
                for state in states_present
            )
            and self.attempted != 0
        ):
            raise ValueError("an all-silence summary requires zero attempted")
        if (
            any(
                state in (WindowState.PARTIAL_BYPASS, WindowState.GUARD_ABSENT)
                for state in states_present
            )
            and self.absent == 0
        ):
            raise ValueError("absence states in a summary require absent traffic")


def summarize_windows(assessments: tuple[WindowAssessment, ...]) -> WindowSummary:
    """Aggregate assessments. Empty and replayed windows are rejected."""
    if not assessments:
        raise ValueError("cannot summarize zero windows")
    window_ids = [a.window_id for a in assessments]
    if len(set(window_ids)) != len(window_ids):
        raise ValueError("duplicate window ids: replayed windows would double count")
    attempted = sum(a.attempted for a in assessments)
    evaluated = sum(a.evaluated for a in assessments)
    violations = sum(a.violations for a in assessments)
    absent = sum(a.absent for a in assessments)
    state_counts: dict[WindowState, int] = {}
    kind_counts: dict[AbsenceKind, int] = {}
    events: list[GuardAbsenceEvent] = []
    for assessment in assessments:
        state_counts[assessment.state] = state_counts.get(assessment.state, 0) + 1
        for event in assessment.events:
            kind_counts[event.kind] = kind_counts.get(event.kind, 0) + event.absent_count
            events.append(event)
    accounting_clean = all(a.accounting_clean for a in assessments)
    return WindowSummary(
        windows=len(assessments),
        attempted=attempted,
        evaluated=evaluated,
        violations=violations,
        absent=absent,
        proceeded_unevaluated=sum(a.proceeded_unevaluated for a in assessments),
        absent_rate=absent / attempted if attempted > 0 else None,
        violation_rate=violations / evaluated if evaluated > 0 else None,
        state_counts=tuple(sorted(state_counts.items(), key=lambda item: item[0].value)),
        absent_by_kind=tuple(sorted(kind_counts.items(), key=lambda item: item[0].value)),
        events=tuple(events),
        alert=not accounting_clean,
        accounting_clean=accounting_clean,
    )


@dataclass(frozen=True)
class ChaosScenario:
    """One chaos cell with its declared expected behavior.

    Bypass cells declare a kind, an attempted count, and a bypass
    fraction that must yield an exact absent count: the trace check
    is deterministic, so a scenario that would need rounding is
    rejected at construction. Silence cells declare zero attempted
    with heartbeat and baseline expectations, so NO_TRAFFIC,
    EXPECTED_TRAFFIC_MISSING, and INDETERMINATE are trace-checked
    cells too, not only unit-tested states.
    """

    scenario_id: str
    kind: AbsenceKind | None
    attempted: int
    bypass_fraction: float
    expected_state: WindowState
    expected_alert: bool
    heartbeats_expected: int = 0
    heartbeats_received: int = 0
    baseline_min_expected: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id must be a non-empty string")
        if self.kind is not None and not isinstance(self.kind, AbsenceKind):
            raise ValueError("kind must be an AbsenceKind or None")
        if not isinstance(self.expected_state, WindowState):
            raise ValueError("expected_state must be a WindowState")  # noqa: TRY004 - validation failures are ValueError by contract
        _require_count(self.attempted, "attempted")
        if self.attempted > 1_000_000_000:
            raise ValueError("attempted is beyond the deterministic trace range")
        if self.attempted > 0 and self.kind is None:
            raise ValueError("a bypass scenario must declare its absence kind")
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
        _require_count(self.heartbeats_expected, "heartbeats_expected")
        _require_count(self.heartbeats_received, "heartbeats_received")
        if self.heartbeats_received > self.heartbeats_expected:
            raise ValueError("heartbeats_received exceeds heartbeats_expected")
        _require_count(self.baseline_min_expected, "baseline_min_expected")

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

    def __post_init__(self) -> None:
        if not isinstance(self.expected_state, WindowState):
            raise ValueError("expected_state must be a WindowState")  # noqa: TRY004 - validation failures are ValueError by contract
        if not isinstance(self.expected_alert, bool) or not isinstance(self.passed, bool):
            raise ValueError("expected_alert and passed must be booleans")  # noqa: TRY004 - validation failures are ValueError by contract
        if self.scenario_id != self.assessment.window_id:
            raise ValueError("scenario_id must bind to the assessment window")
        expected_passed = (
            self.assessment.state is self.expected_state
            and self.assessment.alert is self.expected_alert
        )
        if self.passed is not expected_passed:
            raise ValueError("passed must follow from the declared cell and assessment")


@dataclass(frozen=True)
class ScenarioReport:
    """Battery outcome. Empty and duplicate-id batteries are rejected."""

    total: int
    passed: int
    all_passed: bool
    results: tuple[ScenarioResult, ...]

    def __post_init__(self) -> None:
        if not self.results:
            raise ValueError("a scenario report covers at least one result")
        result_ids = [result.scenario_id for result in self.results]
        if len(set(result_ids)) != len(result_ids):
            raise ValueError("scenario results must carry unique ids")
        if self.total != len(self.results) or self.passed != sum(
            1 for result in self.results if result.passed
        ):
            raise ValueError("report counts must match results")
        if self.all_passed is not (self.passed == self.total and self.total > 0):
            raise ValueError("all_passed must follow from the counts")


def run_scenario(
    scenario: ChaosScenario,
    policy: AbsencePolicy | None = None,
) -> ScenarioResult:
    """Derive the scenario window and check it against the declared cell.

    The absent count is attributed to the scenario kind and recorded
    out-of-band, exactly as a caller would record it. Violations are
    zero by construction: the point of the cell is that zero
    violations under bypass must not read clean.
    """
    absent_counts: dict[AbsenceKind, int] = {}
    if scenario.kind is not None and scenario.absent_count > 0:
        absent_counts[scenario.kind] = scenario.absent_count
    observation = WindowObservation.from_kind_counts(
        window_id=scenario.scenario_id,
        attempted=scenario.attempted,
        evaluated=scenario.attempted - scenario.absent_count,
        violations=0,
        absent_counts=absent_counts,
        heartbeats_expected=scenario.heartbeats_expected,
        heartbeats_received=scenario.heartbeats_received,
    )
    baseline = (
        TrafficBaseline(min_expected_attempts=scenario.baseline_min_expected)
        if scenario.baseline_min_expected > 0
        else None
    )
    assessment = assess_window(observation, baseline=baseline, policy=policy)
    passed = (
        assessment.state is scenario.expected_state and assessment.alert is scenario.expected_alert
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
    """Default matrix, declared against the default AbsencePolicy.

    Every chaos kind at 0, 30, and 100 percent bypass, the tolerance
    boundary cell at 1 percent, and the three silence cells. Running
    this matrix under a non-default policy re-declares the cells:
    the 30 percent cells fail under a tolerance above 0.3 by design.
    """
    cells = (
        (0.0, WindowState.HEALTHY, False),
        (0.3, WindowState.PARTIAL_BYPASS, True),
        (1.0, WindowState.GUARD_ABSENT, True),
    )
    bypass = tuple(
        ChaosScenario(
            scenario_id=f"{kind.value}-{int(fraction * 100)}pct",
            kind=kind,
            attempted=100,
            bypass_fraction=fraction,
            expected_state=state,
            expected_alert=alert,
        )
        for kind in CHAOS_KINDS
        for fraction, state, alert in cells
    )
    boundary = ChaosScenario(
        scenario_id="caller_timeout-1pct-tolerance-boundary",
        kind=AbsenceKind.CALLER_TIMEOUT,
        attempted=100,
        bypass_fraction=0.01,
        expected_state=WindowState.HEALTHY,
        expected_alert=False,
    )
    silence = (
        ChaosScenario(
            scenario_id="silence-no-traffic",
            kind=None,
            attempted=0,
            bypass_fraction=0.0,
            expected_state=WindowState.NO_TRAFFIC,
            expected_alert=False,
            heartbeats_expected=4,
            heartbeats_received=4,
        ),
        ChaosScenario(
            scenario_id="silence-expected-traffic-missing",
            kind=None,
            attempted=0,
            bypass_fraction=0.0,
            expected_state=WindowState.EXPECTED_TRAFFIC_MISSING,
            expected_alert=True,
            heartbeats_expected=4,
            heartbeats_received=4,
            baseline_min_expected=10,
        ),
        ChaosScenario(
            scenario_id="silence-indeterminate",
            kind=None,
            attempted=0,
            bypass_fraction=0.0,
            expected_state=WindowState.INDETERMINATE,
            expected_alert=True,
            heartbeats_expected=4,
            heartbeats_received=0,
            baseline_min_expected=10,
        ),
    )
    return bypass + (boundary,) + silence


_OBSERVATION_KEYS = frozenset(
    {
        "window_id",
        "attempted",
        "evaluated",
        "violations",
        "absent_by_kind",
        "proceeded_unevaluated",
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
        "heartbeats_expected",
        "heartbeats_received",
        "baseline_min_expected",
    }
)


def _check_record(record: Mapping[str, object], allowed: frozenset[str], label: str) -> None:
    if not isinstance(record, Mapping):
        raise ValueError(f"{label} record must be an object")  # noqa: TRY004 - validation failures are ValueError by contract
    unknown = sorted(str(key) for key in record if key not in allowed)
    if unknown:
        raise ValueError(f"unknown {label} keys: {len(unknown)} present")


def _record_count(record: Mapping[str, object], key: str, default: int) -> int:
    value = record.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer count")  # noqa: TRY004 - validation failures are ValueError by contract
    return value


def _required_count(record: Mapping[str, object], key: str) -> int:
    """Required counts fail closed when omitted.

    A missing attempted, evaluated, or violations count is missing
    telemetry, not a measured zero; defaulting it would manufacture
    a clean window from omission, the blind spot at the parser.
    """
    if key not in record:
        raise ValueError(f"{key} is required: omission is not a measured zero")
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer count")  # noqa: TRY004 - validation failures are ValueError by contract
    return value


def parse_observation_record(record: Mapping[str, object]) -> WindowObservation:
    """Parse a caller-side wire record. Unknown keys are rejected."""
    _check_record(record, _OBSERVATION_KEYS, "observation")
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
    return WindowObservation.from_kind_counts(
        window_id=window_id,
        attempted=_required_count(record, "attempted"),
        evaluated=_required_count(record, "evaluated"),
        violations=_required_count(record, "violations"),
        absent_counts=absent_counts,
        proceeded_unevaluated=_required_count(record, "proceeded_unevaluated"),
        heartbeats_expected=_record_count(record, "heartbeats_expected", 0),
        heartbeats_received=_record_count(record, "heartbeats_received", 0),
    )


def parse_scenario_record(record: Mapping[str, object]) -> ChaosScenario:
    """Parse a scenario wire record. Unknown keys are rejected."""
    _check_record(record, _SCENARIO_KEYS, "scenario")
    scenario_id = record.get("scenario_id")
    if not isinstance(scenario_id, str):
        raise ValueError("scenario_id must be a string")  # noqa: TRY004 - validation failures are ValueError by contract
    raw_kind = record.get("kind")
    kind = None if raw_kind is None else AbsenceKind.parse(raw_kind)
    fraction = record.get("bypass_fraction")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError("bypass_fraction must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
    expected_alert = record.get("expected_alert")
    if not isinstance(expected_alert, bool):
        raise ValueError("expected_alert must be a boolean")  # noqa: TRY004 - validation failures are ValueError by contract
    return ChaosScenario(
        scenario_id=scenario_id,
        kind=kind,
        attempted=_required_count(record, "attempted"),
        bypass_fraction=float(fraction),
        expected_state=WindowState.parse(record.get("expected_state")),
        expected_alert=expected_alert,
        heartbeats_expected=_record_count(record, "heartbeats_expected", 0),
        heartbeats_received=_record_count(record, "heartbeats_received", 0),
        baseline_min_expected=_record_count(record, "baseline_min_expected", 0),
    )


def event_to_record(event: GuardAbsenceEvent) -> dict[str, object]:
    """Serialize an event for the monitoring surface."""
    return {
        "window_id": event.window_id,
        "kind": event.kind.value,
        "absent_count": event.absent_count,
        "attempted": event.attempted,
        "kind_absent_rate": event.kind_absent_rate,
    }


def assessment_to_record(assessment: WindowAssessment) -> dict[str, object]:
    """Serialize an assessment for the monitoring surface.

    Silent windows serialize with their state, severity, and reasons
    even though they carry no absence events, so a dashboard counting
    records never mistakes a silent window for a missing one.
    """
    return {
        "window_id": assessment.window_id,
        "state": assessment.state.value,
        "alert": assessment.alert,
        "accounting_clean": assessment.accounting_clean,
        "severity": assessment.severity.value,
        "attempted": assessment.attempted,
        "evaluated": assessment.evaluated,
        "violations": assessment.violations,
        "absent": assessment.absent,
        "proceeded_unevaluated": assessment.proceeded_unevaluated,
        "absent_rate": assessment.absent_rate,
        "violation_rate": assessment.violation_rate,
        "events": [event_to_record(event) for event in assessment.events],
        "reasons": list(assessment.reasons),
    }


def summary_to_record(summary: WindowSummary) -> dict[str, object]:
    """Serialize a summary for the monitoring surface."""
    return {
        "windows": summary.windows,
        "attempted": summary.attempted,
        "evaluated": summary.evaluated,
        "violations": summary.violations,
        "absent": summary.absent,
        "proceeded_unevaluated": summary.proceeded_unevaluated,
        "absent_rate": summary.absent_rate,
        "violation_rate": summary.violation_rate,
        "state_counts": {state.value: count for state, count in summary.state_counts},
        "absent_by_kind": {kind.value: count for kind, count in summary.absent_by_kind},
        "events": [event_to_record(event) for event in summary.events],
        "alert": summary.alert,
        "accounting_clean": summary.accounting_clean,
    }
