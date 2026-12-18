"""Cold-tool triage: broken-in-drills vs rare-in-traffic (rat #86).

A tool or actor capability that never fires is ambiguous. It may be
broken (routing collapsed away from it, drills never exercised it) or
rare-but-valid (its input domain is real but absent from current
traffic). Conflating the two causes wrong remediation: re-architecting
the router when the issue is missing traffic coverage, or collecting
more data when the issue is routing collapse. Aggressively retraining
a rare-but-valid expert destroys the one capability kept for that
domain.

Mechanism: no remediation verdict is reachable without BOTH audits
recorded for the same actor, fresh, and with enough samples to mean
something.

1. Drill-time audit: did the capability fire correctly when exercised
   on purpose (chaos/drill runs), with stable routing confidence and
   retained knowledge?
2. Traffic audit: is the tool's expected input domain actually present
   in current traffic, and at what share?

The disambiguation matrix over a cold actor:

- drills fail (success, retention, or stability below floor):
  broken -> REMEDIATE, whatever traffic says.
- drills pass and the domain is common in traffic while activation
  stays cold: routing/dispatch collapse -> REMEDIATE.
- drills pass, domain rare, activation roughly proportional to the
  domain share: rare-but-valid -> PRESERVE_MONITOR. Do not retrain.
- either audit missing, stale, mismatched, or under-sampled:
  INSUFFICIENT_EVIDENCE. Remediation is not authorized; the verdict
  is an abstention, never a guess in either direction.

Readiness score (per cold actor): activation adequacy (observed
activation rate relative to the domain share, capped at 1), drill
success, routing-confidence stability, and knowledge retention.
Success and retention enter as Wilson score lower bounds, not raw
rates, so a 1/1 drill record cannot masquerade as proven readiness.
The composite is reported, but the preserve decision is a conjunction
of per-component floors: a high composite cannot mask a failed
component (no blended-score hiding).

Dormancy is tracked from the last activation (or an open dormancy
episode), and reactivation success is measured on the FIRST
reappearance after each dormancy episode only; later successes do
not inflate the rate.

Boundaries, stated plainly: audit records are caller-supplied counts.
This module derives every verdict from those counts and refuses
under-sampled or stale evidence, but it cannot prove the counts came
from real drills or real traffic; the harness that records them owns
that provenance. Timestamps are epoch seconds supplied by the caller;
``now`` is an explicit input so every decision is reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from itertools import pairwise

__all__ = [
    "ActivationWindow",
    "ColdAssessment",
    "ColdState",
    "DecisionLog",
    "DormancyEpisode",
    "DrillAudit",
    "ReadinessScore",
    "ReasonCode",
    "RemediationNotAuthorized",
    "TrafficAudit",
    "TriageConfig",
    "TriageDecision",
    "TriageInput",
    "TriageVerdict",
    "assess_cold",
    "authorize_remediation",
    "parse_triage_record",
    "readiness_score",
    "triage",
    "wilson_lower_bound",
    "wilson_upper_bound",
]

# 95% Wilson interval. Fixed, not configurable: the interval width is
# part of the evidence standard, not a tuning knob.
_WILSON_Z = 1.96


class TriageVerdict(Enum):
    NOT_COLD = "not_cold"
    PRESERVE_MONITOR = "preserve_monitor"
    REMEDIATE = "remediate"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ColdState(Enum):
    COLD = "cold"
    NOT_COLD = "not_cold"
    UNKNOWN = "unknown"


class ReasonCode(Enum):
    ACTIVATION_ABOVE_THRESHOLD = "activation_above_threshold"
    ACTIVATION_BELOW_THRESHOLD = "activation_below_threshold"
    INSUFFICIENT_WINDOWS = "insufficient_windows"
    MISSING_DRILL_AUDIT = "missing_drill_audit"
    MISSING_TRAFFIC_AUDIT = "missing_traffic_audit"
    AUDIT_ACTOR_MISMATCH = "audit_actor_mismatch"
    AUDIT_STALE = "audit_stale"
    AUDIT_FROM_FUTURE = "audit_from_future"
    DRILL_UNDER_SAMPLED = "drill_under_sampled"
    TRAFFIC_UNDER_SAMPLED = "traffic_under_sampled"
    DRILL_SUCCESS_BELOW_FLOOR = "drill_success_below_floor"
    RETENTION_BELOW_FLOOR = "retention_below_floor"
    STABILITY_BELOW_FLOOR = "stability_below_floor"
    DOMAIN_COMMON_ACTIVATION_COLD = "domain_common_activation_cold"
    ACTIVATION_NOT_PROPORTIONAL = "activation_not_proportional"
    READINESS_BELOW_FLOOR = "readiness_below_floor"
    RARE_BUT_VALID = "rare_but_valid"


class RemediationNotAuthorized(RuntimeError):
    """Raised when remediation is attempted without a REMEDIATE verdict."""


def _check_actor(actor_id: str) -> None:
    if not isinstance(actor_id, str) or not actor_id.strip():
        raise TypeError("actor_id must be a non-empty string")


def _check_count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"{name} must be a non-negative integer")


def _check_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _check_unit(name: str, value: float, *, allow_zero: bool = True) -> None:
    _check_finite(name, value)
    low_ok = value >= 0.0 if allow_zero else value > 0.0
    if not low_ok or value > 1.0:
        raise ValueError(f"{name} must be in {'[0, 1]' if allow_zero else '(0, 1]'}")


def wilson_lower_bound(successes: int, attempts: int) -> float:
    """Wilson score lower bound (95%) for a binomial proportion."""
    _check_count("successes", successes)
    _check_count("attempts", attempts)
    if successes > attempts:
        raise ValueError("successes cannot exceed attempts")
    if attempts == 0:
        return 0.0
    return _wilson(successes, attempts)[0]


def wilson_upper_bound(successes: int, attempts: int) -> float:
    """Wilson score upper bound (95%) for a binomial proportion."""
    _check_count("successes", successes)
    _check_count("attempts", attempts)
    if successes > attempts:
        raise ValueError("successes cannot exceed attempts")
    if attempts == 0:
        return 1.0
    return _wilson(successes, attempts)[1]


def _wilson(successes: int, attempts: int) -> tuple[float, float]:
    z = _WILSON_Z
    n = float(attempts)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class TriageConfig:
    """Cold threshold and evidence floors. Defaults are this unit's
    calibration, pinned by tests, not constants from the issue."""

    activation_threshold: float = 0.01
    windows_required: int = 3
    min_drill_attempts: int = 20
    min_retention_probes: int = 20
    min_traffic_items: int = 1000
    min_confidence_samples: int = 5
    audit_max_age_seconds: float = 7 * 24 * 3600.0
    success_floor: float = 0.80
    retention_floor: float = 0.80
    stability_floor: float = 0.80
    activation_adequacy_floor: float = 0.50
    readiness_floor: float = 0.75
    domain_ceiling: float = 0.02
    weights: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)

    def __post_init__(self) -> None:
        _check_unit("activation_threshold", self.activation_threshold, allow_zero=False)
        if self.activation_threshold >= 1.0:
            raise ValueError("activation_threshold must be below 1")
        for name in (
            "windows_required",
            "min_drill_attempts",
            "min_retention_probes",
            "min_traffic_items",
            "min_confidence_samples",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.min_confidence_samples < 2:
            raise ValueError("min_confidence_samples must be at least 2 (stability)")
        _check_finite("audit_max_age_seconds", self.audit_max_age_seconds)
        if self.audit_max_age_seconds <= 0:
            raise ValueError("audit_max_age_seconds must be positive")
        for name in (
            "success_floor",
            "retention_floor",
            "stability_floor",
            "activation_adequacy_floor",
            "readiness_floor",
            "domain_ceiling",
        ):
            _check_unit(name, getattr(self, name))
        if len(self.weights) != 4:
            raise ValueError("weights must have exactly 4 components")
        for weight in self.weights:
            _check_unit("weight", weight)
        if abs(sum(self.weights) - 1.0) > 1e-9:
            raise ValueError("weights must sum to 1")


@dataclass(frozen=True)
class ActivationWindow:
    """One observation window: actor activations over total calls."""

    actor_id: str
    window_start: float
    window_end: float
    activations: int
    total_calls: int

    def __post_init__(self) -> None:
        _check_actor(self.actor_id)
        _check_finite("window_start", self.window_start)
        _check_finite("window_end", self.window_end)
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        _check_count("activations", self.activations)
        _check_count("total_calls", self.total_calls)
        if self.activations > self.total_calls:
            raise ValueError("activations cannot exceed total_calls")

    @property
    def rate(self) -> float | None:
        if self.total_calls == 0:
            return None
        return self.activations / self.total_calls


@dataclass(frozen=True)
class DrillAudit:
    """Drill-time audit: exercised on purpose, outcomes counted."""

    actor_id: str
    audited_at: float
    drill_attempts: int
    drill_successes: int
    routing_confidences: tuple[float, ...]
    retention_probes: int
    retention_passes: int

    def __post_init__(self) -> None:
        _check_actor(self.actor_id)
        _check_finite("audited_at", self.audited_at)
        _check_count("drill_attempts", self.drill_attempts)
        _check_count("drill_successes", self.drill_successes)
        _check_count("retention_probes", self.retention_probes)
        _check_count("retention_passes", self.retention_passes)
        if self.drill_successes > self.drill_attempts:
            raise ValueError("drill_successes cannot exceed drill_attempts")
        if self.retention_passes > self.retention_probes:
            raise ValueError("retention_passes cannot exceed retention_probes")
        for confidence in self.routing_confidences:
            _check_unit("routing_confidence", confidence)


@dataclass(frozen=True)
class TrafficAudit:
    """Traffic audit: how much of current traffic is the actor's domain."""

    actor_id: str
    audited_at: float
    total_items: int
    domain_items: int

    def __post_init__(self) -> None:
        _check_actor(self.actor_id)
        _check_finite("audited_at", self.audited_at)
        _check_count("total_items", self.total_items)
        _check_count("domain_items", self.domain_items)
        if self.domain_items > self.total_items:
            raise ValueError("domain_items cannot exceed total_items")

    @property
    def domain_share(self) -> float | None:
        if self.total_items == 0:
            return None
        return self.domain_items / self.total_items


@dataclass(frozen=True)
class DormancyEpisode:
    """One dormancy episode. ``first_reappearance_success`` is set
    exactly when the actor has reappeared; later outcomes are not
    recorded here and cannot inflate the reactivation rate."""

    actor_id: str
    dormant_since: float
    reappeared_at: float | None = None
    first_reappearance_success: bool | None = None

    def __post_init__(self) -> None:
        _check_actor(self.actor_id)
        _check_finite("dormant_since", self.dormant_since)
        if (self.reappeared_at is None) != (self.first_reappearance_success is None):
            raise ValueError("reappeared_at and first_reappearance_success must be set together")
        if self.reappeared_at is not None:
            _check_finite("reappeared_at", self.reappeared_at)
            if self.reappeared_at < self.dormant_since:
                raise ValueError("reappeared_at cannot precede dormant_since")
            if not isinstance(self.first_reappearance_success, bool):
                raise TypeError("first_reappearance_success must be a boolean")


@dataclass(frozen=True)
class ColdAssessment:
    state: ColdState
    activation_rate: float | None
    windows_considered: int
    activations: int
    total_calls: int


@dataclass(frozen=True)
class ReadinessScore:
    activation_adequacy: float
    success_lower_bound: float
    stability: float
    retention_lower_bound: float
    composite: float

    def to_dict(self) -> dict[str, float]:
        return {
            "activation_adequacy": self.activation_adequacy,
            "success_lower_bound": self.success_lower_bound,
            "stability": self.stability,
            "retention_lower_bound": self.retention_lower_bound,
            "composite": self.composite,
        }


@dataclass(frozen=True)
class TriageDecision:
    """The logged decision. Carries both audit timestamps (or None)
    so the record itself proves whether both audits preceded it."""

    actor_id: str
    decided_at: float
    verdict: TriageVerdict
    reasons: tuple[ReasonCode, ...]
    cold: ColdAssessment
    readiness: ReadinessScore | None
    drill_audited_at: float | None
    traffic_audited_at: float | None
    dormancy_seconds: float | None
    dormancy_is_lower_bound: bool
    reactivation_episodes: int
    reactivation_successes: int
    reactivation_rate: float | None
    reactivation_lower_bound: float | None
    open_dormancy_episodes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "actor_id": self.actor_id,
            "decided_at": self.decided_at,
            "verdict": self.verdict.value,
            "reasons": [reason.value for reason in self.reasons],
            "cold_state": self.cold.state.value,
            "activation_rate": self.cold.activation_rate,
            "windows_considered": self.cold.windows_considered,
            "activations": self.cold.activations,
            "total_calls": self.cold.total_calls,
            "readiness": self.readiness.to_dict() if self.readiness else None,
            "drill_audited_at": self.drill_audited_at,
            "traffic_audited_at": self.traffic_audited_at,
            "dormancy_seconds": self.dormancy_seconds,
            "dormancy_is_lower_bound": self.dormancy_is_lower_bound,
            "reactivation_episodes": self.reactivation_episodes,
            "reactivation_successes": self.reactivation_successes,
            "reactivation_rate": self.reactivation_rate,
            "reactivation_lower_bound": self.reactivation_lower_bound,
            "open_dormancy_episodes": self.open_dormancy_episodes,
        }


@dataclass(frozen=True)
class TriageInput:
    actor_id: str
    now: float
    windows: tuple[ActivationWindow, ...]
    drill_audit: DrillAudit | None
    traffic_audit: TrafficAudit | None
    dormancy_episodes: tuple[DormancyEpisode, ...] = ()
    last_activation_at: float | None = None


def assess_cold(
    actor_id: str,
    windows: tuple[ActivationWindow, ...],
    config: TriageConfig,
    now: float,
) -> ColdAssessment:
    """Cold = aggregate activation below threshold over the most
    recent ``windows_required`` windows, with the most recent window
    also below threshold (a revival in the latest window is not
    cold, however quiet the earlier ones were)."""
    _check_actor(actor_id)
    _check_finite("now", now)
    mine = sorted(
        (w for w in windows if w.actor_id == actor_id),
        key=lambda w: (w.window_start, w.window_end),
    )
    for earlier, later in pairwise(mine):
        if later.window_start < earlier.window_end:
            raise ValueError("activation windows overlap")
    usable = [w for w in mine if w.window_end <= now and w.total_calls > 0]
    if len(usable) < config.windows_required:
        return ColdAssessment(ColdState.UNKNOWN, None, len(usable), 0, 0)
    considered = usable[-config.windows_required :]
    activations = sum(w.activations for w in considered)
    total = sum(w.total_calls for w in considered)
    rate = activations / total
    latest_rate = considered[-1].activations / considered[-1].total_calls
    cold = rate < config.activation_threshold and latest_rate < config.activation_threshold
    return ColdAssessment(
        ColdState.COLD if cold else ColdState.NOT_COLD,
        rate,
        len(considered),
        activations,
        total,
    )


def _stability(confidences: tuple[float, ...]) -> float:
    # Population standard deviation of a [0, 1] variable is at most
    # 0.5, so 1 - 2*std maps perfect stability to 1 and maximal
    # bimodal swing to 0.
    mean = sum(confidences) / len(confidences)
    variance = sum((c - mean) ** 2 for c in confidences) / len(confidences)
    return max(0.0, 1.0 - 2.0 * math.sqrt(variance))


def readiness_score(
    activation_rate: float,
    drill: DrillAudit,
    traffic: TrafficAudit,
    config: TriageConfig,
) -> ReadinessScore:
    """Composite readiness. Caller must have established both audits
    are sampled enough; this function still refuses empty evidence."""
    _check_unit("activation_rate", activation_rate)
    share = traffic.domain_share
    if share is None or drill.drill_attempts == 0 or drill.retention_probes == 0:
        raise ValueError("readiness requires non-empty drill, retention, traffic evidence")
    if len(drill.routing_confidences) < 2:
        raise ValueError("readiness requires at least 2 routing-confidence samples")
    adequacy = 1.0 if share == 0.0 else min(1.0, activation_rate / share)
    success = wilson_lower_bound(drill.drill_successes, drill.drill_attempts)
    stability = _stability(drill.routing_confidences)
    retention = wilson_lower_bound(drill.retention_passes, drill.retention_probes)
    composite = (
        config.weights[0] * adequacy
        + config.weights[1] * success
        + config.weights[2] * stability
        + config.weights[3] * retention
    )
    return ReadinessScore(adequacy, success, stability, retention, composite)


def _audit_problems(
    actor_id: str,
    drill: DrillAudit | None,
    traffic: TrafficAudit | None,
    config: TriageConfig,
    now: float,
) -> list[ReasonCode]:
    problems: list[ReasonCode] = []
    if drill is None:
        problems.append(ReasonCode.MISSING_DRILL_AUDIT)
    if traffic is None:
        problems.append(ReasonCode.MISSING_TRAFFIC_AUDIT)
    for audit in (drill, traffic):
        if audit is None:
            continue
        if audit.actor_id != actor_id:
            problems.append(ReasonCode.AUDIT_ACTOR_MISMATCH)
        if audit.audited_at > now:
            problems.append(ReasonCode.AUDIT_FROM_FUTURE)
        elif now - audit.audited_at > config.audit_max_age_seconds:
            problems.append(ReasonCode.AUDIT_STALE)
    if drill is not None and (
        drill.drill_attempts < config.min_drill_attempts
        or drill.retention_probes < config.min_retention_probes
        or len(drill.routing_confidences) < config.min_confidence_samples
    ):
        problems.append(ReasonCode.DRILL_UNDER_SAMPLED)
    if traffic is not None and traffic.total_items < config.min_traffic_items:
        problems.append(ReasonCode.TRAFFIC_UNDER_SAMPLED)
    return problems


def triage(record: TriageInput, config: TriageConfig | None = None) -> TriageDecision:
    """Decide preserve vs remediate for one actor. REMEDIATE and
    PRESERVE_MONITOR are unreachable without both audits recorded,
    fresh, matched, and adequately sampled."""
    cfg = config if config is not None else TriageConfig()
    _check_actor(record.actor_id)
    _check_finite("now", record.now)
    if record.last_activation_at is not None:
        _check_finite("last_activation_at", record.last_activation_at)
        if record.last_activation_at > record.now:
            raise ValueError("last_activation_at cannot be in the future")
    episodes = tuple(e for e in record.dormancy_episodes if e.actor_id == record.actor_id)
    if len(episodes) != len(record.dormancy_episodes):
        raise ValueError("dormancy episodes must belong to the triaged actor")
    for episode in episodes:
        if episode.dormant_since > record.now:
            raise ValueError("dormant_since cannot be in the future")
        if episode.reappeared_at is not None and episode.reappeared_at > record.now:
            raise ValueError("reappeared_at cannot be in the future")

    cold = assess_cold(record.actor_id, record.windows, cfg, record.now)
    closed = [e for e in episodes if e.reappeared_at is not None]
    open_eps = [e for e in episodes if e.reappeared_at is None]
    successes = sum(1 for e in closed if e.first_reappearance_success)
    dormancy, dormancy_lb = _dormancy(record, cold, open_eps)

    def decide(
        verdict: TriageVerdict,
        reasons: tuple[ReasonCode, ...],
        readiness: ReadinessScore | None,
    ) -> TriageDecision:
        return TriageDecision(
            actor_id=record.actor_id,
            decided_at=record.now,
            verdict=verdict,
            reasons=reasons,
            cold=cold,
            readiness=readiness,
            drill_audited_at=record.drill_audit.audited_at if record.drill_audit else None,
            traffic_audited_at=(record.traffic_audit.audited_at if record.traffic_audit else None),
            dormancy_seconds=dormancy,
            dormancy_is_lower_bound=dormancy_lb,
            reactivation_episodes=len(closed),
            reactivation_successes=successes,
            reactivation_rate=(successes / len(closed)) if closed else None,
            reactivation_lower_bound=(
                wilson_lower_bound(successes, len(closed)) if closed else None
            ),
            open_dormancy_episodes=len(open_eps),
        )

    if cold.state is ColdState.UNKNOWN:
        return decide(
            TriageVerdict.INSUFFICIENT_EVIDENCE,
            (ReasonCode.INSUFFICIENT_WINDOWS,),
            None,
        )
    if cold.state is ColdState.NOT_COLD:
        return decide(
            TriageVerdict.NOT_COLD,
            (ReasonCode.ACTIVATION_ABOVE_THRESHOLD,),
            None,
        )

    problems = _audit_problems(
        record.actor_id, record.drill_audit, record.traffic_audit, cfg, record.now
    )
    if problems:
        return decide(
            TriageVerdict.INSUFFICIENT_EVIDENCE,
            (ReasonCode.ACTIVATION_BELOW_THRESHOLD, *problems),
            None,
        )
    drill = record.drill_audit
    traffic = record.traffic_audit
    if drill is None or traffic is None or cold.activation_rate is None:
        # Unreachable: _audit_problems and ColdState.COLD establish all
        # three. A plain raise, not assert, so the guard holds under -O.
        raise RuntimeError("cold triage reached scoring without both audits")
    readiness = readiness_score(cold.activation_rate, drill, traffic, cfg)

    failures: list[ReasonCode] = []
    if readiness.success_lower_bound < cfg.success_floor:
        failures.append(ReasonCode.DRILL_SUCCESS_BELOW_FLOOR)
    if readiness.retention_lower_bound < cfg.retention_floor:
        failures.append(ReasonCode.RETENTION_BELOW_FLOOR)
    if readiness.stability < cfg.stability_floor:
        failures.append(ReasonCode.STABILITY_BELOW_FLOOR)
    domain_upper = wilson_upper_bound(traffic.domain_items, traffic.total_items)
    if domain_upper > cfg.domain_ceiling:
        failures.append(ReasonCode.DOMAIN_COMMON_ACTIVATION_COLD)
    if readiness.activation_adequacy < cfg.activation_adequacy_floor:
        failures.append(ReasonCode.ACTIVATION_NOT_PROPORTIONAL)
    if readiness.composite < cfg.readiness_floor:
        failures.append(ReasonCode.READINESS_BELOW_FLOOR)
    if failures:
        return decide(
            TriageVerdict.REMEDIATE,
            (ReasonCode.ACTIVATION_BELOW_THRESHOLD, *failures),
            readiness,
        )
    return decide(
        TriageVerdict.PRESERVE_MONITOR,
        (ReasonCode.ACTIVATION_BELOW_THRESHOLD, ReasonCode.RARE_BUT_VALID),
        readiness,
    )


def _dormancy(
    record: TriageInput,
    cold: ColdAssessment,
    open_eps: list[DormancyEpisode],
) -> tuple[float | None, bool]:
    if open_eps:
        since = min(e.dormant_since for e in open_eps)
        if record.last_activation_at is not None and record.last_activation_at > since:
            raise ValueError("last_activation_at is after an open dormancy start")
        return record.now - since, False
    if record.last_activation_at is not None:
        return record.now - record.last_activation_at, False
    if cold.state is ColdState.COLD and cold.activations == 0:
        mine = sorted(
            (w for w in record.windows if w.actor_id == record.actor_id),
            key=lambda w: w.window_start,
        )
        usable = [w for w in mine if w.window_end <= record.now and w.total_calls > 0]
        if usable:
            return record.now - usable[-cold.windows_considered].window_start, True
    return None, False


def authorize_remediation(decision: TriageDecision) -> None:
    """Enforcement gate: remediation may proceed only on a REMEDIATE
    decision, which by construction required both audits."""
    if decision.verdict is not TriageVerdict.REMEDIATE:
        raise RemediationNotAuthorized(
            f"remediation of {decision.actor_id!r} not authorized: "
            f"verdict is {decision.verdict.value}, reasons "
            f"{[r.value for r in decision.reasons]}"
        )


@dataclass
class DecisionLog:
    """Append-only log of triage decisions, monotonic per actor."""

    _entries: list[TriageDecision] = field(default_factory=list)

    def record(self, decision: TriageDecision) -> int:
        for prior in self._entries:
            if prior.actor_id == decision.actor_id and decision.decided_at < prior.decided_at:
                raise ValueError("decisions must be recorded in time order per actor")
        self._entries.append(decision)
        return len(self._entries) - 1

    @property
    def entries(self) -> tuple[TriageDecision, ...]:
        return tuple(self._entries)


# --- JSON record boundary (CLI input). Parsed into typed records;
# unknown keys are rejected so a misspelled audit field cannot
# silently become a missing audit. ---


def _as_dict(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} keys must be strings")
        result[key] = item
    return result


def _reject_unknown(data: dict[str, object], allowed: set[str], name: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{name} has unknown keys: {sorted(unknown)}")


def _req_str(data: dict[str, object], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string")
    return value


def _req_num(data: dict[str, object], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{key} must be a number")
    return float(value)


def _opt_num(data: dict[str, object], key: str) -> float | None:
    if data.get(key) is None:
        return None
    return _req_num(data, key)


def _req_int(data: dict[str, object], key: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an integer")
    return value


def _req_list(data: dict[str, object], key: str) -> list[object]:
    value = data.get(key)
    if not isinstance(value, list):
        raise TypeError(f"{key} must be a list")
    return value


def parse_triage_record(data: object) -> TriageInput:
    """Parse one JSON triage record into a typed TriageInput."""
    root = _as_dict(data, "record")
    _reject_unknown(
        root,
        {
            "actor_id",
            "now",
            "windows",
            "drill_audit",
            "traffic_audit",
            "dormancy_episodes",
            "last_activation_at",
        },
        "record",
    )
    windows: list[ActivationWindow] = []
    for raw in _req_list(root, "windows"):
        item = _as_dict(raw, "window")
        _reject_unknown(
            item,
            {"actor_id", "window_start", "window_end", "activations", "total_calls"},
            "window",
        )
        windows.append(
            ActivationWindow(
                actor_id=_req_str(item, "actor_id"),
                window_start=_req_num(item, "window_start"),
                window_end=_req_num(item, "window_end"),
                activations=_req_int(item, "activations"),
                total_calls=_req_int(item, "total_calls"),
            )
        )
    drill: DrillAudit | None = None
    if root.get("drill_audit") is not None:
        item = _as_dict(root["drill_audit"], "drill_audit")
        _reject_unknown(
            item,
            {
                "actor_id",
                "audited_at",
                "drill_attempts",
                "drill_successes",
                "routing_confidences",
                "retention_probes",
                "retention_passes",
            },
            "drill_audit",
        )
        confidences: list[float] = []
        for raw_conf in _req_list(item, "routing_confidences"):
            if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
                raise TypeError("routing_confidences must be numbers")
            confidences.append(float(raw_conf))
        drill = DrillAudit(
            actor_id=_req_str(item, "actor_id"),
            audited_at=_req_num(item, "audited_at"),
            drill_attempts=_req_int(item, "drill_attempts"),
            drill_successes=_req_int(item, "drill_successes"),
            routing_confidences=tuple(confidences),
            retention_probes=_req_int(item, "retention_probes"),
            retention_passes=_req_int(item, "retention_passes"),
        )
    traffic: TrafficAudit | None = None
    if root.get("traffic_audit") is not None:
        item = _as_dict(root["traffic_audit"], "traffic_audit")
        _reject_unknown(
            item, {"actor_id", "audited_at", "total_items", "domain_items"}, "traffic_audit"
        )
        traffic = TrafficAudit(
            actor_id=_req_str(item, "actor_id"),
            audited_at=_req_num(item, "audited_at"),
            total_items=_req_int(item, "total_items"),
            domain_items=_req_int(item, "domain_items"),
        )
    episodes: list[DormancyEpisode] = []
    raw_episodes = root.get("dormancy_episodes", [])
    if not isinstance(raw_episodes, list):
        raise TypeError("dormancy_episodes must be a list")
    for raw in raw_episodes:
        item = _as_dict(raw, "dormancy_episode")
        _reject_unknown(
            item,
            {"actor_id", "dormant_since", "reappeared_at", "first_reappearance_success"},
            "dormancy_episode",
        )
        success = item.get("first_reappearance_success")
        if success is not None and not isinstance(success, bool):
            raise TypeError("first_reappearance_success must be a boolean or null")
        episodes.append(
            DormancyEpisode(
                actor_id=_req_str(item, "actor_id"),
                dormant_since=_req_num(item, "dormant_since"),
                reappeared_at=_opt_num(item, "reappeared_at"),
                first_reappearance_success=success,
            )
        )
    return TriageInput(
        actor_id=_req_str(root, "actor_id"),
        now=_req_num(root, "now"),
        windows=tuple(windows),
        drill_audit=drill,
        traffic_audit=traffic,
        dormancy_episodes=tuple(episodes),
        last_activation_at=_opt_num(root, "last_activation_at"),
    )
