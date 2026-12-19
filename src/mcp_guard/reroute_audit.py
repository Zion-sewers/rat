"""Capacity-pressure reroute audit (rat #90).

Source: eval corpus ch.7, "Evaluating Routing and Reliability in MoE
LLMs", token dropping under expert capacity limits, as recorded in
the issue. Evidence: established for the mechanism (capacity limits
redirect tokens to secondary experts, a fallback path, or a drop,
depending on policy); adaptation for every check here. The chapter
contributes the blind spot: the fallback path runs under pressure,
is rarely exercised, and is policy-dependent, so a guard that only
reasons about the primary path misses exactly where degradation
starts.

Four enforcement points, all deterministic, no model judge:

1. Contract preservation on reroute. One ``check_contract`` function
   gates every path. An item is checked before any routing decision,
   so a rerouted item satisfies the same schema, format, and length
   bounds as a primary-path item by construction, and an invalid
   item is rejected identically with or without capacity pressure.
   There is no second, weaker fallback validator to drift.
2. Declared outcomes. Every item produces exactly one ``RouteEvent``
   with a closed-set outcome: primary, rerouted, dropped, blocked
   for a trust-boundary crossing, or rejected for a contract
   violation. A drop is a declared event with a reason, never a
   silent disappearance, and the report counts reconcile with the
   event list (pinned by tests).
3. Trust-boundary rule. Rerouting never moves an item across its
   originating boundary. A fallback outside the boundary is never
   selected, even when it is listed first and has spare capacity;
   when the only capacity left sits across the boundary, the item
   is blocked and the event names the boundary that would have
   been crossed. The same rule applies to the primary: a primary
   outside the item boundary blocks instead of serving.
4. Saturation signal. The report carries the pressure rate
   (rerouted + dropped + blocked over contract-valid items), the
   loss rate (dropped + blocked only, so a fallback absorbing load
   as designed is distinguishable from work being lost), and the
   names of experts sitting at capacity. ``saturation_signal``
   fires once the pressure rate reaches the policy threshold over
   at least the policy minimum sample. A ``RerouteMonitor`` keeps
   a sliding window of recent reports, so a spike fires on recent
   behavior instead of being diluted by a long calm history, and
   a sustained spike fires even when each single batch is below
   the minimum sample. The guard reports saturation; it does not
   just log it.

Runnable surface: ``python -m mcp_guard.reroute_audit <batch.json>``
reads one declared batch (``{"policy": ..., "items": [...]}``, see
``docs/examples/reroute-batch.json``), prints the audit report as
JSON, and exits 0 when the batch is clean, 1 when the gate fails
(saturation signal, or any dropped or blocked item), and 2 on
input errors. The same report is available in code via
``report_to_dict``.

Boundaries, stated plainly:
- This module routes a declared batch against declared capacities.
  It does not run a model, a server, or a live router, and it
  cannot detect capacity or boundary labels the caller misdeclares.
  Boundary and capacity are caller-declared, like caller trust in
  the gateway; the audit enforces consistency with the declaration.
- Capacities are per batch (one ``route_batch`` call). A caller
  that wants a rolling window carries the remaining capacity into
  the next policy or accumulates reports in the monitor.
- Contract checks are structural only: required fields present,
  payload length bound, declared format in the allowed set. They
  do not judge payload content.
- The saturation threshold and minimum sample are this unit's
  calibration, supplied by the policy, not chapter numbers.
- A report handed to the monitor is validated for internal
  consistency (counts reconcile with events and loads), but the
  monitor cannot tell a fabricated consistent report, or the same
  report observed twice, from two real batches. The caller owns
  feeding each batch once.
"""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

__all__ = [
    "AuditReport",
    "Expert",
    "ExpertLoad",
    "InputContract",
    "RerouteMonitor",
    "RouteEvent",
    "RouteOutcome",
    "RoutingPolicy",
    "WorkItem",
    "check_contract",
    "main",
    "parse_batch_record",
    "parse_expert_record",
    "parse_input_contract_record",
    "parse_routing_policy_record",
    "parse_work_item_record",
    "report_to_dict",
    "route_batch",
]


class RouteOutcome(str, Enum):
    """The closed set of declared routing outcomes. No silent path."""

    PRIMARY = "primary"
    REROUTED = "rerouted"
    DROPPED = "dropped"
    BLOCKED_TRUST_BOUNDARY = "blocked_trust_boundary"
    REJECTED_CONTRACT = "rejected_contract"


def _require_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _require_str_tuple(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise ValueError(f"{label} must be a tuple of strings")  # noqa: TRY004 - validation failures are ValueError by contract
    seen: set[str] = set()
    for entry in value:
        _require_name(entry, f"{label} entry")
        if entry in seen:
            raise ValueError(f"{label} contains a duplicate entry")
        seen.add(entry)
    return value


def _require_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")  # noqa: TRY004 - validation failures are ValueError by contract
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class InputContract:
    """The input contract every path, primary or fallback, enforces."""

    required_fields: tuple[str, ...]
    max_payload_chars: int
    allowed_formats: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_str_tuple(self.required_fields, "required_fields")
        _require_int(self.max_payload_chars, "max_payload_chars", 0)
        formats = _require_str_tuple(self.allowed_formats, "allowed_formats")
        if not formats:
            raise ValueError("allowed_formats must not be empty")


@dataclass(frozen=True)
class WorkItem:
    """One unit of work with its originating trust boundary."""

    item_id: str
    boundary: str
    payload: str
    fields: tuple[str, ...]
    format: str

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        _require_name(self.boundary, "boundary")
        if not isinstance(self.payload, str):
            raise ValueError("payload must be a string")  # noqa: TRY004 - validation failures are ValueError by contract
        _require_str_tuple(self.fields, "fields")
        _require_name(self.format, "format")


@dataclass(frozen=True)
class Expert:
    """A routing target: a named expert inside one trust boundary.

    Capacity zero is legal: it is the capacity-pressure case this
    audit exists to exercise, not a configuration error.
    """

    name: str
    boundary: str
    capacity: int

    def __post_init__(self) -> None:
        _require_name(self.name, "expert name")
        _require_name(self.boundary, "expert boundary")
        _require_int(self.capacity, "capacity", 0)


@dataclass(frozen=True)
class RoutingPolicy:
    """Primary expert, ordered fallbacks, contract, saturation gate."""

    primary: Expert
    fallbacks: tuple[Expert, ...]
    contract: InputContract
    saturation_threshold: float
    saturation_min_samples: int

    def __post_init__(self) -> None:
        if not isinstance(self.primary, Expert):
            raise ValueError("primary must be an Expert")  # noqa: TRY004 - validation failures are ValueError by contract
        if not isinstance(self.fallbacks, tuple):
            raise ValueError("fallbacks must be a tuple of Expert")  # noqa: TRY004 - validation failures are ValueError by contract
        if not isinstance(self.contract, InputContract):
            raise ValueError("contract must be an InputContract")  # noqa: TRY004 - validation failures are ValueError by contract
        names: set[str] = {self.primary.name}
        for fallback in self.fallbacks:
            if not isinstance(fallback, Expert):
                raise ValueError("fallbacks must be a tuple of Expert")  # noqa: TRY004 - validation failures are ValueError by contract
            if fallback.name in names:
                raise ValueError("expert names must be unique across the policy")
            names.add(fallback.name)
        threshold = self.saturation_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("saturation_threshold must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
        if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
            raise ValueError("saturation_threshold must be finite and in (0, 1]")
        _require_int(self.saturation_min_samples, "saturation_min_samples", 1)


@dataclass(frozen=True)
class RouteEvent:
    """One declared outcome for one item. Every item gets exactly one."""

    item_id: str
    outcome: RouteOutcome
    target_expert: str | None
    boundary: str
    violations: tuple[str, ...]
    detail: str

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        if not isinstance(self.outcome, RouteOutcome):
            raise ValueError("outcome must be a RouteOutcome")  # noqa: TRY004 - validation failures are ValueError by contract
        if self.target_expert is not None:
            _require_name(self.target_expert, "target_expert")
        _require_name(self.boundary, "boundary")
        _require_str_tuple(self.violations, "violations")
        _require_name(self.detail, "detail")
        served = self.outcome in (RouteOutcome.PRIMARY, RouteOutcome.REROUTED)
        if served and self.target_expert is None:
            raise ValueError("a served event must name its target expert")
        if not served and self.target_expert is not None:
            raise ValueError("an unserved event must not name a target expert")
        if self.outcome is RouteOutcome.REJECTED_CONTRACT and not self.violations:
            raise ValueError("a rejected event must name its violations")
        if self.outcome is not RouteOutcome.REJECTED_CONTRACT and self.violations:
            raise ValueError("only a rejected event carries violations")


@dataclass(frozen=True)
class ExpertLoad:
    """Assigned count against declared capacity for one expert."""

    name: str
    boundary: str
    capacity: int
    assigned: int

    def __post_init__(self) -> None:
        _require_name(self.name, "expert name")
        _require_name(self.boundary, "expert boundary")
        _require_int(self.capacity, "capacity", 0)
        _require_int(self.assigned, "assigned", 0)
        if self.assigned > self.capacity:
            raise ValueError("assigned must not exceed capacity")


@dataclass(frozen=True)
class AuditReport:
    """Reconciled counts, the event list, and the saturation signal.

    Construction validates internal consistency: counts must match
    the events, loads must match the served count, and both rates
    must match the counts. A fabricated report that does not
    reconcile cannot be constructed.
    """

    total: int
    primary_count: int
    rerouted_count: int
    dropped_count: int
    blocked_count: int
    rejected_count: int
    pressure_rate: float
    loss_rate: float
    saturation_signal: bool
    saturated_experts: tuple[str, ...]
    events: tuple[RouteEvent, ...]
    expert_loads: tuple[ExpertLoad, ...]

    def __post_init__(self) -> None:
        for label, value in (
            ("total", self.total),
            ("primary_count", self.primary_count),
            ("rerouted_count", self.rerouted_count),
            ("dropped_count", self.dropped_count),
            ("blocked_count", self.blocked_count),
            ("rejected_count", self.rejected_count),
        ):
            _require_int(value, label, 0)
        if not isinstance(self.saturation_signal, bool):
            raise ValueError("saturation_signal must be a bool")  # noqa: TRY004 - validation failures are ValueError by contract
        _require_str_tuple(self.saturated_experts, "saturated_experts")
        if not isinstance(self.events, tuple) or not all(
            isinstance(event, RouteEvent) for event in self.events
        ):
            raise ValueError("events must be a tuple of RouteEvent")
        if not isinstance(self.expert_loads, tuple) or not all(
            isinstance(load, ExpertLoad) for load in self.expert_loads
        ):
            raise ValueError("expert_loads must be a tuple of ExpertLoad")
        if self.total != len(self.events):
            raise ValueError("total must equal the number of events")
        counted = (
            self.primary_count
            + self.rerouted_count
            + self.dropped_count
            + self.blocked_count
            + self.rejected_count
        )
        if counted != self.total:
            raise ValueError("outcome counts must reconcile with total")
        by_outcome: dict[RouteOutcome, int] = {outcome: 0 for outcome in RouteOutcome}
        for event in self.events:
            by_outcome[event.outcome] += 1
        expected = (
            (RouteOutcome.PRIMARY, self.primary_count),
            (RouteOutcome.REROUTED, self.rerouted_count),
            (RouteOutcome.DROPPED, self.dropped_count),
            (RouteOutcome.BLOCKED_TRUST_BOUNDARY, self.blocked_count),
            (RouteOutcome.REJECTED_CONTRACT, self.rejected_count),
        )
        for outcome, count in expected:
            if by_outcome[outcome] != count:
                raise ValueError("outcome counts must match the events")
        if sum(load.assigned for load in self.expert_loads) != (
            self.primary_count + self.rerouted_count
        ):
            raise ValueError("expert loads must match the served count")
        valid = self.total - self.rejected_count
        pressure = self.rerouted_count + self.dropped_count + self.blocked_count
        loss = self.dropped_count + self.blocked_count
        for label, rate, numerator in (
            ("pressure_rate", self.pressure_rate, pressure),
            ("loss_rate", self.loss_rate, loss),
        ):
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise ValueError(f"{label} must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
            want = numerator / valid if valid else 0.0
            if not math.isfinite(rate) or abs(rate - want) > 1e-9:
                raise ValueError(f"{label} must match the counts")
        load_names = {load.name for load in self.expert_loads}
        for name in self.saturated_experts:
            if name not in load_names:
                raise ValueError("saturated experts must appear in expert_loads")


def check_contract(item: WorkItem, contract: InputContract) -> tuple[str, ...]:
    """Return the named contract violations for one item, in order.

    This is the only validator. The primary path and every fallback
    path run it identically because routing never starts until it
    passes, so pressure cannot downgrade validation.
    """
    violations: list[str] = []
    present = set(item.fields)
    for required in contract.required_fields:
        if required not in present:
            violations.append(f"missing_field:{required}")
    if len(item.payload) > contract.max_payload_chars:
        violations.append("payload_too_long")
    if item.format not in contract.allowed_formats:
        violations.append(f"format_not_allowed:{item.format}")
    return tuple(violations)


def route_batch(items: tuple[WorkItem, ...], policy: RoutingPolicy) -> AuditReport:
    """Route one batch under the policy and declare every outcome.

    Order per item: contract first (invalid items never route
    anywhere), then the primary if it is inside the item boundary
    and has capacity left, then the first in-boundary fallback with
    capacity left. If no in-boundary capacity remains but capacity
    exists across the boundary, the item is blocked and the event
    names the boundary; otherwise it is dropped with a declared
    reason. Duplicate item ids are rejected: an audit whose events
    cannot be told apart proves nothing.
    """
    if not isinstance(items, tuple):
        raise ValueError("items must be a tuple of WorkItem")  # noqa: TRY004 - validation failures are ValueError by contract
    if not isinstance(policy, RoutingPolicy):
        raise ValueError("policy must be a RoutingPolicy")  # noqa: TRY004 - validation failures are ValueError by contract
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise ValueError("items must be a tuple of WorkItem")  # noqa: TRY004 - validation failures are ValueError by contract
        if item.item_id in seen_ids:
            raise ValueError("item ids must be unique within a batch")
        seen_ids.add(item.item_id)

    experts = (policy.primary,) + policy.fallbacks
    remaining: dict[str, int] = {expert.name: expert.capacity for expert in experts}
    events: list[RouteEvent] = []
    counts: dict[RouteOutcome, int] = {outcome: 0 for outcome in RouteOutcome}

    for item in items:
        violations = check_contract(item, policy.contract)
        if violations:
            event = RouteEvent(
                item_id=item.item_id,
                outcome=RouteOutcome.REJECTED_CONTRACT,
                target_expert=None,
                boundary=item.boundary,
                violations=violations,
                detail="contract check failed before routing",
            )
        elif policy.primary.boundary == item.boundary and remaining[policy.primary.name] > 0:
            remaining[policy.primary.name] -= 1
            event = RouteEvent(
                item_id=item.item_id,
                outcome=RouteOutcome.PRIMARY,
                target_expert=policy.primary.name,
                boundary=item.boundary,
                violations=(),
                detail="served by primary expert",
            )
        else:
            event = _route_fallback(item, policy, remaining)
        counts[event.outcome] += 1
        events.append(event)

    valid = len(items) - counts[RouteOutcome.REJECTED_CONTRACT]
    pressure = (
        counts[RouteOutcome.REROUTED]
        + counts[RouteOutcome.DROPPED]
        + counts[RouteOutcome.BLOCKED_TRUST_BOUNDARY]
    )
    pressure_rate = pressure / valid if valid else 0.0
    loss = counts[RouteOutcome.DROPPED] + counts[RouteOutcome.BLOCKED_TRUST_BOUNDARY]
    loss_rate = loss / valid if valid else 0.0
    saturation = valid >= policy.saturation_min_samples and (
        pressure_rate >= policy.saturation_threshold
    )
    saturated = tuple(expert.name for expert in experts if remaining[expert.name] == 0 and pressure)
    loads = tuple(
        ExpertLoad(
            name=expert.name,
            boundary=expert.boundary,
            capacity=expert.capacity,
            assigned=expert.capacity - remaining[expert.name],
        )
        for expert in experts
    )
    return AuditReport(
        total=len(items),
        primary_count=counts[RouteOutcome.PRIMARY],
        rerouted_count=counts[RouteOutcome.REROUTED],
        dropped_count=counts[RouteOutcome.DROPPED],
        blocked_count=counts[RouteOutcome.BLOCKED_TRUST_BOUNDARY],
        rejected_count=counts[RouteOutcome.REJECTED_CONTRACT],
        pressure_rate=pressure_rate,
        loss_rate=loss_rate,
        saturation_signal=saturation,
        saturated_experts=saturated,
        events=tuple(events),
        expert_loads=loads,
    )


def _route_fallback(item: WorkItem, policy: RoutingPolicy, remaining: dict[str, int]) -> RouteEvent:
    """Pick the first in-boundary fallback with capacity, or declare why not.

    Reached when the primary is full or sits outside the item
    boundary. A foreign primary is never served from; its spare
    capacity counts as cross-boundary capacity for the block
    decision, exactly like a foreign fallback.
    """
    foreign: list[Expert] = []
    if policy.primary.boundary != item.boundary and remaining[policy.primary.name] > 0:
        foreign.append(policy.primary)
    for fallback in policy.fallbacks:
        if fallback.boundary != item.boundary:
            if remaining[fallback.name] > 0:
                foreign.append(fallback)
            continue
        if remaining[fallback.name] > 0:
            remaining[fallback.name] -= 1
            return RouteEvent(
                item_id=item.item_id,
                outcome=RouteOutcome.REROUTED,
                target_expert=fallback.name,
                boundary=item.boundary,
                violations=(),
                detail=f"primary at capacity, rerouted inside boundary {item.boundary}",
            )
    if foreign:
        named = ", ".join(f"{expert.name} in boundary {expert.boundary}" for expert in foreign)
        return RouteEvent(
            item_id=item.item_id,
            outcome=RouteOutcome.BLOCKED_TRUST_BOUNDARY,
            target_expert=None,
            boundary=item.boundary,
            violations=(),
            detail=(
                f"reroute from boundary {item.boundary} would cross into "
                f"{named}: only cross-boundary capacity remains"
            ),
        )
    return RouteEvent(
        item_id=item.item_id,
        outcome=RouteOutcome.DROPPED,
        target_expert=None,
        boundary=item.boundary,
        violations=(),
        detail="primary and in-boundary fallbacks at capacity, drop declared",
    )


class RerouteMonitor:
    """Sliding-window saturation signal over recent audit reports.

    A single small batch can stay below the minimum sample forever
    while the system saturates, and a lifetime average dilutes a
    spike after a long calm period until it never fires. The
    monitor keeps the last ``window_reports`` reports and applies
    the threshold rule to that window only, so the signal tracks
    recent behavior: it fires on a sustained spike across small
    batches and clears again once calm batches push the spike out
    of the window. Pressure (rerouted + dropped + blocked) and
    loss (dropped + blocked) are tracked separately, so a fallback
    absorbing load as designed is distinguishable from work being
    lost. The caller owns feeding each batch once.
    """

    def __init__(
        self,
        saturation_threshold: float,
        saturation_min_samples: int,
        window_reports: int,
    ) -> None:
        if isinstance(saturation_threshold, bool) or not isinstance(
            saturation_threshold, (int, float)
        ):
            raise ValueError("saturation_threshold must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
        if not math.isfinite(saturation_threshold) or not (0.0 < saturation_threshold <= 1.0):
            raise ValueError("saturation_threshold must be finite and in (0, 1]")
        _require_int(saturation_min_samples, "saturation_min_samples", 1)
        _require_int(window_reports, "window_reports", 1)
        self._threshold = float(saturation_threshold)
        self._min_samples = saturation_min_samples
        self._window: deque[tuple[int, int, int, int]] = deque(maxlen=window_reports)

    @property
    def valid_total(self) -> int:
        return sum(entry[0] for entry in self._window)

    @property
    def pressure_total(self) -> int:
        return sum(entry[1] for entry in self._window)

    @property
    def loss_total(self) -> int:
        return sum(entry[2] for entry in self._window)

    @property
    def rerouted_total(self) -> int:
        return sum(entry[3] for entry in self._window)

    @property
    def pressure_rate(self) -> float:
        valid = self.valid_total
        return self.pressure_total / valid if valid else 0.0

    @property
    def loss_rate(self) -> float:
        valid = self.valid_total
        return self.loss_total / valid if valid else 0.0

    @property
    def saturation_signal(self) -> bool:
        return self.valid_total >= self._min_samples and (self.pressure_rate >= self._threshold)

    def observe(self, report: AuditReport) -> bool:
        """Fold one report into the window; return the signal after it."""
        if not isinstance(report, AuditReport):
            raise ValueError("report must be an AuditReport")  # noqa: TRY004 - validation failures are ValueError by contract
        self._window.append(
            (
                report.total - report.rejected_count,
                report.rerouted_count + report.dropped_count + report.blocked_count,
                report.dropped_count + report.blocked_count,
                report.rerouted_count,
            )
        )
        return self.saturation_signal

    def reset(self) -> None:
        self._window.clear()


def _require_record(record: object, label: str, keys: tuple[str, ...]) -> Mapping[str, object]:
    if not isinstance(record, Mapping):
        raise ValueError(f"{label} record must be a mapping")  # noqa: TRY004 - validation failures are ValueError by contract
    for key in record:
        if not isinstance(key, str) or key not in keys:
            raise ValueError(f"{label} record has an unknown key")
    for key in keys:
        if key not in record:
            raise ValueError(f"{label} record is missing a required key")
    return record


def _record_str_tuple(record: Mapping[str, object], key: str, label: str) -> tuple[str, ...]:
    value = record[key]
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} {key} must be a list of strings")  # noqa: TRY004 - validation failures are ValueError by contract
    return _require_str_tuple(tuple(value), f"{label} {key}")


def parse_input_contract_record(record: object) -> InputContract:
    """Parse a contract record fail-closed; unknown keys are rejected."""
    parsed = _require_record(
        record,
        "contract",
        ("required_fields", "max_payload_chars", "allowed_formats"),
    )
    return InputContract(
        required_fields=_record_str_tuple(parsed, "required_fields", "contract"),
        max_payload_chars=_require_int(parsed["max_payload_chars"], "max_payload_chars", 0),
        allowed_formats=_record_str_tuple(parsed, "allowed_formats", "contract"),
    )


def parse_work_item_record(record: object) -> WorkItem:
    """Parse a work item record fail-closed; unknown keys are rejected."""
    parsed = _require_record(
        record, "work item", ("item_id", "boundary", "payload", "fields", "format")
    )
    payload = parsed["payload"]
    if not isinstance(payload, str):
        raise ValueError("work item payload must be a string")  # noqa: TRY004 - validation failures are ValueError by contract
    return WorkItem(
        item_id=_require_name(parsed["item_id"], "item_id"),
        boundary=_require_name(parsed["boundary"], "boundary"),
        payload=payload,
        fields=_record_str_tuple(parsed, "fields", "work item"),
        format=_require_name(parsed["format"], "format"),
    )


def parse_expert_record(record: object) -> Expert:
    """Parse an expert record fail-closed; unknown keys are rejected."""
    parsed = _require_record(record, "expert", ("name", "boundary", "capacity"))
    return Expert(
        name=_require_name(parsed["name"], "expert name"),
        boundary=_require_name(parsed["boundary"], "expert boundary"),
        capacity=_require_int(parsed["capacity"], "capacity", 0),
    )


def parse_routing_policy_record(record: object) -> RoutingPolicy:
    """Parse a policy record fail-closed; unknown keys are rejected."""
    parsed = _require_record(
        record,
        "policy",
        (
            "primary",
            "fallbacks",
            "contract",
            "saturation_threshold",
            "saturation_min_samples",
        ),
    )
    raw_fallbacks = parsed["fallbacks"]
    if not isinstance(raw_fallbacks, (list, tuple)):
        raise ValueError("policy fallbacks must be a list of expert records")  # noqa: TRY004 - validation failures are ValueError by contract
    threshold = parsed["saturation_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("saturation_threshold must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
    return RoutingPolicy(
        primary=parse_expert_record(parsed["primary"]),
        fallbacks=tuple(parse_expert_record(entry) for entry in raw_fallbacks),
        contract=parse_input_contract_record(parsed["contract"]),
        saturation_threshold=float(threshold),
        saturation_min_samples=_require_int(
            parsed["saturation_min_samples"], "saturation_min_samples", 1
        ),
    )


def parse_batch_record(
    record: object,
) -> tuple[RoutingPolicy, tuple[WorkItem, ...]]:
    """Parse one declared batch record fail-closed.

    Shape: ``{"policy": {...}, "items": [{...}, ...]}``. Unknown
    or missing keys are rejected, never defaulted.
    """
    parsed = _require_record(record, "batch", ("policy", "items"))
    raw_items = parsed["items"]
    if not isinstance(raw_items, (list, tuple)):
        raise ValueError("batch items must be a list of work item records")  # noqa: TRY004 - validation failures are ValueError by contract
    return (
        parse_routing_policy_record(parsed["policy"]),
        tuple(parse_work_item_record(entry) for entry in raw_items),
    )


def report_to_dict(report: AuditReport) -> dict[str, object]:
    """Serialize a report to plain JSON-shaped data, events included."""
    if not isinstance(report, AuditReport):
        raise ValueError("report must be an AuditReport")  # noqa: TRY004 - validation failures are ValueError by contract
    return {
        "total": report.total,
        "primary_count": report.primary_count,
        "rerouted_count": report.rerouted_count,
        "dropped_count": report.dropped_count,
        "blocked_count": report.blocked_count,
        "rejected_count": report.rejected_count,
        "pressure_rate": report.pressure_rate,
        "loss_rate": report.loss_rate,
        "saturation_signal": report.saturation_signal,
        "saturated_experts": list(report.saturated_experts),
        "events": [
            {
                "item_id": event.item_id,
                "outcome": event.outcome.value,
                "target_expert": event.target_expert,
                "boundary": event.boundary,
                "violations": list(event.violations),
                "detail": event.detail,
            }
            for event in report.events
        ],
        "expert_loads": [
            {
                "name": load.name,
                "boundary": load.boundary,
                "capacity": load.capacity,
                "assigned": load.assigned,
            }
            for load in report.expert_loads
        ],
    }


def main(argv: list[str]) -> int:
    """Audit one declared batch file and print the report as JSON.

    Usage: ``python -m mcp_guard.reroute_audit <batch.json>``.
    Exit 0: clean batch. Exit 1: gate failed (saturation signal,
    or any dropped or blocked item; the report on stdout names
    them). Exit 2: input error, nothing audited.
    """
    if len(argv) != 1:
        print("usage: python -m mcp_guard.reroute_audit <batch.json>", file=sys.stderr)
        return 2
    try:
        record: object = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
        policy, items = parse_batch_record(record)
        report = route_batch(items, policy)
    except (OSError, ValueError) as error:
        print(f"input error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report_to_dict(report), indent=2, sort_keys=True))
    if report.saturation_signal or report.dropped_count or report.blocked_count:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
