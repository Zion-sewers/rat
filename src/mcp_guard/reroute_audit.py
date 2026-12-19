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
   (rerouted + dropped + blocked over contract-valid items) and
   fires ``saturation_signal`` once the rate reaches the policy
   threshold over at least the policy minimum sample. A
   ``RerouteMonitor`` accumulates reports over time so a sustained
   spike fires even when each single batch is below the minimum
   sample. The guard reports saturation; it does not just log it.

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
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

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
    "parse_expert_record",
    "parse_input_contract_record",
    "parse_routing_policy_record",
    "parse_work_item_record",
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


@dataclass(frozen=True)
class ExpertLoad:
    """Assigned count against declared capacity for one expert."""

    name: str
    boundary: str
    capacity: int
    assigned: int


@dataclass(frozen=True)
class AuditReport:
    """Reconciled counts, the event list, and the saturation signal."""

    total: int
    primary_count: int
    rerouted_count: int
    dropped_count: int
    blocked_count: int
    rejected_count: int
    pressure_rate: float
    saturation_signal: bool
    events: tuple[RouteEvent, ...]
    expert_loads: tuple[ExpertLoad, ...]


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
        elif policy.primary.boundary != item.boundary:
            event = RouteEvent(
                item_id=item.item_id,
                outcome=RouteOutcome.BLOCKED_TRUST_BOUNDARY,
                target_expert=None,
                boundary=item.boundary,
                violations=(),
                detail=(
                    f"primary expert {policy.primary.name} is outside boundary {item.boundary}"
                ),
            )
        elif remaining[policy.primary.name] > 0:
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
    saturation = valid >= policy.saturation_min_samples and (
        pressure_rate >= policy.saturation_threshold
    )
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
        saturation_signal=saturation,
        events=tuple(events),
        expert_loads=loads,
    )


def _route_fallback(item: WorkItem, policy: RoutingPolicy, remaining: dict[str, int]) -> RouteEvent:
    """Pick the first in-boundary fallback with capacity, or declare why not."""
    cross_boundary_capacity = False
    for fallback in policy.fallbacks:
        if fallback.boundary != item.boundary:
            if remaining[fallback.name] > 0:
                cross_boundary_capacity = True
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
    if cross_boundary_capacity:
        return RouteEvent(
            item_id=item.item_id,
            outcome=RouteOutcome.BLOCKED_TRUST_BOUNDARY,
            target_expert=None,
            boundary=item.boundary,
            violations=(),
            detail=(
                f"reroute would cross boundary {item.boundary}: "
                "only cross-boundary capacity remains"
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
    """Accumulate audit reports over time and fire on sustained pressure.

    A single small batch can stay below the minimum sample forever
    while the system saturates. The monitor sums contract-valid
    items and pressure events across observed reports and applies
    the same threshold rule to the totals, so the signal fires on
    the aggregate. Counts only ever grow until ``reset``; the
    caller owns the window by resetting.
    """

    def __init__(self, saturation_threshold: float, saturation_min_samples: int) -> None:
        if isinstance(saturation_threshold, bool) or not isinstance(
            saturation_threshold, (int, float)
        ):
            raise ValueError("saturation_threshold must be a number")  # noqa: TRY004 - validation failures are ValueError by contract
        if not math.isfinite(saturation_threshold) or not (0.0 < saturation_threshold <= 1.0):
            raise ValueError("saturation_threshold must be finite and in (0, 1]")
        _require_int(saturation_min_samples, "saturation_min_samples", 1)
        self._threshold = float(saturation_threshold)
        self._min_samples = saturation_min_samples
        self._valid = 0
        self._pressure = 0

    @property
    def valid_total(self) -> int:
        return self._valid

    @property
    def pressure_total(self) -> int:
        return self._pressure

    @property
    def pressure_rate(self) -> float:
        return self._pressure / self._valid if self._valid else 0.0

    @property
    def saturation_signal(self) -> bool:
        return self._valid >= self._min_samples and (self.pressure_rate >= self._threshold)

    def observe(self, report: AuditReport) -> bool:
        """Fold one report into the totals; return the signal after it."""
        if not isinstance(report, AuditReport):
            raise ValueError("report must be an AuditReport")  # noqa: TRY004 - validation failures are ValueError by contract
        self._valid += report.total - report.rejected_count
        self._pressure += report.rerouted_count + report.dropped_count + report.blocked_count
        return self.saturation_signal

    def reset(self) -> None:
        self._valid = 0
        self._pressure = 0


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
