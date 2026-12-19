"""Adversarial tests for the capacity-pressure reroute audit (rat #90).

The staging battery: the same batch is routed with no pressure and
under full capacity pressure, and the fallback path must produce the
same contract verdicts as the primary path, with every drop and
block declared as an event.
"""

from __future__ import annotations

import math

import pytest

from mcp_guard.reroute_audit import (
    Expert,
    InputContract,
    RerouteMonitor,
    RouteOutcome,
    RoutingPolicy,
    WorkItem,
    check_contract,
    parse_expert_record,
    parse_input_contract_record,
    parse_routing_policy_record,
    parse_work_item_record,
    route_batch,
)

CONTRACT = InputContract(
    required_fields=("title", "body"),
    max_payload_chars=20,
    allowed_formats=("markdown", "text"),
)


def _item(item_id: str, boundary: str = "docs") -> WorkItem:
    return WorkItem(
        item_id=item_id,
        boundary=boundary,
        payload="short",
        fields=("title", "body"),
        format="markdown",
    )


def _policy(
    primary_capacity: int,
    fallbacks: tuple[Expert, ...],
    threshold: float = 0.5,
    min_samples: int = 4,
) -> RoutingPolicy:
    return RoutingPolicy(
        primary=Expert(name="primary", boundary="docs", capacity=primary_capacity),
        fallbacks=fallbacks,
        contract=CONTRACT,
        saturation_threshold=threshold,
        saturation_min_samples=min_samples,
    )


def _fallback(capacity: int, boundary: str = "docs", name: str = "fallback") -> Expert:
    return Expert(name=name, boundary=boundary, capacity=capacity)


def test_no_pressure_all_primary_no_signal() -> None:
    items = tuple(_item(f"i{n}") for n in range(4))
    report = route_batch(items, _policy(10, (_fallback(10),)))
    assert report.primary_count == 4
    assert report.rerouted_count == 0
    assert report.pressure_rate == 0.0
    assert not report.saturation_signal
    assert all(event.outcome is RouteOutcome.PRIMARY for event in report.events)


def test_capacity_pressure_reroutes_inside_boundary() -> None:
    items = tuple(_item(f"i{n}") for n in range(4))
    report = route_batch(items, _policy(1, (_fallback(10),)))
    assert report.primary_count == 1
    assert report.rerouted_count == 3
    assert report.dropped_count == 0
    rerouted = [e for e in report.events if e.outcome is RouteOutcome.REROUTED]
    assert all(event.target_expert == "fallback" for event in rerouted)
    assert all(event.violations == () for event in rerouted)
    assert report.pressure_rate == 0.75
    assert report.saturation_signal


def test_fallback_contract_parity_under_pressure() -> None:
    """Acceptance: fallback passes the same checks as the primary path.

    Invalid items are rejected with identical violations whether the
    primary has spare capacity or is fully saturated, and no invalid
    item ever reaches a fallback.
    """
    invalid = (
        WorkItem(
            item_id="bad-field",
            boundary="docs",
            payload="short",
            fields=("title",),
            format="markdown",
        ),
        WorkItem(
            item_id="bad-length",
            boundary="docs",
            payload="x" * 21,
            fields=("title", "body"),
            format="markdown",
        ),
        WorkItem(
            item_id="bad-format",
            boundary="docs",
            payload="short",
            fields=("title", "body"),
            format="binary",
        ),
    )
    calm = route_batch(invalid, _policy(10, (_fallback(10),)))
    pressured = route_batch(invalid, _policy(0, (_fallback(10),)))
    for report in (calm, pressured):
        assert report.rejected_count == 3
        assert report.rerouted_count == 0
        assert report.primary_count == 0
    calm_violations = {event.item_id: event.violations for event in calm.events}
    pressured_violations = {event.item_id: event.violations for event in pressured.events}
    assert calm_violations == pressured_violations
    assert calm_violations["bad-field"] == ("missing_field:body",)
    assert calm_violations["bad-length"] == ("payload_too_long",)
    assert calm_violations["bad-format"] == ("format_not_allowed:binary",)
    for item in invalid:
        assert check_contract(item, CONTRACT) == calm_violations[item.item_id]


def test_valid_item_rerouted_not_rejected_under_pressure() -> None:
    report = route_batch((_item("only"),), _policy(0, (_fallback(1),)))
    assert report.rerouted_count == 1
    assert report.rejected_count == 0


def test_drops_are_declared_never_silent() -> None:
    items = tuple(_item(f"i{n}") for n in range(5))
    report = route_batch(items, _policy(1, (_fallback(1),)))
    assert report.primary_count == 1
    assert report.rerouted_count == 1
    assert report.dropped_count == 3
    dropped = [e for e in report.events if e.outcome is RouteOutcome.DROPPED]
    assert [event.item_id for event in dropped] == ["i2", "i3", "i4"]
    assert all(event.target_expert is None for event in dropped)
    assert all("drop declared" in event.detail for event in dropped)
    # Counts reconcile with the event list: nothing disappeared.
    assert report.total == len(report.events) == 5
    counted = (
        report.primary_count
        + report.rerouted_count
        + report.dropped_count
        + report.blocked_count
        + report.rejected_count
    )
    assert counted == report.total
    loads = {load.name: load for load in report.expert_loads}
    assert loads["primary"].assigned == 1
    assert loads["fallback"].assigned == 1


def test_cross_boundary_reroute_blocked_and_named() -> None:
    """Acceptance: a reroute across a trust boundary blocks and logs it."""
    items = (_item("a"), _item("b"))
    report = route_batch(items, _policy(1, (_fallback(10, boundary="travel"),)))
    assert report.primary_count == 1
    assert report.rerouted_count == 0
    assert report.blocked_count == 1
    blocked = report.events[1]
    assert blocked.outcome is RouteOutcome.BLOCKED_TRUST_BOUNDARY
    assert blocked.target_expert is None
    assert "docs" in blocked.detail
    loads = {load.name: load for load in report.expert_loads}
    assert loads["fallback"].assigned == 0


def test_cross_boundary_fallback_listed_first_is_skipped() -> None:
    """Order cannot smuggle a crossing: in-boundary fallback still wins."""
    fallbacks = (
        _fallback(10, boundary="travel", name="foreign"),
        _fallback(10, boundary="docs", name="local"),
    )
    report = route_batch((_item("a"),), _policy(0, fallbacks))
    assert report.rerouted_count == 1
    assert report.events[0].target_expert == "local"
    assert report.blocked_count == 0


def test_primary_outside_boundary_blocks() -> None:
    policy = RoutingPolicy(
        primary=Expert(name="primary", boundary="travel", capacity=10),
        fallbacks=(_fallback(10),),
        contract=CONTRACT,
        saturation_threshold=0.5,
        saturation_min_samples=1,
    )
    report = route_batch((_item("a"),), policy)
    assert report.blocked_count == 1
    assert report.primary_count == 0
    assert report.rerouted_count == 0
    assert "docs" in report.events[0].detail


def test_no_fallbacks_drop_declared() -> None:
    report = route_batch((_item("a"), _item("b")), _policy(1, ()))
    assert report.primary_count == 1
    assert report.dropped_count == 1
    assert report.events[1].outcome is RouteOutcome.DROPPED


def test_saturation_needs_min_samples() -> None:
    items = tuple(_item(f"i{n}") for n in range(3))
    report = route_batch(items, _policy(0, (_fallback(10),), min_samples=4))
    assert report.pressure_rate == 1.0
    assert not report.saturation_signal


def test_saturation_threshold_boundary() -> None:
    items = tuple(_item(f"i{n}") for n in range(4))
    at = route_batch(items, _policy(2, (_fallback(10),), threshold=0.5))
    assert at.pressure_rate == 0.5
    assert at.saturation_signal
    above = route_batch(items, _policy(2, (_fallback(10),), threshold=0.51))
    assert not above.saturation_signal


def test_rejected_items_do_not_count_as_pressure() -> None:
    bad = WorkItem(
        item_id="bad",
        boundary="docs",
        payload="short",
        fields=(),
        format="markdown",
    )
    items = (
        _item("a"),
        _item("b"),
        bad,
        bad.__class__(
            item_id="bad2", boundary="docs", payload="short", fields=(), format="markdown"
        ),
    )
    report = route_batch(items, _policy(2, (_fallback(10),)))
    assert report.rejected_count == 2
    assert report.pressure_rate == 0.0
    assert not report.saturation_signal


def test_empty_batch_is_quiet() -> None:
    report = route_batch((), _policy(0, (_fallback(0),)))
    assert report.total == 0
    assert report.events == ()
    assert report.pressure_rate == 0.0
    assert not report.saturation_signal


def test_duplicate_item_ids_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        route_batch((_item("a"), _item("a")), _policy(10, ()))


def test_monitor_fires_on_aggregate_spike() -> None:
    monitor = RerouteMonitor(saturation_threshold=0.5, saturation_min_samples=4)
    small = route_batch((_item("a"), _item("b")), _policy(0, (_fallback(10),)))
    assert not small.saturation_signal
    assert monitor.observe(small) is False
    assert monitor.observe(small) is True
    assert monitor.valid_total == 4
    assert monitor.pressure_total == 4
    assert monitor.pressure_rate == 1.0
    monitor.reset()
    assert monitor.valid_total == 0
    assert not monitor.saturation_signal


def test_monitor_rejects_bad_gate() -> None:
    with pytest.raises(ValueError):
        RerouteMonitor(saturation_threshold=math.nan, saturation_min_samples=1)
    with pytest.raises(ValueError):
        RerouteMonitor(saturation_threshold=0.0, saturation_min_samples=1)
    with pytest.raises(ValueError):
        RerouteMonitor(saturation_threshold=0.5, saturation_min_samples=0)
    with pytest.raises(ValueError):
        RerouteMonitor(saturation_threshold=True, saturation_min_samples=1)


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.01, math.nan, math.inf, True, "0.5"])
def test_policy_rejects_bad_threshold(threshold: object) -> None:
    with pytest.raises(ValueError):
        RoutingPolicy(
            primary=Expert(name="p", boundary="docs", capacity=1),
            fallbacks=(),
            contract=CONTRACT,
            saturation_threshold=threshold,  # type: ignore[arg-type]
            saturation_min_samples=1,
        )


def test_policy_rejects_duplicate_expert_names() -> None:
    with pytest.raises(ValueError, match="unique"):
        _policy(1, (_fallback(1, name="primary"),))
    with pytest.raises(ValueError, match="unique"):
        _policy(1, (_fallback(1), _fallback(2)))


def test_expert_rejects_negative_and_bool_capacity() -> None:
    with pytest.raises(ValueError):
        Expert(name="e", boundary="docs", capacity=-1)
    with pytest.raises(ValueError):
        Expert(name="e", boundary="docs", capacity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Expert(name=" ", boundary="docs", capacity=1)
    assert Expert(name="e", boundary="docs", capacity=0).capacity == 0


def test_contract_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        InputContract(required_fields=(), max_payload_chars=1, allowed_formats=())
    with pytest.raises(ValueError):
        InputContract(required_fields=("a", "a"), max_payload_chars=1, allowed_formats=("t",))
    with pytest.raises(ValueError):
        InputContract(required_fields=(), max_payload_chars=-1, allowed_formats=("t",))


def test_item_rejects_duplicate_fields_and_blank_ids() -> None:
    with pytest.raises(ValueError):
        WorkItem(
            item_id="a",
            boundary="docs",
            payload="x",
            fields=("title", "title"),
            format="text",
        )
    with pytest.raises(ValueError):
        _item(" ")


def test_parse_records_round_trip() -> None:
    policy = parse_routing_policy_record(
        {
            "primary": {"name": "primary", "boundary": "docs", "capacity": 1},
            "fallbacks": [{"name": "fallback", "boundary": "docs", "capacity": 2}],
            "contract": {
                "required_fields": ["title", "body"],
                "max_payload_chars": 20,
                "allowed_formats": ["markdown"],
            },
            "saturation_threshold": 0.5,
            "saturation_min_samples": 2,
        }
    )
    item = parse_work_item_record(
        {
            "item_id": "a",
            "boundary": "docs",
            "payload": "short",
            "fields": ["title", "body"],
            "format": "markdown",
        }
    )
    report = route_batch((item,), policy)
    assert report.primary_count == 1
    assert parse_expert_record({"name": "e", "boundary": "docs", "capacity": 0}).capacity == 0
    assert (
        parse_input_contract_record(
            {
                "required_fields": [],
                "max_payload_chars": 0,
                "allowed_formats": ["text"],
            }
        ).max_payload_chars
        == 0
    )


@pytest.mark.parametrize(
    "record",
    [
        {"item_id": "a", "boundary": "docs", "payload": "x", "fields": []},
        {
            "item_id": "a",
            "boundary": "docs",
            "payload": "x",
            "fields": [],
            "format": "text",
            "extra": 1,
        },
        {
            "item_id": "a",
            "boundary": "docs",
            "payload": 3,
            "fields": [],
            "format": "text",
        },
        {
            "item_id": "a",
            "boundary": "docs",
            "payload": "x",
            "fields": "title",
            "format": "text",
        },
        "not-a-mapping",
    ],
)
def test_parse_work_item_fails_closed(record: object) -> None:
    with pytest.raises(ValueError):
        parse_work_item_record(record)


def test_parse_policy_fails_closed() -> None:
    with pytest.raises(ValueError):
        parse_routing_policy_record(
            {
                "primary": {"name": "p", "boundary": "docs", "capacity": True},
                "fallbacks": [],
                "contract": {
                    "required_fields": [],
                    "max_payload_chars": 1,
                    "allowed_formats": ["text"],
                },
                "saturation_threshold": 0.5,
                "saturation_min_samples": 1,
            }
        )
    with pytest.raises(ValueError):
        parse_expert_record({"name": "e", "boundary": "docs", "capacity": 1, "x": 2})
