"""Bounded intake admission (rat #106): saturation rejects, never passes.

Adversarial shape: flood a capacity-5 intake with 20 submissions and no
draining -- exactly 5 examined, 15 explicitly rejected, 0 passed
unexamined. The naive timeout-default model (wait, then proceed on
timeout) passes unexamined under the same flood; the shipped admission
has no wait path, so it cannot.
"""

from __future__ import annotations

import random
import threading

import pytest

from mcp_guard.backpressure import (
    AdmissionOutcome,
    AdmissionTicket,
    BackpressurePolicy,
    BoundedIntake,
    IntakeOverflowError,
    OverflowRejection,
)
from mcp_guard.gateway import AuditKind, Gateway, GatewayPolicy, TrustLevel


class BlockingTransport:
    """Transport that holds calls open until released by the test."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.entered = threading.Semaphore(0)
        self.release = threading.Event()

    def call_tool(self, tool_name: str, arguments: dict) -> dict:
        self.calls.append(tool_name)
        self.entered.release()
        assert self.release.wait(timeout=10), "test transport never released"
        return {"content": [{"type": "text", "text": "ok"}]}

    def last_exchange(self) -> tuple[None, None]:
        return None, None


def _gateway(transport: BlockingTransport, capacity: int) -> Gateway:
    return Gateway(
        transport,
        GatewayPolicy(
            tools={"search": TrustLevel.LOW},
            default_trust=TrustLevel.LOW,
            backpressure=BackpressurePolicy(max_in_flight=capacity),
        ),
    )


# --- the issue's flood acceptance -------------------------------------------


def test_flood_capacity_5_twenty_submissions_no_draining() -> None:
    intake = BoundedIntake(BackpressurePolicy(max_in_flight=5))
    tickets: list[AdmissionTicket] = []
    rejections: list[OverflowRejection] = []
    for _ in range(20):
        admission = intake.try_admit()
        if isinstance(admission, AdmissionTicket):
            tickets.append(admission)
        else:
            rejections.append(admission)
    assert len(tickets) == 5
    assert len(rejections) == 15
    assert all(r.outcome is AdmissionOutcome.REJECTED_OVERFLOW for r in rejections)
    assert all(r.depth == 5 and r.capacity == 5 for r in rejections)
    snap = intake.snapshot()
    assert (snap.submitted, snap.examined, snap.rejected_overflow) == (20, 5, 15)
    assert snap.in_flight == 5 and snap.completed == 0 and snap.peak_in_flight == 5
    for ticket in tickets:
        ticket.release()
    snap = intake.snapshot()
    assert snap.in_flight == 0 and snap.completed == 5
    assert snap.submitted == snap.examined + snap.rejected_overflow


def test_naive_timeout_default_passes_unexamined_shipped_does_not() -> None:
    """Negative control: the failure shape #106 exists to kill.

    A wait-then-proceed-on-timeout admission passes every flooded
    request unexamined once its wait expires. The shipped try_admit
    has no wait, so the same flood yields explicit rejections only.
    """
    capacity = 5
    naive_passed_unexamined = 0
    naive_in_flight = 0
    for _ in range(20):
        if naive_in_flight < capacity:
            naive_in_flight += 1
        else:
            # waited, timed out, proceeded anyway: unexamined passage
            naive_passed_unexamined += 1
    assert naive_passed_unexamined == 15

    intake = BoundedIntake(BackpressurePolicy(max_in_flight=capacity))
    held = [intake.try_admit() for _ in range(20)]
    examined = [a for a in held if isinstance(a, AdmissionTicket)]
    rejected = [a for a in held if isinstance(a, OverflowRejection)]
    assert len(examined) == 5 and len(rejected) == 15
    # No third lane exists in the outcome vocabulary.
    assert {o.value for o in AdmissionOutcome} == {"examined", "rejected_overflow"}
    for ticket in examined:
        ticket.release()


def test_reconciliation_under_interleaved_submit_drain() -> None:
    rng = random.Random(106)
    intake = BoundedIntake(BackpressurePolicy(max_in_flight=3))
    held: list[AdmissionTicket] = []
    for _ in range(500):
        if held and rng.random() < 0.45:
            held.pop(rng.randrange(len(held))).release()
        else:
            admission = intake.try_admit()
            if isinstance(admission, AdmissionTicket):
                held.append(admission)
        snap = intake.snapshot()
        assert snap.submitted == snap.examined + snap.rejected_overflow
        assert snap.examined == snap.completed + snap.in_flight
        assert snap.in_flight == len(held) <= 3
    for ticket in held:
        ticket.release()
    snap = intake.snapshot()
    assert snap.in_flight == 0
    assert snap.examined == snap.completed
    assert snap.rejected_overflow > 0, "interleaving never saturated: test is vacuous"


def test_double_release_is_loud_and_does_not_inflate_capacity() -> None:
    intake = BoundedIntake(BackpressurePolicy(max_in_flight=1))
    admission = intake.try_admit()
    assert isinstance(admission, AdmissionTicket)
    admission.release()
    with pytest.raises(RuntimeError, match="released twice"):
        admission.release()
    # Capacity is still exactly 1 after the double-release attempt.
    first = intake.try_admit()
    second = intake.try_admit()
    assert isinstance(first, AdmissionTicket)
    assert isinstance(second, OverflowRejection)
    first.release()


def test_policy_refuses_unbounded_and_malformed_capacities() -> None:
    for bad in (0, -1):
        with pytest.raises(ValueError, match=">= 1"):
            BackpressurePolicy(max_in_flight=bad)
    for bad_type in (True, 1.5, "5", None):
        with pytest.raises(TypeError, match="must be an int"):
            BackpressurePolicy(max_in_flight=bad_type)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        BackpressurePolicy.from_mapping({"max_in_flight": "5"})
    with pytest.raises(ValueError, match=">= 1"):
        BackpressurePolicy.from_mapping({"max_in_flight": 0})
    # Omission takes the shipped bound, never unbounded.
    assert BackpressurePolicy.from_mapping({}).max_in_flight >= 1
    policy = GatewayPolicy.from_mapping({})
    assert policy.backpressure.max_in_flight >= 1
    policy = GatewayPolicy.from_mapping({"backpressure": {"max_in_flight": 2}})
    assert policy.backpressure.max_in_flight == 2
    with pytest.raises(TypeError, match="must be an object"):
        GatewayPolicy.from_mapping({"backpressure": 5})


# --- gateway wiring ----------------------------------------------------------


def test_gateway_overflow_never_reaches_transport_and_is_audited() -> None:
    transport = BlockingTransport()
    gateway = _gateway(transport, capacity=2)
    results: list[dict] = []
    errors: list[BaseException] = []

    def call() -> None:
        try:
            results.append(gateway.call_tool("search", {"q": "x"}, TrustLevel.LOW))
        except BaseException as e:  # noqa: BLE001 - collected for assertion
            errors.append(e)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for _ in range(2):
        assert transport.entered.acquire(timeout=10), "admitted call never entered"

    # Third submission at capacity: refused at submit time, typed.
    with pytest.raises(IntakeOverflowError) as caught:
        gateway.call_tool("search", {"q": "secret-value"}, TrustLevel.LOW)
    error = caught.value
    assert error.depth == 2 and error.capacity == 2
    assert error.problem.code == "REJECTED_OVERFLOW"
    assert error.problem.status == 503
    assert "secret-value" not in str(error)
    assert transport.calls == ["search", "search"], "overflow reached the transport"

    snap = gateway.admission_snapshot()
    assert (snap.submitted, snap.examined, snap.rejected_overflow, snap.in_flight) == (
        3,
        2,
        1,
        2,
    )
    overflow_events = [e for e in gateway.audit_log.events() if e.kind is AuditKind.BACKPRESSURE]
    assert len(overflow_events) == 1
    event = overflow_events[0]
    assert event.backpressure_outcome == "rejected_overflow"
    assert event.backpressure_depth == 2 and event.backpressure_capacity == 2
    assert "secret-value" not in str(gateway.audit_log.to_json())

    transport.release.set()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == [] and len(results) == 2
    snap = gateway.admission_snapshot()
    assert snap.in_flight == 0 and snap.completed == 2
    assert snap.submitted == snap.examined + snap.rejected_overflow


def test_gateway_slot_released_on_denial_and_on_transport_failure() -> None:
    class FailingTransport:
        def __init__(self) -> None:
            self.calls = 0

        def call_tool(self, tool_name: str, arguments: dict) -> dict:
            self.calls += 1
            raise RuntimeError("server down")

        def last_exchange(self) -> tuple[None, None]:
            return None, None

    transport = FailingTransport()
    gateway = Gateway(
        transport,
        GatewayPolicy(
            tools={"read_record": TrustLevel.HIGH},
            default_trust=TrustLevel.LOW,
            backpressure=BackpressurePolicy(max_in_flight=1),
        ),
    )
    # Denial path releases the slot: the next call is admitted, not overflow.
    for _ in range(3):
        with pytest.raises(Exception, match="trust denied"):
            gateway.call_tool("read_record", {}, TrustLevel.LOW)
    # Transport failure releases the slot too.
    for _ in range(3):
        with pytest.raises(RuntimeError, match="server down"):
            gateway.call_tool("anything", {}, TrustLevel.LOW)
    snap = gateway.admission_snapshot()
    assert snap.rejected_overflow == 0
    assert snap.in_flight == 0 and snap.completed == snap.examined == 6


def test_nested_call_at_capacity_refuses_instead_of_deadlocking() -> None:
    holder: dict[str, Gateway] = {}

    class ReentrantTransport:
        def call_tool(self, tool_name: str, arguments: dict) -> dict:
            # Nested call on the same gateway while the outer call
            # holds the only slot: typed refusal, never a wait.
            with pytest.raises(IntakeOverflowError):
                holder["gateway"].call_tool("search", {}, TrustLevel.LOW)
            return {"content": [{"type": "text", "text": "ok"}]}

        def last_exchange(self) -> tuple[None, None]:
            return None, None

    gateway = Gateway(
        ReentrantTransport(),
        GatewayPolicy(
            tools={"search": TrustLevel.LOW},
            default_trust=TrustLevel.LOW,
            backpressure=BackpressurePolicy(max_in_flight=1),
        ),
    )
    holder["gateway"] = gateway
    result = gateway.call_tool("search", {}, TrustLevel.LOW)
    assert result["content"][0]["text"] == "ok"
    snap = gateway.admission_snapshot()
    assert (snap.submitted, snap.examined, snap.rejected_overflow) == (2, 1, 1)


def test_wrong_type_caller_is_programming_error_not_a_submission() -> None:
    transport = BlockingTransport()
    gateway = _gateway(transport, capacity=1)
    with pytest.raises(TypeError, match="caller_trust must be a TrustLevel"):
        gateway.call_tool("search", {}, "low")  # type: ignore[arg-type]
    snap = gateway.admission_snapshot()
    assert snap.submitted == 0 and snap.in_flight == 0


def test_forged_ticket_cannot_inflate_capacity() -> None:
    intake = BoundedIntake(BackpressurePolicy(max_in_flight=1))
    held = intake.try_admit()
    assert isinstance(held, AdmissionTicket)
    # Public construction without the mint token is refused.
    with pytest.raises(TypeError, match="minted by"):
        AdmissionTicket(intake, object())
    # Capacity is still exactly 1.
    assert isinstance(intake.try_admit(), OverflowRejection)
    held.release()
    snap = intake.snapshot()
    assert snap.in_flight == 0 and snap.completed == 1


def test_misspelled_capacity_key_fails_closed() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        BackpressurePolicy.from_mapping({"max_inflight": 5})
    with pytest.raises(ValueError, match="unknown keys"):
        GatewayPolicy.from_mapping({"backpressure": {"capacity": 5}})


def test_overflow_error_rejection_attribute_is_not_a_content_denial() -> None:
    intake = BoundedIntake(BackpressurePolicy(max_in_flight=1))
    held = intake.try_admit()
    assert isinstance(held, AdmissionTicket)
    refusal = intake.try_admit()
    assert isinstance(refusal, OverflowRejection)
    error = IntakeOverflowError(refusal)
    # ProblemError.rejection is the rat #92 content-denial refusal;
    # overflow is 503, so it stays None. The typed refusal lives on
    # overflow_rejection.
    assert error.rejection is None
    assert error.overflow_rejection is refusal
    assert refusal.rejected_total == 1
    held.release()


def test_concurrent_flood_audit_aggregation_and_seq_integrity() -> None:
    transport = BlockingTransport()
    gateway = _gateway(transport, capacity=4)
    admitted: list[threading.Thread] = []

    def call() -> None:
        gateway.call_tool("search", {"q": "x"}, TrustLevel.LOW)

    for _ in range(4):
        thread = threading.Thread(target=call)
        thread.start()
        admitted.append(thread)
    for _ in range(4):
        assert transport.entered.acquire(timeout=10)

    # 250 cheap refusals from many threads: exact accounting, but
    # retained BACKPRESSURE audit events stay aggregated (first +
    # every hundredth), so the flood cannot grow guard memory.
    def flood() -> None:
        for _ in range(25):
            with pytest.raises(IntakeOverflowError):
                gateway.call_tool("search", {"q": "x"}, TrustLevel.LOW)

    flooders = [threading.Thread(target=flood) for _ in range(10)]
    for thread in flooders:
        thread.start()
    for thread in flooders:
        thread.join(timeout=30)
    snap = gateway.admission_snapshot()
    assert (snap.submitted, snap.examined, snap.rejected_overflow) == (254, 4, 250)
    overflow_events = [e for e in gateway.audit_log.events() if e.kind is AuditKind.BACKPRESSURE]
    assert [e.backpressure_rejected_total for e in overflow_events] == [1, 100, 200]
    seqs = [e.seq for e in gateway.audit_log.events()]
    assert len(seqs) == len(set(seqs)), "duplicate audit seq under concurrency"
    assert seqs == sorted(seqs)

    transport.release.set()
    for thread in admitted:
        thread.join(timeout=10)
    snap = gateway.admission_snapshot()
    assert snap.in_flight == 0 and snap.completed == 4


def test_second_saturation_episode_logs_immediately_with_rate() -> None:
    transport = BlockingTransport()
    gateway = _gateway(transport, capacity=1)
    admitted = threading.Thread(target=lambda: gateway.call_tool("search", {}, TrustLevel.LOW))
    admitted.start()
    assert transport.entered.acquire(timeout=10)
    # Episode 1: 150 refusals. Aggregated events at episode counts 1, 100.
    for _ in range(150):
        with pytest.raises(IntakeOverflowError):
            gateway.call_tool("search", {}, TrustLevel.LOW)
    transport.release.set()
    admitted.join(timeout=10)
    assert not admitted.is_alive()
    # Episode 2 after the slot freed: first refusal logs at once,
    # even though the cumulative total is past 100.
    transport.release.clear()
    admitted2 = threading.Thread(target=lambda: gateway.call_tool("search", {}, TrustLevel.LOW))
    admitted2.start()
    assert transport.entered.acquire(timeout=10)
    for _ in range(3):
        with pytest.raises(IntakeOverflowError) as caught:
            gateway.call_tool("search", {}, TrustLevel.LOW)
    assert caught.value.overflow_rejection.episode_rejected == 3
    assert caught.value.overflow_rejection.rejected_total == 153
    events = [e for e in gateway.audit_log.events() if e.kind is AuditKind.BACKPRESSURE]
    assert [e.backpressure_episode_rejected for e in events] == [1, 100, 1]
    assert [e.backpressure_rejected_total for e in events] == [1, 100, 151]
    assert all(e.backpressure_rate_per_s is not None for e in events)
    assert all(e.backpressure_rate_per_s >= 0 for e in events)  # type: ignore[operator]
    transport.release.set()
    admitted2.join(timeout=10)
    assert not admitted2.is_alive()


def test_episode_rate_uses_interval_not_clamp() -> None:
    now = [1000.0]
    intake = BoundedIntake(BackpressurePolicy(max_in_flight=1), clock=lambda: now[0])
    held = intake.try_admit()
    assert isinstance(held, AdmissionTicket)
    first = intake.try_admit()
    assert isinstance(first, OverflowRejection)
    assert first.first_in_episode and first.episode_rate_per_s == 0.0
    now[0] += 2.0
    second = intake.try_admit()
    assert isinstance(second, OverflowRejection)
    # One interval refusal over 2 seconds.
    assert second.episode_rate_per_s == 0.5
    now[0] += 2.0
    third = intake.try_admit()
    assert isinstance(third, OverflowRejection)
    assert third.episode_rate_per_s == 0.5
    held.release()
