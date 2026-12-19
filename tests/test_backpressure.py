"""Bounded intake backpressure (rat #106).

Adversarial core: flood a capacity-5 queue with 20 requests and no
draining -- exactly 5 queued, 15 explicitly rejected, 0 passed
unexamined. The naive timeout-default counter-model under the same
flood passes requests unexamined, which is the failure shape the
bounded queue removes by construction (there is no wait path).

Property core: the reconciliation invariant
(submitted = examined + rejected_overflow + queued, terminally
submitted = examined + rejected_overflow) holds under interleaved
submit/drain/admit/complete sequences, checked against an independent
model of the same sequence.
"""

from __future__ import annotations

import random
import threading

import pytest

from mcp_guard.backpressure import (
    AdmissionOutcome,
    BackpressurePolicy,
    BoundedIntakeQueue,
    Examined,
    GuardTimeoutError,
    IntakeAccounting,
    OverflowRejection,
    Queued,
    overflow_response,
)
from mcp_guard.gateway import AuditKind, Gateway, GatewayPolicy, TrustLevel
from mcp_guard.problem import parse_problem


def _queue(capacity: int) -> BoundedIntakeQueue[int]:
    return BoundedIntakeQueue(BackpressurePolicy(capacity=capacity))


# --- the adversarial flood (issue acceptance, verbatim shape) ----------------


def test_flood_capacity_5_no_draining_exactly_5_queued_15_rejected() -> None:
    queue = _queue(5)
    outcomes = [queue.submit(i) for i in range(20)]
    queued = [o for o in outcomes if isinstance(o, Queued)]
    rejected = [o for o in outcomes if isinstance(o, OverflowRejection)]
    assert len(queued) == 5
    assert len(rejected) == 15
    assert [q.item for q in queued] == [0, 1, 2, 3, 4]
    # Zero passed unexamined: nothing examined, accounting reconciles.
    accounting = queue.accounting()
    assert accounting.submitted == 20
    assert accounting.examined == 0
    assert accounting.rejected_overflow == 15
    assert accounting.queued == 5
    # Every rejection is explicit, typed, and carries depth + capacity.
    for rejection in rejected:
        assert rejection.outcome is AdmissionOutcome.REJECTED_OVERFLOW
        assert rejection.queue_depth == 5
        assert rejection.capacity == 5
    # Saturation is logged: one event per refusal, rate derivable.
    events = queue.saturation_events()
    assert len(events) == 15
    assert events[-1].rejected_total == 15
    assert events[-1].submitted_total == 20
    assert events[-1].rejection_rate == pytest.approx(15 / 20)


def test_naive_timeout_default_model_passes_unexamined_under_same_flood() -> None:
    """Counter-model: unbounded wait + timeout-default-allow.

    This is the failure shape from the issue, modeled in the test so
    the contrast is executable, not prose: requests that wait past
    the caller timeout proceed without examination.
    """

    class NaiveTimeoutDefaultGuard:
        def __init__(self, capacity: int) -> None:
            self.capacity = capacity
            self.waiting: list[int] = []
            self.passed_unexamined: list[int] = []

        def submit(self, item: int) -> str:
            if len(self.waiting) < self.capacity:
                self.waiting.append(item)
                return "queued"
            # Caller waits, times out, and the timeout handler lets
            # the request through unexamined.
            self.passed_unexamined.append(item)
            return "passed_unexamined"

    naive = NaiveTimeoutDefaultGuard(capacity=5)
    results = [naive.submit(i) for i in range(20)]
    assert results.count("queued") == 5
    assert len(naive.passed_unexamined) == 15

    bounded = _queue(5)
    bounded_outcomes = [bounded.submit(i) for i in range(20)]
    assert not any(isinstance(o, Examined) for o in bounded_outcomes), (
        "bounded queue must never pass a request unexamined"
    )
    assert bounded.accounting().examined == 0


def test_drain_after_flood_terminal_reconciliation() -> None:
    queue = _queue(5)
    for i in range(20):
        queue.submit(i)
    examined: list[int] = []
    while True:
        drained = queue.drain_one(lambda item: examined.append(item) or item * 10)
        if drained is None:
            break
        assert drained.outcome is AdmissionOutcome.EXAMINED
    assert examined == [0, 1, 2, 3, 4]
    accounting = queue.accounting()
    assert accounting.terminal
    assert accounting.submitted == accounting.examined + accounting.rejected_overflow
    assert (accounting.submitted, accounting.examined, accounting.rejected_overflow) == (20, 5, 15)


# --- reconciliation property over interleaved sequences ----------------------


@pytest.mark.parametrize("seed", range(25))
def test_reconciliation_invariant_under_interleaved_sequences(seed: int) -> None:
    rng = random.Random(seed)
    capacity = rng.randint(1, 6)
    queue = _queue(capacity)
    # Independent model: plain counters, no shared code with the queue.
    model = {"submitted": 0, "examined": 0, "rejected": 0, "depth": 0}
    open_tickets = []
    next_item = 0
    for _ in range(200):
        action = rng.choice(["submit", "drain", "admit", "complete"])
        if action == "submit":
            outcome = queue.submit(next_item)
            next_item += 1
            model["submitted"] += 1
            if isinstance(outcome, Queued):
                model["depth"] += 1
                assert model["depth"] <= capacity
            else:
                assert isinstance(outcome, OverflowRejection)
                model["rejected"] += 1
                assert model["depth"] == capacity
        elif action == "drain":
            drained = queue.drain_one(lambda item: item)
            if drained is not None:
                model["depth"] -= 1
                model["examined"] += 1
        elif action == "admit":
            admission = queue.admit()
            model["submitted"] += 1
            if isinstance(admission, OverflowRejection):
                model["rejected"] += 1
                assert model["depth"] == capacity
            else:
                model["depth"] += 1
                open_tickets.append(admission)
        elif open_tickets:
            queue.complete(open_tickets.pop())
            model["depth"] -= 1
            model["examined"] += 1
        accounting = queue.accounting()
        assert accounting.submitted == model["submitted"]
        assert accounting.examined == model["examined"]
        assert accounting.rejected_overflow == model["rejected"]
        assert accounting.queued == model["depth"]
        assert accounting.submitted == (
            accounting.examined + accounting.rejected_overflow + accounting.queued
        )
    # Drain and complete everything: terminal reconciliation must hold.
    while queue.drain_one(lambda item: item) is not None:
        pass
    for ticket in open_tickets:
        queue.complete(ticket)
    final = queue.accounting()
    assert final.terminal
    assert final.submitted == final.examined + final.rejected_overflow


def test_concurrent_flood_admits_exactly_capacity() -> None:
    queue = _queue(10)
    barrier = threading.Barrier(50)
    outcomes: list[object] = []
    lock = threading.Lock()

    def submit_one(item: int) -> None:
        barrier.wait()
        outcome = queue.submit(item)
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=submit_one, args=(i,)) for i in range(50)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(isinstance(o, Queued) for o in outcomes) == 10
    assert sum(isinstance(o, OverflowRejection) for o in outcomes) == 40
    assert queue.accounting().submitted == 50


# --- policy and type boundaries ----------------------------------------------


@pytest.mark.parametrize("bad", [0, -1])
def test_capacity_must_be_positive(bad: int) -> None:
    with pytest.raises(ValueError, match="capacity"):
        BackpressurePolicy(capacity=bad)


@pytest.mark.parametrize("bad", [True, "5", 2.5, None])
def test_capacity_must_be_an_integer(bad: object) -> None:
    with pytest.raises(TypeError, match="capacity"):
        BackpressurePolicy(capacity=bad)  # type: ignore[arg-type]


def test_policy_from_mapping_fail_closed() -> None:
    assert BackpressurePolicy.from_mapping({}).capacity == 32
    assert BackpressurePolicy.from_mapping({"capacity": 5}).capacity == 5
    with pytest.raises(TypeError):
        BackpressurePolicy.from_mapping({"capacity": "5"})
    with pytest.raises(ValueError):
        BackpressurePolicy.from_mapping({"capacity": 0})
    with pytest.raises(TypeError):
        BackpressurePolicy.from_mapping([])  # type: ignore[arg-type]


def test_outcome_enum_is_closed_and_exhaustive() -> None:
    assert {member.value for member in AdmissionOutcome} == {"examined", "rejected_overflow"}
    # Exhaustive match over the terminal outcomes, per repo standards:
    # a third member would fail this test until handled deliberately.
    for outcome in AdmissionOutcome:
        match outcome:
            case AdmissionOutcome.EXAMINED:
                label = "examined-with-verdict"
            case AdmissionOutcome.REJECTED_OVERFLOW:
                label = "rejected-overflow"
        assert label


def test_accounting_that_does_not_reconcile_cannot_be_constructed() -> None:
    with pytest.raises(ValueError, match="reconcile"):
        IntakeAccounting(submitted=10, examined=3, rejected_overflow=3, queued=3)
    with pytest.raises(ValueError):
        IntakeAccounting(submitted=-1, examined=0, rejected_overflow=0, queued=0)


def test_overflow_rejection_below_capacity_is_unrepresentable() -> None:
    with pytest.raises(ValueError, match="depth"):
        OverflowRejection(queue_depth=2, capacity=5, submitted_total=3, rejected_total=1)


def test_overflow_response_is_structured_503_not_a_verdict() -> None:
    queue = _queue(1)
    queue.submit(1)
    rejection = queue.submit(2)
    assert isinstance(rejection, OverflowRejection)
    response = overflow_response(rejection)
    marker = response["mcp_guard_backpressure"]
    assert isinstance(marker, dict)
    assert marker["status"] == "rejected_overflow"
    assert marker["queue_depth"] == 1
    assert marker["capacity"] == 1
    problem = parse_problem(response["problem"])  # type: ignore[arg-type]
    assert problem.code == "REJECTED_OVERFLOW"
    assert problem.status == 503


def test_examiner_exception_still_reconciles_and_propagates() -> None:
    queue = _queue(2)
    queue.submit(1)

    def explode(item: int) -> int:
        raise RuntimeError("examiner failed")

    with pytest.raises(RuntimeError, match="examiner failed"):
        queue.drain_one(explode)
    accounting = queue.accounting()
    assert accounting.terminal
    assert accounting.submitted == accounting.examined + accounting.rejected_overflow


def test_ticket_double_complete_and_foreign_ticket_raise() -> None:
    queue = _queue(2)
    other = _queue(2)
    ticket = queue.admit()
    assert not isinstance(ticket, OverflowRejection)
    with pytest.raises(ValueError, match="foreign or already completed"):
        other.complete(ticket)
    queue.complete(ticket)
    with pytest.raises(ValueError, match="foreign or already completed"):
        queue.complete(ticket)
    assert queue.accounting().terminal


# --- gateway live consumer ----------------------------------------------------


class _RecordingTransport:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def call_tool(self, tool_name: str, arguments: dict) -> dict:
        self.calls.append(tool_name)
        return {"content": [{"type": "text", "text": "ok"}]}

    def last_exchange(self) -> tuple[None, None]:
        return None, None


def _gateway(transport: _RecordingTransport, capacity: int) -> Gateway:
    policy = GatewayPolicy(
        tools={"search": TrustLevel.LOW},
        backpressure=BackpressurePolicy(capacity=capacity),
    )
    return Gateway(transport, policy)  # type: ignore[arg-type]


def test_gateway_saturation_rejects_immediately_without_send() -> None:
    transport = _RecordingTransport()
    gateway = _gateway(transport, capacity=1)
    # Occupy the single in-flight slot, as a concurrent call would.
    held = gateway.intake_queue.admit()
    assert not isinstance(held, OverflowRejection)
    result = gateway.call_tool("search", {"q": "x"}, caller_trust=TrustLevel.LOW)
    marker = result["mcp_guard_backpressure"]
    assert isinstance(marker, dict)
    assert marker["status"] == "rejected_overflow"
    assert marker["capacity"] == 1
    assert transport.calls == [], "overflow request must never reach the transport"
    saturation = [e for e in gateway.audit_log.events() if e.kind is AuditKind.INTAKE_SATURATION]
    assert len(saturation) == 1
    assert saturation[0].saturation_depth == 1
    assert saturation[0].saturation_capacity == 1
    assert saturation[0].saturation_rejected_total == 1
    gateway.intake_queue.complete(held)
    # Slot released: the next call is examined normally.
    ok = gateway.call_tool("search", {"q": "x"}, caller_trust=TrustLevel.LOW)
    assert "mcp_guard_backpressure" not in ok
    assert transport.calls == ["search"]
    accounting = gateway.intake_queue.accounting()
    assert accounting.terminal
    assert accounting.submitted == accounting.examined + accounting.rejected_overflow


def test_gateway_slot_released_on_examination_exception() -> None:
    class ExplodingTransport(_RecordingTransport):
        def call_tool(self, tool_name: str, arguments: dict) -> dict:
            raise RuntimeError("server died")

    gateway = _gateway(ExplodingTransport(), capacity=1)
    with pytest.raises(RuntimeError, match="server died"):
        gateway.call_tool("search", {}, caller_trust=TrustLevel.LOW)
    assert gateway.intake_queue.depth() == 0
    assert gateway.intake_queue.accounting().terminal


def test_gateway_reentrant_call_consumes_second_slot() -> None:
    transport = _RecordingTransport()
    gateway = _gateway(transport, capacity=1)

    class ReentrantTransport(_RecordingTransport):
        def call_tool(self, tool_name: str, arguments: dict) -> dict:
            inner = gateway.call_tool("search", {}, caller_trust=TrustLevel.LOW)
            assert "mcp_guard_backpressure" in inner
            return {"content": [{"type": "text", "text": "ok"}]}

    gateway._transport = ReentrantTransport()  # type: ignore[attr-defined]
    result = gateway.call_tool("search", {}, caller_trust=TrustLevel.LOW)
    assert "mcp_guard_backpressure" not in result
    accounting = gateway.intake_queue.accounting()
    assert (accounting.submitted, accounting.examined, accounting.rejected_overflow) == (2, 1, 1)


def test_gateway_transport_timeout_is_block_with_signal_never_passage() -> None:
    class TimingOutTransport(_RecordingTransport):
        def call_tool(self, tool_name: str, arguments: dict) -> dict:
            raise TimeoutError("no response within timeout")

    gateway = _gateway(TimingOutTransport(), capacity=2)
    with pytest.raises(GuardTimeoutError) as excinfo:
        gateway.call_tool("search", {}, caller_trust=TrustLevel.LOW)
    assert excinfo.value.problem.code == "GUARD_TIMEOUT"
    assert excinfo.value.problem.status == 503
    # The slot was released and the request terminated under the guard.
    assert gateway.intake_queue.accounting().terminal


def test_gateway_policy_file_backpressure_section() -> None:
    policy = GatewayPolicy.from_mapping({"backpressure": {"capacity": 7}})
    assert policy.backpressure.capacity == 7
    assert GatewayPolicy.from_mapping({}).backpressure.capacity == 32
    with pytest.raises(ValueError):
        GatewayPolicy.from_mapping({"backpressure": {"capacity": 0}})
    with pytest.raises(TypeError):
        GatewayPolicy.from_mapping({"backpressure": {"capacity": "7"}})
    with pytest.raises(TypeError):
        GatewayPolicy.from_mapping({"backpressure": 7})


# --- fix-forward: drain in-flight, bounded log, CLI intake -------------------


def test_drain_examination_stays_in_flight_in_accounting() -> None:
    queue = _queue(1)
    queue.submit(1)
    snapshots = []

    def examine(item: int) -> int:
        snapshots.append(queue.accounting())
        # The slot of the request being examined cannot be reused.
        assert isinstance(queue.submit(2), OverflowRejection)
        return item

    drained = queue.drain_one(examine)
    assert drained is not None and drained.result == 1
    mid = snapshots[0]
    assert not mid.terminal
    assert (mid.submitted, mid.examined, mid.queued) == (1, 0, 1)
    final = queue.accounting()
    assert final.terminal
    assert (final.submitted, final.examined, final.rejected_overflow) == (2, 1, 1)


def test_saturation_event_log_is_bounded_ring() -> None:
    queue = _queue(1)
    queue.submit(0)
    for i in range(500):
        assert isinstance(queue.submit(i), OverflowRejection)
    events = queue.saturation_events()
    assert len(events) == 128
    assert events[-1].rejected_total == 500
    assert events[-1].seq == 500
    assert queue.accounting().rejected_overflow == 500


def test_overflow_response_carries_retry_guidance() -> None:
    queue = _queue(1)
    queue.submit(1)
    rejection = queue.submit(2)
    assert isinstance(rejection, OverflowRejection)
    response = overflow_response(rejection)
    marker = response["mcp_guard_backpressure"]
    assert isinstance(marker, dict)
    assert marker["retry_after_seconds"] == 1
    problem = parse_problem(response["problem"])  # type: ignore[arg-type]
    assert "retry" in problem.detail


def test_cli_bounded_line_intake_flood_rejects_explicitly(capsys) -> None:  # type: ignore[no-untyped-def]
    import threading

    from mcp_guard.cli import _BoundedLineIntake

    release = threading.Event()
    handled: list[str] = []

    def slow_handle(line: str) -> None:
        handled.append(line)
        release.wait(timeout=10)

    intake = _BoundedLineIntake(
        [f"line-{i}" for i in range(20)],
        BackpressurePolicy(capacity=5),
        threading.Lock(),
    )
    runner = threading.Thread(target=lambda: intake.run(slow_handle), daemon=True)
    runner.start()
    # Wait until the producer has submitted all 20 lines: 5 admitted
    # (1 in flight + 4 queued), 15 explicitly rejected.
    deadline = threading.Event()
    for _ in range(200):
        if intake.queue.accounting().submitted == 20:
            break
        deadline.wait(0.01)
    accounting = intake.queue.accounting()
    assert accounting.submitted == 20
    assert accounting.rejected_overflow == 15
    assert accounting.queued == 5
    release.set()
    runner.join(timeout=10)
    assert not runner.is_alive()
    assert handled == [f"line-{i}" for i in range(5)]
    final = intake.accounting_dict()
    assert final["submitted"] == 20
    assert final["examined"] == 5
    assert final["rejected_overflow"] == 15
    assert final["queued"] == 0
    out_lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(out_lines) == 15
    assert all('"rejected_overflow": true' in line for line in out_lines)
