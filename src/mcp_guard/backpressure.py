"""Bounded intake backpressure: saturation rejects, never passes (rat #106).

Source: Distributed AI ch.9 "Production LLM Serving Stack", section
"Reliability and fault tolerance / Backpressure" -- ADAPTATION.
Established: a bounded request queue rejects new requests immediately
when full (503) instead of letting them wait and time out. Adaptation:
the fail-closed port to a guard. A guard is a fail-closed component:
traffic it does not examine must not pass. An unbounded intake queue
inverts that under load -- requests wait, the caller times out, and
timeout handling in too many stacks lets the request proceed
unexamined. Saturation thereby converts the guard into a fail-open
component precisely when traffic is most adversarial: a flood is an
attack shape, not just an ops event.

Contract, fail-closed at every boundary:

- Bounded intake: :class:`BoundedIntakeQueue` has a declared capacity
  (:class:`BackpressurePolicy`). Admission beyond capacity is refused
  at submit time, not after a wait. There is no blocking submit and
  no unbounded mode: capacity is a positive integer on every
  construction path, so "no bound" is unrepresentable.
- Explicit overflow signal: a saturation refusal is a first-class
  typed outcome, :class:`OverflowRejection` carrying
  ``AdmissionOutcome.REJECTED_OVERFLOW`` with the queue depth and
  capacity. It is not a verdict, not an allow, and carries no
  implication about the request's content -- the content was never
  examined, and the type says so. It cannot be produced by, or
  confused with, the content-verdict path: the only producer is the
  admission check, and the outcome enum is closed (exhaustive match).
- Zero unexamined passage: every submitted request terminates in
  exactly one of {examined-with-verdict, rejected-overflow}.
  Accounting is reconcilable at all times
  (``submitted = examined + rejected_overflow + queued``) and, once
  the queue drains, terminally (``submitted = examined +
  rejected_overflow``). :class:`IntakeAccounting` asserts both forms.
- Timeout discipline: no code path translates a guard timeout into
  passage. :class:`GuardTimeoutError` is the block-with-signal form:
  a typed problem (503, ``GUARD_TIMEOUT``) the integration must
  surface as a block, never as a result. The gateway wraps a
  transport ``TimeoutError`` into it; the CLI prints it as a denied
  line with its problem object.
- Saturation is a logged security event: every overflow refusal
  appends a :class:`SaturationEvent` (depth, capacity, submitted and
  rejected totals, so the rejection rate is derivable) to the queue's
  event log, and the gateway records an ``intake_saturation`` audit
  event. A flood that forces overflow rejections is visible as an
  attack pattern, not absorbed as latency.

Live consumers: the gateway CLI reads stdin lines through a
``BoundedIntakeQueue`` producer (submit/drain_one, capacity from the
same policy), so a flooded CLI session refuses lines explicitly
instead of queueing them unbounded in the pipe, and the
``gateway_closed`` line carries the intake accounting.
``Gateway.call_tool`` admits every call through a
``BoundedIntakeQueue`` slot before any examination (before intake
normalization, identity, trust, and rule-of-two checks). The slot is
held for the whole examination and released on every exit path,
including exceptions, so depth is the in-flight count. A call beyond
capacity returns the structured overflow rejection immediately and
the transport is never called. The synchronous gateway has no worker
pool, so its queue is the in-flight set; embedders that do queue work
use ``submit`` / ``drain_one`` directly, under the same capacity and
the same accounting (queued plus in-flight share one bound).

Deliberate boundaries (not hidden):

- Admission is per gateway instance, in memory, like the idempotency
  store: a restart, a new task, or a second server starts empty. The
  bound is on one guard instance's intake, not a cluster-wide rate
  limit; a deployment needing a global bound puts a bounded queue in
  front of the fleet, which is exactly the serving-stack shape this
  ports.
- A nested (reentrant) ``call_tool`` on the same gateway consumes a
  second slot: it is a second submitted request, and accounting it as
  one is what keeps the reconciliation honest. Capacity 1 therefore
  refuses reentrant calls explicitly instead of deadlocking or
  passing them unexamined.
- "Examined" counts a request whose examination terminated,
  including one whose examination raises: the request terminated
  under the guard, it did not pass unexamined, and the exception is
  the signal. While examination runs the request stays in flight in
  the accounting, so no snapshot reads terminal mid-examination.
  The verdict itself belongs to the examination path, not to
  admission.
- The saturation event log is a bounded ring (most recent 128
  refusals): the flood this component exists for cannot grow
  process memory through its own rejection log. Full totals live
  in the accounting. The gateway audit log remains append-only by
  design (every call records events there); operators shipping it
  to a SIEM bound retention there, as with every other event kind.
- The default capacity (32) is this unit's calibration, not a paper
  number: large enough that sequential and modestly concurrent
  callers never see it, small enough that a flood is refused at
  submit time instead of absorbed. Operators declare their own bound
  in the policy file (``backpressure.capacity``).

Evidence levels: bounded-queue backpressure with immediate 503
rejection is established serving practice; the fail-closed port, the
outcome typing, and the capacity default are adaptation.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Generic, TypeVar

from .problem import ProblemError, make_problem
from .transport import JsonDict

__all__ = [
    "AdmissionOutcome",
    "AdmissionTicket",
    "BackpressurePolicy",
    "BoundedIntakeQueue",
    "Examined",
    "GuardTimeoutError",
    "IntakeAccounting",
    "OverflowRejection",
    "Queued",
    "SaturationEvent",
    "overflow_response",
]

_DEFAULT_CAPACITY = 32
# Retry guidance carried on every overflow rejection (adaptation
# calibration): the request was not sent, so a retry after this delay
# cannot double-execute it. One second is a floor signal, not a
# promise that capacity will have drained by then.
_RETRY_AFTER_SECONDS = 1
# Retained saturation events: a bounded ring, never one retained
# object per rejected flood packet. Totals in the accounting and in
# each retained event keep the full rate derivable after eviction.
_MAX_RETAINED_SATURATION_EVENTS = 128

T = TypeVar("T")
R = TypeVar("R")


class AdmissionOutcome(str, Enum):
    """The closed terminal-outcome set for a submitted request.

    Exactly two members, by design: a request is examined (and the
    examination produces the verdict) or it is rejected for overflow
    (and no verdict exists). There is no third member for "timed out,
    passed anyway" -- that state is unrepresentable, which is the
    point. Consumers match exhaustively over this enum.
    """

    EXAMINED = "examined"
    REJECTED_OVERFLOW = "rejected_overflow"


@dataclass(frozen=True)
class BackpressurePolicy:
    """The declared intake bound; every construction path is bounded.

    ``capacity`` bounds queued plus in-flight requests together.
    Zero, negative, boolean, and non-integer capacities fail closed:
    an unbounded or degenerate queue is a programming error, never a
    silently accepted configuration.
    """

    capacity: int = _DEFAULT_CAPACITY

    def __post_init__(self) -> None:
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int):
            raise TypeError("backpressure policy capacity must be an integer")
        if self.capacity < 1:
            raise ValueError("backpressure policy capacity must be >= 1")

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> BackpressurePolicy:
        """Parse a policy-file ``backpressure`` mapping, fail-closed.

        Wrong shapes raise TypeError, out-of-range bounds ValueError;
        unknown keys are ignored so policy files stay
        forward-compatible (the same rule as every other policy).
        """
        if not isinstance(data, Mapping):
            raise TypeError("backpressure policy must be an object")
        capacity_raw = data.get("capacity", _DEFAULT_CAPACITY)
        if isinstance(capacity_raw, bool) or not isinstance(capacity_raw, int):
            raise TypeError("backpressure policy 'capacity' must be an integer")
        return cls(capacity=capacity_raw)


@dataclass(frozen=True)
class OverflowRejection:
    """A saturation refusal: explicit, immediate, content-free.

    Carries the depth and capacity at refusal time plus the running
    totals, so a caller (and an auditor) can tell a flood from a
    trickle. It names no tool, no arguments, and no verdict: the
    request was not examined, and nothing here implies anything
    about its content.
    """

    queue_depth: int
    capacity: int
    submitted_total: int
    rejected_total: int
    outcome: AdmissionOutcome = field(default=AdmissionOutcome.REJECTED_OVERFLOW, init=False)

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError("overflow rejection capacity must be >= 1")
        if self.queue_depth < self.capacity:
            raise ValueError("overflow rejection depth must be at capacity")
        if self.submitted_total < 1 or self.rejected_total < 1:
            raise ValueError("overflow rejection totals must be >= 1")
        if self.rejected_total > self.submitted_total:
            raise ValueError("overflow rejection rejected_total exceeds submitted_total")


def overflow_response(rejection: OverflowRejection) -> JsonDict:
    """The structured wire form of an overflow rejection.

    Namespaced marker plus the RFC 9457 problem (rat #83) at 503: the
    serving-stack signal to retry later or route elsewhere, with the
    depth and capacity as extension members. A consumer routes on
    ``code`` (``REJECTED_OVERFLOW``), never on free text, and the
    shape cannot be mistaken for a tool result or a content verdict.
    """
    problem = make_problem(
        "REJECTED_OVERFLOW",
        "Guard intake queue is saturated",
        503,
        "the guard intake queue is full; the request was rejected "
        "without examination and was not sent, so retrying later or "
        "routing to another guard instance is safe",
        extensions=(
            ("queue_depth", rejection.queue_depth),
            ("capacity", rejection.capacity),
            ("outcome", rejection.outcome.value),
            ("retry_after_seconds", _RETRY_AFTER_SECONDS),
        ),
    )
    return {
        "mcp_guard_backpressure": {
            "status": "rejected_overflow",
            "outcome": rejection.outcome.value,
            "queue_depth": rejection.queue_depth,
            "capacity": rejection.capacity,
            "submitted_total": rejection.submitted_total,
            "rejected_total": rejection.rejected_total,
            "retry_after_seconds": _RETRY_AFTER_SECONDS,
        },
        "problem": problem.to_dict(),
    }


class GuardTimeoutError(ProblemError):
    """A guard-side timeout, as block-with-signal (rat #106).

    The only sanctioned translation of a timeout on the guard path:
    a typed 503 problem the integration surfaces as a block. There is
    deliberately no constructor path that yields a result, an allow,
    or a verdict -- a timeout means the examination did not finish,
    so nothing may pass on its authority.
    """

    def __init__(self) -> None:
        super().__init__(
            "guard timeout: the examination did not finish; the call is blocked, not passed",
            make_problem(
                "GUARD_TIMEOUT",
                "Guard examination timed out",
                503,
                "the guard did not finish examining the call; "
                "the call is blocked with this signal, never passed "
                "unexamined",
            ),
        )


@dataclass(frozen=True)
class SaturationEvent:
    """One logged saturation refusal: rate and depth, never content.

    ``rejected_total`` over ``submitted_total`` is the rejection rate
    at refusal time; ``queue_depth`` and ``capacity`` pin the bound
    that tripped. ``monotonic_s`` orders events within the process
    without trusting the wall clock.
    """

    seq: int
    queue_depth: int
    capacity: int
    submitted_total: int
    rejected_total: int
    monotonic_s: float

    @property
    def rejection_rate(self) -> float:
        """Rejected share of all submissions at refusal time, in (0, 1]."""
        return self.rejected_total / self.submitted_total


@dataclass(frozen=True)
class IntakeAccounting:
    """Reconcilable admission accounting, asserted at construction.

    ``submitted = examined + rejected_overflow + queued`` holds at
    every instant; when ``queued`` is 0 the terminal form
    ``submitted = examined + rejected_overflow`` holds, which is the
    zero-unexamined-passage invariant in arithmetic form. A snapshot
    that does not reconcile cannot be constructed.
    """

    submitted: int
    examined: int
    rejected_overflow: int
    queued: int

    def __post_init__(self) -> None:
        for name, value in (
            ("submitted", self.submitted),
            ("examined", self.examined),
            ("rejected_overflow", self.rejected_overflow),
            ("queued", self.queued),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"intake accounting {name} must be an integer")
            if value < 0:
                raise ValueError(f"intake accounting {name} must be >= 0")
        if self.submitted != self.examined + self.rejected_overflow + self.queued:
            raise ValueError(
                "intake accounting does not reconcile: submitted must equal "
                "examined + rejected_overflow + queued"
            )

    @property
    def terminal(self) -> bool:
        """True when nothing is queued or in flight: every submitted
        request has terminated as examined or rejected-overflow."""
        return self.queued == 0


@dataclass(frozen=True)
class Queued(Generic[T]):
    """A submitted request admitted to the queue, awaiting examination."""

    item: T
    ticket: int
    queue_depth: int


@dataclass(frozen=True)
class Examined(Generic[R]):
    """A drained request and the verdict its examination produced."""

    result: R
    ticket: int
    outcome: AdmissionOutcome = field(default=AdmissionOutcome.EXAMINED, init=False)


@dataclass(frozen=True)
class AdmissionTicket:
    """An in-flight admission slot; complete it exactly once.

    Minted only by :meth:`BoundedIntakeQueue.admit`. The queue
    identity is part of the ticket: completing a ticket on a foreign
    queue, or completing one twice, raises instead of corrupting the
    accounting the reconciliation invariant rests on.
    """

    ticket: int
    queue_depth: int
    _queue_id: int


class BoundedIntakeQueue(Generic[T]):
    """A bounded intake queue with immediate explicit overflow refusal.

    Two admission shapes share one capacity and one accounting:

    - ``submit`` / ``drain_one`` for embedders that queue work: the
      request waits in FIFO order until an examiner drains it.
    - ``admit`` / ``complete`` for synchronous examination (the
      gateway): the slot is held in flight for the examination's
      duration.

    Depth is queued plus in-flight. Admission is non-blocking by
    construction -- there is no wait path to time out of, which is
    what removes the timeout-decays-into-passage failure shape
    rather than merely documenting against it. All counters move
    under one lock; examination itself runs outside the lock so a
    slow examiner never blocks admission accounting.
    """

    def __init__(self, policy: BackpressurePolicy | None = None) -> None:
        self._policy = policy if policy is not None else BackpressurePolicy()
        self._lock = threading.Lock()
        self._queue: deque[tuple[int, T]] = deque()
        self._in_flight: set[int] = set()
        self._submitted = 0
        self._examined = 0
        self._rejected = 0
        self._next_ticket = 0
        self._saturation_events: deque[SaturationEvent] = deque(
            maxlen=_MAX_RETAINED_SATURATION_EVENTS
        )

    @property
    def policy(self) -> BackpressurePolicy:
        return self._policy

    @property
    def capacity(self) -> int:
        return self._policy.capacity

    def depth(self) -> int:
        """Queued plus in-flight requests right now."""
        with self._lock:
            return len(self._queue) + len(self._in_flight)

    def accounting(self) -> IntakeAccounting:
        """A reconciled snapshot; construction asserts the invariant."""
        with self._lock:
            return IntakeAccounting(
                submitted=self._submitted,
                examined=self._examined,
                rejected_overflow=self._rejected,
                queued=len(self._queue) + len(self._in_flight),
            )

    def saturation_events(self) -> tuple[SaturationEvent, ...]:
        """The retained window of overflow refusals, in order.

        Bounded ring (most recent 128): a flood cannot grow process
        memory through the rejection log. The full totals live in
        :meth:`accounting` and in each event's running totals, so
        the rejection rate stays derivable after eviction.
        """
        with self._lock:
            return tuple(self._saturation_events)

    def _refuse_locked(self) -> OverflowRejection:
        """Record and return a refusal. Caller holds the lock and has
        already counted the submission."""
        self._rejected += 1
        depth = len(self._queue) + len(self._in_flight)
        self._saturation_events.append(
            SaturationEvent(
                seq=self._rejected,
                queue_depth=depth,
                capacity=self._policy.capacity,
                submitted_total=self._submitted,
                rejected_total=self._rejected,
                monotonic_s=time.monotonic(),
            )
        )
        return OverflowRejection(
            queue_depth=depth,
            capacity=self._policy.capacity,
            submitted_total=self._submitted,
            rejected_total=self._rejected,
        )

    def submit(self, item: T) -> Queued[T] | OverflowRejection:
        """Admit one request to the queue, or refuse it immediately.

        Never blocks, never waits: at capacity the answer is an
        :class:`OverflowRejection` at submit time, so the caller gets
        the explicit signal instead of a timeout to mishandle.
        """
        with self._lock:
            self._submitted += 1
            if len(self._queue) + len(self._in_flight) >= self._policy.capacity:
                return self._refuse_locked()
            self._next_ticket += 1
            ticket = self._next_ticket
            self._queue.append((ticket, item))
            return Queued(
                item=item,
                ticket=ticket,
                queue_depth=len(self._queue) + len(self._in_flight),
            )

    def drain_one(self, examine: Callable[[T], R]) -> Examined[R] | None:
        """Examine the oldest queued request, FIFO; None when empty.

        The request stays in flight (counted in depth and in the
        accounting's queued term) for the whole examination, and
        counts as examined only when the examination terminates: a
        snapshot taken mid-examination never reads terminal, and a
        concurrent submit cannot reuse the slot of a request still
        being examined. If ``examine`` raises, the request still
        terminated under the guard (never passed unexamined), the
        exception propagates as the signal, and the accounting still
        reconciles.
        """
        with self._lock:
            if not self._queue:
                return None
            ticket, item = self._queue.popleft()
            self._in_flight.add(ticket)
        try:
            result = examine(item)
        finally:
            with self._lock:
                self._in_flight.discard(ticket)
                self._examined += 1
        return Examined(result=result, ticket=ticket)

    def admit(self) -> AdmissionTicket | OverflowRejection:
        """Take an in-flight slot for synchronous examination, or refuse.

        The gateway shape: admission precedes examination, the slot
        is held across it, and :meth:`complete` releases it. At
        capacity the refusal is immediate and explicit.
        """
        with self._lock:
            self._submitted += 1
            if len(self._queue) + len(self._in_flight) >= self._policy.capacity:
                return self._refuse_locked()
            self._next_ticket += 1
            ticket = self._next_ticket
            self._in_flight.add(ticket)
            return AdmissionTicket(
                ticket=ticket,
                queue_depth=len(self._queue) + len(self._in_flight),
                _queue_id=id(self),
            )

    def complete(self, ticket: AdmissionTicket) -> None:
        """Release an in-flight slot, counting the request examined.

        Exactly-once and own-queue only: a foreign or double-completed
        ticket raises, because either would silently break the
        reconciliation the zero-passage invariant rests on.
        """
        if not isinstance(ticket, AdmissionTicket):
            raise TypeError("complete requires an AdmissionTicket")
        with self._lock:
            if ticket._queue_id != id(self) or ticket.ticket not in self._in_flight:
                raise ValueError("admission ticket is foreign or already completed")
            self._in_flight.discard(ticket.ticket)
            self._examined += 1
