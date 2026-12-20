"""Bounded intake admission: saturation rejects, never passes (rat #106).

Source: Distributed AI ch.9 "Production LLM Serving Stack" (Drive file
``distributed_ai_9.txt``), backpressure section -- ESTABLISHED mechanism,
fail-closed port is ADAPTATION. A bounded queue rejects new requests
immediately when full instead of letting them time out in a long wait.

The gap this closes: the gateway is a fail-closed component, so traffic
it does not examine must not pass. Before this module the gateway had no
admission bound at all: under a flood, unbounded concurrent calls pile
into ``Gateway.call_tool``, the caller times out, and timeout handling
decides what happens next -- in too many stacks the request proceeds
unexamined. Saturation thereby converts the guard into a fail-open
component exactly when traffic is most adversarial.

Shape, matched to the consumer that exists: ``Gateway.call_tool`` is
synchronous, so there is no request queue to bound and inventing one
would be dead surface. The bound is on calls IN FLIGHT (being examined)
at once. Admission is non-blocking: a call either takes a slot at
submit time or is refused at submit time with the typed
``REJECTED_OVERFLOW`` outcome. Nothing waits, so nothing can time out
into passage, and a nested call on the same gateway at capacity is
refused instead of deadlocking against itself.

Accounting is reconcilable at every instant, under one lock:

- ``submitted == examined + rejected_overflow`` (every submission
  terminates in exactly one of the two; there is no third lane)
- ``examined == completed + in_flight`` (an admitted call holds its
  slot until it returns or raises; the gateway releases in a
  ``finally``, so an exception cannot leak a slot)

``examined`` means admitted into examination, not allowed: an admitted
call may still be denied by intake, identity, trust, or any later gate.
The overflow outcome is a distinct typed value
(:class:`AdmissionOutcome`) produced only here; the content-verdict
path cannot mint it, and it carries no implication about the refused
request's content -- only the depth and capacity at refusal.

Honest limits: the bound is per gateway instance, in-process. It does
not coordinate across processes or replicas; a deployment that needs a
global bound puts a bounded queue in front of the gateway and treats
``REJECTED_OVERFLOW`` (503) as block-with-signal, never as passage.
The default capacity is this unit's declared calibration, not a
measurement: sequential callers never see it, and an operator running
real concurrency sets it from their own load shape.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Self

from .problem import ProblemError, make_problem

__all__ = [
    "AdmissionOutcome",
    "AdmissionSnapshot",
    "AdmissionTicket",
    "BackpressurePolicy",
    "BoundedIntake",
    "IntakeOverflowError",
    "OverflowRejection",
]

_DEFAULT_MAX_IN_FLIGHT = 64


class AdmissionOutcome(str, Enum):
    """What one submission did -- the admission vocabulary, never content.

    Closed: a submission is examined or rejected for overflow. There is
    no queued, timed-out, or passed-unexamined value to fall into.
    """

    EXAMINED = "examined"
    REJECTED_OVERFLOW = "rejected_overflow"


@dataclass(frozen=True)
class BackpressurePolicy:
    """The declared admission bound; saturation fails closed.

    ``max_in_flight`` is the number of calls the gateway examines at
    once. It must be a positive int: zero would refuse everything
    (a disabled gateway wearing a policy's clothes) and a bool is not
    a capacity.
    """

    max_in_flight: int = _DEFAULT_MAX_IN_FLIGHT

    def __post_init__(self) -> None:
        if isinstance(self.max_in_flight, bool) or not isinstance(self.max_in_flight, int):
            raise TypeError(
                f"backpressure max_in_flight must be an int, got {self.max_in_flight!r}"
            )
        if self.max_in_flight < 1:
            raise ValueError(f"backpressure max_in_flight must be >= 1, got {self.max_in_flight}")

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> BackpressurePolicy:
        """Parse a policy mapping: ``{"max_in_flight": N}``.

        Wrong shapes fail closed (TypeError); a non-positive capacity
        fails closed (ValueError). An absent key takes the shipped
        bound -- omission never disables admission control.
        """
        if not isinstance(data, Mapping):
            raise TypeError("backpressure policy must be an object")
        unknown = sorted(set(data) - {"max_in_flight"})
        if unknown:
            # A misspelled capacity key must fail closed, never fall
            # back to the shipped bound while the operator believes
            # their declared bound is enforced.
            raise ValueError(
                f"backpressure policy has unknown keys {unknown}: expected only 'max_in_flight'"
            )
        raw = data.get("max_in_flight", _DEFAULT_MAX_IN_FLIGHT)
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"backpressure 'max_in_flight' must be an int, got {raw!r}")
        return cls(max_in_flight=raw)


@dataclass(frozen=True)
class AdmissionSnapshot:
    """One instant of the admission accounting; invariants hold by construction."""

    capacity: int
    submitted: int
    examined: int
    rejected_overflow: int
    in_flight: int
    completed: int
    peak_in_flight: int

    def __post_init__(self) -> None:
        if self.submitted != self.examined + self.rejected_overflow:
            raise ValueError(
                "admission accounting broken: submitted "
                f"{self.submitted} != examined {self.examined} + "
                f"rejected_overflow {self.rejected_overflow}"
            )
        if self.examined != self.completed + self.in_flight:
            raise ValueError(
                "admission accounting broken: examined "
                f"{self.examined} != completed {self.completed} + "
                f"in_flight {self.in_flight}"
            )
        if not 0 <= self.in_flight <= self.capacity:
            raise ValueError(f"admission in_flight {self.in_flight} outside [0, {self.capacity}]")


@dataclass(frozen=True)
class OverflowRejection:
    """A refused submission: depth, capacity, cumulative total.

    Never content. ``rejected_total`` is the intake's cumulative
    overflow count including this refusal, so an aggregated audit
    trail (first refusal, then every hundredth) still reconciles
    against the exact snapshot counters.
    """

    outcome: AdmissionOutcome
    depth: int
    capacity: int
    rejected_total: int = 1
    episode_rejected: int = 1
    episode_rate_per_s: float = 0.0
    first_in_episode: bool = True

    def __post_init__(self) -> None:
        if self.outcome is not AdmissionOutcome.REJECTED_OVERFLOW:
            raise ValueError("an OverflowRejection carries REJECTED_OVERFLOW only")
        if self.depth != self.capacity:
            raise ValueError(
                f"overflow depth {self.depth} must equal capacity {self.capacity}: "
                "a rejection below capacity is a lost admission, not saturation"
            )
        if self.rejected_total < 1 or self.episode_rejected < 1:
            raise ValueError("overflow rejected counts must be >= 1")
        if self.episode_rejected > self.rejected_total:
            raise ValueError("episode rejected count cannot exceed the cumulative total")
        if self.episode_rate_per_s < 0:
            raise ValueError("episode rate must be >= 0")


class IntakeOverflowError(ProblemError):
    """The gateway is saturated; the call was refused unexamined.

    Carries depth and capacity only -- never the tool arguments or any
    content. Status 503: the caller may retry later; an integration
    must treat this as block-with-signal, never as passage.
    """

    def __init__(self, rejection: OverflowRejection) -> None:
        self.overflow_rejection = rejection
        self.depth = rejection.depth
        self.capacity = rejection.capacity
        super().__init__(
            "intake overflow: gateway at capacity "
            f"({rejection.depth}/{rejection.capacity} in flight); "
            "the call was refused unexamined and not sent",
            make_problem(
                "REJECTED_OVERFLOW",
                "Gateway intake at capacity",
                503,
                "the gateway is examining its declared maximum of "
                "concurrent calls; this call was refused at submit "
                "time, was not examined, and was not sent -- retry "
                "later, never treat this as passage",
                extensions=(
                    ("depth", rejection.depth),
                    ("capacity", rejection.capacity),
                    ("episode_rejected", rejection.episode_rejected),
                    ("episode_rate_per_s", f"{rejection.episode_rate_per_s:.3f}"),
                    ("outcome", AdmissionOutcome.REJECTED_OVERFLOW.value),
                ),
            ),
        )


class AdmissionTicket:
    """One held admission slot. Release exactly once, loudly.

    Minted only by :meth:`BoundedIntake.try_admit`: construction
    requires the intake's private mint token, and release verifies
    the ticket is in the intake's live set. A forged or replayed
    ticket therefore cannot decrement ``in_flight`` and inflate
    capacity past the declared bound. A double release raises
    instead of silently succeeding.
    """

    __slots__ = ("_intake", "_released", "outcome")

    def __init__(self, intake: BoundedIntake, mint: object) -> None:
        if mint is not intake._mint:
            raise TypeError("admission tickets are minted by BoundedIntake.try_admit only")
        self._intake = intake
        self._released = False
        self.outcome = AdmissionOutcome.EXAMINED

    def release(self) -> None:
        with self._intake._lock:
            if self._released or self not in self._intake._live:
                raise RuntimeError(
                    "admission ticket released twice or never admitted: "
                    "capacity would inflate past the declared bound"
                )
            self._released = True
            self._intake._live.discard(self)
            self._intake._in_flight -= 1
            self._intake._completed += 1
            if self._intake._in_flight < self._intake.capacity:
                # Saturation episode ends when a slot frees; the next
                # refusal starts a new episode and logs immediately,
                # however large the cumulative total has grown.
                self._intake._episode_active = False
                self._intake._episode_rejected = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class BoundedIntake:
    """Thread-safe bounded admission with reconcilable accounting.

    ``try_admit`` never blocks: it returns an :class:`AdmissionTicket`
    (the caller is being examined and must release it) or an
    :class:`OverflowRejection` (refused at submit time). There is no
    wait path, so there is no timeout path, so saturation cannot decay
    into unexamined passage.
    """

    def __init__(
        self, policy: BackpressurePolicy, clock: Callable[[], float] | None = None
    ) -> None:
        if not isinstance(policy, BackpressurePolicy):
            raise TypeError(f"bounded intake needs a BackpressurePolicy, got {policy!r}")
        self._policy = policy
        self._clock = clock if clock is not None else time.monotonic
        self._episode_active = False
        self._episode_rejected = 0
        self._episode_started_at = 0.0
        self._lock = threading.Lock()
        self._mint = object()
        self._live: set[AdmissionTicket] = set()
        self._submitted = 0
        self._examined = 0
        self._rejected_overflow = 0
        self._in_flight = 0
        self._completed = 0
        self._peak_in_flight = 0

    @property
    def policy(self) -> BackpressurePolicy:
        return self._policy

    @property
    def capacity(self) -> int:
        return self._policy.max_in_flight

    def try_admit(self) -> AdmissionTicket | OverflowRejection:
        with self._lock:
            self._submitted += 1
            if self._in_flight >= self._policy.max_in_flight:
                self._rejected_overflow += 1
                now = self._clock()
                first = not self._episode_active
                if first:
                    self._episode_active = True
                    self._episode_rejected = 0
                    self._episode_started_at = now
                self._episode_rejected += 1
                elapsed = now - self._episode_started_at
                # Rate over the episode interval between the first
                # and current refusal: the first refusal has no
                # interval yet, so its rate is 0.0 by definition,
                # never a fabricated clamp artifact.
                rate = (
                    (self._episode_rejected - 1) / elapsed
                    if elapsed > 0 and self._episode_rejected > 1
                    else 0.0
                )
                return OverflowRejection(
                    outcome=AdmissionOutcome.REJECTED_OVERFLOW,
                    depth=self._in_flight,
                    capacity=self._policy.max_in_flight,
                    rejected_total=self._rejected_overflow,
                    episode_rejected=self._episode_rejected,
                    episode_rate_per_s=rate,
                    first_in_episode=first,
                )
            self._examined += 1
            self._in_flight += 1
            self._peak_in_flight = max(self._peak_in_flight, self._in_flight)
            ticket = AdmissionTicket(self, self._mint)
            self._live.add(ticket)
            return ticket

    def run_if_idle(self, fn: Callable[[], None]) -> bool:
        """Run ``fn`` atomically iff no call is in flight.

        The check and the callback hold the admission lock, and
        admission increments ``in_flight`` under the same lock, so a
        call admitted concurrently either blocks the callback
        (in_flight > 0) or is admitted strictly after it. No
        check-then-act window.
        """
        with self._lock:
            if self._in_flight != 0:
                return False
            fn()
            return True

    def snapshot(self) -> AdmissionSnapshot:
        with self._lock:
            return AdmissionSnapshot(
                capacity=self._policy.max_in_flight,
                submitted=self._submitted,
                examined=self._examined,
                rejected_overflow=self._rejected_overflow,
                in_flight=self._in_flight,
                completed=self._completed,
                peak_in_flight=self._peak_in_flight,
            )
