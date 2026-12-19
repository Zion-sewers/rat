"""Poison-pill shutdown discipline for guard workers (rat #94).

Source: Fluent Python 2e, ch. 19 -- established. A worker loop exits on
a sentinel ("poison pill") taken from its queue. The trap: an
``object()`` sentinel silently breaks across a process boundary,
because unpickling an ``object`` instance mints a distinct instance
that is neither identical nor equal to the original, so the worker
never recognises the pill and never exits. ``Ellipsis`` survives
serialization without losing its identity. In-process tests cannot
catch the ``object()`` failure; it manifests only across processes.

Adaptation: this module is the guard scan pipeline's worker pool plus
the persisted scan-state gate the issue demands. There was no worker
pool in this repo before this unit, so the pool is built here, typed,
with the discipline enforced by construction rather than by review
folklore:

- ``POISON_PILL`` is ``Ellipsis``, the only accepted cross-process
  sentinel. ``require_serialization_identity_safe`` refuses every
  other candidate (``object()`` included) before a pool starts.
- Work items travel in a ``(seq, payload)`` envelope, so a payload
  that is itself ``Ellipsis`` is data, never a shutdown signal. Only
  a bare pill on the queue stops a worker.
- Drain semantics: the queue is FIFO and ``shutdown`` enqueues one
  pill per worker after all submitted work, so every worker finishes
  its in-flight item (and every queued item ahead of its pill) before
  exiting. Shutdown never interrupts an item mid-flight; the only
  hard stop is the explicit timeout path, which terminates stragglers
  and reports ``drained=False`` instead of claiming a clean exit.
- A handler exception is a recorded failure result, not a dead
  worker and not a swallowed error. The pool keeps draining.
- Persisted scan state starts as ``scan-incomplete`` the moment a
  scan begins and becomes ``complete`` only through
  ``mark_complete``, which refuses when any item failed. A SIGTERM
  mid-scan therefore leaves ``scan-incomplete`` on disk, and
  ``require_complete`` refuses to treat it as a finished scan. The
  write is atomic (temp file, fsync, ``os.replace``), so a kill
  mid-write leaves either the old record or the new one, never a
  torn file that could parse as a verdict.
- Reading state fails closed: a missing, corrupt, or foreign record
  raises; nothing defaults to complete.

Boundaries, stated plainly:
- The handler and payloads must be picklable (spawn start method);
  an unpicklable payload fails at submit time in the parent, loudly.
- ``mark_complete`` trusts the caller's counts, cross-checked only
  against zero failures. It cannot prove the caller scanned what it
  claims; that is the caller's audit duty.
- The SIGTERM guard records ``interrupted=True`` and then restores
  the default disposition and re-raises, so the process still dies
  by SIGTERM. On platforms where SIGTERM cannot run a handler, the
  begin-time ``scan-incomplete`` record is the protection.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import EllipsisType, FrameType
from typing import Final, Generic, TypeGuard, TypeVar

__all__ = [
    "CHAOS_SCENARIOS",
    "POISON_PILL",
    "ChaosScenario",
    "GuardWorkerPool",
    "PoolClosedError",
    "ScanIncompleteError",
    "ScanRecord",
    "ScanState",
    "ScanStateError",
    "ScanStateStore",
    "ShutdownReport",
    "WorkerResult",
    "install_sigterm_guard",
    "is_poison_pill",
    "require_serialization_identity_safe",
]

PayloadT = TypeVar("PayloadT")
ResultT = TypeVar("ResultT")

#: The one cross-process shutdown sentinel. Ellipsis is a singleton
#: whose identity survives pickle round-trips and process boundaries.
POISON_PILL: Final[EllipsisType] = Ellipsis

_MAX_SCAN_ID_LENGTH: Final = 128
_MAX_ERROR_LENGTH: Final = 500
_STATE_KEYS: Final = frozenset(
    {"scan_id", "state", "completed_items", "failed_items", "interrupted"}
)


class PoolClosedError(RuntimeError):
    """Work was submitted after shutdown began, or results read early."""


class ScanStateError(RuntimeError):
    """Persisted scan state is missing, corrupt, or foreign."""


class ScanIncompleteError(RuntimeError):
    """A gate was asked to treat an unfinished scan as complete."""


def is_poison_pill(item: object) -> TypeGuard[EllipsisType]:
    """Identity check, never equality: only the singleton stops a worker."""
    return item is POISON_PILL


def require_serialization_identity_safe(candidate: object) -> EllipsisType:
    """Refuse any cross-process sentinel that is not Ellipsis.

    An ``object()`` sentinel loses identity through pickle, so a
    worker in another process would never recognise it. That failure
    is silent in-process, which is why it is refused here, at pool
    construction time, instead of being left to review.
    """
    if candidate is not POISON_PILL:
        raise ValueError(
            "cross-process sentinel must be Ellipsis: object() and other "
            "sentinels lose identity through pickle and the worker would "
            "never exit"
        )
    return POISON_PILL


@dataclass(frozen=True)
class WorkerResult(Generic[ResultT]):
    """One finished item. ``ok=False`` carries the handler failure."""

    seq: int
    ok: bool
    value: ResultT | None
    error: str | None

    def __post_init__(self) -> None:
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError("seq must be a non-negative int")
        if self.ok and self.error is not None:
            raise ValueError("a successful result carries no error")
        if not self.ok and (self.error is None or not self.error):
            raise ValueError("a failed result must name its failure")


@dataclass(frozen=True)
class ShutdownReport:
    """How shutdown actually went. ``drained`` is never claimed falsely."""

    workers: int
    workers_exited: int
    workers_terminated: int
    drained: bool

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        if self.workers_exited + self.workers_terminated != self.workers:
            raise ValueError("every worker is accounted for: exited or terminated")
        if self.drained and self.workers_terminated != 0:
            raise ValueError("a drained shutdown terminated nobody")


def _worker_loop(
    work_queue: multiprocessing.queues.Queue[object],
    result_queue: multiprocessing.queues.Queue[object],
    handler: Callable[[object], object],
) -> None:
    """Worker body: finish the in-flight item, exit only on the pill."""
    while True:
        item = work_queue.get()
        if is_poison_pill(item):
            result_queue.put(POISON_PILL)
            return
        if not (isinstance(item, tuple) and len(item) == 2):
            result_queue.put((-1, False, "malformed work envelope refused"))
            continue
        seq, payload = item
        if isinstance(seq, bool) or not isinstance(seq, int):
            result_queue.put((-1, False, "malformed work envelope refused"))
            continue
        try:
            value = handler(payload)
        except Exception as exc:  # noqa: BLE001 - failure is data, recorded below
            message = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_LENGTH]
            result_queue.put((seq, False, message))
        else:
            result_queue.put((seq, True, value))


class GuardWorkerPool(Generic[PayloadT, ResultT]):
    """Spawn-process guard workers with poison-pill drain shutdown.

    Shutdown path (the documented contract): ``shutdown`` enqueues
    exactly one ``POISON_PILL`` per worker behind all submitted work.
    FIFO order means each worker finishes its in-flight item and any
    queued items ahead of its pill, then exits. If workers do not
    exit within the caller's timeout they are terminated and the
    report says ``drained=False``.
    """

    def __init__(
        self,
        *,
        workers: int,
        handler: Callable[[PayloadT], ResultT],
        sentinel: object = None,
    ) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive int")
        if sentinel is not None:
            require_serialization_identity_safe(sentinel)
        self._workers = workers
        self._closed = False
        self._drained: bool | None = None
        self._next_seq = 0
        self._submitted = 0
        self._results: dict[int, WorkerResult[ResultT]] = {}
        self._malformed_results = 0
        context = multiprocessing.get_context("spawn")
        self._work_queue: multiprocessing.queues.Queue[object] = context.Queue()
        self._result_queue: multiprocessing.queues.Queue[object] = context.Queue()
        erased: Callable[[object], object] = handler  # type: ignore[assignment]
        self._processes = [
            context.Process(
                target=_worker_loop,
                args=(self._work_queue, self._result_queue, erased),
                daemon=True,
            )
            for _ in range(workers)
        ]
        for process in self._processes:
            process.start()
        self._collector = threading.Thread(target=self._collect, daemon=True)
        self._collector.start()

    def _collect(self) -> None:
        """Drain results until every worker's exit pill arrives.

        Collecting concurrently is load-bearing: a multiprocessing
        queue whose results nobody reads can block the workers'
        feeder threads and stall shutdown.
        """
        pills_seen = 0
        while pills_seen < self._workers:
            item = self._result_queue.get()
            if is_poison_pill(item):
                pills_seen += 1
                continue
            if not (isinstance(item, tuple) and len(item) == 3):
                self._malformed_results += 1
                continue
            seq, ok, payload = item
            if (
                isinstance(seq, bool)
                or not isinstance(seq, int)
                or not isinstance(ok, bool)
            ):
                self._malformed_results += 1
                continue
            if ok:
                value: ResultT = payload
                self._results[seq] = WorkerResult(
                    seq=seq, ok=True, value=value, error=None
                )
            else:
                self._results[seq] = WorkerResult(
                    seq=seq, ok=False, value=None, error=str(payload)
                )

    def submit(self, payload: PayloadT) -> int:
        """Queue one item; returns its sequence number."""
        if self._closed:
            raise PoolClosedError("pool is shutting down; submit refused")
        seq = self._next_seq
        self._work_queue.put((seq, payload))
        self._next_seq += 1
        self._submitted += 1
        return seq

    def shutdown(self, *, timeout_seconds: float) -> ShutdownReport:
        """Drain, then exit. One pill per worker, behind queued work."""
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self._closed:
            raise PoolClosedError("shutdown already called")
        self._closed = True
        for _ in range(self._workers):
            self._work_queue.put(POISON_PILL)
        deadline = time.monotonic() + timeout_seconds
        for process in self._processes:
            process.join(max(0.0, deadline - time.monotonic()))
        terminated = 0
        for process in self._processes:
            if process.is_alive():
                process.terminate()
                terminated += 1
        for process in self._processes:
            process.join()
        exited = self._workers - terminated
        self._drained = terminated == 0
        return ShutdownReport(
            workers=self._workers,
            workers_exited=exited,
            workers_terminated=terminated,
            drained=terminated == 0,
        )

    def results(self) -> list[WorkerResult[ResultT]]:
        """All results, sequence order. Only after a drained shutdown."""
        if not self._closed:
            raise PoolClosedError("results are final only after shutdown")
        if self._drained is not True:
            raise PoolClosedError("shutdown did not drain; the result set is not final")
        self._collector.join()
        ordered = [self._results[seq] for seq in sorted(self._results)]
        if len(ordered) != self._submitted or self._malformed_results:
            raise PoolClosedError(
                "result set does not account for every submitted item: "
                f"submitted={self._submitted} results={len(ordered)} "
                f"malformed={self._malformed_results}"
            )
        return ordered


class ScanState(Enum):
    """Persisted scan verdict. Incomplete is the only safe default."""

    SCAN_INCOMPLETE = "scan-incomplete"
    COMPLETE = "complete"


@dataclass(frozen=True)
class ScanRecord:
    scan_id: str
    state: ScanState
    completed_items: int
    failed_items: int
    interrupted: bool

    def __post_init__(self) -> None:
        _require_scan_id(self.scan_id)
        for count in (self.completed_items, self.failed_items):
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("item counts must be non-negative ints")
        if self.state is ScanState.COMPLETE and self.failed_items != 0:
            raise ValueError("a complete scan has zero failed items")
        if self.state is ScanState.COMPLETE and self.interrupted:
            raise ValueError("an interrupted scan is never complete")


def _require_scan_id(scan_id: object) -> str:
    if not isinstance(scan_id, str) or not scan_id:
        raise ValueError("scan_id must be a non-empty string")
    if len(scan_id) > _MAX_SCAN_ID_LENGTH:
        raise ValueError("scan_id is too long")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in scan_id):
        raise ValueError("scan_id carries control characters")
    return scan_id


class ScanStateStore:
    """Atomic persisted scan state with a fail-closed completion gate."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def _write(self, record: ScanRecord) -> None:
        payload = json.dumps(
            {
                "scan_id": record.scan_id,
                "state": record.state.value,
                "completed_items": record.completed_items,
                "failed_items": record.failed_items,
                "interrupted": record.interrupted,
            },
            sort_keys=True,
        )
        tmp_path = self._path.with_name(self._path.name + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._path)

    def begin(self, scan_id: str) -> ScanRecord:
        """Open a scan as scan-incomplete, replacing any stale verdict.

        Writing incomplete first is the whole point: from this moment
        until ``mark_complete``, every reader, including one after a
        SIGTERM, sees an unfinished scan.
        """
        record = ScanRecord(
            scan_id=_require_scan_id(scan_id),
            state=ScanState.SCAN_INCOMPLETE,
            completed_items=0,
            failed_items=0,
            interrupted=False,
        )
        self._write(record)
        return record

    def mark_interrupted(self, scan_id: str) -> ScanRecord:
        current = self.read()
        if current.scan_id != _require_scan_id(scan_id):
            raise ScanStateError("interrupted scan_id does not match the record")
        record = ScanRecord(
            scan_id=current.scan_id,
            state=ScanState.SCAN_INCOMPLETE,
            completed_items=current.completed_items,
            failed_items=current.failed_items,
            interrupted=True,
        )
        self._write(record)
        return record

    def mark_complete(
        self, *, scan_id: str, completed_items: int, failed_items: int
    ) -> ScanRecord:
        """The only path to complete. Any failure refuses completion."""
        current = self.read()
        if current.scan_id != _require_scan_id(scan_id):
            raise ScanStateError("completed scan_id does not match the record")
        if current.interrupted:
            raise ScanIncompleteError("an interrupted scan cannot complete")
        if failed_items != 0:
            raise ScanIncompleteError(
                f"scan has {failed_items} failed items; it stays scan-incomplete"
            )
        record = ScanRecord(
            scan_id=current.scan_id,
            state=ScanState.COMPLETE,
            completed_items=completed_items,
            failed_items=failed_items,
            interrupted=False,
        )
        self._write(record)
        return record

    def read(self) -> ScanRecord:
        """Parse the record strictly. Anything foreign raises."""
        try:
            raw = self._path.read_text(encoding="utf-8")
            parsed: object = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ScanStateError(
                f"scan state unreadable: {type(exc).__name__}"
            ) from exc
        if not isinstance(parsed, dict) or set(parsed) != _STATE_KEYS:
            raise ScanStateError("scan state record has foreign shape")
        scan_id = parsed["scan_id"]
        state_value = parsed["state"]
        completed = parsed["completed_items"]
        failed = parsed["failed_items"]
        interrupted = parsed["interrupted"]
        if not isinstance(interrupted, bool):
            raise ScanStateError("scan state interrupted flag is not a bool")
        state: ScanState | None = None
        for candidate in ScanState:
            if candidate.value == state_value:
                state = candidate
        if state is None:
            raise ScanStateError("scan state value is not a known state")
        try:
            return ScanRecord(
                scan_id=_require_scan_id(scan_id),
                state=state,
                completed_items=completed,
                failed_items=failed,
                interrupted=interrupted,
            )
        except ValueError as exc:
            raise ScanStateError(f"scan state record invalid: {exc}") from exc

    def require_complete(self) -> ScanRecord:
        """Gate: return the record only if the scan truly completed."""
        record = self.read()
        if record.state is not ScanState.COMPLETE:
            raise ScanIncompleteError(
                f"scan {record.scan_id} is {record.state.value}; "
                "refusing to treat it as a completed scan"
            )
        return record


def install_sigterm_guard(store: ScanStateStore, scan_id: str) -> None:
    """On SIGTERM: persist scan-incomplete/interrupted, then die by SIGTERM."""
    checked = _require_scan_id(scan_id)

    def _handler(signum: int, frame: FrameType | None) -> None:
        store.mark_interrupted(checked)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.raise_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, _handler)


@dataclass(frozen=True)
class ChaosScenario:
    """One chaos scenario with its detection rule (feeds rat #63)."""

    name: str
    trigger: str
    detection_rule: str
    required_state: ScanState


CHAOS_SCENARIOS: Final[tuple[ChaosScenario, ...]] = (
    ChaosScenario(
        name="sigterm-mid-scan",
        trigger="SIGTERM arrives while a scan is running",
        detection_rule=(
            "persisted record reads scan-incomplete with interrupted=True "
            "and require_complete raises ScanIncompleteError"
        ),
        required_state=ScanState.SCAN_INCOMPLETE,
    ),
    ChaosScenario(
        name="worker-handler-failure",
        trigger="a guard handler raises on an item mid-pool",
        detection_rule=(
            "the item's WorkerResult has ok=False naming the failure, the "
            "pool still drains, and mark_complete refuses completion"
        ),
        required_state=ScanState.SCAN_INCOMPLETE,
    ),
    ChaosScenario(
        name="stuck-worker-shutdown-timeout",
        trigger="a worker never finishes its in-flight item",
        detection_rule=(
            "shutdown terminates the straggler and reports drained=False; "
            "no clean-exit claim is made and the scan stays scan-incomplete"
        ),
        required_state=ScanState.SCAN_INCOMPLETE,
    ),
)
