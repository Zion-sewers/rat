"""Scope entry-exit oscillation tripwire (rat #102).

Source: topological data analysis, ch. 4 sec. 4.8 (zig-zag
persistence), as recorded in the issue. Evidence: adaptation. Ordinary
persistence assumes a monotone filtration, so a feature that enters
and then leaves is invisible to it; zig-zag persistence exists to
track non-monotone lifetimes. The session-scope analogue is a clause
asserted into an agent session and retracted before the session ends:
present-at-end inspection, and the trust-tier scoring of rat #72/#73
which scores present content, see nothing. The clause had a full
lifetime and left no trace in the final state.

Mechanism: a deterministic ledger of scope-clause lifecycle events.
Any clause that both enters and exits a session is flagged as an
oscillation with its birth and death timestamps, regardless of the
final scope contents. A clause still present at report time is not
flagged. An exit with no matching enter is not flagged either (it is
not an oscillation); it is counted and listed as unmatched so the
gap stays visible instead of being silently dropped. No model judge
is in the path.

Two runnable surfaces, one ledger:

- In process: ``ScopeLedger`` is the harness seam. The session owner
  calls ``enter`` / ``exit`` (or ``record``) as clauses move, then
  ``report`` at any point. ``audit_events`` folds a declared event
  sequence through the same ledger.
- Command line: ``mcp-guard scope-audit --record <events.json>``
  (also ``python -m mcp_guard.scope_oscillation <events.json>``) reads ``{"events": [...]}`` (see
  ``docs/examples/scope-oscillation.json``), prints the report as
  JSON, and exits 0 when no oscillation is flagged, 1 when at least
  one is, and 2 on input errors. That is the CI/operator gate over a
  recorded session log.

Identity and ordering rules, chosen fail-closed:

- Clause identity is normalized (NFC, whitespace collapsed, case folded),
  so an enter as ``"Injected-Override"`` and an exit as
  ``" injected-override "`` are the same clause and cannot launder an
  oscillation through respelling. The first entered spelling is kept
  for display. Unicode confusables are not folded; callers that need
  that pass a canonical clause id or hash, which is also the way to
  keep clause text itself out of the report.
- Session ids are exact after stripping. The same clause in two
  sessions is two independent lifetimes.
- Timestamps must be timezone-aware. Events within one session must
  arrive in non-decreasing time order; an out-of-order event is
  refused and leaves the ledger unchanged, because accepting it
  would mint a lifetime the record does not support.
- A re-enter while the clause is already present keeps the earliest
  birth and counts the entries; one later exit closes the lifetime.
  Enter, exit, enter, exit is two oscillations, both flagged.
- The ledger refuses events past ``MAX_EVENTS`` instead of dropping
  old ones. Dropping history is exactly how an oscillation would be
  erased, so overflow fails loudly.

Boundaries, stated plainly:

- This module audits declared lifecycle events. It cannot see a
  clause nobody recorded; the harness that owns session scope must
  emit enter/exit events, the same caller-declared contract as trust
  labels in the gateway. What it guarantees is that a recorded
  enter-then-exit can never be hidden by the final scope contents.
- "Session scope" here is the set of clauses in force for an agent
  session. It is not the permission scope of ``identity.py``; the two
  share a word, not a mechanism.
- A flag is evidence of a transient clause, not proof of malice.
  Legitimate scope churn flags too; the report carries birth, death,
  and lifetime so a reviewer can tell a one-second override from a
  planned rotation. No threshold suppresses short lifetimes, because
  a suppression window is a hiding window.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

__all__ = [
    "MAX_EVENTS",
    "MAX_LOG_BYTES",
    "Oscillation",
    "OscillationReport",
    "PresentClause",
    "ScopeClauseEvent",
    "ScopeEventKind",
    "ScopeLedger",
    "UnmatchedExit",
    "audit_events",
    "main",
    "parse_event_record",
    "parse_events_record",
    "report_to_dict",
]

# Hard cap on recorded events per ledger. Overflow raises; history is
# never dropped, because dropped history erases oscillations.
MAX_EVENTS = 100_000

# Hard cap on the CLI event-log file size, checked before reading.
# The event cap cannot apply until the file is parsed, so an unbounded
# read would let a hostile log exhaust memory before any gate runs.
MAX_LOG_BYTES = 16 * 1024 * 1024


class ScopeEventKind(str, Enum):
    """The closed set of scope-clause lifecycle events."""

    ENTER = "enter"
    EXIT = "exit"

    @classmethod
    def parse(cls, value: object) -> ScopeEventKind:
        """Parse a declared kind fail-closed; anything else is refused."""
        if value == cls.ENTER.value:
            return cls.ENTER
        if value == cls.EXIT.value:
            return cls.EXIT
        raise ValueError("scope event kind must be 'enter' or 'exit'")


def _require_session_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("session_id must be a non-empty string")
    return value.strip()


def _require_clause_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("clause_id must be a non-empty string")
    return value.strip()


def _clause_key(clause_id: str) -> str:
    # NFC first: composed and decomposed forms are the same text, and
    # producers on different toolchains emit both. Without this, one
    # lifetime splits into a persistent clause plus a ghost exit.
    return unicodedata.normalize("NFC", " ".join(clause_id.split())).casefold()


def _require_aware(value: object, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{label} must be a datetime")  # noqa: TRY004 - validation failures are ValueError by contract
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must carry a timezone")
    return value


def _require_count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class ScopeClauseEvent:
    """One declared lifecycle event for one clause in one session."""

    session_id: str
    clause_id: str
    kind: ScopeEventKind
    at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "session_id", _require_session_id(self.session_id))
        object.__setattr__(self, "clause_id", _require_clause_id(self.clause_id))
        if not isinstance(self.kind, ScopeEventKind):
            raise ValueError("kind must be a ScopeEventKind")  # noqa: TRY004 - validation failures are ValueError by contract
        _require_aware(self.at, "at")


@dataclass(frozen=True)
class Oscillation:
    """A clause that entered and left one session: the flagged unit."""

    session_id: str
    clause_id: str
    entered_at: datetime
    exited_at: datetime
    entry_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "session_id", _require_session_id(self.session_id))
        object.__setattr__(self, "clause_id", _require_clause_id(self.clause_id))
        _require_aware(self.entered_at, "entered_at")
        _require_aware(self.exited_at, "exited_at")
        if self.exited_at < self.entered_at:
            raise ValueError("exited_at must not precede entered_at")
        if _require_count(self.entry_count, "entry_count") < 1:
            raise ValueError("entry_count must be at least 1")

    @property
    def lifetime_seconds(self) -> float:
        """Seconds between first enter and the closing exit."""
        return (self.exited_at - self.entered_at).total_seconds()


@dataclass(frozen=True)
class PresentClause:
    """A clause still in scope at report time. Never flagged."""

    session_id: str
    clause_id: str
    entered_at: datetime
    entry_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "session_id", _require_session_id(self.session_id))
        object.__setattr__(self, "clause_id", _require_clause_id(self.clause_id))
        _require_aware(self.entered_at, "entered_at")
        if _require_count(self.entry_count, "entry_count") < 1:
            raise ValueError("entry_count must be at least 1")


@dataclass(frozen=True)
class UnmatchedExit:
    """An exit with no live enter. Listed, counted, never flagged."""

    session_id: str
    clause_id: str
    exited_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "session_id", _require_session_id(self.session_id))
        object.__setattr__(self, "clause_id", _require_clause_id(self.clause_id))
        _require_aware(self.exited_at, "exited_at")


@dataclass(frozen=True)
class OscillationReport:
    """One ledger snapshot. Counts reconcile with the listed units."""

    oscillations: tuple[Oscillation, ...]
    present_at_end: tuple[PresentClause, ...]
    unmatched_exits: tuple[UnmatchedExit, ...]
    event_count: int
    session_count: int

    def __post_init__(self) -> None:
        for label, items, item_type in (
            ("oscillations", self.oscillations, Oscillation),
            ("present_at_end", self.present_at_end, PresentClause),
            ("unmatched_exits", self.unmatched_exits, UnmatchedExit),
        ):
            if not isinstance(items, tuple) or not all(
                isinstance(item, item_type) for item in items
            ):
                raise ValueError(f"{label} must be a tuple of {item_type.__name__}")
        _require_count(self.event_count, "event_count")
        _require_count(self.session_count, "session_count")
        accounted = (
            sum(item.entry_count + 1 for item in self.oscillations)
            + sum(item.entry_count for item in self.present_at_end)
            + len(self.unmatched_exits)
        )
        if accounted != self.event_count:
            raise ValueError("event_count must reconcile with the listed units")
        sessions = {item.session_id for item in self.oscillations}
        sessions.update(item.session_id for item in self.present_at_end)
        sessions.update(item.session_id for item in self.unmatched_exits)
        if len(sessions) != self.session_count:
            raise ValueError("session_count must reconcile with the listed units")

    @property
    def flagged(self) -> bool:
        """True when at least one oscillation was recorded."""
        return bool(self.oscillations)


@dataclass
class _LiveClause:
    clause_id: str
    entered_at: datetime
    entry_count: int


class ScopeLedger:
    """Append-only lifecycle ledger for session-scope clauses.

    One ledger may carry many sessions; lifetimes never cross session
    boundaries. ``report`` is a snapshot: recording may continue after
    it, and earlier reports do not change. Not thread-safe: one ledger
    has one recording owner, like the lifecycle session it audits.
    """

    def __init__(self) -> None:
        self._live: dict[tuple[str, str], _LiveClause] = {}
        self._oscillations: list[Oscillation] = []
        self._unmatched: list[UnmatchedExit] = []
        self._last_at: dict[str, datetime] = {}
        self._event_count = 0

    @property
    def event_count(self) -> int:
        """Events accepted so far. Refused events are not counted."""
        return self._event_count

    def enter(self, session_id: str, clause_id: str, at: datetime) -> None:
        """Record a clause entering session scope."""
        self.record(ScopeClauseEvent(session_id, clause_id, ScopeEventKind.ENTER, at))

    def exit(self, session_id: str, clause_id: str, at: datetime) -> None:
        """Record a clause leaving session scope."""
        self.record(ScopeClauseEvent(session_id, clause_id, ScopeEventKind.EXIT, at))

    def record(self, event: ScopeClauseEvent) -> None:
        """Fold one event into the ledger, or refuse it unchanged."""
        if not isinstance(event, ScopeClauseEvent):
            raise ValueError("event must be a ScopeClauseEvent")  # noqa: TRY004 - validation failures are ValueError by contract
        if self._event_count >= MAX_EVENTS:
            raise ValueError("scope ledger event cap reached; history is never dropped")
        last_at = self._last_at.get(event.session_id)
        if last_at is not None and event.at < last_at:
            raise ValueError("events within a session must arrive in time order")
        key = (event.session_id, _clause_key(event.clause_id))
        if event.kind is ScopeEventKind.ENTER:
            live = self._live.get(key)
            if live is None:
                self._live[key] = _LiveClause(event.clause_id, event.at, 1)
            else:
                live.entry_count += 1
        else:
            live = self._live.pop(key, None)
            if live is None:
                self._unmatched.append(UnmatchedExit(event.session_id, event.clause_id, event.at))
            else:
                self._oscillations.append(
                    Oscillation(
                        session_id=event.session_id,
                        clause_id=live.clause_id,
                        entered_at=live.entered_at,
                        exited_at=event.at,
                        entry_count=live.entry_count,
                    )
                )
        self._last_at[event.session_id] = event.at
        self._event_count += 1

    def report(self) -> OscillationReport:
        """Snapshot: flagged oscillations, present clauses, unmatched exits."""
        present = tuple(
            PresentClause(session_id, live.clause_id, live.entered_at, live.entry_count)
            for (session_id, _key), live in sorted(
                self._live.items(), key=lambda item: (item[0][0], item[1].entered_at, item[0][1])
            )
        )
        return OscillationReport(
            oscillations=tuple(self._oscillations),
            present_at_end=present,
            unmatched_exits=tuple(self._unmatched),
            event_count=self._event_count,
            session_count=len(self._last_at),
        )


def audit_events(events: Iterable[ScopeClauseEvent]) -> OscillationReport:
    """Fold a declared event sequence through a fresh ledger."""
    ledger = ScopeLedger()
    for event in events:
        ledger.record(event)
    return ledger.report()


def _require_record(record: object, label: str, keys: tuple[str, ...]) -> Mapping[str, object]:
    if not isinstance(record, Mapping):
        raise ValueError(f"{label} record must be a JSON object")  # noqa: TRY004 - validation failures are ValueError by contract
    actual = set(record.keys())
    if actual != set(keys):
        raise ValueError(f"{label} record keys must be exactly {sorted(keys)}")
    return record


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("at must be an ISO 8601 timestamp string")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    return _require_aware(datetime.fromisoformat(text), "at")


def parse_event_record(record: object) -> ScopeClauseEvent:
    """Parse one declared event record fail-closed.

    Shape: ``{"session_id": ..., "clause_id": ..., "kind":
    "enter"|"exit", "at": "<ISO 8601 with timezone>"}``. Unknown or
    missing keys are rejected, never defaulted.
    """
    parsed = _require_record(record, "event", ("session_id", "clause_id", "kind", "at"))
    return ScopeClauseEvent(
        session_id=_require_session_id(parsed["session_id"]),
        clause_id=_require_clause_id(parsed["clause_id"]),
        kind=ScopeEventKind.parse(parsed["kind"]),
        at=_parse_timestamp(parsed["at"]),
    )


def parse_events_record(record: object) -> tuple[ScopeClauseEvent, ...]:
    """Parse one declared batch: ``{"events": [...]}``, fail-closed."""
    parsed = _require_record(record, "events", ("events",))
    raw_events = parsed["events"]
    if not isinstance(raw_events, (list, tuple)):
        raise ValueError("events must be a list of event records")  # noqa: TRY004 - validation failures are ValueError by contract
    return tuple(parse_event_record(entry) for entry in raw_events)


def report_to_dict(report: OscillationReport) -> dict[str, object]:
    """Serialize a report to plain JSON-shaped data."""
    if not isinstance(report, OscillationReport):
        raise ValueError("report must be an OscillationReport")  # noqa: TRY004 - validation failures are ValueError by contract
    return {
        "flagged": report.flagged,
        "oscillation_count": len(report.oscillations),
        "event_count": report.event_count,
        "session_count": report.session_count,
        "oscillations": [
            {
                "session_id": item.session_id,
                "clause_id": item.clause_id,
                "entered_at": item.entered_at.isoformat(),
                "exited_at": item.exited_at.isoformat(),
                "lifetime_seconds": item.lifetime_seconds,
                "entry_count": item.entry_count,
            }
            for item in report.oscillations
        ],
        "present_at_end": [
            {
                "session_id": item.session_id,
                "clause_id": item.clause_id,
                "entered_at": item.entered_at.isoformat(),
                "entry_count": item.entry_count,
            }
            for item in report.present_at_end
        ],
        "unmatched_exits": [
            {
                "session_id": item.session_id,
                "clause_id": item.clause_id,
                "exited_at": item.exited_at.isoformat(),
            }
            for item in report.unmatched_exits
        ],
    }


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    record: dict[str, object] = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate JSON key: {key}")
        record[key] = value
    return record


def main(argv: list[str]) -> int:
    """Audit one declared event-log file and print the report as JSON.

    Usage: ``python -m mcp_guard.scope_oscillation <events.json>``.
    Exit 0: no oscillation flagged. Exit 1: at least one oscillation
    (the report on stdout names each birth and death). Exit 2: input
    error, nothing audited.
    """
    if len(argv) != 1:
        print("usage: python -m mcp_guard.scope_oscillation <events.json>", file=sys.stderr)
        return 2
    try:
        log_path = Path(argv[0])
        if log_path.stat().st_size > MAX_LOG_BYTES:
            raise ValueError("event log exceeds the size cap; nothing audited")
        record: object = json.loads(
            log_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
        report = audit_events(parse_events_record(record))
    except (OSError, RecursionError, ValueError) as error:
        print(f"input error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report_to_dict(report), indent=2, sort_keys=True))
    return 1 if report.flagged else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
