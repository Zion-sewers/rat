"""Idempotency keys on mutating tool calls (rat #83).

Source: Perplexity corpus, ``API Design and Contracts SOTA _ July
2026.md`` section 3f -- ADAPTATION. Established: a mutating request
carries a client-minted idempotency key; the server records
(key, payload hash, result) and a duplicate delivery returns the
recorded result instead of executing twice; the same key with a
different payload is an error, never a silent second execution.
Adaptation: the "server" here is the gateway choke point
(``Gateway.call_tool``), the mutating set is the operator-declared
``GatewayPolicy.mutating_tools`` (rat #69 -- a tool the policy omits
is not known-mutating), and the record lives in gateway memory for
the session, like the PII token map. There is no cross-process or
durable store in this stdlib library; a gateway restart forgets keys,
which is stated here and in the spec rather than claimed away. The
guarantee is exactly: at-most-once per gateway instance, for
operator-declared mutating tools (plus any call the caller keys).
A fresh Gateway per task or server starts with an empty store, and
an unbound-identity gateway scopes keys under one shared namespace,
which is sound only under a single-principal assumption.

Semantics, fail-closed at every boundary:

- A mutating call without a key is REJECTED before any send
  (``IDEMPOTENCY_KEY_REQUIRED``). A supplied key on a non-mutating
  call is honored the same way (the caller opted into dedupe); only
  mutating calls are required to carry one.
- Keys are validated, never normalized: a non-string, empty,
  whitespace/control-bearing, over-long, or lone-surrogate key is
  rejected (``IDEMPOTENCY_KEY_INVALID``) and never echoed -- not in
  the error, not in the audit log (the log carries a truncated
  SHA-256 fingerprint of the key, enough to correlate, useless to
  replay).
- Scope is (bound identity, key): two identities may reuse the same
  key string independently, and one identity reusing a key for a
  different tool or payload is a payload-hash conflict
  (``IDEMPOTENCY_PAYLOAD_MISMATCH``, 422), never a cross-tool replay
  of the first result.
- The payload hash covers the tool name and the intake-normalized
  arguments (canonical JSON, sorted keys) as the caller presented
  them -- PII tokens included, before detokenization. The same
  logical call presented once with tokens and once raw hashes
  differently and conflicts: fail-closed, documented, never a guess.
- Reservation precedes execution (at-most-once): the key is claimed
  under a lock before the transport is called. A concurrent duplicate
  gets ``IDEMPOTENCY_IN_FLIGHT`` (409). If the transport raises, the
  outcome is unknowable -- the server may have executed before the
  failure -- so the record stays as in-doubt and a retry with the
  same key gets ``IDEMPOTENCY_IN_DOUBT`` (409) instead of a second
  execution. The caller reconciles out of band and mints a new key
  for a genuinely new attempt. The same holds when a post-execution
  gate (inbound scan / concealment, enforce mode) refuses the result:
  the mutation already happened, so the record keeps the refusal and
  a replay re-raises the recorded problem without re-executing.
- A replay returns a fresh parse of the recorded tokenized result:
  mutating the returned dict cannot corrupt the record, and the
  replay never reaches the transport. Replay still passes every
  request gate first (intake, identity, trust, rule of two,
  side-task): a cached result is never an auth bypass.
- The store is bounded (``IdempotencyPolicy.max_entries``). When it
  is full, a new keyed call is rejected
  (``IDEMPOTENCY_STORE_FULL``, 409) rather than evicting a record --
  eviction would silently reopen the double-execution window the
  key exists to close. A result too large to retain
  (``max_cached_result_chars``) is recorded as executed-without-body:
  a replay gets ``IDEMPOTENCY_RESULT_NOT_RETAINED`` (409), never a
  re-execution.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from .problem import ProblemDetails, ProblemError, make_problem
from .transport import JsonDict

__all__ = [
    "EscalatedReplay",
    "IdempotencyError",
    "IdempotencyOutcome",
    "IdempotencyPolicy",
    "IdempotencyStore",
    "Reservation",
    "key_fingerprint",
    "payload_hash",
    "validate_key",
]

_DEFAULT_MAX_ENTRIES = 1024
_DEFAULT_MAX_KEY_CHARS = 255
_DEFAULT_MAX_CACHED_RESULT_CHARS = 65536
_HASH_DOMAIN = "mcp-guard-idempotency-v1"


class IdempotencyOutcome(str, Enum):
    """What one keyed call did -- the audit vocabulary, never content."""

    EXECUTED = "executed"
    REPLAYED = "replayed"
    REJECTED = "rejected"
    CONFLICT = "conflict"
    IN_FLIGHT = "in_flight"
    IN_DOUBT = "in_doubt"
    REFUSED_AFTER_EXECUTION = "refused_after_execution"


@dataclass(frozen=True)
class IdempotencyPolicy:
    """Bounds for the key store; every bound fails closed, never evicts."""

    max_entries: int = _DEFAULT_MAX_ENTRIES
    max_key_chars: int = _DEFAULT_MAX_KEY_CHARS
    max_cached_result_chars: int = _DEFAULT_MAX_CACHED_RESULT_CHARS

    def __post_init__(self) -> None:
        for name, value in (
            ("max_entries", self.max_entries),
            ("max_key_chars", self.max_key_chars),
            ("max_cached_result_chars", self.max_cached_result_chars),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"idempotency policy {name} must be an integer")
            if value < 1:
                raise ValueError(f"idempotency policy {name} must be >= 1")

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> IdempotencyPolicy:
        """Parse a policy-file ``idempotency`` mapping, fail-closed.

        Wrong shapes raise TypeError, out-of-range bounds ValueError;
        unknown keys are ignored so policy files stay
        forward-compatible (the same rule as every other policy).
        """
        if not isinstance(data, Mapping):
            raise TypeError("idempotency policy must be an object")
        max_entries = data.get("max_entries", _DEFAULT_MAX_ENTRIES)
        if isinstance(max_entries, bool) or not isinstance(max_entries, int):
            raise TypeError("idempotency policy 'max_entries' must be an integer")
        max_key_chars = data.get("max_key_chars", _DEFAULT_MAX_KEY_CHARS)
        if isinstance(max_key_chars, bool) or not isinstance(max_key_chars, int):
            raise TypeError("idempotency policy 'max_key_chars' must be an integer")
        max_cached = data.get("max_cached_result_chars", _DEFAULT_MAX_CACHED_RESULT_CHARS)
        if isinstance(max_cached, bool) or not isinstance(max_cached, int):
            raise TypeError("idempotency policy 'max_cached_result_chars' must be an integer")
        return cls(
            max_entries=max_entries,
            max_key_chars=max_key_chars,
            max_cached_result_chars=max_cached,
        )


class IdempotencyError(ProblemError):
    """A keyed call refused by the idempotency gate; never sent.

    Carries the RFC 9457 problem and the audit outcome only -- never
    the key, never arguments.
    """

    def __init__(self, problem: ProblemDetails, outcome: IdempotencyOutcome) -> None:
        self.outcome = outcome
        super().__init__(f"{problem.code.lower()}: {problem.detail}", problem)


def validate_key(key: object, policy: IdempotencyPolicy) -> str:
    """Validate a caller-supplied key at the boundary, or reject it.

    The key is an opaque client-minted string (a UUID is the usual
    shape). It is never stripped or case-folded -- two keys that
    differ in whitespace are different keys, and a whitespace-bearing
    key is malformed input, not a key to repair.
    """
    if not isinstance(key, str) or not key or len(key) > policy.max_key_chars:
        raise IdempotencyError(
            make_problem(
                "IDEMPOTENCY_KEY_INVALID",
                "Idempotency key is invalid",
                400,
                "the idempotency key must be a non-empty string within the "
                "policy length bound; the call was not sent",
            ),
            IdempotencyOutcome.REJECTED,
        )
    for char in key:
        code = ord(char)
        if code <= 0x20 or code == 0x7F or 0xD800 <= code <= 0xDFFF:
            raise IdempotencyError(
                make_problem(
                    "IDEMPOTENCY_KEY_INVALID",
                    "Idempotency key is invalid",
                    400,
                    "the idempotency key must not contain whitespace, control "
                    "characters, or lone surrogates; the call was not sent",
                ),
                IdempotencyOutcome.REJECTED,
            )
    return key


def key_fingerprint(key: str) -> str:
    """Truncated domain-separated hash of a key, for audit correlation."""
    digest = hashlib.sha256(f"{_HASH_DOMAIN}:key:{key}".encode()).hexdigest()
    return digest[:16]


def payload_hash(tool_name: str, arguments: JsonDict) -> str:
    """Hash of the normalized call identity: tool + canonical arguments."""
    canonical = json.dumps(
        {"tool": tool_name, "arguments": arguments},
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    return hashlib.sha256(f"{_HASH_DOMAIN}:payload:{canonical}".encode()).hexdigest()


@dataclass(frozen=True)
class Reservation:
    """A claimed (identity, key) slot the caller must settle exactly once."""

    scope: tuple[str | None, str]
    payload_hash: str
    fingerprint: str


class _RecordState(Enum):
    IN_FLIGHT = "in_flight"
    COMPLETED = "completed"
    IN_DOUBT = "in_doubt"
    REFUSED = "refused"
    ESCALATED = "escalated"
    NOT_RETAINED = "not_retained"


@dataclass
class _Record:
    payload_hash: str
    state: _RecordState
    result_json: str | None = None
    problem: ProblemDetails | None = None


@dataclass(frozen=True)
class EscalatedReplay:
    """A recorded HITL escalation: executed, result held for approval.

    The gateway returns ``result`` only when the replay carries a
    second approval; without one it re-raises ``problem``. A result
    too large to retain is None and an approved replay then settles
    as not-retained instead of re-executing.
    """

    reservation: Reservation
    problem: ProblemDetails
    result: JsonDict | None


class IdempotencyStore:
    """Session-scoped key records; reserve before send, settle after.

    Thread-safe for the claim/settle bookkeeping (the gateway itself
    makes no broader concurrency promise): two concurrent deliveries
    of one key cannot both reserve, so at most one reaches the
    transport.
    """

    def __init__(self, policy: IdempotencyPolicy | None = None) -> None:
        self._policy = policy if policy is not None else IdempotencyPolicy()
        self._records: dict[tuple[str | None, str], _Record] = {}
        self._lock = threading.Lock()

    @property
    def policy(self) -> IdempotencyPolicy:
        return self._policy

    def __len__(self) -> int:
        return len(self._records)

    def reserve(
        self, identity_token: str | None, key: str, digest: str
    ) -> Reservation | JsonDict | EscalatedReplay:
        """Claim a key, or return the recorded result for a replay.

        Raises IdempotencyError for a payload mismatch, an in-flight
        or in-doubt duplicate, a recorded post-execution refusal, a
        not-retained result, or a full store. A returned dict is a
        fresh parse of the recorded result -- the caller must not
        execute.
        """
        scope = (identity_token, key)
        with self._lock:
            record = self._records.get(scope)
            if record is None:
                if len(self._records) >= self._policy.max_entries:
                    raise IdempotencyError(
                        make_problem(
                            "IDEMPOTENCY_STORE_FULL",
                            "Idempotency store is full",
                            409,
                            "the session idempotency store holds its policy "
                            "maximum of records and never evicts; the call "
                            "was not sent",
                        ),
                        IdempotencyOutcome.REJECTED,
                    )
                self._records[scope] = _Record(payload_hash=digest, state=_RecordState.IN_FLIGHT)
                return Reservation(
                    scope=scope, payload_hash=digest, fingerprint=key_fingerprint(key)
                )
            if record.payload_hash != digest:
                raise IdempotencyError(
                    make_problem(
                        "IDEMPOTENCY_PAYLOAD_MISMATCH",
                        "Idempotency key reused with a different payload",
                        422,
                        "this idempotency key already names a different tool "
                        "call; mint a new key for a new call; the call was "
                        "not sent",
                    ),
                    IdempotencyOutcome.CONFLICT,
                )
            if record.state is _RecordState.COMPLETED and record.result_json is not None:
                parsed: JsonDict = json.loads(record.result_json)
                return parsed
            if record.state is _RecordState.IN_FLIGHT:
                raise IdempotencyError(
                    make_problem(
                        "IDEMPOTENCY_IN_FLIGHT",
                        "Idempotency key is already in flight",
                        409,
                        "a call with this idempotency key is already "
                        "executing; retry after it settles; the duplicate "
                        "was not sent",
                    ),
                    IdempotencyOutcome.IN_FLIGHT,
                )
            if record.state is _RecordState.ESCALATED and record.problem is not None:
                held: JsonDict | None = (
                    json.loads(record.result_json) if record.result_json is not None else None
                )
                return EscalatedReplay(
                    reservation=Reservation(
                        scope=scope, payload_hash=digest, fingerprint=key_fingerprint(key)
                    ),
                    problem=record.problem,
                    result=held,
                )
            if record.state is _RecordState.REFUSED and record.problem is not None:
                raise IdempotencyError(record.problem, IdempotencyOutcome.REFUSED_AFTER_EXECUTION)
            if record.state is _RecordState.NOT_RETAINED:
                raise IdempotencyError(
                    make_problem(
                        "IDEMPOTENCY_RESULT_NOT_RETAINED",
                        "Idempotent result was not retained",
                        409,
                        "the original call executed but its result exceeded "
                        "the retention bound; the duplicate was not sent",
                    ),
                    IdempotencyOutcome.REPLAYED,
                )
            raise IdempotencyError(
                make_problem(
                    "IDEMPOTENCY_IN_DOUBT",
                    "Idempotent call outcome is in doubt",
                    409,
                    "the original call may have executed before its "
                    "transport failed; reconcile out of band and mint a "
                    "new key for a new attempt; the duplicate was not sent",
                ),
                IdempotencyOutcome.IN_DOUBT,
            )

    def _retain(self, result: JsonDict) -> str | None:
        """Canonical result text to hold, or None when not retainable."""
        try:
            if not isinstance(result, dict):
                raise TypeError("result is not an object")
            canonical = json.dumps(result, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            # A result that cannot round-trip through JSON cannot be
            # replayed faithfully; record executed-without-body rather
            # than replaying a mangled copy.
            return None
        if not canonical or len(canonical) > self._policy.max_cached_result_chars:
            return None
        return canonical

    def complete(self, reservation: Reservation, result: JsonDict) -> None:
        """Settle a reservation with the tokenized result to replay."""
        canonical = self._retain(result)
        with self._lock:
            record = self._records[reservation.scope]
            if canonical is None:
                record.state = _RecordState.NOT_RETAINED
                record.result_json = None
            else:
                record.state = _RecordState.COMPLETED
                record.result_json = canonical

    def refuse_after_execution(self, reservation: Reservation, problem: ProblemDetails) -> None:
        """Settle as executed-but-refused: replay re-raises, never re-sends."""
        with self._lock:
            record = self._records[reservation.scope]
            record.state = _RecordState.REFUSED
            record.problem = problem

    def escalate_after_execution(
        self, reservation: Reservation, problem: ProblemDetails, result: JsonDict
    ) -> None:
        """Settle as executed-but-escalated: result held for approval."""
        canonical = self._retain(result)
        with self._lock:
            record = self._records[reservation.scope]
            record.state = _RecordState.ESCALATED
            record.problem = problem
            record.result_json = canonical

    def settle_escalated(self, reservation: Reservation) -> None:
        """An approved replay consumed the escalation: settle final."""
        with self._lock:
            record = self._records[reservation.scope]
            record.problem = None
            record.state = (
                _RecordState.COMPLETED
                if record.result_json is not None
                else _RecordState.NOT_RETAINED
            )

    def release(self, reservation: Reservation) -> None:
        """Drop an in-flight record that provably never sent.

        Only for failures before the transport call: the key is
        freed so a same-key retry may execute for the first time.
        A record in any other state is left untouched.
        """
        with self._lock:
            record = self._records.get(reservation.scope)
            if record is not None and record.state is _RecordState.IN_FLIGHT:
                del self._records[reservation.scope]

    def mark_in_doubt(self, reservation: Reservation) -> None:
        """Settle as in-doubt after a transport failure: never re-send."""
        with self._lock:
            self._records[reservation.scope].state = _RecordState.IN_DOUBT
