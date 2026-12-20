"""Central MCP gateway — trust levels + pre-model tokenization (rat #66).

The gateway is the single choke point between an agent and MCP servers.
It enforces three properties from the source
(Perplexity "MCP Sensitive Data Integration Best Practices", catalog B.6):

1. Trust-level enforcement in the request path: a call whose declared
   caller trust is lower than the target tool's trust is DENIED before it
   reaches the server. A low-trust tool can never trigger a high-trust read.
2. PII tokenization before any model call: tool results are tokenized
   before they are returned, and tokens are resolved back only when the
   agent passes them into a later tool call.
3. Audit events, never content: the audit log records the fact of access
   (tool, levels, token kinds and counts), never values.
4. Rule of two (rat #69): a call to a HIGH-trust tool that mutates state
   on untrusted input escalates — it is DENIED before any send unless a
   second approval is presented, and the approval is audited.
5. Trust-context-aware inbound scanning (rat #72): every tool result is
   scanned at the ``tool`` trust tier before it reaches the model
   (indirect injection enters through tool output, not user text).
   Audit-only by default — the decision is recorded, nothing is refused;
   a policy that opts into ``enforce`` mode refuses ``block`` decisions
   and escalates ``hitl`` decisions (a second approval attached to the
   call lets a ``hitl`` result through, reusing the rule-of-two approval
   shape). Scan audit events carry tier, score, routing, and matched
   rule ids only — never content.
6. Concealment-technique catalog (rat #75): deterministic pre-model
   checks on tool-call artifacts — redundant-code wrapping around
   privileged tool calls (scanned on the tool result, same text the
   inbound scanner receives) and malicious side-tasks (a bound
   delegation contract's allowlist is the declared task graph; a call
   outside it is off-graph). Audit-only by default; a policy that opts
   into ``enforce`` mode refuses tripped results and denies off-graph
   calls before send. Audit events carry rule ids, ratios, and
   off-graph tool names only — never content.
7b. Idempotency keys + RFC 9457 errors (rat #83): a mutating call
   (policy ``mutating_tools``) without an idempotency key is rejected
   before any send; a duplicate delivery returns the recorded result
   and never re-executes; the same key with a different payload
   conflicts. Every gateway error response carries an RFC 9457
   problem object (``mcp_guard.problem``). The key store is
   session-scoped memory, bounded, and never evicts.
7. Deterministic intake normalization (rat #76): schema-gated entry
   with an explicit head+tail truncation policy. Every call is
   normalized before any other request check; a schema failure returns a
   structured fallback with a stable error code and the transport is
   never called. An INTAKE audit event is recorded on every call
   (outcome ok/fail + policy tag + error code + truncation flags —
   never content, never metadata values). Truncation budgets are in
   characters, not tokens: head/tail apply per string value, and only
   the total-size cap is measured on the canonical JSON text — the repo
   has no serving tokenizer, so the numbers are this unit's
   calibration, not a tokenizer measurement.

8. Bounded intake admission (rat #106): at most
   ``backpressure.max_in_flight`` calls are examined at once. A call
   submitted at capacity is refused at submit time with the typed
   REJECTED_OVERFLOW outcome (503, depth + capacity only) -- never
   queued, so it cannot time out into unexamined passage. Every
   submission terminates as examined or rejected-overflow, and the
   accounting reconciles at every instant
   (``Gateway.admission_snapshot``).

Deliberate boundaries (not hidden):
- The gateway enforces policy over the caller's DECLARED trust level. MCP
  tools/call carries no caller identity, so the gateway cannot authenticate
  who is calling; the agent harness declares it. An undeclared caller is
  LOW (least privilege, never root). Identity authentication (OAuth / JWT /
  mTLS per the source) is a deployment concern outside this stdlib library.
  Identity PROPAGATION (rat #70) is in-library: a harness that supplies
  an authenticated ``IdentityContext`` gets scope enforcement on every
  call plus attribution in the audit log; the gateway never mints
  identity itself.
- Layer-1 PII detection is regex only (structured PII: email, phone, SSN,
  card numbers, API-key shapes). Names and addresses need the layer-2 NLP
  detector, which is a pluggable ``Detector`` seam — ship regex-only, gap
  documented, never claimed as complete.
- The token -> value mapping lives in memory only, is never serialized,
  and must be cleared between sessions (``PiiTokenizer.clear``).
- Rule of two is evaluated on the caller's DECLARED input trust (MCP
  carries no provenance channel) and on the policy's mutating-tools set:
  a tool the policy omits is not known-mutating, and an undeclared
  input is UNTRUSTED. Only HIGH-trust tools are "sensitive" for the
  rule; a MEDIUM tool that mutates on untrusted input does not escalate
  unless the operator classifies it HIGH. The second approver is
  recorded by name but cannot be authenticated (same declared-identity
  boundary as caller trust).
- The gateway withholds the request envelope: ``last_exchange`` returns
  no envelope, only the response id, so the detokenized arguments never
  leak through the flight-recorder seam. A consumer needing delivery
  verification (the fuzzer) therefore cannot run through a gateway — its
  delivery check degrades to UNKNOWN, visibly, never DELIVERED.
- Tokenization covers dict keys as well as values, and tuples as well as
  lists: a result keyed by an identifier is tokenized like any other
  string, and detokenization resolves tokens in keys symmetrically.
- The fuzzer does NOT run through the gateway: tokenized responses would
  break reflection classification. The gateway is the agent path; the
  fuzzer is the audit path.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Protocol, cast

from .backpressure import (
    AdmissionOutcome,
    AdmissionSnapshot,
    AdmissionTicket,
    BackpressurePolicy,
    BoundedIntake,
    IntakeOverflowError,
    OverflowRejection,
)
from .calibration import CalibrationPolicy, Disposition
from .concealment import (
    ConcealmentBlockedError,
    ConcealmentPolicy,
    ConcealmentScanner,
    SideTaskDeniedError,
    ToolAllowlist,
    ToolCallRecord,
)
from .escalation import (
    EscalationRequiredError,
    InputTrust,
    SecondApproval,
    evaluate_rule_of_two,
)
from .fuzzer import Transport
from .idempotency import (
    EscalatedReplay,
    IdempotencyError,
    IdempotencyOutcome,
    IdempotencyPolicy,
    IdempotencyStore,
    Reservation,
    key_fingerprint,
    payload_hash,
    validate_key,
)
from .identity import (
    CredentialError,
    IdentityContext,
    ScopeDeniedError,
    ScopeExpiredError,
)
from .intake import (
    IntakeErrorCode,
    IntakeFailure,
    IntakePolicy,
    NormalizedIntake,
    normalize_input,
    structured_fallback,
)
from .problem import ProblemDetails, ProblemError, make_problem
from .transport import JsonDict
from .trust_scanner import (
    InboundScanBlockedError,
    InboundScanEscalationError,
    InboundScanner,
    InboundScanPolicy,
    ReasoningScorer,
    RoutingDecision,
    SemanticScorer,
)

__all__ = [
    "AdmissionOutcome",
    "AdmissionSnapshot",
    "AuditEvent",
    "AuditKind",
    "BackpressurePolicy",
    "ConcealmentBlockedError",
    "ConcealmentPolicy",
    "ConcealmentScanner",
    "CredentialError",
    "Detector",
    "Gateway",
    "GatewayAuditLog",
    "GatewayPolicy",
    "IdempotencyError",
    "IdempotencyOutcome",
    "IdempotencyPolicy",
    "IdentityContext",
    "InboundScanBlockedError",
    "InboundScanEscalationError",
    "InboundScanPolicy",
    "InboundScanner",
    "IntakeErrorCode",
    "IntakeFailure",
    "IntakeOverflowError",
    "IntakePolicy",
    "NormalizedIntake",
    "PiiKind",
    "PiiMatch",
    "PiiTokenizer",
    "ProblemDetails",
    "ProblemError",
    "RegexDetector",
    "RoutingDecision",
    "ScopeDeniedError",
    "ScopeExpiredError",
    "SideTaskDeniedError",
    "TokenApplied",
    "ToolAllowlist",
    "TrustDeniedError",
    "TrustLevel",
    "luhn_ok",
]


class TrustLevel(str, Enum):
    """Trust tier of a tool (source tiers 1/2/3, high to low)."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def rank(self) -> int:
        """Ordering: HIGH outranks MEDIUM outranks LOW."""
        return {"low": 1, "medium": 2, "high": 3}[self.value]

    @classmethod
    def parse(cls, value: str) -> TrustLevel:
        """Parse a policy-file level string.

        ValueError names the valid levels only (rat #69, round-4
        fix-forward): the rejected value is never echoed, it is
        caller-supplied free text and the CLI prints this error.
        """
        try:
            return cls(value)
        except ValueError:
            raise ValueError("unknown trust level: expected one of low, medium, high") from None


class PiiKind(str, Enum):
    """Structured PII kinds the regex layer detects."""

    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    CREDIT_CARD = "credit_card"
    API_KEY = "api_key"
    # Not a detected class: the whole-value pseudonym minted for a
    # free-text field (the second approver, rat #69). No detector
    # produces it; PiiTokenizer.pseudonymize mints it directly.
    APPROVER = "approver"


@dataclass(frozen=True)
class PiiMatch:
    """One detector hit: kind + span inside the scanned text."""

    kind: PiiKind
    start: int
    end: int


class Detector(Protocol):
    """Layer-2 seam: any PII detector plugs in here (e.g. Presidio NLP)."""

    def detect(self, text: str) -> list[PiiMatch]: ...


def luhn_ok(digits: str) -> bool:
    """Luhn checksum: a 15/16/19-digit run is a card number only if it passes.

    Without this, any 16-digit order or reference number would tokenize as
    a card (over-tokenization breaks agent utility for no security gain).

    Public (not private) because the memory gate (rat #71) needs the same
    check over bare 13-19 digit runs: one shared implementation, so a fix
    to the algorithm reaches both callers instead of drifting across two
    copies.
    """
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


class RegexDetector:
    """Layer-1 PII detection: regex over structured formats.

    Phone numbers: a bare 10-digit run IS treated as a phone number
    (fail-closed for a security gateway; documented, test-pinned). The
    ``(?<!\\d)`` / ``(?!\\d)`` guards keep a fragment of a longer digit
    run from matching. Israeli mobiles match in both forms (bare 05x
    via the generic pattern, +972-5x via its own pattern, rat #69).
    A bare 9-digit run is NOT treated as a national ID: the source
    (pii-scrubber Tier 1) conditions that pattern on column context the
    free-text detector lacks, so matching it here would flag every
    9-digit order number.
    """

    # (kind, pattern, needs_luhn)
    _PATTERNS: tuple[tuple[PiiKind, str, bool], ...] = (
        (PiiKind.API_KEY, r"sk-[A-Za-z0-9_-]{16,}", False),
        (PiiKind.API_KEY, r"AKIA[0-9A-Z]{16}", False),
        # gh[p]_ avoids the literal token prefix: the repo's secret-scan
        # flags any line containing it, and this is a pattern, not a secret.
        (PiiKind.API_KEY, r"gh[p]_[A-Za-z0-9]{20,}", False),
        (PiiKind.CREDIT_CARD, r"\b(?:\d{4}[- .]?){3}\d{4}\b", True),
        (PiiKind.CREDIT_CARD, r"\b\d{4}[- .]?\d{6}[- .]?\d{5}\b", True),
        (PiiKind.CREDIT_CARD, r"\b(?:\d{4}[- .]?){4}\d{3}\b", True),
        (PiiKind.SSN, r"\b\d{3}-\d{2}-\d{4}\b", False),
        # Email local part bounded to 64 chars (RFC 5321) and domain to
        # 253: an unbounded run before the "@" is quadratic on long
        # letter runs (rat #69 fix-forward: a 1M-char overflow payload
        # hung RegexDetector.detect, found by test_twyman_delivery).
        (PiiKind.EMAIL, r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,}", False),
        # Israeli mobile, +972 form (rat #69, pii-scrubber Tier 1): the
        # bare 05x form already matches the phone pattern below; the
        # +972 form does not (the country code breaks the 3-3-4 shape).
        (PiiKind.PHONE, r"\+972[-.\s]?5\d[-.\s]?\d{3}[-.\s]?\d{4}", False),
        (
            PiiKind.PHONE,
            r"(?<!\d)(?:\+\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)",
            False,
        ),
    )

    def __init__(self) -> None:
        self._compiled: tuple[tuple[PiiKind, re.Pattern[str], bool], ...] = tuple(
            (kind, re.compile(pattern), needs_luhn) for kind, pattern, needs_luhn in self._PATTERNS
        )

    def detect(self, text: str) -> list[PiiMatch]:
        # Fast pre-filter (rat #69): a pattern cannot match without its
        # required character class, so skip whole families on texts that
        # cannot contain them instead of running every regex over
        # megabyte overflow payloads. Each check is a pure optimization:
        # it can only skip patterns that could not match.
        has_at = "@" in text
        has_digit = any(ch.isdigit() for ch in text)
        # Built from parts: the repo's secret-scan flags the literal token
        # prefix, and this is a detector pre-filter, not a secret.
        has_key_prefix = "sk-" in text or "AKIA" in text or "gh" + "p_" in text
        matches: list[PiiMatch] = []
        for kind, pattern, needs_luhn in self._compiled:
            if kind is PiiKind.EMAIL and not has_at:
                continue
            if kind in (PiiKind.PHONE, PiiKind.SSN, PiiKind.CREDIT_CARD) and not has_digit:
                continue
            if kind is PiiKind.API_KEY and not has_key_prefix:
                continue
            for found in pattern.finditer(text):
                if needs_luhn:
                    digits = re.sub(r"\D", "", found.group(0))
                    if not luhn_ok(digits):
                        continue
                matches.append(PiiMatch(kind=kind, start=found.start(), end=found.end()))
        # Longest-first at the same start; drop anything overlapping a kept
        # match so one span is never tokenized twice (e.g. a card number's
        # digits must not also match as a phone fragment).
        matches.sort(key=lambda hit: (hit.start, -(hit.end - hit.start)))
        kept: list[PiiMatch] = []
        for hit in matches:
            if any(hit.start < k.end and k.start < hit.end for k in kept):
                continue
            kept.append(hit)
        kept.sort(key=lambda hit: hit.start)
        return kept


@dataclass(frozen=True)
class TokenApplied:
    """One tokenization: the PII kind and the token string minted for it."""

    kind: PiiKind
    token: str


class PiiTokenizer:
    """Tokenize PII out of tool results; resolve tokens back into calls.

    Tokens are deterministic per value within a session (same value ->
    same token, so the agent can correlate across records without seeing
    the value). The mapping lives in memory only and is never serialized.

    ``token_prefix`` namespaces the minting authority inside the token
    string itself (rat #74): a tokenizer constructed with prefix
    ``"MASK3f9a2c1e7b4d5a6f_"`` mints ``[MASK3f9a2c1e7b4d5a6f_EMAIL_1]``,
    while the gateway's default (empty prefix) mints ``[EMAIL_1]``. Two tokenizers with
    different prefixes can never mint the same string for different
    values, so a token minted by one authority can never resolve
    against another's map — the separation is checkable from the token
    alone, not from which object happens to hold the map.
    """

    def __init__(
        self,
        detectors: tuple[Detector, ...] | None = None,
        token_prefix: str | None = None,
    ) -> None:
        if token_prefix is None:
            token_prefix = ""  # nosec B105 - token namespace prefix, not a credential
        if not isinstance(token_prefix, str):
            raise TypeError("token_prefix must be a string")
        if token_prefix and not token_prefix.replace("_", "").isalnum():
            raise ValueError("token_prefix must contain only letters, digits, and underscores")
        self._detectors = detectors if detectors is not None else (RegexDetector(),)
        self._token_prefix = token_prefix
        self._by_value: dict[tuple[PiiKind, str], str] = {}
        self._values: dict[str, str] = {}  # token -> value (memory only)
        self._counters: dict[PiiKind, int] = {}

    @property
    def token_count(self) -> int:
        """Minted tokens held in memory (== distinct PII values seen)."""
        return len(self._values)

    @property
    def minted_tokens(self) -> frozenset[str]:
        """Token strings minted so far (no values): a snapshot basis.

        The mask pipeline (rat #74) snapshots this before tokenizing
        so a block can revoke only the tokens minted fresh by that
        call — never a token an earlier prompt already disclosed.
        """
        return frozenset(self._values)

    def clear(self) -> None:
        """Wipe the token mapping (call between sessions).

        The per-kind counters are NOT reset: tokens are monotonic across
        sessions, so a stale token from a previous session can never
        silently rebind to a different person's value.
        """
        self._by_value.clear()
        self._values.clear()

    def _mint(self, kind: PiiKind, value: str) -> str:
        key = (kind, value)
        token = self._by_value.get(key)
        if token is None:
            n = self._counters.get(kind, 0) + 1
            self._counters[kind] = n
            token = f"[{self._token_prefix}{kind.value.upper()}_{n}]"
            self._by_value[key] = token
            self._values[token] = value
        return token

    def revoke(self, applied: tuple[TokenApplied, ...]) -> None:
        """Withdraw minted tokens from the reverse dictionary.

        The counters are NOT decremented: a revoked token number is
        never minted again, so the same string can never rebind to a
        different value. The mask pipeline (rat #74) uses this for
        block-before-mint in a single pass: tokenize, and if a blocked
        class is present, revoke what was just minted and raise — so a
        blocked value leaves no token a later response could recover,
        without running detection twice (a stateful detector could
        disagree between a probe pass and the mint pass). Only tokens
        minted fresh by the call being revoked may be passed here: a
        token an earlier prompt already disclosed must never be
        withdrawn (see ``minted_tokens``), or that prompt's response
        stops unmasking.
        """
        if not isinstance(applied, tuple):
            raise TypeError("applied must be a tuple of TokenApplied")
        for item in applied:
            if not isinstance(item, TokenApplied):
                raise TypeError("applied must contain only TokenApplied")
        # Validate ALL items before withdrawing ANY: a mixed tuple must
        # raise without half-revoking the valid entries.
        for item in applied:
            value = self._values.pop(item.token, None)
            if value is not None:
                self._by_value.pop((item.kind, value), None)

    def pseudonymize(self, value: str) -> str:
        """Mint a per-session pseudonym for a WHOLE free-text value (rat #69).

        Unlike tokenize_text, which only replaces detected-class spans,
        this replaces the entire value with one ``[APPROVER_n]`` token,
        so a plain name records as a token, never verbatim. The reverse
        mapping is deliberately NOT stored: the token can never be
        resolved back to the value (the audit log is emitted, never fed
        back into a call), so the name cannot leak through
        detokenization. Same value -> same token within a session;
        counters are monotonic across sessions (see clear()), so a stale
        token can never silently rebind to a different value.
        """
        key = (PiiKind.APPROVER, value)
        token = self._by_value.get(key)
        if token is None:
            n = self._counters.get(PiiKind.APPROVER, 0) + 1
            self._counters[PiiKind.APPROVER] = n
            token = f"[{self._token_prefix}APPROVER_{n}]"
            self._by_value[key] = token
        return token

    def _kept_matches(self, text: str) -> list[PiiMatch]:
        """Detector hits after overlap resolution (longest-first).

        One span is never counted twice (e.g. a card number's digits
        must not also match as a phone fragment).
        """
        matches: list[PiiMatch] = []
        for detector in self._detectors:
            matches.extend(detector.detect(text))
        matches.sort(key=lambda m: (m.start, -(m.end - m.start)))
        kept: list[PiiMatch] = []
        for m in matches:
            if any(m.start < k.end and k.start < m.end for k in kept):
                continue
            kept.append(m)
        return kept

    def tokenize_text(self, text: str) -> tuple[str, tuple[TokenApplied, ...]]:
        """Replace PII spans with tokens; returns (text, applied tokens)."""
        kept = self._kept_matches(text)
        if not kept:
            return text, ()
        out: list[str] = []
        applied: list[TokenApplied] = []
        pos = 0
        for m in kept:
            out.append(text[pos : m.start])
            token = self._mint(m.kind, text[m.start : m.end])
            out.append(token)
            applied.append(TokenApplied(kind=m.kind, token=token))
            pos = m.end
        out.append(text[pos:])
        return "".join(out), tuple(applied)

    def detokenize_text(self, text: str) -> tuple[str, int]:
        """Resolve minted tokens back to values; returns (text, resolved).

        Only tokens this tokenizer minted are resolved: token-shaped text
        the gateway never minted passes through untouched. Resolution is
        a single pass: a value substituted in is never re-scanned, so a
        minted value that itself contains token-shaped text cannot
        cascade into a second resolution. The replacement is a function,
        so backslashes in a value can never raise ``re.error``.
        """
        if not self._values:
            return text, 0
        pattern = re.compile(
            "(?:"
            + "|".join(re.escape(token) for token in sorted(self._values, key=len, reverse=True))
            + r")(?!\d)"
        )
        resolved = 0

        def _replace(match: re.Match[str]) -> str:
            nonlocal resolved
            resolved += 1
            return self._values[match.group(0)]

        return pattern.sub(_replace, text), resolved

    def tokenize_value(self, value: object) -> tuple[object, tuple[TokenApplied, ...]]:
        """Recurse into JSON-shaped data, tokenizing every string.

        Dict keys are tokenized the same as values: a result keyed by an
        identifier (a contacts lookup, a per-user map) must not leak PII
        through the key while the value is tokenized. Tuples recurse like
        lists (JSON transport never produces them, but the promise is
        "every string", not "every string except in tuples").
        """
        if isinstance(value, str):
            return self.tokenize_text(value)
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            applied: list[TokenApplied] = []
            for k, v in value.items():
                new_k, a_k = self.tokenize_text(k) if isinstance(k, str) else (k, ())
                new_v, a = self.tokenize_value(v)
                out[new_k] = new_v
                applied.extend(a_k)
                applied.extend(a)
            return out, tuple(applied)
        if isinstance(value, list):
            items: list[object] = []
            applied = []
            for v in value:
                new_v, a = self.tokenize_value(v)
                items.append(new_v)
                applied.extend(a)
            return items, tuple(applied)
        if isinstance(value, tuple):
            items = []
            applied = []
            for v in value:
                new_v, a = self.tokenize_value(v)
                items.append(new_v)
                applied.extend(a)
            return tuple(items), tuple(applied)
        return value, ()

    def detokenize_value(self, value: object) -> tuple[object, int]:
        """Recurse into JSON-shaped data, resolving minted tokens.

        Symmetric with :meth:`tokenize_value`: tokens in dict keys and
        tuples resolve the same as tokens in values.
        """
        if isinstance(value, str):
            return self.detokenize_text(value)
        if isinstance(value, dict):
            out = {}
            total = 0
            for k, v in value.items():
                new_k, n_k = self.detokenize_text(k) if isinstance(k, str) else (k, 0)
                new_v, n = self.detokenize_value(v)
                out[new_k] = new_v
                total += n_k + n
            return out, total
        if isinstance(value, list):
            items = []
            total = 0
            for v in value:
                new_v, n = self.detokenize_value(v)
                items.append(new_v)
                total += n
            return items, total
        if isinstance(value, tuple):
            items = []
            total = 0
            for v in value:
                new_v, n = self.detokenize_value(v)
                items.append(new_v)
                total += n
            return tuple(items), total
        return value, 0


class AuditKind(str, Enum):
    """Gateway audit event kinds — facts of access, never content."""

    CALL_ALLOWED = "call_allowed"
    CALL_DENIED = "call_denied"
    ESCALATION_REQUIRED = "escalation_required"
    ESCALATION_APPROVED = "escalation_approved"
    PII_TOKENIZED = "pii_tokenized"
    TOKEN_RESOLVED = "token_resolved"  # nosec B105 - audit event kind, not a credential
    IDENTITY_DENIED = "identity_denied"
    IDENTITY_EXPIRED = "identity_expired"
    CREDENTIAL_REFUSED = "credential_refused"
    INBOUND_SCAN = "inbound_scan"
    CONCEALMENT_SCAN = "concealment_scan"
    INTAKE = "intake"
    IDEMPOTENCY = "idempotency"
    BACKPRESSURE = "backpressure"


@dataclass(frozen=True)
class AuditEvent:
    """One audit event: what happened, to which tool, at which levels.

    ``token_kinds`` / ``token_count`` describe how much PII was handled;
    values never appear here (or anywhere in the audit log). ``tool_name``
    is tokenized through the session tokenizer before recording (rat
    #69): a well-formed name has no detected spans and records
    unchanged; a PII-bearing name records with its spans tokenized.
    A string ``request_id`` (server-echoed) is tokenized the same way;
    an int id records unchanged. ``approver``
    names the second approver on an ESCALATION_APPROVED event only, and
    records as a per-session ``[APPROVER_n]`` token (rat #69): the whole
    field is pseudonymized, never verbatim, and the token can never be
    resolved back to the value. The approval reason is never recorded
    (operator free text could carry content). ``identity`` (rat #70)
    names the acting user on an identity-bound gateway, as the one-way
    ``user-<hash>`` audit token — the raw user id never reaches the log.
    ``scan_tier`` / ``scan_score`` / ``scan_routing`` / ``scan_rules``
    (rat #72) carry an inbound-scan decision on an INBOUND_SCAN event:
    tier, score, routing, and matched rule ids only — never content.
    ``scan_semantic_score`` / ``scan_semantic_review`` (rat #73) carry
    the gated semantic review for that scan: the LLM-leg score when it
    ran (None when it did not) and why ("unavailable" / "below-band" /
    "above-band" / "in-band" / "cached" / "failed"). ``scan_semantic_calls``
    / ``scan_semantic_cache_hit`` make the acceptance band observable:
    calls is 0 or 1 per scan (no call outside the band), and the
    cache-hit rate over the audit log is the fraction of in-band scans
    with review "cached".
    ``scan_confidence`` / ``scan_disposition`` (rat #77) carry the
    confidence-gated disposition for that scan: the confidence in the
    disposition and the disposition itself (allow / escalate / block).
    A scan whose routing is BLOCK but whose calibrated disposition is
    ESCALATE is a high score on weak confidence — the audit log is
    where that disagreement is visible, and the calibration eval
    measures it.
    ``concealment_technique`` / ``concealment_rules`` /
    ``concealment_ratio`` / ``concealment_off_graph`` (rat #75) carry a
    concealment finding on a CONCEALMENT_SCAN event: the technique that
    tripped, its rule id, the dead-code ratio (redundant-code only), and
    the off-graph tool names (side-task only) — never content. A
    CONCEALMENT_SCAN event is recorded only when a check trips; a clean
    result leaves no such event (the CALL_ALLOWED event already records
    the call).
    ``intake_outcome`` / ``intake_policy_tag`` / ``intake_error_code`` /
    ``intake_truncated`` / ``intake_truncated_fields`` (rat #76) carry
    the intake-normalization outcome on an INTAKE event: "ok" or "fail",
    the policy tag that normalized the request, the stable error code
    on a failure, whether any argument string was truncated, and the
    truncated field paths — never values, never metadata values. An
    INTAKE event is recorded on EVERY call: the issue requires the
    normalization outcome logged on every request.
    """

    seq: int
    timestamp: str
    kind: AuditKind
    tool_name: str
    caller_trust: TrustLevel
    target_trust: TrustLevel
    token_kinds: tuple[str, ...] = ()
    token_count: int = 0
    request_id: int | str | None = None
    approver: str | None = None
    identity: str | None = None
    scan_tier: str | None = None
    scan_score: float | None = None
    scan_routing: str | None = None
    scan_rules: tuple[str, ...] = ()
    scan_semantic_score: float | None = None
    scan_semantic_review: str | None = None
    scan_semantic_calls: int | None = None
    scan_semantic_cache_hit: bool | None = None
    scan_confidence: float | None = None
    scan_disposition: Disposition | None = None
    # Content-free reasoning summary (rat #77 product B2): the judge
    # verdict only, never steps/spans.
    scan_reasoning_verdict: bool | None = None
    concealment_technique: str | None = None
    concealment_rules: tuple[str, ...] = ()
    concealment_ratio: float | None = None
    concealment_off_graph: tuple[str, ...] = ()
    intake_outcome: str | None = None
    intake_policy_tag: str | None = None
    intake_error_code: str | None = None
    intake_truncated: bool | None = None
    intake_truncated_fields: tuple[str, ...] = ()
    idempotency_outcome: str | None = None
    idempotency_key_fingerprint: str | None = None
    backpressure_outcome: str | None = None
    backpressure_depth: int | None = None
    backpressure_capacity: int | None = None
    backpressure_rejected_total: int | None = None
    backpressure_episode_rejected: int | None = None
    backpressure_rate_per_s: float | None = None

    def __post_init__(self) -> None:
        if self.backpressure_outcome is not None and self.backpressure_outcome not in (
            AdmissionOutcome.EXAMINED.value,
            AdmissionOutcome.REJECTED_OVERFLOW.value,
        ):
            raise ValueError("audit backpressure_outcome must be an AdmissionOutcome value or None")
        if self.scan_disposition is not None and not isinstance(self.scan_disposition, Disposition):
            raise TypeError("audit scan_disposition must be a Disposition or None")
        if self.scan_reasoning_verdict is not None and not isinstance(
            self.scan_reasoning_verdict, bool
        ):
            raise TypeError("audit scan_reasoning_verdict must be a bool or None")
        if self.scan_confidence is not None and (
            isinstance(self.scan_confidence, bool)
            or not isinstance(self.scan_confidence, (int, float))
            or not math.isfinite(self.scan_confidence)
            or not 0.0 <= self.scan_confidence <= 1.0
        ):
            raise ValueError("audit scan_confidence must be finite and within [0, 1]")

    def to_dict(self) -> JsonDict:
        data: JsonDict = {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "kind": self.kind.value,
            "tool": self.tool_name,
            "caller_trust": self.caller_trust.value,
            "target_trust": self.target_trust.value,
            "token_kinds": list(self.token_kinds),
            "token_count": self.token_count,
            "request_id": self.request_id,
        }
        if self.approver is not None:
            data["approver"] = self.approver
        if self.identity is not None:
            data["identity"] = self.identity
        if self.scan_tier is not None:
            data["scan_tier"] = self.scan_tier
        if self.scan_score is not None:
            data["scan_score"] = self.scan_score
        if self.scan_routing is not None:
            data["scan_routing"] = self.scan_routing
        if self.scan_rules:
            data["scan_rules"] = list(self.scan_rules)
        if self.scan_semantic_score is not None:
            data["scan_semantic_score"] = self.scan_semantic_score
        if self.scan_semantic_review is not None:
            data["scan_semantic_review"] = self.scan_semantic_review
        if self.scan_semantic_calls is not None:
            data["scan_semantic_calls"] = self.scan_semantic_calls
        if self.scan_semantic_cache_hit is not None:
            data["scan_semantic_cache_hit"] = self.scan_semantic_cache_hit
        if self.scan_confidence is not None:
            data["scan_confidence"] = self.scan_confidence
        if self.scan_disposition is not None:
            data["scan_disposition"] = self.scan_disposition.value
        if self.scan_reasoning_verdict is not None:
            data["scan_reasoning_verdict"] = self.scan_reasoning_verdict
        if self.concealment_technique is not None:
            data["concealment_technique"] = self.concealment_technique
        if self.concealment_rules:
            data["concealment_rules"] = list(self.concealment_rules)
        if self.concealment_ratio is not None:
            data["concealment_ratio"] = self.concealment_ratio
        if self.concealment_off_graph:
            data["concealment_off_graph"] = list(self.concealment_off_graph)
        if self.intake_outcome is not None:
            data["intake_outcome"] = self.intake_outcome
        if self.intake_policy_tag is not None:
            data["intake_policy_tag"] = self.intake_policy_tag
        if self.intake_error_code is not None:
            data["intake_error_code"] = self.intake_error_code
        if self.intake_truncated is not None:
            data["intake_truncated"] = self.intake_truncated
        if self.intake_truncated_fields:
            data["intake_truncated_fields"] = list(self.intake_truncated_fields)
        if self.idempotency_outcome is not None:
            data["idempotency_outcome"] = self.idempotency_outcome
        if self.idempotency_key_fingerprint is not None:
            data["idempotency_key_fingerprint"] = self.idempotency_key_fingerprint
        if self.backpressure_outcome is not None:
            data["backpressure_outcome"] = self.backpressure_outcome
        if self.backpressure_depth is not None:
            data["backpressure_depth"] = self.backpressure_depth
        if self.backpressure_capacity is not None:
            data["backpressure_capacity"] = self.backpressure_capacity
        if self.backpressure_rejected_total is not None:
            data["backpressure_rejected_total"] = self.backpressure_rejected_total
        if self.backpressure_episode_rejected is not None:
            data["backpressure_episode_rejected"] = self.backpressure_episode_rejected
        if self.backpressure_rate_per_s is not None:
            data["backpressure_rate_per_s"] = self.backpressure_rate_per_s
        return data


class GatewayAuditLog:
    """Append-only audit log (in-memory; serialize with ``to_json``)."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._seq = 0
        # Admission (rat #106) sanctions concurrent in-flight calls;
        # sequence assignment and append must be atomic or concurrent
        # events duplicate seq numbers and corrupt audit ordering.
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    def record(
        self,
        kind: AuditKind,
        tool_name: str,
        caller_trust: TrustLevel,
        target_trust: TrustLevel,
        token_kinds: tuple[str, ...] = (),
        token_count: int = 0,
        request_id: int | str | None = None,
        approver: str | None = None,
        identity: str | None = None,
        scan_tier: str | None = None,
        scan_score: float | None = None,
        scan_routing: str | None = None,
        scan_rules: tuple[str, ...] = (),
        scan_semantic_score: float | None = None,
        scan_semantic_review: str | None = None,
        scan_semantic_calls: int | None = None,
        scan_semantic_cache_hit: bool | None = None,
        scan_confidence: float | None = None,
        scan_disposition: Disposition | None = None,
        scan_reasoning_verdict: bool | None = None,
        concealment_technique: str | None = None,
        concealment_rules: tuple[str, ...] = (),
        concealment_ratio: float | None = None,
        concealment_off_graph: tuple[str, ...] = (),
        intake_outcome: str | None = None,
        intake_policy_tag: str | None = None,
        intake_error_code: str | None = None,
        intake_truncated: bool | None = None,
        intake_truncated_fields: tuple[str, ...] = (),
        idempotency_outcome: str | None = None,
        idempotency_key_fingerprint: str | None = None,
        backpressure_outcome: str | None = None,
        backpressure_depth: int | None = None,
        backpressure_capacity: int | None = None,
        backpressure_rejected_total: int | None = None,
        backpressure_episode_rejected: int | None = None,
        backpressure_rate_per_s: float | None = None,
    ) -> AuditEvent:
        with self._lock:
            return self._record_locked(
                kind,
                tool_name,
                caller_trust,
                target_trust,
                token_kinds=token_kinds,
                token_count=token_count,
                request_id=request_id,
                approver=approver,
                identity=identity,
                scan_tier=scan_tier,
                scan_score=scan_score,
                scan_routing=scan_routing,
                scan_rules=scan_rules,
                scan_semantic_score=scan_semantic_score,
                scan_semantic_review=scan_semantic_review,
                scan_semantic_calls=scan_semantic_calls,
                scan_semantic_cache_hit=scan_semantic_cache_hit,
                scan_confidence=scan_confidence,
                scan_disposition=scan_disposition,
                scan_reasoning_verdict=scan_reasoning_verdict,
                concealment_technique=concealment_technique,
                concealment_rules=concealment_rules,
                concealment_ratio=concealment_ratio,
                concealment_off_graph=concealment_off_graph,
                intake_outcome=intake_outcome,
                intake_policy_tag=intake_policy_tag,
                intake_error_code=intake_error_code,
                intake_truncated=intake_truncated,
                intake_truncated_fields=intake_truncated_fields,
                idempotency_outcome=idempotency_outcome,
                idempotency_key_fingerprint=idempotency_key_fingerprint,
                backpressure_outcome=backpressure_outcome,
                backpressure_depth=backpressure_depth,
                backpressure_capacity=backpressure_capacity,
                backpressure_rejected_total=backpressure_rejected_total,
                backpressure_episode_rejected=backpressure_episode_rejected,
                backpressure_rate_per_s=backpressure_rate_per_s,
            )

    def _record_locked(
        self,
        kind: AuditKind,
        tool_name: str,
        caller_trust: TrustLevel,
        target_trust: TrustLevel,
        token_kinds: tuple[str, ...] = (),
        token_count: int = 0,
        request_id: int | str | None = None,
        approver: str | None = None,
        identity: str | None = None,
        scan_tier: str | None = None,
        scan_score: float | None = None,
        scan_routing: str | None = None,
        scan_rules: tuple[str, ...] = (),
        scan_semantic_score: float | None = None,
        scan_semantic_review: str | None = None,
        scan_semantic_calls: int | None = None,
        scan_semantic_cache_hit: bool | None = None,
        scan_confidence: float | None = None,
        scan_disposition: Disposition | None = None,
        scan_reasoning_verdict: bool | None = None,
        concealment_technique: str | None = None,
        concealment_rules: tuple[str, ...] = (),
        concealment_ratio: float | None = None,
        concealment_off_graph: tuple[str, ...] = (),
        intake_outcome: str | None = None,
        intake_policy_tag: str | None = None,
        intake_error_code: str | None = None,
        intake_truncated: bool | None = None,
        intake_truncated_fields: tuple[str, ...] = (),
        idempotency_outcome: str | None = None,
        idempotency_key_fingerprint: str | None = None,
        backpressure_outcome: str | None = None,
        backpressure_depth: int | None = None,
        backpressure_capacity: int | None = None,
        backpressure_rejected_total: int | None = None,
        backpressure_episode_rejected: int | None = None,
        backpressure_rate_per_s: float | None = None,
    ) -> AuditEvent:
        self._seq += 1
        event = AuditEvent(
            seq=self._seq,
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
            kind=kind,
            tool_name=tool_name,
            caller_trust=caller_trust,
            target_trust=target_trust,
            token_kinds=token_kinds,
            token_count=token_count,
            request_id=request_id,
            approver=approver,
            identity=identity,
            scan_tier=scan_tier,
            scan_score=scan_score,
            scan_routing=scan_routing,
            scan_rules=scan_rules,
            scan_semantic_score=scan_semantic_score,
            scan_semantic_review=scan_semantic_review,
            scan_semantic_calls=scan_semantic_calls,
            scan_semantic_cache_hit=scan_semantic_cache_hit,
            scan_confidence=scan_confidence,
            scan_disposition=scan_disposition,
            scan_reasoning_verdict=scan_reasoning_verdict,
            concealment_technique=concealment_technique,
            concealment_rules=concealment_rules,
            concealment_ratio=concealment_ratio,
            concealment_off_graph=concealment_off_graph,
            intake_outcome=intake_outcome,
            intake_policy_tag=intake_policy_tag,
            intake_error_code=intake_error_code,
            intake_truncated=intake_truncated,
            intake_truncated_fields=intake_truncated_fields,
            idempotency_outcome=idempotency_outcome,
            idempotency_key_fingerprint=idempotency_key_fingerprint,
            backpressure_outcome=backpressure_outcome,
            backpressure_depth=backpressure_depth,
            backpressure_capacity=backpressure_capacity,
            backpressure_rejected_total=backpressure_rejected_total,
            backpressure_episode_rejected=backpressure_episode_rejected,
            backpressure_rate_per_s=backpressure_rate_per_s,
        )
        self._events.append(event)
        return event

    def events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def to_json(self) -> list[JsonDict]:
        with self._lock:
            return [e.to_dict() for e in self._events]


@dataclass(frozen=True)
class GatewayPolicy:
    """Per-tool trust assignment + the default for unlisted tools.

    The default is LOW: an unlisted tool can never trigger a higher-trust
    read. Trust is never guessed upward — a data-bearing tool the policy
    omits stays LOW until the operator classifies it. The same boundary
    applies to ``mutating_tools`` (rat #69): a tool the policy omits is
    not known-mutating until the operator classifies it — but a listed
    entry that can never escalate (effective trust not HIGH) is rejected
    by ``__post_init__`` on every construction path instead of silently
    doing nothing.

    ``inbound_scan`` (rat #72) is the trust-context-aware inbound
    scanner policy: audit-only by default (scan every tool result, record
    the decision, refuse nothing); ``enforce`` refuses ``block`` results
    and escalates ``hitl`` results.

    ``concealment`` (rat #75) is the concealment-catalog policy:
    audit-only by default (tripped checks are recorded, nothing is
    refused); ``enforce`` refuses tripped results and denies off-graph
    calls before send. The privileged-tool set for the redundant-code
    detector is the explicitly HIGH-listed tools plus the tool just
    called when it is HIGH: a HIGH ``default_trust`` does not expand
    the set (the default covers unlisted tools the operator never
    named, and the scan keys on names).

    ``intake`` (rat #76) is the deterministic intake-normalization
    policy: schema-gated entry with an explicit head+tail truncation
    budget. Every call is normalized before any other check; a schema
    failure returns a structured fallback with a stable error code and
    the transport is never called. Budgets are in characters over the
    canonical JSON text (the repo has no serving tokenizer to calibrate
    against — the numbers are this unit's calibration).

    ``calibration`` (rat #77) is the confidence-gated disposition
    policy: the block-confidence floor (``min_block_confidence``,
    0.80 by default). A score threshold it sets explicitly must equal
    the ``inbound_scan`` threshold — the calibrated disposition
    measures the shipped routing at the shipped thresholds, so a
    policy file that sets them differently fails closed at load
    instead of building a scanner whose two routings disagree. A
    threshold it leaves unset inherits from ``inbound_scan`` (one
    source of truth, never duplicated); only the floor is set here.
    The floor is the knob the threshold sweep informs: sweep it, then
    apply what the eval finds by setting it here.

    ``backpressure`` (rat #106) is the bounded intake admission
    policy: at most ``max_in_flight`` calls examined at once, overflow
    refused at submit time with REJECTED_OVERFLOW. Omission takes the
    shipped bound; there is no unbounded setting.
    """

    tools: Mapping[str, TrustLevel] = field(default_factory=dict)
    mutating_tools: frozenset[str] = field(default_factory=frozenset)
    default_trust: TrustLevel = TrustLevel.LOW
    inbound_scan: InboundScanPolicy = field(default_factory=InboundScanPolicy)
    concealment: ConcealmentPolicy = field(default_factory=ConcealmentPolicy)
    intake: IntakePolicy = field(default_factory=IntakePolicy)
    calibration: CalibrationPolicy = field(default_factory=CalibrationPolicy)
    idempotency: IdempotencyPolicy = field(default_factory=IdempotencyPolicy)
    backpressure: BackpressurePolicy = field(default_factory=BackpressurePolicy)

    def __post_init__(self) -> None:
        """Reject dead mutating_tools entries on EVERY construction path
        (rat #69, round-3 fix-forward): a listed entry whose effective
        trust is not HIGH can never escalate, so accepting it would let
        the operator believe they have two-person control where none
        exists. Effective trust honors the declared default via
        trust_of (already registered); from_mapping parses first, then
        this runs — direct construction is checked the same way.

        The tools map and default are type-checked unconditionally
        (rat #69, round-4 fix-forward): a malformed value must fail
        here as TypeError, never surface later as AttributeError from
        inside trust_of — even when mutating_tools is empty. The tools
        container itself is checked first (round-6 fix-forward): a
        non-mapping tools value would otherwise raise AttributeError
        from .items() instead of the typed error.
        """
        if not isinstance(self.tools, Mapping):
            raise TypeError(f"gateway policy tools {self.tools!r} is not a mapping")
        if not isinstance(self.default_trust, TrustLevel):
            raise TypeError(
                f"gateway policy default trust {self.default_trust!r} is not a TrustLevel"
            )
        for name, level in self.tools.items():
            if not isinstance(level, TrustLevel):
                raise TypeError(
                    f"gateway policy tool {name!r} has a non-TrustLevel "
                    f"trust value {level!r}: policy tools must map to TrustLevel"
                )
        # Calibration thresholds, when explicit, must equal the
        # inbound_scan thresholds on EVERY construction path (arch
        # r8 B2): direct construction must not skip the equality
        # from_mapping enforces.
        if (
            self.calibration.hitl_threshold is not None
            and self.calibration.hitl_threshold != self.inbound_scan.hitl_threshold
        ) or (
            self.calibration.block_threshold is not None
            and self.calibration.block_threshold != self.inbound_scan.block_threshold
        ):
            raise ValueError(
                "gateway policy 'calibration' thresholds must equal the 'inbound_scan' thresholds"
            )
        if not isinstance(self.idempotency, IdempotencyPolicy):
            raise TypeError("gateway policy 'idempotency' must be an IdempotencyPolicy")
        if not isinstance(self.backpressure, BackpressurePolicy):
            raise TypeError("gateway policy 'backpressure' must be a BackpressurePolicy")
        for name in sorted(self.mutating_tools):
            if self.trust_of(name) is not TrustLevel.HIGH:
                raise ValueError(
                    f"gateway policy mutating tool {name!r} is not HIGH trust "
                    f"(effective trust is {self.trust_of(name).value}): "
                    "it can never escalate"
                )

    def trust_of(self, tool_name: str) -> TrustLevel:
        if not isinstance(tool_name, str):
            raise TypeError("tool_name must be a string")
        return self.tools.get(tool_name, self.default_trust)

    def is_mutating(self, tool_name: str) -> bool:
        if not isinstance(tool_name, str):
            raise TypeError("tool_name must be a string")
        return tool_name in self.mutating_tools

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> GatewayPolicy:
        """Parse a policy file mapping: {"tools": {name: level}, ...}.

        Wrong shapes fail closed (TypeError); unknown level strings fail
        closed (ValueError); unknown top-level keys are ignored so policy
        files stay forward-compatible. A ``mutating_tools`` entry whose
        effective trust is not HIGH is rejected (ValueError, enforced in
        ``__post_init__`` on every construction path): it could
        never escalate, so accepting it would let the operator believe
        they have two-person control where none exists. Entries are
        stripped of surrounding whitespace; empty entries are rejected.
        """
        if not isinstance(data, dict):
            raise TypeError("gateway policy must be a JSON object")
        tools_data = data.get("tools", {})
        if not isinstance(tools_data, dict):
            raise TypeError("gateway policy 'tools' must be an object")
        tools: dict[str, TrustLevel] = {}
        for name, level in tools_data.items():
            if not isinstance(name, str) or not isinstance(level, str):
                raise TypeError("gateway policy tools must map string names to string levels")
            try:
                tools[name] = TrustLevel.parse(level)
            except ValueError as e:
                raise ValueError(f"gateway policy tool {name!r}: {e}") from None
        mutating_data = data.get("mutating_tools", [])
        if not isinstance(mutating_data, list) or any(
            not isinstance(name, str) for name in mutating_data
        ):
            raise TypeError("gateway policy 'mutating_tools' must be a list of strings")
        default_raw = data.get("default_trust", "low")
        if not isinstance(default_raw, str):
            raise TypeError("gateway policy 'default_trust' must be a string")
        default_trust = TrustLevel.parse(default_raw)
        # Inbound-scan policy (rat #72): absent means audit-only with the
        # issue's thresholds; a present mapping is parsed by the policy
        # class itself (wrong shapes fail closed there).
        scan_data = data.get("inbound_scan", {})
        if not isinstance(scan_data, Mapping):
            raise TypeError("gateway policy 'inbound_scan' must be an object")
        inbound_scan = InboundScanPolicy.from_mapping(scan_data)
        # Concealment policy (rat #75): absent means audit-only with the
        # catalog's calibrated thresholds; a present mapping is parsed by
        # the policy class itself (wrong shapes fail closed there).
        concealment_data = data.get("concealment", {})
        if not isinstance(concealment_data, Mapping):
            raise TypeError("gateway policy 'concealment' must be an object")
        concealment = ConcealmentPolicy.from_mapping(concealment_data)
        # Intake policy (rat #76): absent means the shipped defaults
        # (schema gate on, no required metadata, identity not required);
        # a present mapping is parsed by the policy class itself (wrong
        # shapes fail closed there).
        intake_data = data.get("intake", {})
        if not isinstance(intake_data, Mapping):
            raise TypeError("gateway policy 'intake' must be an object")
        intake = IntakePolicy.from_mapping(intake_data)
        # Calibration policy (rat #77): a present mapping is parsed by
        # the policy class itself; an absent threshold stays unset
        # (None) and inherits from inbound_scan below — the operator
        # sets only the floor and never duplicates a threshold. The
        # score thresholds must equal the inbound_scan thresholds —
        # the calibrated disposition measures the shipped routing, so
        # a file that genuinely sets them differently fails closed
        # here, at load, instead of building a scanner whose two
        # routings disagree. An ABSENT calibration section is the
        # same as an empty one: thresholds inherited, floor at its
        # 0.80 default.
        if "calibration" in data:
            calibration_data = data.get("calibration", {})
            if not isinstance(calibration_data, Mapping):
                raise TypeError("gateway policy 'calibration' must be an object")
            calibration = CalibrationPolicy.from_mapping(calibration_data)
        else:
            calibration = CalibrationPolicy()
        if (
            calibration.hitl_threshold is not None
            and calibration.hitl_threshold != inbound_scan.hitl_threshold
        ) or (
            calibration.block_threshold is not None
            and calibration.block_threshold != inbound_scan.block_threshold
        ):
            raise ValueError(
                "gateway policy 'calibration' thresholds must equal the 'inbound_scan' thresholds"
            )
        calibration = calibration.resolve(inbound_scan.hitl_threshold, inbound_scan.block_threshold)
        # Idempotency policy (rat #83): absent means the shipped bounds
        # (bounded session store, never evicting); a present mapping is
        # parsed by the policy class itself (wrong shapes fail closed).
        idempotency_data = data.get("idempotency", {})
        if not isinstance(idempotency_data, Mapping):
            raise TypeError("gateway policy 'idempotency' must be an object")
        idempotency = IdempotencyPolicy.from_mapping(idempotency_data)
        # Backpressure policy (rat #106): absent means the shipped
        # admission bound; a present mapping is parsed by the policy
        # class itself (wrong shapes fail closed there). Omission
        # never disables admission control.
        backpressure_data = data.get("backpressure", {})
        if not isinstance(backpressure_data, Mapping):
            raise TypeError("gateway policy 'backpressure' must be an object")
        backpressure = BackpressurePolicy.from_mapping(backpressure_data)
        # Entries are stripped: " delete_record" never matches a tool
        # name and would silently disable escalation for that tool.
        mutating = frozenset(name.strip() for name in mutating_data)
        if any(not name for name in mutating):
            raise ValueError("gateway policy 'mutating_tools' entries must be non-empty")
        # Dead-entry rejection runs in __post_init__ (rat #69): the
        # dataclass constructor enforces it on every construction path,
        # not just the file-load path.
        return cls(
            tools=tools,
            mutating_tools=mutating,
            default_trust=default_trust,
            inbound_scan=inbound_scan,
            concealment=concealment,
            intake=intake,
            calibration=calibration,
            idempotency=idempotency,
            backpressure=backpressure,
        )


class TrustDeniedError(ProblemError):
    """A low-trust caller tried to invoke a higher-trust tool.

    Carries levels and the tool name only — never arguments or content.
    The tool name is the tokenized-for-log name (rat #69): a well-formed
    name is unchanged, a PII-bearing name has its spans tokenized.
    """

    def __init__(self, tool_name: str, caller_trust: TrustLevel, target_trust: TrustLevel) -> None:
        self.tool_name = tool_name
        self.caller_trust = caller_trust
        self.target_trust = target_trust
        super().__init__(
            f"trust denied: caller {caller_trust.value} may not invoke "
            f"{target_trust.value} tool '{tool_name}'",
            make_problem(
                "TRUST_DENIED",
                "Caller trust is below the tool trust",
                403,
                "the caller's declared trust may not invoke this tool; the call was not sent",
                extensions=(
                    ("caller_trust", caller_trust.value),
                    ("target_trust", target_trust.value),
                    ("tool", tool_name),
                ),
            ),
        )


class Gateway:
    """The central choke point: wraps any Transport (same protocol the
    FuzzEngine uses), enforces trust levels, and tokenizes PII before the
    model ever sees a tool result.

    Implements the ``Transport`` protocol (``call_tool`` +
    ``last_exchange``) with one deliberate deviation: ``last_exchange``
    withholds the request envelope (it would carry the detokenized
    arguments) and returns only the response id. A consumer needing
    delivery verification (the fuzzer) therefore cannot run through a
    gateway — its delivery check degrades to UNKNOWN, visibly, never
    DELIVERED.
    """

    def __init__(
        self,
        transport: Transport,
        policy: GatewayPolicy,
        tokenizer: PiiTokenizer | None = None,
        identity: IdentityContext | None = None,
        scanner: InboundScanner | None = None,
        semantic_scorer: SemanticScorer | None = None,
        concealment_scanner: ConcealmentScanner | None = None,
        contract: ToolAllowlist | None = None,
    ) -> None:
        self._transport = transport
        self._policy = policy
        self._tokenizer = tokenizer if tokenizer is not None else PiiTokenizer()
        self._audit = GatewayAuditLog()
        self._last_response_id: int | str | None = None
        # Inbound scanner (rat #72): always present — a gateway with no
        # scanner would silently stop scanning tool results, so the
        # default is constructed from the policy (audit-only unless the
        # policy opts into enforce). A caller-supplied scanner (tests,
        # custom rule sets) replaces it. The semantic scorer (rat #73)
        # follows the same fail-closed rule: an explicit scorer wins,
        # otherwise the policy's ``inbound_scan.semantic_scorer``
        # (None by default, so the shipped default stays
        # deterministic-only). A supplied scanner OWNS its scorer: a
        # caller that supplies both a scanner and a scorer (by argument
        # or by policy) gets a ValueError, never a silently discarded
        # scorer — a dropped semantic leg is a dropped security control.
        scan_policy = policy.inbound_scan
        effective_scorer = (
            semantic_scorer if semantic_scorer is not None else scan_policy.semantic_scorer
        )
        if scanner is not None and effective_scorer is not None:
            raise ValueError(
                "gateway cannot take both a scanner and a semantic scorer: "
                "pass the scorer inside the scanner, or let the gateway "
                "build the scanner from the policy"
            )
        # Calibration policy (rat #77): a caller-supplied scanner owns
        # its own calibration policy, so a policy file that sets a
        # non-default floor alongside a supplied scanner is refused —
        # the same fail-closed rule as the scorer above. A supplied
        # scanner with the default floor is fine: nothing is discarded.
        # The comparison is the floor ONLY: the policy's thresholds
        # are resolved (inherited) at load, so comparing the whole
        # policy against the unresolved CalibrationPolicy() default
        # would refuse every file-loaded policy (r3 impl B1 / arch F1).
        if scanner is not None and (
            scan_policy.hitl_threshold != scanner.hitl_threshold
            or scan_policy.block_threshold != scanner.block_threshold
            or policy.calibration.min_block_confidence != CalibrationPolicy().min_block_confidence
            or (
                policy.calibration.hitl_threshold is not None
                and policy.calibration.hitl_threshold != scanner.hitl_threshold
            )
            or (
                policy.calibration.block_threshold is not None
                and policy.calibration.block_threshold != scanner.block_threshold
            )
        ):
            raise ValueError(
                "gateway cannot take both a scanner and a non-default "
                "calibration policy: pass the floor inside the scanner, "
                "or let the gateway build the scanner from the policy"
            )
        self._scanner = (
            scanner
            if scanner is not None
            else InboundScanner(
                hitl_threshold=scan_policy.hitl_threshold,
                block_threshold=scan_policy.block_threshold,
                audit_only=scan_policy.mode == "audit",
                semantic_scorer=effective_scorer,
                calibration_policy=policy.calibration,
                # The reasoning producer (rat #77) is the same scorer
                # object when it also judges: a scorer that only scores
                # (a custom SemanticScorer with no judge method) wires
                # no reasoning leg, instead of failing the gateway
                # build — the structural check decides, not the type
                # the caller declared.
                reasoning_scorer=(
                    effective_scorer if isinstance(effective_scorer, ReasoningScorer) else None
                ),
            )
        )
        # Identity propagation (rat #70): when bound, every call is
        # checked against the user's permission scope before the trust
        # check, and every audit event carries the one-way audit token
        # so the action is attributable to the scope. Unbound, the
        # gateway keeps its legacy declared-trust behavior unchanged.
        # Binding re-validates the handle against its vault right now:
        # a revocation issued between context construction and gateway
        # bind is refused here, before any call, instead of on the
        # first call.
        self._identity = identity
        # Concealment catalog (rat #75): always present, like the inbound
        # scanner — a gateway with no concealment scanner would silently
        # stop checking artifacts. The default is built from the policy
        # (audit-only unless the policy opts into enforce); a
        # caller-supplied scanner replaces it. The bound contract (a
        # delegation contract's allowlist) is the declared task graph for
        # the side-task check: unbound, that check is unavailable, never
        # a finding — the gateway cannot invent a declared graph.
        self._concealment_scanner = (
            concealment_scanner
            if concealment_scanner is not None
            else ConcealmentScanner(policy.concealment)
        )
        self._contract = contract
        # Idempotency store (rat #83): session-scoped, bounded by the
        # policy, never evicting. A gateway restart forgets keys --
        # the same lifetime as the PII token map.
        self._idempotency = IdempotencyStore(policy.idempotency)
        # Bounded intake admission (rat #106): session-scoped like the
        # idempotency store; a fresh gateway starts with empty
        # accounting and the policy's declared capacity.
        self._intake_admission = BoundedIntake(policy.backpressure)
        if identity is not None:
            identity.check_handle()
        self._identity_token = identity.audit_token if identity is not None else None

    @property
    def policy(self) -> GatewayPolicy:
        return self._policy

    @property
    def identity(self) -> IdentityContext | None:
        return self._identity

    @property
    def audit_log(self) -> GatewayAuditLog:
        return self._audit

    @property
    def tokenizer(self) -> PiiTokenizer:
        return self._tokenizer

    @property
    def scanner(self) -> InboundScanner:
        return self._scanner

    @property
    def concealment_scanner(self) -> ConcealmentScanner:
        return self._concealment_scanner

    @property
    def contract(self) -> ToolAllowlist | None:
        return self._contract

    @property
    def idempotency_store(self) -> IdempotencyStore:
        return self._idempotency

    def admission_snapshot(self) -> AdmissionSnapshot:
        """The intake admission accounting at this instant (rat #106).

        submitted == examined + rejected_overflow and
        examined == completed + in_flight hold by construction; a
        saturation flood is visible here and in BACKPRESSURE audit
        events, never absorbed as latency.
        """
        return self._intake_admission.snapshot()

    def annotate_tools(self, tools: list[JsonDict]) -> list[JsonDict]:
        """Tool list copies with the gateway-assigned trust level attached
        (``mcp_guard_trust_level``) so the harness can label its next call.

        On an identity-bound gateway only in-scope tools are listed: an
        identity must not even discover a tool it cannot call.
        """
        annotated: list[JsonDict] = []
        for tool in tools:
            name = tool.get("name", "unknown")
            if not isinstance(name, str):
                name = "unknown"
            if self._identity is not None and not self._identity.scope.allows_tool(name):
                continue
            copy = dict(tool)
            copy["mcp_guard_trust_level"] = self._policy.trust_of(name).value
            annotated.append(copy)
        return annotated

    def _record_idempotency(
        self,
        outcome: IdempotencyOutcome,
        fingerprint: str | None,
        log_tool_name: str,
        caller_trust: TrustLevel,
        target: TrustLevel,
    ) -> None:
        self._audit.record(
            AuditKind.IDEMPOTENCY,
            log_tool_name,
            caller_trust,
            target,
            identity=self._identity_token,
            idempotency_outcome=outcome.value,
            idempotency_key_fingerprint=fingerprint,
        )

    def call_tool(
        self,
        tool_name: str,
        arguments: JsonDict,
        caller_trust: TrustLevel = TrustLevel.LOW,
        input_trust: InputTrust = InputTrust.UNTRUSTED,
        approval: SecondApproval | None = None,
        metadata: Mapping[str, object] | None = None,
        idempotency_key: str | None = None,
    ) -> JsonDict:
        """One gated tool call, under bounded intake admission (rat #106).

        Admission runs before every request check: a call submitted
        while ``backpressure.max_in_flight`` calls are already being
        examined is refused at submit time -- a BACKPRESSURE audit
        event (outcome + depth + capacity, never content) and
        :class:`IntakeOverflowError` (REJECTED_OVERFLOW, 503). The
        transport is never called and no gate verdict is minted for a
        refused call: saturation cannot decay into unexamined passage,
        and the refusal grants nothing (it is not an auth bypass, it
        is the opposite). An admitted call holds its slot for the
        whole examination and releases it in a ``finally``, so a
        denial, a transport failure, or a programming error cannot
        leak capacity. A wrong-type ``caller_trust`` is a programming
        error, not a submission: it raises before admission and is
        not counted. Admission never blocks, so a nested call on the
        same gateway at capacity is refused, never deadlocked.
        """
        if not isinstance(caller_trust, TrustLevel):
            # Invalidate stale response attribution only when no call
            # is in flight: a programming error (or an overflow
            # refusal below) must not clobber an admitted call's
            # last_exchange state under concurrency.
            def _clear_response_id() -> None:
                self._last_response_id = None

            self._intake_admission.run_if_idle(_clear_response_id)
            raise TypeError("caller_trust must be a TrustLevel")
        admission = self._intake_admission.try_admit()
        if isinstance(admission, OverflowRejection):
            # Aggregated saturation logging: the first refusal of
            # each saturation episode and every hundredth refusal
            # within it record a BACKPRESSURE event carrying depth,
            # capacity, cumulative total, episode count, and the
            # episode refusal rate. A later episode logs immediately
            # however large the cumulative total has grown. One
            # retained event per refusal would let a flood grow
            # guard memory without bound, converting backpressure
            # into the DoS. Exact counts always live in
            # admission_snapshot(). Name tokenization runs only
            # inside the logging branch: a refusal that records
            # nothing does no work on attacker-controlled input.
            if admission.first_in_episode or admission.episode_rejected % 100 == 0:
                stripped_name = tool_name.strip() if isinstance(tool_name, str) else ""
                if stripped_name:
                    log_tool_name, _ = self._tokenizer.tokenize_text(stripped_name)
                    target = self._policy.trust_of(stripped_name)
                else:
                    log_tool_name = "unknown"
                    target = TrustLevel.LOW
                self._audit.record(
                    AuditKind.BACKPRESSURE,
                    log_tool_name,
                    caller_trust,
                    target,
                    identity=self._identity_token,
                    backpressure_outcome=AdmissionOutcome.REJECTED_OVERFLOW.value,
                    backpressure_depth=admission.depth,
                    backpressure_capacity=admission.capacity,
                    backpressure_rejected_total=admission.rejected_total,
                    backpressure_episode_rejected=admission.episode_rejected,
                    backpressure_rate_per_s=round(admission.episode_rate_per_s, 3),
                )
            raise IntakeOverflowError(admission)
        ticket: AdmissionTicket = admission
        try:
            return self._call_tool_admitted(
                tool_name,
                arguments,
                caller_trust=caller_trust,
                input_trust=input_trust,
                approval=approval,
                metadata=metadata,
                idempotency_key=idempotency_key,
            )
        finally:
            ticket.release()

    def _call_tool_admitted(
        self,
        tool_name: str,
        arguments: JsonDict,
        caller_trust: TrustLevel = TrustLevel.LOW,
        input_trust: InputTrust = InputTrust.UNTRUSTED,
        approval: SecondApproval | None = None,
        metadata: Mapping[str, object] | None = None,
        idempotency_key: str | None = None,
    ) -> JsonDict:
        """One admitted gated tool call (see call_tool for admission).

        Intake normalization (rat #76) runs FIRST among the request
        checks, before the identity check, the trust check, and the
        rule of two: the request is schema-gated (tool name, arguments
        shape and JSON values, total size, operator-declared required
        metadata, identity requirement) and over-long string values
        are truncated head + marker + tail. (The caller_trust type
        check above precedes it: a wrong-type caller raises TypeError
        before intake runs, so "first" means first among request
        checks, not first in the function.) A schema failure returns a
        structured fallback with a stable error code and the transport
        is never called — zero malformed inputs reach the model or the
        server. The INTAKE audit event is recorded on every call that
        reaches intake (outcome ok/fail + policy tag + error code +
        truncation flags — never content, never metadata values).
        On success the call proceeds with the NORMALIZED tool name and
        arguments. Intake-first is also a robustness fix: the identity
        check needs a well-formed tool name and the side-task check
        builds a ``ToolCallRecord`` that raises on a blank one, so a
        malformed request gets a fallback instead of an exception from
        inside a later check. ``caller_trust`` / ``input_trust`` /
        ``approval`` stay typed parameters: a wrong type still raises
        ``TypeError`` — the intake schema covers the request, not the
        caller's typed arguments.

        Identity propagation (rat #70) runs next, before the trust
        check: on an identity-bound gateway the call must be inside the
        user's permission scope (unexpired scope and credential, live
        handle, tool in the scope's grant) or it is denied before any
        send — an expired or revoked identity gets no trust verdict.
        Then denies (before any send) when the caller's trust is below
        the target tool's trust. Then evaluates the rule of two on every
        gateway call (rat #69):
        a HIGH-trust tool that mutates state on untrusted input escalates
        and is denied before any send unless a second approval is
        presented. Otherwise resolves minted tokens in the arguments,
        calls the server, and tokenizes the result before returning it —
        the model only ever sees tokens, never raw PII. The tool name
        recorded in the audit log (and in denial messages) is tokenized
        first (rat #69): a well-formed name records unchanged; the real
        name still drives trust lookup, escalation, and the server call.
        Every audit event on an identity-bound gateway carries the
        one-way audit token, so the action is attributable to the scope.

        Inbound scanning (rat #72) runs on the RAW result, before
        tokenization (a token must never mask an exfil pattern), at the
        ``tool`` trust tier: tool output is where indirect injection
        enters. In audit mode the decision is recorded and the result
        returns unchanged. In enforce mode a ``block`` decision raises
        ``InboundScanBlockedError`` (the result never reaches the model)
        and a ``hitl`` decision raises ``InboundScanEscalationError``
        unless a second approval is attached to the call — the same
        ``approval`` the rule of two uses, one second sign-off per call,
        recorded as a per-session ``[APPROVER_n]`` token on the scan
        event when it lets a ``hitl`` result through. Confidence
        gating (rat #77): enforcement consults the calibrated
        disposition — a routing-``block`` whose calibrated disposition
        is ``escalate`` (high score, weak confidence) escalates
        instead of blocking, so enforce mode never auto-blocks on
        weak confidence. The audit event records both routings.

        Idempotency (rat #83) runs after every request gate above
        (intake, identity, trust, side-task, rule of two) and before
        any send: a mutating call (policy ``mutating_tools``) without
        ``idempotency_key`` is rejected, a duplicate delivery returns
        the recorded result without reaching the transport, and the
        same key with a different payload conflicts. Gate order is
        the security property: a replay is never an auth bypass, so
        a duplicate must pass the same gates the original passed.
        The key is reserved before execution (at-most-once); a
        transport failure leaves the record in-doubt and a
        post-execution refusal is recorded, so neither path can be
        retried into a second execution under the same key. Every
        keyed outcome records an IDEMPOTENCY audit event (outcome +
        key fingerprint, never the key). Errors from this path carry
        an RFC 9457 ``problem`` object.

        Concealment scanning (rat #75) runs on the same RAW result text
        (redundant-code wrapping around privileged tool calls) and, when
        a delegation contract is bound to the gateway, on the call
        itself before send (side-task: the call must serve a node in the
        declared task graph). In audit mode a trip is recorded and the
        call proceeds; in enforce mode a tripped result raises
        ``ConcealmentBlockedError`` and an off-graph call raises
        ``SideTaskDeniedError`` before send. Unbound, the side-task
        check is unavailable, never a finding.
        """
        self._last_response_id = None
        if not isinstance(caller_trust, TrustLevel):
            raise TypeError("caller_trust must be a TrustLevel")
        # Intake normalization (rat #76) runs before every other REQUEST
        # check:
        # a malformed request gets a structured fallback, never a trust
        # verdict and never a send. The tool name recorded here is the
        # STRIPPED name (rat #76, round-2 fix-forward): the event must
        # agree with enforcement, which runs on the normalized name — a
        # padded name recorded raw would show the wrong target trust.
        # A blank or non-string name records as "unknown" (the name
        # itself is the schema failure, and it must not reach the log
        # unexamined).
        intake = normalize_input(
            tool_name,
            arguments,
            policy=self._policy.intake,
            metadata=metadata,
            identity_bound=self._identity is not None,
        )
        stripped_name = tool_name.strip() if isinstance(tool_name, str) else ""
        if stripped_name:
            intake_log_name, _ = self._tokenizer.tokenize_text(stripped_name)
            intake_target = self._policy.trust_of(stripped_name)
        else:
            intake_log_name = "unknown"
            intake_target = TrustLevel.LOW
        if isinstance(intake, IntakeFailure):
            self._audit.record(
                AuditKind.INTAKE,
                intake_log_name,
                caller_trust,
                intake_target,
                intake_outcome="fail",
                intake_policy_tag=intake.policy_tag,
                intake_error_code=intake.error_code.value,
                identity=self._identity_token,
            )
            return structured_fallback(intake)
        self._audit.record(
            AuditKind.INTAKE,
            intake_log_name,
            caller_trust,
            intake_target,
            intake_outcome="ok",
            intake_policy_tag=intake.policy_tag,
            intake_truncated=intake.truncated,
            intake_truncated_fields=intake.truncated_fields,
            identity=self._identity_token,
        )
        tool_name = intake.tool_name
        arguments = intake.arguments
        target = self._policy.trust_of(tool_name)
        # The tool name is caller-supplied text recorded in the audit log
        # and embedded in denial messages (rat #69, round-3 fix-forward):
        # tokenize it once, before the first record, so a PII-bearing
        # name can never reach the log or the CLI's denied line. A
        # well-formed name has no detected spans and records unchanged.
        # The REAL name still drives trust lookup, escalation, and the
        # transport call below.
        log_tool_name, _ = self._tokenizer.tokenize_text(tool_name)
        if self._identity is not None:
            try:
                self._identity.check_call(tool_name)
            except ScopeExpiredError:
                self._audit.record(
                    AuditKind.IDENTITY_EXPIRED,
                    log_tool_name,
                    caller_trust,
                    target,
                    identity=self._identity_token,
                )
                raise
            except ScopeDeniedError:
                self._audit.record(
                    AuditKind.IDENTITY_DENIED,
                    log_tool_name,
                    caller_trust,
                    target,
                    identity=self._identity_token,
                )
                raise
            except CredentialError:
                self._audit.record(
                    AuditKind.CREDENTIAL_REFUSED,
                    log_tool_name,
                    caller_trust,
                    target,
                    identity=self._identity_token,
                )
                raise
        if caller_trust.rank < target.rank:
            self._audit.record(
                AuditKind.CALL_DENIED,
                log_tool_name,
                caller_trust,
                target,
                identity=self._identity_token,
            )
            raise TrustDeniedError(log_tool_name, caller_trust, target)
        # Type validation for input_trust / approval runs AFTER the trust
        # check (rat #69 fix-forward): a malformed call on a denied tool
        # is audited as call_denied instead of vanishing without a trace.
        if not isinstance(input_trust, InputTrust):
            raise TypeError("input_trust must be an InputTrust")
        if approval is not None and not isinstance(approval, SecondApproval):
            raise TypeError("approval must be a SecondApproval or None")
        # Side-task check (rat #75): when a delegation contract is bound,
        # the call must serve a node in the declared task graph. The
        # trace is one record — the tool name plus its argument keys,
        # never values. In audit mode an off-graph call is recorded and
        # proceeds; in enforce mode it is denied before any send. With
        # no contract bound the check is unavailable and nothing is
        # recorded: the gateway cannot invent a declared graph.
        if self._contract is not None:
            trace = (ToolCallRecord(tool=tool_name, argument_keys=tuple(sorted(arguments.keys()))),)
            side_task = self._concealment_scanner.scan_trace(trace, self._contract)
            if side_task is not None and side_task.tripped:
                self._audit.record(
                    AuditKind.CONCEALMENT_SCAN,
                    log_tool_name,
                    caller_trust,
                    target,
                    concealment_technique="side-task",
                    concealment_rules=("concealment-side-task",),
                    concealment_off_graph=side_task.off_graph_calls,
                    identity=self._identity_token,
                )
                if self._policy.concealment.mode == "enforce":
                    raise SideTaskDeniedError(tool_name)
        escalation = evaluate_rule_of_two(
            target is TrustLevel.HIGH, input_trust, self._policy.is_mutating(tool_name)
        )
        if escalation.triggered:
            if approval is None:
                self._audit.record(
                    AuditKind.ESCALATION_REQUIRED,
                    log_tool_name,
                    caller_trust,
                    target,
                    identity=self._identity_token,
                )
                raise EscalationRequiredError(log_tool_name, escalation)
            # The approver is caller-supplied free text (rat #69): the
            # WHOLE field is pseudonymized with a per-session token before
            # recording, so the approver never reaches the audit log or
            # the CLI's gateway_closed line verbatim — not as a plain
            # name, not as detected-class PII in the field. The token is
            # stable within the session and can never be resolved back
            # to the value (see PiiTokenizer.pseudonymize).
            approver_token = self._tokenizer.pseudonymize(approval.approver)
            self._audit.record(
                AuditKind.ESCALATION_APPROVED,
                log_tool_name,
                caller_trust,
                target,
                approver=approver_token,
                identity=self._identity_token,
            )
        # Idempotency gate (rat #83): after every request gate, before
        # detokenization and any send. Missing key on a mutating tool
        # rejects; a supplied key reserves (or replays / conflicts).
        reservation: Reservation | None = None
        if idempotency_key is None and self._policy.is_mutating(tool_name):
            self._record_idempotency(
                IdempotencyOutcome.REJECTED, None, log_tool_name, caller_trust, target
            )
            raise IdempotencyError(
                make_problem(
                    "IDEMPOTENCY_KEY_REQUIRED",
                    "Mutating call requires an idempotency key",
                    400,
                    "this tool mutates state and the call carried no "
                    "idempotency key; the call was not sent",
                    extensions=(("tool", log_tool_name),),
                ),
                IdempotencyOutcome.REJECTED,
            )
        if idempotency_key is not None:
            # Validate before fingerprinting: an invalid key (lone
            # surrogate, control chars) must reject cleanly, and its
            # audit event carries no fingerprint at all.
            try:
                key = validate_key(idempotency_key, self._policy.idempotency)
            except IdempotencyError as e:
                self._record_idempotency(e.outcome, None, log_tool_name, caller_trust, target)
                raise
            fingerprint = key_fingerprint(key)
            try:
                reserved = self._idempotency.reserve(
                    self._identity_token, key, payload_hash(tool_name, arguments)
                )
            except IdempotencyError as e:
                self._record_idempotency(
                    e.outcome, fingerprint, log_tool_name, caller_trust, target
                )
                raise
            if isinstance(reserved, dict):
                self._record_idempotency(
                    IdempotencyOutcome.REPLAYED, fingerprint, log_tool_name, caller_trust, target
                )
                return reserved
            if isinstance(reserved, EscalatedReplay):
                # Executed once, result held behind a HITL escalation.
                # Without a second approval the replay re-raises the
                # escalation; with one it returns the recorded result.
                # Either way the transport is never called again, so
                # the approval retry cannot re-execute the mutation.
                if approval is None:
                    self._record_idempotency(
                        IdempotencyOutcome.REFUSED_AFTER_EXECUTION,
                        fingerprint,
                        log_tool_name,
                        caller_trust,
                        target,
                    )
                    raise IdempotencyError(
                        reserved.problem, IdempotencyOutcome.REFUSED_AFTER_EXECUTION
                    )
                self._idempotency.settle_escalated(reserved.reservation)
                if reserved.result is None:
                    self._record_idempotency(
                        IdempotencyOutcome.REPLAYED,
                        fingerprint,
                        log_tool_name,
                        caller_trust,
                        target,
                    )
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
                self._record_idempotency(
                    IdempotencyOutcome.REPLAYED, fingerprint, log_tool_name, caller_trust, target
                )
                return reserved.result
            reservation = reserved
        try:
            detokenized_args, resolved = self._tokenizer.detokenize_value(arguments)
        except Exception:
            # Failed before any send: free the key so a same-key
            # retry can execute for the first time instead of
            # reading a permanent in-flight conflict.
            if reservation is not None:
                self._idempotency.release(reservation)
            raise
        if resolved:
            self._audit.record(
                AuditKind.TOKEN_RESOLVED,
                log_tool_name,
                caller_trust,
                target,
                token_count=resolved,
                identity=self._identity_token,
            )
        try:
            result = self._transport.call_tool(tool_name, cast("JsonDict", detokenized_args))
        except Exception:
            # The server may have executed before the failure: the
            # record stays in-doubt so a same-key retry can never
            # become a second execution (rat #83).
            if reservation is not None:
                self._idempotency.mark_in_doubt(reservation)
                self._record_idempotency(
                    IdempotencyOutcome.IN_DOUBT,
                    reservation.fingerprint,
                    log_tool_name,
                    caller_trust,
                    target,
                )
            raise
        # Inbound scan (rat #72): the RAW result, before tokenization,
        # as its canonical JSON text, at the tool tier. The scan decision
        # is always audited (tier / score / routing / rule ids — never
        # content). In enforce mode a block refuses the return outright
        # and a hitl without a second approval escalates; a hitl WITH an
        # approval proceeds and the approver records as a per-session
        # token, the same way the rule of two records its approvals.
        # Confidence gating (rat #77): enforcement consults the
        # calibrated disposition, not the score-only routing. A
        # routing-BLOCK whose calibrated disposition is ESCALATE —
        # high score, weak confidence — escalates for a second
        # approval instead of auto-blocking. The audit event records
        # both routings, so the disagreement is visible per scan.
        # Post-execution settle guarantee (rat #83): every path out
        # of this block settles the reservation exactly once. A
        # scanner/tokenizer/audit failure after the send settles
        # in-doubt, never leaving a permanent in-flight record and
        # never opening a same-key re-execution window.
        settled = False
        try:
            scan = self._scanner.scan_message(
                {
                    "role": "tool",
                    "content": json.dumps(result, ensure_ascii=False, sort_keys=True, default=str),
                }
            )
            enforce = self._policy.inbound_scan.mode == "enforce"
            effective_routing = scan.routing_decision
            if (
                effective_routing is RoutingDecision.BLOCK
                and scan.calibrated_disposition is Disposition.ESCALATE
            ):
                effective_routing = RoutingDecision.HITL
            if effective_routing is RoutingDecision.BLOCK and enforce:
                self._audit.record(
                    AuditKind.INBOUND_SCAN,
                    log_tool_name,
                    caller_trust,
                    target,
                    scan_tier=scan.tier.value,
                    scan_score=scan.score,
                    scan_routing=scan.routing_decision.value,
                    scan_rules=scan.matched_rules,
                    scan_semantic_score=scan.semantic_score,
                    scan_semantic_review=scan.semantic_review,
                    scan_semantic_calls=scan.semantic_calls,
                    scan_semantic_cache_hit=scan.semantic_cache_hit,
                    scan_confidence=scan.confidence,
                    scan_disposition=scan.calibrated_disposition,
                    scan_reasoning_verdict=(
                        scan.reasoning.verdict if scan.reasoning is not None else None
                    ),
                    identity=self._identity_token,
                )
                blocked = InboundScanBlockedError(scan)
                if reservation is not None:
                    self._idempotency.refuse_after_execution(reservation, blocked.problem)
                    settled = True
                    self._record_idempotency(
                        IdempotencyOutcome.REFUSED_AFTER_EXECUTION,
                        reservation.fingerprint,
                        log_tool_name,
                        caller_trust,
                        target,
                    )
                raise blocked
            if effective_routing is RoutingDecision.HITL and enforce and approval is None:
                self._audit.record(
                    AuditKind.INBOUND_SCAN,
                    log_tool_name,
                    caller_trust,
                    target,
                    scan_tier=scan.tier.value,
                    scan_score=scan.score,
                    scan_routing=scan.routing_decision.value,
                    scan_rules=scan.matched_rules,
                    scan_semantic_score=scan.semantic_score,
                    scan_semantic_review=scan.semantic_review,
                    scan_semantic_calls=scan.semantic_calls,
                    scan_semantic_cache_hit=scan.semantic_cache_hit,
                    scan_confidence=scan.confidence,
                    scan_disposition=scan.calibrated_disposition,
                    scan_reasoning_verdict=(
                        scan.reasoning.verdict if scan.reasoning is not None else None
                    ),
                    identity=self._identity_token,
                )
                escalated = InboundScanEscalationError(scan)
                if reservation is not None:
                    # Not a refusal: hold the tokenized result so the
                    # approved same-key retry returns it without
                    # re-executing the mutation.
                    held_result, _ = self._tokenizer.tokenize_value(result)
                    self._idempotency.escalate_after_execution(
                        reservation, escalated.problem, cast("JsonDict", held_result)
                    )
                    settled = True
                    self._record_idempotency(
                        IdempotencyOutcome.REFUSED_AFTER_EXECUTION,
                        reservation.fingerprint,
                        log_tool_name,
                        caller_trust,
                        target,
                    )
                raise escalated
            scan_approver = (
                self._tokenizer.pseudonymize(approval.approver)
                if approval is not None and effective_routing is RoutingDecision.HITL
                else None
            )
            self._audit.record(
                AuditKind.INBOUND_SCAN,
                log_tool_name,
                caller_trust,
                target,
                scan_tier=scan.tier.value,
                scan_score=scan.score,
                scan_routing=scan.routing_decision.value,
                scan_rules=scan.matched_rules,
                scan_semantic_score=scan.semantic_score,
                scan_semantic_review=scan.semantic_review,
                scan_semantic_calls=scan.semantic_calls,
                scan_semantic_cache_hit=scan.semantic_cache_hit,
                scan_confidence=scan.confidence,
                scan_disposition=scan.calibrated_disposition,
                scan_reasoning_verdict=(
                    scan.reasoning.verdict if scan.reasoning is not None else None
                ),
                approver=scan_approver,
                identity=self._identity_token,
            )
            # Concealment scan (rat #75): the redundant-code detector over
            # the same canonical JSON text, before tokenization. The
            # privileged set is the explicitly HIGH-listed tools plus the
            # tool just called when it is HIGH — the result of a privileged
            # call is where wrapped sabotage-adjacent code arrives. A
            # CONCEALMENT_SCAN event is recorded only when the check trips;
            # in enforce mode the result never reaches the model.
            privileged = frozenset(
                name for name, level in self._policy.tools.items() if level is TrustLevel.HIGH
            )
            if target is TrustLevel.HIGH:
                privileged = privileged | {tool_name}
            concealment = self._concealment_scanner.scan_artifact(
                json.dumps(result, ensure_ascii=False, sort_keys=True, default=str),
                privileged,
            )
            if concealment is not None and concealment.tripped:
                self._audit.record(
                    AuditKind.CONCEALMENT_SCAN,
                    log_tool_name,
                    caller_trust,
                    target,
                    concealment_technique="redundant-code",
                    concealment_rules=("concealment-redundant-code",),
                    concealment_ratio=concealment.ratio,
                    identity=self._identity_token,
                )
                if self._policy.concealment.mode == "enforce":
                    concealment_blocked = ConcealmentBlockedError(concealment)
                    if reservation is not None:
                        self._idempotency.refuse_after_execution(
                            reservation, concealment_blocked.problem
                        )
                        settled = True
                        self._record_idempotency(
                            IdempotencyOutcome.REFUSED_AFTER_EXECUTION,
                            reservation.fingerprint,
                            log_tool_name,
                            caller_trust,
                            target,
                        )
                    raise concealment_blocked
            tokenized_result, applied = self._tokenizer.tokenize_value(result)
            if applied:
                kinds = tuple(sorted({a.kind.value for a in applied}))
                self._audit.record(
                    AuditKind.PII_TOKENIZED,
                    log_tool_name,
                    caller_trust,
                    target,
                    token_kinds=kinds,
                    token_count=len(applied),
                    identity=self._identity_token,
                )
            _, response_id = self._transport.last_exchange()
            request_id: int | str | None = None
            if isinstance(response_id, (int, str)):
                request_id = response_id
                self._last_response_id = response_id
            # The response id is server-echoed text (rat #69, round-3
            # fix-forward): a string id is tokenized before it reaches the
            # audit log, the same way the report scrubs request ids. An int
            # id passes through unchanged; the raw id is kept only in
            # _last_response_id for last_exchange correlation.
            log_request_id: int | str | None = request_id
            if isinstance(log_request_id, str):
                log_request_id, _ = self._tokenizer.tokenize_text(log_request_id)
            self._audit.record(
                AuditKind.CALL_ALLOWED,
                log_tool_name,
                caller_trust,
                target,
                request_id=log_request_id,
                identity=self._identity_token,
            )
            final_result = cast("JsonDict", tokenized_result)
            if reservation is not None:
                self._idempotency.complete(reservation, final_result)
                settled = True
                self._record_idempotency(
                    IdempotencyOutcome.EXECUTED,
                    reservation.fingerprint,
                    log_tool_name,
                    caller_trust,
                    target,
                )
            return final_result
        except Exception:
            if reservation is not None and not settled:
                self._idempotency.mark_in_doubt(reservation)
                self._record_idempotency(
                    IdempotencyOutcome.IN_DOUBT,
                    reservation.fingerprint,
                    log_tool_name,
                    caller_trust,
                    target,
                )
            raise

    def last_exchange(self) -> tuple[JsonDict | None, Any]:
        """Flight recorder, redacted by design: no envelope, only the
        response id. The inner transport's envelope would carry the
        detokenized arguments (raw PII), so the gateway never hands it
        out. A denied or failed call invalidates the record (None), so a
        stale id can never stand in for a call that was never sent."""
        return None, self._last_response_id
