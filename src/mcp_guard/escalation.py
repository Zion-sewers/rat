"""Rule-of-two escalation + output PII scrubbing (rat #69).

Source: claude-setup security-compliance-office persona + pii-scrubber
skill (catalog A.3): "Rule of Two for sensitive tool + untrusted input +
state mutation" and "PII pseudonymization before reports, commits, evals,
or model calls."

Two enforcement points:

1. Rule of two, evaluated inside ``Gateway.call_tool`` on every
   GATEWAY tool call: a call triggers escalation exactly when all
   three factors hold (sensitive tool + untrusted input + state
   mutation). An escalated call without a second approval is DENIED
   before any send — detection
   without blocking is not protection. With a second approval it
   proceeds and the approval is audited.
2. Output scrubbing, at the report emit boundary (``FuzzReport``
   formatters): every emitted string is passed through the rat #66
   ``PiiTokenizer`` first, so no raw structured PII of the detected
   classes reaches any report (names and bare 9-digit national IDs
   excepted). Scrubbing is emit-only: in-memory
   results stay raw so ``verify_counts`` keeps recomputing from
   unmodified data. Scope: the gateway path only for the rule of two.
   The fuzzer is the audit path and does NOT run through the gateway
   (tokenized responses would break reflection classification), so
   fuzz probes are exempt from the rule — stated as a boundary in
   the spec, not hidden.

Deliberate boundaries (not hidden):
- Sensitive means HIGH trust: the policy's own sensitive tier. A MEDIUM
  tool that mutates on untrusted input does NOT escalate; an operator
  that wants it escalated classifies the tool HIGH. There is no
  separate mutation-sensitivity knob: raising a MEDIUM mutator to HIGH
  also denies LOW callers outright instead of escalating them.
- Input trust is caller-DECLARED (MCP carries no provenance channel);
  the default is UNTRUSTED, so escalation requires an explicit false
  claim, never an omission.
- The gateway cannot authenticate the second approver (same
  declared-identity boundary as caller trust). ``SecondApproval`` proves
  a second sign-off object was presented and records its approver; it
  does not prove who the approver is. The approver value is replaced
  with a per-session ``[APPROVER_n]`` token before recording, so the
  approver never reaches the audit log verbatim — not as a plain name,
  not as detected-class PII in the field — and the token can never be
  resolved back to the value. Residual risk, stated plainly:
  a caller that can forge ``caller_trust`` can equally forge
  ``approval`` and ``input_trust`` in the same request. The control
  stops accidental or omitted second sign-off and creates an audit
  trail; it does not enforce two distinct humans. The harness owns
  obtaining approval from a distinct principal out of band and must
  never attach caller-supplied approval.
- A tool the policy omits is not known-mutating (same boundary as
  trust: the policy must classify; omission stays LOW / non-mutating
  until classified). Malformed policy shapes fail closed; omission
  silently disables escalation for that tool — the gateway cannot tell
  a HIGH read-only tool from a HIGH mutating tool the operator forgot
  to list. A ``mutating_tools`` entry that can never escalate (its
  effective trust is not HIGH) is rejected at policy load instead.
- The scrubber is the layer-1 regex detector: structured PII only
  (email, phone incl. +972 Israeli mobiles, SSN, Luhn cards, API-key
  shapes). Names need the layer-2 NLP ``Detector`` seam, which stays
  open. A bare 9-digit run is NOT treated as a national ID: the source
  conditions that pattern on column context (``id_number`` / ``tz`` /
  ``teudat``) the free-text detector lacks. So "no raw PII reaches a
  report" holds for the detected classes only — names and bare 9-digit
  IDs excepted.
- Rat never commits or uploads evals, so the issue's "before reports,
  commits, evals, model calls" maps to rat as: reports (formatters) +
  model calls (gateway tokenization, rat #66). Commits/evals are out of
  rat's scope.
- The scrubber mapping lives in memory only (one fresh tokenizer per
  emit) and is never serialized: tokens are deterministic within one
  report, like the source's sha-based pseudonyms, and values are never
  recoverable from the emitted report.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from .problem import ProblemError, make_problem

if TYPE_CHECKING:
    from .gateway import PiiTokenizer

__all__ = [
    "Escalation",
    "EscalationRequiredError",
    "InputTrust",
    "SecondApproval",
    "evaluate_rule_of_two",
    "redact_command_args",
    "redact_command_text",
    "scrub_for_output",
]


class InputTrust(str, Enum):
    """Provenance of a tool call's arguments, as declared by the caller."""

    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"

    @classmethod
    def parse(cls, value: str) -> InputTrust:
        """Parse a request/policy input-trust string.

        Case-insensitive: "Trusted" and "trusted" are the same claim.
        A non-string raises ValueError, never AttributeError: a direct
        caller passing the wrong type gets a diagnosable rejection. The
        rejected value is never echoed (rat #69, round-4 fix-forward):
        it is caller-supplied free text, and the CLI prints this error
        to stdout — only the valid levels are named.
        """
        if not isinstance(value, str):
            raise ValueError(  # noqa: TRY004 - parse failures are ValueError by contract, like TrustLevel.parse; the CLI catches ValueError
                "unknown input trust: expected one of trusted, untrusted"
            )
        try:
            return cls(value.strip().lower())
        except ValueError:
            raise ValueError("unknown input trust: expected one of trusted, untrusted") from None


@dataclass(frozen=True)
class SecondApproval:
    """The second principal's sign-off for an escalated call.

    Both fields are required and non-empty: an approval with no approver
    or no reason is not a second pair of eyes, it is a skipped check.
    """

    approver: str
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.approver, str) or not self.approver.strip():
            raise ValueError("second approval needs a non-empty approver")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("second approval needs a non-empty reason")


@dataclass(frozen=True)
class Escalation:
    """The rule-of-two decision for one call: the three factors + verdict."""

    triggered: bool
    reasons: tuple[str, ...] = ()
    sensitive: bool = False
    untrusted_input: bool = False
    mutating: bool = False


def evaluate_rule_of_two(
    sensitive: bool,
    input_trust: InputTrust,
    is_mutating: bool,
) -> Escalation:
    """Pure rule-of-two evaluation: sensitive + untrusted + mutating.

    ``sensitive`` is a plain bool (the caller maps its trust tier to it)
    so this module has no dependency on the gateway's ``TrustLevel``.
    Mistyped inputs raise TypeError instead of silently evaluating to
    "no escalation": a security predicate must never fail open on a
    wrong type. In particular a plain string ``"untrusted"`` is NOT
    accepted as the ``InputTrust.UNTRUSTED`` member — the caller must
    pass the enum (``Gateway.call_tool`` enforces this first).
    """
    if not isinstance(sensitive, bool):
        raise TypeError("sensitive must be a bool")
    if not isinstance(input_trust, InputTrust):
        raise TypeError("input_trust must be an InputTrust")
    if not isinstance(is_mutating, bool):
        raise TypeError("is_mutating must be a bool")
    untrusted = input_trust is InputTrust.UNTRUSTED
    reasons: list[str] = []
    if sensitive:
        reasons.append("sensitive tool (high trust)")
    if untrusted:
        reasons.append("untrusted input")
    if is_mutating:
        reasons.append("state mutation")
    triggered = sensitive and untrusted and is_mutating
    return Escalation(
        triggered=triggered,
        reasons=tuple(reasons),
        sensitive=sensitive,
        untrusted_input=untrusted,
        mutating=is_mutating,
    )


class EscalationRequiredError(ProblemError):
    """An escalated call was attempted without a second approval.

    Carries the tool name and the fired reasons only — never arguments
    or content. The call was never sent. The tool name is the
    tokenized-for-log name (rat #69): a well-formed name is unchanged,
    a PII-bearing name has its spans tokenized.
    """

    def __init__(self, tool_name: str, escalation: Escalation) -> None:
        self.tool_name = tool_name
        self.escalation = escalation
        super().__init__(
            f"escalation required: '{tool_name}' needs a second approval "
            f"({'; '.join(escalation.reasons)}); attach "
            '{"approval": {"approver": <name>, "reason": <why>}} to the request',
            make_problem(
                "ESCALATION_REQUIRED",
                "Second approval required",
                403,
                "a sensitive mutating call on untrusted input needs a "
                "second approval; the call was not sent",
                extensions=(
                    ("reasons", ",".join(escalation.reasons)),
                    ("tool", tool_name),
                ),
            ),
        )


def scrub_for_output(value: object, tokenizer: PiiTokenizer) -> object:
    """Pseudonymize structured PII out of JSON-shaped data for output.

    Thin wrapper over ``PiiTokenizer.tokenize_value``: every string is
    scanned, PII spans become deterministic per-value tokens, and the
    mapping stays in the tokenizer's memory only (never serialized).
    Non-string values pass through untouched.
    """
    scrubbed, _applied = tokenizer.tokenize_value(value)
    return scrubbed


# --- Command-line secret redaction (rat #135) -------------------------------
#
# The PII tokenizer above only catches known secret SHAPES (sk-..., AKIA...,
# ghp_...). An arbitrary credential passed as a server argument
# (``--api-key <value>``, ``API_TOKEN=<value>``) has no shape, so it survived
# into the stderr startup log and every report format. The redactors below
# are name-driven instead: when an argument NAME says the value is a secret,
# the value is replaced regardless of shape. Names are matched by segment so
# ``--token-count`` and ``TOKEN_COUNT=`` (a count, not a credential) stay
# readable, while ``--access-token`` and ``MY_API_KEY=`` do not.

REDACTED = "<redacted>"

# Segments that mark a secret wherever they appear in a name
# (``client-secret``, ``SECRET_VALUE``, ``db-password``).
_STRONG_SECRET_SEGMENTS = frozenset(
    {"secret", "password", "passwd", "credential", "credentials", "authorization"}
)
# Segments that mark a secret only as the final segment
# (``api-key``, ``access-token``), so ``--key-file`` (a path) and
# ``--token-count`` (a number) are not over-redacted.
_FINAL_SECRET_SEGMENTS = frozenset({"key", "token", "auth", "cookie", "session"})
# Joined single-segment names with no separator to split on.
_JOINED_SECRET_NAMES = frozenset({"apikey", "accesstoken", "authtoken", "refreshtoken", "bearer"})
# Flags whose value is an HTTP header line; the header NAME inside the
# value decides (``Authorization: ...``, ``X-Api-Key: ...``).
_HEADER_FLAGS = frozenset({"-H", "--header"})


def _is_header_flag(flag: str) -> bool:
    """Header flag test, case-sensitive for -H: -h is help/host in
    many servers, and treating it as a header flag would swallow
    the next token (possibly --api-key) as a header value."""
    return flag in _HEADER_FLAGS or flag.lower() == "--header"


# Known secret shapes, for values with no telling name around them.
_SECRET_SHAPE = re.compile(
    r"sk[-][A-Za-z0-9_-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github[_]pat[_][A-Za-z0-9_]{20,}"
    r"|xox[baprs][-][A-Za-z0-9-]{10,}"
    r"|glpat[-][A-Za-z0-9_-]{16,}"
    r"|AIza[A-Za-z0-9_-]{30,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
)
# scheme://userinfo@host -- the userinfo may itself be a token.
_URL_USERINFO = re.compile(r"(://)[^/@\s]+@")
# Authorization scheme values anywhere in a token.
_AUTH_SCHEME = re.compile(r"\b(Bearer|Basic)\s+\S+", re.IGNORECASE)
# NAME=value at the start of a token (env-style assignment).
_ASSIGNMENT = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
# Header-Name: value at the start of a token.
_HEADER_LINE = re.compile(r"^([A-Za-z][A-Za-z0-9-]*):\s*(.*)$", re.DOTALL)
# URL query/fragment parameter: ?api_key=<value>&...
_QUERY_PARAM = re.compile(r"([?&#;])([A-Za-z][A-Za-z0-9_-]*)=([^&#;\s]+)")
# JSON config blob member: {"api_key": "<value>"}
_JSON_MEMBER = re.compile(r"""(["'])([A-Za-z][A-Za-z0-9_-]*)\1(\s*:\s*)(["'])[^"']*\4""")


def _redact_query_param(match: re.Match[str]) -> str:
    if _name_is_secret(match.group(2)):
        return f"{match.group(1)}{match.group(2)}={REDACTED}"
    return match.group(0)


def _redact_json_member(match: re.Match[str]) -> str:
    if _name_is_secret(match.group(2)):
        name = f"{match.group(1)}{match.group(2)}{match.group(1)}"
        return f"{name}{match.group(3)}{match.group(4)}{REDACTED}{match.group(4)}"
    return match.group(0)


_CAMEL_SEGMENT = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+")


def _name_is_secret(name: str) -> bool:
    """Does this flag/env/header name say its value is a credential?

    Segments split on ``-``/``_`` and camelCase boundaries, so
    ``clientSecret`` and ``privateKey`` match like ``client-secret`` and
    ``private-key``. A trailing ``value``/``id`` segment does not dilute
    an earlier secret segment (``TOKEN_VALUE``, ``--session-id``), while
    ``--token-count`` and ``--key-file`` stay readable.
    """
    stripped = name.strip().lstrip("-")
    if stripped.lower() in _JOINED_SECRET_NAMES:
        return True
    segments = [
        seg.lower() for part in re.split(r"[-_]", stripped) for seg in _CAMEL_SEGMENT.findall(part)
    ]
    if not segments:
        return False
    if any(seg in _STRONG_SECRET_SEGMENTS for seg in segments):
        return True
    if segments[-1] in _FINAL_SECRET_SEGMENTS:
        return True
    return (
        len(segments) > 1
        and segments[-1] in {"value", "id"}
        and any(seg in _FINAL_SECRET_SEGMENTS for seg in segments[:-1])
    )


_AUTH_SCHEMES = frozenset({"bearer", "basic"})


def _ends_with_auth_scheme(value: str) -> bool:
    """True when a value is, or ends with, a bare Bearer/Basic scheme
    whose credential is the NEXT token (``--authorization Bearer <tok>``,
    ``Authorization=Bearer <tok>``)."""
    lowered = value.strip().lower()
    return lowered in _AUTH_SCHEMES or lowered.endswith(
        (" bearer", " basic", ":bearer", ":basic", "=bearer", "=basic")
    )


def _header_value_pending(text: str) -> bool:
    """True when ``text`` is a sensitive header line with no credential
    yet (``Authorization:``, ``X-Api-Key: Bearer``): the credential is
    the next token."""
    header = _HEADER_LINE.match(text.strip())
    if not header or not _name_is_secret(header.group(1)):
        return False
    value = header.group(2).strip().lower()
    return value == "" or value in _AUTH_SCHEMES


def _redact_token_text(token: str) -> str:
    return _redact_token_text_at_depth(token, 0)


def _redact_token_text_at_depth(token: str, _depth: int) -> str:
    """Redact secret material inside one argument token.

    Covers env-style assignments (``API_KEY=<value>``), sensitive header
    lines (``X-Api-Key: <value>``), URL userinfo, Bearer/Basic values,
    and known secret shapes. Anything else passes through unchanged, so
    provenance still identifies the target.
    """
    assignment = _ASSIGNMENT.match(token)
    if assignment and _name_is_secret(assignment.group(1)):
        return f"{assignment.group(1)}={REDACTED}"
    if assignment and _ASSIGNMENT.match(assignment.group(2)):
        # Nested assignment (--env=API_KEY=<value>, env=API_KEY=<value>):
        # the outer name is innocent, the inner one decides. Depth-capped;
        # past the cap the whole value is redacted (fail closed) rather
        # than recursing on adversarial nesting.
        if _depth >= 8:
            return f"{assignment.group(1)}={REDACTED}"
        inner = _redact_token_text_at_depth(assignment.group(2), _depth + 1)
        return f"{assignment.group(1)}={inner}"
    header = _HEADER_LINE.match(token)
    if header and _name_is_secret(header.group(1)):
        return f"{header.group(1)}: {REDACTED}"
    token = _QUERY_PARAM.sub(_redact_query_param, token)
    token = _JSON_MEMBER.sub(_redact_json_member, token)
    token = _URL_USERINFO.sub(rf"\g<1>{REDACTED}@", token)
    token = _AUTH_SCHEME.sub(rf"\g<1> {REDACTED}", token)
    return _SECRET_SHAPE.sub(REDACTED, token)


def redact_command_args(argv: Sequence[str]) -> list[str]:
    """Redact secret-bearing values from an argv list (rat #135).

    Name-driven: a flag whose name marks a secret (``--api-key``,
    ``--token``, ``--password``, ``--client-secret`` ...) has its value
    replaced, in both ``--flag value`` and ``--flag=value`` forms. The
    value is replaced even when it looks like another flag: failing
    closed costs one provenance token, failing open leaks a credential.
    A quoted value that spans tokens in a joined command string keeps
    redacting until its closing quote. Header flags (``-H``/``--header``)
    redact only when the header name is sensitive. Every other token
    passes through ``_redact_token_text``.
    """
    if isinstance(argv, (str, bytes)):
        # str satisfies Sequence[str] for the type checker but iterates
        # character by character here, which would fail open on a joined
        # command string. Refuse it; redact_command_text is that API.
        raise TypeError(
            "redact_command_args takes an argv sequence, not a joined "
            "command string; use redact_command_text"
        )
    redacted: list[str] = []
    expect_secret = False
    expect_header = False
    pending_name = False
    open_quote = ""
    for token in argv:
        if open_quote:
            redacted.append(REDACTED)
            if token.endswith(open_quote):
                open_quote = ""
            continue
        if expect_secret:
            if token.lower() in _AUTH_SCHEMES:
                # --authorization Bearer <credential>: the scheme is not
                # the secret; the credential is the next token.
                redacted.append(token)
                continue
            redacted.append(REDACTED)
            expect_secret = False
            if len(token) > 1 and token[0] in "\"'" and not token.endswith(token[0]):
                open_quote = token[0]
            continue
        if expect_header:
            redacted.append(_redact_token_text(token))
            expect_header = False
            if _ends_with_auth_scheme(token) or _header_value_pending(token):
                expect_secret = True
            continue
        if pending_name:
            pending_name = False
            if token == "=":  # nosec B105 - separator comparison, not a credential
                redacted.append(token)
                expect_secret = True
                continue
        if token.lower() in ("bearer", "basic"):
            redacted.append(token)
            expect_secret = True
            continue
        if token.startswith("-") and token not in ("-", "--"):
            flag, eq, _value = token.partition("=")
            if eq and _name_is_secret(flag):
                if _value == "" or _ends_with_auth_scheme(_value):
                    redacted.append(token)
                    expect_secret = True
                else:
                    redacted.append(f"{flag}={REDACTED}")
                continue
            flag_c, colon, _colon_value = token.partition(":")
            if colon and _name_is_secret(flag_c):
                if _colon_value.strip() == "" or _ends_with_auth_scheme(_colon_value):
                    redacted.append(token)
                    expect_secret = True
                else:
                    redacted.append(f"{flag_c}:{REDACTED}")
                continue
            if eq and not _is_header_flag(flag):
                redacted.append(f"{flag}={_redact_token_text(_value)}")
                if _ends_with_auth_scheme(_value):
                    expect_secret = True
                continue
            if colon and not eq:
                redacted.append(f"{flag_c}:{_redact_token_text(_colon_value)}")
                if _ends_with_auth_scheme(_colon_value):
                    expect_secret = True
                continue
            if not eq and _name_is_secret(token):
                redacted.append(token)
                expect_secret = True
                continue
            if not eq and _is_header_flag(token):
                redacted.append(token)
                expect_header = True
                continue
            if eq and _is_header_flag(flag):
                redacted.append(f"{flag}={_redact_token_text(_value)}")
                if _ends_with_auth_scheme(_value) or _header_value_pending(_value):
                    expect_secret = True
                continue
        if token.startswith("-H") and len(token) > 2:
            combined = token[2:].lstrip("=")
            redacted.append("-H" + _redact_token_text(combined))
            if _ends_with_auth_scheme(combined) or _header_value_pending(combined):
                expect_secret = True
            continue
        assignment = _ASSIGNMENT.match(token)
        if (
            assignment
            and _name_is_secret(assignment.group(1))
            and (assignment.group(2) == "" or _ends_with_auth_scheme(assignment.group(2)))
        ):
            redacted.append(token)
            expect_secret = True
            continue
        if _header_value_pending(token):
            redacted.append(_redact_token_text(token))
            expect_secret = True
            continue
        candidate = bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token))
        pending_name = candidate and _name_is_secret(token) and ("_" in token or token.isupper())
        redacted.append(_redact_token_text(token))
    return redacted


def redact_command_text(command: str) -> str:
    """Redact secrets from a joined command string (rat #135).

    The report boundary holds the command as one string, so token
    boundaries come from whitespace; spacing is preserved exactly and
    non-secret arguments stay readable for provenance. A secret value
    containing spaces is only partially recoverable from a joined
    string, which is why the CLI log path redacts at argv level; this
    is the defense-in-depth pass for every report emit.
    """
    parts = re.split(r"(\s+)", command)
    tokens = [part for part in parts if part and not part.isspace()]
    redacted = iter(redact_command_args(tokens))
    return "".join(part if part.isspace() else next(redacted) for part in parts if part)
