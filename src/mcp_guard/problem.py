"""RFC 9457 problem details for every gateway error response (rat #83).

Source: Perplexity corpus, ``API Design and Contracts SOTA _ July
2026.md`` section 3f -- ADAPTATION. Established: RFC 9457 (which
obsoletes RFC 7807) defines a machine-readable error object with
``type`` / ``title`` / ``status`` / ``detail`` / ``instance`` members
plus extension members, so a client routes on ``type`` (or here, the
``code`` extension) instead of parsing free text. Adaptation: this
repo has no HTTP transport -- the gateway is an in-process choke point
plus a stdin/stdout CLI -- so ``status`` carries HTTP semantics as a
classification (400 malformed, 403 denied, 409 state conflict, 422
payload mismatch), not a wire status line, and ``type`` is a URN under
this project's own namespace instead of an invented https URL.

Contract: every error RESPONSE the gateway path emits -- the intake
structured fallback, every CLI gateway error/denied line, and every
gateway-path exception via its ``problem`` attribute -- carries a
problem object that :func:`parse_problem` accepts. A bare string error
with no problem sibling is a defect; ``tests/test_idempotency.py``
lints the CLI gateway handlers for exactly that shape.

Fail-closed boundary parsing: :func:`parse_problem` rejects anything
that is not a well-formed problem object (missing members, wrong
types, out-of-range status, a ``type`` that is not an absolute URI,
extension members colliding with the reserved names). Detail text
never carries arguments, argument values, idempotency keys, or other
caller content -- codes and field names only, the same rule the audit
log follows.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from .rejection import PolicyCategory, RejectionResponse, reject
from .transport import JsonDict

__all__ = [
    "ProblemDetails",
    "ProblemError",
    "make_problem",
    "parse_problem",
]

_TYPE_PREFIX = "urn:mcp-guard:problem:"
# RFC 9457 section 3.1: "type" is a URI reference identifying the
# problem type; this project mints only absolute URNs under its own
# namespace, and the parser accepts absolute URIs (scheme present).
_ABSOLUTE_URI = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:\S+$")
_RESERVED = frozenset({"type", "title", "status", "detail", "instance", "code"})
_CODE_SHAPE = re.compile(r"^[A-Z][A-Z0-9_]*$")


@dataclass(frozen=True)
class ProblemDetails:
    """One RFC 9457 problem object, validated at construction.

    ``code`` is the stable extension member clients route on (the
    ``type`` URN is derived from it by :func:`make_problem`); the
    remaining extension members ride in ``extensions`` as ordered
    name/value pairs with JSON-scalar values, never content.
    """

    type: str
    title: str
    status: int
    detail: str
    code: str
    instance: str | None = None
    extensions: tuple[tuple[str, str | int | bool], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or not _ABSOLUTE_URI.match(self.type):
            raise ValueError("problem 'type' must be an absolute URI")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("problem 'title' must be a non-empty string")
        if isinstance(self.status, bool) or not isinstance(self.status, int):
            raise TypeError("problem 'status' must be an integer")
        if not 100 <= self.status <= 599:
            raise ValueError("problem 'status' must be within [100, 599]")
        if not isinstance(self.detail, str) or not self.detail.strip():
            raise ValueError("problem 'detail' must be a non-empty string")
        if not isinstance(self.code, str) or not _CODE_SHAPE.match(self.code):
            raise ValueError("problem 'code' must be an UPPER_SNAKE stable code")
        if self.instance is not None and (
            not isinstance(self.instance, str) or not _ABSOLUTE_URI.match(self.instance)
        ):
            raise ValueError("problem 'instance' must be an absolute URI or None")
        seen: set[str] = set()
        for name, value in self.extensions:
            if name in _RESERVED:
                raise ValueError(f"problem extension {name!r} collides with a reserved member")
            if name in seen:
                raise ValueError(f"problem extension {name!r} is duplicated")
            if not isinstance(value, (str, int, bool)):
                raise TypeError(f"problem extension {name!r} must be a JSON scalar")
            seen.add(name)

    def to_dict(self) -> JsonDict:
        """The wire object: RFC 9457 members plus the ``code`` extension."""
        data: JsonDict = {
            "type": self.type,
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
            "code": self.code,
        }
        if self.instance is not None:
            data["instance"] = self.instance
        for name, value in self.extensions:
            data[name] = value
        return data


def make_problem(
    code: str,
    title: str,
    status: int,
    detail: str,
    extensions: tuple[tuple[str, str | int | bool], ...] | None = None,
) -> ProblemDetails:
    """Mint a problem under this project's URN namespace from its code."""
    slug = code.lower().replace("_", "-")
    return ProblemDetails(
        type=f"{_TYPE_PREFIX}{slug}",
        title=title,
        status=status,
        detail=detail,
        code=code,
        extensions=extensions if extensions is not None else (),
    )


def parse_problem(data: Mapping[str, object]) -> ProblemDetails:
    """Parse an untrusted mapping as a problem object, fail-closed.

    Every member is type-checked; unknown extension members must be
    JSON scalars (an object/array extension is refused rather than
    carried unexamined). Raises TypeError/ValueError naming the rule,
    never echoing the offending value.
    """
    if not isinstance(data, Mapping):
        raise TypeError("problem must be an object")
    for member in ("type", "title", "status", "detail", "code"):
        if member not in data:
            raise ValueError(f"problem is missing required member {member!r}")
    type_raw = data["type"]
    title_raw = data["title"]
    status_raw = data["status"]
    detail_raw = data["detail"]
    code_raw = data["code"]
    if not isinstance(type_raw, str):
        raise TypeError("problem 'type' must be a string")
    if not isinstance(title_raw, str):
        raise TypeError("problem 'title' must be a string")
    if isinstance(status_raw, bool) or not isinstance(status_raw, int):
        raise TypeError("problem 'status' must be an integer")
    if not isinstance(detail_raw, str):
        raise TypeError("problem 'detail' must be a string")
    if not isinstance(code_raw, str):
        raise TypeError("problem 'code' must be a string")
    instance: str | None = None
    if "instance" in data:
        instance_raw = data["instance"]
        if not isinstance(instance_raw, str):
            raise TypeError("problem 'instance' must be a string")
        instance = instance_raw
    extensions: list[tuple[str, str | int | bool]] = []
    for name, value in data.items():
        if name in _RESERVED:
            continue
        if not isinstance(name, str) or not name:
            raise ValueError("problem extension names must be non-empty strings")
        if isinstance(value, (str, int, bool)):
            extensions.append((name, value))
        else:
            raise TypeError(f"problem extension {name!r} must be a JSON scalar")
    return ProblemDetails(
        type=type_raw,
        title=title_raw,
        status=status_raw,
        detail=detail_raw,
        code=code_raw,
        instance=instance,
        extensions=tuple(sorted(extensions)),
    )


def _rejection_category(code: str) -> PolicyCategory:
    """Policy category for a denial code (rat #92).

    Scan and concealment blocks are prompt-injection class; trust and
    server denials are untrusted-tool class; identity, scope, and
    side-task denials are plain policy violations. The category is
    derived from the code alone, never from caller content.
    """
    if code.startswith(("INBOUND_SCAN", "CONCEALMENT")):
        return PolicyCategory.PROMPT_INJECTION
    if code.startswith(("TRUST", "SERVER")):
        return PolicyCategory.UNTRUSTED_TOOL
    return PolicyCategory.POLICY_VIOLATION


class ProblemError(Exception):
    """Base for gateway-path errors: the message plus its problem object.

    Subclasses keep their existing names, attributes, and messages;
    ``problem`` is the machine-readable form of the same refusal, safe
    to serialize (codes and field names only, never content).

    Denials (status 403) also carry ``rejection``: the rat #92
    contract response citing the problem code as the fired rule, so
    every block surface that serializes a denial can emit a refusal
    that cites its rule and leaks zero evidence. Non-denial errors
    and escalations carry ``rejection = None``: a malformed request
    is not a policy block, and an escalated call may still proceed
    with a second approval; neither must be dressed up as a block.
    """

    def __init__(self, message: str, problem: ProblemDetails) -> None:
        self.problem = problem
        # Escalation is not a block: the call may proceed with a
        # second approval, so it carries no rejection refusal.
        self.rejection: RejectionResponse | None = (
            reject(problem.code, _rejection_category(problem.code))
            if problem.status == 403 and "ESCALATION" not in problem.code
            else None
        )
        super().__init__(message)
