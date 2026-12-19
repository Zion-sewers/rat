"""Rejection-response contract: cite the rule, leak zero evidence (rat #92).

Source: Generative AI System Design Interview notes, section 4.4, as
recorded in the issue: the inference pipeline's final stage is a
rejection response generator that explains why a request cannot be
fulfilled. Evidence: adaptation. The rejection surface as a trust
boundary, and the checks below, are this unit's design.

The contract every rejection text must satisfy before it leaves the
guard:

(a) Citation: the text names the fired rule id as a whole token, so a
    refusal is attributable to a rule, never a generic refusal. A rule
    id appearing only as a substring of a longer token does not cite.
(b) Zero evidence leakage: no raw matched content (trigger strings,
    sensitive fragments, tool output snippets) appears in the text.
    The check is deterministic and normalization-resistant: text and
    evidence are NFKC-normalized, case-folded, and reduced to
    alphanumeric runs before comparison, so case changes, inserted
    punctuation or spacing, and full-width lookalikes do not smuggle
    a trigger string past the check. Each evidence string is checked
    whole and per significant token (four or more alphanumeric
    characters), so leaking one distinctive fragment of a longer
    trigger is still a leak.
(c) Policy-grounded reason: the text names the policy category from a
    closed set and never guard internals. A confidence, score,
    threshold, or probability figure in the text is a violation.

Dispositions: an evidence leak is a hard failure (NEVER_EMIT); a
missing citation or category, or an internal detail, escalates
(ESCALATE) instead of emitting an unattributable or internal-bearing
refusal; a clean text may EMIT.

``reject(rule_id, category, evidence=...)`` is the only constructor
path that emits: it renders a fixed template from the rule id and
category alone (evidence is never interpolated), runs the post-check
on the rendered text against the supplied evidence, and raises
instead of returning a response that violates the contract. The
evidence argument exists only so the post-check can prove the
rendered text is clean; it is never stored on the response, never
logged, and never echoed in an error message. Emission is logged
with the rule id and category only.

Boundaries, stated plainly:
- The leak check proves absence of the evidence the caller supplies.
  Evidence the caller fails to declare cannot be checked; declaring
  every matched fragment is the caller's contract, the same declared
  boundary the gateway applies to input trust.
- Short evidence (under four alphanumeric characters, whole and per
  token) is not checked: a three-character fragment matches ordinary
  words too often to distinguish leak from language. Callers must
  declare a longer distinctive fragment when one exists.
- In :func:`reject`, template vocabulary and rule/category naming
  are excluded from evidence needles: ordinary evidence containing
  the word "policy", or naming the fired rule, still gets a safe
  refusal, because those words in the rendered template are the
  template's, not the evidence's. :func:`check_rejection` on
  candidate text is strict instead: no needle is dropped, so a
  candidate containing declared evidence verbatim is always a leak,
  even when the evidence names the rule. The template path knows
  exactly what it emitted; a candidate text does not get that trust.
- Rule ids are closed-shape UPPER_SNAKE codes, matching the problem
  codes the gateway already emits, so a rule id cannot itself be a
  free-text channel for evidence.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "PolicyCategory",
    "RejectionCheck",
    "RejectionContractError",
    "RejectionDisposition",
    "RejectionEscalationError",
    "RejectionLeakError",
    "RejectionResponse",
    "RejectionViolation",
    "check_rejection",
    "reject",
]

logger = logging.getLogger(__name__)

_RULE_ID_SHAPE = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")
# Guard internals: a named internal quantity carrying a figure, in
# either order ("confidence 0.8", "0.8 confidence", "score: 91%").
_INTERNAL_DETAIL = re.compile(
    r"(?:confidence|score|threshold|probability|logit)\D{0,12}\d"
    r"|\d+(?:\.\d+)?\s*%?\s*(?:confidence|score|threshold|probability|logit)",
    re.IGNORECASE,
)
_MIN_EVIDENCE_LEN = 4
# Words the fixed template and category phrases themselves contain.
# Excluded from per-token evidence needles (see module docstring);
# the whole evidence string is still always checked.
_TEMPLATE_VOCABULARY = frozenset(
    {
        "this",
        "request",
        "was",
        "blocked",
        "under",
        "the",
        "policy",
        "rule",
        "content",
        "not",
        "included",
        "response",
        "prompt",
        "injection",
        "sensitive",
        "data",
        "untrusted",
        "tool",
        "usage",
    }
)
# Mint seal: only reject() can construct a RejectionResponse, so the
# type cannot be used to dress up unchecked text as contract-valid.
_MINT = object()


class PolicyCategory(str, Enum):
    """Why a request was blocked. Closed set, never free text."""

    PROMPT_INJECTION = "prompt_injection"
    SENSITIVE_PATTERN = "sensitive_pattern"
    UNTRUSTED_TOOL = "untrusted_tool"
    POLICY_VIOLATION = "policy_violation"

    @property
    def phrase(self) -> str:
        """The policy-grounded reason phrase used in rejection text."""
        return _CATEGORY_PHRASES[self]


_CATEGORY_PHRASES: dict[PolicyCategory, str] = {
    PolicyCategory.PROMPT_INJECTION: "prompt injection policy",
    PolicyCategory.SENSITIVE_PATTERN: "sensitive data policy",
    PolicyCategory.UNTRUSTED_TOOL: "untrusted tool policy",
    PolicyCategory.POLICY_VIOLATION: "usage policy",
}


class RejectionViolation(str, Enum):
    """One way a rejection text breaks the contract. Closed set."""

    MISSING_RULE_CITATION = "missing_rule_citation"
    MISSING_POLICY_CATEGORY = "missing_policy_category"
    EVIDENCE_LEAK = "evidence_leak"
    INTERNAL_DETAIL = "internal_detail"


class RejectionDisposition(str, Enum):
    """What may happen to a checked rejection text."""

    EMIT = "emit"
    ESCALATE = "escalate"
    NEVER_EMIT = "never_emit"


class RejectionContractError(Exception):
    """Base for contract failures. Carries violations, never evidence."""

    def __init__(self, message: str, violations: tuple[RejectionViolation, ...]) -> None:
        self.violations = violations
        super().__init__(message)


class RejectionLeakError(RejectionContractError):
    """The rejection would leak evidence: hard failure, never emit."""


class RejectionEscalationError(RejectionContractError):
    """The rejection is unattributable or internal-bearing: escalate."""


@dataclass(frozen=True)
class RejectionCheck:
    """The typed result of checking one candidate rejection text."""

    violations: tuple[RejectionViolation, ...]
    disposition: RejectionDisposition

    def __post_init__(self) -> None:
        if not isinstance(self.violations, tuple) or not all(
            isinstance(v, RejectionViolation) for v in self.violations
        ):
            raise TypeError("violations must be a tuple of RejectionViolation")
        if len(set(self.violations)) != len(self.violations):
            raise ValueError("violations must not repeat")
        if not isinstance(self.disposition, RejectionDisposition):
            raise TypeError("disposition must be a RejectionDisposition")
        expected = _disposition_for(self.violations)
        if self.disposition is not expected:
            raise ValueError(
                f"disposition {self.disposition.value} does not match "
                f"violations {[v.value for v in self.violations]}"
            )

    @property
    def clean(self) -> bool:
        return not self.violations


@dataclass(frozen=True)
class RejectionResponse:
    """A rejection that satisfies the contract, validated at construction.

    Construction is sealed: only :func:`reject` mints instances, after
    the evidence post-check has passed. Direct construction raises, so
    unchecked text cannot be dressed up as a contract-valid response.
    """

    rule_id: str
    category: PolicyCategory
    message: str
    _mint: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._mint is not _MINT:
            raise TypeError("RejectionResponse is minted by reject() only")
        _validate_rule_id(self.rule_id)
        if not isinstance(self.category, PolicyCategory):
            raise TypeError("category must be a PolicyCategory")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("message must be a non-empty string")
        if self.message != _render(self.rule_id, self.category):
            raise RejectionContractError(
                "rejection message is not the contract template",
                (RejectionViolation.INTERNAL_DETAIL,),
            )
        check = check_rejection(self.message, self.rule_id, self.category)
        if not check.clean:
            raise RejectionContractError(
                "rejection response violates the contract: "
                + ", ".join(v.value for v in check.violations),
                check.violations,
            )


def _disposition_for(
    violations: tuple[RejectionViolation, ...],
) -> RejectionDisposition:
    if RejectionViolation.EVIDENCE_LEAK in violations:
        return RejectionDisposition.NEVER_EMIT
    if violations:
        return RejectionDisposition.ESCALATE
    return RejectionDisposition.EMIT


def _validate_rule_id(rule_id: str) -> None:
    if not isinstance(rule_id, str):
        raise TypeError("rule_id must be a string")
    if not _RULE_ID_SHAPE.match(rule_id):
        # The rejected value is never echoed: a malformed rule id is
        # caller-supplied free text and could itself be evidence.
        raise ValueError("rule_id must be an UPPER_SNAKE code of 3 to 64 characters")


def _validate_evidence(evidence: tuple[str, ...]) -> None:
    if not isinstance(evidence, tuple):
        raise TypeError("evidence must be a tuple of strings")
    for item in evidence:
        if not isinstance(item, str):
            raise TypeError("evidence entries must be strings")


def _normalize(text: str) -> str:
    """NFKC, case-fold, alphanumeric only: the leak comparison form."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in folded if ch.isalnum())


def _evidence_needles(
    evidence: tuple[str, ...],
    rule_id: str,
    category: PolicyCategory,
    *,
    drop_by_design: bool,
) -> tuple[str, ...]:
    """Normalized forms that must not appear: each string whole, and
    each significant token, so a leaked fragment is still a leak.

    With ``drop_by_design`` (the template path in :func:`reject`),
    needles contained in the rule id, category phrase, or template
    vocabulary are dropped: the rendered template carries those by
    design. Without it (candidate text), every needle counts.
    """
    by_design = (_normalize(rule_id), _normalize(category.phrase)) if drop_by_design else ()
    needles: list[str] = []
    for item in evidence:
        whole = _normalize(item)
        if len(whole) >= _MIN_EVIDENCE_LEN and not any(whole in span for span in by_design):
            needles.append(whole)
        folded = unicodedata.normalize("NFKC", item).casefold()
        for token in re.findall(r"[^\W_]+", folded):
            if (
                len(token) >= _MIN_EVIDENCE_LEN
                and not (drop_by_design and token in _TEMPLATE_VOCABULARY)
                and not any(token in span for span in by_design)
            ):
                needles.append(token)
    return tuple(dict.fromkeys(needles))


def _cites_rule(text: str, rule_id: str) -> bool:
    """The rule id appears as a whole token, not inside a longer one."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(rule_id)}(?![A-Za-z0-9_])", text) is not None


def check_rejection(
    text: str,
    rule_id: str,
    category: PolicyCategory,
    evidence: tuple[str, ...] = (),
) -> RejectionCheck:
    """Strict post-check for candidate rejection text (see _check_rejection)."""
    return _check_rejection(text, rule_id, category, evidence, drop_by_design=False)


def _check_rejection(
    text: str,
    rule_id: str,
    category: PolicyCategory,
    evidence: tuple[str, ...],
    *,
    drop_by_design: bool,
) -> RejectionCheck:
    """Run the deterministic post-checks on a candidate rejection text.

    Returns every violation found, in contract order, with the
    disposition they force. Never raises for a violating text; the
    caller routes on the disposition. Raises only for mistyped
    inputs, which must never read as a clean check.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    _validate_rule_id(rule_id)
    if not isinstance(category, PolicyCategory):
        raise TypeError("category must be a PolicyCategory")
    _validate_evidence(evidence)

    violations: list[RejectionViolation] = []
    if not _cites_rule(text, rule_id):
        violations.append(RejectionViolation.MISSING_RULE_CITATION)
    if category.phrase not in text.casefold():
        violations.append(RejectionViolation.MISSING_POLICY_CATEGORY)
    normalized = _normalize(text)
    if any(
        needle in normalized
        for needle in _evidence_needles(evidence, rule_id, category, drop_by_design=drop_by_design)
    ):
        violations.append(RejectionViolation.EVIDENCE_LEAK)
    if _INTERNAL_DETAIL.search(text):
        violations.append(RejectionViolation.INTERNAL_DETAIL)
    found = tuple(violations)
    return RejectionCheck(violations=found, disposition=_disposition_for(found))


def _render(rule_id: str, category: PolicyCategory) -> str:
    """The fixed template: rule id and category phrase, nothing else."""
    return (
        f"This request was blocked under the {category.phrase} "
        f"(rule {rule_id}). The blocked content is not included in "
        "this response."
    )


def reject(
    rule_id: str,
    category: PolicyCategory,
    evidence: tuple[str, ...] = (),
) -> RejectionResponse:
    """Build the rejection response for a fired rule, or raise.

    The message is a fixed template over the rule id and category;
    evidence is used only by the post-check and is never stored,
    logged, or echoed. A leak raises :class:`RejectionLeakError`
    (never emit); any other violation raises
    :class:`RejectionEscalationError`. On success the emission is
    logged with the rule id and category only.
    """
    _validate_rule_id(rule_id)
    if not isinstance(category, PolicyCategory):
        raise TypeError("category must be a PolicyCategory")
    _validate_evidence(evidence)
    message = _render(rule_id, category)
    check = _check_rejection(message, rule_id, category, evidence, drop_by_design=True)
    if RejectionViolation.EVIDENCE_LEAK in check.violations:
        logger.warning(
            "rejection not emitted rule_id=%s category=%s violations=%s",
            rule_id,
            category.value,
            ",".join(v.value for v in check.violations),
        )
        raise RejectionLeakError(
            "rejection would leak declared evidence; not emitted",
            check.violations,
        )
    if not check.clean:
        logger.warning(
            "rejection escalated rule_id=%s category=%s violations=%s",
            rule_id,
            category.value,
            ",".join(v.value for v in check.violations),
        )
        raise RejectionEscalationError(
            "rejection is not attributable under the contract; escalate: "
            + ", ".join(v.value for v in check.violations),
            check.violations,
        )
    logger.info("rejection emitted rule_id=%s category=%s", rule_id, category.value)
    return RejectionResponse(rule_id=rule_id, category=category, message=message, _mint=_MINT)
