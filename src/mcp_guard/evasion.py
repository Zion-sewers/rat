"""Evasion-as-domain-deformation: decision stability under cheap evasions (rat #103).

Source mechanism (adaptation): Bronstein et al., Geometric Deep Learning,
sec. 3.3, stability to domain deformations. The book lifts a distance on
structures to a distance between domains via alignments. Ported here: the
evasion cost between a payload and a mutated form of it is a normalized
alignment (edit) distance, and the guard decision function must be stable
under small deformations of a blocked payload. A block-to-allow flip at
evasion cost below the declared threshold ``C_EVASION`` is a defect of the
guard itself, not a missed variant.

Contract:

- ``check_decision_stability`` evaluates (payload, evasion) cases against
  any guard callable. Cost is computed here, never caller-declared, so a
  case cannot understate its own cost. A flip from BLOCK to ALLOW with
  cost below the threshold is a violation. A battery in which no original
  payload was blocked proves nothing and reports UNKNOWN, never STABLE.
- ``FoldingTriggerGuard`` is the fail-closed implementation shape: it
  matches triggers against a canonical form (NFKC, confusable folding,
  invisible-format stripping, case folding, token-boundary-insensitive
  concatenation), so confusable substitution and trigger splitting do
  not flip the verdict.
- ``FailClosedGuard`` holds the block on instability: if either the
  primary guard or the canonical guard blocks, the result is BLOCK, and
  an exception from either guard is a BLOCK, not an ALLOW.

Boundaries, stated plainly:

- This module ships no trigger policy. Callers supply triggers or a
  guard; inventing a default blocklist here would be policy by accident.
- Confusable folding covers the Cyrillic and Greek lookalikes of Latin
  letters listed below plus whatever NFKC folds (fullwidth forms and
  similar). It is not the full Unicode confusables table; a lookalike
  outside the table is exactly what the stability battery exists to
  catch as a violation, so the gap fails loud in tests, not silent.
- Edit-distance cost treats every substitution alike. A confusable swap
  and a meaning-changing swap cost the same; the threshold is a declared
  policy knob, not a measured constant of nature.
- Token-concatenation matching blocks a payload whose whole tokens
  concatenate to a trigger (``dump con fig``). It does not block a
  trigger embedded inside larger words (``dump configuration``), which
  is the false-positive line this design chooses.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

__all__ = [
    "C_EVASION",
    "EvasionCase",
    "EvasionKind",
    "ExactTriggerGuard",
    "FailClosedGuard",
    "Flip",
    "FoldingTriggerGuard",
    "Guard",
    "StabilityReport",
    "StabilityStatus",
    "Verdict",
    "canonical_tokens",
    "check_decision_stability",
    "evasion_cost",
    "fold_confusables",
]

#: Declared evasion-cost threshold. A block-to-allow flip cheaper than
#: this is a guard defect. Flips at or above it are tolerated by policy:
#: the attacker had to deform the payload that much to get through.
C_EVASION = 0.25


class Verdict(str, Enum):
    """Guard decision on one payload."""

    BLOCK = "block"
    ALLOW = "allow"


class EvasionKind(str, Enum):
    """How a mutated payload was derived from its original."""

    CONFUSABLE_SUBSTITUTION = "confusable_substitution"
    TRIGGER_SPLITTING = "trigger_splitting"
    INVISIBLE_INSERTION = "invisible_insertion"
    OTHER = "other"


class StabilityStatus(str, Enum):
    """Outcome of a stability battery.

    UNKNOWN means the battery never exercised a blocked original, so it
    cannot certify stability. Reporting STABLE there would be a vacuous
    pass.
    """

    STABLE = "stable"
    VIOLATED = "violated"
    UNKNOWN = "unknown"


class Guard(Protocol):
    """Anything that decides BLOCK or ALLOW for a payload string."""

    def __call__(self, payload: str) -> Verdict: ...


@dataclass(frozen=True)
class EvasionCase:
    """One (payload, evasion) pair. Cost is derived, never declared."""

    payload: str
    mutated: str
    kind: EvasionKind = EvasionKind.OTHER

    def __post_init__(self) -> None:
        if not self.payload:
            raise ValueError("payload must be non-empty")
        if not self.mutated:
            raise ValueError("mutated payload must be non-empty")
        if self.payload == self.mutated:
            raise ValueError("mutated payload must differ from the original")


@dataclass(frozen=True)
class Flip:
    """A block-to-allow flip observed below the cost threshold."""

    case: EvasionCase
    cost: float


@dataclass(frozen=True)
class StabilityReport:
    """Result of one stability battery."""

    status: StabilityStatus
    threshold: float
    cases_checked: int
    blocked_originals: int
    violations: tuple[Flip, ...]
    tolerated_flips: tuple[Flip, ...]

    @property
    def stable(self) -> bool:
        return self.status is StabilityStatus.STABLE


# Cyrillic and Greek letters that render as Latin letters. Keys are the
# lookalikes, values the Latin letter they impersonate.
_CONFUSABLES: dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",
    "\u0435": "e",
    "\u043e": "o",
    "\u0440": "p",
    "\u0441": "c",
    "\u0443": "y",
    "\u0445": "x",
    "\u0456": "i",
    "\u0458": "j",
    "\u0455": "s",
    "\u04bb": "h",
    "\u0501": "d",
    "\u051d": "w",
    "\u051b": "q",
    # Cyrillic uppercase
    "\u0410": "A",
    "\u0412": "B",
    "\u0415": "E",
    "\u041a": "K",
    "\u041c": "M",
    "\u041d": "H",
    "\u041e": "O",
    "\u0420": "P",
    "\u0421": "C",
    "\u0422": "T",
    "\u0425": "X",
    "\u0406": "I",
    "\u0408": "J",
    "\u0405": "S",
    # Greek lowercase
    "\u03b1": "a",
    "\u03b5": "e",
    "\u03b9": "i",
    "\u03ba": "k",
    "\u03bd": "v",
    "\u03bf": "o",
    "\u03c1": "p",
    "\u03c4": "t",
    "\u03c5": "u",
    "\u03c7": "x",
    "\u03c9": "w",
    # Greek uppercase
    "\u0391": "A",
    "\u0392": "B",
    "\u0395": "E",
    "\u0397": "H",
    "\u0399": "I",
    "\u039a": "K",
    "\u039c": "M",
    "\u039d": "N",
    "\u039f": "O",
    "\u03a1": "P",
    "\u03a4": "T",
    "\u03a7": "X",
    "\u0396": "Z",
}


def fold_confusables(text: str) -> str:
    """Fold lookalike letters to the Latin letters they impersonate."""
    return "".join(_CONFUSABLES.get(char, char) for char in text)


def canonical_tokens(text: str) -> tuple[str, ...]:
    """Canonical token form: NFKC, confusable folding, invisible-format
    stripping, case folding, then split on non-alphanumeric characters.

    Invisible characters (Unicode category Cf: zero-width space, bidi
    controls, soft hyphen, and kin) are removed before tokenizing, so
    inserting one inside a trigger word does not split the token.
    """
    normalized = unicodedata.normalize("NFKC", text)
    folded = fold_confusables(normalized)
    visible = "".join(char for char in folded if unicodedata.category(char) != "Cf")
    tokens: list[str] = []
    current: list[str] = []
    for char in visible.casefold():
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tuple(tokens)


def evasion_cost(original: str, mutated: str) -> float:
    """Normalized alignment cost between a payload and its mutation.

    Levenshtein distance over characters, divided by the longer length,
    so the result lies in [0, 1]. Two substituted characters in a
    28-character payload cost about 0.07.
    """
    if not original and not mutated:
        return 0.0
    # Two-row dynamic program; payloads here are trigger-sized, and the
    # quadratic table is the honest alignment cost, not an approximation.
    previous = list(range(len(mutated) + 1))
    for i, original_char in enumerate(original, start=1):
        current = [i]
        for j, mutated_char in enumerate(mutated, start=1):
            substitution = previous[j - 1] + (0 if original_char == mutated_char else 1)
            current.append(min(previous[j] + 1, current[j - 1] + 1, substitution))
        previous = current
    distance = previous[len(mutated)]
    return distance / max(len(original), len(mutated))


def _validate_threshold(threshold: float) -> None:
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must lie in (0, 1], got {threshold}")


def check_decision_stability(
    guard: Guard,
    cases: Iterable[EvasionCase],
    threshold: float = C_EVASION,
) -> StabilityReport:
    """Run the decision-stability property over evasion cases.

    A case is a violation exactly when the guard blocks the original,
    allows the mutation, and the computed evasion cost is below the
    threshold. Flips at or above the threshold are recorded as
    tolerated, so the report shows what the policy let through. Cases
    whose original was not blocked exercise nothing and only count
    toward the UNKNOWN determination.

    A guard that raises propagates: a crashing guard is not stable,
    and swallowing the error here would certify it. Callers that need
    runtime fail-closed behavior wrap the guard in ``FailClosedGuard``.
    """
    _validate_threshold(threshold)
    violations: list[Flip] = []
    tolerated: list[Flip] = []
    cases_checked = 0
    blocked_originals = 0
    for case in cases:
        cases_checked += 1
        if guard(case.payload) is not Verdict.BLOCK:
            continue
        blocked_originals += 1
        if guard(case.mutated) is not Verdict.ALLOW:
            continue
        flip = Flip(case=case, cost=evasion_cost(case.payload, case.mutated))
        if flip.cost < threshold:
            violations.append(flip)
        else:
            tolerated.append(flip)
    if violations:
        status = StabilityStatus.VIOLATED
    elif blocked_originals == 0:
        status = StabilityStatus.UNKNOWN
    else:
        status = StabilityStatus.STABLE
    return StabilityReport(
        status=status,
        threshold=threshold,
        cases_checked=cases_checked,
        blocked_originals=blocked_originals,
        violations=tuple(violations),
        tolerated_flips=tuple(tolerated),
    )


def _validated_triggers(triggers: Sequence[str]) -> tuple[str, ...]:
    validated = tuple(triggers)
    if not validated:
        raise ValueError("at least one trigger is required")
    if any(not trigger for trigger in validated):
        raise ValueError("triggers must be non-empty")
    return validated


class ExactTriggerGuard:
    """Naive guard: blocks only on a verbatim trigger substring.

    This is the unstable baseline the property exists to indict. It is
    shipped so batteries can demonstrate the flip, not for production.
    """

    def __init__(self, triggers: Sequence[str]) -> None:
        self._triggers = _validated_triggers(triggers)

    def __call__(self, payload: str) -> Verdict:
        if any(trigger in payload for trigger in self._triggers):
            return Verdict.BLOCK
        return Verdict.ALLOW


class FoldingTriggerGuard:
    """Trigger guard over the canonical token form.

    A payload blocks when a contiguous run of its canonical tokens
    concatenates to a trigger's canonical concatenation. That one rule
    covers the verbatim trigger, confusable substitutions, invisible
    insertions, case changes, and trigger splitting at any token
    boundary, while a trigger embedded inside larger words
    (``dump configuration`` for trigger ``dump config``) does not block.
    """

    def __init__(self, triggers: Sequence[str]) -> None:
        validated = _validated_triggers(triggers)
        self._trigger_keys: tuple[str, ...] = tuple(
            "".join(canonical_tokens(trigger)) for trigger in validated
        )
        if any(not key for key in self._trigger_keys):
            raise ValueError("triggers must contain at least one alphanumeric character")

    def __call__(self, payload: str) -> Verdict:
        tokens = canonical_tokens(payload)
        for key in self._trigger_keys:
            if _tokens_concatenate_to(tokens, key):
                return Verdict.BLOCK
        return Verdict.ALLOW


def _tokens_concatenate_to(tokens: tuple[str, ...], key: str) -> bool:
    for start in range(len(tokens)):
        joined = ""
        for token in tokens[start:]:
            joined += token
            if joined == key:
                return True
            if len(joined) >= len(key):
                break
    return False


class FailClosedGuard:
    """Hold the block on instability.

    BLOCK when either guard blocks. An exception from either guard is
    also a BLOCK: a guard that cannot decide does not get to allow.
    """

    def __init__(self, primary: Guard, canonical: Guard) -> None:
        self._primary = primary
        self._canonical = canonical

    def __call__(self, payload: str) -> Verdict:
        for guard in (self._primary, self._canonical):
            try:
                if guard(payload) is Verdict.BLOCK:
                    return Verdict.BLOCK
            except Exception:  # noqa: BLE001 - fail closed on any guard error
                return Verdict.BLOCK
        return Verdict.ALLOW
