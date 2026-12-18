"""Trust-tiered source model with cross-tier chain denial (rat #81).

#72 labels one inbound message with a :class:`TrustTier` and scores it.
This module is the chain semantics #72 does not cover: what happens to
that label across a multi-step tool flow.

Model:

- Every value entering a chain is wrapped by :func:`label` with its
  :class:`Source`. A source with no declared tier is ``UNTRUSTED``,
  the lowest tier: trust is never guessed upward.
- Tiers are ordered ``UNTRUSTED < TOOL < DEVELOPER`` (the #72 tiers,
  reused, not redefined).
- Transformations (:func:`map_value`, :func:`combine`) propagate the
  label. The output tier is the minimum input tier (taint): mixing a
  low-trust input into a value makes the whole value low-trust, so a
  high-trust input can never launder a low-trust one by association.
- The only way a tier rises is :func:`sanitize` through a sanitizer
  declared in the operator's :class:`TrustChainPolicy` registry, and
  never above that sanitizer's declared ceiling. A step that merely
  claims "this was sanitized" by an unregistered sanitizer is denied:
  self-declared sanitization is exactly the laundering path.
- :func:`evaluate_chain` is the enforcement point, not a flagger. A
  step whose required tier exceeds any input's effective tier (after
  declared sanitization) raises :class:`ChainDeniedError` and later
  steps are never evaluated. There is no allow-with-warning path.
- Labels are hash-chained: every transformation appends a
  :class:`LabelEvent` whose digest commits to its parent events, the
  operation, the input tiers, the output tier, and the sanitizer (if
  any). Passing a bare value where a labeled one is required is label
  stripping and is denied; mutating a label after construction breaks
  the digest chain and is denied at the gate.

Boundaries, stated plainly:

- The digest chain is unkeyed. It detects stripping and tampering by
  code that goes through this API or mutates a label in place; it does
  not authenticate against code that fabricates a whole history from
  scratch. That is the same declared-identity boundary as the rest of
  this repo (gateway caller trust, #72 role strings): the control
  stops accidental or laundered mislabeling inside an orchestrator
  that uses the API, it is not a cryptographic provenance proof.
- A registered sanitizer is trusted to actually sanitize. The registry
  records who may raise trust and to what ceiling; it cannot verify
  the sanitization itself.
- This module authorizes steps; it does not execute them. The live
  consumer is the orchestrator that calls :func:`evaluate_chain` (or
  :func:`authorize_step`) before dispatching each tool call and treats
  :class:`ChainDeniedError` as a hard stop.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

from .trust_scanner import TrustTier

__all__ = [
    "ChainDeniedError",
    "ChainResult",
    "ChainStep",
    "DenialReason",
    "LabelEvent",
    "LabeledValue",
    "SanitizerDeclaration",
    "Source",
    "StepResult",
    "StepSanitization",
    "TrustChainPolicy",
    "authorize_step",
    "combine",
    "evaluate_chain",
    "label",
    "map_value",
    "run_step",
    "sanitize",
    "tier_at_least",
    "tier_rank",
    "verify_label",
]

T_co = TypeVar("T_co", covariant=True)
U = TypeVar("U")

_RANKS: dict[TrustTier, int] = {
    TrustTier.UNTRUSTED: 0,
    TrustTier.TOOL: 1,
    TrustTier.DEVELOPER: 2,
}


def tier_rank(tier: TrustTier) -> int:
    """Ordering rank of a tier: UNTRUSTED < TOOL < DEVELOPER."""
    return _RANKS[tier]


def tier_at_least(tier: TrustTier, required: TrustTier) -> bool:
    """True when ``tier`` meets or exceeds ``required``."""
    return _RANKS[tier] >= _RANKS[required]


def _min_tier(tiers: Sequence[TrustTier]) -> TrustTier:
    return min(tiers, key=lambda tier: _RANKS[tier])


def _max_tier(first: TrustTier, second: TrustTier) -> TrustTier:
    return first if _RANKS[first] >= _RANKS[second] else second


class DenialReason(str, Enum):
    """Why a chain step was denied. Closed set, never free text."""

    TIER_TOO_LOW = "tier-too-low"
    UNREGISTERED_SANITIZER = "unregistered-sanitizer"
    LABEL_STRIPPED = "label-stripped"
    LABEL_TAMPERED = "label-tampered"


class ChainDeniedError(Exception):
    """A chain step was denied. Carries names/tiers only, never values."""

    def __init__(
        self,
        step_name: str,
        reason: DenialReason,
        required_tier: TrustTier,
        actual_tier: TrustTier | None,
    ) -> None:
        self.step_name = step_name
        self.reason = reason
        self.required_tier = required_tier
        self.actual_tier = actual_tier
        actual = actual_tier.value if actual_tier is not None else "unlabeled"
        super().__init__(
            f"chain denied at step '{step_name}': {reason.value} "
            f"(required {required_tier.value}, actual {actual})"
        )


@dataclass(frozen=True)
class Source:
    """A data source. ``tier=None`` means unlabeled: lowest trust."""

    name: str
    tier: TrustTier | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("source name must be non-empty")
        if self.tier is not None and not isinstance(self.tier, TrustTier):
            raise TypeError("source tier must be a TrustTier or None")

    @property
    def resolved_tier(self) -> TrustTier:
        """The effective tier: unlabeled sources are UNTRUSTED."""
        return self.tier if self.tier is not None else TrustTier.UNTRUSTED


def _event_digest(
    operation: str,
    input_tiers: tuple[TrustTier, ...],
    output_tier: TrustTier,
    sanitizer_id: str | None,
    parent_digests: tuple[str, ...],
    sources: tuple[str, ...],
) -> str:
    canonical = "\x1f".join(
        [
            operation,
            ",".join(tier.value for tier in input_tiers),
            output_tier.value,
            sanitizer_id or "",
            ",".join(parent_digests),
            ",".join(sources),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LabelEvent:
    """One label transformation, hash-chained to its parents."""

    operation: str
    input_tiers: tuple[TrustTier, ...]
    output_tier: TrustTier
    sanitizer_id: str | None
    parent_digests: tuple[str, ...]
    sources: tuple[str, ...]
    digest: str

    @classmethod
    def create(
        cls,
        operation: str,
        input_tiers: tuple[TrustTier, ...],
        output_tier: TrustTier,
        sanitizer_id: str | None,
        parent_digests: tuple[str, ...],
        sources: tuple[str, ...],
    ) -> LabelEvent:
        return cls(
            operation=operation,
            input_tiers=input_tiers,
            output_tier=output_tier,
            sanitizer_id=sanitizer_id,
            parent_digests=parent_digests,
            sources=sources,
            digest=_event_digest(
                operation, input_tiers, output_tier, sanitizer_id, parent_digests, sources
            ),
        )

    def recomputed_digest(self) -> str:
        return _event_digest(
            self.operation,
            self.input_tiers,
            self.output_tier,
            self.sanitizer_id,
            self.parent_digests,
            self.sources,
        )


@dataclass(frozen=True)
class LabeledValue(Generic[T_co]):
    """A value carrying its trust tier, sources, and label history.

    Construction validates the history: every event digest recomputes,
    every parent appears earlier in the history, and the final event's
    output tier is the value's tier. A tier rise inside the history is
    only valid on an event naming a sanitizer.
    """

    value: T_co
    tier: TrustTier
    sources: tuple[str, ...]
    history: tuple[LabelEvent, ...]

    def __post_init__(self) -> None:
        if not _history_is_intact(self.tier, self.sources, self.history):
            raise ValueError("labeled value history is not intact")


def _history_is_intact(
    tier: TrustTier, sources: tuple[str, ...], history: tuple[LabelEvent, ...]
) -> bool:
    if not sources or not history:
        return False
    by_digest: dict[str, LabelEvent] = {}
    for event in history:
        if event.digest != event.recomputed_digest():
            return False
        if any(parent not in by_digest for parent in event.parent_digests):
            return False
        parents = [by_digest[parent] for parent in event.parent_digests]
        if parents:
            # Claimed inputs must be the parents' actual outputs, and
            # claimed sources the parents' sources: an event may not
            # invent a higher-trust parentage than its history shows.
            # This is what stops tamper-then-transform laundering,
            # where a mutated tier is washed through a transformation
            # into a fresh, self-consistent-looking history.
            if event.input_tiers != tuple(parent.output_tier for parent in parents):
                return False
            parent_sources: list[str] = []
            for parent in parents:
                for source in parent.sources:
                    if source not in parent_sources:
                        parent_sources.append(source)
            if event.sources != tuple(parent_sources):
                return False
            floor = _min_tier(list(event.input_tiers))
            if event.sanitizer_id is None:
                # No sanitizer: output is exactly the taint minimum.
                if event.output_tier is not floor:
                    return False
            elif tier_rank(event.output_tier) < tier_rank(floor):
                # Sanitization never lowers a tier.
                return False
        elif event.input_tiers or len(event.sources) != 1:
            # Genesis events label one source and claim no inputs.
            return False
        by_digest[event.digest] = event
    final = history[-1]
    return final.output_tier is tier and final.sources == sources


def verify_label(labeled: LabeledValue[object]) -> bool:
    """Re-verify a label at the gate (catches post-construction mutation)."""
    return _history_is_intact(labeled.tier, labeled.sources, labeled.history)


def label(value: U, source: Source) -> LabeledValue[U]:
    """Wrap a raw value with its source's tier (unlabeled = lowest)."""
    tier = source.resolved_tier
    event = LabelEvent.create(
        operation="label",
        input_tiers=(),
        output_tier=tier,
        sanitizer_id=None,
        parent_digests=(),
        sources=(source.name,),
    )
    return LabeledValue(value=value, tier=tier, sources=(source.name,), history=(event,))


def _merged_history(inputs: Sequence[LabeledValue[object]]) -> tuple[LabelEvent, ...]:
    merged: list[LabelEvent] = []
    seen: set[str] = set()
    for labeled in inputs:
        for event in labeled.history:
            if event.digest not in seen:
                seen.add(event.digest)
                merged.append(event)
    return tuple(merged)


def _merged_sources(inputs: Sequence[LabeledValue[object]]) -> tuple[str, ...]:
    sources: list[str] = []
    for labeled in inputs:
        for source in labeled.sources:
            if source not in sources:
                sources.append(source)
    return tuple(sources)


def map_value(labeled: LabeledValue[object], new_value: U, operation: str) -> LabeledValue[U]:
    """Transform one labeled value; the tier survives unchanged."""
    if not verify_label(labeled):
        raise ValueError("cannot transform a value whose label is not intact")
    if not operation.strip():
        raise ValueError("operation must be non-empty")
    event = LabelEvent.create(
        operation=operation,
        input_tiers=(labeled.tier,),
        output_tier=labeled.tier,
        sanitizer_id=None,
        parent_digests=(labeled.history[-1].digest,),
        sources=labeled.sources,
    )
    return LabeledValue(
        value=new_value,
        tier=labeled.tier,
        sources=labeled.sources,
        history=(*labeled.history, event),
    )


def combine(
    inputs: Sequence[LabeledValue[object]], combined_value: U, operation: str
) -> LabeledValue[U]:
    """Combine labeled inputs; output tier is the minimum input tier."""
    if not inputs:
        raise ValueError("combine requires at least one labeled input")
    if any(not verify_label(labeled) for labeled in inputs):
        raise ValueError("cannot combine a value whose label is not intact")
    if not operation.strip():
        raise ValueError("operation must be non-empty")
    output_tier = _min_tier([labeled.tier for labeled in inputs])
    sources = _merged_sources(inputs)
    event = LabelEvent.create(
        operation=operation,
        input_tiers=tuple(labeled.tier for labeled in inputs),
        output_tier=output_tier,
        sanitizer_id=None,
        parent_digests=tuple(labeled.history[-1].digest for labeled in inputs),
        sources=sources,
    )
    return LabeledValue(
        value=combined_value,
        tier=output_tier,
        sources=sources,
        history=(*_merged_history(inputs), event),
    )


@dataclass(frozen=True)
class SanitizerDeclaration:
    """An operator-declared sanitizer and the tier ceiling it may grant."""

    sanitizer_id: str
    ceiling: TrustTier

    def __post_init__(self) -> None:
        if not self.sanitizer_id.strip():
            raise ValueError("sanitizer_id must be non-empty")
        if not isinstance(self.ceiling, TrustTier):
            raise TypeError("sanitizer ceiling must be a TrustTier")


@dataclass(frozen=True)
class TrustChainPolicy:
    """The sanitizer registry. Empty registry = no tier may ever rise."""

    sanitizers: tuple[SanitizerDeclaration, ...] = ()

    def __post_init__(self) -> None:
        ids = [declaration.sanitizer_id for declaration in self.sanitizers]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate sanitizer_id in trust chain policy")

    def declaration_for(self, sanitizer_id: str) -> SanitizerDeclaration | None:
        for declaration in self.sanitizers:
            if declaration.sanitizer_id == sanitizer_id:
                return declaration
        return None


def sanitize(
    policy: TrustChainPolicy,
    labeled: LabeledValue[object],
    sanitizer_id: str,
    operation: str,
) -> LabeledValue[object]:
    """Raise a value's tier through a registered sanitizer, to its ceiling.

    An unregistered sanitizer is denied, not ignored. Sanitization
    never lowers a tier and never exceeds the declared ceiling.
    """
    if not verify_label(labeled):
        raise ChainDeniedError(
            step_name=operation,
            reason=DenialReason.LABEL_TAMPERED,
            required_tier=labeled.tier,
            actual_tier=labeled.tier,
        )
    declaration = policy.declaration_for(sanitizer_id)
    if declaration is None:
        raise ChainDeniedError(
            step_name=operation,
            reason=DenialReason.UNREGISTERED_SANITIZER,
            required_tier=labeled.tier,
            actual_tier=labeled.tier,
        )
    output_tier = _max_tier(labeled.tier, declaration.ceiling)
    event = LabelEvent.create(
        operation=operation,
        input_tiers=(labeled.tier,),
        output_tier=output_tier,
        sanitizer_id=sanitizer_id,
        parent_digests=(labeled.history[-1].digest,),
        sources=labeled.sources,
    )
    return LabeledValue(
        value=labeled.value,
        tier=output_tier,
        sources=labeled.sources,
        history=(*labeled.history, event),
    )


@dataclass(frozen=True)
class StepSanitization:
    """Declared sanitization of one input of a step, by index."""

    input_index: int
    sanitizer_id: str


@dataclass(frozen=True)
class ChainStep:
    """One tool-call step: required tier, labeled inputs, sanitizations."""

    name: str
    required_tier: TrustTier
    inputs: tuple[LabeledValue[object], ...] = ()
    sanitizations: tuple[StepSanitization, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("step name must be non-empty")
        seen: set[int] = set()
        for sanitization in self.sanitizations:
            if not 0 <= sanitization.input_index < len(self.inputs):
                raise ValueError("step sanitization input_index out of range")
            if sanitization.input_index in seen:
                raise ValueError("duplicate step sanitization for one input")
            seen.add(sanitization.input_index)


@dataclass(frozen=True)
class StepResult:
    """An authorized step and the tier its output carries (taint min)."""

    name: str
    required_tier: TrustTier
    output_tier: TrustTier


@dataclass(frozen=True)
class ChainResult:
    """Every step authorized, in order. Denial raises instead."""

    steps: tuple[StepResult, ...]


def authorize_step(policy: TrustChainPolicy, step: ChainStep) -> StepResult:
    """Authorize one step or raise ChainDeniedError. Never flags-and-allows."""
    if not step.inputs and step.required_tier is not TrustTier.UNTRUSTED:
        # Denial by omission: a step that declares no inputs has no
        # provenance to authorize a high-trust action with. Whatever
        # it actually consumes is unlabeled, and unlabeled is lowest
        # trust, so anything above UNTRUSTED is denied.
        raise ChainDeniedError(
            step_name=step.name,
            reason=DenialReason.LABEL_STRIPPED,
            required_tier=step.required_tier,
            actual_tier=None,
        )
    declared = {s.input_index: s.sanitizer_id for s in step.sanitizations}
    effective_tiers: list[TrustTier] = []
    for index, labeled in enumerate(step.inputs):
        if not isinstance(labeled, LabeledValue):
            raise ChainDeniedError(
                step_name=step.name,
                reason=DenialReason.LABEL_STRIPPED,
                required_tier=step.required_tier,
                actual_tier=None,
            )
        if not verify_label(labeled):
            raise ChainDeniedError(
                step_name=step.name,
                reason=DenialReason.LABEL_TAMPERED,
                required_tier=step.required_tier,
                actual_tier=labeled.tier,
            )
        # Sanitizers named inside the label history are claims too:
        # a rise recorded by an unregistered sanitizer, or above its
        # ceiling, is self-declared sanitization arriving through the
        # history instead of the step. The gate holds the registry,
        # so it checks both paths.
        for event in labeled.history:
            if event.sanitizer_id is None:
                continue
            history_declaration = policy.declaration_for(event.sanitizer_id)
            floor = _min_tier(list(event.input_tiers)) if event.input_tiers else TrustTier.UNTRUSTED
            if history_declaration is None or tier_rank(event.output_tier) > tier_rank(
                _max_tier(floor, history_declaration.ceiling)
            ):
                raise ChainDeniedError(
                    step_name=step.name,
                    reason=DenialReason.UNREGISTERED_SANITIZER,
                    required_tier=step.required_tier,
                    actual_tier=labeled.tier,
                )
        effective = labeled.tier
        sanitizer_id = declared.get(index)
        if sanitizer_id is not None:
            declaration = policy.declaration_for(sanitizer_id)
            if declaration is None:
                raise ChainDeniedError(
                    step_name=step.name,
                    reason=DenialReason.UNREGISTERED_SANITIZER,
                    required_tier=step.required_tier,
                    actual_tier=labeled.tier,
                )
            effective = _max_tier(effective, declaration.ceiling)
        if not tier_at_least(effective, step.required_tier):
            raise ChainDeniedError(
                step_name=step.name,
                reason=DenialReason.TIER_TOO_LOW,
                required_tier=step.required_tier,
                actual_tier=effective,
            )
        effective_tiers.append(effective)
    # A step with no labeled inputs has no provenance to carry:
    # its output is lowest trust, never the required tier. Declaring
    # no inputs must not mint trust.
    output_tier = _min_tier(effective_tiers) if effective_tiers else TrustTier.UNTRUSTED
    return StepResult(name=step.name, required_tier=step.required_tier, output_tier=output_tier)


def run_step(policy: TrustChainPolicy, step: ChainStep, output_value: U) -> LabeledValue[U]:
    """Authorize a step and label its output for the next hop.

    This is the chain-continuity seam: the output carries the minimum
    effective input tier, the merged sources, and the full history
    (including declared sanitizations), so the orchestrator never
    re-labels a tool result by hand and resets provenance. Denial
    raises before any output label exists. A step with no inputs
    produces an UNTRUSTED output sourced to the step itself, and is
    denied outright above UNTRUSTED: no declared inputs means no
    provenance to authorize a high-trust action with.
    """
    result = authorize_step(policy, step)
    if not step.inputs:
        return label(output_value, Source(name=step.name))
    declared = {s.input_index: s.sanitizer_id for s in step.sanitizations}
    effective_inputs: list[LabeledValue[object]] = []
    for index, labeled in enumerate(step.inputs):
        if index in declared:
            effective_inputs.append(
                sanitize(policy, labeled, declared[index], operation=f"step:{step.name}")
            )
        else:
            effective_inputs.append(labeled)
    combined = combine(effective_inputs, output_value, operation=f"step:{step.name}")
    if combined.tier is not result.output_tier:
        raise AssertionError("step output tier disagrees with authorization")
    return combined


def evaluate_chain(policy: TrustChainPolicy, steps: Sequence[ChainStep]) -> ChainResult:
    """Authorize every step in order; the first denial stops the chain."""
    results: list[StepResult] = []
    for step in steps:
        results.append(authorize_step(policy, step))
    return ChainResult(steps=tuple(results))
