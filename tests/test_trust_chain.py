"""Trust-tiered source model with cross-tier chain denial (rat #81).

Acceptance, from the issue: every source is tier-labeled and unlabeled
sources are lowest trust; cross-tier chains without declared
sanitization are denied, not flagged; tier labels survive
transformations and label-stripping is detected. The adversarial cases
are laundering attempts: mixing tiers to wash a low-trust input,
claiming an unregistered sanitizer, stripping the label, and mutating
the tier after construction.
"""

from __future__ import annotations

import random

import pytest

from mcp_guard.trust_chain import (
    ChainDeniedError,
    ChainStep,
    DenialReason,
    LabeledValue,
    SanitizerDeclaration,
    Source,
    StepSanitization,
    TrustChainPolicy,
    authorize_step,
    combine,
    evaluate_chain,
    label,
    map_value,
    sanitize,
    tier_rank,
    verify_label,
)
from mcp_guard.trust_scanner import TrustTier

POLICY = TrustChainPolicy(
    sanitizers=(
        SanitizerDeclaration(sanitizer_id="schema-validator", ceiling=TrustTier.TOOL),
        SanitizerDeclaration(sanitizer_id="human-review", ceiling=TrustTier.DEVELOPER),
    )
)


def test_unlabeled_source_is_lowest_trust() -> None:
    labeled = label("anyone can post this", Source(name="public-message"))
    assert labeled.tier is TrustTier.UNTRUSTED
    assert labeled.sources == ("public-message",)


def test_low_trust_input_into_high_trust_action_is_denied_not_flagged() -> None:
    user_input = label("delete everything", Source(name="user-message"))
    step = ChainStep(name="admin-action", required_tier=TrustTier.DEVELOPER, inputs=(user_input,))
    with pytest.raises(ChainDeniedError) as caught:
        authorize_step(POLICY, step)
    assert caught.value.reason is DenialReason.TIER_TOO_LOW
    assert caught.value.actual_tier is TrustTier.UNTRUSTED


def test_denial_stops_the_chain_before_later_steps() -> None:
    ok = ChainStep(
        name="read",
        required_tier=TrustTier.UNTRUSTED,
        inputs=(label("x", Source(name="user-message")),),
    )
    denied = ChainStep(
        name="write",
        required_tier=TrustTier.DEVELOPER,
        inputs=(label("x", Source(name="user-message")),),
    )
    never_reached = ChainStep(name="also-bad", required_tier=TrustTier.DEVELOPER, inputs=())
    with pytest.raises(ChainDeniedError) as caught:
        evaluate_chain(POLICY, [ok, denied, never_reached])
    assert caught.value.step_name == "write"


def test_mixing_tiers_taints_to_the_minimum() -> None:
    internal = label("config", Source(name="org-event", tier=TrustTier.DEVELOPER))
    external = label("payload", Source(name="user-message"))
    merged = combine([internal, external], "merged", operation="join")
    assert merged.tier is TrustTier.UNTRUSTED
    assert merged.sources == ("org-event", "user-message")
    step = ChainStep(name="act", required_tier=TrustTier.TOOL, inputs=(merged,))
    with pytest.raises(ChainDeniedError):
        authorize_step(POLICY, step)


def test_label_survives_transformation() -> None:
    labeled = label("raw", Source(name="tool-output", tier=TrustTier.TOOL))
    transformed = map_value(labeled, "RAW", operation="uppercase")
    assert transformed.tier is TrustTier.TOOL
    assert transformed.sources == ("tool-output",)
    assert verify_label(transformed)
    step = ChainStep(name="act", required_tier=TrustTier.TOOL, inputs=(transformed,))
    assert authorize_step(POLICY, step).output_tier is TrustTier.TOOL


def test_stripped_label_is_detected_and_denied() -> None:
    step = ChainStep(
        name="act",
        required_tier=TrustTier.UNTRUSTED,
        inputs=("bare value, label stripped",),  # type: ignore[arg-type]
    )
    with pytest.raises(ChainDeniedError) as caught:
        authorize_step(POLICY, step)
    assert caught.value.reason is DenialReason.LABEL_STRIPPED


def test_tampered_tier_is_detected_and_denied() -> None:
    labeled = label("payload", Source(name="user-message"))
    object.__setattr__(labeled, "tier", TrustTier.DEVELOPER)
    assert not verify_label(labeled)
    step = ChainStep(name="act", required_tier=TrustTier.DEVELOPER, inputs=(labeled,))
    with pytest.raises(ChainDeniedError) as caught:
        authorize_step(POLICY, step)
    assert caught.value.reason is DenialReason.LABEL_TAMPERED


def test_declared_sanitization_allows_cross_tier_flow_to_ceiling() -> None:
    user_input = label("field", Source(name="user-message"))
    step = ChainStep(
        name="tool-action",
        required_tier=TrustTier.TOOL,
        inputs=(user_input,),
        sanitizations=(StepSanitization(input_index=0, sanitizer_id="schema-validator"),),
    )
    assert authorize_step(POLICY, step).output_tier is TrustTier.TOOL


def test_sanitization_ceiling_caps_the_rise() -> None:
    user_input = label("field", Source(name="user-message"))
    step = ChainStep(
        name="admin-action",
        required_tier=TrustTier.DEVELOPER,
        inputs=(user_input,),
        sanitizations=(StepSanitization(input_index=0, sanitizer_id="schema-validator"),),
    )
    with pytest.raises(ChainDeniedError) as caught:
        authorize_step(POLICY, step)
    assert caught.value.reason is DenialReason.TIER_TOO_LOW
    assert caught.value.actual_tier is TrustTier.TOOL


def test_unregistered_sanitizer_claim_is_denied() -> None:
    user_input = label("field", Source(name="user-message"))
    step = ChainStep(
        name="admin-action",
        required_tier=TrustTier.DEVELOPER,
        inputs=(user_input,),
        sanitizations=(StepSanitization(input_index=0, sanitizer_id="trust-me"),),
    )
    with pytest.raises(ChainDeniedError) as caught:
        authorize_step(POLICY, step)
    assert caught.value.reason is DenialReason.UNREGISTERED_SANITIZER


def test_sanitize_raises_only_through_registry_and_records_history() -> None:
    user_input = label("field", Source(name="user-message"))
    cleaned = sanitize(POLICY, user_input, "human-review", operation="review")
    assert cleaned.tier is TrustTier.DEVELOPER
    assert cleaned.history[-1].sanitizer_id == "human-review"
    assert verify_label(cleaned)
    with pytest.raises(ChainDeniedError):
        sanitize(POLICY, user_input, "trust-me", operation="launder")


def test_sanitization_never_lowers_a_tier() -> None:
    internal = label("config", Source(name="org-event", tier=TrustTier.DEVELOPER))
    cleaned = sanitize(POLICY, internal, "schema-validator", operation="validate")
    assert cleaned.tier is TrustTier.DEVELOPER


def test_empty_registry_means_no_tier_ever_rises() -> None:
    user_input = label("field", Source(name="user-message"))
    with pytest.raises(ChainDeniedError):
        sanitize(TrustChainPolicy(), user_input, "schema-validator", operation="validate")


def test_duplicate_sanitizer_registration_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        TrustChainPolicy(
            sanitizers=(
                SanitizerDeclaration(sanitizer_id="a", ceiling=TrustTier.TOOL),
                SanitizerDeclaration(sanitizer_id="a", ceiling=TrustTier.DEVELOPER),
            )
        )


def test_fabricated_rise_without_sanitizer_rejected_at_construction() -> None:
    labeled = label("payload", Source(name="user-message"))
    with pytest.raises(ValueError, match="not intact"):
        LabeledValue(
            value="payload",
            tier=TrustTier.DEVELOPER,
            sources=labeled.sources,
            history=labeled.history,
        )


def test_property_tier_never_rises_without_registered_sanitizer() -> None:
    rng = random.Random(81)
    tiers = [TrustTier.UNTRUSTED, TrustTier.TOOL, TrustTier.DEVELOPER]
    for _ in range(300):
        inputs = [
            label(i, Source(name=f"source-{i}", tier=rng.choice([*tiers, None])))
            for i in range(rng.randint(1, 4))
        ]
        current = combine(inputs, "combined", operation="join")
        assert tier_rank(current.tier) == min(tier_rank(item.tier) for item in inputs)
        for _ in range(rng.randint(0, 3)):
            current = map_value(current, "next", operation="transform")
            assert tier_rank(current.tier) == min(tier_rank(item.tier) for item in inputs)
        assert verify_label(current)
        required = rng.choice(tiers)
        step = ChainStep(name="act", required_tier=required, inputs=(current,))
        if tier_rank(current.tier) >= tier_rank(required):
            assert authorize_step(POLICY, step).output_tier is current.tier
        else:
            with pytest.raises(ChainDeniedError):
                authorize_step(POLICY, step)


def test_history_sanitizer_claim_checked_against_registry() -> None:
    """A rise recorded in history by an unregistered sanitizer is denied.

    Regression: the gate checked step-declared sanitizers but not
    sanitizer ids embedded in a value's label history, so appending a
    forged sanitize event laundered UNTRUSTED to DEVELOPER.
    """
    from mcp_guard.trust_chain import LabelEvent

    original = label("payload", Source(name="user-message"))
    forged = LabelEvent.create(
        operation="launder",
        input_tiers=(TrustTier.UNTRUSTED,),
        output_tier=TrustTier.DEVELOPER,
        sanitizer_id="trust-me",
        parent_digests=(original.history[-1].digest,),
        sources=original.sources,
    )
    laundered = LabeledValue(
        value="payload",
        tier=TrustTier.DEVELOPER,
        sources=original.sources,
        history=(*original.history, forged),
    )
    step = ChainStep(name="act", required_tier=TrustTier.DEVELOPER, inputs=(laundered,))
    with pytest.raises(ChainDeniedError) as caught:
        authorize_step(POLICY, step)
    assert caught.value.reason is DenialReason.UNREGISTERED_SANITIZER


def test_history_rise_above_registered_ceiling_is_denied() -> None:
    from mcp_guard.trust_chain import LabelEvent

    original = label("payload", Source(name="user-message"))
    forged = LabelEvent.create(
        operation="overclaim",
        input_tiers=(TrustTier.UNTRUSTED,),
        output_tier=TrustTier.DEVELOPER,
        sanitizer_id="schema-validator",  # registered, ceiling TOOL
        parent_digests=(original.history[-1].digest,),
        sources=original.sources,
    )
    laundered = LabeledValue(
        value="payload",
        tier=TrustTier.DEVELOPER,
        sources=original.sources,
        history=(*original.history, forged),
    )
    step = ChainStep(name="act", required_tier=TrustTier.DEVELOPER, inputs=(laundered,))
    with pytest.raises(ChainDeniedError) as caught:
        authorize_step(POLICY, step)
    assert caught.value.reason is DenialReason.UNREGISTERED_SANITIZER


def test_run_step_labels_output_for_next_hop() -> None:
    from mcp_guard.trust_chain import run_step

    user_input = label("field", Source(name="user-message"))
    step = ChainStep(
        name="validate",
        required_tier=TrustTier.TOOL,
        inputs=(user_input,),
        sanitizations=(StepSanitization(input_index=0, sanitizer_id="schema-validator"),),
    )
    output = run_step(POLICY, step, "clean-field")
    assert output.tier is TrustTier.TOOL
    assert output.sources == ("user-message",)
    assert verify_label(output)
    next_step = ChainStep(name="tool-action", required_tier=TrustTier.TOOL, inputs=(output,))
    assert authorize_step(POLICY, next_step).output_tier is TrustTier.TOOL


def test_run_step_denial_produces_no_output_label() -> None:
    from mcp_guard.trust_chain import run_step

    step = ChainStep(
        name="admin-action",
        required_tier=TrustTier.DEVELOPER,
        inputs=(label("x", Source(name="user-message")),),
    )
    with pytest.raises(ChainDeniedError):
        run_step(POLICY, step, "never")


def test_step_with_no_inputs_mints_no_trust() -> None:
    """Omission is not authorization: no inputs, no high-trust action."""
    from mcp_guard.trust_chain import run_step

    high = ChainStep(name="wire-transfer", required_tier=TrustTier.DEVELOPER, inputs=())
    with pytest.raises(ChainDeniedError) as caught:
        authorize_step(POLICY, high)
    assert caught.value.reason is DenialReason.LABEL_STRIPPED
    with pytest.raises(ChainDeniedError):
        run_step(POLICY, high, "never")
    low = ChainStep(name="internal", required_tier=TrustTier.UNTRUSTED, inputs=())
    assert authorize_step(POLICY, low).output_tier is TrustTier.UNTRUSTED
    assert run_step(POLICY, low, "result").tier is TrustTier.UNTRUSTED


def test_tamper_then_transform_does_not_launder() -> None:
    """Mutating the tier then transforming must not wash the label clean."""
    labeled = label("payload", Source(name="user-message"))
    object.__setattr__(labeled, "tier", TrustTier.DEVELOPER)
    with pytest.raises(ValueError, match="not intact"):
        map_value(labeled, "washed", operation="wash")
    with pytest.raises(ValueError, match="not intact"):
        combine([labeled], "washed", operation="wash")
    with pytest.raises(ChainDeniedError) as caught:
        sanitize(POLICY, labeled, "human-review", operation="wash")
    assert caught.value.reason is DenialReason.LABEL_TAMPERED


def test_event_claiming_false_parent_tier_rejected() -> None:
    """An event whose claimed input tier exceeds its parent output is forged."""
    from mcp_guard.trust_chain import LabelEvent

    original = label("payload", Source(name="user-message"))
    forged = LabelEvent.create(
        operation="wash",
        input_tiers=(TrustTier.DEVELOPER,),
        output_tier=TrustTier.DEVELOPER,
        sanitizer_id=None,
        parent_digests=(original.history[-1].digest,),
        sources=original.sources,
    )
    with pytest.raises(ValueError, match="not intact"):
        LabeledValue(
            value="payload",
            tier=TrustTier.DEVELOPER,
            sources=original.sources,
            history=(*original.history, forged),
        )
