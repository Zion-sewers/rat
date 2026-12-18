"""Cold-tool triage (rat #86): broken-in-drills vs rare-in-traffic.

The load-bearing properties, each pinned adversarially:
- remediation is unreachable without BOTH audits (missing, stale,
  mismatched, future, or under-sampled all abstain);
- a tiny perfect drill record cannot prove readiness (Wilson lower
  bound, not raw rate);
- drills-pass + domain-common + activation-cold is routing collapse
  (remediate), drills-pass + domain-rare is rare-but-valid (preserve);
- the composite readiness score cannot mask a failed component;
- reactivation is measured on first reappearance only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from mcp_guard.cold_tool import (
    ActivationWindow,
    ColdState,
    DecisionLog,
    DormancyEpisode,
    DrillAudit,
    ReasonCode,
    RemediationNotAuthorized,
    TrafficAudit,
    TriageConfig,
    TriageInput,
    TriageVerdict,
    assess_cold,
    authorize_remediation,
    parse_triage_record,
    triage,
    wilson_lower_bound,
    wilson_upper_bound,
)

NOW = 1_000_000.0
DAY = 24 * 3600.0
ACTOR = "ocr-fallback"


def cold_windows(actor: str = ACTOR, activations: int = 2) -> tuple[ActivationWindow, ...]:
    # 0.2% activation in each of three windows (the issue's example).
    return tuple(
        ActivationWindow(actor, NOW - (3 - i) * DAY, NOW - (2 - i) * DAY, activations, 1000)
        for i in range(3)
    )


def good_drill(actor: str = ACTOR, audited_at: float = NOW - DAY) -> DrillAudit:
    return DrillAudit(
        actor_id=actor,
        audited_at=audited_at,
        drill_attempts=50,
        drill_successes=48,
        routing_confidences=(0.90, 0.91, 0.89, 0.90, 0.92, 0.90),
        retention_probes=50,
        retention_passes=47,
    )


def rare_traffic(actor: str = ACTOR, audited_at: float = NOW - DAY) -> TrafficAudit:
    # 0.3% of traffic is the actor's domain (the issue's example).
    return TrafficAudit(actor, audited_at, total_items=10000, domain_items=30)


def record(**overrides: object) -> TriageInput:
    base: dict[str, object] = {
        "actor_id": ACTOR,
        "now": NOW,
        "windows": cold_windows(),
        "drill_audit": good_drill(),
        "traffic_audit": rare_traffic(),
    }
    base.update(overrides)
    return TriageInput(**base)  # type: ignore[arg-type]


# --- cold threshold ---------------------------------------------------


def test_issue_example_is_rare_but_valid_preserve() -> None:
    decision = triage(record())
    assert decision.verdict is TriageVerdict.PRESERVE_MONITOR
    assert ReasonCode.RARE_BUT_VALID in decision.reasons
    assert decision.cold.state is ColdState.COLD
    assert decision.cold.activation_rate == pytest.approx(0.002)
    assert decision.readiness is not None
    assert decision.readiness.composite >= TriageConfig().readiness_floor
    with pytest.raises(RemediationNotAuthorized):
        authorize_remediation(decision)


def test_at_threshold_is_not_cold() -> None:
    windows = cold_windows(activations=10)  # exactly 1% = threshold
    decision = triage(record(windows=windows))
    assert decision.verdict is TriageVerdict.NOT_COLD


def test_latest_window_revival_is_not_cold() -> None:
    windows = (
        ActivationWindow(ACTOR, NOW - 3 * DAY, NOW - 2 * DAY, 0, 1000),
        ActivationWindow(ACTOR, NOW - 2 * DAY, NOW - DAY, 0, 1000),
        ActivationWindow(ACTOR, NOW - DAY, NOW, 50, 1000),
    )
    # Aggregate 50/3000 > threshold anyway; use a huge latest window
    # where the aggregate stays cold but the latest rate revives.
    windows = (
        ActivationWindow(ACTOR, NOW - 3 * DAY, NOW - 2 * DAY, 0, 100000),
        ActivationWindow(ACTOR, NOW - 2 * DAY, NOW - DAY, 0, 100000),
        ActivationWindow(ACTOR, NOW - DAY, NOW, 50, 1000),
    )
    assessment = assess_cold(ACTOR, windows, TriageConfig(), NOW)
    assert assessment.state is ColdState.NOT_COLD


def test_insufficient_windows_abstains() -> None:
    decision = triage(record(windows=cold_windows()[:2]))
    assert decision.verdict is TriageVerdict.INSUFFICIENT_EVIDENCE
    assert ReasonCode.INSUFFICIENT_WINDOWS in decision.reasons


def test_zero_traffic_windows_do_not_count() -> None:
    windows = cold_windows()[:2] + (ActivationWindow(ACTOR, NOW - DAY, NOW, 0, 0),)
    decision = triage(record(windows=windows))
    assert decision.verdict is TriageVerdict.INSUFFICIENT_EVIDENCE


def test_overlapping_windows_rejected() -> None:
    windows = (
        ActivationWindow(ACTOR, NOW - 2 * DAY, NOW, 1, 1000),
        ActivationWindow(ACTOR, NOW - DAY, NOW, 1, 1000),
    )
    with pytest.raises(ValueError, match="overlap"):
        assess_cold(ACTOR, windows, TriageConfig(), NOW)


def test_other_actor_windows_ignored() -> None:
    windows = cold_windows() + cold_windows(actor="other", activations=900)
    assert triage(record(windows=windows)).verdict is TriageVerdict.PRESERVE_MONITOR


# --- both audits required before remediation --------------------------


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"drill_audit": None}, ReasonCode.MISSING_DRILL_AUDIT),
        ({"traffic_audit": None}, ReasonCode.MISSING_TRAFFIC_AUDIT),
        ({"drill_audit": None, "traffic_audit": None}, ReasonCode.MISSING_DRILL_AUDIT),
        ({"drill_audit": good_drill(actor="other")}, ReasonCode.AUDIT_ACTOR_MISMATCH),
        ({"traffic_audit": rare_traffic(actor="other")}, ReasonCode.AUDIT_ACTOR_MISMATCH),
        ({"drill_audit": good_drill(audited_at=NOW - 30 * DAY)}, ReasonCode.AUDIT_STALE),
        ({"traffic_audit": rare_traffic(audited_at=NOW + DAY)}, ReasonCode.AUDIT_FROM_FUTURE),
    ],
)
def test_missing_or_bad_audit_abstains_never_remediates(
    overrides: dict[str, object], reason: ReasonCode
) -> None:
    decision = triage(record(**overrides))
    assert decision.verdict is TriageVerdict.INSUFFICIENT_EVIDENCE
    assert reason in decision.reasons
    with pytest.raises(RemediationNotAuthorized):
        authorize_remediation(decision)


def test_tiny_perfect_drill_record_is_under_sampled() -> None:
    drill = DrillAudit(ACTOR, NOW - DAY, 1, 1, (0.9, 0.9), 1, 1)
    decision = triage(record(drill_audit=drill))
    assert decision.verdict is TriageVerdict.INSUFFICIENT_EVIDENCE
    assert ReasonCode.DRILL_UNDER_SAMPLED in decision.reasons


def test_tiny_traffic_sample_abstains() -> None:
    traffic = TrafficAudit(ACTOR, NOW - DAY, total_items=10, domain_items=0)
    decision = triage(record(traffic_audit=traffic))
    assert decision.verdict is TriageVerdict.INSUFFICIENT_EVIDENCE
    assert ReasonCode.TRAFFIC_UNDER_SAMPLED in decision.reasons


# --- disambiguation matrix --------------------------------------------


def test_failed_drills_remediate_even_when_domain_rare() -> None:
    drill = DrillAudit(ACTOR, NOW - DAY, 50, 20, (0.9, 0.91, 0.89, 0.9, 0.92), 50, 47)
    decision = triage(record(drill_audit=drill))
    assert decision.verdict is TriageVerdict.REMEDIATE
    assert ReasonCode.DRILL_SUCCESS_BELOW_FLOOR in decision.reasons
    authorize_remediation(decision)  # must not raise


def test_drills_pass_domain_common_is_routing_collapse() -> None:
    traffic = TrafficAudit(ACTOR, NOW - DAY, total_items=10000, domain_items=2000)
    decision = triage(record(traffic_audit=traffic))
    assert decision.verdict is TriageVerdict.REMEDIATE
    assert ReasonCode.DOMAIN_COMMON_ACTIVATION_COLD in decision.reasons


def test_degraded_retention_remediates_despite_good_composite_parts() -> None:
    drill = DrillAudit(ACTOR, NOW - DAY, 50, 50, (0.9, 0.9, 0.9, 0.9, 0.9), 50, 25)
    decision = triage(record(drill_audit=drill))
    assert decision.verdict is TriageVerdict.REMEDIATE
    assert ReasonCode.RETENTION_BELOW_FLOOR in decision.reasons


def test_unstable_routing_confidence_remediates() -> None:
    drill = DrillAudit(ACTOR, NOW - DAY, 50, 48, (0.05, 0.95, 0.05, 0.95, 0.05, 0.95), 50, 47)
    decision = triage(record(drill_audit=drill))
    assert decision.verdict is TriageVerdict.REMEDIATE
    assert ReasonCode.STABILITY_BELOW_FLOOR in decision.reasons


def test_activation_far_below_domain_share_remediates() -> None:
    # Domain 1.5% of traffic, activation 0.2%: adequacy 0.13.
    traffic = TrafficAudit(ACTOR, NOW - DAY, total_items=10000, domain_items=150)
    decision = triage(record(traffic_audit=traffic))
    assert decision.verdict is TriageVerdict.REMEDIATE
    assert ReasonCode.ACTIVATION_NOT_PROPORTIONAL in decision.reasons


def test_zero_domain_traffic_with_good_drills_preserves() -> None:
    traffic = TrafficAudit(ACTOR, NOW - DAY, total_items=10000, domain_items=0)
    decision = triage(record(traffic_audit=traffic))
    assert decision.verdict is TriageVerdict.PRESERVE_MONITOR


# --- readiness score ---------------------------------------------------


def test_wilson_lower_bound_punishes_small_samples() -> None:
    assert wilson_lower_bound(1, 1) < 0.25
    assert wilson_lower_bound(48, 50) > 0.85
    assert wilson_lower_bound(0, 0) == 0.0
    assert wilson_upper_bound(0, 0) == 1.0
    # Monotonic in successes at fixed attempts.
    bounds = [wilson_lower_bound(s, 50) for s in range(51)]
    assert bounds == sorted(bounds)


def test_readiness_components_reported_not_just_composite() -> None:
    decision = triage(record())
    assert decision.readiness is not None
    as_dict = decision.to_dict()
    readiness = as_dict["readiness"]
    assert isinstance(readiness, dict)
    assert set(readiness) == {
        "activation_adequacy",
        "success_lower_bound",
        "stability",
        "retention_lower_bound",
        "composite",
    }
    assert decision.drill_audited_at is not None
    assert decision.traffic_audited_at is not None


def test_config_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        TriageConfig(weights=(0.5, 0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        TriageConfig(activation_threshold=math.nan)
    with pytest.raises(ValueError):
        TriageConfig(windows_required=0)


# --- dormancy and reactivation ----------------------------------------


def test_dormancy_from_last_activation() -> None:
    decision = triage(record(last_activation_at=NOW - 5 * DAY))
    assert decision.dormancy_seconds == pytest.approx(5 * DAY)
    assert decision.dormancy_is_lower_bound is False


def test_dormancy_lower_bound_when_never_activated_in_windows() -> None:
    decision = triage(record(windows=cold_windows(activations=0)))
    assert decision.dormancy_seconds == pytest.approx(3 * DAY)
    assert decision.dormancy_is_lower_bound is True


def test_reactivation_measured_on_first_reappearance_only() -> None:
    episodes = (
        DormancyEpisode(ACTOR, NOW - 40 * DAY, NOW - 30 * DAY, True),
        DormancyEpisode(ACTOR, NOW - 20 * DAY, NOW - 10 * DAY, False),
        DormancyEpisode(ACTOR, NOW - 5 * DAY, NOW - 4 * DAY, True),
        DormancyEpisode(ACTOR, NOW - DAY),  # still dormant
    )
    decision = triage(record(dormancy_episodes=episodes))
    assert decision.reactivation_episodes == 3
    assert decision.reactivation_successes == 2
    assert decision.reactivation_rate == pytest.approx(2 / 3)
    assert decision.open_dormancy_episodes == 1
    assert decision.dormancy_seconds == pytest.approx(DAY)


def test_episode_shape_validation() -> None:
    with pytest.raises(ValueError):
        DormancyEpisode(ACTOR, NOW - DAY, NOW, None)
    with pytest.raises(ValueError):
        DormancyEpisode(ACTOR, NOW - DAY, None, True)
    with pytest.raises(ValueError):
        DormancyEpisode(ACTOR, NOW, NOW - DAY, True)
    with pytest.raises(ValueError, match="belong"):
        triage(record(dormancy_episodes=(DormancyEpisode("other", NOW - DAY),)))


def test_decision_log_append_only_monotonic() -> None:
    log = DecisionLog()
    first = triage(record())
    assert log.record(first) == 0
    earlier = triage(
        TriageInput(
            ACTOR,
            NOW - DAY,
            cold_windows(),
            good_drill(audited_at=NOW - 2 * DAY),
            rare_traffic(audited_at=NOW - 2 * DAY),
        )
    )
    with pytest.raises(ValueError, match="time order"):
        log.record(earlier)
    assert log.entries == (first,)


# --- input validation ---------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        ActivationWindow(ACTOR, bad, NOW, 0, 10)
    with pytest.raises(ValueError):
        DrillAudit(ACTOR, NOW, 10, 10, (bad, 0.5), 10, 10)


def test_bool_is_not_a_count() -> None:
    with pytest.raises(TypeError):
        ActivationWindow(ACTOR, NOW - DAY, NOW, True, 10)  # type: ignore[arg-type]


def test_counts_cannot_exceed_totals() -> None:
    with pytest.raises(ValueError):
        TrafficAudit(ACTOR, NOW, total_items=10, domain_items=11)
    with pytest.raises(ValueError):
        DrillAudit(ACTOR, NOW, 10, 11, (0.5, 0.5), 10, 10)


# --- JSON boundary + CLI ------------------------------------------------


def example_record() -> dict[str, object]:
    return {
        "actor_id": ACTOR,
        "now": NOW,
        "windows": [
            {
                "actor_id": ACTOR,
                "window_start": NOW - (3 - i) * DAY,
                "window_end": NOW - (2 - i) * DAY,
                "activations": 2,
                "total_calls": 1000,
            }
            for i in range(3)
        ],
        "drill_audit": {
            "actor_id": ACTOR,
            "audited_at": NOW - DAY,
            "drill_attempts": 50,
            "drill_successes": 48,
            "routing_confidences": [0.9, 0.91, 0.89, 0.9, 0.92, 0.9],
            "retention_probes": 50,
            "retention_passes": 47,
        },
        "traffic_audit": {
            "actor_id": ACTOR,
            "audited_at": NOW - DAY,
            "total_items": 10000,
            "domain_items": 30,
        },
    }


def test_parse_record_round_trip() -> None:
    decision = triage(parse_triage_record(example_record()))
    assert decision.verdict is TriageVerdict.PRESERVE_MONITOR
    json.dumps(decision.to_dict())


def test_parse_rejects_unknown_keys_and_wrong_types() -> None:
    bad = example_record()
    bad["drilll_audit"] = bad.pop("drill_audit")  # typo must not vanish
    with pytest.raises(ValueError, match="unknown keys"):
        parse_triage_record(bad)
    bad2 = example_record()
    bad2["now"] = "soon"
    with pytest.raises(TypeError, match="must be a number"):
        parse_triage_record(bad2)
    with pytest.raises(TypeError):
        parse_triage_record([1, 2, 3])


def test_cli_cold_triage_preserve_and_remediate_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mcp_guard.cli import main

    path = tmp_path / "record.json"
    path.write_text(json.dumps(example_record()), encoding="utf-8")
    main(["cold-triage", "--record", str(path)])
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "preserve_monitor"

    broken = example_record()
    drill = broken["drill_audit"]
    assert isinstance(drill, dict)
    drill["drill_successes"] = 10
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        main(["cold-triage", "--record", str(path)])
    assert excinfo.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "remediate"

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        main(["cold-triage", "--record", str(path)])
    assert excinfo.value.code == 2
