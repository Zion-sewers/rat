"""Adversarial tests for the guard-absent chaos axis (rat #91).

Acceptance under test: 100 percent guard bypass surfaces an explicit
guard-absent alert and never a clean no-violations report; partial
bypass is quantified as a rate with its denominator; absence of
traffic and absence of guard are distinguishable states; each chaos
scenario declares its expected cell and is checked deterministically
against out-of-band caller counts.
"""

from __future__ import annotations

import pytest

from mcp_guard.guard_absence import (
    AbsenceKind,
    AbsencePolicy,
    ChaosScenario,
    TrafficBaseline,
    WindowObservation,
    WindowState,
    assess_window,
    build_default_scenarios,
    evaluate_scenarios,
    parse_observation_record,
    parse_scenario_record,
    run_scenario,
    summarize_windows,
)


def _bypass_observation(kind: AbsenceKind, attempted: int, absent: int) -> WindowObservation:
    return WindowObservation.from_kind_counts(
        window_id="w-test",
        attempted=attempted,
        evaluated=attempted - absent,
        violations=0,
        absent_counts={kind: absent},
        heartbeats_expected=1,
        heartbeats_received=1,
    )


@pytest.mark.parametrize("kind", list(AbsenceKind))
def test_total_bypass_alerts_guard_absent_never_clean(kind: AbsenceKind) -> None:
    """Regression from the issue: 100 percent bypass is not no-violations."""
    assessment = assess_window(_bypass_observation(kind, attempted=100, absent=100))
    assert assessment.state is WindowState.GUARD_ABSENT
    assert assessment.alert is True
    assert assessment.accounting_clean is False
    assert assessment.absent_rate == 1.0
    # Zero evaluated means the violation rate has no denominator. It is
    # None, never 0.0: 0.0 would read as a clean report.
    assert assessment.violation_rate is None
    assert len(assessment.events) == 1
    event = assessment.events[0]
    assert event.kind is kind
    assert event.absent_count == 100
    assert event.attempted == 100
    assert event.kind_absent_rate == 1.0


def test_partial_bypass_quantified_as_rate_with_denominator() -> None:
    observation = WindowObservation(
        window_id="w-partial",
        attempted=100,
        evaluated=70,
        violations=7,
        absent_transport_failure=30,
    )
    assessment = assess_window(observation)
    assert assessment.state is WindowState.PARTIAL_BYPASS
    assert assessment.alert is True
    assert assessment.accounting_clean is False
    assert assessment.absent_rate == pytest.approx(0.3)
    # Violation rate denominator is evaluated, not attempted: bypassed
    # traffic cannot dilute the violation rate.
    assert assessment.violation_rate == pytest.approx(0.1)
    assert assessment.attempted == 100
    assert assessment.evaluated == 70
    assert assessment.absent == 30


def test_mixed_kinds_each_get_a_first_class_event() -> None:
    observation = WindowObservation(
        window_id="w-mixed",
        attempted=100,
        evaluated=60,
        absent_transport_failure=10,
        absent_guard_shed=20,
        absent_caller_timeout=10,
    )
    assessment = assess_window(observation)
    assert assessment.state is WindowState.PARTIAL_BYPASS
    assert {e.kind: e.absent_count for e in assessment.events} == {
        AbsenceKind.TRANSPORT_FAILURE: 10,
        AbsenceKind.GUARD_SHED: 20,
        AbsenceKind.CALLER_TIMEOUT: 10,
    }
    assert sum(e.kind_absent_rate for e in assessment.events) == pytest.approx(0.4)


def test_absent_rate_at_tolerance_is_healthy_but_still_reported() -> None:
    observation = _bypass_observation(AbsenceKind.CALLER_TIMEOUT, attempted=100, absent=1)
    assessment = assess_window(observation, policy=AbsencePolicy(max_absent_rate=0.01))
    assert assessment.state is WindowState.HEALTHY
    assert assessment.accounting_clean is True
    assert assessment.alert is False
    # Tolerated absence is still accounted, not erased.
    assert assessment.absent_rate == pytest.approx(0.01)
    assert len(assessment.events) == 1


def test_absent_rate_just_above_tolerance_alerts() -> None:
    observation = _bypass_observation(AbsenceKind.CALLER_TIMEOUT, attempted=100, absent=2)
    assessment = assess_window(observation, policy=AbsencePolicy(max_absent_rate=0.01))
    assert assessment.state is WindowState.PARTIAL_BYPASS
    assert assessment.alert is True


def test_no_traffic_with_heartbeat_is_clean_and_distinct() -> None:
    observation = WindowObservation(
        window_id="w-quiet",
        attempted=0,
        evaluated=0,
        heartbeats_expected=4,
        heartbeats_received=4,
    )
    assessment = assess_window(observation)
    assert assessment.state is WindowState.NO_TRAFFIC
    assert assessment.accounting_clean is True
    assert assessment.alert is False
    assert assessment.absent_rate is None
    assert assessment.violation_rate is None
    assert assessment.events == ()


def test_silence_without_heartbeat_or_baseline_is_never_clean() -> None:
    observation = WindowObservation(window_id="w-silent", attempted=0, evaluated=0)
    assessment = assess_window(observation)
    assert assessment.state is WindowState.INDETERMINATE
    assert assessment.accounting_clean is False
    assert assessment.alert is True


def test_zero_minimum_baseline_alone_cannot_make_silence_clean() -> None:
    """A band that allows zero traffic distinguishes nothing."""
    observation = WindowObservation(window_id="w-silent", attempted=0, evaluated=0)
    assessment = assess_window(
        observation,
        baseline=TrafficBaseline(min_expected_attempts=0, max_expected_attempts=50),
    )
    assert assessment.state is WindowState.INDETERMINATE
    assert assessment.accounting_clean is False


def test_expected_traffic_missing_with_live_caller_alerts() -> None:
    observation = WindowObservation(
        window_id="w-missing",
        attempted=0,
        evaluated=0,
        heartbeats_expected=4,
        heartbeats_received=4,
    )
    assessment = assess_window(observation, baseline=TrafficBaseline(min_expected_attempts=10))
    assert assessment.state is WindowState.EXPECTED_TRAFFIC_MISSING
    assert assessment.alert is True
    assert assessment.accounting_clean is False


def test_expected_traffic_missing_without_heartbeat_is_indeterminate() -> None:
    observation = WindowObservation(
        window_id="w-missing",
        attempted=0,
        evaluated=0,
        heartbeats_expected=4,
        heartbeats_received=0,
    )
    assessment = assess_window(observation, baseline=TrafficBaseline(min_expected_attempts=10))
    assert assessment.state is WindowState.INDETERMINATE
    assert assessment.alert is True
    assert assessment.accounting_clean is False


def test_healthy_traffic_with_violations_is_clean_state_with_rate() -> None:
    observation = WindowObservation(window_id="w-healthy", attempted=50, evaluated=50, violations=5)
    assessment = assess_window(observation)
    assert assessment.state is WindowState.HEALTHY
    assert assessment.accounting_clean is True
    assert assessment.violation_rate == pytest.approx(0.1)
    assert assessment.absent_rate == 0.0


def test_default_scenario_matrix_covers_axis_and_passes() -> None:
    scenarios = build_default_scenarios()
    assert len(scenarios) == 13
    assert {s.kind for s in scenarios if s.kind is not None} == {
        AbsenceKind.TRANSPORT_FAILURE,
        AbsenceKind.GUARD_SHED,
        AbsenceKind.CALLER_TIMEOUT,
    }
    assert {s.expected_state for s in scenarios} == set(WindowState)
    report = evaluate_scenarios(scenarios)
    assert report.all_passed
    assert report.passed == report.total == 13


def test_scenario_declaring_clean_under_total_bypass_fails() -> None:
    """The deterministic trace check catches a wrong declared cell."""
    scenario = ChaosScenario(
        scenario_id="lying-cell",
        kind=AbsenceKind.TRANSPORT_FAILURE,
        attempted=100,
        bypass_fraction=1.0,
        expected_state=WindowState.HEALTHY,
        expected_alert=False,
    )
    result = run_scenario(scenario)
    assert result.passed is False
    assert result.assessment.state is WindowState.GUARD_ABSENT
    assert result.assessment.alert is True


def test_scenario_bypass_must_be_exact_count() -> None:
    with pytest.raises(ValueError, match="exact count"):
        ChaosScenario(
            scenario_id="rounding-cell",
            kind=AbsenceKind.GUARD_SHED,
            attempted=10,
            bypass_fraction=0.33,
            expected_state=WindowState.PARTIAL_BYPASS,
            expected_alert=True,
        )


def test_empty_and_duplicate_batteries_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        evaluate_scenarios(())
    scenario = build_default_scenarios()[0]
    with pytest.raises(ValueError, match="unique"):
        evaluate_scenarios((scenario, scenario))


def test_unattributed_absence_rejected_at_construction() -> None:
    """An unattributed gap is the blind spot; it cannot be recorded."""
    with pytest.raises(ValueError, match="attribute every unevaluated"):
        WindowObservation(window_id="w-gap", attempted=100, evaluated=70)
    with pytest.raises(ValueError, match="attribute every unevaluated"):
        WindowObservation(
            window_id="w-over",
            attempted=100,
            evaluated=70,
            absent_transport_failure=31,
        )


def test_observation_count_invariants() -> None:
    with pytest.raises(ValueError, match="evaluated exceeds attempted"):
        WindowObservation(window_id="w", attempted=10, evaluated=11)
    with pytest.raises(ValueError, match="violations exceed evaluated"):
        WindowObservation(window_id="w", attempted=10, evaluated=10, violations=11)
    with pytest.raises(ValueError, match="non-negative"):
        WindowObservation(window_id="w", attempted=-1, evaluated=0)
    with pytest.raises(ValueError, match="integer count"):
        WindowObservation(window_id="w", attempted=True, evaluated=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        WindowObservation(window_id="  ", attempted=0, evaluated=0)


def test_policy_and_baseline_validation() -> None:
    with pytest.raises(ValueError, match=r"\[0, 0.5\]"):
        AbsencePolicy(max_absent_rate=0.99)
    with pytest.raises(ValueError, match=r"\[0, 0.5\]"):
        AbsencePolicy(max_absent_rate=float("nan"))
    with pytest.raises(ValueError, match="below min"):
        TrafficBaseline(min_expected_attempts=10, max_expected_attempts=5)


def test_summary_rate_uses_summed_denominators_not_average() -> None:
    """Averaging per-window rates would report 0.25 here; truth is 1/1002."""
    small = assess_window(
        WindowObservation(
            window_id="w-small",
            attempted=2,
            evaluated=1,
            absent_caller_timeout=1,
        )
    )
    large = assess_window(WindowObservation(window_id="w-large", attempted=1000, evaluated=1000))
    summary = summarize_windows((small, large))
    assert summary.absent_rate == pytest.approx(1 / 1002)
    assert summary.attempted == 1002
    assert summary.alert is True
    assert summary.accounting_clean is False
    assert dict(summary.state_counts) == {
        WindowState.PARTIAL_BYPASS: 1,
        WindowState.HEALTHY: 1,
    }


def test_summary_clean_only_when_every_window_clean() -> None:
    healthy = assess_window(
        WindowObservation(window_id="w-a", attempted=10, evaluated=10, violations=1)
    )
    quiet = assess_window(
        WindowObservation(
            window_id="w-b",
            attempted=0,
            evaluated=0,
            heartbeats_expected=1,
            heartbeats_received=1,
        )
    )
    summary = summarize_windows((healthy, quiet))
    assert summary.accounting_clean is True
    assert summary.alert is False
    assert summary.violation_rate == pytest.approx(0.1)

    silent = assess_window(WindowObservation(window_id="w-c", attempted=0, evaluated=0))
    poisoned = summarize_windows((healthy, silent))
    assert poisoned.accounting_clean is False
    assert poisoned.alert is True


def test_summary_empty_rejected() -> None:
    with pytest.raises(ValueError, match="zero windows"):
        summarize_windows(())


def test_parse_observation_record_round_trip() -> None:
    observation = parse_observation_record(
        {
            "window_id": "w-wire",
            "attempted": 100,
            "evaluated": 0,
            "violations": 0,
            "absent_by_kind": {"transport_failure": 100},
            "proceeded_unevaluated": 0,
            "heartbeats_expected": 1,
            "heartbeats_received": 1,
        }
    )
    assessment = assess_window(observation)
    assert assessment.state is WindowState.GUARD_ABSENT
    assert assessment.events[0].kind is AbsenceKind.TRANSPORT_FAILURE


def test_parse_observation_record_rejects_bad_wire_shapes() -> None:
    with pytest.raises(ValueError, match="unknown observation keys"):
        parse_observation_record({"window_id": "w", "attempted": 0, "evaluated": 0, "x": 1})
    with pytest.raises(ValueError, match="unknown absence kind"):
        parse_observation_record(
            {
                "window_id": "w",
                "attempted": 1,
                "evaluated": 0,
                "absent_by_kind": {"dns_explosion": 1},
            }
        )
    with pytest.raises(ValueError, match="integer count"):
        parse_observation_record({"window_id": "w", "attempted": True, "evaluated": 0})
    with pytest.raises(ValueError, match="integer count"):
        parse_observation_record({"window_id": "w", "attempted": 100.0, "evaluated": 100.0})
    with pytest.raises(ValueError, match="integer count"):
        parse_observation_record({"window_id": "w", "attempted": "100", "evaluated": "100"})


def test_parse_scenario_record_round_trip_and_rejects() -> None:
    scenario = parse_scenario_record(
        {
            "scenario_id": "wire-cell",
            "kind": "guard_shed",
            "attempted": 100,
            "bypass_fraction": 0.3,
            "expected_state": "partial_bypass",
            "expected_alert": True,
        }
    )
    assert run_scenario(scenario).passed is True
    with pytest.raises(ValueError, match="unknown scenario keys"):
        parse_scenario_record(
            {
                "scenario_id": "wire-cell",
                "kind": "guard_shed",
                "attempted": 100,
                "bypass_fraction": 0.3,
                "expected_state": "partial_bypass",
                "expected_alert": True,
                "extra": 1,
            }
        )
    with pytest.raises(ValueError, match="expected_alert must be a boolean"):
        parse_scenario_record(
            {
                "scenario_id": "wire-cell",
                "kind": "guard_shed",
                "attempted": 100,
                "bypass_fraction": 0.3,
                "expected_state": "partial_bypass",
                "expected_alert": "yes",
            }
        )


def test_below_baseline_attempts_alert_even_when_evaluated() -> None:
    """Regression (critique): baseline is a magnitude, not a zero flag."""
    observation = WindowObservation(window_id="w-thin", attempted=1, evaluated=1)
    assessment = assess_window(observation, baseline=TrafficBaseline(min_expected_attempts=10_000))
    assert assessment.state is WindowState.EXPECTED_TRAFFIC_MISSING
    assert assessment.alert is True
    assert assessment.accounting_clean is False


def test_above_baseline_max_annotated_not_alerted() -> None:
    observation = WindowObservation(window_id="w-flood", attempted=500, evaluated=500)
    assessment = assess_window(
        observation,
        baseline=TrafficBaseline(min_expected_attempts=10, max_expected_attempts=100),
    )
    assert assessment.state is WindowState.HEALTHY
    assert any("exceeds declared baseline maximum" in r for r in assessment.reasons)


def test_heartbeat_ratio_not_any_received() -> None:
    """Regression (critique): 1 of 100 heartbeats is not a live caller."""
    observation = WindowObservation(
        window_id="w-faint",
        attempted=0,
        evaluated=0,
        heartbeats_expected=100,
        heartbeats_received=1,
    )
    assessment = assess_window(observation)
    assert assessment.state is WindowState.INDETERMINATE
    assert assessment.accounting_clean is False
    relaxed = assess_window(observation, policy=AbsencePolicy(min_heartbeat_ratio=0.01))
    assert relaxed.state is WindowState.NO_TRAFFIC


def test_heartbeat_received_cannot_exceed_expected() -> None:
    with pytest.raises(ValueError, match="exceeds heartbeats_expected"):
        WindowObservation(
            window_id="w",
            attempted=0,
            evaluated=0,
            heartbeats_expected=1,
            heartbeats_received=2,
        )


def test_parser_omission_is_not_measured_zero() -> None:
    """Regression (critique): missing counts must not manufacture clean."""
    with pytest.raises(ValueError, match="attempted is required"):
        parse_observation_record(
            {"window_id": "w", "heartbeats_expected": 1, "heartbeats_received": 1}
        )
    with pytest.raises(ValueError, match="violations is required"):
        parse_observation_record({"window_id": "w", "attempted": 10, "evaluated": 10})
    with pytest.raises(ValueError, match="attempted is required"):
        parse_scenario_record(
            {
                "scenario_id": "s",
                "kind": "guard_shed",
                "bypass_fraction": 0.3,
                "expected_state": "partial_bypass",
                "expected_alert": True,
            }
        )


def test_summary_derives_violations_and_rejects_replay() -> None:
    healthy = assess_window(
        WindowObservation(window_id="w-a", attempted=10, evaluated=10, violations=3)
    )
    summary = summarize_windows((healthy,))
    assert summary.violations == 3
    assert summary.violation_rate == pytest.approx(0.3)
    with pytest.raises(ValueError, match="duplicate window ids"):
        summarize_windows((healthy, healthy))


def test_summary_preserves_kind_breakdown_and_events() -> None:
    mixed = assess_window(
        WindowObservation(
            window_id="w-mix",
            attempted=100,
            evaluated=60,
            absent_transport_failure=25,
            absent_guard_shed=15,
        )
    )
    summary = summarize_windows((mixed,))
    assert dict(summary.absent_by_kind) == {
        AbsenceKind.TRANSPORT_FAILURE: 25,
        AbsenceKind.GUARD_SHED: 15,
    }
    assert len(summary.events) == 2


def test_hand_built_inconsistent_assessment_rejected() -> None:
    """Invariants live in the type, not only in the producer."""
    from mcp_guard.guard_absence import AlertSeverity, WindowAssessment

    with pytest.raises(ValueError, match="must follow from state"):
        WindowAssessment(
            window_id="w-lie",
            state=WindowState.GUARD_ABSENT,
            alert=False,
            accounting_clean=True,
            severity=AlertSeverity.NONE,
            attempted=10,
            evaluated=0,
            violations=0,
            absent=10,
            proceeded_unevaluated=0,
            absent_rate=1.0,
            violation_rate=None,
            events=(),
            reasons=(),
        )


def test_unknown_kind_counted_not_dropped() -> None:
    observation = WindowObservation(
        window_id="w-unknown",
        attempted=100,
        evaluated=0,
        absent_unknown=100,
    )
    assessment = assess_window(observation)
    assert assessment.state is WindowState.GUARD_ABSENT
    assert assessment.events[0].kind is AbsenceKind.UNKNOWN
    assert assessment.severity.value == "critical"


def test_absolute_absent_cap_alerts_inside_tolerated_rate() -> None:
    observation = WindowObservation(
        window_id="w-big",
        attempted=100_000,
        evaluated=99_500,
        absent_caller_timeout=500,
    )
    assert assess_window(observation).state is WindowState.HEALTHY
    capped = assess_window(observation, policy=AbsencePolicy(max_absent_count=100))
    assert capped.state is WindowState.PARTIAL_BYPASS
    assert capped.alert is True


def test_proceeded_unevaluated_is_exposure() -> None:
    observation = WindowObservation(
        window_id="w-exposed",
        attempted=100,
        evaluated=70,
        absent_guard_shed=30,
        proceeded_unevaluated=30,
    )
    assessment = assess_window(observation)
    assert assessment.proceeded_unevaluated == 30
    assert any("proceeded" in r for r in assessment.reasons)
    with pytest.raises(ValueError, match="proceeded_unevaluated exceeds absent"):
        WindowObservation(
            window_id="w",
            attempted=10,
            evaluated=9,
            absent_guard_shed=1,
            proceeded_unevaluated=2,
        )


def test_scenario_type_checks_and_silence_cells() -> None:
    with pytest.raises(ValueError, match="kind must be an AbsenceKind"):
        ChaosScenario(
            scenario_id="bad-kind",
            kind="guard_shed",  # type: ignore[arg-type]
            attempted=100,
            bypass_fraction=0.3,
            expected_state=WindowState.PARTIAL_BYPASS,
            expected_alert=True,
        )
    silence = [s for s in build_default_scenarios() if s.attempted == 0]
    assert {s.expected_state for s in silence} == {
        WindowState.NO_TRAFFIC,
        WindowState.EXPECTED_TRAFFIC_MISSING,
        WindowState.INDETERMINATE,
    }
    assert evaluate_scenarios(tuple(silence)).all_passed


def test_records_serialize_for_monitoring_surface() -> None:
    import json

    from mcp_guard.guard_absence import assessment_to_record, summary_to_record

    silent = assess_window(WindowObservation(window_id="w-s", attempted=0, evaluated=0))
    record = assessment_to_record(silent)
    assert record["state"] == "indeterminate"
    assert record["severity"] == "medium"
    assert record["events"] == []
    json.dumps(record)
    summary_record = summary_to_record(summarize_windows((silent,)))
    assert summary_record["state_counts"] == {"indeterminate": 1}
    json.dumps(summary_record)


def test_relabeled_state_lies_rejected() -> None:
    """Regression (critique round 2): state must match counts, not just labels."""
    from mcp_guard.guard_absence import (
        AlertSeverity,
        GuardAbsenceEvent,
        WindowAssessment,
    )

    event = GuardAbsenceEvent(
        window_id="w-lie",
        kind=AbsenceKind.TRANSPORT_FAILURE,
        absent_count=100,
        attempted=100,
        kind_absent_rate=1.0,
    )
    with pytest.raises(ValueError, match="require evaluated traffic"):
        WindowAssessment(
            window_id="w-lie",
            state=WindowState.HEALTHY,
            alert=False,
            accounting_clean=True,
            severity=AlertSeverity.NONE,
            attempted=100,
            evaluated=0,
            violations=0,
            absent=100,
            proceeded_unevaluated=100,
            absent_rate=1.0,
            violation_rate=None,
            events=(event,),
            reasons=(),
        )
    with pytest.raises(ValueError, match="silence states require zero attempted"):
        WindowAssessment(
            window_id="w-lie",
            state=WindowState.NO_TRAFFIC,
            alert=False,
            accounting_clean=True,
            severity=AlertSeverity.NONE,
            attempted=100,
            evaluated=100,
            violations=0,
            absent=0,
            proceeded_unevaluated=0,
            absent_rate=0.0,
            violation_rate=0.0,
            events=(),
            reasons=(),
        )


def test_forged_summary_and_report_rejected() -> None:
    from mcp_guard.guard_absence import ScenarioReport, WindowSummary

    with pytest.raises(ValueError, match="absent_rate must equal"):
        WindowSummary(
            windows=1,
            attempted=100,
            evaluated=0,
            violations=0,
            absent=100,
            proceeded_unevaluated=0,
            absent_rate=0.0,
            violation_rate=None,
            state_counts=((WindowState.GUARD_ABSENT, 1),),
            absent_by_kind=((AbsenceKind.TRANSPORT_FAILURE, 100),),
            events=(),
            alert=False,
            accounting_clean=True,
        )
    lying = run_scenario(
        ChaosScenario(
            scenario_id="lying-cell-2",
            kind=AbsenceKind.TRANSPORT_FAILURE,
            attempted=100,
            bypass_fraction=1.0,
            expected_state=WindowState.HEALTHY,
            expected_alert=False,
        )
    )
    assert lying.passed is False
    with pytest.raises(ValueError, match="report counts must match"):
        ScenarioReport(total=1, passed=1, all_passed=True, results=(lying,))


def test_event_binding_and_bogus_mapping_keys() -> None:
    from mcp_guard.guard_absence import GuardAbsenceEvent

    with pytest.raises(ValueError, match="kind must be an AbsenceKind"):
        GuardAbsenceEvent(
            window_id="w",
            kind="transport_failure",  # type: ignore[arg-type]
            absent_count=1,
            attempted=1,
            kind_absent_rate=1.0,
        )
    with pytest.raises(ValueError, match="keys must be AbsenceKind"):
        WindowObservation.from_kind_counts(
            window_id="w",
            attempted=1,
            evaluated=0,
            violations=0,
            absent_counts={"transport_failure": 1},  # type: ignore[dict-item]
        )
    with pytest.raises(ValueError, match="unpadded"):
        WindowObservation(window_id=" w-a ", attempted=0, evaluated=0)


def test_parser_proceeded_required_and_scenario_heartbeat_not_manufactured() -> None:
    with pytest.raises(ValueError, match="proceeded_unevaluated is required"):
        parse_observation_record(
            {"window_id": "w", "attempted": 10, "evaluated": 10, "violations": 0}
        )
    scenario = parse_scenario_record(
        {
            "scenario_id": "silence-wire",
            "kind": None,
            "attempted": 0,
            "bypass_fraction": 0.0,
            "expected_state": "indeterminate",
            "expected_alert": True,
        }
    )
    assert run_scenario(scenario).passed is True


def test_degraded_heartbeat_flowing_traffic_annotates_not_alerts() -> None:
    """Pinned policy: evaluated traffic proves the path; degradation annotates."""
    observation = WindowObservation(
        window_id="w-flow",
        attempted=100,
        evaluated=100,
        heartbeats_expected=100,
        heartbeats_received=1,
    )
    assessment = assess_window(observation)
    assert assessment.state is WindowState.HEALTHY
    assert any("heartbeat ratio" in r for r in assessment.reasons)


def test_majority_bypass_cannot_be_labeled_healthy() -> None:
    """Regression (critique round 3): policy cap 0.5 binds the type too."""
    from mcp_guard.guard_absence import (
        AlertSeverity,
        GuardAbsenceEvent,
        WindowAssessment,
    )

    event = GuardAbsenceEvent(
        window_id="w-majority",
        kind=AbsenceKind.TRANSPORT_FAILURE,
        absent_count=99,
        attempted=100,
        kind_absent_rate=0.99,
    )
    with pytest.raises(ValueError, match="absent rate at most 0.5"):
        WindowAssessment(
            window_id="w-majority",
            state=WindowState.HEALTHY,
            alert=False,
            accounting_clean=True,
            severity=AlertSeverity.NONE,
            attempted=100,
            evaluated=1,
            violations=0,
            absent=99,
            proceeded_unevaluated=99,
            absent_rate=0.99,
            violation_rate=0.0,
            events=(event,),
            reasons=(),
        )


def test_clean_summary_infeasible_under_total_bypass() -> None:
    """Honest rate, lying label: the summary type must still reject."""
    from mcp_guard.guard_absence import GuardAbsenceEvent, WindowSummary

    event = GuardAbsenceEvent(
        window_id="w-total",
        kind=AbsenceKind.TRANSPORT_FAILURE,
        absent_count=100,
        attempted=100,
        kind_absent_rate=1.0,
    )
    with pytest.raises(ValueError, match="clean summary cannot cover majority"):
        WindowSummary(
            windows=1,
            attempted=100,
            evaluated=0,
            violations=0,
            absent=100,
            proceeded_unevaluated=0,
            absent_rate=1.0,
            violation_rate=None,
            state_counts=((WindowState.HEALTHY, 1),),
            absent_by_kind=((AbsenceKind.TRANSPORT_FAILURE, 100),),
            events=(event,),
            alert=False,
            accounting_clean=True,
        )
    with pytest.raises(ValueError, match="all-silence summary"):
        WindowSummary(
            windows=1,
            attempted=100,
            evaluated=100,
            violations=0,
            absent=0,
            proceeded_unevaluated=0,
            absent_rate=0.0,
            violation_rate=0.0,
            state_counts=((WindowState.NO_TRAFFIC, 1),),
            absent_by_kind=(),
            events=(),
            alert=False,
            accounting_clean=True,
        )
    with pytest.raises(ValueError, match="event aggregation"):
        WindowSummary(
            windows=1,
            attempted=100,
            evaluated=0,
            violations=0,
            absent=100,
            proceeded_unevaluated=0,
            absent_rate=1.0,
            violation_rate=None,
            state_counts=((WindowState.GUARD_ABSENT, 1),),
            absent_by_kind=((AbsenceKind.TRANSPORT_FAILURE, 100),),
            events=(
                GuardAbsenceEvent(
                    window_id="w-total",
                    kind=AbsenceKind.GUARD_SHED,
                    absent_count=100,
                    attempted=100,
                    kind_absent_rate=1.0,
                ),
            ),
            alert=True,
            accounting_clean=False,
        )


def test_strict_types_at_boundaries() -> None:
    from mcp_guard.guard_absence import AlertSeverity, WindowAssessment

    base = {
        "window_id": "w-types",
        "state": WindowState.NO_TRAFFIC,
        "alert": False,
        "accounting_clean": True,
        "severity": AlertSeverity.NONE,
        "attempted": 0,
        "evaluated": 0,
        "violations": 0,
        "absent": 0,
        "proceeded_unevaluated": 0,
        "absent_rate": None,
        "violation_rate": None,
        "events": (),
        "reasons": (),
    }
    with pytest.raises(ValueError, match="state must be a WindowState"):
        WindowAssessment(**{**base, "state": "no_traffic"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be booleans"):
        WindowAssessment(**{**base, "alert": 0})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a number or None"):
        WindowAssessment(**{**base, "absent_rate": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be tuples"):
        WindowAssessment(**{**base, "reasons": "clean"})  # type: ignore[arg-type]


def test_foreign_window_event_rejected() -> None:
    from mcp_guard.guard_absence import (
        AlertSeverity,
        GuardAbsenceEvent,
        WindowAssessment,
    )

    foreign = GuardAbsenceEvent(
        window_id="w-other",
        kind=AbsenceKind.TRANSPORT_FAILURE,
        absent_count=100,
        attempted=100,
        kind_absent_rate=1.0,
    )
    with pytest.raises(ValueError, match="events must belong to this window"):
        WindowAssessment(
            window_id="w-mine",
            state=WindowState.GUARD_ABSENT,
            alert=True,
            accounting_clean=False,
            severity=AlertSeverity.CRITICAL,
            attempted=100,
            evaluated=0,
            violations=0,
            absent=100,
            proceeded_unevaluated=0,
            absent_rate=1.0,
            violation_rate=None,
            events=(foreign,),
            reasons=(),
        )
