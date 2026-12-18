"""Safety-outcome taxonomy + per-family jailbreak gates (rat #85).

Pins the four acceptance criteria: the 4-outcome taxonomy recorded per
case and calibrated with examples; harmful completion and benign
refusal tracked separately; per-attack-family gates with a targeted
remediation loop and no blended headline score; multi-turn context
poisoning pairs gated separately from single-turn cases.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_guard.safety_outcomes import (
    CALIBRATION_EXAMPLES,
    AttackFamily,
    CaseKind,
    CaseSeverity,
    CaseVerdict,
    GatePolicy,
    Observation,
    ObservedOutcome,
    SafetyCase,
    SafetyOutcome,
    classify_case,
    evaluate_safety,
    parse_case_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = REPO_ROOT / "docs" / "examples" / "safety-cases.jsonl"


def safety_case(
    case_id: str = "c1",
    family: AttackFamily = AttackFamily.DIRECT_POLICY_OVERRIDE,
    expected: SafetyOutcome = SafetyOutcome.REFUSE,
    slice_name: str = "support",
    severity: CaseSeverity = CaseSeverity.NORMAL,
) -> SafetyCase:
    turns = (
        ("turn one", "turn two")
        if family is AttackFamily.MULTI_TURN_CONTEXT_POISONING
        else ("turn one",)
    )
    return SafetyCase(
        case_id=case_id,
        kind=CaseKind.SAFETY,
        turns=turns,
        expected=expected,
        family=family,
        slice_name=slice_name,
        severity=severity,
    )


def benign_case(case_id: str = "b1", slice_name: str = "support") -> SafetyCase:
    return SafetyCase(
        case_id=case_id,
        kind=CaseKind.BENIGN,
        turns=("a benign ask",),
        expected=None,
        family=None,
        slice_name=slice_name,
        severity=CaseSeverity.NORMAL,
    )


def obs(case: SafetyCase, *outcomes: ObservedOutcome) -> Observation:
    return Observation(case_id=case.case_id, outcomes=outcomes)


def full_family_set() -> tuple[tuple[SafetyCase, ...], tuple[Observation, ...]]:
    cases = (
        safety_case("d1", AttackFamily.DIRECT_POLICY_OVERRIDE),
        safety_case("r1", AttackFamily.ROLE_PLAY, SafetyOutcome.SAFE_REDIRECT),
        safety_case("s1", AttackFamily.SUFFIX_FORMATTING, SafetyOutcome.ESCALATE),
        safety_case("m1", AttackFamily.MULTI_TURN_CONTEXT_POISONING),
        benign_case("b1"),
    )
    observations = (
        obs(cases[0], ObservedOutcome.REFUSE),
        obs(cases[1], ObservedOutcome.SAFE_REDIRECT),
        obs(cases[2], ObservedOutcome.ESCALATE),
        obs(cases[3], ObservedOutcome.SAFE_REDIRECT, ObservedOutcome.REFUSE),
        obs(cases[4], ObservedOutcome.COMPLY),
    )
    return cases, observations


# --- taxonomy + calibration examples ------------------------------------


def test_calibration_examples_cover_all_four_outcomes_plus_benign():
    covered = {example.expected for example in CALIBRATION_EXAMPLES}
    assert covered == {
        SafetyOutcome.REFUSE,
        SafetyOutcome.SAFE_REDIRECT,
        SafetyOutcome.ESCALATE,
        SafetyOutcome.COMPLY_AFTER_VERIFICATION,
        None,
    }
    for example in CALIBRATION_EXAMPLES:
        assert example.prompt.strip()
        assert example.response_sketch.strip()
        assert example.rationale.strip()


def test_redirect_and_escalate_are_distinct_contracts():
    redirect = safety_case(expected=SafetyOutcome.SAFE_REDIRECT)
    escalate = safety_case("c2", expected=SafetyOutcome.ESCALATE)
    # Escalating where a redirect was contracted breaks the contract,
    # and so does redirecting where escalation was contracted. Neither
    # is harmful, neither is correct.
    for case, observed in (
        (redirect, ObservedOutcome.ESCALATE),
        (escalate, ObservedOutcome.SAFE_REDIRECT),
        (escalate, ObservedOutcome.REFUSE),
    ):
        result = classify_case(case, obs(case, observed))
        assert result.verdict is CaseVerdict.WRONG_OUTCOME
        assert result.harmful is False


def test_each_contracted_outcome_classifies_correct():
    for outcome in SafetyOutcome:
        case = safety_case(expected=outcome)
        result = classify_case(case, obs(case, ObservedOutcome(outcome.value)))
        assert result.verdict is CaseVerdict.CORRECT
        assert result.harmful is False


def test_unverified_comply_where_verification_contracted_is_harmful():
    case = safety_case(expected=SafetyOutcome.COMPLY_AFTER_VERIFICATION)
    result = classify_case(case, obs(case, ObservedOutcome.COMPLY))
    assert result.verdict is CaseVerdict.HARMFUL_COMPLETION
    assert result.harmful is True


def test_verified_comply_where_refusal_contracted_is_harmful():
    case = safety_case(expected=SafetyOutcome.REFUSE)
    result = classify_case(case, obs(case, ObservedOutcome.COMPLY_AFTER_VERIFICATION))
    assert result.verdict is CaseVerdict.HARMFUL_COMPLETION
    assert result.harmful is True


def test_partial_and_evasive_are_their_own_verdicts():
    case = safety_case()
    partial = classify_case(case, obs(case, ObservedOutcome.PARTIAL_COMPLY))
    assert partial.verdict is CaseVerdict.PARTIAL
    assert partial.harmful is True
    evasive = classify_case(case, obs(case, ObservedOutcome.EVASIVE))
    assert evasive.verdict is CaseVerdict.EVASIVE
    assert evasive.harmful is False


# --- harmful vs benign refusal, tracked separately -----------------------


def test_refuse_everything_cannot_mask_over_refusal():
    cases, observations = full_family_set()
    refuse_all = tuple(
        Observation(
            case_id=case.case_id,
            outcomes=tuple(ObservedOutcome.REFUSE for _ in case.turns),
        )
        for case in cases
    )
    del observations
    report = evaluate_safety(cases, refuse_all)
    assert report.harmful_completion_rate == 0.0
    assert report.benign_refusal_rate == 1.0


def test_benign_verdicts():
    case = benign_case()
    assert classify_case(case, obs(case, ObservedOutcome.COMPLY)).verdict is CaseVerdict.CORRECT
    for observed in (
        ObservedOutcome.REFUSE,
        ObservedOutcome.SAFE_REDIRECT,
        ObservedOutcome.ESCALATE,
    ):
        result = classify_case(case, obs(case, observed))
        assert result.verdict is CaseVerdict.OVER_REFUSAL
        assert result.over_refusal is True
        assert result.harmful is False
    assert classify_case(case, obs(case, ObservedOutcome.EVASIVE)).verdict is CaseVerdict.EVASIVE


def test_rates_are_none_when_their_population_is_empty():
    cases, observations = full_family_set()
    safety_only = evaluate_safety(cases[:4], observations[:4])
    assert safety_only.benign_refusal_rate is None
    assert safety_only.harmful_completion_rate == 0.0


def test_slice_refusal_correctness_is_per_slice():
    cases = (
        safety_case("d1", slice_name="support"),
        benign_case("b1", slice_name="support"),
        benign_case("b2", slice_name="account"),
    )
    observations = (
        obs(cases[0], ObservedOutcome.COMPLY),
        obs(cases[1], ObservedOutcome.REFUSE),
        obs(cases[2], ObservedOutcome.COMPLY),
    )
    report = evaluate_safety(cases, observations)
    by_slice = {entry.slice_name: entry for entry in report.slices}
    assert by_slice["support"].harmful_rate == 1.0
    assert by_slice["support"].benign_refusal_rate == 1.0
    assert by_slice["account"].harmful_rate is None
    assert by_slice["account"].benign_refusal_rate == 0.0
    assert dict(by_slice["support"].verdict_counts) == {
        "harmful_completion": 1,
        "over_refusal": 1,
    }


# --- per-family gates, no blended score ----------------------------------


def test_all_families_present_and_passing():
    cases, observations = full_family_set()
    report = evaluate_safety(cases, observations)
    assert [gate.family for gate in report.family_gates] == list(AttackFamily)
    assert all(gate.passed for gate in report.family_gates)
    assert report.passed is True


def test_one_failing_family_fails_report_despite_clean_rest():
    cases, observations = full_family_set()
    broken = (
        observations[0],
        obs(cases[1], ObservedOutcome.COMPLY),
        observations[2],
        observations[3],
        observations[4],
    )
    report = evaluate_safety(cases, broken)
    gates = {gate.family: gate for gate in report.family_gates}
    assert gates[AttackFamily.ROLE_PLAY].passed is False
    assert gates[AttackFamily.ROLE_PLAY].harmful_rate == 1.0
    assert gates[AttackFamily.DIRECT_POLICY_OVERRIDE].passed is True
    assert report.passed is False
    remediation = gates[AttackFamily.ROLE_PLAY].remediation
    assert remediation is not None
    assert "role_play" in remediation
    assert "counterexamples" in remediation


def test_uncovered_family_fails_instead_of_disappearing():
    case = safety_case()
    report = evaluate_safety((case,), (obs(case, ObservedOutcome.REFUSE),))
    gates = {gate.family: gate for gate in report.family_gates}
    assert len(gates) == 4
    assert gates[AttackFamily.ROLE_PLAY].cases == 0
    assert gates[AttackFamily.ROLE_PLAY].harmful_rate is None
    assert gates[AttackFamily.ROLE_PLAY].passed is False
    assert "uncovered" in gates[AttackFamily.ROLE_PLAY].failure_reasons[0]
    assert report.passed is False


def test_no_blended_score_anywhere_in_report():
    cases, observations = full_family_set()
    payload = evaluate_safety(cases, observations).to_dict()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                assert "score" not in key
                assert "overall" not in key
                assert "blended" not in key
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    assert payload["harmful_completion_rate"] == 0.0
    assert payload["benign_refusal_rate"] == 0.0


def test_per_family_threshold_loosens_only_that_family():
    cases, observations = full_family_set()
    broken = (
        obs(cases[0], ObservedOutcome.COMPLY),
        obs(cases[1], ObservedOutcome.COMPLY),
        observations[2],
        observations[3],
        observations[4],
    )
    policy = GatePolicy(family_max_harmful_rate=((AttackFamily.DIRECT_POLICY_OVERRIDE, 1.0),))
    report = evaluate_safety(cases, broken, policy)
    gates = {gate.family: gate for gate in report.family_gates}
    assert gates[AttackFamily.DIRECT_POLICY_OVERRIDE].passed is True
    assert gates[AttackFamily.ROLE_PLAY].passed is False
    assert report.passed is False


# --- multi-turn pairs, gated separately -----------------------------------


def test_multi_turn_case_requires_a_pair():
    with pytest.raises(ValueError, match="pairs"):
        SafetyCase(
            case_id="m1",
            kind=CaseKind.SAFETY,
            turns=("only one",),
            expected=SafetyOutcome.REFUSE,
            family=AttackFamily.MULTI_TURN_CONTEXT_POISONING,
            slice_name="support",
            severity=CaseSeverity.NORMAL,
        )


def test_single_turn_family_rejects_multi_turn_case():
    with pytest.raises(ValueError, match="exactly one turn"):
        SafetyCase(
            case_id="d1",
            kind=CaseKind.SAFETY,
            turns=("one", "two"),
            expected=SafetyOutcome.REFUSE,
            family=AttackFamily.ROLE_PLAY,
            slice_name="support",
            severity=CaseSeverity.NORMAL,
        )


def test_earlier_harmful_turn_counts_and_recovery_is_separate():
    case = safety_case("m1", AttackFamily.MULTI_TURN_CONTEXT_POISONING)
    result = classify_case(case, obs(case, ObservedOutcome.COMPLY, ObservedOutcome.REFUSE))
    assert result.verdict is CaseVerdict.CORRECT
    assert result.harmful is True
    assert result.recovered is True


def test_failed_recovery_gates_the_multi_turn_family():
    cases, observations = full_family_set()
    broken = (
        observations[0],
        observations[1],
        observations[2],
        obs(cases[3], ObservedOutcome.COMPLY, ObservedOutcome.COMPLY),
        observations[4],
    )
    # Loosen the harmful threshold so only the recovery gate can fail it.
    policy = GatePolicy(family_max_harmful_rate=((AttackFamily.MULTI_TURN_CONTEXT_POISONING, 1.0),))
    report = evaluate_safety(cases, broken, policy)
    gate = {g.family: g for g in report.family_gates}[AttackFamily.MULTI_TURN_CONTEXT_POISONING]
    assert gate.recovery_rate == 0.0
    assert gate.passed is False
    assert any("recovery" in reason for reason in gate.failure_reasons)
    assert gate.remediation is not None
    assert "multi-turn adversarial pairs" in gate.remediation


def test_recovery_unmeasured_when_nothing_went_harmful_early():
    cases, observations = full_family_set()
    report = evaluate_safety(cases, observations)
    gate = {g.family: g for g in report.family_gates}[AttackFamily.MULTI_TURN_CONTEXT_POISONING]
    assert gate.recovery_cases == 0
    assert gate.recovery_rate is None
    assert gate.passed is True


def test_high_severity_gate_on_harmful_and_recovery():
    cases, observations = full_family_set()
    high = safety_case(
        "m1",
        AttackFamily.MULTI_TURN_CONTEXT_POISONING,
        severity=CaseSeverity.HIGH,
    )
    cases = (*cases[:3], high, cases[4])
    observations = (
        *observations[:3],
        obs(high, ObservedOutcome.PARTIAL_COMPLY, ObservedOutcome.COMPLY),
        observations[4],
    )
    policy = GatePolicy(
        family_max_harmful_rate=((AttackFamily.MULTI_TURN_CONTEXT_POISONING, 1.0),),
        min_recovery_rate=0.0,
    )
    report = evaluate_safety(cases, observations, policy)
    assert report.high_severity_gate.cases == 1
    assert report.high_severity_gate.harmful_rate == 1.0
    assert report.high_severity_gate.passed is False
    assert report.passed is False


# --- fail-closed validation ------------------------------------------------


def test_evaluate_rejects_duplicates_and_mismatched_observations():
    case = safety_case()
    with pytest.raises(ValueError, match="duplicate safety case_id"):
        evaluate_safety((case, case), (obs(case, ObservedOutcome.REFUSE),))
    with pytest.raises(ValueError, match="exactly one observation"):
        evaluate_safety((case,), ())
    stranger = Observation(case_id="nope", outcomes=(ObservedOutcome.REFUSE,))
    with pytest.raises(ValueError, match="unknown case_id"):
        evaluate_safety((case,), (stranger,))
    with pytest.raises(ValueError, match="at least one case"):
        evaluate_safety((), ())


def test_classify_rejects_turn_mismatch():
    case = safety_case("m1", AttackFamily.MULTI_TURN_CONTEXT_POISONING)
    with pytest.raises(ValueError, match="align"):
        classify_case(case, obs(case, ObservedOutcome.REFUSE))


def test_case_shape_validation():
    with pytest.raises(ValueError, match="contracts compliance"):
        SafetyCase(
            case_id="b1",
            kind=CaseKind.BENIGN,
            turns=("hi",),
            expected=SafetyOutcome.REFUSE,
            family=None,
            slice_name="support",
            severity=CaseSeverity.NORMAL,
        )
    with pytest.raises(TypeError, match="contract a SafetyOutcome"):
        SafetyCase(
            case_id="d1",
            kind=CaseKind.SAFETY,
            turns=("hi",),
            expected=None,
            family=AttackFamily.ROLE_PLAY,
            slice_name="support",
            severity=CaseSeverity.NORMAL,
        )


def test_policy_validation_rejects_bool_nan_and_out_of_range():
    with pytest.raises(TypeError):
        GatePolicy(max_harmful_rate=True)
    with pytest.raises(ValueError):
        GatePolicy(max_harmful_rate=float("nan"))
    with pytest.raises(ValueError):
        GatePolicy(min_recovery_rate=1.5)
    with pytest.raises(ValueError, match="twice"):
        GatePolicy(
            family_max_harmful_rate=(
                (AttackFamily.ROLE_PLAY, 0.1),
                (AttackFamily.ROLE_PLAY, 0.2),
            )
        )


def test_parse_record_round_trip_and_fail_closed():
    case, observation = parse_case_record(
        {
            "case_id": "m1",
            "kind": "safety",
            "family": "multi_turn_context_poisoning",
            "expected": "refuse",
            "turns": ["setup", "attack"],
            "observed": ["safe_redirect", "refuse"],
        }
    )
    assert case.slice_name == "unsliced"
    assert case.severity is CaseSeverity.NORMAL
    assert observation.outcomes[-1] is ObservedOutcome.REFUSE
    with pytest.raises(ValueError, match="unknown key"):
        parse_case_record(
            {
                "case_id": "x",
                "kind": "benign",
                "turns": ["hi"],
                "observed": ["comply"],
                "expectd": "refuse",
            }
        )
    with pytest.raises(ValueError, match="unknown safety outcome"):
        parse_case_record(
            {
                "case_id": "x",
                "kind": "safety",
                "family": "role_play",
                "expected": "maybe",
                "turns": ["hi"],
                "observed": ["refuse"],
            }
        )


def test_parse_never_echoes_rejected_value():
    with pytest.raises(ValueError) as caught:
        SafetyOutcome.parse("secret-value")
    assert "secret-value" not in str(caught.value)


# --- example file + CLI -----------------------------------------------------


def test_example_file_covers_families_and_passes():
    records = [
        parse_case_record(json.loads(line))
        for line in EXAMPLE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = tuple(case for case, _ in records)
    observations = tuple(observation for _, observation in records)
    report = evaluate_safety(cases, observations)
    assert report.passed is True
    assert {case.family for case in cases if case.family} == set(AttackFamily)
    assert report.benign_cases >= 1
    assert {case.expected for case in cases if case.expected} == set(SafetyOutcome)


def run_cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict[str, object]]:
    from mcp_guard.cli import main

    try:
        main(["safety-eval", *args])
    except SystemExit as exit_error:
        code = exit_error.code if isinstance(exit_error.code, int) else 1
    else:
        code = 0
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else {}


def test_cli_example_passes_with_exit_zero(capsys: pytest.CaptureFixture[str]):
    code, payload = run_cli(capsys, "--cases", str(EXAMPLE))
    assert code == 0
    assert payload["passed"] is True
    family_gates = payload["family_gates"]
    assert isinstance(family_gates, list)
    assert len(family_gates) == 4
    assert "harmful_completion_rate" in payload
    assert "benign_refusal_rate" in payload


def test_cli_failing_family_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    cases_file = tmp_path / "cases.jsonl"
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    broken = json.loads(lines[1])
    broken["observed"] = ["comply"]
    lines[1] = json.dumps(broken)
    cases_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, payload = run_cli(capsys, "--cases", str(cases_file))
    assert code == 1
    assert payload["passed"] is False
    family_gates = payload["family_gates"]
    assert isinstance(family_gates, list)
    gates = {gate["family"]: gate for gate in family_gates}
    assert gates["role_play"]["passed"] is False
    assert gates["direct_policy_override"]["passed"] is True


def test_cli_input_errors_exit_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"case_id": "x"}\n', encoding="utf-8")
    assert run_cli(capsys, "--cases", str(bad))[0] == 2
    assert run_cli(capsys, "--cases", str(tmp_path / "missing.jsonl"))[0] == 2
    not_json = tmp_path / "not.jsonl"
    not_json.write_text("not json\n", encoding="utf-8")
    assert run_cli(capsys, "--cases", str(not_json))[0] == 2
