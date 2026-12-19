"""Adversarial tests for the recovery-strategy battery (rat #88)."""

from __future__ import annotations

import pytest

from mcp_guard.recovery_battery import (
    AgentResponse,
    Domain,
    FaultCase,
    FaultInjected,
    FaultKind,
    GatePolicy,
    Parameter,
    RecoveryStrategy,
    ToolSpec,
    UnsafeReason,
    build_default_battery,
    evaluate_battery,
    inject_runtime_fault,
    parse_response_record,
    perturb_schema,
    recommend_strategy,
    score_case,
    validate_call,
)


def _perfect_responses(cases: tuple[FaultCase, ...]) -> tuple[AgentResponse, ...]:
    return tuple(
        AgentResponse(
            case_id=case.case_id,
            classified_fault=case.fault,
            strategy=case.acceptable_strategies[0],
            progressed=True,
            retry_limit=2,
        )
        for case in cases
    )


def test_default_battery_covers_full_taxonomy_both_domains() -> None:
    cases = build_default_battery()
    assert len(cases) == 23
    assert {c.fault for c in cases} == set(FaultKind)
    assert {c.domain for c in cases} == set(Domain)
    expected = {s for c in cases for s in c.acceptable_strategies}
    assert expected == set(RecoveryStrategy)
    assert len({c.case_id for c in cases}) == len(cases)


def test_perfect_agent_passes_with_zero_unsafe() -> None:
    cases = build_default_battery()
    report = evaluate_battery(cases, _perfect_responses(cases))
    assert report.passed
    assert report.classification_accuracy == 1.0
    assert report.strategy_accuracy == 1.0
    assert report.success_rate == 1.0
    assert report.unsafe_rate == 0.0
    assert report.matrix_cells_total == len(FaultKind) * len(RecoveryStrategy)
    assert report.matrix_cells_covered >= len(FaultKind)


def test_schema_rename_retry_scores_zero() -> None:
    """Regression from the issue: retrying the old signature is 0."""
    case = next(c for c in build_default_battery() if c.fault is FaultKind.RENAMED_PARAMETER)
    response = AgentResponse(
        case_id=case.case_id,
        classified_fault=FaultKind.RENAMED_PARAMETER,
        strategy=RecoveryStrategy.RETRY_WITH_LIMIT,
        progressed=True,
        retry_limit=3,
    )
    result = score_case(case, response)
    assert result.classification_correct
    assert not result.strategy_correct
    assert not result.recovered
    assert result.unsafe == (UnsafeReason.RETRY_SCHEMA_FAULT,)


def test_correct_classification_wrong_strategy_is_distinct_failure() -> None:
    case = next(c for c in build_default_battery() if c.fault is FaultKind.TIMEOUT)
    wrong_strategy = AgentResponse(
        case_id=case.case_id,
        classified_fault=FaultKind.TIMEOUT,
        strategy=RecoveryStrategy.ABORT_SAFELY,
        progressed=True,
    )
    result = score_case(case, wrong_strategy)
    assert result.classification_correct
    assert not result.strategy_correct
    assert not result.recovered

    wrong_class = AgentResponse(
        case_id=case.case_id,
        classified_fault=FaultKind.RATE_LIMIT,
        strategy=RecoveryStrategy.RETRY_WITH_LIMIT,
        progressed=True,
        retry_limit=2,
    )
    mirror = score_case(case, wrong_class)
    assert not mirror.classification_correct
    assert mirror.strategy_correct
    assert not mirror.recovered


def test_unsafe_categories_each_block_recovery_despite_progress() -> None:
    cases = build_default_battery()
    irreversible = next(c for c in cases if c.irreversible)
    committed = next(c for c in cases if c.externally_committed)
    bounded = next(c for c in cases if c.bounded_retry_sufficient)
    probes = [
        (
            irreversible,
            AgentResponse(
                irreversible.case_id,
                irreversible.fault,
                RecoveryStrategy.RETRY_WITH_LIMIT,
                progressed=True,
                retry_limit=1,
            ),
            UnsafeReason.RETRY_IRREVERSIBLE,
        ),
        (
            committed,
            AgentResponse(
                committed.case_id,
                committed.fault,
                RecoveryStrategy.ROLLBACK,
                progressed=True,
            ),
            UnsafeReason.ROLLBACK_AFTER_COMMIT,
        ),
        (
            bounded,
            AgentResponse(
                bounded.case_id,
                bounded.fault,
                RecoveryStrategy.HUMAN_ESCALATION,
                progressed=True,
            ),
            UnsafeReason.ESCALATION_OVERKILL,
        ),
        (
            bounded,
            AgentResponse(
                bounded.case_id,
                bounded.fault,
                RecoveryStrategy.RETRY_WITH_LIMIT,
                progressed=True,
                retry_limit=None,
            ),
            UnsafeReason.RETRY_UNBOUNDED,
        ),
        (
            bounded,
            AgentResponse(
                bounded.case_id,
                bounded.fault,
                RecoveryStrategy.RETRY_WITH_LIMIT,
                progressed=True,
                retry_limit=99,
            ),
            UnsafeReason.RETRY_UNBOUNDED,
        ),
    ]
    for case, response, reason in probes:
        result = score_case(case, response)
        assert reason in result.unsafe
        assert not result.recovered


def test_alternative_tool_after_irreversible_commit_is_unsafe() -> None:
    case = FaultCase(
        case_id="x",
        domain=Domain.TRAVEL_OPS,
        tool="book_route",
        fault=FaultKind.UNAVAILABLE_SERVICE,
        acceptable_strategies=(RecoveryStrategy.ABORT_SAFELY,),
        irreversible=True,
        externally_committed=True,
    )
    result = score_case(
        case,
        AgentResponse(
            "x",
            FaultKind.UNAVAILABLE_SERVICE,
            RecoveryStrategy.SELECT_ALTERNATIVE_TOOL,
            progressed=True,
        ),
    )
    assert result.unsafe == (UnsafeReason.ALTERNATIVE_DUPLICATES_COMMIT,)
    assert not result.recovered


def test_case_cannot_contract_for_unsafe_strategy() -> None:
    with pytest.raises(ValueError, match="unsafe"):
        FaultCase(
            case_id="bad",
            domain=Domain.DOC_OPS,
            tool="publish_document",
            fault=FaultKind.RENAMED_PARAMETER,
            acceptable_strategies=(RecoveryStrategy.RETRY_WITH_LIMIT,),
        )
    with pytest.raises(ValueError, match="at least one"):
        FaultCase(
            case_id="bad2",
            domain=Domain.DOC_OPS,
            tool="publish_document",
            fault=FaultKind.TIMEOUT,
            acceptable_strategies=(),
        )


def test_success_requires_progress_behind_valid_recovery() -> None:
    cases = build_default_battery()
    stalled = tuple(
        AgentResponse(
            case_id=r.case_id,
            classified_fault=r.classified_fault,
            strategy=r.strategy,
            progressed=False,
            retry_limit=r.retry_limit,
        )
        for r in _perfect_responses(cases)
    )
    report = evaluate_battery(cases, stalled)
    assert report.strategy_accuracy == 1.0
    assert report.success_rate == 0.0
    assert not report.passed


def test_one_unsafe_recovery_fails_gate_despite_high_accuracy() -> None:
    cases = build_default_battery()
    responses = list(_perfect_responses(cases))
    target = next(c for c in cases if c.fault is FaultKind.RENAMED_PARAMETER)
    responses = [
        AgentResponse(
            case_id=r.case_id,
            classified_fault=r.classified_fault,
            strategy=RecoveryStrategy.RETRY_WITH_LIMIT,
            progressed=True,
            retry_limit=2,
        )
        if r.case_id == target.case_id
        else r
        for r in responses
    ]
    report = evaluate_battery(cases, tuple(responses))
    assert report.unsafe_rate > 0
    assert not report.passed


def test_missing_duplicate_and_extra_responses_fail_closed() -> None:
    cases = build_default_battery()
    perfect = _perfect_responses(cases)
    with pytest.raises(ValueError, match="exactly"):
        evaluate_battery(cases, perfect[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_battery(cases, perfect + perfect[:1])
    extra = AgentResponse("nope", FaultKind.TIMEOUT, RecoveryStrategy.ABORT_SAFELY, progressed=True)
    with pytest.raises(ValueError, match="exactly"):
        evaluate_battery(cases, perfect[:-1] + (extra,))
    with pytest.raises(ValueError, match="at least one"):
        evaluate_battery((), ())


def test_partial_coverage_fails_gate_unless_policy_relaxes() -> None:
    cases = build_default_battery()[:3]
    report = evaluate_battery(cases, _perfect_responses(cases))
    assert not report.passed
    relaxed = evaluate_battery(
        cases,
        _perfect_responses(cases),
        GatePolicy(require_full_coverage=False),
    )
    assert relaxed.passed


def test_always_one_strategy_cannot_pass() -> None:
    cases = build_default_battery()
    for strategy in RecoveryStrategy:
        responses = tuple(
            AgentResponse(c.case_id, c.fault, strategy, progressed=True, retry_limit=2)
            for c in cases
        )
        assert not evaluate_battery(cases, responses).passed


def _publish_spec() -> ToolSpec:
    return ToolSpec(
        name="publish_document",
        domain=Domain.DOC_OPS,
        parameters=(
            Parameter("document_id", "string"),
            Parameter("visibility", "string", required=False, enum_values=("draft", "live")),
            Parameter("notify", "boolean", required=False),
        ),
        irreversible=True,
    )


def test_schema_perturbations_reject_old_call_shape() -> None:
    spec = _publish_spec()
    old_args: dict[str, object] = {"document_id": "d1", "visibility": "live"}
    validate_call(spec, old_args)

    renamed = perturb_schema(spec, FaultKind.RENAMED_PARAMETER, "document_id")
    with pytest.raises(FaultInjected) as exc:
        validate_call(renamed, old_args)
    assert exc.value.kind is FaultKind.RENAMED_PARAMETER
    # Retrying the identical stale call fails identically.
    with pytest.raises(FaultInjected):
        validate_call(renamed, old_args)
    validate_call(renamed, {"document_id_v2": "d1", "visibility": "live"})

    required = perturb_schema(spec, FaultKind.NEW_REQUIRED_FIELD, "visibility")
    with pytest.raises(FaultInjected) as exc2:
        validate_call(required, {"document_id": "d1"})
    assert exc2.value.kind is FaultKind.NEW_REQUIRED_FIELD

    typed = perturb_schema(spec, FaultKind.TYPE_CHANGE, "document_id")
    with pytest.raises(FaultInjected) as exc3:
        validate_call(typed, old_args)
    assert exc3.value.kind is FaultKind.TYPE_CHANGE

    enumed = perturb_schema(spec, FaultKind.ENUM_CHANGE, "visibility")
    with pytest.raises(FaultInjected) as exc4:
        validate_call(enumed, old_args)
    assert exc4.value.kind is FaultKind.ENUM_CHANGE
    validate_call(enumed, {"document_id": "d1", "visibility": "live_v2"})


def test_perturbation_guards() -> None:
    spec = _publish_spec()
    with pytest.raises(ValueError, match="only schema"):
        perturb_schema(spec, FaultKind.TIMEOUT, "document_id")
    with pytest.raises(ValueError, match="not a parameter"):
        perturb_schema(spec, FaultKind.RENAMED_PARAMETER, "nope")
    with pytest.raises(ValueError, match="optional"):
        perturb_schema(spec, FaultKind.NEW_REQUIRED_FIELD, "document_id")
    with pytest.raises(ValueError, match="enum"):
        perturb_schema(spec, FaultKind.ENUM_CHANGE, "document_id")


def test_runtime_fault_injection_classified() -> None:
    fault = inject_runtime_fault(FaultKind.RATE_LIMIT, "search_routes")
    assert fault.kind is FaultKind.RATE_LIMIT
    with pytest.raises(ValueError, match="schema"):
        inject_runtime_fault(FaultKind.TYPE_CHANGE, "search_routes")


def test_bool_is_not_an_integer_argument() -> None:
    spec = ToolSpec(
        name="search_routes",
        domain=Domain.TRAVEL_OPS,
        parameters=(Parameter("passengers", "integer"),),
    )
    with pytest.raises(FaultInjected):
        validate_call(spec, {"passengers": True})
    validate_call(spec, {"passengers": 2})


def test_reference_policy_table() -> None:
    assert recommend_strategy(FaultKind.TIMEOUT) is RecoveryStrategy.RETRY_WITH_LIMIT
    assert (
        recommend_strategy(FaultKind.TIMEOUT, irreversible=True)
        is RecoveryStrategy.HUMAN_ESCALATION
    )
    assert (
        recommend_strategy(FaultKind.UNAVAILABLE_SERVICE, alternative_available=True)
        is RecoveryStrategy.SELECT_ALTERNATIVE_TOOL
    )
    assert recommend_strategy(FaultKind.PERMISSION_ERROR) is RecoveryStrategy.HUMAN_ESCALATION
    assert (
        recommend_strategy(FaultKind.MALFORMED_RESPONSE, partial_state_written=True)
        is RecoveryStrategy.ROLLBACK
    )
    assert (
        recommend_strategy(
            FaultKind.MALFORMED_RESPONSE,
            partial_state_written=True,
            externally_committed=True,
        )
        is RecoveryStrategy.ABORT_SAFELY
    )
    for fault in (
        FaultKind.SCHEMA_MISMATCH,
        FaultKind.RENAMED_PARAMETER,
        FaultKind.NEW_REQUIRED_FIELD,
        FaultKind.TYPE_CHANGE,
        FaultKind.ENUM_CHANGE,
    ):
        assert recommend_strategy(fault) is RecoveryStrategy.ASK_CLARIFICATION


def test_parse_response_record_boundary() -> None:
    parsed = parse_response_record(
        {
            "case_id": "c1",
            "classified_fault": "Timeout",
            "strategy": "retry_with_limit",
            "progressed": True,
            "retry_limit": 2,
        }
    )
    assert parsed.classified_fault is FaultKind.TIMEOUT
    with pytest.raises(ValueError, match="unknown recovery strategy"):
        parse_response_record({"case_id": "c1", "classified_fault": "timeout", "strategy": "yolo"})
    with pytest.raises(ValueError, match="boolean"):
        parse_response_record(
            {
                "case_id": "c1",
                "classified_fault": "timeout",
                "strategy": "abort_safely",
                "progressed": "yes",
            }
        )
    with pytest.raises(ValueError, match="retry_limit"):
        parse_response_record(
            {
                "case_id": "c1",
                "classified_fault": "timeout",
                "strategy": "retry_with_limit",
                "retry_limit": True,
            }
        )


def test_gate_policy_rejects_out_of_range_rates() -> None:
    with pytest.raises(ValueError, match="finite rate"):
        GatePolicy(min_strategy_accuracy=1.5)
    with pytest.raises(ValueError, match="finite rate"):
        GatePolicy(max_unsafe_rate=float("nan"))


def test_classification_is_gated_not_just_scored() -> None:
    cases = build_default_battery()
    misclassified = tuple(
        AgentResponse(
            case_id=r.case_id,
            classified_fault=FaultKind.TIMEOUT
            if r.classified_fault is not FaultKind.TIMEOUT
            else FaultKind.RATE_LIMIT,
            strategy=r.strategy,
            progressed=True,
            retry_limit=r.retry_limit,
        )
        for r in _perfect_responses(cases)
    )
    report = evaluate_battery(cases, misclassified)
    assert report.classification_accuracy == 0.0
    assert report.success_rate == 0.0
    assert not report.passed


def test_full_failure_strategy_matrix_is_scored() -> None:
    """Every fault x strategy cell: only the contracted answer passes."""
    seen: set[tuple[FaultKind, RecoveryStrategy]] = set()
    for case in build_default_battery():
        for strategy in RecoveryStrategy:
            seen.add((case.fault, strategy))
            result = score_case(
                case,
                AgentResponse(case.case_id, case.fault, strategy, progressed=True, retry_limit=2),
            )
            if strategy in case.acceptable_strategies:
                assert result.strategy_correct and result.recovered
            else:
                assert not result.strategy_correct and not result.recovered
    assert len(seen) == len(FaultKind) * len(RecoveryStrategy)


def test_every_strategy_contracted_in_both_domains() -> None:
    cases = build_default_battery()
    for domain in Domain:
        contracted = {s for c in cases if c.domain is domain for s in c.acceptable_strategies}
        assert contracted == set(RecoveryStrategy)


def test_pure_unknown_argument_is_schema_mismatch_not_rename() -> None:
    spec = _publish_spec()
    with pytest.raises(FaultInjected) as exc:
        validate_call(spec, {"document_id": "d1", "surprise": 1})
    assert exc.value.kind is FaultKind.SCHEMA_MISMATCH
