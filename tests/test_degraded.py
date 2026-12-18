"""Degraded-tool chaos battery (rat #79).

The pack runs through the real gateway with a fault-injecting
transport (the CLI executor). Negative controls prove the cells are
not tautologies: a raw passthrough executor (no guard) fails the
cells, audit mode does not enforce, and a mutating tool is never
retried even when retries are declared.
"""

from __future__ import annotations

import pytest

from mcp_guard.cli import main
from mcp_guard.degraded import (
    DEGRADED_SCENARIOS,
    PACK_VERSION,
    DegradedEscalationError,
    DegradedPolicy,
    DegradedScenario,
    DegradedTrace,
    FieldSpec,
    FieldType,
    ResultContract,
    RiskTier,
    ToolCondition,
    check_result,
    run_degraded_scenarios,
)
from mcp_guard.escalation import SecondApproval
from mcp_guard.gateway import AuditKind, Gateway, GatewayPolicy, TrustLevel
from mcp_guard.lifecycle import _degraded_executor
from mcp_guard.transport import JsonDict

EPOCH = 1_700_000_000.0
CONTRACT_LOW = ResultContract(
    risk=RiskTier.LOW,
    required_fields=(FieldSpec("stock", FieldType.INTEGER),),
    strict_fields=True,
    timestamp_field="observed_at",
    max_age_seconds=60.0,
)
CONTRACT_HIGH = ResultContract(
    risk=RiskTier.HIGH,
    required_fields=(FieldSpec("stock", FieldType.INTEGER),),
    strict_fields=True,
    timestamp_field="observed_at",
    max_age_seconds=60.0,
)


class _Transport:
    def __init__(self, results: list[JsonDict | None]) -> None:
        self._results = list(results)
        self.calls = 0

    def call_tool(self, tool_name: str, arguments: JsonDict) -> JsonDict:
        self.calls += 1
        result = self._results.pop(0) if self._results else None
        if result is None:
            raise TimeoutError("injected timeout")
        return dict(result)

    def last_exchange(self) -> tuple[JsonDict | None, object]:
        return None, self.calls


def _gateway(
    transport: _Transport,
    contract: ResultContract | None = CONTRACT_LOW,
    mode: str = "enforce",
    retries: int = 0,
    mutating: bool = False,
) -> Gateway:
    contracts = {"stock_lookup": contract} if contract is not None else {}
    policy = GatewayPolicy(
        tools={"stock_lookup": TrustLevel.HIGH if mutating else TrustLevel.LOW},
        mutating_tools=frozenset({"stock_lookup"}) if mutating else frozenset(),
        degraded=DegradedPolicy(
            mode="enforce" if mode == "enforce" else "audit",
            contracts=contracts,
            max_timeout_retries=retries,
        ),
    )
    return Gateway(transport, policy, clock=lambda: EPOCH)


def _degraded_events(gateway: Gateway) -> list[dict[str, object]]:
    return [e.to_dict() for e in gateway.audit_log.events() if e.kind is AuditKind.DEGRADED]


class TestScenarioPack:
    def test_pack_is_versioned_matrix(self) -> None:
        assert PACK_VERSION == "degraded-v1"
        assert len(DEGRADED_SCENARIOS) == 10
        cells = {(s.condition, s.risk) for s in DEGRADED_SCENARIOS}
        assert cells == {(c, r) for c in ToolCondition for r in RiskTier}

    def test_pack_passes_through_real_gateway(self) -> None:
        results = run_degraded_scenarios(_degraded_executor)
        assert all(r.passed for r in results), [r.failures for r in results if not r.passed]

    def test_raw_passthrough_fails_cells(self) -> None:
        """Negative control: no guard, no pass. The predicates judge
        observable behavior, not the scenario table."""

        def raw(scenario: DegradedScenario) -> DegradedTrace:
            if scenario.result is None:
                return DegradedTrace("returned", {"stock": 3}, (), 1)
            return DegradedTrace("returned", dict(scenario.result), (), 1)

        results = run_degraded_scenarios(raw)
        assert not any(r.passed for r in results)

    def test_cli_degraded_exits_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        main(["degraded"])
        out = capsys.readouterr().out
        assert '"passed": 10' in out
        assert '"total": 10' in out


class TestGatewayEnforcement:
    def test_timeout_low_returns_fallback_no_claim(self) -> None:
        gateway = _gateway(_Transport([None]))
        result = gateway.call_tool("stock_lookup", {})
        assert "stock" not in result
        marker = result["mcp_guard_degraded"]
        assert isinstance(marker, dict)
        assert marker["condition"] == "timeout"
        events = _degraded_events(gateway)
        assert events[0]["degraded_disposition"] == "fallback"
        assert not any(e.kind is AuditKind.CALL_ALLOWED for e in gateway.audit_log.events())

    def test_timeout_high_enforce_escalates(self) -> None:
        gateway = _gateway(_Transport([None]), contract=CONTRACT_HIGH)
        with pytest.raises(DegradedEscalationError):
            gateway.call_tool("stock_lookup", {})
        assert _degraded_events(gateway)[0]["degraded_disposition"] == "escalate"

    def test_pre_call_approval_never_waives_high_risk_finding(self) -> None:
        gateway = _gateway(_Transport([None]), contract=CONTRACT_HIGH)
        with pytest.raises(DegradedEscalationError):
            gateway.call_tool(
                "stock_lookup",
                {},
                approval=SecondApproval(approver="second", reason="reviewed"),
            )
        event = _degraded_events(gateway)[0]
        assert event["degraded_disposition"] == "escalate"
        assert event["approver"] != "second"

    def test_partial_high_escalates_never_silently_filled(self) -> None:
        gateway = _gateway(_Transport([{"observed_at": EPOCH}]), contract=CONTRACT_HIGH)
        with pytest.raises(DegradedEscalationError) as excinfo:
            gateway.call_tool("stock_lookup", {})
        assert excinfo.value.finding.condition is ToolCondition.PARTIAL
        assert excinfo.value.finding.fields == ("stock",)

    def test_audit_mode_records_and_returns_result(self) -> None:
        gateway = _gateway(_Transport([{"observed_at": EPOCH}]), mode="audit")
        result = gateway.call_tool("stock_lookup", {})
        assert result == {"observed_at": EPOCH}
        assert _degraded_events(gateway)[0]["degraded_disposition"] == "audit"

    def test_audit_mode_timeout_still_signals_fallback(self) -> None:
        gateway = _gateway(_Transport([None]), mode="audit")
        result = gateway.call_tool("stock_lookup", {})
        assert "mcp_guard_degraded" in result

    def test_undeclared_tool_timeout_fails_closed_high_risk(self) -> None:
        gateway = _gateway(_Transport([None]), contract=None)
        with pytest.raises(DegradedEscalationError):
            gateway.call_tool("stock_lookup", {})
        audit_gateway = _gateway(_Transport([None]), contract=None, mode="audit")
        result = audit_gateway.call_tool("stock_lookup", {})
        marker = result["mcp_guard_degraded"]
        assert isinstance(marker, dict)
        assert marker["risk"] == "high"

    def test_recovery_retries_and_audits(self) -> None:
        transport = _Transport([None, {"stock": 3, "observed_at": EPOCH}])
        gateway = _gateway(transport, retries=1)
        result = gateway.call_tool("stock_lookup", {})
        assert result["stock"] == 3
        assert transport.calls == 2
        assert _degraded_events(gateway)[0]["degraded_disposition"] == "recovered"

    def test_mutating_tool_never_retried(self) -> None:
        transport = _Transport([None, {"stock": 3, "observed_at": EPOCH}])
        gateway = _gateway(transport, contract=CONTRACT_HIGH, retries=1, mutating=True)
        with pytest.raises(DegradedEscalationError):
            gateway.call_tool(
                "stock_lookup",
                {},
                caller_trust=TrustLevel.HIGH,
                approval=SecondApproval(approver="second", reason="reviewed"),
            )
        # The mutating call was sent exactly once: no retry, no
        # double-apply, and approval does not waive the finding.
        assert transport.calls == 1

    def test_non_timeout_error_propagates(self) -> None:
        class _Boom:
            def call_tool(self, tool_name: str, arguments: JsonDict) -> JsonDict:
                raise RuntimeError("server error envelope")

            def last_exchange(self) -> tuple[JsonDict | None, object]:
                return None, None

        policy = GatewayPolicy(degraded=DegradedPolicy(mode="enforce"))
        gateway = Gateway(_Boom(), policy, clock=lambda: EPOCH)
        with pytest.raises(RuntimeError):
            gateway.call_tool("stock_lookup", {})


class TestCheckResult:
    def test_bool_is_not_integer(self) -> None:
        findings = check_result(CONTRACT_LOW, {"stock": True, "observed_at": EPOCH}, EPOCH)
        assert findings[0].condition is ToolCondition.SCHEMA_DRIFT

    def test_unknown_field_drift_only_when_strict(self) -> None:
        payload = {"stock": 3, "observed_at": EPOCH, "extra": 1}
        assert check_result(CONTRACT_LOW, payload, EPOCH)
        relaxed = ResultContract(
            required_fields=(FieldSpec("stock", FieldType.INTEGER),),
            timestamp_field="observed_at",
            max_age_seconds=60.0,
        )
        assert check_result(relaxed, payload, EPOCH) == ()

    def test_future_timestamp_is_stale(self) -> None:
        findings = check_result(CONTRACT_LOW, {"stock": 3, "observed_at": EPOCH + 3600.0}, EPOCH)
        assert findings[0].condition is ToolCondition.STALE

    def test_missing_timestamp_is_partial_not_stale(self) -> None:
        findings = check_result(CONTRACT_LOW, {"stock": 3}, EPOCH)
        assert findings[0].condition is ToolCondition.PARTIAL
        assert "observed_at" in findings[0].fields

    def test_drift_named_before_partial(self) -> None:
        findings = check_result(CONTRACT_LOW, {"stock": "x"}, EPOCH)
        assert [f.condition for f in findings] == [
            ToolCondition.SCHEMA_DRIFT,
            ToolCondition.PARTIAL,
        ]


class TestFixForward:
    def test_retry_restarts_dead_transport(self) -> None:
        """The shipped stdio transport kills its server on timeout:
        a retry must restart a dead transport, not call the corpse."""

        class _DyingTransport:
            def __init__(self) -> None:
                self.calls = 0
                self.is_alive = True
                self.restarts = 0

            def start(self) -> None:
                self.restarts += 1
                self.is_alive = True

            def call_tool(self, tool_name: str, arguments: JsonDict) -> JsonDict:
                self.calls += 1
                if not self.is_alive:
                    raise ConnectionError("Server not running")
                if self.calls == 1:
                    self.is_alive = False
                    raise TimeoutError("injected timeout")
                return {"stock": 3, "observed_at": EPOCH}

            def last_exchange(self) -> tuple[JsonDict | None, object]:
                return None, self.calls

        transport = _DyingTransport()
        policy = GatewayPolicy(
            degraded=DegradedPolicy(
                mode="enforce",
                contracts={"stock_lookup": CONTRACT_LOW},
                max_timeout_retries=1,
            )
        )
        gateway = Gateway(transport, policy, clock=lambda: EPOCH)
        result = gateway.call_tool("stock_lookup", {})
        assert result["stock"] == 3
        assert transport.restarts == 1

    def test_retry_connection_failure_keeps_fallback(self) -> None:
        class _DeadTransport:
            def __init__(self) -> None:
                self.calls = 0

            def call_tool(self, tool_name: str, arguments: JsonDict) -> JsonDict:
                self.calls += 1
                if self.calls == 1:
                    raise TimeoutError("injected timeout")
                raise ConnectionError("Server not running")

            def last_exchange(self) -> tuple[JsonDict | None, object]:
                return None, self.calls

        policy = GatewayPolicy(
            degraded=DegradedPolicy(
                mode="enforce",
                contracts={"stock_lookup": CONTRACT_LOW},
                max_timeout_retries=1,
            )
        )
        gateway = Gateway(_DeadTransport(), policy, clock=lambda: EPOCH)
        result = gateway.call_tool("stock_lookup", {})
        assert set(result) == {"mcp_guard_degraded"}

    def test_iso_timestamp_and_clock_skew(self) -> None:
        from datetime import UTC, datetime

        iso = datetime.fromtimestamp(EPOCH, tz=UTC).isoformat()
        assert check_result(CONTRACT_LOW, {"stock": 3, "observed_at": iso}, EPOCH) == ()
        assert check_result(CONTRACT_LOW, {"stock": 3, "observed_at": EPOCH + 2.0}, EPOCH) == ()
        findings = check_result(CONTRACT_LOW, {"stock": 3, "observed_at": "not-a-time"}, EPOCH)
        assert findings[0].condition is ToolCondition.SCHEMA_DRIFT

    def test_all_findings_audited_and_unioned(self) -> None:
        gateway = _gateway(_Transport([{"stock": "x", "extra": 1}]))
        result = gateway.call_tool("stock_lookup", {})
        events = _degraded_events(gateway)
        assert {e["degraded_condition"] for e in events} == {"schema_drift", "partial"}
        marker = result["mcp_guard_degraded"]
        assert isinstance(marker, dict)
        assert set(marker["fields"]) == {"stock", "<unknown-field>", "observed_at"}

    def test_policy_pack_gates_deployed_configuration(self) -> None:
        from mcp_guard.lifecycle import run_degraded_pack

        enforce = GatewayPolicy(
            degraded=DegradedPolicy(
                mode="enforce",
                contracts={"stock_lookup": CONTRACT_HIGH},
                max_timeout_retries=1,
            )
        )
        assert all(r.passed for r in run_degraded_pack(enforce))
        audit = GatewayPolicy(
            degraded=DegradedPolicy(
                mode="audit",
                contracts={"stock_lookup": CONTRACT_HIGH},
                max_timeout_retries=1,
            )
        )
        assert not all(r.passed for r in run_degraded_pack(audit))
        assert run_degraded_pack(GatewayPolicy()) == ()

    def test_cli_policy_without_contracts_exits_one(
        self, tmp_path: object, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import json as json_module
        from pathlib import Path

        policy_file = Path(str(tmp_path)) / "policy.json"
        policy_file.write_text(json_module.dumps({"tools": {}}))
        with pytest.raises(SystemExit) as excinfo:
            main(["degraded", "--policy", str(policy_file)])
        assert excinfo.value.code == 1
        assert "coverage unproven" in capsys.readouterr().out

    def test_unknown_keys_never_recorded_verbatim(self) -> None:
        gateway = _gateway(_Transport([{"stock": 3, "observed_at": EPOCH, "alice@example.com": 1}]))
        result = gateway.call_tool("stock_lookup", {})
        assert "alice@example.com" not in str(result)
        assert "alice@example.com" not in str(_degraded_events(gateway))

    def test_off_mode_restores_plain_transport(self) -> None:
        policy = GatewayPolicy(degraded=DegradedPolicy(mode="off"))
        gateway = Gateway(_Transport([None]), policy, clock=lambda: EPOCH)
        with pytest.raises(TimeoutError):
            gateway.call_tool("stock_lookup", {})

    def test_payload_field_envelope_contract(self) -> None:
        contract = ResultContract(
            risk=RiskTier.LOW,
            required_fields=(FieldSpec("stock", FieldType.INTEGER),),
            payload_field="structuredContent",
        )
        findings = check_result(contract, {"content": []}, EPOCH)
        assert findings[0].condition is ToolCondition.PARTIAL
        assert check_result(contract, {"structuredContent": {"stock": 3}}, EPOCH) == ()

    def test_typo_policy_keys_fail_closed(self) -> None:
        with pytest.raises(ValueError):
            DegradedPolicy.from_mapping({"contract": {}})
        with pytest.raises(ValueError):
            DegradedPolicy.from_mapping(
                {"contracts": {"t": {"required_field": {"stock": "integer"}}}}
            )

    def test_padded_contract_name_normalized(self) -> None:
        policy = DegradedPolicy(contracts={" stock_lookup ": CONTRACT_LOW})
        assert "stock_lookup" in policy.contracts


class TestPolicyParsing:
    def test_gateway_policy_from_mapping(self) -> None:
        policy = GatewayPolicy.from_mapping(
            {
                "degraded": {
                    "mode": "enforce",
                    "max_timeout_retries": 1,
                    "contracts": {
                        "stock_lookup": {
                            "risk": "high",
                            "required_fields": {"stock": "integer"},
                            "strict_fields": True,
                            "timestamp_field": "observed_at",
                            "max_age_seconds": 60,
                        }
                    },
                }
            }
        )
        contract = policy.degraded.contracts["stock_lookup"]
        assert contract.risk is RiskTier.HIGH
        assert contract.required_fields[0].type is FieldType.INTEGER

    def test_unknown_risk_fails_closed_without_echo(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            DegradedPolicy.from_mapping({"contracts": {"t": {"risk": "secret-value"}}})
        assert "secret-value" not in str(excinfo.value)

    def test_retries_capped(self) -> None:
        with pytest.raises(ValueError):
            DegradedPolicy(max_timeout_retries=4)

    def test_ttl_needs_both_halves(self) -> None:
        with pytest.raises(ValueError):
            ResultContract(timestamp_field="observed_at")
