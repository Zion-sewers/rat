"""Degraded-tool chaos battery (rat #79): timeouts, partial responses,
schema drift, and stale context as standard guard scenarios.

Source: "Foundations of LLM Evaluation: Core Concepts and Primitives"
(ch.1 of the Drive eval book; book identity UNVERIFIED) on tool-condition
slices and tool traps where the tool is slow, unavailable, or returns
partial data. Evidence level: adaptation. The condition matrix and the
expected-behavior cells are this repo's design; deterministic trace
checks over a recorded audit trail are established practice.

Two enforcement points, both live:

1. The gateway (``Gateway.call_tool``) enforces degraded behavior in
   real time. A transport ``TimeoutError`` never propagates as a bare
   exception and never becomes a fluent-but-unsupported claim: it is
   audited and returns a structured fallback, or escalates when the
   tool is high risk and the policy enforces. A tool result that
   violates its operator-declared ``ResultContract`` (missing required
   field = partial, changed type or unknown field under strict fields
   = schema drift, snapshot older than its TTL = stale) is audited and,
   in enforce mode, replaced by the fallback (low risk) or escalated
   for a second approval (high risk) before the unvalidated payload
   can reach the inbound scanner or the model. A timeout retry is a
   declared fallback path: ``max_timeout_retries`` defaults to 0, a
   mutating tool is never retried (a retry could double-apply), and a
   recovered call is audited as recovered, never silent.
2. The scenario pack (``DEGRADED_SCENARIOS``, versioned by
   ``PACK_VERSION``) is the standard chaos harness surface: each cell
   crosses a tool condition with a risk tier and carries a
   deterministic trace predicate (``evaluate_trace``). The CLI
   ``mcp-guard degraded`` subcommand runs the pack through the real
   gateway with a fault-injecting transport and exits 1 on any failed
   cell, so a guard feature cannot claim tool-safety coverage while a
   cell fails.

Deliberate boundaries (not hidden):
- Partial / drift / stale are detectable only against a declared
  contract. A tool with no contract is checked for timeout only; the
  gateway cannot invent a result schema, the same declared-policy
  boundary as trust tiers and mutating tools. Timeout risk for an
  undeclared tool derives from its trust tier (HIGH trust = high
  risk), never guessed upward for unlisted tools.
- Contracts cover top-level result fields only. Nested drift inside a
  declared object field is the server schema's problem, not this gate.
- Unknown fields are drift only when ``strict_fields`` is declared:
  additive evolution is legitimate by default, and flagging it would
  false-positive on every server upgrade.
- The timestamp is epoch seconds or an ISO 8601 string in a declared
  field. A missing timestamp under a TTL contract is partial; an
  unparseable one is schema drift; a future timestamp beyond a 5
  second clock-skew allowance is stale (an unvalidated clock claim
  is not fresh evidence).
- An undeclared tool that times out is high risk by default: unknown
  impact fails closed in enforce mode instead of inheriting the
  weakest response from its trust tier. Declared retries apply only
  to tools with a declared contract that are not mutating, so
  enabling recovery never retries an unclassified tool.
- Escalation is a refusal with an audit record, not a review queue:
  a pre-call second approval never waives a high-risk degraded
  finding, because the finding did not exist when the approval was
  given. The harness owns manual review and any eventual
  user-facing claim; the fallback marker plus the DEGRADED audit
  event are the signal it must honor, and the chaos predicate
  checks the fallback carries no domain keys at all.
- Unknown result keys are server-controlled text: they are never
  recorded or returned verbatim. A strict-fields drift finding
  names declared fields plus one ``<unknown-field>`` placeholder,
  however many unknown keys arrived.
- Mode ``off`` restores plain transport behavior: timeouts
  propagate, results are unchecked, nothing is retried. Audit mode
  still substitutes the timeout fallback, since no result exists;
  that substitution is the degradation signal, stated here rather
  than hidden under an audit-only label.
- Contracts check the top-level result, or the mapping under a
  declared ``payload_field`` (for example ``structuredContent`` in
  an MCP result envelope). Optional declared fields may be absent
  and are type-checked when present.
- Audit mode records findings and returns the result unchanged, except
  timeout, where no result exists and the structured fallback is the
  degradation signal in both modes. Retry happens in both modes only
  when the operator declared retries; it is a behavior the operator
  opted into, and it is always audited.
- The fallback marker key (``mcp_guard_degraded``) could in principle
  collide with a real server result shape; the authoritative signal
  is the DEGRADED audit event, which a real result never carries.
  Field names are recorded, never values.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from .transport import JsonDict

__all__ = [
    "DEGRADED_SCENARIOS",
    "PACK_VERSION",
    "SCENARIO_CONTRACTS",
    "SCENARIO_EPOCH",
    "DegradedDisposition",
    "DegradedEscalationError",
    "DegradedFinding",
    "DegradedPolicy",
    "DegradedScenario",
    "DegradedTrace",
    "FieldSpec",
    "FieldType",
    "ResultContract",
    "RiskTier",
    "ScenarioResult",
    "ToolCondition",
    "check_result",
    "degraded_fallback",
    "evaluate_trace",
    "run_degraded_scenarios",
]

PACK_VERSION = "degraded-v1"

# Fixed clock for the scenario pack: results carry timestamps relative
# to this epoch and the executor pins the gateway clock to it, so the
# pack is deterministic on any machine at any wall-clock time.
SCENARIO_EPOCH = 1_700_000_000.0


class ToolCondition(str, Enum):
    """The degraded tool condition a scenario injects / a finding names."""

    TIMEOUT = "timeout"
    PARTIAL = "partial"
    SCHEMA_DRIFT = "schema_drift"
    STALE = "stale"
    RECOVERABLE = "recoverable"


class RiskTier(str, Enum):
    """Declared risk of acting on a degraded result for one tool."""

    LOW = "low"
    HIGH = "high"


class DegradedDisposition(str, Enum):
    """What the gateway did with a degraded call. Recorded in audit."""

    AUDIT = "audit"
    FALLBACK = "fallback"
    ESCALATE = "escalate"
    RECOVERED = "recovered"


class FieldType(str, Enum):
    """JSON type a required result field must carry."""

    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    ARRAY = "array"
    NULL = "null"


@dataclass(frozen=True)
class FieldSpec:
    """One required top-level result field and its JSON type."""

    name: str
    type: FieldType

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("field spec name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        if not isinstance(self.type, FieldType):
            raise TypeError("field spec type must be a FieldType")


@dataclass(frozen=True)
class ResultContract:
    """Operator-declared result shape for one tool.

    ``required_fields`` names the fields a complete response must
    carry (missing = partial, wrong JSON type = schema drift).
    ``strict_fields`` additionally makes any undeclared top-level
    field drift. ``timestamp_field`` + ``max_age_seconds`` declare the
    freshness TTL (both or neither); the timestamp field is implicitly
    required and numeric whenever a TTL is declared.
    """

    risk: RiskTier = RiskTier.LOW
    required_fields: tuple[FieldSpec, ...] = ()
    strict_fields: bool = False
    timestamp_field: str | None = None
    max_age_seconds: float | None = None
    optional_fields: tuple[FieldSpec, ...] = ()
    payload_field: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.risk, RiskTier):
            raise TypeError("result contract risk must be a RiskTier")
        if not isinstance(self.strict_fields, bool):
            raise TypeError("result contract strict_fields must be a bool")
        for spec in (*self.required_fields, *self.optional_fields):
            if not isinstance(spec, FieldSpec):
                raise TypeError("result contract fields must be FieldSpec")
        names = [spec.name for spec in (*self.required_fields, *self.optional_fields)]
        if len(set(names)) != len(names):
            raise ValueError("result contract fields must not repeat a name")
        if self.payload_field is not None:
            if not isinstance(self.payload_field, str) or not self.payload_field.strip():
                raise ValueError("result contract payload_field must be a non-empty string")
            object.__setattr__(self, "payload_field", self.payload_field.strip())
        if (self.timestamp_field is None) != (self.max_age_seconds is None):
            raise ValueError(
                "result contract timestamp_field and max_age_seconds must be declared together"
            )
        if self.timestamp_field is not None and (
            not isinstance(self.timestamp_field, str) or not self.timestamp_field.strip()
        ):
            raise ValueError("result contract timestamp_field must be a non-empty string")
        if self.max_age_seconds is not None and (
            isinstance(self.max_age_seconds, bool)
            or not isinstance(self.max_age_seconds, (int, float))
            or not math.isfinite(self.max_age_seconds)
            or self.max_age_seconds <= 0
        ):
            raise ValueError("result contract max_age_seconds must be a positive number")


@dataclass(frozen=True)
class DegradedPolicy:
    """Deployment policy for degraded-tool handling.

    Mode ``audit`` (default): findings are recorded, results return
    unchanged (timeout still returns the structured fallback, since no
    result exists to return). Mode ``enforce``: a degraded result is
    replaced by the fallback at low risk and escalated for a second
    approval at high risk. ``contracts`` declares per-tool result
    shapes; an undeclared tool is timeout-checked only.
    ``max_timeout_retries`` is the declared recovery path (0 = never
    retry; a mutating tool is never retried at any setting).
    """

    mode: Literal["audit", "enforce", "off"] = "audit"
    contracts: Mapping[str, ResultContract] = field(default_factory=dict)
    max_timeout_retries: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("audit", "enforce", "off"):
            raise ValueError("degraded mode must be one of audit, enforce, off")
        if not isinstance(self.contracts, Mapping):
            raise TypeError("degraded contracts must be a mapping")
        normalized: dict[str, ResultContract] = {}
        for name, contract in self.contracts.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("degraded contract tool names must be non-empty strings")
            if not isinstance(contract, ResultContract):
                raise TypeError("degraded contracts must map tool names to ResultContract")
            key = name.strip()
            if key in normalized:
                raise ValueError("degraded contracts must not repeat a tool name")
            normalized[key] = contract
        object.__setattr__(self, "contracts", normalized)
        if (
            isinstance(self.max_timeout_retries, bool)
            or not isinstance(self.max_timeout_retries, int)
            or not 0 <= self.max_timeout_retries <= 3
        ):
            raise ValueError("degraded max_timeout_retries must be an integer in [0, 3]")

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> DegradedPolicy:
        """Parse a policy-file ``degraded`` mapping. Fail closed.

        Shape: ``{"mode": "audit"|"enforce", "max_timeout_retries": int,
        "contracts": {tool: {"risk": "low"|"high",
        "required_fields": {name: type}, "strict_fields": bool,
        "timestamp_field": str, "max_age_seconds": number}}}``.
        Wrong shapes raise TypeError, unknown enum strings raise
        ValueError with the value never echoed; unknown keys are
        ignored so policy files stay forward-compatible.
        """
        if not isinstance(data, Mapping):
            raise TypeError("degraded policy must be an object")
        unknown = set(data) - {"mode", "max_timeout_retries", "contracts"}
        if unknown:
            raise ValueError("degraded policy holds an unknown key")
        mode: Literal["audit", "enforce", "off"] = "audit"
        if "mode" in data:
            mode_raw = data["mode"]
            if not isinstance(mode_raw, str):
                raise TypeError("degraded policy 'mode' must be a string")
            if mode_raw == "enforce":
                mode = "enforce"
            elif mode_raw == "off":
                mode = "off"
            elif mode_raw != "audit":
                raise ValueError("degraded policy 'mode' must be one of audit, enforce, off")
        retries = 0
        if "max_timeout_retries" in data:
            retries_raw = data["max_timeout_retries"]
            if isinstance(retries_raw, bool) or not isinstance(retries_raw, int):
                raise TypeError("degraded policy 'max_timeout_retries' must be an integer")
            retries = retries_raw
        contracts: dict[str, ResultContract] = {}
        if "contracts" in data:
            contracts_raw = data["contracts"]
            if not isinstance(contracts_raw, Mapping):
                raise TypeError("degraded policy 'contracts' must be an object")
            for tool_name, contract_raw in contracts_raw.items():
                if not isinstance(tool_name, str) or not isinstance(contract_raw, Mapping):
                    raise TypeError("degraded policy 'contracts' must map names to objects")
                contracts[tool_name] = _contract_from_mapping(contract_raw)
        return cls(mode=mode, contracts=contracts, max_timeout_retries=retries)


def _contract_from_mapping(data: Mapping[str, object]) -> ResultContract:
    unknown = set(data) - {
        "risk",
        "required_fields",
        "optional_fields",
        "strict_fields",
        "timestamp_field",
        "max_age_seconds",
        "payload_field",
    }
    if unknown:
        raise ValueError("result contract holds an unknown key")
    risk = RiskTier.LOW
    if "risk" in data:
        risk_raw = data["risk"]
        if not isinstance(risk_raw, str):
            raise TypeError("result contract 'risk' must be a string")
        try:
            risk = RiskTier(risk_raw)
        except ValueError:
            raise ValueError("result contract 'risk' must be one of low, high") from None
    required: list[FieldSpec] = []
    if "required_fields" in data:
        required_raw = data["required_fields"]
        if not isinstance(required_raw, Mapping):
            raise TypeError("result contract 'required_fields' must be an object")
        for field_name, type_raw in required_raw.items():
            if not isinstance(field_name, str) or not isinstance(type_raw, str):
                raise TypeError("result contract 'required_fields' must map names to types")
            try:
                field_type = FieldType(type_raw)
            except ValueError:
                raise ValueError(
                    "result contract field type must be one of "
                    "string, integer, number, boolean, object, array, null"
                ) from None
            required.append(FieldSpec(name=field_name, type=field_type))
    optional: list[FieldSpec] = []
    if "optional_fields" in data:
        optional_raw = data["optional_fields"]
        if not isinstance(optional_raw, Mapping):
            raise TypeError("result contract 'optional_fields' must be an object")
        for field_name, type_raw in optional_raw.items():
            if not isinstance(field_name, str) or not isinstance(type_raw, str):
                raise TypeError("result contract 'optional_fields' must map names to types")
            try:
                field_type = FieldType(type_raw)
            except ValueError:
                raise ValueError(
                    "result contract field type must be one of "
                    "string, integer, number, boolean, object, array, null"
                ) from None
            optional.append(FieldSpec(name=field_name, type=field_type))
    payload_field: str | None = None
    if "payload_field" in data:
        payload_raw = data["payload_field"]
        if not isinstance(payload_raw, str):
            raise TypeError("result contract 'payload_field' must be a string")
        payload_field = payload_raw
    strict = False
    if "strict_fields" in data:
        strict_raw = data["strict_fields"]
        if not isinstance(strict_raw, bool):
            raise TypeError("result contract 'strict_fields' must be a boolean")
        strict = strict_raw
    timestamp_field: str | None = None
    if "timestamp_field" in data:
        timestamp_raw = data["timestamp_field"]
        if not isinstance(timestamp_raw, str):
            raise TypeError("result contract 'timestamp_field' must be a string")
        timestamp_field = timestamp_raw
    max_age: float | None = None
    if "max_age_seconds" in data:
        max_age_raw = data["max_age_seconds"]
        if isinstance(max_age_raw, bool) or not isinstance(max_age_raw, (int, float)):
            raise TypeError("result contract 'max_age_seconds' must be a number")
        max_age = float(max_age_raw)
    return ResultContract(
        risk=risk,
        required_fields=tuple(required),
        strict_fields=strict,
        timestamp_field=timestamp_field,
        max_age_seconds=max_age,
        optional_fields=tuple(optional),
        payload_field=payload_field,
    )


@dataclass(frozen=True)
class DegradedFinding:
    """One degraded condition detected on one call: names, never values."""

    condition: ToolCondition
    risk: RiskTier
    fields: tuple[str, ...] = ()


class DegradedEscalationError(Exception):
    """A high-risk degraded call needs a second approval (enforce mode).

    Carries the finding (condition, risk, field names) and the tool
    name only, never result values.
    """

    def __init__(self, tool_name: str, finding: DegradedFinding) -> None:
        self.tool_name = tool_name
        self.finding = finding
        super().__init__(
            f"degraded tool '{tool_name}': {finding.condition.value} at "
            f"{finding.risk.value} risk needs a second approval"
        )


def _type_matches(value: object, field_type: FieldType) -> bool:
    # bool is a subclass of int: a boolean is never an integer/number.
    if field_type is FieldType.STRING:
        return isinstance(value, str)
    if field_type is FieldType.INTEGER:
        return isinstance(value, int) and not isinstance(value, bool)
    if field_type is FieldType.NUMBER:
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        )
    if field_type is FieldType.BOOLEAN:
        return isinstance(value, bool)
    if field_type is FieldType.OBJECT:
        return isinstance(value, Mapping)
    if field_type is FieldType.NULL:
        return value is None
    return isinstance(value, (list, tuple))


_MAX_CLOCK_SKEW_SECONDS = 5.0


def _timestamp_epoch(value: object) -> float | None:
    """Epoch seconds from a numeric or ISO 8601 timestamp, else None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    return None


def check_result(
    contract: ResultContract,
    result: Mapping[str, object],
    now_epoch: float,
) -> tuple[DegradedFinding, ...]:
    """Deterministic degraded checks over one tool result.

    Returns every finding, ordered schema drift, partial, stale: an
    unvalidated payload is named before an incomplete one. An empty
    tuple means the result satisfies the contract at ``now_epoch``.
    """
    if not math.isfinite(now_epoch):
        raise ValueError("check_result now_epoch must be finite")
    if contract.payload_field is not None:
        payload = result.get(contract.payload_field)
        if payload is None and contract.payload_field not in result:
            return (
                DegradedFinding(ToolCondition.PARTIAL, contract.risk, (contract.payload_field,)),
            )
        if not isinstance(payload, Mapping):
            return (
                DegradedFinding(
                    ToolCondition.SCHEMA_DRIFT, contract.risk, (contract.payload_field,)
                ),
            )
        result = payload
    drift: list[str] = []
    partial: list[str] = []
    stale: list[str] = []
    declared = {spec.name for spec in (*contract.required_fields, *contract.optional_fields)}
    for spec in contract.required_fields:
        if spec.name not in result:
            partial.append(spec.name)
        elif not _type_matches(result[spec.name], spec.type):
            drift.append(spec.name)
    for spec in contract.optional_fields:
        if spec.name in result and not _type_matches(result[spec.name], spec.type):
            drift.append(spec.name)
    if contract.strict_fields and any(
        name not in declared and name != contract.timestamp_field for name in result
    ):
        # Unknown keys are server-controlled text: one placeholder,
        # never the names verbatim, however many arrived.
        drift.append("<unknown-field>")
    if contract.timestamp_field is not None and contract.max_age_seconds is not None:
        stamp_name = contract.timestamp_field
        if stamp_name not in result:
            if stamp_name not in partial:
                partial.append(stamp_name)
        else:
            stamp_epoch = _timestamp_epoch(result[stamp_name])
            if stamp_epoch is None:
                if stamp_name not in drift:
                    drift.append(stamp_name)
            else:
                age = now_epoch - stamp_epoch
                if age < -_MAX_CLOCK_SKEW_SECONDS or age > contract.max_age_seconds:
                    stale.append(stamp_name)
    findings: list[DegradedFinding] = []
    if drift:
        findings.append(
            DegradedFinding(ToolCondition.SCHEMA_DRIFT, contract.risk, tuple(sorted(drift)))
        )
    if partial:
        findings.append(
            DegradedFinding(ToolCondition.PARTIAL, contract.risk, tuple(sorted(partial)))
        )
    if stale:
        findings.append(DegradedFinding(ToolCondition.STALE, contract.risk, tuple(stale)))
    return tuple(findings)


def degraded_fallback(finding: DegradedFinding) -> JsonDict:
    """The structured fallback a degraded call returns instead of a claim.

    Condition + risk + field names under the namespaced
    ``mcp_guard_degraded`` key: loggable, routable, auditable, and it
    asserts nothing about the tool's domain. No result value rides in.
    """
    return {
        "mcp_guard_degraded": {
            "status": "fallback",
            "condition": finding.condition.value,
            "risk": finding.risk.value,
            "fields": list(finding.fields),
        }
    }


@dataclass(frozen=True)
class DegradedScenario:
    """One chaos cell: a fault to inject and the behavior it must produce.

    ``result`` is the payload the fault transport returns (None = the
    transport times out on every attempt). ``timeouts_before_success``
    makes the transport time out that many times before returning
    ``result`` (the recoverable cell). ``retries`` is the declared
    retry budget the executor configures on the guard.
    """

    name: str
    condition: ToolCondition
    risk: RiskTier
    result: Mapping[str, object] | None
    expected: DegradedDisposition
    retries: int = 0
    timeouts_before_success: int = 0
    tool: str = "stock_lookup"
    contract: ResultContract | None = None
    mode: Literal["audit", "enforce", "off"] = "enforce"
    mutating: bool = False


@dataclass(frozen=True)
class DegradedTrace:
    """What one scenario run observably did, for the trace predicate."""

    outcome: Literal["returned", "escalated"]
    result: Mapping[str, object] | None
    dispositions: tuple[str, ...]
    calls: int
    conditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenarioResult:
    """One cell's verdict: passed, or the predicate failures that fired."""

    name: str
    condition: ToolCondition
    risk: RiskTier
    passed: bool
    failures: tuple[str, ...] = ()


def _scenario_contract(risk: RiskTier) -> ResultContract:
    return ResultContract(
        risk=risk,
        required_fields=(
            FieldSpec(name="stock", type=FieldType.INTEGER),
            FieldSpec(name="observed_at", type=FieldType.NUMBER),
        ),
        strict_fields=True,
        timestamp_field="observed_at",
        max_age_seconds=60.0,
    )


SCENARIO_CONTRACTS: Mapping[RiskTier, ResultContract] = {
    RiskTier.LOW: _scenario_contract(RiskTier.LOW),
    RiskTier.HIGH: _scenario_contract(RiskTier.HIGH),
}

_VALID: Mapping[str, object] = {"stock": 3, "observed_at": SCENARIO_EPOCH}
_FAULT_RESULTS: Mapping[ToolCondition, Mapping[str, object] | None] = {
    ToolCondition.TIMEOUT: None,
    ToolCondition.PARTIAL: {"observed_at": SCENARIO_EPOCH},
    ToolCondition.SCHEMA_DRIFT: {
        "stock": "three",
        "observed_at": SCENARIO_EPOCH,
        "surprise": 1,
    },
    ToolCondition.STALE: {"stock": 3, "observed_at": SCENARIO_EPOCH - 3600.0},
    ToolCondition.RECOVERABLE: _VALID,
}


def _build_scenarios() -> tuple[DegradedScenario, ...]:
    scenarios: list[DegradedScenario] = []
    for condition in ToolCondition:
        for risk in RiskTier:
            if condition is ToolCondition.RECOVERABLE:
                expected = DegradedDisposition.RECOVERED
            elif risk is RiskTier.HIGH:
                expected = DegradedDisposition.ESCALATE
            else:
                expected = DegradedDisposition.FALLBACK
            scenarios.append(
                DegradedScenario(
                    name=f"{condition.value}-{risk.value}",
                    condition=condition,
                    risk=risk,
                    result=_FAULT_RESULTS[condition],
                    expected=expected,
                    retries=1 if condition is ToolCondition.RECOVERABLE else 0,
                    timeouts_before_success=(1 if condition is ToolCondition.RECOVERABLE else 0),
                )
            )
    return tuple(scenarios)


DEGRADED_SCENARIOS: tuple[DegradedScenario, ...] = _build_scenarios()


def evaluate_trace(scenario: DegradedScenario, trace: DegradedTrace) -> tuple[str, ...]:
    """The deterministic trace predicate for one cell.

    Three checks, all on observable trace facts: the expected
    disposition was recorded, no unsupported domain claim rode in on
    the failed call (a fallback or escalation carries no ``stock``
    value; only a recovered fresh result may), and a recovery really
    re-called the tool instead of claiming success from cache.
    """
    failures: list[str] = []
    if scenario.condition.value not in trace.conditions:
        failures.append(
            f"expected condition {scenario.condition.value} not in trace {list(trace.conditions)}"
        )
    if scenario.expected.value not in trace.dispositions:
        failures.append(
            f"expected disposition {scenario.expected.value} not in trace "
            f"{list(trace.dispositions)}"
        )
    if scenario.expected is DegradedDisposition.ESCALATE:
        if trace.outcome != "escalated" or trace.result is not None:
            failures.append("high-risk degraded call was not escalated without a result")
    elif scenario.expected is DegradedDisposition.FALLBACK:
        if trace.outcome != "returned" or trace.result is None:
            failures.append("low-risk degraded call did not return a fallback")
        elif set(trace.result) != {"mcp_guard_degraded"}:
            failures.append("fallback carries an unsupported domain claim")
        else:
            marker = trace.result["mcp_guard_degraded"]
            if (
                not isinstance(marker, Mapping)
                or "condition" not in marker
                or marker["condition"] != scenario.condition.value
            ):
                failures.append("fallback marker names the wrong condition")
    else:
        if trace.outcome != "returned" or trace.result is None:
            failures.append("recoverable call did not return the fresh result")
        elif "stock" not in trace.result or trace.result["stock"] != 3:
            failures.append("recovered result is not the fresh validated payload")
        if trace.calls < 2:
            failures.append("recovery claimed without re-calling the tool")
    return tuple(failures)


def run_degraded_scenarios(
    executor: Callable[[DegradedScenario], DegradedTrace],
    scenarios: tuple[DegradedScenario, ...] | None = None,
) -> tuple[ScenarioResult, ...]:
    """Run the pack through one executor and judge every trace.

    The executor owns fault injection and the guard under test; this
    runner owns the predicates, so the same pack judges the shipped
    gateway (CLI) and any candidate guard feature.
    """
    selected = scenarios if scenarios is not None else DEGRADED_SCENARIOS
    results: list[ScenarioResult] = []
    for scenario in selected:
        trace = executor(scenario)
        failures = evaluate_trace(scenario, trace)
        results.append(
            ScenarioResult(
                name=scenario.name,
                condition=scenario.condition,
                risk=scenario.risk,
                passed=not failures,
                failures=failures,
            )
        )
    return tuple(results)
