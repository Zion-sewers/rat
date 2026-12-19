"""Adversarial tests for closed rule/schema/severity types (rat #95).

The failure mode under test is the silent miss: a transposed rule id
(``indirect-injectoin``) used to compile, pass every check, and quietly
disable the indirect-injection guard. Rule identity, JSON Schema type
and format dispatch, and severity are now closed StrEnum vocabularies
in ``mcp_guard.closed_types``. A misspelling is a type error under the
CI ``mypy --strict`` step, and a plain string arriving at runtime
raises ``ValueError`` at construction instead of never matching.
"""

from __future__ import annotations

import json
import re
import typing
from pathlib import Path

import pytest

from mcp_guard.canary import CanaryVerdict
from mcp_guard.closed_types import (
    PAYLOAD_RULE_IDS,
    DerivedRuleSuffix,
    RuleId,
    SchemaFormat,
    SchemaType,
    Severity,
    derive_rule_id,
    parse_schema_format,
    parse_schema_type,
)
from mcp_guard.fuzzer import FuzzResult, ResultCategory
from mcp_guard.payloads import Payload, generate_all_for_param, generate_type_confusion
from mcp_guard.scanner import ScanResult
from mcp_guard.scanner import Severity as ScanSeverity

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src" / "mcp_guard"


def test_misspelled_rule_id_raises_at_construction() -> None:
    with pytest.raises(ValueError, match="indirect-injectoin"):
        Payload("probe", "indirect-injectoin", Severity.HIGH, "typo")  # type: ignore[arg-type]


def test_scanner_only_rule_id_is_not_a_payload_rule() -> None:
    with pytest.raises(ValueError, match="not a payload rule id"):
        Payload("probe", RuleId.SSRF_RISK, Severity.HIGH, "wrong registry")


def test_unknown_rule_id_raises_for_result_and_scan_result() -> None:
    with pytest.raises(ValueError, match="indirect-injectoin"):
        FuzzResult(
            tool_name="t",
            probe_name="p",
            payload_value="x",
            category=ResultCategory.FINDING,
            rule_id="indirect-injectoin",  # type: ignore[arg-type]
            severity=Severity.HIGH,
        )
    with pytest.raises(ValueError, match="shell-injectoin"):
        ScanResult(
            rule_id="shell-injectoin",  # type: ignore[arg-type]
            severity=ScanSeverity.CRITICAL,
            message="m",
            tool_name="t",
        )


def test_payload_only_rule_id_is_not_a_scanner_rule() -> None:
    with pytest.raises(ValueError, match="not a scanner rule id"):
        ScanResult(
            rule_id=RuleId.PROMPT_INJECTION,
            severity=ScanSeverity.CRITICAL,
            message="m",
            tool_name="t",
        )


def test_unknown_severity_raises_instead_of_flowing_to_alerting() -> None:
    with pytest.raises(ValueError, match="hihg"):
        Payload("probe", RuleId.INDIRECT_INJECTION, "hihg", "typo")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hihg"):
        CanaryVerdict(  # type: ignore[arg-type]
            status="echo", severity="hihg", hits=(), summary="s"
        )


def test_valid_plain_strings_coerce_to_closed_types() -> None:
    payload = Payload("probe", "indirect-injection", "high", "ok")  # type: ignore[arg-type]
    assert payload.rule_id is RuleId.INDIRECT_INJECTION
    assert payload.severity is Severity.HIGH
    verdict = CanaryVerdict(  # type: ignore[arg-type]
        status="echo", severity="medium", hits=(), summary="s"
    )
    assert verdict.status == "echo"
    assert verdict.severity == "medium"


def test_rule_and_severity_fields_are_typed_closed() -> None:
    assert typing.get_type_hints(Payload)["rule_id"] is RuleId
    assert typing.get_type_hints(Payload)["severity"] is Severity
    assert typing.get_type_hints(FuzzResult)["rule_id"] is RuleId
    assert typing.get_type_hints(FuzzResult)["severity"] is Severity
    assert typing.get_type_hints(ScanResult)["rule_id"] is RuleId


def test_no_bare_string_dispatch_remains_in_src() -> None:
    """The issue acceptance grep, enforced as a test so it cannot regress."""
    patterns = [
        re.compile(r'rule_id == "'),
        re.compile(r'param_type == "'),
        re.compile(r'ptype == "'),
        re.compile(r'fmt == "'),
    ]
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for pattern in patterns:
            if pattern.search(text):
                offenders.append(f"{path.name}: {pattern.pattern}")
    assert offenders == []


def test_mypy_strict_step_is_in_ci() -> None:
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "mypy --strict src/mcp_guard" in ci


def test_misspelled_schema_type_raises_for_internal_callers() -> None:
    with pytest.raises(ValueError, match="interger"):
        generate_type_confusion("interger")  # type: ignore[arg-type]
    assert generate_type_confusion(SchemaType.INTEGER)
    assert generate_type_confusion(SchemaType.STRING)


def test_untrusted_schema_type_dispatch_is_explicit() -> None:
    # A server schema is untrusted data: an unrecognized or non-string
    # type parses to None and still gets type-confusion probes, never a
    # crash and never a silent skip.
    assert parse_schema_type("interger") is None
    assert parse_schema_type(["string"]) is None
    assert parse_schema_type("STRING") is SchemaType.STRING
    for schema in ({"type": "interger"}, {"type": ["string"]}, {"type": "boolean"}):
        payloads = generate_all_for_param("q", schema)
        assert payloads
        assert {p.rule_id for p in payloads} == {RuleId.TYPE_CONFUSION}


def test_schema_format_dispatch_uses_closed_type() -> None:
    assert parse_schema_format("uri") is SchemaFormat.URI
    assert parse_schema_format("URI") is SchemaFormat.URI
    assert parse_schema_format("not-a-format") is None
    assert parse_schema_format(None) is None
    payloads = generate_all_for_param("q", {"type": "string", "format": "uri"})
    assert RuleId.SSRF in {p.rule_id for p in payloads}


def test_derived_rule_ids_are_declared_not_concatenated() -> None:
    for base in PAYLOAD_RULE_IDS:
        for suffix in DerivedRuleSuffix:
            derived = derive_rule_id(base, suffix)
            assert derived.value == f"{base.value}-{suffix.value}"
    with pytest.raises(ValueError):
        derive_rule_id(RuleId.SSRF_RISK, DerivedRuleSuffix.INFO_LEAK)
    with pytest.raises(ValueError):
        derive_rule_id(RuleId.SHELL_INJECTION_INFO_LEAK, DerivedRuleSuffix.INFO_LEAK)


def test_closed_types_serialize_as_their_string_values() -> None:
    result = FuzzResult(
        tool_name="t",
        probe_name="p",
        payload_value="x",
        category=ResultCategory.FINDING,
        rule_id=RuleId.REFLECTION_UNTRUSTED_ECHO,
        severity=Severity.HIGH,
    )
    assert result.rule_id == "reflection-untrusted-echo"
    assert result.severity == "high"
    assert json.loads(json.dumps({"rule_id": result.rule_id, "severity": result.severity})) == {
        "rule_id": "reflection-untrusted-echo",
        "severity": "high",
    }
