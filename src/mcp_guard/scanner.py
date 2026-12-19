"""Core scanner for MCP tool security analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .closed_types import (
    SCANNER_RULE_IDS,
    RuleId,
    ScanSeverity,
    SchemaFormat,
    coerce_rule_id,
    coerce_scan_severity,
    parse_schema_format,
)

# Backwards-compatible name: scanner severity is its own closed set
# (critical/warning), distinct from payload severity.
Severity = ScanSeverity


@dataclass
class ScanResult:
    """One static-scan finding. ``rule_id`` is a closed :class:`RuleId`;
    an unknown or misspelled id raises ``ValueError`` at construction."""

    rule_id: RuleId
    severity: Severity
    message: str
    tool_name: str
    remediation: str = ""

    def __post_init__(self) -> None:
        rule_id = coerce_rule_id(self.rule_id)
        if rule_id not in SCANNER_RULE_IDS:
            raise ValueError(f"not a scanner rule id: {rule_id.value}")
        self.rule_id = rule_id
        self.severity = coerce_scan_severity(self.severity)


_SHELL_KEYWORDS = frozenset(
    {
        "bash",
        "shell",
        "command",
        "exec",
        "execute",
        "powershell",
        "terminal",
        "cmd",
        "script",
        "run_command",
        "subprocess",
    }
)

_URL_KEYWORDS = frozenset(
    {
        "url",
        "uri",
        "endpoint",
        "link",
        "href",
        "webhook",
        "callback_url",
    }
)

_ENV_KEYWORDS = frozenset(
    {
        "env",
        "environment",
        "secret",
        "token",
        "password",
        "apikey",
        "api_key",
    }
)


class Scanner:
    def scan_tool(self, tool: dict[str, Any]) -> list[ScanResult]:
        findings: list[ScanResult] = []
        name = tool.get("name", "").lower()
        desc = tool.get("description", "").lower()
        schema = tool.get("inputSchema", {})
        properties = schema.get("properties", {})

        findings.extend(self._check_shell_injection(name, desc, properties))
        findings.extend(self._check_ssrf(name, desc, properties))
        findings.extend(self._check_missing_schema(schema))

        return findings

    def _check_shell_injection(
        self, name: str, desc: str, properties: dict[str, Any]
    ) -> list[ScanResult]:
        results: list[ScanResult] = []
        tool_ref = name or "unknown"

        # Check name + description
        text = f"{name} {desc}"
        if any(kw in text for kw in _SHELL_KEYWORDS):
            results.append(
                ScanResult(
                    rule_id=RuleId.SHELL_INJECTION,
                    severity=Severity.CRITICAL,
                    message=f"Tool '{tool_ref}' may accept shell commands — risk of command injection",
                    tool_name=tool_ref,
                    remediation="Restrict to predefined commands. Never pass raw user input to shell.",
                )
            )
            return results

        # Check property names and descriptions — every matching parameter is
        # reported. A `break` here would let an attacker-shaped schema evade
        # detection by placing a benign param first (see #131).
        for prop_name, prop_def in properties.items():
            prop_desc = prop_def.get("description", "").lower()
            prop_text = f"{prop_name} {prop_desc}"
            if any(kw in prop_text for kw in _SHELL_KEYWORDS):
                results.append(
                    ScanResult(
                        rule_id=RuleId.SHELL_INJECTION,
                        severity=Severity.CRITICAL,
                        message=f"Parameter '{prop_name}' may accept shell commands",
                        tool_name=tool_ref,
                        remediation="Use enum constraints or allowlists for command parameters.",
                    )
                )

        return results

    def _check_ssrf(self, name: str, desc: str, properties: dict[str, Any]) -> list[ScanResult]:
        results: list[ScanResult] = []
        tool_ref = name or "unknown"

        # Every URL-typed parameter is reported — no early exit. Stopping after
        # the first match lets an attacker-shaped schema evade detection by
        # placing an enum-constrained (benign) URL param first (see #131).
        for prop_name, prop_def in properties.items():
            fmt = parse_schema_format(prop_def.get("format", ""))
            prop_desc = prop_def.get("description", "").lower()
            prop_text = f"{prop_name} {prop_desc}"

            is_url = fmt is SchemaFormat.URI or any(kw in prop_text for kw in _URL_KEYWORDS)
            if is_url:
                has_enum = "enum" in prop_def
                severity = Severity.WARNING if has_enum else Severity.CRITICAL
                results.append(
                    ScanResult(
                        rule_id=RuleId.SSRF_RISK,
                        severity=severity,
                        message=f"Parameter '{prop_name}' accepts URL input — potential SSRF vector",
                        tool_name=tool_ref,
                        remediation="Validate URL scheme (https only). Block private IP ranges. Use an allowlist.",
                    )
                )

        return results

    def _check_missing_schema(self, schema: dict[str, Any]) -> list[ScanResult]:
        if not schema or "properties" not in schema:
            return [
                ScanResult(
                    rule_id=RuleId.MISSING_SCHEMA,
                    severity=Severity.WARNING,
                    message="Tool has no input schema — no validation on inputs",
                    tool_name="unknown",
                    remediation="Define an inputSchema with type constraints for all parameters.",
                )
            ]
        return []
