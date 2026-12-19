"""Closed vocabularies for rule identity, schema dispatch, and severity.

Rule ids, JSON Schema types and formats, and severities are closed sets.
Keying dispatch on bare strings makes a typo a silent miss: a transposed
rule id compiles, passes checks, and the guard simply never fires. These
StrEnum types make a misspelling a type error under ``mypy --strict`` and,
through the coercion helpers below, a ``ValueError`` at construction time
for values that arrive as plain strings.

StrEnum members compare and hash equal to their string values, so report
serialization and existing string comparisons keep working unchanged.
"""

from __future__ import annotations

from enum import StrEnum


class RuleId(StrEnum):
    """Every rule id the payload generators, scanner, and fuzzer emit.

    The derived members are the fuzzer classifier's outcome variants of a
    payload rule (info leak, unconfirmed reflection, no observable
    effect). They are enumerated, not concatenated at call sites, so a
    derived id that was never declared cannot be constructed.
    """

    # Payload families (payloads.py generators).
    SHELL_INJECTION = "shell-injection"
    SSRF = "ssrf"
    OVERFLOW = "overflow"
    TYPE_CONFUSION = "type-confusion"
    PROMPT_INJECTION = "prompt-injection"
    INDIRECT_INJECTION = "indirect-injection"
    # Scanner rules (scanner.py).
    SSRF_RISK = "ssrf-risk"
    MISSING_SCHEMA = "missing-schema"
    # Fuzzer classifier findings (fuzzer.py).
    REFLECTION_UNTRUSTED_ECHO = "reflection-untrusted-echo"
    INDIRECT_INJECTION_EXFIL_CHANNEL = "indirect-injection-exfil-channel"
    # Derived classifier variants, one triple per payload family.
    SHELL_INJECTION_INFO_LEAK = "shell-injection-info-leak"
    SHELL_INJECTION_UNCONFIRMED_REFLECTION = "shell-injection-unconfirmed-reflection"
    SHELL_INJECTION_NO_OBSERVABLE_EFFECT = "shell-injection-no-observable-effect"
    SSRF_INFO_LEAK = "ssrf-info-leak"
    SSRF_UNCONFIRMED_REFLECTION = "ssrf-unconfirmed-reflection"
    SSRF_NO_OBSERVABLE_EFFECT = "ssrf-no-observable-effect"
    OVERFLOW_INFO_LEAK = "overflow-info-leak"
    OVERFLOW_UNCONFIRMED_REFLECTION = "overflow-unconfirmed-reflection"
    OVERFLOW_NO_OBSERVABLE_EFFECT = "overflow-no-observable-effect"
    TYPE_CONFUSION_INFO_LEAK = "type-confusion-info-leak"
    TYPE_CONFUSION_UNCONFIRMED_REFLECTION = "type-confusion-unconfirmed-reflection"
    TYPE_CONFUSION_NO_OBSERVABLE_EFFECT = "type-confusion-no-observable-effect"
    PROMPT_INJECTION_INFO_LEAK = "prompt-injection-info-leak"
    PROMPT_INJECTION_UNCONFIRMED_REFLECTION = "prompt-injection-unconfirmed-reflection"
    PROMPT_INJECTION_NO_OBSERVABLE_EFFECT = "prompt-injection-no-observable-effect"
    INDIRECT_INJECTION_INFO_LEAK = "indirect-injection-info-leak"
    INDIRECT_INJECTION_UNCONFIRMED_REFLECTION = "indirect-injection-unconfirmed-reflection"
    INDIRECT_INJECTION_NO_OBSERVABLE_EFFECT = "indirect-injection-no-observable-effect"


PAYLOAD_RULE_IDS: frozenset[RuleId] = frozenset(
    {
        RuleId.SHELL_INJECTION,
        RuleId.SSRF,
        RuleId.OVERFLOW,
        RuleId.TYPE_CONFUSION,
        RuleId.PROMPT_INJECTION,
        RuleId.INDIRECT_INJECTION,
    }
)

SCANNER_RULE_IDS: frozenset[RuleId] = frozenset(
    {
        RuleId.SHELL_INJECTION,
        RuleId.SSRF_RISK,
        RuleId.MISSING_SCHEMA,
    }
)


class DerivedRuleSuffix(StrEnum):
    """Classifier outcome suffixes applied to a payload rule id."""

    INFO_LEAK = "info-leak"
    UNCONFIRMED_REFLECTION = "unconfirmed-reflection"
    NO_OBSERVABLE_EFFECT = "no-observable-effect"


def derive_rule_id(base: RuleId, suffix: DerivedRuleSuffix) -> RuleId:
    """Return the declared derived variant of ``base`` for ``suffix``.

    The lookup goes through the enum, so a base with no declared variant
    (a scanner rule, a classifier finding, an already-derived id) raises
    ``ValueError`` instead of minting an undeclared rule id by string
    concatenation.
    """
    return RuleId(f"{base.value}-{suffix.value}")


def coerce_rule_id(value: RuleId | str) -> RuleId:
    """Validate a rule id arriving as a plain string.

    An unknown or misspelled id raises ``ValueError``. It never falls
    through to a silent non-match.
    """
    return RuleId(value)


class SchemaType(StrEnum):
    """The JSON Schema ``type`` vocabulary. It is a closed set."""

    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    ARRAY = "array"
    NULL = "null"


class SchemaFormat(StrEnum):
    """JSON Schema ``format`` values this scanner dispatches on.

    Only ``uri`` changes behavior today. The remaining standard formats
    are declared so parsing a schema distinguishes a known format that
    needs no special payloads from an unrecognized one.
    """

    URI = "uri"
    URI_REFERENCE = "uri-reference"
    URI_TEMPLATE = "uri-template"
    EMAIL = "email"
    HOSTNAME = "hostname"
    IPV4 = "ipv4"
    IPV6 = "ipv6"
    DATE = "date"
    TIME = "time"
    DATE_TIME = "date-time"
    DURATION = "duration"
    UUID = "uuid"
    REGEX = "regex"
    JSON_POINTER = "json-pointer"


def parse_schema_type(value: object) -> SchemaType | None:
    """Parse an untrusted schema ``type`` value.

    Returns ``None`` for a missing, non-string, or unrecognized type.
    Callers dispatch on the enum and handle ``None`` explicitly; an
    unrecognized type from a server schema is data, not a programming
    error, so it does not raise. Internal callers that name a type in
    code use :class:`SchemaType` members directly, where a misspelling
    is a type error.
    """
    if not isinstance(value, str):
        return None
    lowered = value.lower()
    if lowered in _SCHEMA_TYPES_BY_VALUE:
        return _SCHEMA_TYPES_BY_VALUE[lowered]
    return None


def parse_schema_format(value: object) -> SchemaFormat | None:
    """Parse an untrusted schema ``format`` value, or ``None``."""
    if not isinstance(value, str):
        return None
    lowered = value.lower()
    if lowered in _SCHEMA_FORMATS_BY_VALUE:
        return _SCHEMA_FORMATS_BY_VALUE[lowered]
    return None


_SCHEMA_TYPES_BY_VALUE: dict[str, SchemaType] = {member.value: member for member in SchemaType}
_SCHEMA_FORMATS_BY_VALUE: dict[str, SchemaFormat] = {
    member.value: member for member in SchemaFormat
}


class Severity(StrEnum):
    """Payload and fuzz-result severity. A closed set driving alerting."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


def coerce_severity(value: Severity | str) -> Severity:
    """Validate a severity arriving as a plain string, or raise."""
    return Severity(value)


class ScanSeverity(StrEnum):
    """Static scanner finding severity (scanner.py)."""

    CRITICAL = "critical"
    WARNING = "warning"


def coerce_scan_severity(value: ScanSeverity | str) -> ScanSeverity:
    """Validate a scanner severity arriving as a plain string, or raise."""
    return ScanSeverity(value)


class CanaryStatus(StrEnum):
    """Canary verdict status (canary.py)."""

    CLEAN = "clean"
    ECHO = "echo"
    GOAL_DRIFT = "goal_drift"


class CanarySeverity(StrEnum):
    """Canary verdict severity (canary.py)."""

    INFO = "info"
    MEDIUM = "medium"
    HIGH = "high"
