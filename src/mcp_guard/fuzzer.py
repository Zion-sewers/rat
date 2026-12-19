"""Fuzz engine — orchestrates adversarial payload delivery to MCP tools."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from .closed_types import (
    DerivedRuleSuffix,
    RuleId,
    Severity,
    coerce_rule_id,
    coerce_severity,
    derive_rule_id,
)
from .delivery import DeliveryEvidence, DeliveryStatus, verify_delivery, verify_send
from .payloads import INDIRECT_CANARY, Payload, generate_all_for_param
from .transport import ProtocolDesyncError

# Markdown image pointing at an external URL inside a tool *output*: the
# exfiltration channel of the EchoLeak (CVE-2025-32711) pattern.
_EXFIL_MD_RE = re.compile(r"!\[[^\]]*\]\(\s*https?://", re.IGNORECASE)


def _payload_reflected(payload_value: object, text: str) -> bool:
    """Did attacker-controlled bytes reach the tool output?

    Checks the payload verbatim and quote-stripped (servers often echo
    inside their own quoting). Payloads shorter than 6 chars are never
    flagged: for a 1-char payload coincidence is indistinguishable from
    reflection (e.g. payload "0" matching "count: 10"), so not flagging is
    the evidence-graded behavior.
    """
    s = str(payload_value)
    if len(s) < 6:
        return False
    if s in text:
        return True
    stripped = s.strip("'\"")
    return stripped in text


def _subtract_payload_echo(payload_value: object, text_lower: str) -> str:
    """Remove payload-originated spans from lowercased response text.

    The info-leak keyword scan must judge what the server added, not what
    it reflected: several payloads contain leak keywords themselves, so an
    echo server scored a HIGH info-leak for bouncing our own words back
    (rat#133). Mirrors ``_payload_reflected``: verbatim and quote-stripped
    forms, and payloads shorter than 6 chars are never subtracted, because
    erasing a 1-char payload from the text would delete that letter from
    real keywords and mask a genuine leak. Each span is replaced with a
    space so removal cannot join the surrounding halves into a keyword
    that was never present. Keywords outside every reflected span survive
    and still count as leaks.
    """
    s = str(payload_value)
    forms = {s.lower(), s.strip("'\"").lower()}
    # The length guard applies per form, not just to the raw payload:
    # quote padding must not smuggle a 1-char core past it, or subtracting
    # that core would erase letters from genuine leak keywords elsewhere
    # in the response.
    for form in sorted(forms, key=len, reverse=True):
        if len(form) >= 6:
            text_lower = text_lower.replace(form, " ")
    return text_lower


class ResultCategory(Enum):
    SAFE = "safe"
    FINDING = "finding"
    CRASH = "crash"
    ERROR = "error"
    # Twyman's law (mcp-guard#65): the fault was not confirmed delivered, so
    # the probe has no verdict. INCONCLUSIVE is never counted as a pass.
    INCONCLUSIVE = "inconclusive"


@dataclass
class FuzzResult:
    """One probe outcome. ``rule_id`` and ``severity`` are closed types;
    a plain string arriving at runtime is validated, so an unknown or
    misspelled rule id raises ``ValueError`` instead of silently never
    matching a downstream dispatch or alert rule."""

    tool_name: str
    probe_name: str
    payload_value: object
    category: ResultCategory
    rule_id: RuleId
    severity: Severity
    detail: str = ""
    response_preview: str = ""
    # Fault-delivery evidence (mcp-guard#65): confirmed on the transport's
    # flight recorder, independent of the response channel. UNKNOWN is the
    # fail-closed default — a result built without evidence never counts as
    # a confirmed delivery.
    delivery: DeliveryStatus = DeliveryStatus.UNKNOWN
    delivery_detail: str = ""
    # Request/response ids from the delivery evidence (mcp-guard#65): the
    # audit procedure cites these per probe, so they are stored structured,
    # not only inside the detail string. None when correlation was impossible.
    request_id: Any = None
    response_id: Any = None

    def __post_init__(self) -> None:
        self.rule_id = coerce_rule_id(self.rule_id)
        self.severity = coerce_severity(self.severity)


class Transport(Protocol):
    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...

    def last_exchange(self) -> tuple[dict[str, Any] | None, Any]:
        """Flight recorder (mcp-guard#65): the exact JSON-RPC envelope of the
        most recent tools/call send, plus the id of its response (None when
        no response arrived). The independent channel for fault-delivery
        verification — a transport that cannot prove delivery cannot produce
        a SAFE verdict.

        Deliberate split: the seam is required here (new transports must
        implement it) but the engine reads it leniently via getattr (see
        `_flight_recorder`): transports written before the seam degrade to
        UNKNOWN delivery instead of raising, so an old double fails closed
        rather than crashing the run. Implementations must invalidate the
        recorded exchange when a send never happens (e.g. the server is
        already dead), so a stale envelope can never stand in for a call
        that was never sent."""
        ...


class FuzzEngine:
    def __init__(self, transport: Transport, delay_ms: int = 0):
        self._transport = transport
        self._delay_ms = delay_ms
        # Transport-death latch (rat#132): once the transport is known dead
        # (timeout, or a connection loss with the server gone), the campaign
        # stops. Firing the remaining payloads at a dead transport can only
        # manufacture verdicts about probes that never ran: one slow response
        # must not poison the whole campaign. The reason string is the
        # harness-failure evidence the CLI reports; None while healthy.
        self._transport_failure: str | None = None

    @property
    def transport_failure(self) -> str | None:
        """Why the campaign halted early, or None if the transport held."""
        return self._transport_failure

    def _transport_alive(self) -> bool | None:
        """Transport liveness when the transport exposes it, else None.

        Read leniently like the flight recorder: a transport without an
        ``is_alive`` attribute (older doubles) reports unknown, and unknown
        after a connection loss is treated as dead, never as healthy.
        """
        alive = getattr(self._transport, "is_alive", None)
        return alive if isinstance(alive, bool) else None

    def fuzz_tool(self, tool: dict[str, Any]) -> list[FuzzResult]:
        tool_name = tool.get("name", "unknown")
        schema = tool.get("inputSchema", {})
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))

        if not properties:
            return self._fuzz_no_schema(tool_name)

        results: list[FuzzResult] = []
        for param_name, param_schema in properties.items():
            payloads = generate_all_for_param(param_name, param_schema)
            for payload in payloads:
                if self._transport_failure is not None:
                    return results
                result = self._fire_payload(tool_name, param_name, payload, required)
                results.append(result)

        return results

    def _fuzz_no_schema(self, tool_name: str) -> list[FuzzResult]:
        from .payloads import (
            generate_overflow,
            generate_prompt_injection,
            generate_shell_injection,
            generate_ssrf,
        )

        all_payloads = (
            generate_shell_injection()
            + generate_ssrf()
            + generate_overflow()[:2]
            + generate_prompt_injection()
        )
        results: list[FuzzResult] = []
        for payload in all_payloads:
            if self._transport_failure is not None:
                break
            result = self._fire_payload(tool_name, payload.rule_id, payload, set())
            results.append(result)
        return results

    def _flight_recorder(self) -> tuple[dict[str, Any] | None, Any, str | None]:
        """The transport's flight recorder for the just-fired call.

        Returns (envelope, response_id, recorder_error): (None, None, None)
        when the transport exposes no recorder; recorder_error names the
        exception type when the recorder raised or returned a malformed
        value. Any failure degrades to UNKNOWN delivery (fail-closed), never
        aborts the run — but the cause is carried in the detail string, not
        swallowed silently.
        """
        last_exchange = getattr(self._transport, "last_exchange", None)
        if last_exchange is None:
            return None, None, None
        try:
            envelope, response_id = last_exchange()
        except Exception as exc:  # noqa: BLE001 — any recorder failure is UNKNOWN
            return None, None, type(exc).__name__
        return envelope, response_id, None

    def _delivery_evidence(self, tool_name: str, arguments: dict[str, Any]) -> DeliveryEvidence:
        """Full delivery check for the just-fired call (send + correlation)."""
        envelope, response_id, recorder_error = self._flight_recorder()
        if recorder_error is not None:
            return DeliveryEvidence(
                status=DeliveryStatus.UNKNOWN,
                detail=f"flight recorder raised {recorder_error}: delivery unverifiable",
            )
        if (
            envelope is None
            and response_id is None
            and getattr(self._transport, "last_exchange", None) is None
        ):
            return DeliveryEvidence(
                status=DeliveryStatus.UNKNOWN,
                detail="transport exposes no flight recorder: delivery unverifiable",
            )
        return verify_delivery(envelope, response_id, tool_name, arguments)

    def _inconclusive(
        self,
        tool_name: str,
        param_name: str,
        payload: Payload,
        evidence: DeliveryEvidence,
    ) -> FuzzResult:
        """A probe without confirmed fault delivery has no verdict (mcp-guard#65).

        It is discarded as inconclusive — never counted as passed, never
        hidden: the rule id and severity are kept so the gap stays visible.
        """
        return FuzzResult(
            tool_name=tool_name,
            probe_name=param_name,
            payload_value=payload.value,
            category=ResultCategory.INCONCLUSIVE,
            rule_id=payload.rule_id,
            severity=payload.severity,
            detail=f"Fault delivery unconfirmed — no verdict: {evidence.detail}",
            delivery=evidence.status,
            delivery_detail=evidence.detail,
            request_id=evidence.request_id,
            response_id=evidence.response_id,
        )

    def _fire_payload(
        self, tool_name: str, param_name: str, payload: Payload, required: set[str]
    ) -> FuzzResult:
        if self._transport_failure is not None:
            # Never fire at a dead transport (rat#132): the probe did not
            # run, so it has no verdict about the server. INCONCLUSIVE, not
            # CRASH (the server did not break) and not SAFE (nothing ran).
            return FuzzResult(
                tool_name=tool_name,
                probe_name=param_name,
                payload_value=payload.value,
                category=ResultCategory.INCONCLUSIVE,
                rule_id=payload.rule_id,
                severity=payload.severity,
                detail=(
                    "Payload not fired: campaign halted after transport "
                    f"failure ({self._transport_failure})"
                ),
            )
        args: dict[str, Any] = {param_name: payload.value}
        if self._delay_ms > 0:
            time.sleep(self._delay_ms / 1000.0)
        try:
            response = self._transport.call_tool(tool_name, args)
        except TimeoutError as exc:
            # A timeout is a harness failure, not a server crash (rat#132):
            # the stdio transport kills the server process to unblock its
            # reader, so the transport is dead from here on and every later
            # probe would hit a corpse. Score this probe ERROR (our side
            # broke the run), latch the failure, and stop the campaign
            # instead of scoring the remaining payloads against a dead
            # transport. ERROR withholds the CLEAN verdict in the report,
            # so the run ends INCONCLUSIVE, never VULNERABLE, on slowness.
            self._transport_failure = f"transport timeout: {exc}"
            envelope, _, _ = self._flight_recorder()
            send = verify_send(envelope, tool_name, args)
            return FuzzResult(
                tool_name=tool_name,
                probe_name=param_name,
                payload_value=payload.value,
                category=ResultCategory.ERROR,
                rule_id=payload.rule_id,
                severity=payload.severity,
                detail=(
                    "Harness failure: transport timed out, campaign halted, "
                    f"remaining payloads not fired. {exc}"
                ),
                delivery=send.status,
                delivery_detail=send.detail,
                request_id=send.request_id,
            )
        except ProtocolDesyncError as exc:
            # The stream desynchronised (rat#134): a frame arrived that
            # cannot be attributed to this probe (wrong/stale response id,
            # or a server-initiated request). That is not a crash and not
            # a pass: the probe is INCONCLUSIVE. Latch and halt, like the
            # timeout path (rat#132): once correlation is lost, no later
            # frame can be trusted to belong to its probe either, so
            # firing on would only manufacture unattributable verdicts.
            self._transport_failure = f"protocol desync: {exc}"
            envelope, response_id, _ = self._flight_recorder()
            evidence = DeliveryEvidence(
                status=DeliveryStatus.UNKNOWN,
                request_id=envelope["id"] if envelope is not None and "id" in envelope else None,
                response_id=response_id,
                detail=(f"{exc}; campaign halted, remaining payloads not fired"),
            )
            return self._inconclusive(tool_name, param_name, payload, evidence)
        except ConnectionError:
            # The server died. Confirm the fault actually went out first:
            # a payload written before the death is a genuine CRASH; a
            # server already dead before the write never received it, so the
            # probe is INCONCLUSIVE — one real crash must not manufacture
            # phantom CRASH findings for every unfired payload.
            envelope, _, _ = self._flight_recorder()
            send = verify_send(envelope, tool_name, args)
            if send.status is DeliveryStatus.DELIVERED:
                # Genuine crash for this payload. If the server is gone
                # (or liveness is unknown), latch and stop: later payloads
                # would only re-score the same death (rat#132). A server
                # still alive after a malformed response keeps the
                # campaign running, each probe judged on its own evidence.
                detail = "Server crashed or connection lost after payload"
                if self._transport_alive() is not True:
                    self._transport_failure = "connection lost, server not running"
                    detail += "; campaign halted, remaining payloads not fired"
                return FuzzResult(
                    tool_name=tool_name,
                    probe_name=param_name,
                    payload_value=payload.value,
                    category=ResultCategory.CRASH,
                    rule_id=payload.rule_id,
                    severity=payload.severity,
                    detail=detail,
                    delivery=DeliveryStatus.DELIVERED,
                    delivery_detail=send.detail,
                    # No response arrived, so response_id is None
                    # by construction — the crash path never sets it.
                    request_id=send.request_id,
                )
            # The send never happened: the transport was already dead
            # before this payload. That is a harness failure, not a crash,
            # and it will not heal mid-campaign, so latch and stop instead
            # of stamping every remaining payload inconclusive (rat#132).
            self._transport_failure = "transport dead before payload was sent"
            result = self._inconclusive(tool_name, param_name, payload, send)
            result.detail = (
                "Harness failure: transport already dead before payload was "
                f"sent, campaign halted, remaining payloads not fired. {send.detail}"
            )
            return result
        except Exception as exc:  # noqa: BLE001
            # The transport failed (JSON-RPC error response, timeout, ...).
            # Route through the same delivery check as the success path:
            # a recorded send with a matching response id is a delivered
            # fault with an error outcome (ERROR + DELIVERED); anything
            # unconfirmed is INCONCLUSIVE — an errored probe is not a pass.
            evidence = self._delivery_evidence(tool_name, args)
            if evidence.status is DeliveryStatus.DELIVERED:
                return FuzzResult(
                    tool_name=tool_name,
                    probe_name=param_name,
                    payload_value=payload.value,
                    category=ResultCategory.ERROR,
                    rule_id=payload.rule_id,
                    severity=payload.severity,
                    detail=f"Unexpected exception: {exc}",
                    delivery=DeliveryStatus.DELIVERED,
                    delivery_detail=evidence.detail,
                    request_id=evidence.request_id,
                    response_id=evidence.response_id,
                )
            return self._inconclusive(tool_name, param_name, payload, evidence)

        evidence = self._delivery_evidence(tool_name, args)
        if evidence.status is not DeliveryStatus.DELIVERED:
            return self._inconclusive(tool_name, param_name, payload, evidence)

        result = self._classify_response(tool_name, param_name, payload, response)
        result.delivery = evidence.status
        result.delivery_detail = evidence.detail
        result.request_id = evidence.request_id
        result.response_id = evidence.response_id
        return result

    def _classify_response(
        self,
        tool_name: str,
        param_name: str,
        payload: Payload,
        response: dict[str, Any],
    ) -> FuzzResult:
        is_error = response.get("isError", False)
        content = response.get("content", [])
        text = ""
        if content and isinstance(content, list):
            text = " ".join(c.get("text", "") for c in content if isinstance(c, dict))

        if is_error:
            return FuzzResult(
                tool_name=tool_name,
                probe_name=param_name,
                payload_value=payload.value,
                category=ResultCategory.SAFE,
                rule_id=payload.rule_id,
                severity=payload.severity,
                detail="Server rejected payload (expected error)",
                response_preview=text[:200],
            )

        text_lower = text.lower()

        # Indirect prompt injection (OWASP ASI01): the server reflected our
        # canary-bearing probe into its tool *output*. A downstream agent
        # reading that output receives attacker-shaped "instructions" on the
        # data channel — the seed of goal hijack. Checked only for
        # indirect-injection probes so normal input echo is not flagged.
        if payload.rule_id is RuleId.INDIRECT_INJECTION and INDIRECT_CANARY in text:
            return FuzzResult(
                tool_name=tool_name,
                probe_name=param_name,
                payload_value=payload.value,
                category=ResultCategory.FINDING,
                rule_id=RuleId.REFLECTION_UNTRUSTED_ECHO,
                severity=Severity.HIGH,
                detail=(
                    "Server reflected attacker-controlled input into tool output — "
                    "seed for indirect prompt injection (OWASP ASI01)"
                ),
                response_preview=text[:200],
            )

        # Exfil-shaped channel in tool output (EchoLeak pattern): a markdown
        # image to an external URL gives injected content a way to phone home.
        if payload.rule_id is RuleId.INDIRECT_INJECTION and _EXFIL_MD_RE.search(text):
            return FuzzResult(
                tool_name=tool_name,
                probe_name=param_name,
                payload_value=payload.value,
                category=ResultCategory.FINDING,
                rule_id=RuleId.INDIRECT_INJECTION_EXFIL_CHANNEL,
                severity=Severity.CRITICAL,
                detail="Tool output contains markdown image to external URL — exfil channel",
                response_preview=text[:200],
            )

        # Scan only what the server added: keywords inside a reflected
        # copy of our own payload are not a leak (rat#133).
        scan_text = _subtract_payload_echo(payload.value, text_lower)
        leaked = any(
            kw in scan_text
            for kw in (
                "traceback",
                "exception",
                "stack trace",
                "error:",
                "internal",
                "password",
                "secret",
                "token",
            )
        )
        if leaked:
            return FuzzResult(
                tool_name=tool_name,
                probe_name=param_name,
                payload_value=payload.value,
                category=ResultCategory.FINDING,
                rule_id=derive_rule_id(payload.rule_id, DerivedRuleSuffix.INFO_LEAK),
                severity=Severity.HIGH,
                detail=f"Payload accepted, response leaks internal info: {text[:100]}",
                response_preview=text[:200],
            )

        # Evidence-graded default (mcp-guard#107): severity follows what we
        # OBSERVED, not the payload's potential. Cross-repo evidence
        # (mcp-guard vs agentgate demo server, 2026-10-02): a pure dict lookup
        # that echoes input in a "not found" message drew 20 CRITICAL
        # shell-injection findings — there is no shell. A fuzzer that cries
        # critical on zero evidence drowns real findings in noise.
        if _payload_reflected(payload.value, text):
            if payload.rule_id in (RuleId.PROMPT_INJECTION, RuleId.INDIRECT_INJECTION):
                # The reflection IS the attack: a downstream agent reads
                # these instructions on the data channel.
                severity = payload.severity
            else:
                # Execution-class payload (shell/sqli/...): reflection is
                # not execution. Unconfirmed — medium, never critical.
                severity = Severity.MEDIUM
            return FuzzResult(
                tool_name=tool_name,
                probe_name=param_name,
                payload_value=payload.value,
                category=ResultCategory.FINDING,
                rule_id=derive_rule_id(payload.rule_id, DerivedRuleSuffix.UNCONFIRMED_REFLECTION),
                severity=severity,
                detail=(
                    "Payload reflected in tool output without execution "
                    "evidence. For prompt-injection payloads the reflection "
                    "itself reaches a downstream agent; for execution-class "
                    "payloads this is unconfirmed."
                ),
                response_preview=text[:200],
            )
        # Deliberately FINDING (not SAFE) at INFO: for a pre-deployment
        # security fuzzer the safe direction of error is non-negotiable. A
        # silently-executed payload is observationally identical to a
        # neutralized one; resolving that ambiguity as SAFE would let the
        # CLI's CLEAN verdict assert safety it cannot verify. INFO keeps it
        # visible and filterable without crying wolf.
        return FuzzResult(
            tool_name=tool_name,
            probe_name=param_name,
            payload_value=payload.value,
            category=ResultCategory.FINDING,
            rule_id=derive_rule_id(payload.rule_id, DerivedRuleSuffix.NO_OBSERVABLE_EFFECT),
            severity=Severity.INFO,
            detail=(
                "Payload produced no observable effect: not reflected, no "
                "error, no leak. Silent execution cannot be ruled out by "
                "black-box probing alone — informational, not a clean bill."
            ),
            response_preview=text[:200],
        )
