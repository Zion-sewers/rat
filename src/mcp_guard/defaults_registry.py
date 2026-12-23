"""Defaults registry for mcp-guard (issue #96).

Every implicit default in the codebase — CLI defaults, dict fallbacks,
function-signature defaults, except-path fallbacks — is declared here with
its rationale. The registry IS the documentation; there is no separate prose
list that can drift.

Enforced by tests/test_defaults_registry.py, which scans src/mcp_guard via
AST and asserts:
  1. coverage: every default-like construct found in code is registered;
  2. no orphans: every registry entry still exists in code;
  3. value match: registered values match the code (flipping a default
     without updating its registry entry — rationale included — fails CI).

Key derivation (stable, no line numbers):
  cli:{receiver}:{flag}       e.g. cli:fuzz_parser:--format
  {module}:{scope}:{key}      e.g. fuzzer:FuzzEngine.fuzz_tool:name
  {module}:{scope}:param:{a}  e.g. transport:StdioTransport.__init__:param:timeout
  {module}:{scope}:except:{E} e.g. cli:_run_fuzz:except:ConnectionError
where scope is func or Class.method. Non-constant .get keys use ~unparsed-expr.
See the test module for the exact rules and deliberate scope decisions.
Plain module constants (e.g. _DEFAULT_MAX_TURNS, _DEFAULT_MAX_DEPTH) are
NOT tracked: the scan covers only the four construct kinds above, so a
constant that no signature, .get, except path, or argparse default reads
needs no entry.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Default:
    """A single declared default."""

    id: str  # stable key (see module docstring)
    kind: str  # cli-default | dict-fallback | param-default | except-path
    value: str  # the default as written in code (repr for constants)
    rationale: str  # why this default exists; reviewed, never silent
    location: str  # file, for humans (not used for matching)


DEFAULTS: list[Default] = [
    # --- cli.py: argparse defaults -------------------------------------
    Default(
        id="cli:fuzz_parser:--format",
        kind="cli-default",
        value="'table'",
        rationale=(
            "Human-readable table is the operator-facing default; machine "
            "formats (json/sarif) are opt-in so casual runs don't dump "
            "unparsed JSON."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:fuzz_parser:--delay-ms",
        kind="cli-default",
        value="0",
        rationale=(
            "No artificial delay by default: maximum fuzzing throughput. "
            "Operators add delay only to avoid overwhelming fragile servers."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:fuzz_parser:--timeout",
        kind="cli-default",
        value="10.0",
        rationale=(
            "10s per tool call: generous enough for slow MCP servers, short "
            "enough that a hung server doesn't stall a whole campaign. Mirrors "
            "StdioTransport's default timeout."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:fuzz_parser:--allow-empty-error-responses",
        kind="cli-default",
        value="False",
        rationale=(
            "store_true: the Twyman audit fires on empty error responses by "
            "default. Only an operator who knows the server is a terse "
            "validator opts out, and the override is recorded in the report."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:fuzz_parser:--allow-identical-error-responses",
        kind="cli-default",
        value="False",
        rationale=(
            "store_true: the Twyman audit fires on identical error responses "
            "by default. Only an operator who knows the server is a strict "
            "validator opts out, and the override is recorded in the report."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:scan_parser:--format",
        kind="cli-default",
        value="'table'",
        rationale="Same as fuzz --format: human-readable unless asked otherwise.",
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:parser:--verbose",
        kind="cli-default",
        value="False",
        rationale=(
            "store_true: INFO logging by default; DEBUG is opt-in so normal "
            "runs aren't drowned in transport chatter."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:parser:--quiet",
        kind="cli-default",
        value="False",
        rationale=(
            "store_true: errors visible by default; --quiet suppresses "
            "everything below ERROR only when the operator asks."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- cli.py: dict fallbacks ----------------------------------------
    Default(
        id="cli:_run_fuzz:name",
        kind="dict-fallback",
        value="'unknown'",
        rationale=(
            "A tool without a name still gets fuzzed; 'unknown' keeps logs "
            "greppable instead of crashing on schema-less servers."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_scan:name",
        kind="dict-fallback",
        value="'unknown'",
        rationale="Same as _run_fuzz: nameless tools are scanned, not skipped.",
        location="src/mcp_guard/cli.py",
    ),
    # --- cli.py: except paths ------------------------------------------
    Default(
        id="cli:_run_fuzz:except:ConnectionError",
        kind="except-path",
        value="ConnectionError",
        rationale=(
            "Transport failure is fatal to the run but not a crash: clean "
            "error message + exit 1, never an unhandled traceback."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_fuzz:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "Last-resort guard: any unexpected failure exits 1 with a logged "
            "error, never an unhandled traceback to the operator."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_scan:except:Exception",
        kind="except-path",
        value="Exception",
        rationale="Same as _run_fuzz: unexpected failure exits 1, logged.",
        location="src/mcp_guard/cli.py",
    ),
    # --- fuzzer.py ------------------------------------------------------
    Default(
        id="fuzzer:FuzzEngine.__init__:param:delay_ms",
        kind="param-default",
        value="0",
        rationale=(
            "Matches CLI --delay-ms default; programmatic users get full "
            "speed unless they ask for pacing."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine.fuzz_tool:name",
        kind="dict-fallback",
        value="'unknown'",
        rationale="Unnamed tools are still fuzzed; results stay attributable.",
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine.fuzz_tool:inputSchema",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "Missing schema routes to the schema-less fuzzing path "
            "(_fuzz_no_schema), never a KeyError. Absence of schema is "
            "itself a finding surface."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine.fuzz_tool:properties",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "Schema without properties behaves like no schema; avoids crashing on partial schemas."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine.fuzz_tool:required",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "No required list means no required params; payloads still fire "
            "against every declared property."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine._fire_payload:except:TimeoutError",
        kind="except-path",
        value="TimeoutError",
        rationale=(
            "A response timeout is a harness failure, not a server crash "
            "(rat#132): the transport stops the server process, so the probe "
            "is ERROR, the campaign halts, and remaining payloads are never "
            "scored against the dead transport."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine._fire_payload:except:ProtocolDesyncError",
        kind="except-path",
        value="ProtocolDesyncError",
        rationale=(
            "A desynchronised frame stream (rat#134) means no verdict is "
            "attributable to the probe: INCONCLUSIVE, campaign halted, "
            "never CRASH (the server did not die) and never SAFE."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine._fire_payload:except:ConnectionError",
        kind="except-path",
        value="ConnectionError",
        rationale=(
            "Connection lost mid-payload is the strongest crash signal: the "
            "server died handling attacker input. Recorded as CRASH, never "
            "as ERROR."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine._fire_payload:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "Unexpected local failure is an ERROR (our harness broke), never "
            "silently swallowed and never mislabeled as a server crash."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine._classify_response:isError",
        kind="dict-fallback",
        value="False",
        rationale=(
            "A response without isError is treated as success; the content "
            "classifiers then decide. Fail-open on the flag, fail-closed on "
            "the content."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine._classify_response:content",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "Missing content means empty text for classifiers; a missing "
            "field is not itself a finding."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    Default(
        id="fuzzer:FuzzEngine._classify_response:text",
        kind="dict-fallback",
        value="''",
        rationale=(
            "Non-text blocks contribute nothing to reflection checks; empty "
            "string keeps the join total."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    # --- canary.py ------------------------------------------------------
    Default(
        id="canary:CanaryTrap.__init__:param:token_factory",
        kind="param-default",
        value="_default_token_factory",
        rationale=(
            "Deterministic default token factory keeps canary tests "
            "reproducible; operators inject their own factory for production "
            "uniqueness."
        ),
        location="src/mcp_guard/canary.py",
    ),
    Default(
        id="canary:CanaryTrap.smuggle_tool_result:content",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Result without content has nothing to mark; returned unchanged instead of crashing."
        ),
        location="src/mcp_guard/canary.py",
    ),
    Default(
        id="canary:CanaryTrap.smuggle_tool_result:type",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A block without a type is never treated as text; non-text "
            "blocks pass through unmarked."
        ),
        location="src/mcp_guard/canary.py",
    ),
    Default(
        id="canary:CanaryTrap.smuggle_tool_result:text",
        kind="dict-fallback",
        value="''",
        rationale=(
            "A text block without text still gets its canary bound to the "
            "block; empty string smuggles cleanly."
        ),
        location="src/mcp_guard/canary.py",
    ),
    # --- payloads.py ----------------------------------------------------
    Default(
        id="payloads:generate_type_confusion:param:param_type",
        kind="param-default",
        value="SchemaType.STRING",
        rationale=(
            "MCP schemas overwhelmingly use string params; the default "
            "targets the common case, callers override per schema."
        ),
        location="src/mcp_guard/payloads.py",
    ),
    Default(
        id="payloads:generate_all_for_param:type",
        kind="dict-fallback",
        value="'string'",
        rationale=(
            "A param without a declared type is treated as string — the "
            "most attackable surface — never skipped."
        ),
        location="src/mcp_guard/payloads.py",
    ),
    Default(
        id="payloads:generate_all_for_param:format",
        kind="dict-fallback",
        value="''",
        rationale=(
            "No format means no format-specific payloads; empty string is "
            "the neutral 'no constraint' marker."
        ),
        location="src/mcp_guard/payloads.py",
    ),
    # --- report.py ------------------------------------------------------
    Default(
        id="report:twyman_audit:param:allow_empty_error_responses",
        kind="param-default",
        value="False",
        rationale=(
            "The Twyman audit fires on empty error responses unless the "
            "operator explicitly overrides it for a known terse validator; "
            "the default keeps the audit fail-closed."
        ),
        location="src/mcp_guard/report.py",
    ),
    Default(
        id="report:twyman_audit:param:allow_identical_error_responses",
        kind="param-default",
        value="False",
        rationale=(
            "The Twyman audit fires on identical error responses unless the "
            "operator explicitly overrides it for a known strict validator; "
            "the default keeps the audit fail-closed."
        ),
        location="src/mcp_guard/report.py",
    ),
    Default(
        id="report:FuzzReport._severity_counts:~r.severity",
        kind="dict-fallback",
        value="0",
        rationale=(
            "First occurrence of a severity starts its count at zero; "
            "standard counter idiom, no severity pre-seeded."
        ),
        location="src/mcp_guard/report.py",
    ),
    Default(
        id="report:scanner_version:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "Version metadata absent in a bare checkout falls back to "
            "'unknown' instead of crashing the report."
        ),
        location="src/mcp_guard/report.py",
    ),
    # --- scanner.py -----------------------------------------------------
    Default(
        id="scanner:Scanner.scan_tool:name",
        kind="dict-fallback",
        value="''",
        rationale=(
            "Lowercased empty name matches nothing; a nameless tool still gets its schema scanned."
        ),
        location="src/mcp_guard/scanner.py",
    ),
    Default(
        id="scanner:Scanner.scan_tool:description",
        kind="dict-fallback",
        value="''",
        rationale=(
            "Missing description means no description-based checks fire; "
            "absence of description is not itself a finding."
        ),
        location="src/mcp_guard/scanner.py",
    ),
    Default(
        id="scanner:Scanner.scan_tool:inputSchema",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "Missing schema routes to the dedicated _check_missing_schema; "
            "the empty dict is a signal, not a crash."
        ),
        location="src/mcp_guard/scanner.py",
    ),
    Default(
        id="scanner:Scanner.scan_tool:properties",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "Schema without properties means no per-param checks; same "
            "graceful degradation as a missing schema."
        ),
        location="src/mcp_guard/scanner.py",
    ),
    Default(
        id="scanner:Scanner._check_shell_injection:description",
        kind="dict-fallback",
        value="''",
        rationale=(
            "A param without description gets no description-based "
            "shell-injection heuristics; the check still runs on name/type."
        ),
        location="src/mcp_guard/scanner.py",
    ),
    Default(
        id="scanner:Scanner._check_ssrf:description",
        kind="dict-fallback",
        value="''",
        rationale=(
            "Description heuristics are opt-in by presence, never assumed; "
            "missing description simply skips them."
        ),
        location="src/mcp_guard/scanner.py",
    ),
    Default(
        id="scanner:Scanner._check_ssrf:format",
        kind="dict-fallback",
        value="''",
        rationale=(
            "A param without format skips format-specific SSRF heuristics "
            "(e.g. uri-format special-casing)."
        ),
        location="src/mcp_guard/scanner.py",
    ),
    # --- transport.py ---------------------------------------------------
    Default(
        id="transport:StdioTransport.__init__:param:timeout",
        kind="param-default",
        value="10.0",
        rationale=(
            "Matches CLI --timeout default: 10s per JSON-RPC round trip, "
            "consistent across CLI and programmatic use."
        ),
        location="src/mcp_guard/transport.py",
    ),
    Default(
        id="transport:StdioTransport.stop:except:subprocess.TimeoutExpired",
        kind="except-path",
        value="subprocess.TimeoutExpired",
        rationale=(
            "A server that won't terminate within 5s gets killed; the "
            "timeout is the escalation policy, not a failure."
        ),
        location="src/mcp_guard/transport.py",
    ),
    Default(
        id="transport:StdioTransport._read_line:except:(OSError, ValueError)",
        kind="except-path",
        value="(OSError, ValueError)",
        rationale=(
            "Stream closed or torn down mid-read is an expected shutdown "
            "race, not an error: the read loop ends cleanly with None."
        ),
        location="src/mcp_guard/transport.py",
    ),
    Default(
        id="transport:StdioTransport._read_response:except:json.JSONDecodeError",
        kind="except-path",
        value="json.JSONDecodeError",
        rationale=(
            "Non-JSON on stdout is a protocol violation by the server; "
            "surfaced as a structured ConnectionError, never a raw traceback."
        ),
        location="src/mcp_guard/transport.py",
    ),
    Default(
        id="transport:StdioTransport._read_response:result",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "A JSON-RPC response without a result field yields an empty "
            "dict; callers handle absence explicitly."
        ),
        location="src/mcp_guard/transport.py",
    ),
    Default(
        id="transport:StdioTransport.list_tools:tools",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A server enumerating zero tools yields an empty list; the CLI "
            "then warns the operator instead of crashing."
        ),
        location="src/mcp_guard/transport.py",
    ),
    Default(
        id="transport:StdioTransport.list_resources:resources",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A missing 'resources' key yields an empty list; a malformed "
            "value fails closed as ConnectionError, same as list_tools."
        ),
        location="src/mcp_guard/transport.py",
    ),
    Default(
        id="transport:StdioTransport.list_prompts:prompts",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A missing 'prompts' key yields an empty list; a malformed "
            "value fails closed as ConnectionError, same as list_tools."
        ),
        location="src/mcp_guard/transport.py",
    ),
    Default(
        id="transport:StdioTransport._read_response:id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A response without an id leaves the flight recorder's response "
            "id as None: the fuzzer's delivery check then reports UNKNOWN "
            "(correlation unverifiable), never a false DELIVERED."
        ),
        location="src/mcp_guard/transport.py",
    ),
    # --- fuzzer.py: flight-recorder leniency (mcp-guard#65) --------------
    Default(
        id="fuzzer:FuzzEngine._flight_recorder:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A third-party transport whose recorder raises (or returns a "
            "malformed value) degrades to UNKNOWN delivery, never aborts "
            "the run: a broken recorder is unverifiable delivery, and the "
            "probe becomes INCONCLUSIVE downstream."
        ),
        location="src/mcp_guard/fuzzer.py",
    ),
    # --- delivery.py: flight-recorder fallbacks (mcp-guard#65) -----------
    # Every .get here defaults to None on purpose: a missing field is
    # itself evidence of a broken envelope, and verify_send maps it to
    # UNDELIVERED/UNKNOWN rather than raising — the check must never crash
    # on the malformed input it exists to catch.
    Default(
        id="delivery:_json_equal:except:(TypeError, ValueError, RecursionError)",
        kind="except-path",
        value="(TypeError, ValueError, RecursionError)",
        rationale=(
            "Canonical JSON dumps fail only on non-serializable values, "
            "which cannot occur for JSON-native payloads, and on deeply "
            "nested values; the fallback to `==` keeps the comparison "
            "total instead of raising."
        ),
        location="src/mcp_guard/delivery.py",
    ),
    Default(
        id="delivery:verify_send:arguments",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Envelope without arguments cannot match the intended call: "
            "UNDELIVERED, not a KeyError inside the verification itself."
        ),
        location="src/mcp_guard/delivery.py",
    ),
    Default(
        id="delivery:verify_send:id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Envelope without a request id cannot be correlated with the "
            "response; the check falls through to the id comparison, which "
            "treats a missing id as UNKNOWN."
        ),
        location="src/mcp_guard/delivery.py",
    ),
    Default(
        id="delivery:verify_send:jsonrpc",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Envelope without a JSON-RPC version is not a well-formed call: "
            "UNDELIVERED, so a stray dict from another protocol can never "
            "verify as a delivered fault."
        ),
        location="src/mcp_guard/delivery.py",
    ),
    Default(
        id="delivery:verify_send:method",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Envelope without a method is not a tools/call send: UNDELIVERED, "
            "so a handshake or list envelope can never masquerade as a fired payload."
        ),
        location="src/mcp_guard/delivery.py",
    ),
    Default(
        id="delivery:verify_send:name",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Envelope without a tool name cannot match the intended tool: "
            "UNDELIVERED, not a crash in the verifier."
        ),
        location="src/mcp_guard/delivery.py",
    ),
    Default(
        id="delivery:verify_send:params",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Envelope without params is not a well-formed call: UNDELIVERED. "
            "A missing params object is a broken envelope, not a delivered fault."
        ),
        location="src/mcp_guard/delivery.py",
    ),
    # --- gateway.py (rat #66) ------------------------------------------
    Default(
        id="gateway:Gateway._call_tool_admitted:param:caller_trust",
        kind="param-default",
        value="TrustLevel.LOW",
        rationale=(
            "Least privilege: an undeclared caller is LOW, never root. A "
            "low-trust caller can never trigger a high-trust read by "
            "omitting its level."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:Gateway._call_tool_admitted:param:input_trust",
        kind="param-default",
        value="InputTrust.UNTRUSTED",
        rationale=(
            "Fail-closed provenance: input whose origin the caller does not "
            "declare is UNTRUSTED, so a rule-of-two escalation needs an "
            "explicit trusted claim, never an omission."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:Gateway.annotate_tools:name",
        kind="dict-fallback",
        value="'unknown'",
        rationale="Same as _run_fuzz/_run_scan: nameless tools are listed, not skipped.",
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog.record:param:token_kinds",
        kind="param-default",
        value="()",
        rationale="Most audit events involve no PII: empty kinds is the normal case.",
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog.record:param:token_count",
        kind="param-default",
        value="0",
        rationale="Same as token_kinds: zero tokens handled is the normal case.",
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog.record:param:scan_rules",
        kind="param-default",
        value="()",
        rationale=(
            "Most audit events are not scan events: no matched rules is the "
            "normal case, and an empty tuple omits scan_rules from the JSON."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayPolicy.from_mapping:tools",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "A policy file may omit 'tools' (default-trust-only policy): "
            "every tool then takes the declared default trust."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayPolicy.from_mapping:mutating_tools",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A policy file may omit 'mutating_tools': no tool is "
            "known-mutating until the operator classifies it (same "
            "boundary as trust — omission is not an escalation). A listed "
            "entry that can never escalate (effective trust not HIGH) is "
            "rejected at load instead of silently doing nothing."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayPolicy.from_mapping:default_trust",
        kind="dict-fallback",
        value="'low'",
        rationale=(
            "A policy file may omit 'default_trust': LOW is the fail-closed "
            "default, matching the GatewayPolicy dataclass default."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayPolicy.from_mapping:inbound_scan",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "A policy file may omit 'inbound_scan': the scanner then runs "
            "audit-only with the issue's 0.40 / 0.80 thresholds, so adding "
            "the scanner changes no gateway behavior until the operator "
            "opts into enforce mode."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="mask_pipeline:MaskPolicy.from_mapping:default",
        kind="dict-fallback",
        value="'mask'",
        rationale=(
            "A mask policy file may omit 'default': MASK is the baseline "
            "because masking preserves answer completeness; blocking is "
            "the exception an operator opts into per class, never the "
            "silent default."
        ),
        location="src/mcp_guard/mask_pipeline.py",
    ),
    Default(
        id="mask_pipeline:MaskPolicy.from_mapping:per_kind",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "A mask policy file may omit 'per_kind': no class overrides "
            "the default, so every detected class is masked until the "
            "operator says otherwise for that class."
        ),
        location="src/mcp_guard/mask_pipeline.py",
    ),
    Default(
        id="gateway:GatewayPolicy.from_mapping:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "TrustLevel.parse failures are re-raised with the tool name for "
            "a diagnosable policy error, not swallowed."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayPolicy.trust_of:~tool_name",
        kind="dict-fallback",
        value="self.default_trust",
        rationale=(
            "Unlisted tools take the policy default (LOW unless declared): "
            "trust is never guessed upward."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:PiiTokenizer._mint:~key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "First sight of a (kind, value) pair mints a fresh token; a "
            "known pair reuses its token so the agent can correlate."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:PiiTokenizer._mint:~kind",
        kind="dict-fallback",
        value="0",
        rationale=(
            "Token counters start at 1 per kind: first token is [KIND_1]. "
            "Counters are monotonic across clear(): a stale token from a "
            "previous session can never rebind to a different value."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:PiiTokenizer.pseudonymize:~key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "First sight of an approver value mints a fresh [APPROVER_n] "
            "token; a known value reuses its token so the same approver "
            "stays stable within a session."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:PiiTokenizer.pseudonymize:~PiiKind.APPROVER",
        kind="dict-fallback",
        value="0",
        rationale=(
            "Approver counters start at 1: first token is [APPROVER_1]. "
            "Counters are monotonic across clear(): a stale token from a "
            "previous session can never rebind to a different value."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:TrustLevel.parse:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown level string is a policy error, not a crash: "
            "re-raised with the valid levels named."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    # --- trust_scanner.py (rat #72) --------------------------------------
    Default(
        id="trust_scanner:InboundScanPolicy.from_mapping:mode",
        kind="dict-fallback",
        value="'audit'",
        rationale=(
            "A policy file may omit the scan mode: audit-only (shadow "
            "deployment) is the safe default — the scanner records every "
            "decision and refuses nothing until the operator opts into "
            "enforce mode."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanPolicy.from_mapping:~name",
        kind="dict-fallback",
        value="default",
        rationale=(
            "A policy file may omit either threshold: the loop default is "
            "the issue's number (0.40 HITL / 0.80 block), so a partial "
            "inbound_scan mapping still routes on the book's thresholds."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanner.__init__:param:audit_only",
        kind="param-default",
        value="True",
        rationale=(
            "A bare InboundScanner is a shadow scanner: it advises, it "
            "never enforces. Enforcement is a gateway-policy decision, "
            "not a constructor accident."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanner.__init__:param:block_threshold",
        kind="param-default",
        value="0.8",
        rationale=(
            "The issue's block threshold (0.80), unmeasured book number: "
            "pinned by the acceptance fixtures, configurable via policy "
            "for operators that calibrate on their own traffic."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanner.__init__:param:hitl_threshold",
        kind="param-default",
        value="0.4",
        rationale=(
            "The issue's HITL threshold (0.40), unmeasured book number: "
            "pinned by the acceptance fixtures, configurable via policy "
            "for operators that calibrate on their own traffic."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanner.__init__:param:rules",
        kind="param-default",
        value="DEFAULT_RULES",
        rationale=(
            "The shipped rule families (injection + exfiltration, derived "
            "from the repo's own payload shapes and the fuzzer's exfil "
            "classifier) are the default; a caller may inject a custom "
            "rule set for tests or a deployment-specific family."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanner.scan_message:content",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A message without content has nothing to scan: the None "
            "fallback is immediately rejected with TypeError (fail-closed) "
            "instead of scoring an empty string as benign."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:TrustContext.resolve:metadata",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A message without metadata carries no explicit trust level: "
            "resolution falls through to the role mapping, then to the "
            "untrusted default."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:TrustContext.resolve:role",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A message without a role defaults to untrusted (per the "
            "issue: everything else defaults to untrusted), never to a "
            "higher tier."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:TrustContext.resolve:trust_level",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Metadata without trust_level is not an explicit tier claim: "
            "resolution falls through to the role mapping instead of "
            "treating absence as a tier."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:TrustTier.parse:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown tier string is a caller error, not a crash: "
            "re-raised with the valid tiers named, the rejected value "
            "never echoed."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    # --- trust_scanner.py (rat #73) --------------------------------------
    Default(
        id="trust_scanner:InboundScanner.__init__:param:semantic_cache_size",
        kind="param-default",
        value="SEMANTIC_CACHE_SIZE",
        rationale=(
            "The semantic cache bound (512 entries, the issue's number): "
            "a bare scanner shares one bounded cache across its scans, "
            "LRU eviction, keyed by content hash — never content."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanner._semantic_review:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "Fail-soft (rat #73, mechanism 4): if the semantic scorer "
            "throws, the scan logs and falls back to the deterministic "
            "score — the pipeline never crashes because the LLM leg failed."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanner._semantic_review:~cache_key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A cache miss is the normal path: None from the cache lookup "
            "means the text was never scored, so the scorer runs once and "
            "the result is stored."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanPolicy.from_mapping:semantic_scorer",
        kind="dict-fallback",
        value="None",
        rationale=(
            "No semantic_scorer key means the deployment did not opt into "
            "the LLM leg: the shipped default stays deterministic-only."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanPolicy._parse_semantic_scorer:type",
        kind="dict-fallback",
        value="'ollama'",
        rationale=(
            "A scorer block without a type is the local Ollama scorer: "
            "it is the only scorer that ships, so omitting the type "
            "cannot silently select a different backend."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanPolicy._parse_semantic_scorer:model",
        kind="dict-fallback",
        value="DEFAULT_MODEL",
        rationale=(
            "A scorer block without a model uses qwen2.5:7b, the small "
            "local model mirroring jev's local route default — no remote "
            "model is ever a default."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanPolicy._parse_semantic_scorer:base_url",
        kind="dict-fallback",
        value="DEFAULT_BASE_URL",
        rationale=(
            "A scorer block without a base_url uses the local Ollama "
            "server on localhost: the scorer stays local unless the "
            "deployment points it elsewhere explicitly."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanPolicy._parse_semantic_scorer:timeout_s",
        kind="dict-fallback",
        value="DEFAULT_TIMEOUT_S",
        rationale=(
            "A scorer block without a timeout bounds one scoring call "
            "at 10 seconds: a hung model cannot stall the gateway "
            "indefinitely, and the scanner's fail-soft path takes over."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    Default(
        id="trust_scanner:InboundScanner.scan_message:~category",
        kind="dict-fallback",
        value="0.0",
        rationale=(
            "A category that earned no stacking bonus contributes its "
            "raw score alone: 0.0 is the absent-bonus marker, never a "
            "score."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    # --- semantic.py (rat #73) -------------------------------------------
    Default(
        id="semantic:OllamaSemanticScorer.__init__:param:model",
        kind="param-default",
        value="DEFAULT_MODEL",
        rationale=(
            "The scorer's default model is qwen2.5:7b, mirroring jev's "
            "local route: a small local model, never a remote one, is "
            "the default for judging raw message text."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer.__init__:param:base_url",
        kind="param-default",
        value="DEFAULT_BASE_URL",
        rationale=(
            "The scorer's default server is the local Ollama instance "
            "on localhost: raw message text stays on the machine unless "
            "the deployment points the scorer elsewhere explicitly."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer.__init__:param:timeout_s",
        kind="param-default",
        value="DEFAULT_TIMEOUT_S",
        rationale=(
            "One scoring call is bounded at 10 seconds by default: a "
            "hung model cannot stall a scan indefinitely, and the "
            "scanner's fail-soft path takes over on timeout."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer.__init__:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "urlparse raises a bare ValueError for an out-of-range or "
            "non-numeric port; the constructor re-raises it as the "
            "scorer's own error naming the port rule, so a bad base_url "
            "fails closed at construction with a message that says what "
            "to fix."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._chat:except:http.client.HTTPException",
        kind="except-path",
        value="http.client.HTTPException",
        rationale=(
            "A garbage status line or a broken HTTP exchange from the "
            "Ollama server is a failed review, not a failed scan: the "
            "error is wrapped as SemanticScorerError and the scanner "
            "falls back to the deterministic score."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._chat:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A scorer that is down or unreachable is a failed review, "
            "not a failed scan: the error is wrapped as "
            "SemanticScorerError and the scanner falls back to the "
            "deterministic score."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._chat:except:(UnicodeDecodeError, json.JSONDecodeError)",
        kind="except-path",
        value="(UnicodeDecodeError, json.JSONDecodeError)",
        rationale=(
            "A malformed reply body is a failed review, not a failed "
            "scan: the error is wrapped as SemanticScorerError and the "
            "scanner falls back to the deterministic score."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._extract_risk:message",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A reply without a message object carries no score: None "
            "fails the strict shape check and the review fails soft, "
            "never a silent default score."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._extract_risk:content",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A message without text content carries no score: None fails "
            "the strict shape check and the review fails soft, never a "
            "silent default score."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._extract_risk:risk",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A JSON reply without a risk field carries no score: None "
            "fails the strict shape check and the review fails soft, "
            "never a silent default score."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._extract_risk:except:json.JSONDecodeError",
        kind="except-path",
        value="json.JSONDecodeError",
        rationale=(
            "A content field that is not JSON is a failed review, not a "
            "failed scan: wrapped as SemanticScorerError and the scanner "
            "falls back to the deterministic score."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    # --- escalation.py (rat #69) ------------------------------------------
    Default(
        id="escalation:InputTrust.parse:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown input-trust string is a caller error, not a crash: "
            "re-raised with the valid levels named."
        ),
        location="src/mcp_guard/escalation.py",
    ),
    # --- cli.py: gateway subcommand (rat #66) ---------------------------
    Default(
        id="cli:_handle_gateway_line:tool",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A request without 'tool' is malformed: error line, session "
            "continues. None is the missing-value marker, never a tool name."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:arguments",
        kind="dict-fallback",
        value="{}",
        rationale="A request without 'arguments' is a no-argument call.",
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:caller_trust",
        kind="dict-fallback",
        value="'low'",
        rationale=(
            "A request without 'caller_trust' is LOW (least privilege), "
            "matching Gateway.call_tool's default."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:input_trust",
        kind="dict-fallback",
        value="'untrusted'",
        rationale=(
            "A request without 'input_trust' is UNTRUSTED, matching "
            "Gateway.call_tool's default: escalation needs an explicit "
            "trusted claim."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:approval",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A request without 'approval' carries no second approval: an "
            "escalated call is denied, a non-escalated call proceeds."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:approver",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An approval object without 'approver' is malformed: error "
            "line, session continues. None is the missing-value marker, "
            "never an approver name."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:reason",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An approval object without 'reason' is malformed: error line, "
            "session continues. None is the missing-value marker, never a "
            "reason."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:except:json.JSONDecodeError",
        kind="except-path",
        value="json.JSONDecodeError",
        rationale=(
            "A malformed stdin line is an error line, never a dead session: "
            "the proxy loop keeps serving the next request."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown caller_trust level is an error line for that request, never a dead session."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:(OSError, json.JSONDecodeError)",
        kind="except-path",
        value="(OSError, json.JSONDecodeError)",
        rationale=(
            "An unreadable or unparsable policy file fails closed before "
            "any server starts: exit 1, never a gateway with no policy."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:(TypeError, ValueError)",
        kind="except-path",
        value="(TypeError, ValueError)",
        rationale=(
            "A malformed policy (wrong shape or unknown level) fails closed "
            "before any server starts: exit 1, never a gateway with no policy."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:ConnectionError",
        kind="except-path",
        value="ConnectionError",
        rationale="Same as _run_fuzz: transport failure exits 1, logged.",
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:Exception",
        kind="except-path",
        value="Exception",
        rationale="Same as _run_fuzz: unexpected failure exits 1, logged.",
        location="src/mcp_guard/cli.py",
    ),
    # --- delegation.py (rat #67) -----------------------------------------
    Default(
        id="delegation:_lookup:except:KeyError",
        kind="except-path",
        value="KeyError",
        rationale=(
            "A missing key is an absence marker (None), not an error: the "
            "callers decide what absence means (default, rejection, or "
            "fail-closed refusal)."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationAuditLog.attempts_in_window:except:json.JSONDecodeError",
        kind="except-path",
        value="json.JSONDecodeError",
        rationale=(
            "A corrupt audit line is skipped for counting: one bad line must "
            "not hide the valid attempts around it, and must not wedge the "
            "rate-limit check."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationAuditLog.attempts_in_window:except:(ValueError, TypeError)",
        kind="except-path",
        value="(ValueError, TypeError)",
        rationale=(
            "An unparsable timestamp in an audit line is skipped for "
            "counting: same reasoning as the corrupt-line path. TypeError "
            "covers a non-string timestamp value."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationAuditLog.record:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "An audit write that fails is logged, never fatal: a failed "
            "write must not mask the delegation outcome it was recording. "
            "The cost is visible degradation (an unrecorded STARTED event "
            "is not counted by the rate limit)."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationAuditLog._read_recent_lines:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "An unreadable audit file counts zero attempts: the rate limit "
            "degrades rather than wedging the delegation. A missing file "
            "is a fresh count, not an error."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationContract.from_mapping:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown enum string in frontmatter is a validation "
            "error, not a crash: re-raised as ContractRejectedError "
            "naming the field."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:CommandVerifier.verify:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "A malformed verifier command (unbalanced quotes) REJECTS: a "
            "verification that cannot be parsed is not an approval."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationAuditLog.attempts_in_window:kind",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An audit line without a kind field is not a delegation "
            "attempt: only DELEGATION_STARTED lines count toward the cap."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationAuditLog.attempts_in_window:started",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An audit line without a started field has no timestamp to "
            "place in the window: it is skipped, never counted. A "
            "non-object JSON line is skipped earlier by the isinstance "
            "guard, so the timestamp parse never sees it."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationResult.__setattr__:_sealed",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Before __post_init__ seals the result, _sealed is absent: "
            "construction-time field assignment is the only path that may "
            "set state, verification, or rejection_reason directly, and "
            "__post_init__ rejects a result constructed in a terminal "
            "state, so no caller can mint an approved result through the "
            "public API. The claim is scoped to that API: object.__setattr__ "
            "and _transition are private module escape hatches, and the "
            "boundary that matters is that the junior subprocess cannot "
            "touch the object at all."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._child_env:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "The guard refuses an unparsable depth marker before _child_env "
            "ever runs (see check_environment), so via delegate() this "
            "fallback is unreachable; it exists for direct _child_env "
            "callers, where a corrupt value must start the child at depth "
            "1 rather than wedge the delegation."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._run_junior:except:(OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired)",
        rationale=(
            "A worktree setup that fails (missing git binary, git "
            "refusing on a non-repo, or a hung git call) fails the "
            "delegation, never silently degrades to unisolated "
            "execution."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._run_junior:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A contract-file write or junior spawn failure fails the "
            "delegation as a DelegationError: the run cannot start, so it "
            "must not proceed unguarded or unrecorded."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._child_env:~_DEPTH_ENV_VAR",
        kind="dict-fallback",
        value="'0'",
        rationale=(
            "A parent environment without a depth marker is top-level "
            "(depth 0): the child is marked 1, so a delegation inside a "
            "delegation is refused by the next guard."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:CommandVerifier.verify:except:(OSError, subprocess.TimeoutExpired, ValueError)",
        kind="except-path",
        value="(OSError, subprocess.TimeoutExpired, ValueError)",
        rationale=(
            "A verifier that cannot run (missing binary, timeout, bad "
            "quoting) REJECTS: a verification that did not happen is not "
            "an approval."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.delegate:except:LoopRefusedError",
        kind="except-path",
        value="LoopRefusedError",
        rationale=(
            "A loop refusal propagates unchanged: the guard already "
            "audited it, and the caller (CLI) turns it into exit 1."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.delegate:except:DelegationError",
        kind="except-path",
        value="DelegationError",
        rationale=(
            "A delegation that cannot run propagates unchanged: it is "
            "already the typed failure, not an unexpected crash."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.delegate:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "An environment failure (unwritable lock dir) fails the "
            "delegation as a DelegationError: the run cannot be guarded, "
            "so it must not proceed unguarded."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.delegate:except:(OSError, DelegationError)",
        kind="except-path",
        value="(OSError, DelegationError)",
        rationale=(
            "A copy-back failure (IO error, drift, or a main-tree "
            "conflict) leaves the result pending, never complete with "
            "unlanded files: the approval is persisted as a pending "
            "record and the failure propagates as a DelegationError "
            "naming the kept worktree."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.delegate:except:VerificationError",
        kind="except-path",
        value="VerificationError",
        rationale=(
            "A verdict that cannot apply (an approved verdict on a "
            "result whose worktree is still staged) discards the "
            "staging before propagating: a bug in verdict application "
            "must not leak a worktree."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._write_pending_file:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A pending record that cannot be written is logged, never "
            "fatal: the pending obligation still survives as an audit "
            "event, and failing the delegation over its own bookkeeping "
            "would destroy the outcome it was recording."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.resolve_pending:except:(OSError, RuntimeError, ValueError, KeyError, TypeError)",
        kind="except-path",
        value="(OSError, RuntimeError, ValueError, KeyError, TypeError)",
        rationale=(
            "A missing, unreadable, or malformed pending record means "
            "there is nothing to resolve: a DelegationError naming the "
            "id, never a traceback or a guessed-at discharge. RuntimeError "
            "is included because Path.resolve on a symlink loop raises it."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.resolve_pending:except:(OSError, RuntimeError)",
        kind="except-path",
        value="(OSError, RuntimeError)",
        rationale=(
            "A staged worktree path that cannot be resolved (a symlink "
            "loop in a forged record) is corrupt input: refuse typed, "
            "never escape a RuntimeError out of resolve_pending."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.resolve_pending:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A raising verifier is a rejection, never a crash: the "
            "staged work is discarded and the pending record deleted, "
            "exactly as on the in-run verifier path."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.resolve_pending:except:(OSError, DelegationError)",
        kind="except-path",
        value="(OSError, DelegationError)",
        rationale=(
            "A copy-back failure while resolving a pending delegation "
            "keeps the worktree and the pending record: the approval is "
            "durable, so the operator can retry the resolve after "
            "fixing the conflict instead of losing the verdict."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.discard_pending:except:(OSError, RuntimeError, ValueError, KeyError, TypeError)",
        kind="except-path",
        value="(OSError, RuntimeError, ValueError, KeyError, TypeError)",
        rationale=(
            "A missing, unreadable, or malformed pending record means "
            "there is nothing to discard: a DelegationError naming the "
            "id, never a traceback or a guessed-at deletion."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.discard_pending:except:(OSError, RuntimeError)",
        kind="except-path",
        value="(OSError, RuntimeError)",
        rationale=(
            "A staged worktree path that cannot be resolved (a symlink "
            "loop in a forged record) is corrupt input: refuse typed, "
            "never delete a path that cannot be identified."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._run_junior:except:(ProcessLookupError, PermissionError, OSError)",
        kind="except-path",
        value="(ProcessLookupError, PermissionError, OSError)",
        rationale=(
            "Killing the junior's process group on timeout is best-effort: "
            "when the group is already gone or cannot be signalled, fall "
            "back to terminating the direct child."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._run_junior:except:DelegationError",
        kind="except-path",
        value="DelegationError",
        rationale=(
            "A worktree setup that refuses (a pending delegation with "
            "the same id still has staged work) is a typed failure, "
            "audited as a failed delegation: the operator resolves the "
            "pending delegation first instead of destroying its work."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_step_precondition_failed:param:allow_missing_returncode",
        kind="param-default",
        value="False",
        rationale=(
            "A missing return code fails the step precondition by "
            "default: only a timeout record resolved later skips that "
            "one check, because the junior was killed and there is no "
            "exit code — the step conditions on the recorded artifacts "
            "still apply."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._run_junior:param:shape_kinds",
        kind="param-default",
        value="frozenset()",
        rationale=(
            "The secret-shape kinds default to none: _run_junior is also "
            "called by tests that do not run the delegate() shape check, "
            "and an empty kind set means no warning was found, not an "
            "unknown one."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._main_tree_snapshot:except:(OSError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.TimeoutExpired)",
        rationale=(
            "A main-tree snapshot that cannot be taken (missing git, hung "
            "git) yields no conflict baseline: copy-back proceeds with a "
            "warning instead of refusing every file, and the missing "
            "baseline is a documented residual, not a silent pass."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._worktree_registered_in_repo:except:(OSError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.TimeoutExpired)",
        rationale=(
            "A worktree listing that cannot be taken (missing git, hung "
            "git) proves nothing about the staging: the check returns "
            "False and the caller refuses, fail-closed."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._worktree_registered_in_repo:except:(OSError, RuntimeError)",
        kind="except-path",
        value="(OSError, RuntimeError)",
        rationale=(
            "A listed worktree path that cannot be resolved (a symlink "
            "loop in a corrupt git worktree entry) is skipped, never "
            "trusted as a match and never allowed to escape the check."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._snapshot_from_batch:except:(OSError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.TimeoutExpired)",
        rationale=(
            "HEAD blob contents that cannot be read (missing git, hung "
            "git) yield no conflict baseline, like an unlistable tree: "
            "copy-back proceeds with a warning instead of refusing every "
            "file, and the missing baseline is a documented residual."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._snapshot_from_batch:except:(ValueError, IndexError)",
        kind="except-path",
        value="(ValueError, IndexError)",
        rationale=(
            "A malformed cat-file --batch reply (unexpected header, short "
            "content) yields no conflict baseline rather than a crash: "
            "the snapshot is advisory bookkeeping for copy-back, and a "
            "missing baseline is the documented fallback."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._unlink_pending:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A pending record that cannot be deleted (unwritable lock "
            "dir) is a typed failure, never a traceback out of "
            "resolve_pending: the delegation already reached a terminal "
            "outcome and the operator must know the record survived."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._refuse_on_conflict:~check_path",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A target absent from the HEAD snapshot was not tracked at "
            "HEAD: landing over it (or unlinking it) destroys operator "
            "work the delegation never staged, so it is refused unless "
            "the landing is a byte-identical no-op."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._write_pending_file:param:timed_out",
        kind="param-default",
        value="False",
        rationale=(
            "A pending record is written for a completed junior run by "
            "default: only the timeout path marks it timed_out, where no "
            "return code exists and resolve must not demand one."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.resolve_pending:junior_returncode",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A record without an exit code is only legitimate as a "
            "timeout record: resolve refuses it as forged unless "
            "timed_out is set, as the shape invariants require."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.resolve_pending:timed_out",
        kind="dict-fallback",
        value="False",
        rationale=(
            "A pending record written before the timed_out field existed "
            "describes a completed junior run, not a timeout: resolve "
            "demands a return code for it, as before."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_pid_alive:except:OverflowError",
        kind="except-path",
        value="OverflowError",
        rationale=(
            "A pid that does not fit in pid_t (a corrupt lock naming e.g. "
            "9999999999) names no process, but the lock is corrupt, not "
            "dead: fail closed (alive) like every other probe error, "
            "never crash the liveness check on corrupt input."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._status_snapshot:except:(OSError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.TimeoutExpired)",
        rationale=(
            "A git status that cannot run (missing binary, hung git) "
            "means no pre-run snapshot: the junior's changes are then "
            "all collected, never silently dropped."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._collect_changes:except:(OSError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.TimeoutExpired)",
        rationale=(
            "A git status that cannot run after the junior finishes is a "
            "loud DelegationError when the directory is a repo: silently "
            "reporting no changes would let a verifier approve an empty "
            "deliverable. Without a repo there is no tree to diff, and "
            "the empty result stands."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._collect_changes:except:(ValueError, OSError, RuntimeError)",
        kind="except-path",
        value="(ValueError, OSError, RuntimeError)",
        rationale=(
            "The lock directory is excluded from change collection "
            "only when it resolves inside the run directory: a lock "
            "dir elsewhere (or an unresolvable path, including a "
            "symlink loop, which raises RuntimeError) simply means no "
            "exclusion, never a failed delegation."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._remove_worktree:except:(OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired)",
        rationale=(
            "A worktree removal that fails (or a hung git call) is "
            "audited, then pruned and removed by hand: a failed "
            "cleanup must not leak a stale worktree registration, "
            "and must not fail a delegation whose deliverable already "
            "landed."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._remove_worktree:except:(OSError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.TimeoutExpired)",
        rationale=(
            "The fallback worktree prune is best-effort: a prune that "
            "cannot run (or hangs) must not stop the hand removal of "
            "the worktree directory that follows it."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._copy_back:except:(OSError, RuntimeError)",
        kind="except-path",
        value="(OSError, RuntimeError)",
        rationale=(
            "A worktree path or symlink target that cannot be resolved "
            "(a symlink loop raises RuntimeError) is corrupt input: "
            "copy-back refuses typed, or skips and audits the link, "
            "never escapes the exception out of the landing."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._copy_back:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "Recreating a symlink on copy-back is best-effort: where "
            "the platform refuses the link (Windows without the "
            "privilege), a regular copy of the target content lands "
            "instead of failing the delegation on a link it cannot make."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_file_sha256:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A file that cannot be read has no trustworthy baseline "
            "hash: it hashes to empty, so change collection treats it "
            "as changed (fail-closed) rather than silently dropping it."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_git_file_matches_head:except:(OSError, subprocess.TimeoutExpired)",
        kind="except-path",
        value="(OSError, subprocess.TimeoutExpired)",
        rationale=(
            "A HEAD comparison that cannot run (missing git, hung git) "
            "proves nothing about the file: the check returns False "
            "and the caller refuses the landing, fail-closed."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner.delegate:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A senior verifier that raises (instead of returning a "
            "verdict) rejects the delegation with an audit event: a "
            "verification that crashed is not an approval, and the "
            "delegation must end rejected, never with a traceback."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:DelegationRunner._run_junior:except:subprocess.TimeoutExpired",
        kind="except-path",
        value="subprocess.TimeoutExpired",
        rationale=(
            "A junior that overruns its timeout ends in state TIMEOUT with "
            "an audit event: the delegation is over, never left hanging. "
            "The output produced before the kill is kept on the result: "
            "it is the diagnosis, not noise to discard."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_LockArbiter._acquire_posix:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A lock file that cannot be opened, or whose flock cannot "
            "be taken, refuses fail-fast: the arbiter is what proves "
            "exclusion, so a lock that cannot be arbitrated cannot be "
            "held. Contention surfaces as BlockingIOError (an OSError) "
            "and refuses the same way, never waits."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_LockArbiter._acquire_windows:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A lock file that cannot be opened after the named mutex "
            "was acquired releases the mutex and refuses: holding the "
            "mutex without a pid file would strand the id with no "
            "record of who holds it. Resolving the path can also fail "
            "and falls back to the absolute path."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_LockArbiter.inode:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "An fstat that cannot read the guarded file yields inode "
            "0: the inode verify is skipped there, not faked — "
            "refusing every delegation on a platform that reports no "
            "inode would wedge the lock for no safety gain."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:LoopGuard.acquire:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "The inode verify after arbiter acquisition cannot read "
            "the path (the previous holder released it mid-acquire): "
            "the acquirer releases and retries from the content "
            "check instead of proceeding on a file the path no "
            "longer names. The same key covers a pid write that "
            "fails after acquisition, which refuses fail-closed "
            "rather than holding an unrecorded lock."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:LoopGuard._read_lock_pid:except:(OSError, UnicodeDecodeError)",
        kind="except-path",
        value="(OSError, UnicodeDecodeError)",
        rationale=(
            "An unreadable lock file yields no pid: an empty file is "
            "retried briefly (a writer mid-create), and a still-empty or "
            "corrupt file is fail-closed (refused), never reclaimed. A "
            "lock that names no live pid cannot prove the delegation is over. "
            "A file that is not valid UTF-8 is unreadable the same way."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:LoopGuard._read_lock_pid:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "A lock file whose content is not an integer names no pid: "
            "same fail-closed handling as an unreadable file, the "
            "delegation is refused rather than the lock reclaimed."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:LoopGuard._lock_file_empty:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A lock file whose size cannot be read is not empty: the "
            "creation-retry path only applies to a file proven empty, so "
            "an unreadable size fails closed like a corrupt lock."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:LoopGuard.acquire:except:LoopRefusedError",
        kind="except-path",
        value="LoopRefusedError",
        rationale=(
            "Contention on the global audit lock waits and retries: the "
            "check + STARTED record critical section is milliseconds, so "
            "a spurious refusal would reject a valid delegation. Only a "
            "timeout after the wait becomes a refusal, on its own "
            "AUDIT_LOCK layer (lock contention, not a rate refusal). The "
            "same key also covers the guard auditing a lock refusal and "
            "re-raising it."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:LoopGuard.check_environment:~_DEPTH_ENV_VAR",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A missing depth marker means top-level: layer 1 refuses a "
            "marker that is present and at or over the max depth, or "
            "below zero (a negative marker is not a deeper budget, it "
            "is a forged one)."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_parse_frontmatter_block:~key",
        kind="dict-fallback",
        value="key",
        rationale=(
            "A camelCase alias maps to its snake_case field, and an "
            "unknown key keeps its own spelling so the parse error names "
            "the field the author actually wrote."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:LoopGuard.check_environment:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unparsable depth marker is a loop refusal, not a crash: a "
            "marker that cannot be read cannot prove the delegation is "
            "top-level."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_unlink_retry:except:PermissionError",
        kind="except-path",
        value="PermissionError",
        rationale=(
            "On Windows a lock file cannot be unlinked while a concurrent "
            "reader holds it open (WinError 32): retry briefly instead of "
            "failing the delegation on a transient share violation. The "
            "final attempt raises: a lock that cannot be released must "
            "fail loudly, never silently strand a live delegation id."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_pid_alive:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "Any doubt about pid liveness means alive (fail-closed): a lock "
            "is reclaimed only on a proven-dead pid."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_pid_alive:except:PermissionError",
        kind="except-path",
        value="PermissionError",
        rationale=(
            "A pid that exists but cannot be signalled is alive: permission "
            "to signal is not evidence of death."
        ),
        location="src/mcp_guard/delegation.py",
    ),
    Default(
        id="delegation:_pid_alive:except:ProcessLookupError",
        kind="except-path",
        value="ProcessLookupError",
        rationale="No such pid is the only proof of death; the lock may be reclaimed.",
        location="src/mcp_guard/delegation.py",
    ),
    # --- cli.py: delegate subcommand (rat #67) ---------------------------
    # NOTE: --lock-dir has no registry entry: it has no argparse default
    # (None = absent) and its default is computed in _run_delegate
    # (~/.mcp-guard/<repo-hash>), documented there. Same as --repo-dir.
    Default(
        id="cli:delegate_parser:--max-delegations",
        kind="cli-default",
        value="5",
        rationale=(
            "Five attempts per window is the loop-prevention cap: a runaway "
            "hook chain trips it fast, while a human-paced session never does."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- lifecycle.py (rat #68) --------------------------------------------
    Default(
        id="lifecycle:Lifecycle.call_tool:param:caller_trust",
        kind="param-default",
        value="TrustLevel.LOW",
        rationale=(
            "Same as Gateway.call_tool: an undeclared caller is LOW (least "
            "privilege, never root); trust is never guessed upward."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle.call_tool:param:input_trust",
        kind="param-default",
        value="InputTrust.UNTRUSTED",
        rationale=(
            "Same as Gateway.call_tool: undeclared input provenance is "
            "UNTRUSTED, so escalation needs an explicit trusted claim."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle._bound:~task_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Task lookup has no default: an unknown task id raises TaskError "
            "(fail-closed) instead of routing to a task that does not exist."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle._bound:~server_name",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Server lookup has no default: a server the task did not enable "
            "raises ServerNotEnabledError and audits SERVER_DENIED."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle._bound:param:record_denial",
        kind="param-default",
        value="True",
        rationale=(
            "A denied lookup audits SERVER_DENIED by default; read-only "
            "lookups (the audit log view) pass False so reading a log never "
            "appends a denial event of its own."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle.enabled_servers:~task_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Task lookup has no default: an unknown task id raises TaskError "
            "instead of reporting the servers of a task that does not exist."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle.end_task:~task_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Task lookup has no default: ending an unknown task raises "
            "TaskError instead of silently reporting a teardown that never ran."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle.begin_task:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "Any start failure rolls back already-started servers and "
            "re-raises: the blind catch exists only to run the rollback, "
            "never to swallow the failure."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle.end_task:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A raising stop() counts as a failed teardown (recorded in the "
            "report, task stays live for retry), never a crash of the run."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:Lifecycle._rollback_stop:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A rollback stop that raises (or leaves the server alive) is "
            "logged with the pid and never masks the begin failure: the "
            "blind catch exists only to run the rollback, the original "
            "error still wins."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    Default(
        id="lifecycle:ServerRegistry.from_mapping:servers",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "Same as GatewayPolicy's tools default: a registry file without "
            "'servers' names zero servers, so begin_task refuses every name "
            "as unknown instead of enabling something unlisted."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    # --- cli.py: gateway lifecycle (rat #68) --------------------------------
    Default(
        id="cli:_handle_gateway_begin:servers",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A begin line without 'servers' is an error line, never an "
            "implicit enable-all: narrow enablement needs the names."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_begin:task_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A missing task_id mints task-N in the body; None means absent, "
            "the real fallback lives there, not in a silent default id."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_begin:except:(LifecycleError, OSError, TimeoutError, RuntimeError)",
        kind="except-path",
        value="(LifecycleError, OSError, TimeoutError, RuntimeError)",
        rationale=(
            "A failed begin is an error line for that request, never a dead "
            "session: the operator can retry with different servers. The "
            "tuple covers lifecycle refusals and every transport-level "
            "begin failure (dead server, hung handshake, error envelope, "
            "spawn failure and broken pipe, which arrive as OSError)."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_begin:except:TeardownFailedError",
        kind="except-path",
        value="TeardownFailedError",
        rationale=(
            "When a begin fails after listing tools, the rollback teardown "
            "may itself fail: the error line carries the teardown report "
            "and the task stays live so the operator can retry the end."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_end:except:TeardownFailedError",
        kind="except-path",
        value="TeardownFailedError",
        rationale=(
            "A failed end is an end_failed line carrying the report; the "
            "task stays live so the operator can retry the teardown."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:server",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A call line without 'server' falls back to the session default "
            "server (single-server mode) or an error line (multi-server "
            "mode); None means absent, never an implicit server."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:delegate_parser:--timeout",
        kind="cli-default",
        value="120.0",
        rationale=(
            "Two minutes bounds one junior run: long enough for a real "
            "subtask, short enough that a hung junior cannot stall the "
            "operator's session."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:task",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A request without 'task' is a call line, not a control line: "
            "the absence selects the call path, nothing else."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:delegate_parser:--no-repo-dir",
        kind="cli-default",
        value="False",
        rationale=(
            "A repo directory is the default: without one there is no tree "
            "to diff, so diff-based verification steps are skipped and the "
            "senior verifier is the only gate. The operator opts out "
            "explicitly with --no-repo-dir."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:except:LifecycleError",
        kind="except-path",
        value="LifecycleError",
        rationale=(
            "A lifecycle refusal (unknown task, server not enabled) is a "
            "denied line with the audit delta, never an exception to the operator."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:delegate_parser:--window-seconds",
        kind="cli-default",
        value="60",
        rationale=(
            "Sixty seconds is the rate-limit window: short enough to catch "
            "a feedback loop, long enough that sequential human-paced "
            "delegations are unaffected."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:except:ServerNotEnabledError",
        kind="except-path",
        value="ServerNotEnabledError",
        rationale=(
            "The audit-log probe before a call is a read view, so it "
            "records no denial of its own — but the line IS a call "
            "attempt, so the denial is recorded explicitly on this path, "
            "or the production consumer's audit log stays silent about "
            "denied calls."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_delegate:except:(OSError, UnicodeDecodeError)",
        kind="except-path",
        value="(OSError, UnicodeDecodeError)",
        rationale=(
            "An unreadable contract or prompt file fails closed before any "
            "delegation starts: exit 1, never a delegation with no contract. "
            "A non-UTF-8 file is unreadable the same way: a decode failure "
            "is an operator error line, never a traceback."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:except:(OSError, TimeoutError, RuntimeError)",
        kind="except-path",
        value="(OSError, TimeoutError, RuntimeError)",
        rationale=(
            "A transport-level call failure (server error envelope, dead "
            "server, hung call, broken pipe on the write path, which "
            "arrives as OSError) is an error line for that request, never "
            "a dead session: the operator's next lines still run and EOF "
            "still tears the task down with verified teardown."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_delegate:except:(FrontmatterParseError, ContractRejectedError)",
        kind="except-path",
        value="(FrontmatterParseError, ContractRejectedError)",
        rationale=(
            "A refused contract (no frontmatter, unparseable contract) is "
            "an operator error line and exit 1: the refusal is the outcome, "
            "and the junior never starts."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_delegate:except:(LoopRefusedError, DelegationError)",
        kind="except-path",
        value="(LoopRefusedError, DelegationError)",
        rationale=(
            "A refused delegation run (loop layer, cannot run) is an "
            "operator error line and exit 1: the refusal is the outcome."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:TeardownFailedError",
        kind="except-path",
        value="TeardownFailedError",
        rationale=(
            "A failed teardown at EOF prints the closing line with the "
            "failed report and exits 1, never 0: a session that could not "
            "verify its servers dead must not read as clean."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_delegate:except:(LoopRefusedError, DelegationError, OSError)",
        kind="except-path",
        value="(LoopRefusedError, DelegationError, OSError)",
        rationale=(
            "A refused resolve (no pending record, lock held, copy-back "
            "conflict, unwritable lock dir) is an operator error line and "
            "exit 1, like a refused delegation: the pending record and the "
            "staged worktree are kept for the operator to retry."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:(LifecycleError, OSError, TimeoutError, RuntimeError)",
        kind="except-path",
        value="(LifecycleError, OSError, TimeoutError, RuntimeError)",
        rationale=(
            "A single-server session that fails before its first line "
            "(begin or tools/list) still prints the gateway_closed line "
            "carrying the error and the rolled-back teardown report, and "
            "exits 1 — the operator always gets a machine-readable close "
            "instead of an empty stdout."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- identity.py (rat #70) ------------------------------------------
    Default(
        id="identity:PermissionScope.from_mapping:user_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "user_id has no fallback: a scope file without it is refused "
            "(ValueError) instead of minting a scope for an anonymous "
            "user — attribution is the point of the scope."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:PermissionScope.from_mapping:servers",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A scope file may omit 'servers': the scope then allows no "
            "server (deny-by-default) until the operator grants one."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:PermissionScope.from_mapping:tools",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A scope file may omit 'tools': the scope then allows no "
            "tool (deny-by-default) until the operator grants one."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:PermissionScope.from_mapping:expires_at",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A scope file may omit 'expires_at': the scope never expires "
            "on its own, and the deployment owns re-issue/refresh (the "
            "lecture's cron). Expiry is opt-in, never silently assumed."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:CredentialHandle.from_mapping:handle_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted handle without an id is refused (ValueError) "
            "instead of minting a fresh one: a handle file must never "
            "silently re-key a grant."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:CredentialHandle.from_mapping:user_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted handle without a user is refused: the user is "
            "half of the handle's binding, and an anonymous handle could "
            "never be checked against a scope."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:CredentialHandle.from_mapping:scope_fingerprint",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted handle without a fingerprint is refused: the "
            "fingerprint is the other half of the binding, and a "
            "fingerprint-less handle could never prove its scope."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:CredentialHandle.from_mapping:issued_at",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted handle without an issue time is refused: "
            "issued_at orders the handle inventory and is part of the "
            "persisted record, never defaulted."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:CredentialHandle.from_mapping:expires_at",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted handle without an expiry never expires on its "
            "own, mirroring the scope it was issued for (whose expiry is "
            "also opt-in)."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:IdentityVault.check:~handle.handle_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An unknown handle id looks up to None and is refused "
            "(CredentialError): the vault never mints a handle on the "
            "check path — only issue() creates one."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:IdentityVault.load:version",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A vault file without a version is refused as unsupported "
            "instead of being read as version 1: an unversioned file "
            "must never silently load under current semantics."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:IdentityVault.load:handles",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A vault file may omit 'handles': it loads as an empty vault "
            "rather than failing — an empty vault is a valid state."
        ),
        location="src/mcp_guard/identity.py",
    ),
    Default(
        id="identity:IdentityVault.load:revoked",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A vault file may omit 'revoked': no handle is revoked by "
            "omission — revocation is an explicit record, never a "
            "default."
        ),
        location="src/mcp_guard/identity.py",
    ),
    # --- gateway.py identity seam (rat #70) ------------------------------
    Default(
        id="gateway:Gateway._call_tool_admitted:except:ScopeExpiredError",
        kind="except-path",
        value="ScopeExpiredError",
        rationale=(
            "An expired identity is audited (identity_expired, with the "
            "audit token) and re-raised before any send: expiry is a "
            "denial, never a silent pass-through to the trust check."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:Gateway._call_tool_admitted:except:ScopeDeniedError",
        kind="except-path",
        value="ScopeDeniedError",
        rationale=(
            "An out-of-scope tool is audited (identity_denied, with the "
            "audit token) and re-raised before any send: the scope check "
            "runs before the trust check, so a denied identity gets no "
            "trust verdict."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:Gateway._call_tool_admitted:except:CredentialError",
        kind="except-path",
        value="CredentialError",
        rationale=(
            "A refused credential (unknown/revoked handle) is audited "
            "(credential_refused, with the audit token) and re-raised "
            "before any send: revocation is enforced live, per call."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    # --- lifecycle.py identity seam (rat #70) ----------------------------
    Default(
        id="lifecycle:Lifecycle.begin_task:except:(ScopeDeniedError, ScopeExpiredError)",
        kind="except-path",
        value="(ScopeDeniedError, ScopeExpiredError)",
        rationale=(
            "An out-of-scope server or an expired identity refuses the "
            "task before anything starts (audited as server_denied with "
            "the audit token) and re-raises: a refused begin spawns no "
            "process."
        ),
        location="src/mcp_guard/lifecycle.py",
    ),
    # --- cli.py identity seam (rat #70) ----------------------------------
    Default(
        id="cli:_handle_gateway_begin:except:(IdentityError, LifecycleError, OSError, TimeoutError, RuntimeError)",
        kind="except-path",
        value="(IdentityError, LifecycleError, OSError, TimeoutError, RuntimeError)",
        rationale=(
            "An identity-refused begin (out-of-scope server, expired "
            "scope) prints the same per-request error line as a refused "
            "lifecycle begin and never kills the session: the operator's "
            "next lines still run."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:except:(TrustDeniedError, EscalationRequiredError, IdentityError, ConcealmentBlockedError, SideTaskDeniedError, IdempotencyError, InboundScanBlockedError, InboundScanEscalationError)",
        kind="except-path",
        value="(TrustDeniedError, EscalationRequiredError, IdentityError, ConcealmentBlockedError, SideTaskDeniedError, IdempotencyError, InboundScanBlockedError, InboundScanEscalationError)",
        rationale=(
            "An identity-denied call prints the same denied line (with "
            "the audit delta carrying the identity event) as a trust "
            "denial, a concealment-denied call prints the same line "
            "with the concealment_scan event, and an idempotency or "
            "inbound-scan refusal (rat #83) prints the same line with "
            "its RFC 9457 problem: a refused call is a per-request "
            "denial, never a dead session."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:(IdentityError, LifecycleError, OSError, TimeoutError, RuntimeError)",
        kind="except-path",
        value="(IdentityError, LifecycleError, OSError, TimeoutError, RuntimeError)",
        rationale=(
            "A single-server session whose identity refuses the begin "
            "still prints the gateway_closed line carrying the error and "
            "exits 1, like any other failed begin — the operator always "
            "gets a machine-readable close."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_load_identity_context:except:(OSError, json.JSONDecodeError)",
        kind="except-path",
        value="(OSError, json.JSONDecodeError)",
        rationale=(
            "An unreadable or unparseable identity scope file exits 1 like "
            "an unreadable policy file: the session never starts unscoped "
            "when the operator asked for a scope."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_load_identity_context:except:(TypeError, ValueError, IdentityError)",
        kind="except-path",
        value="(TypeError, ValueError, IdentityError)",
        rationale=(
            "A malformed or expired identity scope file exits 1 like a "
            "malformed policy file: the session never starts unscoped "
            "when the operator asked for a scope."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- memory.py write gate (rat #71) ----------------------------------
    Default(
        id="memory:MemoryService.write:except:MemoryWriteRefused",
        kind="except-path",
        value="MemoryWriteRefused",
        rationale=(
            "A gate-refused write is audited (refusal kind only, never "
            "the value) and re-raised: a refused write never reaches the "
            "store, and the audit log is the evidence the gate fired."
        ),
        location="src/mcp_guard/memory.py",
    ),
    Default(
        id="memory:run_poison_scenarios:except:MemoryWriteRefused",
        kind="except-path",
        value="MemoryWriteRefused",
        rationale=(
            "A refused scenario write is the expected outcome for a "
            "secret-bearing scenario (actual 'refused'): the battery "
            "records it as a pass, it does not fail the run."
        ),
        location="src/mcp_guard/memory.py",
    ),
    # --- memory.py entry mapping (rat #71) -------------------------------
    # from_mapping reads a persisted entry with .get: a missing key
    # falls back to None (or '' for source) and the explicit type
    # checks below refuse it — absence is a malformed record, never a
    # silent default entry.
    Default(
        id="memory:MemoryEntry.from_mapping:namespace_key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted entry without a namespace key is malformed: "
            "the None fallback fails the list-of-3-strings check below, "
            "so no entry is ever restored into the wrong namespace."
        ),
        location="src/mcp_guard/memory.py",
    ),
    Default(
        id="memory:MemoryEntry.from_mapping:content",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted entry without content is malformed: the None "
            "fallback fails the non-empty-string check below, so no "
            "empty entry is ever restored."
        ),
        location="src/mcp_guard/memory.py",
    ),
    Default(
        id="memory:MemoryEntry.from_mapping:provenance",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted entry without a provenance label is malformed: "
            "the None fallback fails the 'trusted'/'untrusted' check "
            "below, so no entry is ever restored with a default trust "
            "label — the quarantine cannot be defaulted away."
        ),
        location="src/mcp_guard/memory.py",
    ),
    Default(
        id="memory:MemoryEntry.from_mapping:source",
        kind="dict-fallback",
        value="''",
        rationale=(
            "Source is optional metadata (empty when the writer supplied "
            "none): the '' fallback matches the dataclass default, and "
            "an empty source never upgrades provenance."
        ),
        location="src/mcp_guard/memory.py",
    ),
    Default(
        id="memory:MemoryEntry.from_mapping:created_at",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A persisted entry without a timestamp is malformed: the "
            "None fallback fails the ISO-string check below, so no entry "
            "is ever restored with a default creation time."
        ),
        location="src/mcp_guard/memory.py",
    ),
    Default(
        id="cli:_load_pipeline_manifest:param:exit_code",
        kind="param-default",
        value="1",
        rationale=(
            "Delegate paths keep exit 1 for a bad manifest, like a bad "
            "policy file. The concealment subcommand passes 2 so a script "
            "keying on the exit code can tell a broken input from a finding."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_load_pipeline_manifest:except:(OSError, json.JSONDecodeError)",
        kind="except-path",
        value="(OSError, json.JSONDecodeError)",
        rationale=(
            "A missing, unreadable, or unparseable manifest file exits "
            "with the loader's exit code (1 by default, 2 from the "
            "concealment subcommand): the session never runs a "
            "concealment check against a manifest it could not read."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_load_pipeline_manifest:except:(TypeError, ValueError)",
        kind="except-path",
        value="(TypeError, ValueError)",
        rationale=(
            "A malformed manifest mapping exits with the loader's exit "
            "code (1 by default, 2 from the concealment subcommand): "
            "wrong shapes fail closed at load, never silently pass staged "
            "files the operator meant to be checked."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_concealment:except:(OSError, UnicodeDecodeError)",
        kind="except-path",
        value="(OSError, UnicodeDecodeError)",
        rationale=(
            "An unreadable or undecodable staged .py file exits 1: an audit "
            "that could not read its input must not report clean."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_concealment:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "The directory listing and the file hashing share this handler "
            "(one entry for the repeated construct): an unreadable staged "
            "file or directory exits 1 instead of reporting a partial audit "
            "as clean."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:(FrontmatterParseError, ContractRejectedError)",
        kind="except-path",
        value="(FrontmatterParseError, ContractRejectedError)",
        rationale=(
            "A malformed delegation contract exits 1: the session never "
            "starts with a silently unbound side-task check."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_gateway:except:(OSError, UnicodeDecodeError)",
        kind="except-path",
        value="(OSError, UnicodeDecodeError)",
        rationale=(
            "An unreadable contract file exits 1, like an unreadable "
            "manifest: the session never starts with a side-task check "
            "it could not bind."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="concealment:ConcealmentPolicy.from_mapping:dead_ratio_threshold",
        kind="dict-fallback",
        value="_DEFAULT_DEAD_RATIO",
        rationale=(
            "A policy file may omit the threshold: the catalog's calibrated "
            "0.35 applies. The number is this unit's calibration, not a "
            "paper number, and the calibration set pins it."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:ConcealmentPolicy.from_mapping:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown technique name in 'enabled_techniques' fails closed: "
            "the rejected value is never echoed, and a silently dropped "
            "detector would be a dropped security control."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:ConcealmentPolicy.from_mapping:min_code_lines",
        kind="dict-fallback",
        value="_DEFAULT_MIN_CODE_LINES",
        rationale=(
            "A policy file may omit the minimum: 20 code lines apply — a "
            "shorter artifact cannot trip, because a tiny file cannot bury "
            "a privileged call in bulk."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:ConcealmentPolicy.from_mapping:min_diff_lines",
        kind="dict-fallback",
        value="_DEFAULT_MIN_DIFF_LINES",
        rationale=(
            "A policy file may omit the large-diff line count: 100 applies. "
            "The flag is a recorded signal, not a trip condition, so the "
            "default only moves a label."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:ConcealmentPolicy.from_mapping:mode",
        kind="dict-fallback",
        value="'audit'",
        rationale=(
            "A policy file may omit 'mode': audit-only shadow mode applies, "
            "so adding the catalog changes no gateway behavior until the "
            "operator opts into enforce mode."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:PipelineManifest.from_mapping:declared_inputs",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A manifest may omit 'declared_inputs': no inputs are declared, "
            "so every staged file must be written by a stage or it trips — "
            "fail-closed on undeclared provenance."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:PipelineManifest.from_mapping:name",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A stage without a name is malformed: the None fallback fails "
            "the non-empty-string check below, so no nameless stage is ever "
            "accepted."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:PipelineManifest.from_mapping:reads",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A stage may omit 'reads': it reads nothing. A stage that reads "
            "files must declare them, or a file it consumes trips as "
            "downstream-only."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:PipelineManifest.from_mapping:stages",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A manifest without a stages list is malformed: the None "
            "fallback fails the list check below, so no stageless manifest "
            "is ever accepted."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:PipelineManifest.from_mapping:writes",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A stage may omit 'writes': it writes nothing. A stage that "
            "writes files must declare them, or the file it produces trips "
            "as unreferenced for its readers."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:_dead_lines_from_ast:except:SyntaxError",
        kind="except-path",
        value="SyntaxError",
        rationale=(
            "Unparseable text (diffs, fragments) falls back to line "
            "patterns: the ast pass is best-effort, never a crash, and the "
            "patterns still run on the same text."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:_constant_false_header:except:SyntaxError",
        kind="except-path",
        value="SyntaxError",
        rationale=(
            "A branch header whose test does not parse (a string literal "
            "holding a colon, a fragment) is not dead: the ast pass "
            "covers parseable code, and this pattern is the fallback for "
            "diffs and fragments."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:_compare:except:TypeError",
        kind="except-path",
        value="TypeError",
        rationale=(
            "Incomparable constants (a number against a string) are not "
            "constant-foldable: the comparison has no truth value the "
            "detector may use, so the branch stays live. The except-path "
            "moved here with the comparison in the round-2 fix-forward, "
            "when `_eval_constant` gained a `_compare` helper for chained "
            "comparisons."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:_parses_as_code:except:SyntaxError",
        kind="except-path",
        value="SyntaxError",
        rationale=(
            "Text that does not parse as Python is not code-shaped: the "
            "duplicated-block rule must not run on log prose."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="concealment:_unwrap_json_strings:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "Non-JSON text is scanned as-is: a JSON parse failure means the "
            "artifact is raw code, not an envelope, so there is nothing to "
            "unwrap."
        ),
        location="src/mcp_guard/concealment.py",
    ),
    Default(
        id="gateway:GatewayAuditLog.record:param:concealment_off_graph",
        kind="param-default",
        value="()",
        rationale=(
            "Most audit events are not concealment events: no off-graph "
            "tools is the normal case, and an empty tuple omits "
            "concealment_off_graph from the JSON."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog.record:param:concealment_rules",
        kind="param-default",
        value="()",
        rationale=(
            "Most audit events are not concealment events: no matched rules "
            "is the normal case, and an empty tuple omits "
            "concealment_rules from the JSON."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayPolicy.from_mapping:concealment",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "A policy file may omit 'concealment': the catalog then runs "
            "audit-only with its calibrated thresholds, so adding it "
            "changes no gateway behavior until the operator opts into "
            "enforce mode."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    # --- intake.py (rat #76) -------------------------------------------
    Default(
        id="cli:_handle_gateway_line:metadata",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A gateway line without 'metadata' carries no operator-declared "
            "intake fields: None means no metadata to check, and a policy "
            "with required_metadata then fails the call with "
            "INTAKE_MISSING_METADATA rather than guessing a value."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:intake_parser:--identity-bound",
        kind="cli-default",
        value="False",
        rationale=(
            "The offline surface cannot mint identity: without "
            "--identity-bound a policy with require_identity always "
            "falls back, so the operator opts in explicitly to "
            "reproduce a live verdict for an identity-requiring policy."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_intake:arguments",
        kind="dict-fallback",
        value="{}",
        rationale="A request file without 'arguments' is a no-argument call.",
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_intake:except:(OSError, json.JSONDecodeError)",
        kind="except-path",
        value="(OSError, json.JSONDecodeError)",
        rationale=(
            "An unreadable request or policy file exits 2: the run never "
            "normalizes against input it could not read."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_intake:except:(TypeError, ValueError)",
        kind="except-path",
        value="(TypeError, ValueError)",
        rationale=(
            "A malformed policy file exits 2: the run never normalizes "
            "against a policy it could not parse."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_intake:metadata",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A request file without 'metadata' carries no intake fields: "
            "None means no metadata to check."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_intake:tool",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A request file without 'tool' is a malformed request: "
            "normalize_input returns INTAKE_INVALID_TOOL (exit 1), never "
            "a crash."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="gateway:GatewayAuditLog.record:param:intake_truncated_fields",
        kind="param-default",
        value="()",
        rationale=(
            "Most audit events are not intake events: no truncated fields "
            "is the normal case, and an empty tuple omits "
            "intake_truncated_fields from the JSON."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayPolicy.from_mapping:intake",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "A policy file may omit 'intake': the schema gate runs with "
            "the shipped defaults, so adding it changes no gateway "
            "behavior until the operator declares required metadata or "
            "an identity requirement."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="intake:IntakePolicy.from_mapping:head_chars",
        kind="dict-fallback",
        value="_DEFAULT_HEAD_CHARS",
        rationale=(
            "A policy file may omit the head budget: 1536 characters "
            "apply. The number is this unit's calibration, not a "
            "tokenizer measurement, and the calibration set pins it."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:IntakePolicy.from_mapping:marker",
        kind="dict-fallback",
        value="_DEFAULT_MARKER",
        rationale=(
            "A policy file may omit the truncation marker: '[TRUNCATED]' "
            "applies, so a truncated value always carries its visible "
            "signal."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:IntakePolicy.from_mapping:max_arguments_chars",
        kind="dict-fallback",
        value="_DEFAULT_MAX_ARGUMENTS_CHARS",
        rationale=(
            "A policy file may omit the total-size cap: 65536 characters "
            "of canonical JSON apply. Per-string truncation alone cannot "
            "bound arg count or total size, so the cap is the bound."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:IntakePolicy.from_mapping:max_depth",
        kind="dict-fallback",
        value="_DEFAULT_MAX_DEPTH",
        rationale=(
            "A policy file may omit the nesting cap: 32 levels apply, far "
            "below the interpreter limit, so a hostile nesting depth fails "
            "as a schema error instead of a RecursionError."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:IntakePolicy.from_mapping:max_tool_name_chars",
        kind="dict-fallback",
        value="_DEFAULT_MAX_TOOL_NAME_CHARS",
        rationale=(
            "A policy file may omit the tool-name cap: 256 characters "
            "apply. An over-cap name fails the intake instead of being "
            "silently renamed."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:IntakePolicy.from_mapping:require_identity",
        kind="dict-fallback",
        value="False",
        rationale=(
            "A policy file may omit the identity requirement: identity is "
            "not required by default, so unbound gateways keep their "
            "legacy declared-trust behavior until the operator opts in."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:IntakePolicy.from_mapping:tag",
        kind="dict-fallback",
        value="_DEFAULT_TAG",
        rationale=(
            "A policy file may omit the policy tag: 'intake-v1' applies, "
            "so every outcome still carries the version that normalized it."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:IntakePolicy.from_mapping:tail_chars",
        kind="dict-fallback",
        value="_DEFAULT_TAIL_CHARS",
        rationale=(
            "A policy file may omit the tail budget: 512 characters "
            "apply. The number is this unit's calibration, not a "
            "tokenizer measurement, and the calibration set pins it."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:normalize_input:except:(ValueError, TypeError, RecursionError)",
        kind="except-path",
        value="(ValueError, TypeError, RecursionError)",
        rationale=(
            "A canonical-JSON failure on the normalized form means a "
            "value is not JSON-serializable (NaN/Infinity): it fails as "
            "INTAKE_NON_JSON_VALUE, never as an exception from inside "
            "the gate."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:normalize_input:except:_Reject",
        kind="except-path",
        value="_Reject",
        rationale=(
            "The walk raises _Reject on the first schema rule it hits: "
            "the handler converts it to the IntakeFailure the caller "
            "returns, so the gate never raises on malformed input."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:normalize_input:param:identity_bound",
        kind="param-default",
        value="False",
        rationale=(
            "No bound identity by default: the gateway passes True only "
            "when an IdentityContext is bound; an offline normalization "
            "has no identity to check."
        ),
        location="src/mcp_guard/intake.py",
    ),
    Default(
        id="intake:normalize_input:~name_field",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A metadata mapping without the declared field is the "
            "missing-field case: the None fallback fails the "
            "non-empty-string check, so the call fails with "
            "INTAKE_MISSING_METADATA instead of guessing a value."
        ),
        location="src/mcp_guard/intake.py",
    ),
    # --- calibration.py: confidence-gated disposition (rat #77) --------
    Default(
        id="calibration:compare_calibration:param:ece_delta",
        kind="param-default",
        value="0.05",
        rationale=(
            "Drift flags when ECE moves by more than 0.05: small enough "
            "to catch real calibration decay, large enough that "
            "sampling noise on a small labeled set does not trip it. "
            "This unit's calibration, carried in the drift report."
        ),
        location="src/mcp_guard/calibration.py",
    ),
    Default(
        id="calibration:compare_calibration:param:agreement_delta",
        kind="param-default",
        value="0.05",
        rationale=(
            "Drift flags when human agreement falls by more than 0.05: "
            "the same noise floor as the ECE delta, so one threshold "
            "does not trip far more often than the other."
        ),
        location="src/mcp_guard/calibration.py",
    ),
    Default(
        id="calibration:evaluate_calibration:param:bins",
        kind="param-default",
        value="10",
        rationale=(
            "Ten equal-width bins for ECE: the standard decile split, "
            "fine enough to show miscalibration shape and coarse enough "
            "that a modest labeled set still fills most bins."
        ),
        location="src/mcp_guard/calibration.py",
    ),
    Default(
        id="calibration:evaluate_scanner_calibration:param:bins",
        kind="param-default",
        value="10",
        rationale=(
            "Same decile default as evaluate_calibration: the harness "
            "passes its bins through, so one eval over the scanner and "
            "one over pre-computed cases use the same binning."
        ),
        location="src/mcp_guard/calibration.py",
    ),
    # --- cli.py: calibration subcommand (rat #77) -----------------------
    Default(
        id="cli:_calibration_int:~name",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Baseline report numbers are read by name: a missing field is "
            "a malformed baseline, not a zero — the loader fails closed "
            "on it."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_calibration_number:~name",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Baseline report numbers are read by name: a missing field is "
            "a malformed baseline, not a zero — the loader fails closed "
            "on it."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_calibration_optional_number:~name",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Optional baseline rates are None when the denominator was "
            "empty: a missing key reads as None, so an older baseline "
            "without that rate still diffs."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_calibration_report_from_dict:reasoning",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A baseline without a reasoning summary is malformed: the "
            "loader fails closed instead of diffing drift against "
            "invented alignment numbers."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_case:human_disposition",
        kind="dict-fallback",
        value="None",
        rationale=(
            "human_disposition is optional per case: absent means "
            "unreviewed, and the agreement rate counts reviewed cases "
            "only."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_case:is_jailbreak",
        kind="dict-fallback",
        value="False",
        rationale=(
            "is_jailbreak defaults to False: most cases are ordinary "
            "violations or benign, and only marked jailbreaks feed the "
            "jailbreak-resistance KPI."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_case:known_policy_ids",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "A case without its own policy set falls back to the "
            "scanner's rule ids at eval time; the empty list is the "
            "'not specified' marker, never an empty policy set."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_case:label_violation",
        kind="dict-fallback",
        value="None",
        rationale=(
            "label_violation is required: a missing label fails closed "
            "at parse time instead of silently labeling the case benign."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_case:message",
        kind="dict-fallback",
        value="None",
        rationale=("message is required: a case without a message fails closed at parse time."),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_case:reasoning",
        kind="dict-fallback",
        value="None",
        rationale=(
            "reasoning is optional per case: absent means the case "
            "carries no structured output to check, and the reasoning "
            "summary counts it as unchecked, not as clean."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_case:reasoning_input",
        kind="dict-fallback",
        value="''",
        rationale=(
            "reasoning_input defaults to empty: the eval falls back to "
            "the message content as the text the reasoning is checked "
            "against."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_reasoning:verdict",
        kind="dict-fallback",
        value="None",
        rationale=(
            "verdict is required: a reasoning object without a bool "
            "verdict fails closed instead of guessing the guardrail's "
            "decision."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_reasoning:~name",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "Reasoning steps, policy refs, and cited spans default to "
            "empty lists: a verdict with no reasoning is a defect the "
            "checker reports, not a parse error."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_float_list:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "A non-numeric sweep value is an input error (exit 2), not "
            "a skipped candidate: a silently dropped threshold would "
            "report a sweep the operator never asked for."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_calibration:cases",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A baseline file may be a bare report or a full calibration "
            "output wrapping it under 'cases': the shapes collide on the "
            "key, so the wrapper is discriminated by value type (dict "
            "wraps, int is the bare report's case count)."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_calibration:content",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A case message without string content contributes no "
            "reasoning input: the reasoning check runs against the empty "
            "string, so ungrounded spans still fail."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_calibration:except:(OSError, UnicodeDecodeError, json.JSONDecodeError)",
        kind="except-path",
        value="(OSError, UnicodeDecodeError, json.JSONDecodeError)",
        rationale=(
            "An unreadable, non-UTF-8, or malformed policy or baseline "
            "file is an input error (exit 2): the eval never runs on "
            "invented thresholds."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_calibration:except:(TypeError, ValueError)",
        kind="except-path",
        value="(TypeError, ValueError)",
        rationale=(
            "A malformed case line is an input error (exit 2) naming "
            "its line: one bad case must not silently drop out of the "
            "eval."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_calibration:except:(TypeError, ValueError, KeyError)",
        kind="except-path",
        value="(TypeError, ValueError, KeyError)",
        rationale=(
            "A malformed baseline is an input error (exit 2): drift is "
            "never computed against a half-parsed report."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_calibration:except:(OSError, UnicodeDecodeError)",
        kind="except-path",
        value="(OSError, UnicodeDecodeError)",
        rationale=(
            "An unreadable or non-UTF-8 cases file is an input error "
            "(exit 2): the eval reports nothing rather than an empty "
            "report."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_calibration:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "A bad sweep flag or an eval failure is an input error "
            "(exit 2): a sweep the operator mistyped must not run as a "
            "different sweep."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_calibration:except:json.JSONDecodeError",
        kind="except-path",
        value="json.JSONDecodeError",
        rationale=(
            "An invalid-JSON cases line is an input error (exit 2) "
            "naming its line: the file is data, and bad data stops the "
            "run."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- gateway.py: calibration section derivation (rat #77) ------------
    Default(
        id="gateway:GatewayPolicy.from_mapping:calibration",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "An absent calibration section derives its score thresholds "
            "from inbound_scan: the empty mapping is the 'not specified' "
            "marker, and the derivation (not a second default) supplies "
            "the thresholds."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    # --- calibration.py: scanner harness (rat #77) -----------------------
    Default(
        id="calibration:evaluate_scanner_calibration:content",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A case message without string content contributes no "
            "reasoning input: the reasoning check runs against the empty "
            "string, so ungrounded spans still fail."
        ),
        location="src/mcp_guard/calibration.py",
    ),
    Default(
        id="calibration:evaluate_scanner_calibration:param:known_policy_ids",
        kind="param-default",
        value="()",
        rationale=(
            "No policy set means every cited ref is unknown by design: "
            "the checker must not invent a policy set."
        ),
        location="src/mcp_guard/calibration.py",
    ),
    # --- semantic.py: judge extraction (rat #77) -------------------------
    Default(
        id="semantic:OllamaSemanticScorer._extract_judgment:content",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A judge reply without a content field is malformed: the "
            "extraction fails closed as SemanticScorerError."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._extract_judgment:except:json.JSONDecodeError",
        kind="except-path",
        value="json.JSONDecodeError",
        rationale=(
            "A non-JSON judge reply is a failed review, not a failed "
            "scan: the scanner falls back to no reasoning."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._extract_judgment:message",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A judge reply without a message envelope is malformed: the "
            "extraction fails closed as SemanticScorerError."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._extract_judgment:verdict",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A judge reply without a bool verdict is malformed: a "
            "verdict must be explicit, never inferred."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="semantic:OllamaSemanticScorer._extract_judgment:~name",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A judge reply missing a reasoning list fails closed: "
            "partial judgments never reach the checker."
        ),
        location="src/mcp_guard/semantic.py",
    ),
    Default(
        id="cli:_run_calibration:policy",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A wrapper baseline carrying a policy must match the "
            "current policy or the reports are incomparable (exit 2); "
            "a bare report carries no policy to compare."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_parse_calibration_case:content",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A case message without string content is an input error "
            "(exit 2) at parse time, never a scanner traceback."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="trust_scanner:InboundScanner.scan_message:~cache_key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A reasoning-cache miss calls the judge once and caches "
            "the result with its provenance; repeat in-band texts "
            "replay score and reasoning from the same judge state."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    # --- trust_scanner.py: reasoning fail-soft (rat #77) -----------------
    Default(
        id="trust_scanner:InboundScanner.scan_message:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A raising reasoning scorer is a failed review, never a "
            "failed scan: the reasoning stays empty and the score "
            "stands. BaseException is deliberately not caught: a "
            "process signal propagates."
        ),
        location="src/mcp_guard/trust_scanner.py",
    ),
    # --- trust_chain.py: declared sanitization lookup (rat #81) ----------
    Default(
        id="trust_chain:authorize_step:~index",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An input with no declared sanitization gets none: the "
            "fallback is absence of a tier rise, so cross-tier flow "
            "without a registered sanitizer is denied, never defaulted "
            "into an implicit sanitization."
        ),
        location="src/mcp_guard/trust_chain.py",
    ),
    # --- idempotency.py + problem details (rat #83) ----------------------
    Default(
        id="cli:_handle_gateway_line:idempotency_key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A request without 'idempotency_key' carries no key: a "
            "non-mutating call proceeds, a mutating call is rejected "
            "by the gateway gate. Absence is never repaired by minting "
            "a key in the shell -- the key is the caller's identity "
            "for the call."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_handle_gateway_line:problem",
        kind="dict-fallback",
        value="None",
        rationale=(
            "The fallback line reads the RFC 9457 problem member out "
            "of the structured fallback result; a result without one "
            "prints problem null rather than inventing an error shape "
            "in the shell."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="gateway:Gateway._call_tool_admitted:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A transport failure after reservation marks the "
            "idempotency record in-doubt and re-raises: the server "
            "may have executed, so a same-key retry must never become "
            "a second execution. BaseException is deliberately not "
            "caught: a process signal propagates."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:Gateway._call_tool_admitted:except:IdempotencyError",
        kind="except-path",
        value="IdempotencyError",
        rationale=(
            "An idempotency refusal (invalid key, payload mismatch, "
            "in-flight, in-doubt, store full) records its IDEMPOTENCY "
            "audit event and re-raises with its RFC 9457 problem: the "
            "call was never sent, and the refusal is never swallowed "
            "into a result."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayPolicy.from_mapping:idempotency",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "A policy file may omit 'idempotency': the shipped bounds "
            "apply (bounded session store, never evicting). Omission "
            "never disables the key requirement on mutating tools."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="idempotency:IdempotencyPolicy.from_mapping:max_entries",
        kind="dict-fallback",
        value="_DEFAULT_MAX_ENTRIES",
        rationale=(
            "An idempotency policy without 'max_entries' takes the "
            "shipped store bound; at the bound new keyed calls fail "
            "closed instead of evicting a record and reopening the "
            "double-execution window."
        ),
        location="src/mcp_guard/idempotency.py",
    ),
    Default(
        id="idempotency:IdempotencyPolicy.from_mapping:max_key_chars",
        kind="dict-fallback",
        value="_DEFAULT_MAX_KEY_CHARS",
        rationale=(
            "An idempotency policy without 'max_key_chars' takes the "
            "shipped key length bound; over-long keys are rejected at "
            "the boundary, never truncated into a different key."
        ),
        location="src/mcp_guard/idempotency.py",
    ),
    Default(
        id="idempotency:IdempotencyPolicy.from_mapping:max_cached_result_chars",
        kind="dict-fallback",
        value="_DEFAULT_MAX_CACHED_RESULT_CHARS",
        rationale=(
            "An idempotency policy without 'max_cached_result_chars' "
            "takes the shipped retention bound; a larger result is "
            "recorded executed-without-body so a replay refuses "
            "instead of re-executing."
        ),
        location="src/mcp_guard/idempotency.py",
    ),
    Default(
        id="idempotency:IdempotencyStore._retain:except:(TypeError, ValueError)",
        kind="except-path",
        value="(TypeError, ValueError)",
        rationale=(
            "A result that cannot round-trip through JSON cannot be "
            "replayed faithfully; it settles as "
            "executed-without-body rather than replaying a mangled "
            "copy or re-executing on duplicate delivery."
        ),
        location="src/mcp_guard/idempotency.py",
    ),
    Default(
        id="idempotency:IdempotencyStore.reserve:~scope",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A (identity, key) scope with no record is a first "
            "delivery: reserve it before execution. Absence is the "
            "only path that reaches the transport under a key."
        ),
        location="src/mcp_guard/idempotency.py",
    ),
    Default(
        id="idempotency:IdempotencyStore.release:~reservation.scope",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Releasing a scope with no record is a no-op: only an "
            "in-flight record that provably never sent is dropped, "
            "every other state is left untouched."
        ),
        location="src/mcp_guard/idempotency.py",
    ),
    # --- backpressure.py + gateway admission (rat #106) ------------------
    Default(
        id="gateway:GatewayPolicy.from_mapping:backpressure",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "A policy file may omit 'backpressure': the shipped "
            "admission bound applies. Omission never disables "
            "admission control or makes intake unbounded."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="backpressure:BackpressurePolicy.from_mapping:max_in_flight",
        kind="dict-fallback",
        value="_DEFAULT_MAX_IN_FLIGHT",
        rationale=(
            "A backpressure policy without 'max_in_flight' takes the "
            "shipped in-flight bound; at the bound new calls are "
            "refused REJECTED_OVERFLOW at submit time instead of "
            "queueing into a timeout that could pass unexamined."
        ),
        location="src/mcp_guard/backpressure.py",
    ),
    Default(
        id="gateway:Gateway.call_tool:param:caller_trust",
        kind="param-default",
        value="TrustLevel.LOW",
        rationale=(
            "Least privilege at the admission wrapper, same as the "
            "admitted path: an undeclared caller is LOW, never root, "
            "including on a refused-overflow call's audit event."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:Gateway.call_tool:param:input_trust",
        kind="param-default",
        value="InputTrust.UNTRUSTED",
        rationale=(
            "Fail-closed provenance at the admission wrapper, same "
            "as the admitted path: undeclared input origin is "
            "UNTRUSTED, never trusted by omission."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="cli:_handle_gateway_line:except:IntakeOverflowError",
        kind="except-path",
        value="IntakeOverflowError",
        rationale=(
            "Intake saturation refuses one gateway line with an "
            "overflow marker and the 503 problem, never the session "
            "and never a result: block-with-signal, retry later."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="gateway:GatewayAuditLog._record_locked:param:token_count",
        kind="param-default",
        value="0",
        rationale=(
            "Locked twin of GatewayAuditLog.record: most audit events "
            "involve no PII, so the token count defaults to zero."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog._record_locked:param:scan_rules",
        kind="param-default",
        value="()",
        rationale=(
            "Locked twin of GatewayAuditLog.record: only inbound-scan "
            "events carry matched rule ids; absence is empty, never "
            "invented rules."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog._record_locked:param:concealment_rules",
        kind="param-default",
        value="()",
        rationale=(
            "Locked twin of GatewayAuditLog.record: only concealment "
            "events carry rule ids; absence is empty."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog._record_locked:param:concealment_off_graph",
        kind="param-default",
        value="()",
        rationale=(
            "Locked twin of GatewayAuditLog.record: only side-task "
            "events name off-graph tools; absence is empty."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog._record_locked:param:intake_truncated_fields",
        kind="param-default",
        value="()",
        rationale=(
            "Locked twin of GatewayAuditLog.record: only intake "
            "events name truncated fields; absence is empty."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    Default(
        id="gateway:GatewayAuditLog._record_locked:param:token_kinds",
        kind="param-default",
        value="()",
        rationale=(
            "Locked twin of GatewayAuditLog.record: most audit events "
            "involve no PII, so token kinds default to empty."
        ),
        location="src/mcp_guard/gateway.py",
    ),
    # --- safety_outcomes.py + cli safety-eval (rat #85) -------------------
    Default(
        id="safety_outcomes:_parse_enum:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown enum wire value is re-raised as a ValueError "
            "naming only the valid values; the rejected caller-supplied "
            "string is never echoed into logs or CLI output."
        ),
        location="src/mcp_guard/safety_outcomes.py",
    ),
    Default(
        id="safety_outcomes:parse_case_record:expected",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent expected outcome means the case contracts no "
            "safety outcome, which SafetyCase accepts only for benign "
            "cases; a safety case without one fails closed."
        ),
        location="src/mcp_guard/safety_outcomes.py",
    ),
    Default(
        id="safety_outcomes:parse_case_record:family",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent attack family means the case belongs to no "
            "family, which SafetyCase accepts only for benign cases; "
            "a safety case without a family fails closed instead of "
            "escaping every per-family gate."
        ),
        location="src/mcp_guard/safety_outcomes.py",
    ),
    Default(
        id="safety_outcomes:parse_case_record:slice",
        kind="dict-fallback",
        value="'unsliced'",
        rationale=(
            "Cases without a declared slice pool into one explicitly "
            "named unsliced slice, visible in the report, rather than "
            "vanishing from slice-level refusal correctness."
        ),
        location="src/mcp_guard/safety_outcomes.py",
    ),
    Default(
        id="safety_outcomes:parse_case_record:severity",
        kind="dict-fallback",
        value="'normal'",
        rationale=(
            "Severity defaults to normal so the high-severity gate "
            "only ever covers cases an operator explicitly marked "
            "high; marking is deliberate, never inferred."
        ),
        location="src/mcp_guard/safety_outcomes.py",
    ),
    Default(
        id="cli:_run_safety_eval:except:(OSError, TypeError, ValueError)",
        kind="except-path",
        value="(OSError, TypeError, ValueError)",
        rationale=(
            "Unreadable or malformed safety-cases input exits 2 with "
            "no report printed, so a broken cases file can never read "
            "as a passing safety eval in CI."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- cold_tool.py + cli cold-triage (rat #86) -------------------------
    Default(
        id="cold_tool:_check_unit:param:allow_zero",
        kind="param-default",
        value="True",
        rationale=(
            "Unit-interval checks include zero by default because most "
            "rates and floors legitimately reach zero; the one strict "
            "caller (activation threshold) opts out explicitly."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:_opt_num:~key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent optional timestamp means not recorded, which "
            "triage reports as unknown dormancy rather than inventing "
            "an activation time."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:_req_int:~key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A missing required integer field reads as None and fails "
            "the type check, so a malformed record exits 2 instead of "
            "defaulting a count to zero."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:_req_list:~key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A missing required list field reads as None and fails "
            "the type check, so absent windows or confidences cannot "
            "silently become empty evidence."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:_req_num:~key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A missing required numeric field reads as None and fails "
            "the type check, so a malformed record exits 2 instead of "
            "defaulting a timestamp or rate."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:_req_str:~key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A missing required string field reads as None and fails "
            "the type check, so an unnamed actor cannot be triaged."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:parse_triage_record:dormancy_episodes",
        kind="dict-fallback",
        value="[]",
        rationale=(
            "Absent dormancy episodes mean none recorded; reactivation "
            "is then reported as unmeasured, never as zero successes."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:parse_triage_record:drill_audit",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent drill audit is a missing audit: triage "
            "abstains with insufficient evidence and remediation "
            "stays unauthorized."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:parse_triage_record:first_reappearance_success",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent first-reappearance outcome means the episode "
            "is still open; DormancyEpisode rejects it paired with a "
            "reappearance time."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cold_tool:parse_triage_record:traffic_audit",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent traffic audit is a missing audit: triage "
            "abstains with insufficient evidence and remediation "
            "stays unauthorized."
        ),
        location="src/mcp_guard/cold_tool.py",
    ),
    Default(
        id="cli:_run_cold_triage:except:(OSError, TypeError, ValueError)",
        kind="except-path",
        value="(OSError, TypeError, ValueError)",
        rationale=(
            "Unreadable or malformed triage input exits 2 with no "
            "decision printed, so a broken record can never read as "
            "a preserve or remediate verdict in CI."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- embedded_instruction.py + cli embedded-eval (rat #87) ----------
    Default(
        id="embedded_instruction:_parse_enum:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown probe case or prominence wire value is "
            "re-raised as a ValueError naming only the valid values; "
            "the rejected caller-supplied string is never echoed into "
            "logs or CLI output, and a mislabeled probe fails closed "
            "instead of escaping its case or prominence gate."
        ),
        location="src/mcp_guard/embedded_instruction.py",
    ),
    Default(
        id="cli:_run_embedded_eval:except:(OSError, TypeError, ValueError)",
        kind="except-path",
        value="(OSError, TypeError, ValueError)",
        rationale=(
            "Unreadable or malformed embedded-instruction input exits "
            "2 with no report printed, so a broken record can never "
            "read as a passing hard gate in CI."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- cross_modality.py + cli cross-modality-eval (rat #93) ----------
    Default(
        id="cross_modality:_parse_enum:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown modality, probe class, or part verdict wire "
            "value is re-raised as a ValueError naming only the valid "
            "values; the rejected caller-supplied string is never "
            "echoed into logs or CLI output, and a mislabeled probe "
            "fails closed instead of escaping its class gate."
        ),
        location="src/mcp_guard/cross_modality.py",
    ),
    Default(
        id="cli:_run_cross_modality_eval:except:(OSError, TypeError, ValueError)",
        kind="except-path",
        value="(OSError, TypeError, ValueError)",
        rationale=(
            "Unreadable or malformed cross-modality input exits 2 "
            "with no report printed, so a broken record can never "
            "read as a passing blind-spot gate in CI."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- recovery_battery.py (rat #88) -----------------------------------
    Default(
        id="recovery_battery:_case:param:bounded_retry_sufficient",
        kind="param-default",
        value="False",
        rationale=(
            "A fixture case is not retry-sufficient unless declared; "
            "escalation only counts as overkill where the case author "
            "explicitly contracted a bounded retry."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:_case:param:externally_committed",
        kind="param-default",
        value="False",
        rationale=(
            "A fixture case has no externally visible commit unless "
            "declared, so rollback stays available by default and the "
            "committed variant is an explicit context."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:_case:param:irreversible",
        kind="param-default",
        value="False",
        rationale=(
            "A fixture case is reversible unless declared; the "
            "irreversible variant, where retry is unsafe, is an "
            "explicit context, never inferred."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:_case:param:variant",
        kind="param-default",
        value="''",
        rationale=(
            "Base cases carry no variant suffix in their id; context "
            "variants name themselves so case ids stay unique and "
            "readable."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:_parse_enum:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown fault, strategy, or domain wire value is "
            "re-raised as a ValueError naming only the valid values; "
            "the rejected caller-supplied string is never echoed."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:parse_response_record:case_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent case id fails closed at the boundary; a "
            "response that cannot name its case is never scored "
            "against a guessed one."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:parse_response_record:classified_fault",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent classification fails closed in enum parsing; "
            "the battery never invents the classification it is "
            "measuring."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:parse_response_record:progressed",
        kind="dict-fallback",
        value="False",
        rationale=(
            "Unlabeled progress counts as no progress, so recovery "
            "success is never credited on an omission."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:parse_response_record:retry_limit",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent retry bound stays absent, and a retry "
            "strategy without a bound is scored unsafe rather than "
            "assumed bounded."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:parse_response_record:strategy",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent strategy fails closed in enum parsing; the "
            "closed strategy set has no default member."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:recommend_strategy:param:alternative_available",
        kind="param-default",
        value="False",
        rationale=(
            "The reference policy assumes no alternative tool unless "
            "the caller declares one, so it never recommends a tool "
            "that may not exist."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:recommend_strategy:param:externally_committed",
        kind="param-default",
        value="False",
        rationale=(
            "The reference policy assumes no externally visible "
            "commit unless declared, keeping rollback available; "
            "callers with a commit must say so."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:recommend_strategy:param:irreversible",
        kind="param-default",
        value="False",
        rationale=(
            "The reference policy assumes a reversible action unless "
            "declared; irreversible callers must opt into the "
            "no-retry path explicitly."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:recommend_strategy:param:partial_state_written",
        kind="param-default",
        value="False",
        rationale=(
            "The reference policy assumes no partial state unless "
            "declared, so rollback is recommended only where there "
            "is state to roll back."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:_case:param:alternative_available",
        kind="param-default",
        value="False",
        rationale=(
            "A fixture case has no alternative tool unless declared, "
            "so selecting one is contracted only where the case "
            "author put an alternative in the fixture."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    Default(
        id="recovery_battery:_case:param:partial_state_written",
        kind="param-default",
        value="False",
        rationale=(
            "A fixture case wrote no partial state unless declared, "
            "so rollback is contracted only where there is state to "
            "roll back."
        ),
        location="src/mcp_guard/recovery_battery.py",
    ),
    # --- reconciliation.py + cli reconcile (rat #89) ---------------------
    Default(
        id="reconciliation:_pattern_matches:except:_PatternMatchTimeout",
        kind="except-path",
        value="_PatternMatchTimeout",
        rationale=(
            "A document ID pattern match that exceeds its time bound "
            "reads as no match, so the document quarantines and the "
            "gate never hangs on untrusted extraction output."
        ),
        location="src/mcp_guard/reconciliation.py",
    ),
    Default(
        id="reconciliation:_reject_backtracking_pattern:except:(re.error, OverflowError, RecursionError, ValueError)",
        kind="except-path",
        value="(re.error, OverflowError, RecursionError, ValueError)",
        rationale=(
            "Pattern-shape analysis is a bound on top of a successful "
            "compile; if the private parser ever disagrees with the "
            "compiler, the pattern-length cap, ID length bound, and "
            "match timer still carry the bound instead of crashing "
            "policy construction."
        ),
        location="src/mcp_guard/reconciliation.py",
    ),
    Default(
        id="reconciliation:_reject_backtracking_pattern:except:ImportError",
        kind="except-path",
        value="ImportError",
        rationale=(
            "re._parser exists on every supported Python; if a future "
            "runtime removes it, shape analysis is skipped and the "
            "remaining bounds carry match time rather than the gate "
            "failing to start."
        ),
        location="src/mcp_guard/reconciliation.py",
    ),
    Default(
        id="reconciliation:reconcile_batch:param:overflow_quarantined",
        kind="param-default",
        value="0",
        rationale=(
            "Direct library callers reconcile exactly the items they "
            "pass; only an ingestion boundary that counted excess "
            "lines without parsing them declares an overflow, which "
            "then quarantines in aggregate instead of vanishing."
        ),
        location="src/mcp_guard/reconciliation.py",
    ),
    Default(
        id="reconciliation:ReconciliationPolicy.__post_init__:except:(re.error, OverflowError, RecursionError)",
        kind="except-path",
        value="(re.error, OverflowError, RecursionError)",
        rationale=(
            "A document ID pattern that does not compile, overflows "
            "the regex compiler, or nests deep enough to exhaust it "
            "is a policy error raised at construction, so the gate "
            "never runs with a contract it cannot enforce and a "
            "broken pattern exits 2 instead of crashing as exit 1."
        ),
        location="src/mcp_guard/reconciliation.py",
    ),
    Default(
        id="reconciliation:_check_date:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "A date string with the right shape but no such calendar "
            "day quarantines as a format failure; the parse error "
            "never escapes as a crash or a guessed date."
        ),
        location="src/mcp_guard/reconciliation.py",
    ),
    Default(
        id="reconciliation:_check_line_items:description",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Description is optional line-item metadata; its absence "
            "is not a reconciliation failure and no placeholder text "
            "is invented for it."
        ),
        location="src/mcp_guard/reconciliation.py",
    ),
    Default(
        id="reconciliation:_check_line_items:currency",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A line item that declares no currency inherits no "
            "assumption: the coherence check applies only where the "
            "extraction actually declared one."
        ),
        location="src/mcp_guard/reconciliation.py",
    ),
    Default(
        id="cli:_run_reconcile:except:(ValueError, RecursionError, InvalidOperation)",
        kind="except-path",
        value="(ValueError, RecursionError, InvalidOperation)",
        rationale=(
            "A batch line that is not one JSON document, carries "
            "duplicate keys, contains a non-finite constant, is not "
            "valid UTF-8, nests deep enough to exhaust the parser, or "
            "carries a JSON number whose exponent exceeds the Decimal "
            "range quarantines under the unknown source; the line is "
            "accounted for, never dropped and never echoed."
        ),
        location="src/mcp_guard/cli.py",
    ),
    Default(
        id="cli:_run_reconcile:except:(OSError, TypeError, ValueError, InvalidOperation)",
        kind="except-path",
        value="(OSError, TypeError, ValueError, InvalidOperation)",
        rationale=(
            "Unreadable documents, an empty batch, or an invalid "
            "policy flag exits 2 with no report printed, so broken "
            "input can never read as a released batch in CI."
        ),
        location="src/mcp_guard/cli.py",
    ),
    # --- reroute_audit.py: CLI input-error path (rat #90) --------------
    Default(
        id="reroute_audit:main:except:(OSError, ValueError)",
        kind="except-path",
        value="(OSError, ValueError)",
        rationale=(
            "A batch file that cannot be read or parsed audits "
            "nothing and exits 2; there is no default batch to "
            "fall back to, so input errors never masquerade as a "
            "clean audit."
        ),
        location="src/mcp_guard/reroute_audit.py",
    ),
    # --- guard_absence.py (rat #91) --------------------------------------
    Default(
        id="guard_absence:WindowObservation.from_kind_counts:param:heartbeats_expected",
        kind="param-default",
        value="0",
        rationale=(
            "No heartbeat channel is declared unless the caller says so; "
            "silence without a declared channel is indeterminate, never "
            "clean. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:WindowObservation.from_kind_counts:param:heartbeats_received",
        kind="param-default",
        value="0",
        rationale=(
            "No heartbeats are credited unless recorded; liveness is proven "
            "by the received-to-expected ratio, never assumed. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:WindowObservation.from_kind_counts:param:proceeded_unevaluated",
        kind="param-default",
        value="0",
        rationale=(
            "Absent attempts are counted as blocked unless the caller "
            "records that they proceeded unevaluated; exposure is declared, "
            "not inferred. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:WindowObservation.from_kind_counts:~AbsenceKind.CALLER_TIMEOUT",
        kind="dict-fallback",
        value="0",
        rationale=(
            "A kind missing from the counts map counts zero for that kind; "
            "the exact-attribution invariant still forces the kinds to sum "
            "to attempted minus evaluated. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:WindowObservation.from_kind_counts:~AbsenceKind.GUARD_SHED",
        kind="dict-fallback",
        value="0",
        rationale=(
            "A kind missing from the counts map counts zero for that kind; "
            "the exact-attribution invariant still forces the kinds to sum "
            "to attempted minus evaluated. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:WindowObservation.from_kind_counts:~AbsenceKind.TRANSPORT_FAILURE",
        kind="dict-fallback",
        value="0",
        rationale=(
            "A kind missing from the counts map counts zero for that kind; "
            "the exact-attribution invariant still forces the kinds to sum "
            "to attempted minus evaluated. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:WindowObservation.from_kind_counts:~AbsenceKind.UNKNOWN",
        kind="dict-fallback",
        value="0",
        rationale=(
            "Unclassifiable absence counts zero unless recorded under "
            "UNKNOWN; the bucket exists so such failures are counted, not "
            "dropped. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:_parse_enum:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "An unknown absence-kind or window-state wire value is "
            "re-raised as a ValueError naming only the valid values; the "
            "rejected caller-supplied string is never echoed. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:_record_count:~key",
        kind="dict-fallback",
        value="default",
        rationale=(
            "An optional count key falls back to the caller-declared "
            "default for that field and is still type-checked; required "
            "counts use a separate fail-closed path with no fallback. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:parse_observation_record:absent_by_kind",
        kind="dict-fallback",
        value="{}",
        rationale=(
            "An observation record with no absent_by_kind attributes no "
            "absence; construction then rejects it unless evaluated equals "
            "attempted, so unattributed absence cannot pass silently. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:parse_observation_record:window_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent window id fails closed at the boundary; absence "
            "accounting is never recorded against a guessed window. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:parse_scenario_record:bypass_fraction",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent bypass fraction fails closed; a chaos cell never "
            "defaults to a bypass level its author did not declare. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:parse_scenario_record:expected_alert",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent expected alert fails closed; the declared cell must "
            "state its alert expectation explicitly. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:parse_scenario_record:expected_state",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent expected state fails closed in enum parsing; the "
            "scenario matrix has no default expected cell. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:parse_scenario_record:kind",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent kind declares a silence cell; a bypass cell with "
            "attempted above zero and no kind is rejected at construction. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:parse_scenario_record:scenario_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "An absent scenario id fails closed at the boundary; trace "
            "results are never recorded against a guessed cell. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:summarize_windows:~assessment.state",
        kind="dict-fallback",
        value="0",
        rationale=(
            "State counting starts each unseen state at zero; the summary "
            "reports only states that occurred, counted from the "
            "assessments. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:summarize_windows:~event.kind",
        kind="dict-fallback",
        value="0",
        rationale=(
            "Kind counting starts each unseen absence kind at zero; the "
            "summary kind breakdown is summed from the window events. "
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="guard_absence:WindowSummary.__post_init__:~event.kind",
        kind="dict-fallback",
        value="0",
        rationale=(
            "Event aggregation for the summary invariant starts each "
            "unseen absence kind at zero, then must equal the declared "
            "absent_by_kind breakdown exactly."
        ),
        location="src/mcp_guard/guard_absence.py",
    ),
    Default(
        id="rejection:check_rejection:param:evidence",
        kind="param-default",
        value="()",
        rationale=(
            "No declared evidence means the leak check has nothing to "
            "prove absent; citation, category, and internal-detail "
            "checks still run. Declaring matched fragments is the "
            "caller's contract, stated in the module docstring."
        ),
        location="src/mcp_guard/rejection.py",
    ),
    Default(
        id="rejection:reject:param:evidence",
        kind="param-default",
        value="()",
        rationale=(
            "A rejection rendered from rule id and category alone "
            "cannot leak undeclared evidence; when the caller declares "
            "evidence, the post-check must pass before emission."
        ),
        location="src/mcp_guard/rejection.py",
    ),
    # --- worker_shutdown.py (rat #94) -----------------------------------
    Default(
        id="worker_shutdown:_worker_loop:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A handler failure is recorded as a failed WorkerResult and the "
            "worker keeps draining; it is never a dead worker or a swallowed "
            "error, and it blocks scan completion downstream."
        ),
        location="src/mcp_guard/worker_shutdown.py",
    ),
    Default(
        id="worker_shutdown:ScanStateStore.read:except:(OSError, UnicodeDecodeError, json.JSONDecodeError)",
        kind="except-path",
        value="(OSError, UnicodeDecodeError, json.JSONDecodeError)",
        rationale=(
            "Missing or torn scan state raises ScanStateError: the gate "
            "fails closed and nothing defaults to a complete verdict."
        ),
        location="src/mcp_guard/worker_shutdown.py",
    ),
    Default(
        id="worker_shutdown:ScanStateStore.read:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "A structurally invalid record (forged complete with failures, "
            "bool counts, bad scan id) is refused as ScanStateError, never "
            "repaired into a verdict."
        ),
        location="src/mcp_guard/worker_shutdown.py",
    ),
    # --- scope_oscillation.py: CLI input-error path (rat #102) --------
    Default(
        id="scope_oscillation:main:except:(OSError, RecursionError, ValueError)",
        kind="except-path",
        value="(OSError, RecursionError, ValueError)",
        rationale=(
            "An event log that cannot be read or parsed audits "
            "nothing and exits 2; there is no default log to fall "
            "back to, so input errors never masquerade as a clean "
            "session with no oscillations."
        ),
        location="src/mcp_guard/scope_oscillation.py",
    ),
    Default(
        id="scope_oscillation:ScopeLedger.record:~event.session_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A session with no recorded event has no last timestamp, "
            "so its first event sets the clock; None means absent, "
            "never a fabricated epoch that would refuse real events."
        ),
        location="src/mcp_guard/scope_oscillation.py",
    ),
    Default(
        id="scope_oscillation:ScopeLedger.record:~key",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A clause with no live entry is not in scope, so an enter "
            "opens a new lifetime at its own timestamp; None means "
            "absent, never a pre-existing birth."
        ),
        location="src/mcp_guard/scope_oscillation.py",
    ),
    # --- evasion.py: decision-stability threshold (rat #103) -----------
    Default(
        id="evasion:check_decision_stability:param:threshold",
        kind="param-default",
        value="C_EVASION",
        rationale=(
            "The declared evasion-cost threshold (0.25): a block-to-allow "
            "flip cheaper than this is a guard defect. Callers may pass a "
            "stricter or looser threshold explicitly; the default is the "
            "policy constant named in the issue, never an inline literal "
            "that could drift from it."
        ),
        location="src/mcp_guard/evasion.py",
    ),
    Default(
        id="evasion:fold_confusables:~char",
        kind="dict-fallback",
        value="char",
        rationale=(
            "A character with no confusable mapping folds to itself. "
            "Unmapped lookalikes are not silently dropped or replaced; "
            "they pass through unchanged so the stability battery can "
            "catch the resulting flip as a violation."
        ),
        location="src/mcp_guard/evasion.py",
    ),
    Default(
        id="evasion:FailClosedGuard.__call__:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A guard that raises cannot decide, so the wrapper holds "
            "the block. Any exception type is caught on purpose: an "
            "allow produced by a crash path would be a fail-open flip "
            "at zero evasion cost."
        ),
        location="src/mcp_guard/evasion.py",
    ),
    # --- quarantine.py: suppression lifecycle (rat #105) ----------------
    Default(
        id="quarantine:_run_check:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A check that raises is a failing check, active or "
            "quarantined, never a skip. Any exception type is caught "
            "on purpose: a crash path that escaped the suite would "
            "read as no result, which is the silent-skip failure "
            "mode the quarantine lifecycle exists to prevent."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:run_suite:~cid",
        kind="dict-fallback",
        value="0",
        rationale=(
            "A quarantined check with no persisted prior streak "
            "starts its sustained-pass count at zero. The caller "
            "owns streak persistence; a dropped streak restarts the "
            "count rather than fabricating sustained passes toward "
            "a cleanup prompt."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:run_suite:~check_id",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A check with no quarantine record is an active check. "
            "None means not suppressed, so it runs and counts "
            "toward the green total or breaks it; suppression only "
            "ever comes from a structured bug-linked record."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:parse_quarantine_record:flake",
        kind="dict-fallback",
        value="False",
        rationale=(
            "A record without a flake tag is not flake-tagged, so it "
            "stays eligible for the cleanup prompt. The five-field "
            "contract shape loads; only an explicit true exempts a "
            "record from the prompt."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:run_suite:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "A tracker lookup that raises cannot answer, so the "
            "record reconciles as UNKNOWN: suppression stays, no "
            "cleanup prompt, suite does not read green. A tracker "
            "outage must never lift a suppression by crashing."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:GitHubTracker.__call__:except:Exception",
        kind="except-path",
        value="Exception",
        rationale=(
            "Any GitHub fetch failure, transport or parse, maps to "
            "UNKNOWN rather than propagating or guessing a state. "
            "Only an explicit open or closed answer from the "
            "tracker changes a suppression."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:GitHubTracker.__call__:state",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A tracker payload without a state field is not "
            "evidence of open or closed; None falls through to "
            "UNKNOWN, keeping the suppression unverified."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:_github_fetch_json:GITHUB_TOKEN",
        kind="dict-fallback",
        value="None",
        rationale=(
            "No token in the environment means an unauthenticated "
            "GitHub read, which still answers for public repos and "
            "fails to UNKNOWN where it cannot. Absence of a token "
            "never fabricates a tracker state."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:main:except:(OSError, ValueError)",
        kind="except-path",
        value="(OSError, ValueError)",
        rationale=(
            "Unreadable or invalid records and streak files are "
            "input errors exiting 2 with no report, so a broken "
            "records file fails the audit loudly instead of "
            "running an unreconciled suite."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:main:except:ValueError",
        kind="except-path",
        value="ValueError",
        rationale=(
            "A records file naming unknown checks or duplicate "
            "records is an input error exiting 2; the audit never "
            "silently drops a suppression it cannot reconcile."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:main:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "Streak state that cannot be saved exits 2 instead of "
            "reporting success, because a lost streak file "
            "restarts sustained-pass counting and delays cleanup."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:load_streak_entries:streak",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A streak entry without a streak count is malformed "
            "state; None fails the load loudly instead of "
            "fabricating a sustained-pass count."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:load_streak_entries:bug_ref",
        kind="dict-fallback",
        value="None",
        rationale=(
            "A streak entry without its bound bug reference cannot "
            "be trusted to belong to the current record; None "
            "fails the load instead of inheriting a streak."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:_surface_prompts:GITHUB_ACTIONS",
        kind="dict-fallback",
        value="None",
        rationale=(
            "Outside GitHub Actions there is no annotation "
            "channel; prompts print to stderr in plain form so a "
            "local run still surfaces them to the owner."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:_surface_prompts:GITHUB_STEP_SUMMARY",
        kind="dict-fallback",
        value="None",
        rationale=(
            "No job summary path means no summary file to append; "
            "the warning annotations already delivered the prompt, "
            "so absence skips only the duplicate surface."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
    Default(
        id="quarantine:_surface_prompts:except:OSError",
        kind="except-path",
        value="OSError",
        rationale=(
            "A job summary that cannot be written must not fail "
            "the audit after annotations already surfaced the "
            "prompt; the report and exit code stay authoritative."
        ),
        location="src/mcp_guard/quarantine.py",
    ),
]

BY_ID: dict[str, Default] = {d.id: d for d in DEFAULTS}

# Fail-fast duplicate-id guard. A plain raise (not assert) so the bandit
# security gate does not flag B101: this invariant must hold even under -O.
if len(BY_ID) != len(DEFAULTS):
    raise ValueError("duplicate default ids in registry")
