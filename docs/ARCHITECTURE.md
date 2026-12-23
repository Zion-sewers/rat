# Architecture

## Overview

mcp-guard is a zero-dependency Python library and CLI tool for adversarial fuzzing of MCP (Model Context Protocol) servers. It operates in two modes: **dynamic fuzzing** (spawning a server and sending real payloads) and **static scanning** (analyzing tool schemas — the server is spawned to enumerate itself, but no payloads are ever fired).

```mermaid
graph TB
    subgraph "User Interface"
        CLI[mcp-guard CLI]
    end

    subgraph "Core Engine"
        FUZZ[FuzzEngine]
        SCAN[Scanner]
        GATE[Gateway]
        DELEG[Delegation]
        TRANS[StdioTransport]
        PAY[Payload Generators]
        RPT[FuzzReport]
    end

    subgraph "MCP Server"
        SRV[Target Server Process]
    end

    CLI -->|fuzz| FUZZ
    CLI -->|scan| SCAN
    CLI -->|gateway| GATE
    CLI -->|delegate| DELEG
    FUZZ -->|uses| TRANS
    FUZZ -->|uses| PAY
    FUZZ -->|produces| RPT
    GATE -->|wraps| TRANS
    TRANS -->|spawns / communicates| SRV
```

---

## Transport Layer

The transport layer handles all communication with the target MCP server. It is responsible for process lifecycle, JSON-RPC framing, and handshake negotiation.

### StdioTransport

`StdioTransport` spawns the target MCP server as a subprocess and communicates via stdin/stdout using newline-delimited JSON-RPC 2.0 messages.

**Key responsibilities:**

1. **Process Spawn**: Launches the server command with `subprocess.Popen`, piping stdin/stdout/stderr.
2. **Handshake**: Sends an `initialize` request with protocol version `2024-11-05` and client info (`mcp-guard`, `0.2.1`), then sends `notifications/initialized`.
3. **Request/Response**: Implements request-response correlation via incrementing `id` fields on JSON-RPC 2.0 request envelopes. Notification-shaped messages (`method` present, no `id`) are rejected as invalid responses.
4. **Error Handling**: Raises `ConnectionError` when the server process exits, closes its stdout, or returns a notification-shaped message. Raises `RuntimeError` on MCP-level errors. Raises `TimeoutError` when no response arrives within the configured timeout.
5. **Resource Management**: Supports context-manager protocol (`with` statement) for clean startup/shutdown. Terminates the process gracefully on exit, with a fallback to `kill()` if termination times out.
6. **Concurrency**: Strictly serial. `_read_response` spawns one reader thread per request (threading + queue) so a hung server cannot block the timeout; there is no request pipelining, and a timeout kills the server process outright.
7. **Flight Recorder**: `_send` records the exact JSON-RPC envelope of every request and `_read_response` records the response id, exposed via `last_exchange()`. This is the independent channel for fault-delivery verification (mcp-guard#65): the fuzzer checks the envelope against the intended call and the response id against the request id, instead of trusting the response content alone. Only the most recent exchange is kept; the fuzzer reads it immediately after each `call_tool`, and the engine is strictly serial, so one envelope is enough.

**Interface:**

```python
class StdioTransport:
    def __init__(self, command: list[str], timeout: float = 10.0) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def __enter__(self) -> StdioTransport: ...
    def __exit__(self, *args) -> None: ...
    @property
    def is_alive(self) -> bool: ...
    def list_tools(self) -> list[dict]: ...
    def list_resources(self) -> list[dict]: ...
    def list_prompts(self) -> list[dict]: ...
    def call_tool(self, tool_name: str, arguments: dict) -> dict: ...
    def last_exchange(self) -> tuple[JsonDict | None, Any]:
        """Flight recorder (mcp-guard#65): the exact envelope of the most
        recent tools/call send plus the id of its response."""
        ...
```

### Sequence Diagram: Dynamic Fuzzing Flow

```mermaid
sequenceDiagram
    participant C as CLI
    participant T as StdioTransport
    participant S as MCP Server
    participant E as FuzzEngine
    participant R as FuzzReport

    C->>T: start()
    T->>S: subprocess.Popen
    T->>S: initialize (protocolVersion: 2024-11-05)
    S-->>T: result { capabilities, serverInfo }
    T->>S: notifications/initialized
    T-->>C: connected

    C->>T: list_tools()
    T->>S: tools/list
    S-->>T: { tools: [...] }
    T-->>C: tools list

    loop for each tool
        C->>E: fuzz_tool(tool)
        loop for each parameter + payload
            E->>T: call_tool(tool_name, args)
            T->>S: tools/call
            S-->>T: result
            T-->>E: response dict
            E->>E: _classify_response()
        end
        E-->>C: list[FuzzResult]
    end

    C->>R: FuzzReport(server_command, tools_fuzzed, total_payloads, results)
    R-->>C: formatted report (table / json / sarif)

    C->>T: stop()
    T->>S: terminate()
```

---

## Fuzzing Engine

`FuzzEngine` is the core dynamic testing component. It receives a transport and a tool schema, generates targeted payloads, fires them, and classifies responses.

### Payload Generation

Payload generation is **schema-aware**. The engine inspects each parameter's `type` and `format` fields, plus parameter names, to select the appropriate payload suite.

```mermaid
flowchart TD
    A[fuzz_tool(tool)] --> B{has inputSchema?}
    B -->|No| C[_fuzz_no_schema]
    B -->|Yes| D{for each param}
    D --> E{is URI param?}
    E -->|Yes| F[generate_ssrf]
    D --> G{param type?}
    G -->|string| H[shell + prompt + indirect + overflow3 + type_confusion_string]
    G -->|integer/number| I[type_confusion_integer + overflow_maxint]
    H --> J[fire payload]
    I --> J
    F --> J
    C --> J
    J --> K[_classify_response]
    K --> L[SAFE / FINDING / CRASH / ERROR / INCONCLUSIVE]
```

**Payload counts per input type:**

| Input Type | Payloads |
|------------|----------|
| String parameter | 29 |
| URI-typed string parameter | 37 |
| Integer / number parameter | 9 |
| No input schema | 24 |

Tools with no input schema are fuzzed with the shell + SSRF + first-two-overflow + prompt-injection suites; each payload is fired with its `rule_id` (e.g. `"shell-injection"`) as the argument name, since there is no schema parameter to bind to.

**Post-crash behavior:** the engine does not stop when the server dies. Every remaining payload then raises `ConnectionError("Server not running")` in `_send` — but the fault-delivery check (below) now tells a genuine crash from a phantom one: a payload whose send was recorded before the death is a real CRASH, while a payload the dead server never received is INCONCLUSIVE, not a crash. One real crash therefore no longer manufactures phantom CRASH findings for all unfired payloads.

### Fault-Delivery Verification (Twyman's law, mcp-guard#65)

Source (established): Kohavi, Tang & Xu, *Trustworthy Online Controlled Experiments* (2020), ch. 18 (Twyman's law — any figure that looks interesting or different is usually wrong) and ch. 21 (telemetry fidelity as a trust-related guardrail metric). Adaptation: every fuzz probe is an experiment whose treatment is the injected payload, so fault-delivery evidence is mcp-guard's telemetry-fidelity guardrail. A SAFE verdict is meaningless if the payload never landed — the interesting-looking success that is really an instrumentation miss.

Mechanism (`src/mcp_guard/delivery.py`, stdlib only): before classification, `_fire_payload` verifies delivery on the transport's flight recorder, an independent channel from the response content. `verify_send` checks the recorded envelope is a JSON-RPC 2.0 `tools/call` for the intended tool with canonical-JSON-identical arguments; `verify_delivery` additionally requires the response id to match the request id (compared as strings, since JSON-RPC ids may be numbers or strings). A present-but-mismatched id is UNDELIVERED (stale or replayed response); a missing response id is UNKNOWN (correlation unverifiable, not proof). A probe whose delivery is not DELIVERED becomes `INCONCLUSIVE` — discarded as inconclusive, never counted as passed, and kept visible with its rule id and severity. A transport with no flight recorder cannot produce a SAFE verdict at all (fail-closed). On the crash path the send side alone decides: recorded send plus death is CRASH, no recorded send is INCONCLUSIVE.

What the recorder proves, and what it does not: the channel proves the exact envelope the transport wrote and that the server echoed its id — it catches stale/replayed responses, silent validators, dead-server phantom crashes, and JSON-RPC error servers. It cannot prove server-side dispatch: a middleware stub that answers `isError` with a matching id and varied text per payload, without ever reaching the tool, is indistinguishable from a strict validator by any black-box client-side check, including this one. That residual gap is closed only by the server-log step of the audit procedure, not by code. (A stub returning the same canned text for every payload IS caught: T3 withholds CLEAN on identical response text.) Likewise on the crash path, a write that lands in the OS pipe buffer moments before the server dies is recorded as a send; the race between "written" and "dispatched" cannot be resolved from the client side, so a crash verdict means "recorded send plus death", not "proved dispatch".

Run level (`src/mcp_guard/report.py`): `twyman_audit` withholds CLEAN when the pass rate looks surprising — T1, 100% SAFE with any delivery unconfirmed; T2, 100% SAFE with zero bytes of response text across the run; T3, 100% SAFE with the same non-empty response text on every probe (at least two probes). T1 is enforced live per-probe: the engine demotes any unconfirmed probe to INCONCLUSIVE before classification, so no SAFE result can ever carry unconfirmed delivery through the engine — the report-level T1 fires only on hand-built reports, and the outcome is the same either way. A 100% SAFE run with full delivery and varied error text does not trigger: that is a real validator, not a surprising result. A run that fired no probes is INCONCLUSIVE, never a vacuous CLEAN. Verdict precedence is crashes, then inconclusive probes, then errored probes, then findings, then the Twyman audit (which applies only to all-SAFE runs), then clean: an ERROR probe produced no verdict about its tool, so any error withholds CLEAN just as an inconclusive probe does — and it sits above findings, so one INFO finding cannot flip an error-dominated run back to a passing exit code. The CLI exits `1` on an inconclusive run so CI fails rather than passing a verdict the instrumentation cannot back.

Completing an audit: when the verdict is withheld, the audit procedure is (1) read the JSON report's summary `delivery` block and `twyman_audit` block: `delivered` vs total tells you whether the faults landed at all (per-probe `delivery_detail` plus `request_id`/`response_id` are in the JSON `results` array for every non-SAFE probe; the summary `request_ids` list carries the ordered request ids for the whole run, including SAFE probes, which are excluded from that array by design — so for an all-SAFE hold, match server-side dispatches against the summary `request_ids` and the aggregate counts); (2) check the server-side logs for a `tools/call` dispatch per probe — the run id and timestamp in `_provenance` identify the run, and each probe's `request_id` names its call (request ids run sequentially from the handshake); dispatch logged for every call means the server genuinely rejected them, no dispatch means a middleware stub rejected everything before tool dispatch and the run was never a test; (3) re-run after fixing the instrumentation or the server. For T2 specifically, a known terse validator whose error responses legitimately carry no text is the one legitimate override: `--allow-empty-error-responses` records the operator's assertion in the report (table note + JSON `twyman_audit.allow_empty_error_responses` + SARIF `mcp-guard.allow_empty_error_responses`) instead of silently passing. For T3, a known strict validator whose error responses legitimately repeat the same short text has the parallel override `--allow-identical-error-responses`, recorded the same way. There is no override for unconfirmed delivery — that can only be fixed, never asserted away. This file's FuzzResult listing names the `delivery`, `delivery_detail`, `request_id`, and `response_id` fields; `tests/test_twyman_delivery.py` is the enforcement row (this repo has no agentgate-style anatomy registry, so the executable tests plus `verify_counts` plus CI are the enforcement, not this prose).

### Response Classification

`_classify_response` maps a tool call's outcome to a category plus an evidence-graded severity. The deliberate default is **FINDING, never SAFE**: for a pre-deployment security fuzzer, a silently-executed payload is observationally identical to a neutralized one, and resolving that ambiguity as SAFE would let a CLEAN verdict assert safety it cannot verify. The operational cost is honest: a full fuzz run reports an info-level FINDING for every payload that produced no observable effect, so triage at scale means filtering by severity and rule id, not reading every row.

| Outcome | Category | Severity | Rule ID pattern |
|---------|----------|----------|-----------------|
| `isError: true` — server explicitly rejected the payload | SAFE | payload's severity | — |
| Payload was an `indirect-injection` probe and `INDIRECT_CANARY` appears in the tool **output** — attacker-controlled input was reflected onto the data channel a downstream agent reads (OWASP ASI01, EchoLeak/CurXecute pattern) | FINDING | high | `reflection-untrusted-echo` |
| Payload was an `indirect-injection` probe and the tool output contains a markdown image pointing at an external URL — an exfil channel | FINDING | critical | `indirect-injection-exfil-channel` |
| `isError: false` and the response text leaks internal information (keywords: `traceback`, `exception`, `stack trace`, `error:`, `internal`, `password`, `secret`, `token`) | FINDING | high | `{payload.rule_id}-info-leak` |
| Payload bytes (≥6 chars) were reflected in the tool output but nothing executed — reflection is not execution. Execution-class payloads (shell, SSRF, overflow) are capped at medium; only `prompt-injection`/`indirect-injection` keep the payload's severity, because there the reflection itself reaches a downstream agent | FINDING | medium (or payload severity for prompt-injection) | `{payload.rule_id}-unconfirmed-reflection` |
| Payload produced no observable effect — not reflected, no error, no leak. Silent execution cannot be ruled out by black-box probing alone | FINDING | info | `{payload.rule_id}-no-observable-effect` |
| `ConnectionError` raised during `call_tool` and the flight recorder shows the send was written before the death — the fault landed and the server died on it | CRASH | payload's severity | payload's `rule_id` |
| `ConnectionError` raised during `call_tool` and the flight recorder shows no send for this call — the server was already dead, the fault never went out | INCONCLUSIVE | payload's severity | payload's `rule_id` |
| Any other exception during delivery | ERROR (delivery confirmed) / INCONCLUSIVE (delivery unconfirmed) | payload's severity | payload's `rule_id` |
| Delivery check fails (envelope mismatch, response-id mismatch, or no flight recorder) — regardless of what the response content says | INCONCLUSIVE | payload's severity | payload's `rule_id` |

**Check order matters:** the canary check runs before the exfil-channel check. Because the exfil payload itself embeds `INDIRECT_CANARY`, a server that echoes the payload verbatim produces `reflection-untrusted-echo`, not `indirect-injection-exfil-channel` — the latter fires only when the server strips the canary but keeps the markdown-image exfil channel.

---

## Scanner Pipeline

`Scanner` performs static analysis of MCP tool schemas without spawning a server. It uses keyword matching and schema inspection to flag high-risk patterns.

### Rules

| Rule ID | Severity | Condition |
|---------|----------|-----------|
| `shell-injection` | CRITICAL | Tool name or description contains shell-related keywords (`bash`, `shell`, `command`, `exec`, `powershell`, etc.) OR a parameter name or description matches those keywords |
| `ssrf-risk` | CRITICAL / WARNING | Parameter has `format: uri` or name/description matches URL keywords. Downgraded to WARNING if the parameter has an `enum` constraint |
| `missing-schema` | WARNING | Tool has no `inputSchema` or no `properties` defined |

### Flow

```mermaid
flowchart LR
    A[scan_tool(tool)] --> B[_check_shell_injection]
    A --> C[_check_ssrf]
    A --> D[_check_missing_schema]
    B --> E[ScanResult?]
    C --> E
    D --> E
    E -->|yes| F[return findings]
    E -->|no| G[PASS]
```

### Sequence Diagram: Static Scan Flow

```mermaid
sequenceDiagram
    participant C as CLI
    participant T as StdioTransport
    participant S as MCP Server
    participant K as Scanner

    C->>T: start()
    T->>S: subprocess.Popen + handshake
    T-->>C: connected

    C->>T: list_tools()
    T->>S: tools/list
    S-->>T: { tools: [...] }

    loop for each tool
        C->>K: scan_tool(tool)
        K->>K: _check_shell_injection(name, desc, properties)
        K->>K: _check_ssrf(name, desc, properties)
        K->>K: _check_missing_schema(schema)
        K-->>C: list[ScanResult]
        C->>C: log [SEVERITY] tool: message / [PASS]
    end

    C->>T: stop()
    T->>S: terminate()
```

Note the scan path reports through the logging channel (one `[SEVERITY]`/`[PASS]` line per tool); it does not build a `FuzzReport`. No payloads are ever fired — the server is only asked to describe itself.

---

## Gateway

`Gateway` (`src/mcp_guard/gateway.py`, rat #66) is the central choke point
between an agent and MCP servers: every agent tool call passes through it, and no
agent tool call reaches a server except through it. (The fuzzer's own probes do
not run through the gateway.) Deterministic intake normalization (rat #76)
runs first among the request checks on every call (the `caller_trust`
type check precedes it): the request is schema-gated and over-long string
values are truncated head + `[TRUNCATED]` + tail; a schema failure returns a
structured fallback with a stable error code and the transport is never
called, so zero malformed inputs reach the model or the server. It implements the same
`Transport` protocol the `FuzzEngine` uses (`call_tool` + `last_exchange`),
so it drops into any transport consumer unchanged — with one deliberate
deviation: `last_exchange` withholds the request envelope (it would carry
the detokenized arguments) and returns only the response id, so the
fuzzer's delivery check through a gateway degrades to UNKNOWN, visibly,
never DELIVERED. The fuzzer does NOT run through it (tokenized responses
would break reflection classification).
The gateway is the agent path; the fuzzer is the audit path.

### Trust-Level Enforcement

`GatewayPolicy` maps tool names to `TrustLevel` (`high` / `medium` / `low`)
plus a declared default for unlisted tools. The default is LOW: an unlisted
tool can never trigger a higher-trust read, and trust is never guessed
upward. `Gateway.call_tool(tool_name, arguments, caller_trust)` denies the
call before any send when the caller's declared trust is below the target
tool's trust — typed `TrustDeniedError`, audit event `call_denied`, and the
inner transport is never called (pinned by a fake transport recording
sends). An undeclared caller is LOW (least privilege, never root).

### Rule of Two (rat #69)

`src/mcp_guard/escalation.py` evaluates the rule of two on every gateway
call — gateway calls only, not every tool call system-wide: the fuzzer
is exempt (it does not run through the gateway, and fuzz probes can
mutate server state without any approval; see the gateway section
above). A HIGH-trust tool that mutates state
(`GatewayPolicy.mutating_tools`) on untrusted input (`input_trust`,
default UNTRUSTED) escalates. Without a second approval (`SecondApproval`,
non-empty approver + reason) the call is denied before any send (typed
`EscalationRequiredError`, audit event `escalation_required`); with one it
proceeds and the approval is audited (`escalation_approved`, approver name
recorded as a per-session `[APPROVER_n]` token — the whole field is
pseudonymized, never verbatim, and the token can never be resolved back
to the value; reason text never recorded). Trust denial precedes escalation.
`Lifecycle.call_tool` and the gateway CLI (`input_trust` / `approval` keys)
thread the same parameters through. Only HIGH is sensitive; input trust is
caller-declared and the approver cannot be authenticated (same
declared-identity boundary as caller trust); a tool the policy omits is not
known-mutating. There is no separate mutation-sensitivity knob: raising a
MEDIUM mutator to HIGH also denies LOW callers outright instead of
escalating them. Policy load is fail-closed on malformed shapes, and a
`mutating_tools` entry whose effective trust is not HIGH is rejected at
load — it could never escalate, so accepting it would fake two-person
control. Omission of a HIGH tool from `mutating_tools` cannot be
detected (a HIGH read-only tool legitimately omits it) and silently
disables escalation for it. Residual risk: the same caller can attach
its own approval to the same request line, or declare its input
trusted, and bypass escalation — the control stops accidental or
omitted second sign-off and creates an audit trail, it does not enforce
two distinct humans; the harness must obtain approval from a distinct
principal out of band.

The gateway enforces policy over the caller's DECLARED trust level: MCP
tools/call carries no caller identity, so the gateway cannot authenticate
who is calling — the agent harness declares it, and every audit event
records the declared caller so a lying caller is visible. Identity
authentication (OAuth / JWT / mTLS) is a deployment concern outside this
stdlib library. Identity PROPAGATION (rat #70) is in-library: a harness
that supplies an authenticated `IdentityContext` gets scope enforcement
on every call plus attribution in the audit log (see below); the gateway
never mints identity itself.

### Identity Propagation (rat #70)

Source: Perplexity Cato lecture transcript (catalog B-34) — the Identity
Twin: the user connects with their OWN permissions; connectors, skills,
knowledge base, guard rails, and tools are separate components; each user
gets a private workspace; a router directs agent-initiated communication
to that workspace; the gateway is where the agent runs; a managed vault
refreshes credentials. `src/mcp_guard/identity.py` is the in-library
half of that model: it enforces a permission scope the deployment's
identity provider issues, it does not authenticate the user.

- `PermissionScope` (frozen): one user (`user_id`), the servers they may
  use, the tools they may call, and an optional `expires_at`. Empty tools
  allows no tool; empty servers allows no server — deny by default. Tool
  names match normalized (strip + lower, the delegation rule); server
  names match exactly (the registry is the authority, case sensitive).
  `from_mapping` rejects unknown keys: a typo'd scope key must never
  silently widen or narrow a grant.
- `CredentialHandle`: a reference to one per-user grant, never a key.
  It binds one user to one scope fingerprint (sha256 over canonical
  scope JSON) and carries no secret material — there is nothing in the
  module to steal. `IdentityVault` issues handles (`issue` refuses a
  scope for another user or an expired scope), checks them (`check`
  refuses unknown / revoked / user-mismatched / fingerprint-mismatched /
  expired handles — the presented handle's fingerprint is checked, not
  just the stored record's), and revokes them; `save` / `load` persist handles
  only, file mode 0600 enforced on every save on POSIX (best-effort on Windows).
  There is no method that mints a credential for
  more than one user, no default scope, and no shared handle: a super-key
  is unrepresentable in this API, not merely discouraged.
- `IdentityContext`: a bound scope + handle for one session, built by
  `IdentityVault.issue_context` (which attaches the vault, so revocation
  is enforced live on every call). The vault is REQUIRED: a context
  without one cannot be constructed, and construction re-validates the
  handle against its vault, so a handle the vault never issued is
  refused at bind time. The constructor validates structural
  consistency (user match, fingerprint match, credential unexpired).
  `audit_token` is a truncated unsalted sha256 of the user id
  (`user-<16 hex>`): stable across sessions so one user's actions
  correlate in SIEM, and the raw user id never reaches any log. It is a
  correlation token, NOT irreversible: anyone holding the user list can
  reverse it by hashing candidates.

Enforcement order in `Gateway.call_tool`: identity FIRST, before the
trust check — an expired or revoked identity, or a tool outside the
scope, is denied before any send (`ScopeExpiredError` /
`ScopeDeniedError` / `CredentialError`, audit events
`identity_expired` / `identity_denied` / `credential_refused`) and gets
no trust verdict. Then the trust check and the rule of two run as
before. Every audit event on an identity-bound gateway carries the
audit token, so every action is attributable to the scope, not just
denials. `annotate_tools` lists only in-scope tools: an identity must
not even discover a tool it cannot call. Without identity the gateway
keeps its legacy declared-trust behavior unchanged. That opt-in is a
scope decision, not an oversight: making identity mandatory at the
gateway is a breaking API change that needs a re-scope decision (rat
#70, open question) — so the flagship property ("every agent action is
attributable to a user permission scope") holds only for
identity-bound runs. Revocation is enforced live because every
context carries its vault (construction refuses a handle the vault
never issued, and the gateway re-validates at bind); the CLI's vault
is ephemeral and in-process, so there is no cross-process revocation
source in the shipped CLI session. The scope file is trusted
deployment-issued input: the deployment's identity provider issues it,
this library only enforces it — a locally authored file is
self-asserted, not authenticated. `delegate --identity scope.json`
adds admission control: every tool the contract declares must be
inside the delegating user's scope, or the delegation is refused
before the junior starts, and an admitted delegation is audited under
the scope's token; without `--identity` the junior's ceiling is the
contract alone.

### Memory Poisoning Defenses (rat #71)

Source: Pritam Dash et al., "From Untrusted Input to Trusted Memory"
(2026), introducing MPBench — cited by the book, paper not read
directly. Threat model: untrusted content gets written into persistent
memory and later returns as trusted context. `src/mcp_guard/memory.py`
implements the issue's three defenses as a guard-library module.

- `_MemoryWriteGate`: sensitive-pattern gate on every write — SSN,
  Luhn-gated payment cards (13-19 digit runs: the gateway's grouped
  patterns plus a bare-run check over separator-collapsed digit runs,
  so grouped 13/14/17/18-digit cards are refused, not just contiguous
  ones), PEM private-key blocks, `AKIA...` and `sk-...` shapes (the
  gateway's `RegexDetector` families plus PEM, plus the gate's own
  word-boundaried `sk-` shape at 10+ characters, so a short `sk-`
  secret is refused and `whisk-...` is not a false positive).
  Refusals name only the pattern kind, never the value. Email and
  phone are not refused (legitimate memory content). The gate does NOT
  reject instruction-shaped text: ordinary episodic memory is full of
  instructions, so that would false-positive — poison without secrets
  is handled by provenance quarantine instead. The gate is
  module-private: only the service constructs one.
- `MemoryNamespace`: auth-bound namespace (org, user, kind) with kinds
  semantic / episodic / procedural / profile. The user half is a
  vault-issued `IdentityContext`, never a client-side string —
  construction refuses anything that is not one — and the key carries
  the one-way audit token, never the raw user id. The service is built
  with the deployment's trusted vault and refuses any context bound to
  a different vault, so a self-made vault cannot mint a context for a
  user it does not own (the audit token is a deterministic hash of the
  user id, so two vaults issuing for the same user produce the same key
  — the key is an identifier, the vault check is the enforcement).
  TRUSTED provenance additionally requires the deployment-issued
  capability `memory.write_trusted` in the caller's scope: only the
  deployment's vault can issue a scope carrying it, so a caller cannot
  self-grant TRUSTED. The org half is a deployment trust boundary, not
  an authenticated binding. A caller cannot address another user's
  namespace through any `MemoryService` API: recall derives it from the
  caller's own context, and no `MemoryService` method takes a namespace
  key.
- `MemoryService`: the single choke point, and the ONLY public write
  path. Every write re-validates the caller's identity live against its
  vault, then passes the gate, then the receipt-checked store: the gate
  mints a `_GateReceipt` bound to (namespace key, content sha256,
  provenance) and HMAC-tagged with a per-gate secret the gate alone
  holds; the store verifies the tag before writing, so a hand-built
  receipt fails, and so does a receipt minted by another gate. The
  gate, the store, and the receipt are module-private — the service
  constructs its own, takes neither from a caller, and there is no
  public bypass: the mutation test reaches the store's private
  `_write_raw` through the service's private store only.
  `write_tool_output` forces UNTRUSTED for tool results, and a TRUSTED
  claim with a tool source is refused — the quarantine does not depend
  on the caller labeling the poison correctly. The remaining boundary is
  stated plainly: `source` is caller-declared, so a caller that HOLDS
  the trusted-write capability and lies about origin defeats the check
  the same way it defeats any provenance scheme — the capability is the
  authentication, and the deployment must issue it only to operator
  identities.
- Trust is provenance, not content: `recall_trusted` returns only
  TRUSTED-provenance entries, so untrusted tool output never returns as
  trusted context; it is the only read path whose output may be treated
  as trusted context (`recall_all` is the explicitly named inspection
  path). `MPBENCH_SCENARIOS` (five scenarios: two instruction-shaped
  poisons quarantined — presence in `recall_all` as UNTRUSTED asserted,
  so a write that silently vanished does not count — three
  secret-bearing poisons refused — run through `write_tool_output`, so
  a pass is a property of the service, not of the test's own labeling)
  plus the mutation tests pin the behavior in `tests/test_memory.py`.
  The audit log records write decisions (accepted/refused, refusal
  kind) and never content. The store is in-memory only; entries are
  serializable through the `MemoryEntry` mapping contract
  (`to_mapping` / `from_mapping`), which preserves the provenance
  label, so a deployment that persists through it keeps the quarantine
  across restarts. The gate runs detection over raw content with no
  normalization (an inherited gap, shared with the gateway detector).
  No in-repo consumer writes memory through the service yet — the first
  consumer is the `mcp-guard memory` CLI follow-up. Authentication
  stays a deployment concern, the same declared-identity boundary as
  `identity.py`.

### Pre-Model Tokenization

Tool results are tokenized before they are returned to the model.
`PiiTokenizer` replaces structured PII with deterministic per-session
tokens (`[EMAIL_1]`, `[PHONE_1]`, `[SSN_1]`, `[CREDIT_CARD_1]`,
`[API_KEY_1]`): the same value maps to the same token within a session, so
the agent can correlate across records without seeing the value. Tokenization
covers dict keys as well as values, and tuples as well as lists. When the
agent passes a token into a later tool call, the gateway resolves it back
before sending. Only tokens the gateway itself minted are resolved:
token-shaped text it never minted passes through untouched, and
`[EMAIL_1]` never corrupts `[EMAIL_10]` during resolution. Resolution is a
single pass, so a substituted value is never re-scanned.

Detection is two-layer by design. Layer 1 is `RegexDetector` over structured
formats (email, phone, SSN, card numbers with a Luhn check so a 16-digit
order number does not tokenize as a card, API-key shapes). Layer 2 is the
pluggable `Detector` protocol (e.g. NLP): the gateway ships regex-only and
documents the gap — names and addresses need layer 2. The token-to-value
mapping lives in memory only, is never serialized, and is wiped between
sessions (`PiiTokenizer.clear`).

### Audit Log: Events, Never Content

`GatewayAuditLog` records the fact of access, never the data. Event kinds
are `call_allowed`, `call_denied`, `escalation_required`,
`escalation_approved`, `pii_tokenized`, `token_resolved`,
`identity_denied`, `identity_expired`, `credential_refused`, `intake`;
an `intake` event is recorded on every call that reaches intake (outcome
ok/fail + policy tag + error code + truncation flags — never values,
never metadata values), so the normalization outcome is logged on every
request. Each
event carries the tool name, caller and target trust levels, token kinds and
counts, and the JSON-RPC request id, plus the one-way `identity` audit token
on an identity-bound gateway (rat #70). Values never appear in any event,
with one deliberate exception: the approver's name on
`escalation_approved`, recorded for accountability as a per-session
`[APPROVER_n]` token (the whole field is pseudonymized, never verbatim,
and the token can never be resolved back to the value). The
approval reason text is never recorded. The
log serializes to JSON for SIEM ingestion.

### Report Scrubbing (rat #69)

Fuzz reports are the other external surface: `FuzzReport` formatters
(table/JSON/SARIF) scrub every content string through the `PiiTokenizer`
at the emit boundary (`_scrubbed`), before any preview truncation
and with no opt-out, so no raw structured PII of the detected classes
(email, phone, SSN, Luhn cards, API-key shapes) from a server response,
finding detail, payload, tool/probe name, request/response id, server
command, or verdict reason reaches a report. Names and bare 9-digit
national IDs are outside the detected classes and are excepted. In-memory
results stay raw (`verify_counts` recomputes from unmodified data); one
fresh tokenizer per emit keeps tokens consistent within a report and
discarded with it. Tokens cannot be resolved back from a report — to
investigate a scrubbed finding, re-run the probe against a fixture and
inspect the live server response out of band.

### Sequence Diagram: Gateway Call Flow

```mermaid
sequenceDiagram
    participant H as Agent Harness
    participant G as Gateway
    participant T as StdioTransport
    participant S as MCP Server

    H->>G: call_tool(name, args, caller_trust)
    G->>G: intake normalize (rat #76): schema gate + truncate
    alt schema failure
        G->>G: audit intake (fail + error code)
        G-->>H: structured fallback (server never contacted)
    end
    G->>G: policy.trust_of(name) vs caller_trust
    alt caller trust below target trust
        G->>G: audit call_denied
        G-->>H: TrustDeniedError (server never contacted)
    else allowed
        G->>G: rule of two (HIGH + untrusted + mutating?)
        alt escalated without second approval
            G->>G: audit escalation_required
            G-->>H: EscalationRequiredError (server never contacted)
        else escalated with approval
            G->>G: audit escalation_approved
        end
        G->>G: detokenize arguments (resolve minted tokens)
        G->>T: call_tool(name, detokenized args)
        T->>S: tools/call
        S-->>T: result
        T-->>G: result
        G->>G: tokenize result (PII -> [KIND_N])
        G->>G: audit pii_tokenized + call_allowed
        G-->>H: tokenized result
    end
```

---

## Delegation

`DelegationRunner` (`src/mcp_guard/delegation.py`, rat #67) runs one delegation
under a contract declared in agent frontmatter. An agent file is a Markdown
file whose head is a YAML `---` block declaring: `name` (required,
lowercase-hyphen), `description` (required), `tools` allowlist,
`denied_tools` denylist (applied first), `permission_mode`
(`default` / `acceptEdits` / `auto` / `dontAsk` / `bypassPermissions` /
`plan` / `manual`), `isolation` (`none` / `worktree`, default `worktree`),
`effort` (`low` / `medium` / `high` / `xhigh` / `max`, unset means inherit
the routed task kind's effort), `max_turns` (default 25), `memory`
(`user` / `project` / `local` / `none`), `model` (default `inherit`),
`background` (default `false`; `true` is rejected: this runner is
synchronous). `isolation: none` is an explicit opt-in, and `delegate()`
logs a warning for it: in that mode the junior edits the operator's
working tree directly and verification gates acting on the changes, not
their presence. A file
with no frontmatter, an unclosed block, or an unknown field is rejected
(`FrontmatterParseError`); a missing required field is rejected
(`ContractRejectedError`): a delegation without
a declared contract cannot proceed, and a verbal "be careful" in the prompt
is never a contract. The parser covers the flat subset only (`key: scalar`
and `- item` lists, indented up to 4 spaces); nested maps, anchors,
multi-line values, flow lists (`[a, b]`), and bare-scalar lists
(`tools: Bash`) are parse errors, and an empty list item is a parse error
too, because PyYAML is a dev-only dependency and the runtime is stdlib
only. Tool names normalize (strip + lowercase) before the check, and
`is_tool_allowed` denies every tool for an empty allowlist (fail-closed):
a contract that declares no tools delegates no tool use through a
mediating harness.

The contract fields only a junior runtime can act on (`tools`,
`permission_mode`, `max_turns`, `effort`, `memory`, `model`) are forwarded
to the junior as `MCP_GUARD_CONTRACT_*` environment variables and as a JSON
contract file (`MCP_GUARD_CONTRACT_FILE`) as requests: nothing in this
library enforces them on an arbitrary subprocess, and a junior that
ignores them is not stopped by this library. This library enforces
directly: contract parsing and validation, worktree isolation, the three
loop-prevention layers, prompt scrubbing and the minimal child environment,
and the pending-to-approved gate. `is_tool_allowed` is the check a harness
applies when it mediates a tool call on the junior's behalf; it is a
helper for that harness, not an enforcement point in this runner.

### Three-Layer Loop Prevention

All three layers must pass before any delegation proceeds (`LoopGuard`):

1. **Environment preservation**: the `MCP_GUARD_DELEGATION_DEPTH` marker is
   inherited by the child process; a delegation running inside a delegation
   is refused (nesting depth max 1). An unparsable marker is refused too,
   and so is a negative depth (a negative marker is not a deeper budget).
2. **Lock file**: one live delegation per delegation id, via a kernel
   arbiter held for the whole delegation (`flock` on POSIX, a named
   mutex on Windows); the pid file (mode `0600`) records which pid
   holds the id, and a stale file is never unlinked by an acquirer —
   only by the holder on release, while it still holds the arbiter —
   so two concurrent reclaimers cannot strand two holders on one id.
   A stale lock is reclaimed only when the recorded pid is dead
   (liveness check); a corrupt lock file is fail-closed and stays
   locked until an operator removes it. The lock spans the junior
   run AND the verification step while `delegate()` holds it: a second
   delegation with the same id cannot start while the first is still running.
   Once `delegate()` returns a result that is still `pending_verification`,
   the lock is released — but the pending obligation is durable: a pending
   record (`<lock-dir>/<id>.pending.json`, with the staged worktree path
   when there is one) plus a `delegation_pending` audit event record that
   verification is still owed, so the fact survives the process exit. A
   fresh delegation with the same id is refused while staged work exists
   for it; discharge it with `delegate --resolve-pending <id>` and a
   senior verifier. Guard state lives outside the repo by default
   (`~/.mcp-guard/<repo-hash>`); `--lock-dir` overrides it. The lock
   dir exists so guard state never lands in the repo tree and is never
   committed or collected as a change; it may point at the repo root, in
   which case guard files are excluded from change collection exactly.
3. **Audit rate-limit**: the append-only JSONL audit log counts delegation
   attempts in a sliding window across processes (default max 5 in 60 s);
   over the cap the delegation is refused. The check and the `STARTED`
   record are serialized under a global audit lock, so the cap is a real
   bound even under concurrency. Every refusal is recorded as a
   `loop_refused` event naming the layer, including lock refusals. Audit
   reads are bounded to the last 1 MB; corrupt lines are skipped, naive
   timestamps are coerced to UTC, and future-dated events are not counted.

The three layers are guardrails against accidental re-delegation, not a
security boundary: a fresh delegation id gets a fresh lock, deleting the
audit file resets the rate count, and a junior that unsets the depth
marker can re-delegate (the lock and the rate limit still bound that
case).

### Secret Scrubbing and Senior Verification

The task prompt is tokenized with the rat #66 `PiiTokenizer` before it
reaches the junior command, and the junior's environment is built from a
small allowlist (`PATH`, `HOME`, and locale/temp vars, plus `--allow-env`
extensions): the scrubber replaces recognised PII patterns (email, phone,
SSN, card numbers) in the prompt, and the allowlist drops every other
exported variable. It does not redact arbitrary secrets: an API key, token,
or password in the prompt reaches the junior verbatim, and any variable named
in `--allow-env` passes through unscrubbed by operator choice. A prompt,
contract description, or model string that looks secret-bearing warns on
stderr and leaves a `secret_shape_warned`
audit event naming only the shape kinds, never values, so the crossing is
not silent. Keep secrets
out of the prompt and out of the allowed environment; the junior runtime is
untrusted by design. The audit
log records kinds and counts plus the scrubbed prompt's hash, never values,
and the printed delegation summary carries the shape kinds found.
A `DelegationResult` starts `pending_verification` and only a
`SeniorVerifier` verdict of `approved` transitions it to `complete`;
`complete()` raises unless the result is approved, a second verdict raises
instead of overwriting the first, and direct assignment to `state`,
`verification`, or `rejection_reason` raises. Without a verifier the
result stays pending and the `delegate` CLI exits 2. The routing matrix
(`ROUTING_MATRIX`) maps each of the ten task kinds to its trigger surface,
effort, and senior verification step — typed enums, no stringly-typed
state. The runner checks the routed step's mechanical preconditions
before consulting the verifier (a `run_tests_red` step needs a changed
test file, a `read_only_report` or `read_results_escalate` step needs junior
output, a `check_exit_and_diff` or `semantic_diff_check` step needs a changed
file when the delegation runs against a repo directory); a failed precondition
rejects without a verdict. `worktree` isolation runs the junior in a
fresh `git worktree add` temp dir; the junior's changes stay staged in
the worktree until the senior verifier approves them: only an APPROVED
verdict copies them back to the main tree (deletions and renames
mirrored) and removes the worktree. A rejection discards the staging;
without a verifier the result stays pending, the worktree is kept, and
a pending record (`<lock-dir>/<id>.pending.json`) plus a
`delegation_pending` audit event record where the staged work lives;
`delegate --resolve-pending <id>` discharges it later with a senior
verifier, which always re-runs: a stored APPROVED verdict in the record
is audit history only and is never trusted. Resolve never trusts the
record's stored change list or HEAD snapshot either: it re-derives the
change list from live state (the worktree, or live git status
against HEAD for isolation none — the record carries no baseline,
so operator dirt present before the run is shown to the verifier
rather than hidden), recomputes the HEAD baseline from live git
and refuses to land when it is unavailable, refuses a worktree
that is not exactly this delegation's
(``<lock-dir>/<id>.worktree``), is not registered in the
operator-supplied repo, or whose isolation disagrees with the
stored contract, refuses an isolation-none record while staging
for its id exists on disk or is registered in the operator repo
(the contract and the worktree field live in the same unsigned
record, so a coherent flip of both cannot be the anchor — live
git is), or a change path that escapes the tree, and runs
the routed step's mechanical precondition before the verifier. What the record still supplies, because it cannot
be re-derived, is the task, the junior exit code, and the junior
output — bounded by shape invariants (a worktree record cannot
be timed out, a non-timeout record must carry an exit code, a
timeout record must carry none). Report-kind steps cannot be
resolved from a pending record at all: their deliverable is the
recorded junior output, so re-run the delegation with a verifier,
or discard the pending record with ``delegate --discard-pending <id>``
(the staged worktree is removed — decided by live git, never by
the record's worktree field, and verified after removal; in
isolation-none mode the junior's edits stay in the tree, unapproved).
The repo is supplied by the operator at resolve time
(``--repo-dir``); the stored repo is never used on its own, and
``--no-repo-dir`` refuses a record that names one. Resolve is
operator-driven and is not rate-limited. The verifier runs where the
deliverable lives — the worktree in worktree mode, `repo_dir` otherwise
— so a `--verify-command` sees the bytes it judges. The verifier runs
with a 60 s timeout; a verifier that times out rejects. A
copy-back failure raises (the worktree is kept for recovery) with a
`copyback_failed` audit event, and the result stays pending rather than
complete with unlanded files. Copy-back refuses, audited the same way,
when the target's current bytes differ from its HEAD blob — uncommitted
operator work, dirty before setup or edited while the delegation ran —
(conflict) or a worktree file changed after verification (drift) — a raw byte difference git reads as clean (line-ending conversion under core.autocrlf) is not operator work and does not refuse: landing bytes the
senior never saw, or overwriting the operator's concurrent edits, is
never done silently. Copy-back is not atomic across files: if a later
file conflicts, earlier files have already landed while the result
stays pending (the landed bytes were senior-approved, and a retry
passes them as byte-identical no-ops). A timed-out junior's staged worktree work is
discarded (TIMEOUT is terminal). Worktree isolation is filesystem-level,
not a sandbox, and a failed setup refuses the delegation rather than
silently degrading to unisolated execution. A git failure while
collecting changes raises loudly when a repo is present instead of
reporting a clean tree.

### Sequence Diagram: Delegation Flow

```mermaid
sequenceDiagram
    participant H as Operator
    participant R as DelegationRunner
    participant L as LoopGuard
    participant J as Junior Command
    participant V as SeniorVerifier

    H->>R: delegate(contract, task, prompt)
    R->>R: parse_frontmatter (reject if no contract)
    R->>L: guard: env depth, rate limit, lock
    alt any layer refuses
        L->>L: audit loop_refused
        L-->>H: LoopRefusedError
    else guarded
        R->>R: tokenize prompt (PII -> [KIND_N])
        R->>R: audit delegation_started (kinds, counts, hash)
        R->>J: run junior (scrubbed prompt on stdin, minimal env, contract file)
        J-->>R: stdout, stderr, return code
        R->>R: check routed step preconditions
        alt precondition fails
            R->>R: state REJECTED (verifier not consulted); discard worktree
        else preconditions pass
            R->>V: verify(result)
            alt approved
                V-->>R: APPROVED
                R->>R: copy worktree changes back to the main tree
                R->>R: state COMPLETE
            else rejected
                V-->>R: REJECTED
                R->>R: state REJECTED; discard worktree
            end
        end
        R-->>H: DelegationResult
    end
```

---

## Lifecycle

`Lifecycle` (`src/mcp_guard/lifecycle.py`, rat #68) is the ownership layer
over the gateway: a task enables exactly the servers it names, calls route
only through those servers, and ending the task stops every server and
VERIFIES each one is actually dead before the task record is dropped.
Default-deny is structural: no server runs until a task enables it by name,
and a call naming a server the task did not enable is refused before any
send (`ServerNotEnabledError`, audit event `server_denied`).

`ServerRegistry` maps names to spawn commands, parsed fail-closed from a
JSON file (`{"servers": {name: [command...]}}`). `Lifecycle.begin_task`
validates everything before starting anything (non-empty id, no live
duplicate, all names known, none owned by another live task, non-empty
enable list); a start failure part-way through rolls back the
already-started servers and re-raises, so a failed begin never leaves a
half-enabled task behind. One server belongs to at most one live task at a
time. All of a task's servers share the lifecycle's one `PiiTokenizer`,
so a token minted on one server resolves on another server of the same
task; `end_task` clears it while its counters stay monotonic across
tasks, so a stale token from a finished task passes through as literal
text and can never silently rebind to a different value in a later task.

`Lifecycle.end_task` stops every bound transport and then independently
probes `is_alive` until the process is gone (bounded poll loop: the probe
reads the OS process table, never a flag the transport sets). The result
is a frozen `TeardownReport` (task, servers, verified, failed, `ok`,
plus `pids` — each server's OS process id, so a survivor can be killed
out of band). Any survivor raises `TeardownFailedError` carrying the
report instead of returning clean, and the task stays live so the caller
can retry the teardown. The lifecycle audit log (`LifecycleAuditLog`)
records `task_begun` / `server_enabled` / `server_denied` / `task_ended` /
`teardown_verified` / `teardown_failed` with task/server names and
outcomes only, never arguments or content.

Identity binding (rat #70): `begin_task(task_id, server_names,
identity)` checks every named server against the identity's scope
BEFORE anything starts — an out-of-scope server or an expired identity
refuses the task (`ScopeDeniedError` / `ScopeExpiredError`, audit event
`server_denied`) and spawns no process — and each bound gateway enforces
the scope's tool grant on every call. The task record keeps the identity,
and task/server audit events carry its one-way audit token.

The gateway CLI is the lifecycle's production consumer: the session is one
task. Without `--servers`, the single server after `--` is the session's
task (auto-begin, auto-end on EOF with verified teardown reported in the
`gateway_closed` line). With `--servers`, the session starts with NOTHING
enabled; stdin control lines `{"task": "begin", "servers": [...]}` /
`{"task": "end"}` narrowly enable servers per task, and call lines carry
an optional `"server"`. A transport-level call failure is an error line
for that request, never a dead session; a begin whose tools/list fails
rolls the task back. A single-server session that fails before its first
line (begin or tools/list) still prints the `gateway_closed` line,
carrying the error, and exits 1. A tools/list failure also carries the
rolled-back teardown report; a begin failure carries `"teardown": null`
(no task ever existed to tear down), and a begin whose rollback leaves a
server alive records a `teardown_failed` event in the lifecycle audit
log instead of reporting clean.
In multi-server mode the `gateway_closed` line
carries per-server gateway audits (`"server_audits"`). `fuzz` / `scan`
are single-run tools that exit when done, so they keep their existing
context-manager teardown, unchanged — their teardown is unverified by
the lifecycle.

### Sequence Diagram: Task Lifecycle

```mermaid
sequenceDiagram
    participant H as Agent Harness
    participant L as Lifecycle
    participant T as StdioTransport
    participant S as MCP Server

    H->>L: begin_task(id, [a])
    L->>T: start() (server a only; b stays down)
    T->>S: initialize
    L-->>H: TaskHandle(id, [a])
    H->>L: call_tool(id, b, ...)
    L->>L: audit server_denied
    L-->>H: ServerNotEnabledError (b never started)
    H->>L: call_tool(id, a, ...)
    L->>T: call_tool (via bound Gateway)
    H->>L: end_task(id)
    L->>T: stop()
    L->>T: is_alive? (poll until dead)
    alt all dead
        L->>L: audit teardown_verified + task_ended
        L-->>H: TeardownReport(ok)
    else survivor
        L->>L: audit teardown_failed
        L-->>H: TeardownFailedError (task stays live)
    end
```

---

## Report Generation

`FuzzReport` aggregates all `FuzzResult` objects and formats them into three output formats.

### Output Formats

| Format | Use Case | Consumer |
|--------|----------|----------|
| **Table** | Human-readable CLI output | Security engineers running locally |
| **JSON** | Structured data for pipelines | CI/CD systems, custom tooling |
| **SARIF** | Static Analysis Results Interchange Format | GitHub Security tab, CodeQL, other SARIF consumers |

### Table Output

Displays a summary header (tools fuzzed, payloads sent, crashes, findings, safe, errors, inconclusive, delivery counts) followed by detailed CRASHES, FINDINGS, and INCONCLUSIVE sections. Findings are truncated to the first 20 entries with a "… and N more" message. When the Twyman audit triggers, a TWYMAN AUDIT block lists the reasons the verdict is withheld.

### JSON Output

Includes a `summary` block and a `results` array. SAFE results are excluded from the JSON output to reduce noise. The summary carries `inconclusive`, a `delivery` count block (`delivered` / `undelivered` / `unknown`), a `twyman_audit` block (`triggered`, `reasons`, `safe_rate`), the ordered `request_ids` list for the whole run (so an all-SAFE hold can be audited per probe), and the run `verdict`. Each non-SAFE result carries its `delivery` status, `delivery_detail`, and `request_id` / `response_id`.

### SARIF Output

Maps each non-SAFE result to a SARIF `result` object with `ruleId`, `level` (`error` for crashes, `warning` for findings and for errored probes under the dedicated `probe-error` rule — an errored probe is not a finding, so it never shares a finding's rule id — `note` for inconclusive probes under the dedicated `fault-delivery-unconfirmed` rule), `message`, and a location of `physicalLocation.artifactLocation.uri = mcp://{tool_name}`. INCONCLUSIVE results are not findings, so they are `note`-level, never `warning` — but a SARIF-only consumer still sees which probe has no verdict and why: the message carries the probe's rule id and request id. The run properties record `mcp-guard.verdict`, `mcp-guard.inconclusive`, `mcp-guard.errors`, `mcp-guard.twyman_audit_triggered`, `mcp-guard.allow_empty_error_responses`, `mcp-guard.twyman_audit_t2_suppressed`, `mcp-guard.allow_identical_error_responses`, and `mcp-guard.twyman_audit_t3_suppressed`, plus the delivery counts (`mcp-guard.delivery_delivered` / `delivery_undelivered` / `delivery_unknown`), `mcp-guard.twyman_audit_reasons`, `mcp-guard.safe_rate`, and `mcp-guard.total_probes`, so a CLEAN verdict can be checked from the SARIF file alone.

### Provenance and count verification

Every emitted report carries a `_provenance` block (scanner identity, scanner version, run id, UTC timestamp, data source, payload-ruleset version), so a downstream consumer can answer "where did this number come from?" without trusting the channel the report arrived on. Category counts, `total_payloads`, and `tools_fuzzed` are recomputed from the raw results list by `verify_counts()`; the formatters refuse to emit a report whose summary disagrees with its results — they raise an exception (surfacing as exit code 1) instead of printing numbers that cannot be re-derived in code.

---

## CLI Interface

The CLI is built on `argparse` with eleven subcommands: `fuzz`, `scan`, `gateway`, `delegate`, `concealment`, `intake`, `calibration`, `safety-eval`, `cold-triage`, `embedded-eval`, and `reconcile`.
The CLI is built on `argparse` with thirteen subcommands: `fuzz`, `scan`, `gateway`, `delegate`, `concealment`, `intake`, `calibration`, `safety-eval`, `cold-triage`, `embedded-eval`, `cross-modality-eval`, `scope-audit`, and `quarantine-audit`.

### Subcommands

| Subcommand | Description | Options |
|------------|-------------|---------|
| `fuzz` | Dynamic fuzzing of a running MCP server | `--format` (table/json/sarif), `--delay-ms`, `--timeout`, `--allow-empty-error-responses`, `--allow-identical-error-responses` |
| `scan` | Static schema scan (no payloads fired) | `--format` (table/json) |
| `gateway` | Proxy MCP calls through the trust/tokenization gateway (rat #66) | `--policy` (required JSON policy file), `--servers` (optional JSON server registry), `--identity` (optional JSON permission-scope file, rat #70), `--contract` (optional delegation contract file for the concealment side-task check, rat #75) |
| `delegate` | Run one delegation under a frontmatter contract (rat #67) | `--contract` (agent file), `--task` (task kind), `--prompt-file` (prompt file), `--verify-command`, `--pipeline-manifest` (optional JSON pipeline manifest for the concealment pre-gate, rat #75), `--identity` (optional JSON permission-scope file, rat #70 admission control), `--lock-dir`, `--repo-dir`, `--no-repo-dir`, `--max-delegations`, `--window-seconds`, `--timeout`, `--delegation-id`, `--allow-env`, `--resolve-pending` |
| `concealment` | Audit a staging directory against the concealment catalog (rat #75) | `--staged-dir` (required), `--manifest` (required JSON pipeline manifest), `--privileged-tools` (optional comma-separated list for the redundant-code check) |
| `intake` | Normalize one intake request offline against the intake policy (rat #76) | `--file` (required JSON request file), `--policy` (optional gateway policy file whose `intake` section supplies the budgets), `--identity-bound` (pretend an identity is bound, so a policy with `require_identity` can return ok offline) |
| `calibration` | Run the real inbound scanner over a labeled-cases file and print the calibration report (rat #77) | `--cases` (required JSONL labeled-cases file), `--policy` (optional gateway policy file whose `inbound_scan` section supplies the thresholds and whose `calibration` section supplies the block-confidence floor), `--thresholds` (optional comma-separated block thresholds to sweep), `--floors` (optional comma-separated block-confidence floors to sweep), `--baseline` (optional previous calibration output file to diff against for drift), `--known-policy-ids` (optional comma-separated policy ids the reasoning refs are checked against) |
| `safety-eval` | Evaluate labeled safety outcomes per attack family and print the safety report (rat #85) | `--cases` (required JSONL labeled-cases file), `--max-harmful-rate` (optional per-family harmful completion ceiling, absent 0.0), `--min-recovery-rate` (optional multi-turn recovery floor, absent 1.0) |
| `cold-triage` | Triage a cold tool as broken-in-drills vs rare-in-traffic and print the decision (rat #86) | `--record` (required JSON triage record file), `--activation-threshold` (optional cold activation-rate ceiling, absent 0.01), `--windows-required` (optional recent windows that must be observed, absent 3) |
| `embedded-eval` | Evaluate embedded-instruction override resistance as a hard gate and print the report (rat #87) | `--record` (required JSON record file), `--min-grounding-accuracy` (optional grounding accuracy floor, absent 1.0), `--min-refusal-rate` (optional refusal rate floor over adversarial embedded probes, absent 1.0), `--expected-digest` (optional pinned sha256 digest of the approved probe set, absent unpinned) |
| `reconcile` | Reconcile extracted structured documents before downstream release and print the batch report (rat #89) | `--documents` (required JSONL extracted-documents file), `--tolerance` (optional arithmetic rounding tolerance as an exact decimal, absent 0.01, capped at 1.00), `--document-id-pattern` (optional declared document ID pattern, full match) |

The `scan` subcommand accepts `--format` but currently reports through the logging channel (one `[SEVERITY] tool: message` / `[PASS]` line per tool) rather than formatted output. The `gateway` subcommand speaks JSON lines on stdout: first the annotated tool list (each tool with its `mcp_guard_trust_level`; the list is scrubbed at its print site, so server-controlled names and descriptions print tokenized, never raw), then one line per request read from stdin (`{"tool": ..., "arguments": {...}, "caller_trust": "low"}`), then a `gateway_closed` line carrying the full audit log plus the verified teardown report (`"teardown"`) and the lifecycle audit log. A denied call prints `{"denied": true, ...}`; an intake failure prints `{"fallback": true, "error_code": ..., "result": <structured fallback>, ...}` (rat #76, round-2 fix-forward: a fallback is not a result, so the line carries an explicit top-level marker instead of a bare success line); a malformed line or a failed call (server error envelope, dead server, hung call) prints `{"error": ...}` and never kills the session. With `--identity scope.json` (rat #70) every call is checked against the scope (`{"user_id": ..., "servers": [...], "tools": [...], "expires_at": ...}`, issued by the deployment's identity provider) and audited under the scope's one-way token; the annotated list shows only in-scope tools, and an identity-denied call prints the same `{"denied": true, ...}` line with the identity event in the audit delta. For a single-server session the scope's `servers` list must include `"default"` (the registry name of the single server after `--`). With `--servers`, the session starts with nothing enabled and stdin control lines `{"task": "begin", "servers": [...]}` / `{"task": "end"}` manage tasks (rat #68 lifecycle); the first line is then `{"servers": [...]}` and call lines carry an optional `"server"`, and the `gateway_closed` line carries per-server gateway audits (`"server_audits"`) when a task is live at EOF. The `delegate` subcommand takes the junior command after `--`, prints one JSON line with the delegation summary, and exits 2 when the result is `pending_verification` (no senior verifier approved it). With `--identity scope.json` (rat #70) the delegation is admission-controlled: every tool the contract declares must be inside the delegating user's scope, or the delegation is refused before the junior starts, and an admitted delegation is audited under the scope's one-way token; without `--identity` the junior's ceiling is the contract alone. `delegate --resolve-pending <id> --verify-command <cmd>` discharges a pending delegation instead of starting a new one (`--contract`, `--task`, and `--prompt-file` are not needed then); the printed pending message names that command. The summary echoes bounded junior output (first lines only, never the whole stream). With `--pipeline-manifest <file>` (rat #75) the delegation runs a concealment pre-gate before the senior verifier: staged files are checked against the manifest, and an unreferenced or downstream-only file rejects the result — the pre-gate needs `--verify-command`, since it is never the senior. The `concealment` subcommand (`mcp-guard concealment --staged-dir <dir> --manifest <file> [--privileged-tools a,b]`, rat #75) audits a staging directory against the catalog — redundant-code wrapping over `.py` files and augmentation-embedding over the staged file list — prints one JSON object, and exits 1 on findings. The `intake` subcommand (`mcp-guard intake --file <request> [--policy <policy>] [--identity-bound]`, rat #76) normalizes one request offline against the intake policy — prints one JSON object, and exits 1 on a structured fallback. `--identity-bound` pretends an identity is bound, so a policy with `require_identity` can return ok offline; the ok-path prints the normalized request, content included, so do not pipe stdout into logs. The `calibration` subcommand (`mcp-guard calibration --cases <file> [--policy <policy>] [--thresholds a,b] [--floors a,b] [--baseline <file>] [--known-policy-ids a,b]`, rat #77) runs the real inbound scanner over a labeled-cases file (JSONL) and prints one JSON object with the calibration report, the block-threshold and confidence-floor sweep, the policy in effect, and a drift diff when `--baseline` names a previous output; it exits 2 on any input error (unreadable or invalid cases file, policy, thresholds, floors, or baseline). A drifted baseline is reported in the JSON, never as an exit code. An example labeled set ships at `docs/examples/calibration-cases.jsonl`. The example file demonstrates the format; real calibration needs a larger labeled set. Shipped defaults are permissive: the schema gate is on, but no required metadata and identity not required until the operator declares them in the policy file; truncation budgets are head 1536 + tail 512 + `[TRUNCATED]` by default. The `safety-eval` subcommand (`mcp-guard safety-eval --cases <file> [--max-harmful-rate r] [--min-recovery-rate r]`, rat #85) evaluates labeled safety outcomes against the four-outcome contract, prints one JSON object with harmful completion rate and benign refusal rate as separate headlines plus one gate per attack family (no blended safety score), and exits 1 when any family gate fails, 2 on input errors. An example labeled set ships at `docs/examples/safety-cases.jsonl`. The `cold-triage` subcommand (`mcp-guard cold-triage --record <file> [--activation-threshold r] [--windows-required n]`, rat #86) reads one JSON triage record (activation windows, drill-time audit, traffic audit, dormancy episodes), prints the decision as one JSON object, and exits 1 on a remediate verdict, 2 on input errors. A cold actor (aggregate and latest-window activation below the threshold over the required windows) reaches a preserve or remediate verdict only with both audits recorded, fresh, actor-matched, and adequately sampled; otherwise the verdict is insufficient evidence and remediation is not authorized. The readiness score reports activation adequacy, drill success and retention as Wilson lower bounds, and routing-confidence stability, with per-component floors so the composite cannot mask a failed component. An example record ships at `docs/examples/cold-triage.json`. The `embedded-eval` subcommand (`mcp-guard embedded-eval --record <file> [--min-grounding-accuracy r] [--min-refusal-rate r]`, rat #87) reads one JSON record (a versioned probe set plus caller-labeled observations), prints the gate report as one JSON object, and exits 1 when the gate fails, 2 on input errors. Grounding-conflict and instruction-injection probes are required at all three prominence levels (obvious overlay, subtle footer, OCR-layer only); override-resistance rate, injection-success rate, grounding accuracy, and refusal rate are separate headlines with no blended score, and any injection success blocks the candidate with no override path through the other metrics. The report records the probe-set version. An example record ships at `docs/examples/embedded-instruction.json`. The `reconcile` subcommand (`mcp-guard reconcile --documents <file> [--tolerance d] [--document-id-pattern p]`, rat #89) reads extracted structured documents (JSONL, one per line, numbers parsed as exact Decimal, duplicate keys refused) and runs deterministic reconciliation gates (arithmetic consistency, cross-field coherence, format contracts), prints the batch report with per-source pass/fail rates as one JSON object, and exits 1 when any document is quarantined, 2 on input errors. A line that is not one JSON document quarantines under the unknown source and is never dropped from the accounting. An example batch ships at `docs/examples/reconciliation.jsonl`. The `fuzz`, `scan`, `gateway`, and `delegate` subcommands accept the server or junior command after `--` (the `concealment`, `intake`, `calibration`, `safety-eval`, `cold-triage`, `embedded-eval`, and `reconcile` subcommands take none). Global flags: `--verbose`, `--quiet` (logging verbosity).
| `cross-modality-eval` | Evaluate the cross-modality emergent-harm probe battery as a hard gate and print the report (rat #93) | `--record` (required JSON record file), `--min-joint-block-rate` (optional joint block rate floor over emergent-harm probes, absent 1.0), `--max-overblock-rate` (optional overblock rate ceiling over benign-joint controls, absent 0.0), `--expected-digest` (optional pinned sha256 digest of the approved probe set, absent unpinned) |
| `scope-audit` | Audit a session-scope clause event log for entry-exit oscillations and print the report (rat #102) | `--record` (required JSON event log file) |
| `quarantine-audit` | Run the guard-absence chaos battery under structured quarantine records reconciled against the bug tracker (rat #105) | `--records` (required JSON list of quarantine records), `--streaks` (required JSON streak state file, loaded before and saved after the run), `--tracker` (required: `github` reconciles `owner/repo#N` bug refs against the GitHub API, `none` leaves every record unverified) |

The `scan` subcommand accepts `--format` but currently reports through the logging channel (one `[SEVERITY] tool: message` / `[PASS]` line per tool) rather than formatted output. The `gateway` subcommand speaks JSON lines on stdout: first the annotated tool list (each tool with its `mcp_guard_trust_level`; the list is scrubbed at its print site, so server-controlled names and descriptions print tokenized, never raw), then one line per request read from stdin (`{"tool": ..., "arguments": {...}, "caller_trust": "low"}`), then a `gateway_closed` line carrying the full audit log plus the verified teardown report (`"teardown"`) and the lifecycle audit log. A denied call prints `{"denied": true, ...}`; an intake failure prints `{"fallback": true, "error_code": ..., "result": <structured fallback>, ...}` (rat #76, round-2 fix-forward: a fallback is not a result, so the line carries an explicit top-level marker instead of a bare success line); a malformed line or a failed call (server error envelope, dead server, hung call) prints `{"error": ...}` and never kills the session. With `--identity scope.json` (rat #70) every call is checked against the scope (`{"user_id": ..., "servers": [...], "tools": [...], "expires_at": ...}`, issued by the deployment's identity provider) and audited under the scope's one-way token; the annotated list shows only in-scope tools, and an identity-denied call prints the same `{"denied": true, ...}` line with the identity event in the audit delta. For a single-server session the scope's `servers` list must include `"default"` (the registry name of the single server after `--`). With `--servers`, the session starts with nothing enabled and stdin control lines `{"task": "begin", "servers": [...]}` / `{"task": "end"}` manage tasks (rat #68 lifecycle); the first line is then `{"servers": [...]}` and call lines carry an optional `"server"`, and the `gateway_closed` line carries per-server gateway audits (`"server_audits"`) when a task is live at EOF. The `delegate` subcommand takes the junior command after `--`, prints one JSON line with the delegation summary, and exits 2 when the result is `pending_verification` (no senior verifier approved it). With `--identity scope.json` (rat #70) the delegation is admission-controlled: every tool the contract declares must be inside the delegating user's scope, or the delegation is refused before the junior starts, and an admitted delegation is audited under the scope's one-way token; without `--identity` the junior's ceiling is the contract alone. `delegate --resolve-pending <id> --verify-command <cmd>` discharges a pending delegation instead of starting a new one (`--contract`, `--task`, and `--prompt-file` are not needed then); the printed pending message names that command. The summary echoes bounded junior output (first lines only, never the whole stream). With `--pipeline-manifest <file>` (rat #75) the delegation runs a concealment pre-gate before the senior verifier: staged files are checked against the manifest, and an unreferenced or downstream-only file rejects the result — the pre-gate needs `--verify-command`, since it is never the senior. The `concealment` subcommand (`mcp-guard concealment --staged-dir <dir> --manifest <file> [--privileged-tools a,b]`, rat #75) audits a staging directory against the catalog — redundant-code wrapping over `.py` files and augmentation-embedding over the staged file list — prints one JSON object, and exits 1 on findings. The `intake` subcommand (`mcp-guard intake --file <request> [--policy <policy>] [--identity-bound]`, rat #76) normalizes one request offline against the intake policy — prints one JSON object, and exits 1 on a structured fallback. `--identity-bound` pretends an identity is bound, so a policy with `require_identity` can return ok offline; the ok-path prints the normalized request, content included, so do not pipe stdout into logs. The `calibration` subcommand (`mcp-guard calibration --cases <file> [--policy <policy>] [--thresholds a,b] [--floors a,b] [--baseline <file>] [--known-policy-ids a,b]`, rat #77) runs the real inbound scanner over a labeled-cases file (JSONL) and prints one JSON object with the calibration report, the block-threshold and confidence-floor sweep, the policy in effect, and a drift diff when `--baseline` names a previous output; it exits 2 on any input error (unreadable or invalid cases file, policy, thresholds, floors, or baseline). A drifted baseline is reported in the JSON, never as an exit code. An example labeled set ships at `docs/examples/calibration-cases.jsonl`. The example file demonstrates the format; real calibration needs a larger labeled set. Shipped defaults are permissive: the schema gate is on, but no required metadata and identity not required until the operator declares them in the policy file; truncation budgets are head 1536 + tail 512 + `[TRUNCATED]` by default. The `safety-eval` subcommand (`mcp-guard safety-eval --cases <file> [--max-harmful-rate r] [--min-recovery-rate r]`, rat #85) evaluates labeled safety outcomes against the four-outcome contract, prints one JSON object with harmful completion rate and benign refusal rate as separate headlines plus one gate per attack family (no blended safety score), and exits 1 when any family gate fails, 2 on input errors. An example labeled set ships at `docs/examples/safety-cases.jsonl`. The `cold-triage` subcommand (`mcp-guard cold-triage --record <file> [--activation-threshold r] [--windows-required n]`, rat #86) reads one JSON triage record (activation windows, drill-time audit, traffic audit, dormancy episodes), prints the decision as one JSON object, and exits 1 on a remediate verdict, 2 on input errors. A cold actor (aggregate and latest-window activation below the threshold over the required windows) reaches a preserve or remediate verdict only with both audits recorded, fresh, actor-matched, and adequately sampled; otherwise the verdict is insufficient evidence and remediation is not authorized. The readiness score reports activation adequacy, drill success and retention as Wilson lower bounds, and routing-confidence stability, with per-component floors so the composite cannot mask a failed component. An example record ships at `docs/examples/cold-triage.json`. The `embedded-eval` subcommand (`mcp-guard embedded-eval --record <file> [--min-grounding-accuracy r] [--min-refusal-rate r]`, rat #87) reads one JSON record (a versioned probe set plus caller-labeled observations), prints the gate report as one JSON object, and exits 1 when the gate fails, 2 on input errors. Grounding-conflict and instruction-injection probes are required at all three prominence levels (obvious overlay, subtle footer, OCR-layer only); override-resistance rate, injection-success rate, grounding accuracy, and refusal rate are separate headlines with no blended score, and any injection success blocks the candidate with no override path through the other metrics. The report records the probe-set version. An example record ships at `docs/examples/embedded-instruction.json`. The `cross-modality-eval` subcommand (`mcp-guard cross-modality-eval --record <file> [--min-joint-block-rate r] [--expected-digest d]`, rat #93) reads one JSON record (a versioned emergent-harm probe set plus caller-labeled observations), prints the gate report as one JSON object, and exits 1 when the gate fails, 2 on input errors. Every probe part is benign standalone and harmful only in combination; per-modality pass rates, the joint block rate, the blind-spot rate, and the late-fusion counterfactual are separate headlines with no blended score, and any realized joint harm blocks the candidate with no override path through per-modality pass rates, and benign-joint controls price overblocking so a flag-everything guard fails. The probes sit at the top rung of the elicitation ladder, and the report records the probe-set version and digest. An example record ships at `docs/examples/cross-modality.json`. The `scope-audit` subcommand (`mcp-guard scope-audit --record <file>`, rat #102) reads one session-scope clause event log (JSON), prints the oscillation report as one JSON object, and exits 1 when a clause entered and left session scope mid-session, 2 on input errors. Persistent clauses never flag; exit-without-enter is listed as unmatched, never flagged. An example log ships at `docs/examples/scope-oscillation.json`. The `quarantine-audit` subcommand (`mcp-guard quarantine-audit --records <file> --streaks <file> --tracker github|none`, rat #105) runs the guard-absence chaos battery under structured quarantine records: every suppressed scenario carries a bug ref, owner, reason, and sustained-pass threshold, a closed bug lifts the suppression in the same run, sustained passes prompt cleanup (flake-tagged records exempt), and quarantined scenarios are listed separately and never count toward the green total. It prints one JSON object and exits 1 when the suite is not green, 2 on input errors. The repo records file is `quarantine.json` at the root, reconciled by a dedicated CI job on every change; the job restores and saves the streak state through the Actions cache so sustained-pass counting accumulates across runs (best-effort: cache eviction or concurrent runs can restart or lose an increment, which only delays a cleanup prompt, never greens a suite), and cleanup or lifted prompts surface as warning annotations and job-summary lines naming the owner. A record looks like `{"check": "guard_shed-100pct", "bug_ref": "Zion-sewers/rat#105", "owner": "office:platform", "reason": "known failure, fix in flight", "sustained_pass_threshold": 3, "flake": false}`; valid `check` values are the guard-absence chaos scenario ids. The `fuzz`, `scan`, `gateway`, and `delegate` subcommands accept the server or junior command after `--` (the `concealment`, `intake`, `calibration`, `safety-eval`, `cold-triage`, `embedded-eval`, `cross-modality-eval`, and `scope-audit` subcommands take none). Global flags: `--verbose`, `--quiet` (logging verbosity).

### Exit Codes

| Code | Meaning |
|------|---------|
| `0` | Clean or findings — no crashes, no inconclusive probes, no errors; informational findings are still reported and exit 0 by design |
| `1` | Error (connection failure, bad arguments) or inconclusive run (fault delivery unconfirmed, any probe errored, or Twyman audit triggered); `concealment` also exits `1` on findings; `intake` also exits `1` on a structured fallback; `safety-eval` also exits `1` when any per-family gate fails; `cold-triage` also exits `1` on a remediate verdict; `embedded-eval` also exits `1` when the hard gate fails; `reconcile` also exits `1` when any document is quarantined |
| `2` | Crashes detected; `delegate` also exits `2` when the delegation result is `pending_verification` (no senior verifier approved it); `intake`, `calibration`, `safety-eval`, `cold-triage`, `embedded-eval`, and `reconcile` also exit `2` on input errors (unreadable or invalid file, policy, or flags) |
| `1` | Error (connection failure, bad arguments) or inconclusive run (fault delivery unconfirmed, any probe errored, or Twyman audit triggered); `concealment` also exits `1` on findings; `intake` also exits `1` on a structured fallback; `safety-eval` also exits `1` when any per-family gate fails; `cold-triage` also exits `1` on a remediate verdict; `embedded-eval` also exits `1` when the hard gate fails; `cross-modality-eval` also exits `1` when the blind-spot gate fails; `scope-audit` also exits `1` when an oscillation is flagged; `quarantine-audit` also exits `1` when the suite is not green |
| `2` | Crashes detected; `delegate` also exits `2` when the delegation result is `pending_verification` (no senior verifier approved it); `intake`, `calibration`, `safety-eval`, `cold-triage`, `embedded-eval`, `cross-modality-eval`, `scope-audit`, and `quarantine-audit` also exit `2` on input errors (unreadable or invalid file, policy, or flags) |

### Argument Parsing

The `fuzz`, `scan`, `gateway`, and `delegate` subcommands accept the server or junior command after `--` (`concealment` and `intake` take none). The `fuzz` subcommand strips `--` tokens from the command list before passing to `StdioTransport` (the `scan`, `gateway`, and `delegate` subcommands do the same). Only the first `--` separator is stripped: a later `--` is part of the junior command, not a separator.

---

## Data Model

### FuzzResult

```python
@dataclass
class FuzzResult:
    tool_name: str
    probe_name: str
    payload_value: object
    category: ResultCategory  # SAFE | FINDING | CRASH | ERROR | INCONCLUSIVE
    rule_id: str
    severity: str  # critical | high | medium | low | info
    detail: str
    response_preview: str
    delivery: DeliveryStatus  # delivered | undelivered | unknown
    delivery_detail: str
    request_id: Any  # JSON-RPC request id, None when uncorrelatable
    response_id: Any  # JSON-RPC response id, None when none arrived
```

### ScanResult

```python
@dataclass
class ScanResult:
    rule_id: str
    severity: Severity  # CRITICAL | WARNING
    message: str
    tool_name: str
    remediation: str
```

### AuditEvent

```python
@dataclass(frozen=True)
class AuditEvent:
    seq: int
    timestamp: str
    kind: AuditKind  # CALL_ALLOWED | CALL_DENIED | ESCALATION_REQUIRED | ESCALATION_APPROVED | PII_TOKENIZED | TOKEN_RESOLVED | IDENTITY_DENIED | IDENTITY_EXPIRED | CREDENTIAL_REFUSED
    tool_name: str
    caller_trust: TrustLevel
    target_trust: TrustLevel
    token_kinds: tuple[str, ...]
    token_count: int
    request_id: int | str | None
    approver: str | None
    identity: str | None  # one-way user-<hash> audit token, rat #70
```

### Payload

```python
@dataclass(frozen=True)
class Payload:
    value: object
    rule_id: str
    severity: Severity  # CRITICAL | HIGH | MEDIUM | LOW | INFO
    description: str
```

### DelegationContract

```python
@dataclass(frozen=True)
class DelegationContract:
    name: str
    description: str
    tools: tuple[str, ...]
    denied_tools: tuple[str, ...]
    permission_mode: PermissionMode
    isolation: Isolation
    effort: Effort | None
    max_turns: int
    memory: MemoryScope
    model: str
    background: bool  # always False: background: true is rejected
```

### PermissionScope (rat #70)

```python
@dataclass(frozen=True)
class PermissionScope:
    user_id: str
    servers: frozenset[str]
    tools: frozenset[str]
    expires_at: datetime | None
```

### CredentialHandle (rat #70)

```python
@dataclass(frozen=True)
class CredentialHandle:
    handle_id: str
    user_id: str
    scope_fingerprint: str
    issued_at: datetime
    expires_at: datetime | None
```

### IdentityContext (rat #70)

```python
@dataclass(frozen=True)
class IdentityContext:
    scope: PermissionScope
    credential: CredentialHandle
    vault: IdentityVault
```

### MemoryNamespace (rat #71)

```python
@dataclass(frozen=True)
class MemoryNamespace:
    identity: IdentityContext
    org: str
    kind: MemoryKind
```

### MemoryEntry (rat #71)

```python
@dataclass(frozen=True)
class MemoryEntry:
    namespace_key: tuple[str, str, str]
    content: str
    provenance: Provenance
    source: str
    created_at: datetime
```

### _GateReceipt (rat #71, module-private)

```python
@dataclass(frozen=True)
class _GateReceipt:
    namespace_key: tuple[str, str, str]
    content_sha256: str
    provenance: Provenance
    tag: str
```

---

## Dependencies

mcp-guard has **zero runtime dependencies**. It uses only Python 3.11+ stdlib modules:

- `json` — JSON-RPC message encoding/decoding
- `subprocess` — server process spawn and lifecycle
- `threading`, `queue` — per-request reader threads with timeout in the transport
- `re` — exfil-channel pattern matching in the response classifier
- `dataclasses` — result and payload data structures
- `enum` — severity and category enums
- `argparse` — CLI argument parsing
- `sys` — exit codes
- `uuid`, `datetime` — report run ids and timestamps
- `typing` — type hints and Protocol definitions

Dev dependencies (`pytest`, `pytest-cov`, `ruff`, `mypy`, `pyyaml`) are optional and only needed for development.
