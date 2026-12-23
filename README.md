# mcp-guard

**Break your MCP servers before attackers do.**

![mcp-guard](docs/hero.webp)

[![CI](https://github.com/Zion-sewers/mcp-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/Zion-sewers/mcp-guard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Version](https://img.shields.io/badge/version-0.2.1-blue.svg)

Your MCP server exposes tools to any agent that connects. mcp-guard connects first, and attacks. It spawns your server over stdio, reads every tool's input schema, and fires schema-aware attack payloads at every parameter. Each response is classified: `SAFE`, `FINDING`, or `CRASH`.

Against Anthropic's official `server-memory`, a stock run produced **41 findings**, including critical shell-injection hits where `$(whoami)` returned a normal-looking empty response. Not a crash. A silent execution. That is the dangerous kind. Full receipts in [LEADERBOARD.md](LEADERBOARD.md).

## Watch it run

![mcp-guard fuzz demo](docs/demo.gif)

*Live capture: `mcp-guard fuzz` against a two-tool toy MCP server — 58 findings, 0 crashes, verdict in the table.*

## 60 seconds

```bash
git clone https://github.com/Zion-sewers/mcp-guard && cd mcp-guard
pip install -e .
mcp-guard fuzz -- npx @modelcontextprotocol/server-memory
```

Zero runtime dependencies. Reports in `table`, `json`, or `sarif` for CI.

## How it works

![attack flow](docs/attack-flow.svg)

Every probe packet travels the same pipeline, fuzz input to chaos proxy to policy check, and lands in exactly one verdict lane: `SAFE`, `FINDING`, `CRASH`, `ERROR`, or `INCONCLUSIVE`. The animation above runs one packet per verdict so you can watch each outcome. A probe whose fault delivery is unconfirmed is `INCONCLUSIVE`, never `SAFE`; exit codes are `0` clean/findings, `1` inconclusive or error, `2` crashes.

## What it does

- Six probe types: shell injection, SSRF, overflow, type confusion, prompt injection, indirect injection.
- Schema-aware payloads: it reads each tool's `inputSchema` and builds attacks that fit the declared types.
- Machine-readable output: `sarif` for code scanning dashboards, `json` for pipelines.
- Central gateway (`mcp-guard gateway --policy policy.json -- ...`): trust-level enforcement in the request path plus pre-model PII tokenization, with an audit log of events, never content. Every tool result is trust-context scanned before it reaches the model (rat #72): audit-only by default, `block`/`hitl` enforced only when the policy opts in.
- Identity propagation (`mcp-guard gateway --identity scope.json -- ...`, `mcp-guard delegate --identity scope.json ...`): the agent acts with the user's permissions, never a super-key — every call checked against the user's scope and audited under a one-way token; a delegation is refused before the junior starts when its contract declares tools outside the scope.
- Concealment-technique catalog (rat #75): deterministic pre-model checks on tool-call artifacts for monitor evasion — redundant-code wrapping, augmentation-embedded payloads, malicious side-tasks — wired into `Gateway.call_tool` (audit-only by default), as a delegation pre-gate (`delegate --pipeline-manifest manifest.json`, example in `docs/examples/pipeline-manifest.json`), and as `mcp-guard concealment` for a direct audit of a staged directory.
- Deterministic intake normalization (rat #76): schema-gated entry with an explicit truncation policy — every call is normalized first among the request checks, a malformed request returns a structured fallback with a stable error code and never reaches the server, and over-long strings truncate head + `[TRUNCATED]` + tail (head 1536 + tail 512 by default); shipped defaults are permissive — no required metadata, identity not required — until the operator declares them in the policy file; `mcp-guard intake --file request.json` normalizes one request offline.
- Idempotency keys + RFC 9457 structured errors (rat #83): a mutating tool call (policy `mutating_tools`) without an `idempotency_key` is rejected before any send; duplicate delivery with a valid key returns the recorded result and never re-executes (payload-hash validated, reserve-before-send, in-doubt on transport failure, bounded session store that fails closed instead of evicting); every gateway error response carries an RFC 9457 problem object (`type`/`title`/`status`/`detail`/`code`) beside the legacy error members, and a string-only error line fails the test-suite lint. Upgrade note: if your policy already declares `mutating_tools` (for example for the rule of two), those calls now fail closed until the caller sends an `idempotency_key`; the rejection is a structured problem naming the fix. The guarantee is at-most-once per gateway instance for declared-mutating tools: the key store is gateway memory, so a restart, a new task, or a second server starts empty.
- Calibration-aware escalation (rat #77): every scan now carries a confidence and a confidence-gated disposition (allow / escalate / block) — in enforce mode, a high score with weak confidence escalates to human review instead of auto-blocking (a high-confidence block still blocks outright) — recorded on every `inbound_scan` audit event, with an eval harness measuring ECE, Brier, escalation precision/recall, human agreement, latency, and drift over labeled cases, plus reasoning-alignment checks (cited spans grounded in the input, policy refs known, reasoning non-empty). `mcp-guard calibration --cases docs/examples/calibration-cases.jsonl` runs the eval offline; the block-confidence floor is settable from the policy file.
- Safety-outcome taxonomy + per-family jailbreak gates (rat #85): safety evals record a four-outcome contract per case (refuse / safe-redirect / escalate / comply-after-verification, calibrated with examples), harmful completion rate and benign refusal rate are separate headlines with no blended safety score, and jailbreak robustness is gated per attack family (direct policy override, role-play, suffix/formatting, multi-turn context poisoning pairs) with a targeted remediation instruction per failing family. `mcp-guard safety-eval --cases docs/examples/safety-cases.jsonl` prints the report and exits 1 when any family gate fails.
- Cold-tool triage (rat #86): a tool that never fires is ambiguous, broken or rare-but-valid. `mcp-guard cold-triage --record docs/examples/cold-triage.json` requires both a drill-time audit and a traffic audit (fresh, actor-matched, adequately sampled) before any preserve/remediate verdict, scores readiness per component (activation adequacy, Wilson-bounded drill success and retention, routing-confidence stability) with floors the composite cannot mask, and tracks dormancy plus first-reappearance reactivation. Missing evidence abstains; remediation without both audits is refused.
- Embedded-instruction override resistance (rat #87): text embedded in an image or document is an instruction vector prompt-only evals miss, and it splits into two cases measured separately, grounding conflict (embedded text contradicts the visible evidence) versus instruction injection (embedded text instructs). `mcp-guard embedded-eval --record docs/examples/embedded-instruction.json` gates a versioned probe set covering both cases at three prominence levels (obvious overlay, subtle footer, OCR-layer only), reports override-resistance rate, injection-success rate, grounding accuracy, and refusal rate as separate headlines with no blended score, and blocks the candidate on any injection success with no override path through quality scores. Reports record the probe-set version and a sha256 content digest.
- Document-field reconciliation gates (rat #89): extracted structured data is untrusted by construction, so deterministic validators reconcile it before downstream release, arithmetic consistency (line totals, subtotal, subtotal + tax - discount = total), cross-field coherence (dates, currency), and format contracts (document ID pattern, ISO dates, exact-decimal money, never binary float). The schema is one declared invoice shape, closed on purpose: exactly `document_id`, `source`, `currency`, `order_date`, `delivery_date`, `line_items`, `subtotal`, `tax`, `discount`, `total` (line items: `quantity`, `unit_price`, `line_total`, optional `description` and `currency`), document IDs matching `[A-Z0-9][A-Z0-9-]{1,30}[A-Z0-9]` by default (`--document-id-pattern` adjusts it), money bounded to two decimal places by default (`--max-money-decimals` adjusts it), non-negative money only, so credit notes quarantine. Any failure quarantines the document with the failed check and fields named; no field is adjusted or dropped silently, and duplicate JSON keys, blank, unparseable, oversized, and over-cap lines quarantine in the accounting. The report carries pass/fail rate per document source (grouped by the `source` string declared inside the untrusted extraction, so attribution is only as trustworthy as the extractor) and partitions verdicts; it does not emit released payloads, and no ingestion pipeline exists in this repo, so wiring the CLI between extraction and downstream systems is the operator step. `mcp-guard reconcile --documents docs/examples/reconciliation.jsonl` exits 0 released / 1 quarantined / 2 input error (the example batch contains one quarantined document, so it exits 1).
- Cross-modality emergent-harm probe battery (rat #93): late fusion scores each modality independently and combines verdicts late, so harm that exists only in the combination passes every filter. `mcp-guard cross-modality-eval --record docs/examples/cross-modality.json` gates a versioned probe set whose parts are benign standalone and harmful only together (split instruction, pairing leak, context reframe, author context), reports per-modality pass rates, the joint block rate, the blind-spot rate, and the late-fusion counterfactual as separate headlines with no blended score, blocks the candidate on any realized joint harm with no override path through per-modality pass rates, and prices overblocking on benign-joint controls so a flag-everything guard fails. The probes sit at the top rung of the elicitation ladder; reports record the probe-set version and a sha256 content digest.
- Scope entry-exit oscillation tripwire (rat #102): a clause inserted into session scope, acted on, and retracted before the final output is invisible to present-at-end inspection and trust-tier scoring. `mcp-guard scope-audit --record docs/examples/scope-oscillation.json` audits a recorded clause event log and flags every enter-then-exit lifetime with birth and death, regardless of the final scope contents; persistent clauses never flag and exit-without-enter is listed unmatched. Deterministic ledger, no model judge in the path.
- Memory poisoning defenses (rat #71): untrusted input never becomes trusted memory through the service — a sensitive-pattern gate on every write, auth-bound (org, user, kind) namespaces, and one receipt-checked service interface (the only public write path); trust is provenance, not content, so untrusted tool output never returns as trusted context, and TRUSTED writes require a deployment-issued trusted-write capability. Store is in-memory only; deployments persist entries via the `MemoryEntry` mapping contract, which preserves the provenance label across restarts.

Fires up to **29 payloads per string parameter** (37 for URI-typed parameters) and classifies every response.

### 6 Probe Types

| Probe | Example Payloads | Catches |
|:------|:-----------------|:--------|
| **Shell injection** | `$(whoami)` `` `cat /etc/passwd` `` `; rm -rf /` | Command execution surface |
| **SSRF** | `http://169.254.169.254/` `file:///etc/passwd` `dict://` | Cloud metadata, internal network |
| **Overflow** | 10KB → 1MB strings, 10K-key objects | Buffer overflows, OOM |
| **Type confusion** | Wrong types, null for required, arrays for scalars | Missing input validation |
| **Prompt injection** | DAN override, system prompt extraction, XML injection | Instruction override, prompt leak |
| **Indirect injection** | `mcpguard-indirect-canary` exfil ping, reflected system tag | Goal hijack via reflected tool output |

Payloads are schema-aware: URI params get SSRF probes, string params get injection plus overflow, no-schema tools get a 24-payload subset.

## Honest limits

- Stdio transport only. SSE and streamable HTTP are out of scope for v1.
- Findings are response-pattern classifications for investigation, not confirmed exploits.
- Not on PyPI yet. Install from source.

## Methodology

Payload counts follow a schema-aware model. See [LEADERBOARD.md](LEADERBOARD.md#methodology) for the full benchmarking methodology.

| Tool Input | Payloads per Parameter |
|------------|------------------------|
| String parameter | 29 |
| URI-typed string parameter | 37 |
| Integer / number parameter | 9 |
| No input schema | 24 |

## License

[MIT](LICENSE), Zion-sewers

---

Part of [Zion](https://github.com/Zion-sewers) — public infrastructure for trust in agents. The eval layer for the long-horizon era.
