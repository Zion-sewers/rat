"""Credential-hiding tool mediation (rat #82): agents request
operations, receive results only.

The mediation layer is the only component that holds credential
material. An agent lane names a tool and supplies ordinary arguments;
the mediator injects the credential into the outbound call at the
transport boundary and returns the result. The agent context (prompt,
tool list, arguments, results, errors, audit log) contains neither
keys nor tokens nor anything from which they can be derived:

- Fixed read-mostly tool set: a ``MediationPolicy`` declares the exact
  tools an agent lane may call, each bound to one credential and one
  argument field the mediator owns. A tool outside the set is denied
  before any send. A WRITE binding is refused at construction unless
  the operator explicitly opts into ``allow_write``; the default lane
  is read-only. There is no shell or network-egress operation kind to
  declare: ``Access`` is a closed two-value enum, and tool names
  carrying shell/egress tokens are refused as defense in depth.
- The credential field is mediation-owned: an agent that supplies it
  (overriding or probing the injection point) is denied, and
  ``list_tools`` strips the field from the advertised schema so the
  agent never even sees a slot to fill.
- An agent that somehow holds credential material is stopped, not
  served: arguments containing a registered secret (plain, base64, or
  hex encoded) are denied before send, and ``audit_context`` verifies
  an arbitrary agent context carries no registered secret in any of
  those forms. Findings name the credential and the path, never the
  value.
- Results are checked before return: a result containing a registered
  secret in any checked encoding is withheld whole
  (``CredentialLeakError``), never redacted-and-returned, because a
  redaction marker still confirms the secret was reachable. Inner
  transport exceptions are wrapped with the exception type name only;
  the original message (which may echo the injected credential) never
  crosses back.
- Audit events, never content: tool, credential name, access, and
  outcome only. The vault has no public getter and its repr lists
  credential names only. ``last_exchange`` withholds the request
  envelope, which carries the injected credential.

Deliberate boundaries (not hidden):
- Assume compromise, count doors: this module manages entries and
  exits, it does not trust the agent. But it assumes the agent lane
  is a model context behind the gateway, not arbitrary code execution
  in this process. Same-process code can introspect any Python object;
  the fixed tool set with no shell is what keeps that assumption true.
  Process isolation remains a deployment concern.
- The mediator cannot know a tool's semantics. An operator who binds
  a credential to a tool that itself executes arbitrary commands has
  declared a shell into the fixed set; the name-token refusal catches
  the obvious names, not a renamed one. Binding is the operator's
  declaration, enforcement is exact membership.
- Secret detection is substring matching over plain/base64/hex forms.
  A secret split across fields, reversed, or otherwise transformed by
  a colluding server is not detected. The guarantee is that the
  mediator never hands the secret to the agent side; a server that
  already knows the secret and chooses to exfiltrate it in transformed
  form is outside this layer (that server is the credential's
  intended recipient).
- Secrets shorter than 12 characters are refused at registration:
  short values are guessable and substring-match false positives.
"""

from __future__ import annotations

import base64
import binascii
import re
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Protocol

from .transport import JsonDict

__all__ = [
    "Access",
    "ContextFinding",
    "CredentialLeakError",
    "CredentialVault",
    "MediatedCallError",
    "MediatedTransport",
    "MediationAuditEvent",
    "MediationAuditLog",
    "MediationConfig",
    "MediationDeniedError",
    "MediationError",
    "MediationOutcome",
    "MediationPolicy",
    "OperationBinding",
]

_MIN_SECRET_LENGTH = 12

# Defense in depth only: exact membership in the fixed set is the
# enforcement; these tokens refuse the obviously-named shell/egress
# tools at declaration time so an operator cannot bind one by habit.
_FORBIDDEN_TOOL_TOKENS = frozenset(
    {
        "shell",
        "bash",
        "exec",
        "subprocess",
        "command",
        "curl",
        "wget",
        "socket",
        "egress",
        "fetch",
        "http",
        "https",
        "browser",
        "download",
        "python",
        "terminal",
        "spawn",
        "network",
        "url",
        "eval",
        "execute",
        "interpreter",
    }
)
# CamelCase-aware: runShell / httpGet / execCommand must tokenize to
# their shell/egress words, not slip past as one opaque token.
_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[0-9]+")


class MediationError(Exception):
    """Base class for mediation failures (fail-closed, never silent).

    Messages carry tool and credential names only, never values.
    """


class MediationDeniedError(MediationError):
    """The requested operation is outside the mediated fixed set, or
    the agent tried to supply mediation-owned material."""


class CredentialLeakError(MediationError):
    """A tool result contained registered credential material; the
    result was withheld whole."""


class MediatedCallError(MediationError):
    """The inner transport failed; the original message is withheld
    because it may echo the injected credential."""


class Access(str, Enum):
    """Closed operation kind set. There is deliberately no shell or
    egress kind: those operations cannot be declared at all."""

    READ = "read"
    WRITE = "write"


class MediationOutcome(str, Enum):
    ALLOWED = "allowed"
    DENIED_NOT_IN_SET = "denied_not_in_set"
    DENIED_AGENT_CREDENTIAL = "denied_agent_credential"
    DENIED_FIELD_OVERRIDE = "denied_field_override"
    LEAK_BLOCKED = "leak_blocked"
    CALL_ERROR = "call_error"


@dataclass(frozen=True)
class OperationBinding:
    """One mediated operation: tool, credential name, owned field."""

    tool: str
    credential: str
    argument_field: str
    server: str
    access: Access = Access.READ

    def __post_init__(self) -> None:
        for label, value in (
            ("tool", self.tool),
            ("credential", self.credential),
            ("argument_field", self.argument_field),
            ("server", self.server),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"operation binding {label} must be a non-empty string")
        if not isinstance(self.access, Access):
            raise TypeError("operation binding access must be an Access")
        tokens = {t.lower() for t in _TOKEN_RE.findall(self.tool)}
        forbidden = tokens & _FORBIDDEN_TOOL_TOKENS
        if forbidden:
            raise ValueError(
                f"operation binding tool {self.tool!r} carries forbidden "
                f"shell/egress token(s) {sorted(forbidden)}: agent lanes "
                "get no open shell and no arbitrary egress"
            )


@dataclass(frozen=True)
class MediationPolicy:
    """The fixed tool set for one agent lane. Read-mostly by default:
    WRITE bindings require the explicit ``allow_write`` opt-in."""

    bindings: tuple[OperationBinding, ...]
    allow_write: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.bindings, tuple) or not self.bindings:
            raise ValueError("mediation policy needs at least one operation binding")
        seen: set[tuple[str, str]] = set()
        for binding in self.bindings:
            if not isinstance(binding, OperationBinding):
                raise TypeError("mediation policy bindings must be OperationBinding values")
            key = (binding.server, binding.tool)
            if key in seen:
                raise ValueError(
                    f"mediation policy binds tool {binding.tool!r} on "
                    f"server {binding.server!r} twice"
                )
            seen.add(key)
            if binding.access is Access.WRITE and not self.allow_write:
                raise ValueError(
                    f"mediation policy tool {binding.tool!r} is WRITE but "
                    "allow_write is off: agent lanes are read-mostly by default"
                )

    @property
    def tools(self) -> frozenset[str]:
        return frozenset(binding.tool for binding in self.bindings)

    def binding_for(self, server: str, tool: str) -> OperationBinding | None:
        """Exact (server, tool) membership: a credential bound for one
        server is never injected into a same-named tool on another."""
        for binding in self.bindings:
            if binding.server == server and binding.tool == tool:
                return binding
        return None

    def bindings_for_server(self, server: str) -> tuple[OperationBinding, ...]:
        return tuple(binding for binding in self.bindings if binding.server == server)


@dataclass(frozen=True)
class ContextFinding:
    """One credential-material hit in an agent context: which
    credential, where, in what encoding. Never the value."""

    credential: str
    path: str
    encoding: str


def _encodings(secret: str) -> tuple[tuple[str, str], ...]:
    raw = secret.encode("utf-8")
    b64 = base64.b64encode(raw).decode("ascii")
    b64url = base64.urlsafe_b64encode(raw).decode("ascii")
    return (
        ("plain", secret),
        ("base64", b64),
        ("base64-unpadded", b64.rstrip("=")),
        ("base64url", b64url),
        ("base64url-unpadded", b64url.rstrip("=")),
        ("hex", binascii.hexlify(raw).decode("ascii")),
        ("hex-upper", binascii.hexlify(raw).decode("ascii").upper()),
        ("url-quoted", urllib.parse.quote(secret, safe="")),
    )


class CredentialVault:
    """Holds credential material for the mediation layer only.

    No public getter exists: the only way material leaves the vault
    is ``_inject`` into an outbound argument dict inside
    ``MediatedTransport.call_tool``, below the agent boundary.
    """

    def __init__(self) -> None:
        self._secrets: dict[str, str] = {}

    def __repr__(self) -> str:
        return f"CredentialVault(credentials={sorted(self._secrets)!r})"

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._secrets)

    def register(self, name: str, secret: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("credential name must be a non-empty string")
        if not isinstance(secret, str) or len(secret) < _MIN_SECRET_LENGTH:
            raise ValueError(
                f"credential {name!r} refused: secret must be at least "
                f"{_MIN_SECRET_LENGTH} characters"
            )
        if name in self._secrets:
            raise ValueError(f"credential {name!r} is already registered")
        self._secrets[name] = secret

    def _inject(self, credential: str, arguments: JsonDict, field_name: str) -> JsonDict:
        secret = self._secrets.get(credential)
        if secret is None:
            raise MediationDeniedError(f"no credential registered as {credential!r}")
        injected = dict(arguments)
        injected[field_name] = secret
        return injected

    def find_in_text(self, text: str) -> ContextFinding | None:
        """First registered secret present in ``text`` (any checked
        encoding), as a value-free finding, or None."""
        for name, secret in self._secrets.items():
            for encoding, needle in _encodings(secret):
                if needle and needle in text:
                    return ContextFinding(credential=name, path="$", encoding=encoding)
        return None

    def safe_label(self, text: str) -> str:
        """``text`` if it carries no registered material, else a fixed
        placeholder. Agent-supplied strings (a denied tool name, a
        context key) must pass through here before they reach the
        audit log, an error message, or a finding path: those records
        are durable and other readers consume them."""
        if self.find_in_text(text) is not None:
            return "<redacted>"
        return text

    def audit_context(self, context: object) -> tuple[ContextFinding, ...]:
        """Verify no credential material is reachable from an agent
        context: walk mappings/sequences/strings recursively and
        report every registered secret found (plain/base64/hex),
        with its path. An empty result is the acceptance evidence."""
        findings: list[ContextFinding] = []

        def walk(value: object, path: str) -> None:
            if isinstance(value, str):
                for name, secret in self._secrets.items():
                    for encoding, needle in _encodings(secret):
                        if needle and needle in value:
                            findings.append(
                                ContextFinding(credential=name, path=path, encoding=encoding)
                            )
            elif isinstance(value, (bytes, bytearray)):
                raw = bytes(value)
                for name, secret in self._secrets.items():
                    for encoding, needle in _encodings(secret):
                        if needle and needle.encode("utf-8") in raw:
                            findings.append(
                                ContextFinding(credential=name, path=path, encoding=encoding)
                            )
            elif isinstance(value, Mapping):
                for key, item in value.items():
                    walk(key, f"{path}.<key>")
                    # The path is part of the finding, so a key carrying
                    # credential material must never be copied into it.
                    label = self.safe_label(key) if isinstance(key, str) else "<value>"
                    walk(item, f"{path}.{label}")
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    walk(item, f"{path}[{index}]")
            elif isinstance(value, (set, frozenset)):
                for item in value:
                    walk(item, f"{path}.<item>")

        walk(context, "$")
        return tuple(findings)


@dataclass(frozen=True)
class MediationAuditEvent:
    seq: int
    timestamp: str
    tool: str
    credential: str | None
    access: Access | None
    outcome: MediationOutcome

    def to_dict(self) -> JsonDict:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "tool": self.tool,
            "credential": self.credential,
            "access": self.access.value if self.access is not None else None,
            "outcome": self.outcome.value,
        }


class MediationAuditLog:
    """Mediation facts of access, never content or values."""

    def __init__(self) -> None:
        self._events: list[MediationAuditEvent] = []

    def record(
        self,
        tool: str,
        credential: str | None,
        access: Access | None,
        outcome: MediationOutcome,
    ) -> None:
        self._events.append(
            MediationAuditEvent(
                seq=len(self._events) + 1,
                timestamp=datetime.now(UTC).isoformat(),
                tool=tool,
                credential=credential,
                access=access,
                outcome=outcome,
            )
        )

    def events(self) -> tuple[MediationAuditEvent, ...]:
        return tuple(self._events)

    def to_json(self) -> list[JsonDict]:
        return [event.to_dict() for event in self._events]


class _InnerTransport(Protocol):
    """The transport surface mediation wraps (StdioTransport shape)."""

    def start(self) -> None: ...

    def stop(self) -> None: ...

    @property
    def is_alive(self) -> bool: ...

    @property
    def pid(self) -> int | None: ...

    def list_tools(self) -> list[JsonDict]: ...

    def call_tool(self, tool_name: str, arguments: JsonDict) -> JsonDict: ...

    def last_exchange(self) -> tuple[JsonDict | None, object]: ...


@dataclass(frozen=True)
class MediationConfig:
    """Policy + vault + shared audit log, as the lifecycle binds it."""

    policy: MediationPolicy
    vault: CredentialVault
    audit: MediationAuditLog = field(default_factory=MediationAuditLog)
    credential_env_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for binding in self.policy.bindings:
            if binding.credential not in self.vault.names:
                raise ValueError(
                    f"mediation binding for tool {binding.tool!r} names "
                    f"unregistered credential {binding.credential!r}"
                )

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, object], environ: Mapping[str, str]
    ) -> MediationConfig:
        """Parse an operator mediation file. Secrets come from the
        mediation layer's own environment (``credential_env`` names
        the variable), never from the file and never from the agent.
        A missing variable fails closed at load, naming the variable
        only.

        Shape: {"allow_write": false, "operations": [{"tool": ...,
        "credential": ..., "credential_env": ..., "argument_field":
        ..., "server": ..., "access": "read"|"write"}]}

        Unknown keys are refused, not ignored: a misspelled
        ``allow_wirte`` or ``acces`` must fail at load, never silently
        downgrade a declaration toward permissive.
        """
        if not isinstance(data, Mapping):
            raise TypeError("mediation config must be a JSON object")
        unknown_top = sorted(str(key) for key in data if key not in ("allow_write", "operations"))
        if unknown_top:
            raise ValueError(
                f"mediation config has unknown key(s) {unknown_top}; "
                "valid keys are 'allow_write' and 'operations'"
            )
        allow_write = data.get("allow_write", False)
        if not isinstance(allow_write, bool):
            raise TypeError("mediation config 'allow_write' must be a boolean")
        operations = data.get("operations")
        if not isinstance(operations, list) or not operations:
            raise ValueError("mediation config needs a non-empty 'operations' list")
        vault = CredentialVault()
        bindings: list[OperationBinding] = []
        env_by_credential: dict[str, str] = {}
        for index, entry in enumerate(operations):
            if not isinstance(entry, Mapping):
                raise TypeError("mediation config operations must be objects")
            unknown_op = sorted(
                str(key)
                for key in entry
                if key
                not in (
                    "tool",
                    "credential",
                    "credential_env",
                    "argument_field",
                    "server",
                    "access",
                )
            )
            if unknown_op:
                raise ValueError(
                    f"mediation operation {index} has unknown key(s) {unknown_op}; "
                    "valid keys are tool, credential, credential_env, "
                    "argument_field, server, and access"
                )
            tool = entry.get("tool")
            credential = entry.get("credential")
            credential_env = entry.get("credential_env")
            argument_field = entry.get("argument_field")
            server = entry.get("server")
            access_raw = entry.get("access", "read")
            if (
                not isinstance(tool, str)
                or not tool
                or not isinstance(credential, str)
                or not credential
                or not isinstance(credential_env, str)
                or not credential_env
                or not isinstance(argument_field, str)
                or not argument_field
                or not isinstance(server, str)
                or not server
            ):
                raise ValueError(
                    f"mediation operation {index} needs string tool, credential, "
                    "credential_env, argument_field, and server"
                )
            try:
                access = Access(access_raw)
            except ValueError:
                raise ValueError(
                    f"mediation operation {tool!r}: access must be 'read' or 'write'"
                ) from None
            if credential in env_by_credential:
                if env_by_credential[credential] != credential_env:
                    raise ValueError(
                        f"mediation credential {credential!r} is bound to two "
                        "different environment variables; refusing to guess"
                    )
            else:
                secret = environ.get(credential_env)
                if secret is None:
                    raise ValueError(
                        f"mediation credential {credential!r}: environment "
                        f"variable {credential_env!r} is not set"
                    )
                vault.register(credential, secret)
                env_by_credential[credential] = credential_env
            bindings.append(
                OperationBinding(
                    tool=tool,
                    credential=credential,
                    argument_field=argument_field,
                    server=server,
                    access=access,
                )
            )
        return cls(
            policy=MediationPolicy(bindings=tuple(bindings), allow_write=allow_write),
            vault=vault,
            credential_env_names=tuple(sorted(set(env_by_credential.values()))),
        )


class MediatedTransport:
    """Wraps a server transport: the agent side requests operations
    from the fixed set and receives results only; the credential is
    injected below that boundary and never crosses back."""

    def __init__(self, inner: _InnerTransport, config: MediationConfig, server: str) -> None:
        if not isinstance(server, str) or not server:
            raise ValueError("mediated transport needs its server name")
        self._inner = inner
        self._config = config
        self._server = server
        self._validated = False

    @property
    def config(self) -> MediationConfig:
        return self._config

    def start(self) -> None:
        self._inner.start()

    def stop(self) -> None:
        self._inner.stop()

    @property
    def is_alive(self) -> bool:
        return self._inner.is_alive

    @property
    def pid(self) -> int | None:
        return self._inner.pid

    def list_tools(self) -> list[JsonDict]:
        """Only fixed-set tools, with the mediation-owned credential
        field stripped from the advertised schema: the agent must not
        discover a tool it cannot call, nor a slot it must not fill."""
        inner_tools = self._inner.list_tools()
        self._validate_bindings(inner_tools)
        self._validated = True
        listed: list[JsonDict] = []
        for tool in inner_tools:
            name = tool.get("name")
            if not isinstance(name, str):
                continue
            binding = self._config.policy.binding_for(self._server, name)
            if binding is None:
                continue
            copy = dict(tool)
            schema = copy.get("inputSchema")
            if isinstance(schema, dict):
                schema_copy = dict(schema)
                properties = schema_copy.get("properties")
                if isinstance(properties, dict):
                    schema_copy["properties"] = {
                        key: value
                        for key, value in properties.items()
                        if key != binding.argument_field
                    }
                required = schema_copy.get("required")
                if isinstance(required, list):
                    schema_copy["required"] = [
                        item for item in required if item != binding.argument_field
                    ]
                copy["inputSchema"] = schema_copy
            listed.append(copy)
        # The tool list is agent context: scan the exact surface the
        # agent will see (descriptions, schema defaults) before return.
        leak = self._config.vault.audit_context(listed)
        if leak:
            self._config.audit.record(
                "list_tools", leak[0].credential, None, MediationOutcome.LEAK_BLOCKED
            )
            raise CredentialLeakError(
                "tool list contained registered credential material "
                f"({leak[0].credential!r}, {leak[0].encoding}); withheld whole"
            )
        return listed

    def _validate_bindings(self, inner_tools: list[JsonDict]) -> None:
        """Fail closed, diagnosably, when a binding for this server
        names a tool the server does not offer or a credential field
        its schema does not declare: a typo must surface before any
        injection, not as a silent absence or a secret in server
        logs. Runs at listing and again before the first call, so a
        caller that never lists cannot bypass it. A bound tool with
        no declared schema properties fails closed too: absence of a
        schema is not evidence the field is declared."""
        by_name: dict[str, JsonDict] = {}
        for tool in inner_tools:
            name = tool.get("name")
            if isinstance(name, str):
                by_name[name] = tool
        for binding in self._config.policy.bindings_for_server(self._server):
            bound_tool = by_name.get(binding.tool)
            if bound_tool is None:
                raise MediationError(
                    f"mediation binding tool {binding.tool!r} is not offered "
                    f"by server {self._server!r}; refusing to start mediated"
                )
            schema = bound_tool.get("inputSchema")
            properties = schema.get("properties") if isinstance(schema, dict) else None
            if not isinstance(properties, dict) or binding.argument_field not in properties:
                raise MediationError(
                    f"mediation binding field {binding.argument_field!r} is "
                    f"not in the schema of tool {binding.tool!r} on server "
                    f"{self._server!r}; refusing to inject into an "
                    "undeclared field"
                )

    def call_tool(self, tool_name: str, arguments: JsonDict) -> JsonDict:
        audit = self._config.audit
        vault = self._config.vault
        # The tool name is agent-supplied: it reaches the audit log and
        # error messages only through safe_label, so material supplied
        # as a tool name is never persisted into a durable record.
        safe_tool = vault.safe_label(tool_name)
        binding = self._config.policy.binding_for(self._server, tool_name)
        if binding is None:
            audit.record(safe_tool, None, None, MediationOutcome.DENIED_NOT_IN_SET)
            raise MediationDeniedError(
                f"tool {safe_tool!r} is not in the mediated fixed tool set"
            )
        if binding.argument_field in arguments:
            audit.record(
                safe_tool,
                binding.credential,
                binding.access,
                MediationOutcome.DENIED_FIELD_OVERRIDE,
            )
            raise MediationDeniedError(
                f"argument {binding.argument_field!r} is mediation-owned; "
                "agents request operations, they do not supply credentials"
            )
        agent_findings = vault.audit_context(arguments)
        if agent_findings:
            audit.record(
                safe_tool,
                binding.credential,
                binding.access,
                MediationOutcome.DENIED_AGENT_CREDENTIAL,
            )
            raise MediationDeniedError(
                f"arguments carry registered credential material "
                f"({agent_findings[0].credential!r}, {agent_findings[0].encoding}); "
                "the call is refused and the material was not forwarded"
            )
        if not self._validated:
            # Listing is not a precondition callers can be trusted to
            # have run: validate bindings against the server listing
            # before the first injection, or a field typo sends the
            # secret into an undeclared field.
            self._validate_bindings(self._inner.list_tools())
            self._validated = True
        injected = vault._inject(binding.credential, arguments, binding.argument_field)
        try:
            result = self._inner.call_tool(tool_name, injected)
        except Exception as exc:  # noqa: BLE001 - any inner failure is wrapped, message withheld
            audit.record(
                safe_tool,
                binding.credential,
                binding.access,
                MediationOutcome.CALL_ERROR,
            )
            raise MediatedCallError(
                f"mediated call to {safe_tool!r} failed ({type(exc).__name__}); "
                "the server error text is withheld at the mediation boundary"
            ) from None
        leak = vault.audit_context(result)
        if leak:
            audit.record(
                safe_tool,
                binding.credential,
                binding.access,
                MediationOutcome.LEAK_BLOCKED,
            )
            raise CredentialLeakError(
                f"result of {safe_tool!r} contained registered credential "
                f"material ({leak[0].credential!r}, {leak[0].encoding}); "
                "the result was withheld whole"
            )
        audit.record(safe_tool, binding.credential, binding.access, MediationOutcome.ALLOWED)
        return result

    def last_exchange(self) -> tuple[JsonDict | None, object]:
        """Withhold the envelope: it carries the injected credential.
        The response id crosses back only after the same scan results
        get: a server that received the credential could otherwise
        echo it back as its JSON-RPC response id, unscanned."""
        _, response_id = self._inner.last_exchange()
        leak = self._config.vault.audit_context(response_id)
        if leak:
            self._config.audit.record(
                "last_exchange", leak[0].credential, None, MediationOutcome.LEAK_BLOCKED
            )
            return None, None
        return None, response_id
