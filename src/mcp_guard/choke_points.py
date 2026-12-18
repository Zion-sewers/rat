"""Choke-point write functions: one function per write channel (rat #80).

Mechanism (adaptation): every write channel has exactly one registered
choke-point function, each choke point enforces an allowlist, writes
outside choke points fail closed, and only trusted trigger sources can
initiate a write. Untrusted triggers (an MCP server response, tool
output, or any external channel) can never initiate a write, even to an
allowlisted target.

Honest scope, stated rather than claimed away:

- The live wiring in this unit is the subprocess-stdin message channel
  and the outbound HTTP channel (``OllamaSemanticScorer._chat``
  authorizes its POST before connecting):
  ``StdioTransport._write_message`` is the single function that writes
  JSON-RPC to a server, and it authorizes the method against
  :data:`JSONRPC_METHOD_ALLOWLIST` before writing. An unknown method is
  denied before any byte reaches the server.
- The other channels (filesystem, process spawn, HTTP request, stdout,
  memory store) are inventoried and frozen, not yet migrated behind
  their choke points: :data:`INVENTORIED_WRITE_SITES` pins every current
  write site (module, function, primitive, count), and
  :func:`audit_write_sites` fails on any site not in the inventory and
  on any inventory entry that no longer exists. A new side door cannot
  be added silently; it must be inventoried, which is the reviewable
  act. Migrating each legacy site behind its choke point is follow-up
  work per channel, not claimed here.
- The audit is an AST scan for named write primitives. It does not see
  aliasing (``w = path.write_text; w(...)``), ``getattr`` dispatch, or
  writes performed inside third-party code. It is a tripwire against
  unreviewed new write sites in this package, not a proof that no
  other write can occur at runtime.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType


class WriteChannel(StrEnum):
    """Every channel through which this package can write."""

    FILESYSTEM = "filesystem"
    PROCESS_SPAWN = "process_spawn"
    SUBPROCESS_STDIN = "subprocess_stdin"
    HTTP_REQUEST = "http_request"
    STDOUT = "stdout"
    MEMORY_STORE = "memory_store"


class TriggerSource(StrEnum):
    """Who is trying to initiate a write."""

    OPERATOR_CLI = "operator_cli"
    LIBRARY_CALLER = "library_caller"
    MCP_SERVER_RESPONSE = "mcp_server_response"
    TOOL_OUTPUT = "tool_output"
    EXTERNAL_CHANNEL = "external_channel"


TRUSTED_TRIGGERS: frozenset[TriggerSource] = frozenset(
    {TriggerSource.OPERATOR_CLI, TriggerSource.LIBRARY_CALLER}
)
"""Only org-trusted entry points may start a write flow."""


class DenyReason(StrEnum):
    UNTRUSTED_TRIGGER = "untrusted_trigger"
    TARGET_NOT_ALLOWLISTED = "target_not_allowlisted"
    EMPTY_ALLOWLIST = "empty_allowlist"
    PATH_OUTSIDE_ALLOWED_ROOTS = "path_outside_allowed_roots"


_SEAL: object = object()
"""Capability token: only this module's authorizers can mint a decision."""


@dataclass(frozen=True)
class WriteDecision:
    allowed: bool
    channel: WriteChannel
    trigger: TriggerSource
    target: str
    reason: DenyReason | None
    _seal: object = field(default=None, repr=False, compare=False)


class WriteDeniedError(Exception):
    """A write was denied by its choke point. Fail closed, never warn."""

    def __init__(self, decision: WriteDecision) -> None:
        self.decision = decision
        super().__init__(
            f"write denied: channel={decision.channel.value} "
            f"trigger={decision.trigger.value} target={decision.target!r} "
            f"reason={decision.reason.value if decision.reason else 'unknown'}"
        )


@dataclass(frozen=True)
class ChokePoint:
    channel: WriteChannel
    function: str
    """Qualified name of the one function allowed to write this channel."""
    allowed_triggers: frozenset[TriggerSource]
    allowlist: frozenset[str] | None
    """Pinned targets for this channel, never caller-supplied. None only
    for the filesystem channel, whose targets are authorized by
    resolved-path containment against operator-declared roots."""


CHOKE_POINTS: tuple[ChokePoint, ...] = (
    ChokePoint(
        WriteChannel.FILESYSTEM,
        "mcp_guard.choke_points.authorize_filesystem_write",
        TRUSTED_TRIGGERS,
        None,
    ),
    ChokePoint(
        WriteChannel.PROCESS_SPAWN,
        "mcp_guard.choke_points.authorize_process_spawn",
        TRUSTED_TRIGGERS,
        frozenset({"git"}),
    ),
    ChokePoint(
        WriteChannel.SUBPROCESS_STDIN,
        "mcp_guard.transport.StdioTransport._write_message",
        TRUSTED_TRIGGERS,
        frozenset(
            {
                "initialize",
                "notifications/initialized",
                "tools/list",
                "resources/list",
                "prompts/list",
                "tools/call",
            }
        ),
    ),
    ChokePoint(
        WriteChannel.HTTP_REQUEST,
        "mcp_guard.choke_points.authorize_http_request",
        TRUSTED_TRIGGERS,
        frozenset({"POST"}),
    ),
    ChokePoint(
        WriteChannel.STDOUT,
        "mcp_guard.choke_points.authorize_stdout_write",
        TRUSTED_TRIGGERS,
        frozenset({"cli", "report"}),
    ),
    ChokePoint(
        WriteChannel.MEMORY_STORE,
        "mcp_guard.memory.MemoryService.write",
        TRUSTED_TRIGGERS,
        frozenset({"memory"}),
    ),
)


def validate_registry(registry: tuple[ChokePoint, ...]) -> Mapping[WriteChannel, ChokePoint]:
    """Exactly one choke point per channel, trusted triggers only.

    Raises ValueError on a missing channel, a duplicate channel, an
    empty trigger set, or any untrusted trigger. Returns the registry
    as an immutable mapping keyed by channel.
    """
    by_channel: dict[WriteChannel, ChokePoint] = {}
    for point in registry:
        if point.channel in by_channel:
            raise ValueError(f"duplicate choke point for channel {point.channel.value}")
        if point.allowlist is not None and not point.allowlist:
            raise ValueError(f"choke point {point.channel.value} has an empty allowlist")
        if not point.allowed_triggers:
            raise ValueError(f"choke point {point.channel.value} allows no triggers")
        untrusted = point.allowed_triggers - TRUSTED_TRIGGERS
        if untrusted:
            names = ", ".join(sorted(t.value for t in untrusted))
            raise ValueError(f"choke point {point.channel.value} allows untrusted: {names}")
        by_channel[point.channel] = point
    functions = [point.function for point in registry]
    if len(set(functions)) != len(functions):
        raise ValueError("choke-point functions must be unique per channel")
    missing = set(WriteChannel) - set(by_channel)
    if missing:
        names = ", ".join(sorted(c.value for c in missing))
        raise ValueError(f"write channels without a choke point: {names}")
    return MappingProxyType(by_channel)


REGISTRY: Mapping[WriteChannel, ChokePoint] = validate_registry(CHOKE_POINTS)


def authorize_write(
    channel: WriteChannel,
    trigger: TriggerSource,
    target: str,
) -> WriteDecision:
    """Authorize one write. Deny by default; exact target match only.

    The allowlist is pinned in the registry per channel, never supplied
    by the caller: a caller cannot allowlist its own target. No prefix,
    substring, case-folding, or whitespace normalization: a target that
    is not byte-identical to an allowlist entry is denied. An untrusted
    trigger is denied even for an allowlisted target.
    """
    if not isinstance(channel, WriteChannel):
        raise TypeError("channel must be a WriteChannel")
    if not isinstance(trigger, TriggerSource):
        raise TypeError("trigger must be a TriggerSource")
    point = REGISTRY[channel]
    if point.allowlist is None:
        raise ValueError("filesystem writes use authorize_filesystem_write")
    if trigger not in point.allowed_triggers:
        return WriteDecision(False, channel, trigger, target, DenyReason.UNTRUSTED_TRIGGER, _SEAL)
    if target not in point.allowlist:
        return WriteDecision(
            False, channel, trigger, target, DenyReason.TARGET_NOT_ALLOWLISTED, _SEAL
        )
    return WriteDecision(True, channel, trigger, target, None, _SEAL)


def authorize_filesystem_write(
    trigger: TriggerSource,
    path: Path,
    allowed_roots: frozenset[Path],
) -> WriteDecision:
    """Authorize a filesystem write by resolved-path containment.

    The path and every root are resolved first, so ``..`` segments and
    symlinks cannot smuggle a write outside an allowed root. Writing
    the root directory itself is denied; only paths strictly under a
    root are allowed. An empty root set denies everything.
    """
    if not isinstance(trigger, TriggerSource):
        raise TypeError("trigger must be a TriggerSource")
    target = str(path)
    if trigger not in REGISTRY[WriteChannel.FILESYSTEM].allowed_triggers:
        return WriteDecision(
            False, WriteChannel.FILESYSTEM, trigger, target, DenyReason.UNTRUSTED_TRIGGER
        )
    if not allowed_roots:
        return WriteDecision(
            False, WriteChannel.FILESYSTEM, trigger, target, DenyReason.EMPTY_ALLOWLIST
        )
    resolved = path.resolve()
    for root in allowed_roots:
        resolved_root = root.resolve()
        if resolved != resolved_root and resolved.is_relative_to(resolved_root):
            return WriteDecision(True, WriteChannel.FILESYSTEM, trigger, target, None, _SEAL)
    return WriteDecision(
        False,
        WriteChannel.FILESYSTEM,
        trigger,
        target,
        DenyReason.PATH_OUTSIDE_ALLOWED_ROOTS,
    )


def require_write(decision: WriteDecision) -> None:
    """Raise unless a sealed authorizer decision allows the write.

    A hand-constructed WriteDecision is not a capability: without this
    module's seal it is rejected even when ``allowed`` is True.
    """
    if decision._seal is not _SEAL:
        raise TypeError("unsealed WriteDecision: decisions are minted by authorizers only")
    if not decision.allowed:
        raise WriteDeniedError(decision)


_stdin_allowlist = REGISTRY[WriteChannel.SUBPROCESS_STDIN].allowlist
if _stdin_allowlist is None:  # pinned in CHOKE_POINTS above; fail loud
    raise ValueError("subprocess-stdin choke point must pin a method allowlist")
JSONRPC_METHOD_ALLOWLIST: frozenset[str] = _stdin_allowlist
"""The only JSON-RPC methods the transport may write to a server."""


def authorize_jsonrpc_write(trigger: TriggerSource, method: str) -> WriteDecision:
    """Authorize one JSON-RPC message write to a server subprocess."""
    return authorize_write(WriteChannel.SUBPROCESS_STDIN, trigger, method)


def authorize_process_spawn(trigger: TriggerSource, argv0: str) -> WriteDecision:
    """Authorize spawning a process by exact argv[0] basename.

    Only ``git`` is pinned: the delegation module's read-only git probes
    are the spawn sites this package initiates on its own behalf.
    Operator-supplied commands (the MCP server under test, junior and
    verifier commands) are the operator's own processes, inventoried
    below, and are not authorized here; wiring them behind this choke
    point would deny the tool its stated purpose.
    """
    return authorize_write(WriteChannel.PROCESS_SPAWN, trigger, argv0)


def authorize_http_request(trigger: TriggerSource, method: str) -> WriteDecision:
    """Authorize one outbound HTTP request by exact method (POST only)."""
    return authorize_write(WriteChannel.HTTP_REQUEST, trigger, method)


def authorize_stdout_write(trigger: TriggerSource, surface: str) -> WriteDecision:
    """Authorize writing to an operator-facing stdout surface."""
    return authorize_write(WriteChannel.STDOUT, trigger, surface)


@dataclass(frozen=True)
class WriteSite:
    module: str
    function: str
    primitive: str
    channel: WriteChannel
    count: int


# Generated from the AST audit over src/mcp_guard; pinned so a new write
# site (or a changed count) fails the audit test until it is reviewed
# and inventoried here. See the module docstring for honest scope.
INVENTORIED_WRITE_SITES: frozenset[WriteSite] = frozenset(
    {
        WriteSite("cli.py", "_emit_delegate_result", "print", WriteChannel.STDOUT, 4),
        WriteSite("cli.py", "_handle_gateway_begin", "print", WriteChannel.STDOUT, 7),
        WriteSite("cli.py", "_handle_gateway_end", "print", WriteChannel.STDOUT, 3),
        WriteSite("cli.py", "_handle_gateway_line", "print", WriteChannel.STDOUT, 23),
        WriteSite("cli.py", "_run_calibration", "print", WriteChannel.STDOUT, 1),
        WriteSite("cli.py", "_run_concealment", "print", WriteChannel.STDOUT, 1),
        WriteSite("cli.py", "_run_gateway", "print", WriteChannel.STDOUT, 3),
        WriteSite("cli.py", "_run_intake", "print", WriteChannel.STDOUT, 2),
        WriteSite("delegation.py", "_acquire_posix", "os.open", WriteChannel.FILESYSTEM, 1),
        WriteSite("delegation.py", "_acquire_windows", "os.open", WriteChannel.FILESYSTEM, 1),
        WriteSite(
            "delegation.py", "_collect_changes", "subprocess.run", WriteChannel.PROCESS_SPAWN, 1
        ),
        WriteSite(
            "delegation.py",
            "_copy_back",
            "(repo_dir / old_path).unlink",
            WriteChannel.FILESYSTEM,
            1,
        ),
        WriteSite("delegation.py", "_copy_back", "shutil.copy2", WriteChannel.FILESYSTEM, 1),
        WriteSite("delegation.py", "_copy_back", "target.parent.mkdir", WriteChannel.FILESYSTEM, 1),
        WriteSite("delegation.py", "_copy_back", "target.unlink", WriteChannel.FILESYSTEM, 2),
        WriteSite(
            "delegation.py",
            "_git_file_matches_head",
            "subprocess.run",
            WriteChannel.PROCESS_SPAWN,
            1,
        ),
        WriteSite(
            "delegation.py", "_main_tree_snapshot", "subprocess.run", WriteChannel.PROCESS_SPAWN, 1
        ),
        WriteSite("delegation.py", "_remove_worktree", "shutil.rmtree", WriteChannel.FILESYSTEM, 1),
        WriteSite(
            "delegation.py", "_remove_worktree", "subprocess.run", WriteChannel.PROCESS_SPAWN, 2
        ),
        WriteSite(
            "delegation.py", "_run_junior", "subprocess.Popen", WriteChannel.PROCESS_SPAWN, 1
        ),
        WriteSite(
            "delegation.py", "_setup_worktree", "subprocess.run", WriteChannel.PROCESS_SPAWN, 1
        ),
        WriteSite(
            "delegation.py", "_snapshot_from_batch", "subprocess.run", WriteChannel.PROCESS_SPAWN, 1
        ),
        WriteSite(
            "delegation.py", "_status_snapshot", "subprocess.run", WriteChannel.PROCESS_SPAWN, 1
        ),
        WriteSite(
            "delegation.py",
            "_unlink_pending",
            "self._pending_path(delegation_id).unlink",
            WriteChannel.FILESYSTEM,
            1,
        ),
        WriteSite("delegation.py", "_unlink_retry", "path.unlink", WriteChannel.FILESYSTEM, 2),
        WriteSite(
            "delegation.py",
            "_worktree_registered_in_repo",
            "subprocess.run",
            WriteChannel.PROCESS_SPAWN,
            1,
        ),
        WriteSite(
            "delegation.py",
            "_write_contract_file",
            "contract_file.parent.mkdir",
            WriteChannel.FILESYSTEM,
            1,
        ),
        WriteSite(
            "delegation.py",
            "_write_contract_file",
            "contract_file.write_text",
            WriteChannel.FILESYSTEM,
            1,
        ),
        WriteSite("delegation.py", "_write_pending_file", "os.replace", WriteChannel.FILESYSTEM, 1),
        WriteSite(
            "delegation.py", "_write_pending_file", "path.parent.mkdir", WriteChannel.FILESYSTEM, 1
        ),
        WriteSite(
            "delegation.py", "_write_pending_file", "tmp.write_text", WriteChannel.FILESYSTEM, 1
        ),
        WriteSite("delegation.py", "acquire", "self.lock_dir.mkdir", WriteChannel.FILESYSTEM, 1),
        WriteSite("delegation.py", "record", "handle.write", WriteChannel.FILESYSTEM, 1),
        WriteSite("delegation.py", "record", "self.path.open", WriteChannel.FILESYSTEM, 1),
        WriteSite("delegation.py", "record", "self.path.parent.mkdir", WriteChannel.FILESYSTEM, 1),
        WriteSite("delegation.py", "verify", "subprocess.run", WriteChannel.PROCESS_SPAWN, 1),
        WriteSite("delegation.py", "write_pid", "os.write", WriteChannel.FILESYSTEM, 1),
        WriteSite("identity.py", "save", "f.write", WriteChannel.FILESYSTEM, 1),
        WriteSite("identity.py", "save", "os.open", WriteChannel.FILESYSTEM, 1),
        WriteSite("memory.py", "write", "self._store.write", WriteChannel.MEMORY_STORE, 1),
        WriteSite("memory.py", "write_tool_output", "self.write", WriteChannel.MEMORY_STORE, 1),
        WriteSite("report.py", "to_json", "out.write", WriteChannel.STDOUT, 1),
        WriteSite("report.py", "to_sarif", "out.write", WriteChannel.STDOUT, 1),
        WriteSite("report.py", "to_table", "out.write", WriteChannel.STDOUT, 47),
        WriteSite("semantic.py", "_chat", "connection.request", WriteChannel.HTTP_REQUEST, 1),
        WriteSite(
            "transport.py", "_write_message", "stdin.write", WriteChannel.SUBPROCESS_STDIN, 1
        ),
        WriteSite("transport.py", "start", "subprocess.Popen", WriteChannel.PROCESS_SPAWN, 1),
    }
)


@dataclass(frozen=True)
class AuditReport:
    uninventoried: tuple[WriteSite, ...]
    stale: tuple[WriteSite, ...]

    @property
    def ok(self) -> bool:
        return not self.uninventoried and not self.stale


_WRITE_PRIMITIVES: frozenset[str] = frozenset(
    {
        "write",
        "write_text",
        "write_bytes",
        "unlink",
        "mkdir",
        "rmdir",
        "rename",
        "copy",
        "copy2",
        "move",
        "rmtree",
        "sendall",
        "send",
        "touch",
    }
)

_OS_WRITE_CALLS: frozenset[str] = frozenset(
    {
        "os.open",
        "os.write",
        "os.remove",
        "os.replace",
        "os.rename",
        "os.unlink",
        "os.mkdir",
        "os.makedirs",
        "os.rmdir",
    }
)

_SUBPROCESS_CALLS: frozenset[str] = frozenset(
    {
        "subprocess.Popen",
        "subprocess.run",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
    }
)


def _classify(module: str, primitive: str) -> WriteChannel:
    if primitive == "print":
        return WriteChannel.STDOUT
    if primitive in _SUBPROCESS_CALLS:
        return WriteChannel.PROCESS_SPAWN
    if primitive.endswith(".request"):
        return WriteChannel.HTTP_REQUEST
    if module == "transport.py" and primitive.endswith(".write"):
        return WriteChannel.SUBPROCESS_STDIN
    if module == "report.py" and primitive.endswith(".write"):
        return WriteChannel.STDOUT
    if module == "memory.py" and primitive.endswith(".write"):
        return WriteChannel.MEMORY_STORE
    return WriteChannel.FILESYSTEM


def _is_write_open(node: ast.Call, primitive: str) -> bool:
    """True for open()/Path.open() calls whose mode writes."""
    if primitive == "os.open":
        return True
    if not (primitive == "open" or primitive.endswith(".open")):
        return False
    mode: str | None = None
    # Builtin open(file, mode) carries the mode second; Path.open(mode)
    # carries it first.
    mode_index = 1 if primitive == "open" else 0
    arg_node = node.args[mode_index] if len(node.args) > mode_index else None
    if isinstance(arg_node, ast.Constant):
        value = arg_node.value
        mode = value if isinstance(value, str) else None
    for keyword in node.keywords:
        kw_node = keyword.value
        if keyword.arg == "mode" and isinstance(kw_node, ast.Constant):
            kw_value = kw_node.value
            mode = kw_value if isinstance(kw_value, str) else None
    if mode is None:
        # A non-literal mode cannot be proven read-only; fail closed and
        # count the site as a write so it must be inventoried.
        return True
    return any(flag in mode for flag in "wax+")


def scan_write_sites(root: Path) -> frozenset[WriteSite]:
    """AST-scan a package directory for named write primitives."""
    counts: dict[tuple[str, str, str, WriteChannel], int] = {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        def visit_write_sites(
            node: ast.AST, function: str, module: str = path.relative_to(root).as_posix()
        ) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function = node.name
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute):
                    primitive = ast.unparse(func)
                    attr = func.attr
                elif isinstance(func, ast.Name):
                    primitive = func.id
                    attr = func.id
                else:
                    primitive = ""
                    attr = ""
                is_write = (
                    attr in _WRITE_PRIMITIVES
                    or attr == "print"
                    or primitive in _OS_WRITE_CALLS
                    or primitive in _SUBPROCESS_CALLS
                    or attr == "request"
                    or _is_write_open(node, primitive)
                )
                if is_write and primitive:
                    channel = _classify(module, primitive)
                    key = (module, function, primitive, channel)
                    counts[key] = counts.get(key, 0) + 1
            for child in ast.iter_child_nodes(node):
                visit_write_sites(child, function)

        visit_write_sites(tree, "<module>")
    return frozenset(
        WriteSite(module, function, primitive, channel, count)
        for (module, function, primitive, channel), count in counts.items()
    )


def audit_write_sites(
    root: Path,
    inventory: frozenset[WriteSite] = INVENTORIED_WRITE_SITES,
) -> AuditReport:
    """Compare live write sites against the inventory, both directions."""
    live = scan_write_sites(root)
    return AuditReport(
        uninventoried=tuple(sorted(live - inventory, key=_site_key)),
        stale=tuple(sorted(inventory - live, key=_site_key)),
    )


def _site_key(site: WriteSite) -> tuple[str, str, str]:
    return (site.module, site.function, site.primitive)


@dataclass(frozen=True)
class AuthorizeCallSite:
    module: str
    function: str
    callee: str
    trigger_expr: str


_AUTHORIZERS: frozenset[str] = frozenset(
    {
        "authorize_write",
        "authorize_filesystem_write",
        "authorize_jsonrpc_write",
        "authorize_process_spawn",
        "authorize_http_request",
        "authorize_stdout_write",
    }
)


def scan_authorize_call_sites(root: Path) -> tuple[AuthorizeCallSite, ...]:
    """Trigger-source audit: every authorizer call site in the package.

    Each site records the trigger expression exactly as written, so a
    test can assert that production call sites pass a literal trusted
    ``TriggerSource`` (or, inside this module, the ``trigger``
    parameter they were given) and never an untrusted source or a
    value derived from server or tool output.
    """
    sites: list[AuthorizeCallSite] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module = path.relative_to(root).as_posix()

        def visit_authorize_sites(node: ast.AST, function: str, module: str = module) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function = node.name
            if isinstance(node, ast.Call):
                func = node.func
                callee = (
                    func.attr
                    if isinstance(func, ast.Attribute)
                    else (func.id if isinstance(func, ast.Name) else "")
                )
                if callee in _AUTHORIZERS and node.args:
                    # authorize_write(channel, trigger, target) carries the
                    # trigger second; every wrapper carries it first.
                    index = 1 if callee == "authorize_write" else 0
                    trigger_expr = (
                        ast.unparse(node.args[index]) if len(node.args) > index else "<missing>"
                    )
                    sites.append(AuthorizeCallSite(module, function, callee, trigger_expr))
            for child in ast.iter_child_nodes(node):
                visit_authorize_sites(child, function)

        visit_authorize_sites(tree, "<module>")
    return tuple(sites)
