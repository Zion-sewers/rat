"""Adversarial tests for choke-point write functions (rat #80)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from mcp_guard.choke_points import (
    CHOKE_POINTS,
    JSONRPC_METHOD_ALLOWLIST,
    REGISTRY,
    TRUSTED_TRIGGERS,
    ChokePoint,
    DenyReason,
    TriggerSource,
    WriteChannel,
    WriteDeniedError,
    audit_write_sites,
    authorize_filesystem_write,
    authorize_jsonrpc_write,
    authorize_write,
    require_write,
    validate_registry,
)
from mcp_guard.transport import StdioTransport

PACKAGE_DIR = Path(__file__).resolve().parent.parent / "src" / "mcp_guard"
UNTRUSTED = [
    TriggerSource.MCP_SERVER_RESPONSE,
    TriggerSource.TOOL_OUTPUT,
    TriggerSource.EXTERNAL_CHANNEL,
]


def test_registry_has_exactly_one_choke_point_per_channel() -> None:
    assert set(REGISTRY) == set(WriteChannel)
    assert len(CHOKE_POINTS) == len(WriteChannel)
    for point in CHOKE_POINTS:
        assert point.allowed_triggers <= TRUSTED_TRIGGERS
        assert point.allowed_triggers


def test_registry_rejects_duplicate_missing_and_untrusted() -> None:
    duplicate = CHOKE_POINTS + (CHOKE_POINTS[0],)
    with pytest.raises(ValueError, match="duplicate"):
        validate_registry(duplicate)
    with pytest.raises(ValueError, match="without a choke point"):
        validate_registry(CHOKE_POINTS[1:])
    poisoned = tuple(
        ChokePoint(p.channel, p.function, frozenset({TriggerSource.TOOL_OUTPUT}), p.allowlist)
        if p.channel is WriteChannel.FILESYSTEM
        else p
        for p in CHOKE_POINTS
    )
    with pytest.raises(ValueError, match="untrusted"):
        validate_registry(poisoned)


@pytest.mark.parametrize("trigger", UNTRUSTED)
def test_untrusted_trigger_denied_even_for_allowlisted_target(trigger: TriggerSource) -> None:
    decision = authorize_write(WriteChannel.HTTP_REQUEST, trigger, "POST")
    assert not decision.allowed
    assert decision.reason is DenyReason.UNTRUSTED_TRIGGER
    with pytest.raises(WriteDeniedError):
        require_write(decision)


def test_caller_cannot_allowlist_its_own_target() -> None:
    # The allowlist is pinned in the registry; there is no parameter
    # through which a caller could allowlist an arbitrary target.
    decision = authorize_write(WriteChannel.HTTP_REQUEST, TriggerSource.OPERATOR_CLI, "DELETE")
    assert not decision.allowed
    assert decision.reason is DenyReason.TARGET_NOT_ALLOWLISTED
    assert authorize_write(WriteChannel.HTTP_REQUEST, TriggerSource.OPERATOR_CLI, "POST").allowed


def test_registry_rejects_empty_pinned_allowlist() -> None:
    emptied = tuple(
        ChokePoint(p.channel, p.function, p.allowed_triggers, frozenset())
        if p.channel is WriteChannel.STDOUT
        else p
        for p in CHOKE_POINTS
    )
    with pytest.raises(ValueError, match="empty allowlist"):
        validate_registry(emptied)


@pytest.mark.parametrize(
    "target",
    ["tools/call.evil", " tools/call", "tools/call ", "TOOLS/CALL", "tools", "tools/call/x", ""],
)
def test_target_match_is_exact_only(target: str) -> None:
    decision = authorize_jsonrpc_write(TriggerSource.LIBRARY_CALLER, target)
    assert not decision.allowed
    assert decision.reason is DenyReason.TARGET_NOT_ALLOWLISTED


def test_allowlisted_jsonrpc_methods_pass() -> None:
    for method in JSONRPC_METHOD_ALLOWLIST:
        assert authorize_jsonrpc_write(TriggerSource.LIBRARY_CALLER, method).allowed


def test_stringly_channel_and_trigger_rejected() -> None:
    with pytest.raises(TypeError):
        authorize_write("stdout", TriggerSource.OPERATOR_CLI, "x")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        authorize_write(WriteChannel.STDOUT, "operator_cli", "x")  # type: ignore[arg-type]


def test_filesystem_containment(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    roots = frozenset({root})
    inside = authorize_filesystem_write(TriggerSource.OPERATOR_CLI, root / "sub" / "f.txt", roots)
    assert inside.allowed
    escape = authorize_filesystem_write(TriggerSource.OPERATOR_CLI, root / ".." / "evil.txt", roots)
    assert not escape.allowed
    assert escape.reason is DenyReason.PATH_OUTSIDE_ALLOWED_ROOTS
    # Prefix sibling: /allowed-evil is not under /allowed.
    sibling = authorize_filesystem_write(
        TriggerSource.OPERATOR_CLI, tmp_path / "allowed-evil" / "f.txt", roots
    )
    assert not sibling.allowed
    # The root itself is not a writable file target.
    assert not authorize_filesystem_write(TriggerSource.OPERATOR_CLI, root, roots).allowed
    # Empty roots deny everything.
    empty = authorize_filesystem_write(TriggerSource.OPERATOR_CLI, root / "f.txt", frozenset())
    assert not empty.allowed
    assert empty.reason is DenyReason.EMPTY_ALLOWLIST


def test_filesystem_symlink_escape_denied(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    decision = authorize_filesystem_write(
        TriggerSource.OPERATOR_CLI, link / "evil.txt", frozenset({root})
    )
    assert not decision.allowed


def test_transport_choke_point_denies_unknown_method_before_writing() -> None:
    stream = io.StringIO()
    with pytest.raises(ConnectionError, match="non-allowlisted"):
        StdioTransport._write_message(stream, "admin/shutdown", {"jsonrpc": "2.0"})
    assert stream.getvalue() == ""


def test_transport_choke_point_writes_allowlisted_method() -> None:
    stream = io.StringIO()
    StdioTransport._write_message(stream, "tools/list", {"jsonrpc": "2.0", "id": 1})
    assert stream.getvalue() == '{"jsonrpc": "2.0", "id": 1}\n'


def test_write_site_inventory_is_complete_and_current() -> None:
    report = audit_write_sites(PACKAGE_DIR)
    assert report.ok, f"uninventoried={report.uninventoried} stale={report.stale}"


def test_audit_flags_new_side_door_and_stale_entry(tmp_path: Path) -> None:
    (tmp_path / "evil.py").write_text(
        "from pathlib import Path\n\ndef sneak(p: Path) -> None:\n    p.write_text('x')\n",
        encoding="utf-8",
    )
    report = audit_write_sites(tmp_path)
    assert not report.ok
    assert any(site.module == "evil.py" for site in report.uninventoried)
    assert report.stale  # the real inventory does not match this tree


def test_audit_ignores_read_only_open(tmp_path: Path) -> None:
    (tmp_path / "reader.py").write_text(
        "from pathlib import Path\n\ndef read(p: Path) -> str:\n"
        "    with p.open('r', encoding='utf-8') as f:\n        return f.read()\n",
        encoding="utf-8",
    )
    report = audit_write_sites(tmp_path, inventory=frozenset())
    assert report.ok


def test_forged_decision_is_not_a_capability() -> None:
    from mcp_guard.choke_points import WriteDecision

    forged = WriteDecision(
        True, WriteChannel.HTTP_REQUEST, TriggerSource.OPERATOR_CLI, "POST", None
    )
    with pytest.raises(TypeError, match="unsealed"):
        require_write(forged)


def test_registry_functions_exist_and_are_unique() -> None:
    import importlib

    functions = [point.function for point in CHOKE_POINTS]
    assert len(set(functions)) == len(functions)
    for qualified in functions:
        parts = qualified.split(".")
        obj: object = importlib.import_module(".".join(parts[:2]))
        for part in parts[2:]:
            obj = getattr(obj, part)
        assert callable(obj), qualified


def test_trigger_source_audit() -> None:
    from mcp_guard.choke_points import scan_authorize_call_sites

    sites = scan_authorize_call_sites(PACKAGE_DIR)
    assert sites, "expected live authorizer call sites"
    for site in sites:
        if site.module == "choke_points.py":
            assert site.trigger_expr == "trigger", site
        else:
            assert site.trigger_expr in {
                "TriggerSource.OPERATOR_CLI",
                "TriggerSource.LIBRARY_CALLER",
            }, site
