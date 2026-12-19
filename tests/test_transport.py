"""rat#134: transport response-id validation and notification draining.

A chatty server emitting unsolicited notifications must not poison the
stream (the in-flight probe was scored as a server CRASH), and a frame
whose id is not the in-flight request id must never be returned as that
request's result (every later classification would be attributed to the
wrong probe). Each test drives a real fake server subprocess, matching
the transport tests in test_fuzzer.py.
"""

import sys
import time
from pathlib import Path

import pytest

from mcp_guard.transport import StdioTransport

_SERVER_TEMPLATE = """
import json, sys, time

MODE = {mode!r}

def send(obj):
    sys.stdout.write(json.dumps(obj) + chr(10))
    sys.stdout.flush()

def notify(method="notifications/progress"):
    send({{"jsonrpc": "2.0", "method": method, "params": {{"progress": 1}}}})

for line in sys.stdin:
    try:
        req = json.loads(line)
    except json.JSONDecodeError:
        continue
    method = req.get("method")
    rid = req.get("id")
    if method == "initialize":
        if MODE == "notify_before_initialize":
            notify("notifications/message")
        if MODE == "bool_id_initialize":
            # rid is 1 here and True == 1 in Python: only exact-type
            # matching rejects this frame.
            send({{"jsonrpc": "2.0", "id": True, "result": {{"protocolVersion": "2024-11-05"}}}})
            continue
        send({{"jsonrpc": "2.0", "id": rid, "result": {{"protocolVersion": "2024-11-05"}}}})
    elif method == "tools/call":
        if MODE == "notify_then_respond":
            notify()
            notify("notifications/message")
            send({{"jsonrpc": "2.0", "id": rid, "result": {{"content": []}}}})
        elif MODE == "wrong_id":
            send({{"jsonrpc": "2.0", "id": rid + 999, "result": {{"content": []}}}})
        elif MODE == "stale_id":
            send({{"jsonrpc": "2.0", "id": rid - 1, "result": {{"content": []}}}})
        elif MODE == "bool_id":
            send({{"jsonrpc": "2.0", "id": True, "result": {{"content": []}}}})
        elif MODE == "string_id":
            send({{"jsonrpc": "2.0", "id": str(rid), "result": {{"content": []}}}})
        elif MODE == "float_id":
            send({{"jsonrpc": "2.0", "id": float(rid), "result": {{"content": []}}}})
        elif MODE == "missing_id":
            send({{"jsonrpc": "2.0", "result": {{"content": []}}}})
        elif MODE == "null_id_error":
            send({{"jsonrpc": "2.0", "id": None, "error": {{"code": -32603, "message": "boom"}}}})
        elif MODE == "matching_error":
            send({{"jsonrpc": "2.0", "id": rid, "error": {{"code": -32603, "message": "boom"}}}})
        elif MODE == "server_request_same_id":
            send({{"jsonrpc": "2.0", "id": rid, "method": "sampling/createMessage", "params": {{}}}})
            send({{"jsonrpc": "2.0", "id": rid, "result": {{"content": []}}}})
        elif MODE == "notification_drip":
            for _ in range(20):
                notify()
                time.sleep(0.2)
            send({{"jsonrpc": "2.0", "id": rid, "result": {{"content": []}}}})
        else:
            send({{"jsonrpc": "2.0", "id": rid, "result": {{"content": []}}}})
"""


def _transport(tmp_path: Path, mode: str, timeout: float = 5.0) -> StdioTransport:
    server = tmp_path / f"server_{mode}.py"
    server.write_text(_SERVER_TEMPLATE.format(mode=mode))
    return StdioTransport([sys.executable, str(server)], timeout=timeout)


def test_notifications_before_response_are_drained(tmp_path: Path) -> None:
    """Unsolicited notifications between request and response are drained;
    the real response is returned and the flight recorder holds its id."""
    with _transport(tmp_path, "notify_then_respond") as transport:
        result = transport.call_tool("echo", {"x": "1"})
        assert result == {"content": []}
        request, response_id = transport.last_exchange()
        assert request is not None
        assert response_id == request["id"]


def test_notification_before_initialize_response_is_drained(tmp_path: Path) -> None:
    """Draining applies to the initialize handshake too, not only tools/call."""
    with _transport(tmp_path, "notify_before_initialize") as transport:
        assert transport.call_tool("echo", {}) == {"content": []}


@pytest.mark.parametrize(
    "mode",
    ["wrong_id", "stale_id", "string_id", "float_id", "missing_id"],
)
def test_non_matching_response_id_fails_closed(tmp_path: Path, mode: str) -> None:
    """A shifted/stale/mistyped id is a desynchronised stream: raise
    ConnectionError instead of attributing the result to this probe."""
    with (
        _transport(tmp_path, mode) as transport,
        pytest.raises(ConnectionError, match="Response id mismatch"),
    ):
        transport.call_tool("echo", {})


def test_null_id_error_is_a_mismatch_not_an_mcp_error(tmp_path: Path) -> None:
    """A null-id error frame cannot be attributed to the in-flight
    (well-formed) request: ConnectionError, not RuntimeError."""
    with (
        _transport(tmp_path, "null_id_error") as transport,
        pytest.raises(ConnectionError, match="Response id mismatch"),
    ):
        transport.call_tool("echo", {})


def test_matching_id_error_still_raises_mcp_error(tmp_path: Path) -> None:
    """Id validation must not swallow a genuine error response."""
    with (
        _transport(tmp_path, "matching_error") as transport,
        pytest.raises(RuntimeError, match="MCP error"),
    ):
        transport.call_tool("echo", {})


def test_server_initiated_request_is_never_the_response(tmp_path: Path) -> None:
    """A server request frame (method + id) is not a response even when
    its id collides with the in-flight request id."""
    with (
        _transport(tmp_path, "server_request_same_id") as transport,
        pytest.raises(ConnectionError, match="unexpected request frame"),
    ):
        transport.call_tool("echo", {})


def test_notification_drip_cannot_extend_the_timeout(tmp_path: Path) -> None:
    """The timeout is one total deadline: notifications arriving inside
    it do not buy the server more time."""
    started = time.monotonic()
    with (
        _transport(tmp_path, "notification_drip", timeout=1.0) as transport,
        pytest.raises(TimeoutError, match="No response"),
    ):
        transport.call_tool("echo", {})
    assert time.monotonic() - started < 3.0


def test_bool_id_is_not_the_integer_id_one(tmp_path: Path) -> None:
    """True == 1 in Python, so a bare equality check would accept a
    boolean id for the initialize request (id 1). Exact-type matching
    rejects it."""
    transport = _transport(tmp_path, "bool_id_initialize")
    with pytest.raises(ConnectionError, match="Response id mismatch"):
        transport.start()
    transport.stop()


def test_id_mismatch_is_inconclusive_not_crash_and_halts(tmp_path: Path) -> None:
    """End to end through the fuzzer: a desynchronised stream yields no
    attributable verdict (INCONCLUSIVE, never CRASH) and the campaign
    halts instead of firing remaining payloads into a shifted stream."""
    from mcp_guard.fuzzer import FuzzEngine, ResultCategory

    tool = {
        "name": "echo",
        "inputSchema": {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": [],
        },
    }
    with _transport(tmp_path, "wrong_id") as transport:
        engine = FuzzEngine(transport=transport)
        results = engine.fuzz_tool(tool)
    assert results
    assert all(r.category is ResultCategory.INCONCLUSIVE for r in results)
    assert engine.transport_failure is not None
    assert "desync" in engine.transport_failure
