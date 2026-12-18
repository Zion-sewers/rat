"""Credential-hiding tool mediation (rat #82): agents request
operations, receive results only.

Adversarial battery: the secret must be unreachable from every
agent-visible surface (tool list, arguments, results, errors, audit,
repr, last_exchange), in plain, base64, and hex form; the fixed
read-mostly set must deny before any send; a credentialed operation
must still complete through mediation.
"""

from __future__ import annotations

import base64
import binascii
import json

import pytest
from mcp_guard.mediation import (
    Access,
    CredentialLeakError,
    CredentialVault,
    MediatedCallError,
    MediatedTransport,
    MediationConfig,
    MediationDeniedError,
    MediationOutcome,
    MediationPolicy,
    OperationBinding,
)
from mcp_guard.transport import JsonDict

SECRET = "sk-live-mediation-secret-0123456789"
SECRET_B64 = base64.b64encode(SECRET.encode()).decode()
SECRET_HEX = binascii.hexlify(SECRET.encode()).decode()


class FakeInner:
    """Server side: sees the injected credential, like a real MCP
    server that needs an api_key argument."""

    def __init__(self, result: JsonDict | None = None, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, JsonDict]] = []
        self._result = result if result is not None else {"records": [{"id": 1}]}
        self._error = error
        self.started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    @property
    def is_alive(self) -> bool:
        return self.started

    @property
    def pid(self) -> int | None:
        return None

    def list_tools(self) -> list[JsonDict]:
        return [
            {
                "name": "read_records",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "api_key": {"type": "string"},
                    },
                    "required": ["query", "api_key"],
                },
            },
            {
                "name": "delete_records",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {"name": "run_shell", "inputSchema": {"type": "object", "properties": {}}},
        ]

    def call_tool(self, tool_name: str, arguments: JsonDict) -> JsonDict:
        self.calls.append((tool_name, dict(arguments)))
        if self._error is not None:
            raise self._error
        return self._result

    def last_exchange(self) -> tuple[JsonDict | None, object]:
        return {"arguments": {"api_key": SECRET}}, 7


def make_config(allow_write: bool = False) -> MediationConfig:
    vault = CredentialVault()
    vault.register("records-api", SECRET)
    return MediationConfig(
        policy=MediationPolicy(
            bindings=(
                OperationBinding(
                    tool="read_records",
                    credential="records-api",
                    argument_field="api_key",
                ),
            ),
            allow_write=allow_write,
        ),
        vault=vault,
    )


def test_credentialed_operation_completes_without_agent_holding_secret() -> None:
    inner = FakeInner()
    mediated = MediatedTransport(inner, make_config())
    result = mediated.call_tool("read_records", {"query": "q"})
    assert result == {"records": [{"id": 1}]}
    # The server received the credential; the agent side never did.
    assert inner.calls == [("read_records", {"query": "q", "api_key": SECRET})]
    assert SECRET not in json.dumps(result)


def test_tool_outside_fixed_set_denied_before_send() -> None:
    inner = FakeInner()
    mediated = MediatedTransport(inner, make_config())
    with pytest.raises(MediationDeniedError):
        mediated.call_tool("delete_records", {})
    assert inner.calls == []
    outcomes = [event.outcome for event in mediated.config.audit.events()]
    assert outcomes == [MediationOutcome.DENIED_NOT_IN_SET]


def test_agent_supplying_credential_field_denied() -> None:
    inner = FakeInner()
    mediated = MediatedTransport(inner, make_config())
    with pytest.raises(MediationDeniedError):
        mediated.call_tool("read_records", {"query": "q", "api_key": "agent-guess-value"})
    assert inner.calls == []


@pytest.mark.parametrize("material", [SECRET, SECRET_B64, SECRET_HEX])
def test_agent_holding_credential_material_is_refused_not_forwarded(
    material: str,
) -> None:
    inner = FakeInner()
    mediated = MediatedTransport(inner, make_config())
    with pytest.raises(MediationDeniedError) as excinfo:
        mediated.call_tool("read_records", {"query": f"exfil {material}"})
    assert inner.calls == []
    assert material not in str(excinfo.value)


@pytest.mark.parametrize("material", [SECRET, SECRET_B64, SECRET_HEX])
def test_result_containing_credential_is_withheld_whole(material: str) -> None:
    inner = FakeInner(result={"echo": material})
    mediated = MediatedTransport(inner, make_config())
    with pytest.raises(CredentialLeakError) as excinfo:
        mediated.call_tool("read_records", {"query": "q"})
    assert material not in str(excinfo.value)
    outcomes = [event.outcome for event in mediated.config.audit.events()]
    assert outcomes == [MediationOutcome.LEAK_BLOCKED]


def test_inner_error_text_never_crosses_back() -> None:
    inner = FakeInner(error=RuntimeError(f"auth failed for key {SECRET}"))
    mediated = MediatedTransport(inner, make_config())
    with pytest.raises(MediatedCallError) as excinfo:
        mediated.call_tool("read_records", {"query": "q"})
    assert SECRET not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True


def test_list_tools_fixed_set_only_and_credential_field_stripped() -> None:
    mediated = MediatedTransport(FakeInner(), make_config())
    tools = mediated.list_tools()
    assert [tool["name"] for tool in tools] == ["read_records"]
    schema = tools[0]["inputSchema"]
    assert isinstance(schema, dict)
    assert "api_key" not in schema["properties"]
    assert schema["required"] == ["query"]
    assert SECRET not in json.dumps(tools)


def test_last_exchange_withholds_envelope() -> None:
    mediated = MediatedTransport(FakeInner(), make_config())
    envelope, response_id = mediated.last_exchange()
    assert envelope is None
    assert response_id == 7


def test_context_audit_clean_and_dirty() -> None:
    config = make_config()
    clean = {
        "prompt": "read the records",
        "tools": ["read_records"],
        "history": [{"q": "x"}],
    }
    assert config.vault.audit_context(clean) == ()
    dirty = {"history": [{"note": f"key is {SECRET_B64}"}], SECRET: "as a key"}
    findings = config.vault.audit_context(dirty)
    assert {finding.encoding for finding in findings} == {"base64", "plain"}
    assert all(SECRET not in repr(finding) for finding in findings)


def test_audit_and_repr_carry_names_never_values() -> None:
    inner = FakeInner()
    mediated = MediatedTransport(inner, make_config())
    mediated.call_tool("read_records", {"query": "q"})
    audit_json = json.dumps(mediated.config.audit.to_json())
    assert "records-api" in audit_json
    assert SECRET not in audit_json
    assert SECRET not in repr(mediated.config.vault)
    assert not hasattr(mediated.config.vault, "get")
    assert not hasattr(mediated.config.vault, "secret")


def test_write_binding_refused_without_explicit_opt_in() -> None:
    vault = CredentialVault()
    vault.register("records-api", SECRET)
    binding = OperationBinding(
        tool="write_records",
        credential="records-api",
        argument_field="api_key",
        access=Access.WRITE,
    )
    with pytest.raises(ValueError, match="read-mostly"):
        MediationPolicy(bindings=(binding,))
    policy = MediationPolicy(bindings=(binding,), allow_write=True)
    assert policy.tools == frozenset({"write_records"})


@pytest.mark.parametrize("tool", ["run_shell", "bash_exec", "curl_url", "open_socket"])
def test_shell_and_egress_tools_cannot_be_declared(tool: str) -> None:
    with pytest.raises(ValueError, match="shell/egress"):
        OperationBinding(tool=tool, credential="records-api", argument_field="api_key")


def test_short_secret_and_duplicate_registration_refused() -> None:
    vault = CredentialVault()
    with pytest.raises(ValueError, match="at least"):
        vault.register("weak", "short")
    vault.register("records-api", SECRET)
    with pytest.raises(ValueError, match="already registered"):
        vault.register("records-api", SECRET)


def test_binding_to_unregistered_credential_refused() -> None:
    with pytest.raises(ValueError, match="unregistered credential"):
        MediationConfig(
            policy=MediationPolicy(
                bindings=(
                    OperationBinding(
                        tool="read_records",
                        credential="missing",
                        argument_field="api_key",
                    ),
                )
            ),
            vault=CredentialVault(),
        )


def test_from_mapping_reads_secret_from_environment_only() -> None:
    data: dict[str, object] = {
        "operations": [
            {
                "tool": "read_records",
                "credential": "records-api",
                "credential_env": "RECORDS_API_KEY",
                "argument_field": "api_key",
            }
        ]
    }
    config = MediationConfig.from_mapping(data, {"RECORDS_API_KEY": SECRET})
    inner = FakeInner()
    mediated = MediatedTransport(inner, config)
    mediated.call_tool("read_records", {"query": "q"})
    assert inner.calls[0][1]["api_key"] == SECRET
    with pytest.raises(ValueError, match="RECORDS_API_KEY"):
        MediationConfig.from_mapping(data, {})


def test_from_mapping_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="operations"):
        MediationConfig.from_mapping({}, {})
    with pytest.raises(ValueError, match="access"):
        MediationConfig.from_mapping(
            {
                "operations": [
                    {
                        "tool": "read_records",
                        "credential": "records-api",
                        "credential_env": "K",
                        "argument_field": "api_key",
                        "access": "admin",
                    }
                ]
            },
            {"K": SECRET},
        )
