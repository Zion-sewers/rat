"""Rat #135: secret-bearing server_command must not reach logs or reports.

The PII tokenizer only catches known secret shapes. These tests pin the
name-driven redaction: when an argument name says the value is a secret
(``--api-key``, ``--token``, ``--password``, ``*_KEY=``, ``*_TOKEN=``),
the value is replaced in the stderr startup log and in every report
format, while non-secret arguments stay readable for provenance.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from types import TracebackType
from typing import Self

import pytest

from mcp_guard import cli
from mcp_guard.closed_types import RuleId
from mcp_guard.escalation import redact_command_args, redact_command_text
from mcp_guard.fuzzer import FuzzResult, ResultCategory
from mcp_guard.report import FuzzReport

VALUE = "s3cr3t" + "-value-135"
REDACTED = "<redacted>"


@pytest.mark.parametrize(
    "argv",
    [
        ["server", "--api-key", VALUE],
        ["server", f"--api-key={VALUE}"],
        ["server", "--token", VALUE],
        ["server", "--password", VALUE],
        ["server", "--access-token", VALUE],
        ["server", "--client-secret", VALUE],
        ["server", "--API-KEY", VALUE],
        ["server", "-api-key", VALUE],
        ["server", "--apikey", VALUE],
        ["server", f"API_KEY={VALUE}"],
        ["server", f"MY_TOKEN={VALUE}"],
        ["server", f"SECRET_VALUE={VALUE}"],
        ["server", f"api_key={VALUE}"],
    ],
)
def test_secret_named_values_are_redacted(argv: list[str]) -> None:
    redacted = redact_command_args(argv)
    assert VALUE not in " ".join(redacted)
    assert REDACTED in " ".join(redacted)
    assert redacted[0] == "server"


def test_secret_value_that_looks_like_a_flag_is_still_redacted() -> None:
    # Fail closed: a credential starting with dashes is still a credential.
    redacted = redact_command_args(["server", "--api-key", f"--{VALUE}", "--verbose"])
    assert VALUE not in " ".join(redacted)
    assert redacted == ["server", "--api-key", REDACTED, "--verbose"]


def test_trailing_secret_flag_without_value_does_not_crash() -> None:
    assert redact_command_args(["server", "--api-key"]) == ["server", "--api-key"]


@pytest.mark.parametrize(
    "argv",
    [
        ["npx", "some-server"],
        ["server", "--token-count", "5"],
        ["server", "--key-file", "/path/to/key.pem"],
        ["server", "TOKEN_COUNT=5"],
        ["server", "--verbose", "--port", "8080"],
        ["server", "-H", "Content-Type: application/json"],
    ],
)
def test_non_secret_arguments_stay_readable(argv: list[str]) -> None:
    assert redact_command_args(argv) == argv


def test_url_userinfo_and_auth_schemes_are_redacted() -> None:
    redacted = redact_command_args(
        [
            "server",
            f"https://user:{VALUE}@example.com/mcp",
            f"https://{VALUE}@example.com/mcp",
            "Bearer",
            VALUE,
        ]
    )
    joined = " ".join(redacted)
    assert VALUE not in joined
    assert "example.com/mcp" in joined


def test_sensitive_headers_are_redacted() -> None:
    redacted = redact_command_args(
        [
            "server",
            "-H",
            f"Authorization: Bearer {VALUE}",
            f"--header=X-Api-Key: {VALUE}",
            "--header",
            f"Cookie: session={VALUE}",
        ]
    )
    joined = " ".join(redacted)
    assert VALUE not in joined
    assert "Authorization:" in joined


def test_known_secret_shapes_are_redacted_without_a_name() -> None:
    shaped = "sk-" + "a" * 24
    redacted = redact_command_args(["server", shaped])
    assert shaped not in " ".join(redacted)
    assert redacted == ["server", REDACTED]


def test_command_text_preserves_spacing_and_identity() -> None:
    command = f"npx  some-server --api-key {VALUE} --port 8080"
    redacted = redact_command_text(command)
    assert VALUE not in redacted
    assert redacted == f"npx  some-server --api-key {REDACTED} --port 8080"


def test_command_text_quoted_secret_spanning_tokens() -> None:
    command = f'server --password "{VALUE} second-half" --verbose'
    redacted = redact_command_text(command)
    assert VALUE not in redacted
    assert "second-half" not in redacted
    assert redacted.endswith("--verbose")


def _report() -> FuzzReport:
    result = FuzzResult(
        tool_name="lookup",
        probe_name="p",
        payload_value="x",
        category=ResultCategory.FINDING,
        rule_id=RuleId.SHELL_INJECTION,
        severity="high",
    )
    return FuzzReport(
        server_command=f"npx some-server --api-key {VALUE} API_TOKEN={VALUE}",
        tools_fuzzed=1,
        total_payloads=1,
        results=[result],
    )


@pytest.mark.parametrize("emit", ["to_table", "to_json", "to_sarif"])
def test_no_report_format_carries_the_secret(emit: str) -> None:
    buf = io.StringIO()
    getattr(_report(), emit)(buf)
    emitted = buf.getvalue()
    assert VALUE not in emitted
    assert "some-server" in emitted
    assert REDACTED in emitted


def test_json_provenance_identifies_target_without_credentials() -> None:
    buf = io.StringIO()
    _report().to_json(buf)
    data = json.loads(buf.getvalue())
    assert data["server"] == f"npx some-server --api-key {REDACTED} API_TOKEN={REDACTED}"
    assert data["_provenance"]["data_source"] == data["server"]


def test_cli_startup_log_redacts_secret_args(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _EmptyTransport:
        def __init__(self, command: list[str], timeout: float = 10.0) -> None:
            self.command = command
            self.timeout = timeout

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> bool:
            return False

        def list_tools(self) -> list[dict[str, str]]:
            return []

    monkeypatch.setattr(cli, "StdioTransport", _EmptyTransport)
    args = argparse.Namespace(
        server_command=["--", "some-server", "--api-key", VALUE],
        timeout=1.0,
        delay_ms=0,
        format="table",
        allow_empty_error_responses=False,
        allow_identical_error_responses=False,
    )
    with caplog.at_level(logging.INFO, logger="mcp_guard.cli"):
        cli._run_fuzz(args)
    assert VALUE not in caplog.text
    assert f"Starting MCP server: some-server --api-key {REDACTED}" in caplog.text


def test_query_string_and_json_blob_secrets_are_redacted() -> None:
    redacted = redact_command_args(
        [
            "server",
            f"https://example.com/mcp?api_key={VALUE}&mode=fast",
            json.dumps({"api_key": VALUE, "mode": "fast"}),
            "-H",
            f"Authorization: {VALUE}",
        ]
    )
    joined = " ".join(redacted)
    assert VALUE not in joined
    assert "mode=fast" in joined
    assert '"mode": "fast"' in joined


def test_cli_report_never_holds_space_containing_secret(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The report is built from argv-redacted tokens: a secret value with
    spaces is one argv token, and joining raw argv first would make its
    second half unrecoverable at emit time."""

    class _OneToolTransport:
        def __init__(self, command: list[str], timeout: float = 10.0) -> None:
            self.command = command
            self.timeout = timeout

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> bool:
            return False

        def list_tools(self) -> list[dict[str, str]]:
            return [{"name": "lookup"}]

    class _EmptyEngine:
        transport_failure = None

        def __init__(self, transport: object, delay_ms: int = 0) -> None:
            self.transport = transport
            self.delay_ms = delay_ms

        def fuzz_tool(self, tool: dict[str, str]) -> list[object]:
            return []

    monkeypatch.setattr(cli, "StdioTransport", _OneToolTransport)
    monkeypatch.setattr(cli, "FuzzEngine", _EmptyEngine)
    args = argparse.Namespace(
        server_command=["--", "some-server", "--password", f"{VALUE} second-half"],
        timeout=1.0,
        delay_ms=0,
        format="json",
        allow_empty_error_responses=False,
        allow_identical_error_responses=False,
    )
    # Zero probes is an inconclusive run: exit 1 after emitting the report.
    with caplog.at_level(logging.INFO, logger="mcp_guard.cli"), pytest.raises(SystemExit):
        cli._run_fuzz(args)
    emitted = capsys.readouterr().out
    assert VALUE not in emitted
    assert "second-half" not in emitted
    assert VALUE not in caplog.text
    assert "second-half" not in caplog.text
    data = json.loads(emitted)
    assert data["server"] == f"some-server --password {REDACTED}"


def test_lowercase_h_does_not_swallow_secret_flag() -> None:
    # -h is help/host in many servers, not the -H header flag: treating
    # it as a header flag would consume --api-key as a header value and
    # leave the secret bare.
    redacted = redact_command_args(["server", "-h", "localhost", "--api-key", VALUE])
    assert VALUE not in " ".join(redacted)
    assert redacted == ["server", "-h", "localhost", "--api-key", REDACTED]


def test_combined_header_and_colon_flag_forms() -> None:
    redacted = redact_command_args(["server", f"-HAuthorization: {VALUE}", f"--api-key:{VALUE}"])
    assert VALUE not in " ".join(redacted)


def test_spaced_assignment_and_single_quoted_json() -> None:
    redacted = redact_command_args(
        ["server", "API_KEY", "=", VALUE, "{'api_key': '" + VALUE + "'}"]
    )
    assert VALUE not in " ".join(redacted)


@pytest.mark.parametrize(
    "argv",
    [
        ["server", "--authorization", "Bearer", VALUE],
        ["server", "--authorization", "Basic", VALUE],
        ["server", "--authorization=Bearer", VALUE],
        ["server", "Authorization=Bearer", VALUE],
        ["server", "--header", "Authorization: Bearer", VALUE],
        ["server", "--header=Authorization: Bearer", VALUE],
        ["server", "--clientSecret", VALUE],
        ["server", "--privateKey", VALUE],
        ["server", f"TOKEN_VALUE={VALUE}"],
        ["server", "--token-value", VALUE],
        ["server", "--session-id", VALUE],
        ["server", f"--env=API_KEY={VALUE}"],
        ["server", f"env=API_KEY={VALUE}"],
        ["server", f"--config=api_key={VALUE}"],
    ],
)
def test_split_scheme_camel_and_nested_forms_are_redacted(argv: list[str]) -> None:
    # Review round: a Bearer/Basic scheme split from its credential, a
    # camelCase secret name, a value/id suffix, and a nested assignment
    # all leaked the credential token verbatim.
    redacted = redact_command_args(argv)
    assert VALUE not in " ".join(redacted)
    assert REDACTED in " ".join(redacted)


def test_split_scheme_keeps_scheme_and_following_args_readable() -> None:
    redacted = redact_command_args(["server", "--authorization", "Bearer", VALUE, "--port", "8080"])
    assert redacted == [
        "server",
        "--authorization",
        "Bearer",
        REDACTED,
        "--port",
        "8080",
    ]
    text = redact_command_text(f"server --authorization Bearer {VALUE} --port 8080")
    assert VALUE not in text
    assert "--port 8080" in text


@pytest.mark.parametrize(
    "argv",
    [
        ["server", "--tokenCount", "5"],
        ["server", "--keyFile", "/path/to/key.pem"],
        ["server", "--env=FOO=bar"],
        ["server", "--port:8080"],
    ],
)
def test_camel_and_nested_non_secrets_stay_readable(argv: list[str]) -> None:
    assert redact_command_args(argv) == argv


@pytest.mark.parametrize(
    "argv",
    [
        ["server", "-H", "Authorization:", VALUE],
        ["server", "--header", "Authorization:", VALUE],
        ["server", "--header=Authorization:", VALUE],
        ["server", "-HAuthorization:", VALUE],
        ["server", "Authorization:", VALUE],
        ["server", "X-Api-Key:", VALUE],
        ["server", "--api-key:", VALUE],
        ["server", "--api-key=", VALUE],
        ["server", "API_KEY=", VALUE],
        ["server", "--header", "X-Api-Key:", VALUE],
    ],
)
def test_empty_secret_value_means_credential_is_next_token(argv: list[str]) -> None:
    # Review round 2: a sensitive name with an empty value (split header
    # line, --flag=, NAME=) redacted the empty value and left the actual
    # credential as the next bare token, in every report format.
    redacted = redact_command_args(argv)
    assert VALUE not in " ".join(redacted)
    assert REDACTED in " ".join(redacted)
    assert VALUE not in redact_command_text(" ".join(argv))


def test_joined_string_is_refused_at_argv_boundary() -> None:
    # str satisfies Sequence[str] for the type checker but iterates
    # character by character, failing open. The argv API refuses it.
    with pytest.raises(TypeError):
        redact_command_args(f"server --api-key {VALUE}")  # type: ignore[arg-type]
