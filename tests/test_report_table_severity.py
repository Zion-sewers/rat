"""Adversarial tests for severity-ordered table truncation (rat #136).

Defect: ``FuzzReport.to_table`` rendered ``findings[:20]`` in fuzz order,
so a CRITICAL finding at position 25 was invisible in the default
human-readable output, the exact surface an operator triages from.

Contract under test:
- Findings render in severity order (critical first); equal severities
  keep fuzz order (stable sort).
- Every critical/high finding renders in full, even when critical/high
  alone exceed the 20-finding cap.
- Only medium-and-below findings are truncated, and the "... and N more
  findings" count is exact in every shape, including overflow.
"""

from __future__ import annotations

import io
import re

from mcp_guard.closed_types import RuleId, Severity
from mcp_guard.delivery import DeliveryStatus
from mcp_guard.fuzzer import FuzzResult, ResultCategory
from mcp_guard.report import _SEVERITY_RANK, FuzzReport

_FINDING_LINE = re.compile(r"\[(\w+)\] (tool\d+) ::")


def _finding(index: int, severity: Severity) -> FuzzResult:
    return FuzzResult(
        tool_name=f"tool{index:02d}",
        probe_name="q",
        payload_value=f"payload-{index:02d}",
        category=ResultCategory.FINDING,
        rule_id=RuleId.SHELL_INJECTION,
        severity=severity,
        detail="finding",
        response_preview="invalid input",
        delivery=DeliveryStatus.DELIVERED,
    )


def _table(results: list[FuzzResult]) -> str:
    report = FuzzReport(
        server_command="fake",
        tools_fuzzed=len({r.tool_name for r in results}) or 1,
        total_payloads=len(results),
        results=results,
    )
    out = io.StringIO()
    report.to_table(out)
    return out.getvalue()


def _rendered(table: str) -> list[tuple[str, str]]:
    """(severity, tool) pairs in rendered order, FINDINGS section only."""
    section = table.split("FINDINGS", 1)[1]
    return _FINDING_LINE.findall(section)


def test_critical_at_position_25_is_visible_and_first() -> None:
    """The rat #136 scenario: 24 mediums fuzz before one critical."""
    results = [_finding(i, Severity.MEDIUM) for i in range(24)]
    results.append(_finding(24, Severity.CRITICAL))
    table = _table(results)
    rendered = _rendered(table)
    assert rendered[0] == ("CRITICAL", "tool24")
    assert len(rendered) == 20
    assert "... and 5 more findings" in table


def test_all_critical_render_even_past_the_cap() -> None:
    """25 criticals plus 5 mediums: no critical is truncated, ever."""
    results = [_finding(i, Severity.MEDIUM) for i in range(5)]
    results += [_finding(5 + i, Severity.CRITICAL) for i in range(25)]
    table = _table(results)
    rendered = _rendered(table)
    assert len(rendered) == 25
    assert all(severity == "CRITICAL" for severity, _tool in rendered)
    assert {tool for _severity, tool in rendered} == {f"tool{5 + i:02d}" for i in range(25)}
    assert "... and 5 more findings" in table


def test_high_findings_render_in_full_and_fill_before_info() -> None:
    """Highs fuzzed last still render; infos absorb the truncation."""
    results = [_finding(i, Severity.INFO) for i in range(20)]
    results += [_finding(20 + i, Severity.HIGH) for i in range(3)]
    table = _table(results)
    rendered = _rendered(table)
    assert rendered[:3] == [("HIGH", "tool20"), ("HIGH", "tool21"), ("HIGH", "tool22")]
    assert len(rendered) == 20
    assert sum(1 for severity, _tool in rendered if severity == "INFO") == 17
    assert "... and 3 more findings" in table


def test_severity_order_is_stable_within_a_severity() -> None:
    """Mixed severities sort critical-first; fuzz order breaks ties."""
    severities = [
        Severity.INFO,
        Severity.MEDIUM,
        Severity.CRITICAL,
        Severity.LOW,
        Severity.MEDIUM,
        Severity.HIGH,
        Severity.CRITICAL,
    ]
    results = [_finding(i, severity) for i, severity in enumerate(severities)]
    table = _table(results)
    assert _rendered(table) == [
        ("CRITICAL", "tool02"),
        ("CRITICAL", "tool06"),
        ("HIGH", "tool05"),
        ("MEDIUM", "tool01"),
        ("MEDIUM", "tool04"),
        ("LOW", "tool03"),
        ("INFO", "tool00"),
    ]
    assert "more findings" not in table


def test_exactly_at_cap_renders_everything_without_truncation_note() -> None:
    results = [_finding(i, Severity.MEDIUM) for i in range(20)]
    table = _table(results)
    assert len(_rendered(table)) == 20
    assert "more findings" not in table


def test_one_past_cap_truncates_exactly_one() -> None:
    results = [_finding(i, Severity.LOW) for i in range(21)]
    table = _table(results)
    assert len(_rendered(table)) == 20
    assert "... and 1 more findings" in table


def test_no_findings_renders_no_findings_section() -> None:
    table = _table([])
    assert "FINDINGS" not in table
    assert "more findings" not in table


def test_severity_rank_covers_the_closed_severity_set() -> None:
    """A new Severity member must get a rank, not a silent KeyError path
    discovered in production output."""
    assert set(_SEVERITY_RANK) == set(Severity)
    ranks = [_SEVERITY_RANK[severity] for severity in Severity]
    assert ranks == sorted(ranks)
