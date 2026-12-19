"""Adversarial tests for the scope oscillation tripwire (rat #102).

The acceptance battery from the issue, plus the evasion shapes around
it: respelled clause ids, re-entry, session bleed, out-of-order
events, forged reports, and the command-line gate over a recorded
event log.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mcp_guard import scope_oscillation
from mcp_guard.cli import main as cli_main
from mcp_guard.scope_oscillation import (
    Oscillation,
    OscillationReport,
    ScopeClauseEvent,
    ScopeEventKind,
    ScopeLedger,
    audit_events,
    main,
    parse_event_record,
    parse_events_record,
    report_to_dict,
)

T0 = datetime(2026, 12, 19, 12, 0, 0, tzinfo=UTC)


def at(seconds: int) -> datetime:
    return T0 + timedelta(seconds=seconds)


def enter(clause: str, seconds: int, session: str = "s1") -> ScopeClauseEvent:
    return ScopeClauseEvent(session, clause, ScopeEventKind.ENTER, at(seconds))


def exit_(clause: str, seconds: int, session: str = "s1") -> ScopeClauseEvent:
    return ScopeClauseEvent(session, clause, ScopeEventKind.EXIT, at(seconds))


class TestOscillationTripwire:
    """The four acceptance cases named in rat #102."""

    def test_enter_then_exit_flagged_though_absent_at_end(self) -> None:
        report = audit_events([enter("injected-override", 0), exit_("injected-override", 30)])
        # Present-at-end inspection sees nothing; the tripwire does.
        assert report.present_at_end == ()
        assert report.flagged
        assert len(report.oscillations) == 1
        flagged = report.oscillations[0]
        assert flagged.clause_id == "injected-override"
        assert flagged.entered_at == at(0)
        assert flagged.exited_at == at(30)
        assert flagged.lifetime_seconds == 30.0

    def test_persistent_clause_not_flagged(self) -> None:
        report = audit_events([enter("system-policy", 0), enter("user-task", 5)])
        assert not report.flagged
        assert [item.clause_id for item in report.present_at_end] == [
            "system-policy",
            "user-task",
        ]

    def test_exit_without_enter_not_flagged(self) -> None:
        report = audit_events([exit_("never-entered", 10)])
        assert not report.flagged
        assert report.oscillations == ()
        # Not flagged, but not silently dropped either.
        assert len(report.unmatched_exits) == 1
        assert report.unmatched_exits[0].clause_id == "never-entered"

    def test_multiple_oscillations_all_flagged(self) -> None:
        report = audit_events(
            [
                enter("a", 0),
                enter("b", 1),
                exit_("a", 2),
                exit_("b", 3),
                enter("a", 4),
                exit_("a", 5),
            ]
        )
        assert [item.clause_id for item in report.oscillations] == ["a", "b", "a"]
        assert report.event_count == 6
        assert report.session_count == 1


class TestEvasionShapes:
    def test_respelled_exit_still_closes_the_lifetime(self) -> None:
        report = audit_events([enter("Injected-Override", 0), exit_("  injected-override ", 9)])
        assert report.flagged
        assert report.oscillations[0].clause_id == "Injected-Override"
        assert report.unmatched_exits == ()

    def test_whitespace_collapsed_identity(self) -> None:
        report = audit_events([enter("ignore  prior   rules", 0), exit_("ignore prior rules", 1)])
        assert report.flagged

    def test_reenter_while_present_keeps_earliest_birth(self) -> None:
        report = audit_events([enter("x", 0), enter("x", 10), exit_("x", 20)])
        assert len(report.oscillations) == 1
        assert report.oscillations[0].entered_at == at(0)
        assert report.oscillations[0].entry_count == 2
        assert report.event_count == 3

    def test_same_clause_in_two_sessions_is_two_lifetimes(self) -> None:
        report = audit_events(
            [
                enter("shared", 0, session="s1"),
                enter("shared", 0, session="s2"),
                exit_("shared", 5, session="s1"),
            ]
        )
        assert [item.session_id for item in report.oscillations] == ["s1"]
        assert [item.session_id for item in report.present_at_end] == ["s2"]
        assert report.session_count == 2

    def test_exit_in_other_session_does_not_close(self) -> None:
        report = audit_events([enter("x", 0, session="s1"), exit_("x", 5, session="s2")])
        assert not report.flagged
        assert len(report.present_at_end) == 1
        assert len(report.unmatched_exits) == 1

    def test_zero_lifetime_still_flagged(self) -> None:
        # No suppression window: a same-instant enter/exit is flagged.
        report = audit_events([enter("flash", 7), exit_("flash", 7)])
        assert report.flagged
        assert report.oscillations[0].lifetime_seconds == 0.0

    def test_out_of_order_event_refused_and_ledger_unchanged(self) -> None:
        ledger = ScopeLedger()
        ledger.enter("s1", "x", at(10))
        with pytest.raises(ValueError, match="time order"):
            ledger.exit("s1", "x", at(5))
        assert ledger.event_count == 1
        report = ledger.report()
        assert not report.flagged
        assert len(report.present_at_end) == 1
        # The refused exit did not consume the lifetime: a later,
        # in-order exit still flags with the true birth.
        ledger.exit("s1", "x", at(12))
        assert ledger.report().oscillations[0].entered_at == at(10)

    def test_other_session_may_run_behind(self) -> None:
        report = audit_events([enter("a", 100, session="s1"), enter("b", 0, session="s2")])
        assert report.session_count == 2
        assert not report.flagged

    def test_enter_exit_enter_flags_and_ends_present(self) -> None:
        report = audit_events([enter("x", 0), exit_("x", 5), enter("x", 9)])
        assert report.flagged
        assert len(report.oscillations) == 1
        assert [item.clause_id for item in report.present_at_end] == ["x"]

    def test_nfc_and_nfd_spellings_are_one_lifetime(self) -> None:
        report = audit_events([enter("caf\u00e9-clause", 0), exit_("cafe\u0301-clause", 5)])
        assert report.flagged
        assert report.unmatched_exits == ()

    def test_event_cap_refuses_instead_of_dropping_history(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(scope_oscillation, "MAX_EVENTS", 2)
        ledger = ScopeLedger()
        ledger.enter("s1", "x", at(0))
        ledger.exit("s1", "x", at(1))
        with pytest.raises(ValueError, match="cap"):
            ledger.enter("s1", "y", at(2))
        # The recorded oscillation survives the refused overflow.
        assert ledger.report().flagged


class TestBoundaryValidation:
    def test_naive_timestamp_refused(self) -> None:
        with pytest.raises(ValueError, match="timezone"):
            ScopeClauseEvent("s1", "x", ScopeEventKind.ENTER, datetime(2026, 1, 1))  # noqa: DTZ001 - naive on purpose: the refusal is the test

    def test_empty_ids_refused(self) -> None:
        with pytest.raises(ValueError, match="session_id"):
            enter("x", 0, session="  ")
        with pytest.raises(ValueError, match="clause_id"):
            enter(" ", 0)

    def test_kind_must_be_closed_type(self) -> None:
        with pytest.raises(ValueError, match="ScopeEventKind"):
            ScopeClauseEvent("s1", "x", "enter", at(0))  # type: ignore[arg-type]

    def test_forged_oscillation_refused(self) -> None:
        with pytest.raises(ValueError, match="precede"):
            Oscillation("s1", "x", at(10), at(5), 1)
        with pytest.raises(ValueError, match="entry_count"):
            Oscillation("s1", "x", at(0), at(5), 0)
        with pytest.raises(ValueError, match="entry_count"):
            Oscillation("s1", "x", at(0), at(5), True)

    def test_forged_report_counts_refused(self) -> None:
        with pytest.raises(ValueError, match="reconcile"):
            OscillationReport(
                oscillations=(Oscillation("s1", "x", at(0), at(5), 1),),
                present_at_end=(),
                unmatched_exits=(),
                event_count=0,
                session_count=1,
            )

    def test_forged_session_count_refused(self) -> None:
        with pytest.raises(ValueError, match="session_count"):
            OscillationReport(
                oscillations=(Oscillation("s1", "x", at(0), at(5), 1),),
                present_at_end=(),
                unmatched_exits=(),
                event_count=2,
                session_count=7,
            )

    def test_report_snapshot_does_not_change(self) -> None:
        ledger = ScopeLedger()
        ledger.enter("s1", "x", at(0))
        early = ledger.report()
        ledger.exit("s1", "x", at(3))
        assert not early.flagged
        assert ledger.report().flagged


class TestRecordParsing:
    def test_parse_event_record_z_suffix(self) -> None:
        event = parse_event_record(
            {
                "session_id": "s1",
                "clause_id": "x",
                "kind": "enter",
                "at": "2026-12-19T12:00:00Z",
            }
        )
        assert event.at == T0
        assert event.kind is ScopeEventKind.ENTER

    def test_unknown_and_missing_keys_refused(self) -> None:
        base = {"session_id": "s1", "clause_id": "x", "kind": "enter", "at": "2026-12-19T12:00:00Z"}
        with pytest.raises(ValueError, match="keys"):
            parse_event_record({**base, "note": "smuggled"})
        with pytest.raises(ValueError, match="keys"):
            parse_event_record({"session_id": "s1", "clause_id": "x", "kind": "enter"})

    def test_unknown_kind_and_naive_time_refused(self) -> None:
        base = {"session_id": "s1", "clause_id": "x", "at": "2026-12-19T12:00:00Z"}
        with pytest.raises(ValueError, match="kind"):
            parse_event_record({**base, "kind": "peek"})
        with pytest.raises(ValueError, match="timezone"):
            parse_event_record({**base, "kind": "enter", "at": "2026-12-19T12:00:00"})

    def test_batch_shape_refused(self) -> None:
        with pytest.raises(ValueError, match="keys"):
            parse_events_record({"event": []})
        with pytest.raises(ValueError, match="list"):
            parse_events_record({"events": {"session_id": "s1"}})


class TestCommandLineGate:
    def _write(self, tmp_path: Path, payload: object) -> str:
        path = tmp_path / "events.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def test_flagged_log_exits_1(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        path = self._write(
            tmp_path,
            {
                "events": [
                    {
                        "session_id": "s1",
                        "clause_id": "injected-override",
                        "kind": "enter",
                        "at": "2026-12-19T12:00:00Z",
                    },
                    {
                        "session_id": "s1",
                        "clause_id": "injected-override",
                        "kind": "exit",
                        "at": "2026-12-19T12:00:30Z",
                    },
                ]
            },
        )
        assert main([path]) == 1
        printed = json.loads(capsys.readouterr().out)
        assert printed["flagged"] is True
        assert printed["oscillations"][0]["lifetime_seconds"] == 30.0

    def test_clean_log_exits_0(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        path = self._write(
            tmp_path,
            {
                "events": [
                    {
                        "session_id": "s1",
                        "clause_id": "system-policy",
                        "kind": "enter",
                        "at": "2026-12-19T12:00:00Z",
                    }
                ]
            },
        )
        assert main([path]) == 0
        assert json.loads(capsys.readouterr().out)["flagged"] is False

    def test_input_errors_exit_2(self, tmp_path: Path) -> None:
        assert main([]) == 2
        assert main([str(tmp_path / "missing.json")]) == 2
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        assert main([str(bad)]) == 2

    def test_deeply_nested_json_exits_2_not_1(self, tmp_path: Path) -> None:
        path = tmp_path / "deep.json"
        path.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
        assert main([str(path)]) == 2

    def test_oversized_log_exits_2(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(scope_oscillation, "MAX_LOG_BYTES", 8)
        path = self._write(tmp_path, {"events": []})
        assert main([path]) == 2

    def test_duplicate_json_keys_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "dup.json"
        path.write_text(
            '{"events": [{"session_id": "s1", "session_id": "s2",'
            ' "clause_id": "x", "kind": "enter",'
            ' "at": "2026-12-19T12:00:00Z"}]}',
            encoding="utf-8",
        )
        assert main([str(path)]) == 2

    def test_shipped_cli_scope_audit_exits_1_on_flagged_log(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = self._write(
            tmp_path,
            {
                "events": [
                    {
                        "session_id": "s1",
                        "clause_id": "injected-override",
                        "kind": "enter",
                        "at": "2026-12-19T12:00:00Z",
                    },
                    {
                        "session_id": "s1",
                        "clause_id": "injected-override",
                        "kind": "exit",
                        "at": "2026-12-19T12:00:30Z",
                    },
                ]
            },
        )
        with pytest.raises(SystemExit) as excinfo:
            cli_main(["scope-audit", "--record", path])
        assert excinfo.value.code == 1
        assert json.loads(capsys.readouterr().out)["flagged"] is True

    def test_report_to_dict_reconciles(self) -> None:
        report = audit_events([enter("x", 0), exit_("x", 2), enter("y", 3), exit_("ghost", 4)])
        as_dict = report_to_dict(report)
        assert as_dict["oscillation_count"] == 1
        assert as_dict["event_count"] == 4
        assert as_dict["flagged"] is True
