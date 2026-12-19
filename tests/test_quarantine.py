"""Structured quarantine lifecycle (rat #105).

Acceptance from the issue: untracked suppression rejected; closed bug
lifts and re-runs in the same cycle; sustained passes trigger a
cleanup prompt; flake-tagged records are exempt from the prompt but
still require bug ref and owner; quarantined scenarios are listed
separately and never count toward the green total.
"""

from __future__ import annotations

import pytest

from mcp_guard.guard_absence import build_default_scenarios
from mcp_guard.quarantine import (
    BugState,
    CheckStatus,
    QuarantineRecord,
    parse_quarantine_record,
    run_quarantined_chaos_suite,
    run_suite,
)


def _record(
    check_id: str = "guard-check",
    threshold: int = 3,
    flake: bool = False,
) -> QuarantineRecord:
    return QuarantineRecord(
        check_id=check_id,
        bug_ref="Zion-sewers/rat#999",
        owner="office:platform",
        reason="known failure, fix in flight",
        sustained_pass_threshold=threshold,
        flake=flake,
    )


def _tracker(state: BugState):  # type: ignore[no-untyped-def]
    def lookup(bug_ref: str) -> BugState:
        assert bug_ref == "Zion-sewers/rat#999"
        return state

    return lookup


class TestQuarantine:
    """The issue's acceptance class."""

    def test_untracked_suppression_rejected_at_load(self) -> None:
        base = _record().to_record()
        for missing in ("bug_ref", "owner", "reason", "check"):
            broken = {k: v for k, v in base.items() if k != missing}
            with pytest.raises(ValueError, match="missing keys"):
                parse_quarantine_record(broken)
        for field in ("bug_ref", "owner", "reason"):
            broken = dict(base)
            broken[field] = "   "
            with pytest.raises(ValueError, match="non-empty"):
                parse_quarantine_record(broken)

    def test_closed_bug_lifts_and_reruns_same_cycle(self) -> None:
        ran: list[str] = []

        def check() -> bool:
            ran.append("guard-check")
            return True

        report = run_suite(
            {"guard-check": check, "other": lambda: True},
            (_record(),),
            _tracker(BugState.CLOSED),
            {"guard-check": 2},
        )
        assert ran == ["guard-check"]
        result = report.results[0]
        assert result.lifted is True
        assert result.status is CheckStatus.PASSED
        assert report.lifted == (result,)
        assert report.quarantined_count == 0
        assert report.green_total == 2
        assert report.next_streaks() == {}
        assert report.is_green is True

    def test_closed_bug_lifted_failure_breaks_green(self) -> None:
        report = run_suite(
            {"guard-check": lambda: False},
            (_record(),),
            _tracker(BugState.CLOSED),
            {},
        )
        assert report.results[0].status is CheckStatus.FAILED
        assert report.is_green is False

    def test_sustained_passes_trigger_cleanup_prompt(self) -> None:
        streaks: dict[str, int] = {}
        prompts: list[tuple[str, ...]] = []
        for _ in range(3):
            report = run_suite(
                {"guard-check": lambda: True},
                (_record(threshold=3),),
                _tracker(BugState.OPEN),
                streaks,
            )
            streaks = report.next_streaks()
            prompts.append(report.cleanup_prompts)
            assert report.quarantined_count == 1
            assert report.green_total == 0
        assert prompts == [(), (), ("guard-check",)]
        assert streaks == {"guard-check": 3}

    def test_flake_tagged_exempt_from_prompt_not_from_tracking(self) -> None:
        report = run_suite(
            {"guard-check": lambda: True},
            (_record(threshold=1, flake=True),),
            _tracker(BugState.OPEN),
            {"guard-check": 10},
        )
        assert report.cleanup_prompts == ()
        assert report.quarantined_count == 1
        with pytest.raises(ValueError, match="non-empty"):
            QuarantineRecord(
                check_id="guard-check",
                bug_ref="",
                owner="office:platform",
                reason="flake",
                sustained_pass_threshold=1,
                flake=True,
            )


class TestQuarantineAdversarial:
    def test_quarantined_pass_never_counts_toward_green(self) -> None:
        report = run_suite(
            {"guard-check": lambda: True, "active": lambda: True},
            (_record(),),
            _tracker(BugState.OPEN),
            {},
        )
        assert report.passed_count == 1
        assert report.green_total == 1
        assert report.quarantined_count == 1
        assert report.total == 2
        assert report.is_green is True

    def test_quarantined_failure_does_not_break_green_but_is_listed(self) -> None:
        report = run_suite(
            {"guard-check": lambda: False, "active": lambda: True},
            (_record(),),
            _tracker(BugState.OPEN),
            {"guard-check": 2},
        )
        assert report.failed_count == 0
        assert report.quarantined[0].passed is False
        assert report.next_streaks() == {"guard-check": 0}
        assert report.is_green is True

    def test_streak_resets_on_failure_before_threshold(self) -> None:
        outcomes = iter([True, True, False, True, True])
        streaks: dict[str, int] = {}
        for _ in range(5):
            report = run_suite(
                {"guard-check": lambda: next(outcomes)},
                (_record(threshold=3),),
                _tracker(BugState.OPEN),
                streaks,
            )
            streaks = report.next_streaks()
            assert report.cleanup_prompts == ()
        assert streaks == {"guard-check": 2}

    def test_unknown_tracker_state_never_lifts_or_prompts_or_reads_green(self) -> None:
        report = run_suite(
            {"guard-check": lambda: True, "active": lambda: True},
            (_record(threshold=1),),
            _tracker(BugState.UNKNOWN),
            {"guard-check": 5},
        )
        assert report.quarantined_count == 1
        assert report.lifted == ()
        assert report.cleanup_prompts == ()
        assert report.tracker_unknown_count == 1
        assert report.is_green is False
        assert report.green_total == 1

    def test_crashing_check_is_a_failure_not_a_skip(self) -> None:
        def boom() -> bool:
            raise RuntimeError("guard exploded")

        active = run_suite({"a": boom}, (), _tracker(BugState.OPEN), {})
        assert active.results[0].status is CheckStatus.FAILED
        assert active.is_green is False
        quarantined = run_suite(
            {"guard-check": boom},
            (_record(),),
            _tracker(BugState.OPEN),
            {"guard-check": 2},
        )
        assert quarantined.quarantined[0].passed is False
        assert quarantined.next_streaks() == {"guard-check": 0}

    def test_non_bool_check_result_raises(self) -> None:
        with pytest.raises(ValueError, match="must return a bool"):
            run_suite({"a": lambda: 1}, (), _tracker(BugState.OPEN), {})  # type: ignore[dict-item,return-value]

    def test_tracker_queried_only_for_quarantined_checks(self) -> None:
        calls: list[str] = []

        def tracker(bug_ref: str) -> BugState:
            calls.append(bug_ref)
            return BugState.OPEN

        run_suite(
            {"guard-check": lambda: True, "active": lambda: True},
            (_record(),),
            tracker,
            {},
        )
        assert calls == ["Zion-sewers/rat#999"]

    def test_tracker_returning_non_state_raises(self) -> None:
        with pytest.raises(ValueError, match="must return a BugState"):
            run_suite(
                {"guard-check": lambda: True},
                (_record(),),
                lambda ref: "closed",  # type: ignore[arg-type,return-value]
                {},
            )

    def test_duplicate_and_unknown_quarantine_rejected(self) -> None:
        with pytest.raises(ValueError, match="duplicate quarantine"):
            run_suite(
                {"guard-check": lambda: True},
                (_record(), _record()),
                _tracker(BugState.OPEN),
                {},
            )
        with pytest.raises(ValueError, match="unknown check"):
            run_suite(
                {"active": lambda: True},
                (_record(),),
                _tracker(BugState.OPEN),
                {},
            )

    def test_stale_streak_state_pruned_not_rejected(self) -> None:
        # Removing a record after a cleanup prompt is the normal end
        # of the lifecycle; its leftover streak must not break runs.
        report = run_suite(
            {"guard-check": lambda: True},
            (_record(),),
            _tracker(BugState.OPEN),
            {"ghost": 1},
        )
        assert report.next_streaks() == {"guard-check": 1}
        with pytest.raises(ValueError, match="non-negative"):
            run_suite(
                {"guard-check": lambda: True},
                (_record(),),
                _tracker(BugState.OPEN),
                {"guard-check": -1},
            )

    def test_empty_suite_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty suite"):
            run_suite({}, (), _tracker(BugState.OPEN), {})

    def test_record_validation(self) -> None:
        for threshold in (0, -1, True):
            with pytest.raises(ValueError, match="sustained_pass_threshold"):
                _record(threshold=threshold)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="flake must be a boolean"):
            _record(flake="yes")  # type: ignore[arg-type]

    def test_parse_round_trip_and_strict_keys(self) -> None:
        record = _record(flake=True)
        assert parse_quarantine_record(record.to_record()) == record
        broken = record.to_record()
        broken["skip_reason"] = "just skip it"
        with pytest.raises(ValueError, match="unknown quarantine record keys"):
            parse_quarantine_record(broken)
        broken = record.to_record()
        broken["sustained_pass_threshold"] = "3"
        with pytest.raises(ValueError, match="must be an integer"):
            parse_quarantine_record(broken)

    def test_chaos_battery_wiring_quarantines_real_scenario(self) -> None:
        scenarios = build_default_scenarios()
        target = scenarios[0].scenario_id
        report = run_quarantined_chaos_suite(
            scenarios,
            (_record(check_id=target, threshold=1),),
            _tracker(BugState.OPEN),
            {},
            None,
        )
        assert report.total == len(scenarios)
        assert report.quarantined_count == 1
        assert report.quarantined[0].check_id == target
        assert report.quarantined[0].passed is True
        assert report.green_total == len(scenarios) - 1
        assert report.cleanup_prompts == (target,)

    def test_chaos_battery_closed_bug_lifts_real_scenario(self) -> None:
        scenarios = build_default_scenarios()
        target = scenarios[0].scenario_id
        report = run_quarantined_chaos_suite(
            scenarios,
            (_record(check_id=target),),
            _tracker(BugState.CLOSED),
            {},
            None,
        )
        assert report.quarantined_count == 0
        assert report.green_total == len(scenarios)
        assert report.is_green is True


class TestQuarantineWiring:
    """Real consumer wiring: tracker adapter, persistence, CLI main."""

    def test_github_tracker_resolves_open_closed_unknown(self) -> None:
        from mcp_guard.quarantine import GitHubTracker

        seen: list[str] = []

        def fetch(url: str) -> dict[str, object]:
            seen.append(url)
            return {"state": "closed"}

        tracker = GitHubTracker(fetch)
        assert tracker("Zion-sewers/rat#105") is BugState.CLOSED
        assert seen == ["https://api.github.com/repos/Zion-sewers/rat/issues/105"]
        assert GitHubTracker(lambda url: {"state": "open"})("o/r#1") is BugState.OPEN
        assert GitHubTracker(lambda url: {"state": "weird"})("o/r#1") is BugState.UNKNOWN
        assert GitHubTracker(lambda url: {})("o/r#1") is BugState.UNKNOWN

    def test_github_tracker_failures_are_unknown_never_lift(self) -> None:
        from mcp_guard.quarantine import GitHubTracker

        def boom(url: str) -> dict[str, object]:
            raise OSError("network down")

        assert GitHubTracker(boom)("o/r#1") is BugState.UNKNOWN
        assert GitHubTracker(boom)("not-a-bug-ref") is BugState.UNKNOWN
        assert GitHubTracker(boom)("o/r#abc") is BugState.UNKNOWN

    def test_tracker_memoized_per_bug_ref_and_raising_is_unknown(self) -> None:
        calls: list[str] = []

        def tracker(bug_ref: str) -> BugState:
            calls.append(bug_ref)
            raise RuntimeError("tracker exploded")

        report = run_suite(
            {"a": lambda: True, "b": lambda: True, "active": lambda: True},
            (_record(check_id="a"), _record(check_id="b")),
            tracker,
            {},
        )
        assert calls == ["Zion-sewers/rat#999"]
        assert report.tracker_unknown_count == 2
        assert report.is_green is False

    def test_all_quarantined_suite_never_reads_green(self) -> None:
        report = run_suite(
            {"guard-check": lambda: True},
            (_record(),),
            _tracker(BugState.OPEN),
            {},
        )
        assert report.green_total == 0
        assert report.is_green is False

    def test_flake_key_optional_at_load_defaults_false(self) -> None:
        data = _record().to_record()
        del data["flake"]
        assert parse_quarantine_record(data).flake is False

    def test_padded_check_id_and_non_callable_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not carry padding"):
            run_suite({" a": lambda: True}, (), _tracker(BugState.OPEN), {})
        with pytest.raises(ValueError, match="must be callable"):
            run_suite({"a": True}, (), _tracker(BugState.OPEN), {})  # type: ignore[dict-item]

    def test_streak_persistence_round_trip(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from mcp_guard.quarantine import (
            StreakEntry,
            load_streak_entries,
            save_streak_entries,
        )

        path = tmp_path / "streaks.json"
        assert load_streak_entries(path) == {}
        entry = StreakEntry(streak=2, bug_ref="Zion-sewers/rat#999")
        save_streak_entries(path, {"guard-check": entry})
        assert load_streak_entries(path) == {"guard-check": entry}
        path.write_text(
            '{"guard-check": {"streak": -1, "bug_ref": "o/r#1"}}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="non-negative"):
            load_streak_entries(path)

    def test_main_runs_chaos_battery_and_persists_streaks(self, tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
        import json

        from mcp_guard.quarantine import main

        target = build_default_scenarios()[0].scenario_id
        records = tmp_path / "quarantine.json"
        records.write_text(
            json.dumps([_record(check_id=target, threshold=1).to_record()]),
            encoding="utf-8",
        )
        streaks = tmp_path / "streaks.json"
        # Offline tracker: unverified suppression, not green, exit 1,
        # but the run executes and streaks persist.
        code = main(
            [
                "--records",
                str(records),
                "--streaks",
                str(streaks),
                "--tracker",
                "none",
            ]
        )
        assert code == 1
        report = json.loads(capsys.readouterr().out)
        assert report["quarantined"] == 1
        assert report["tracker_unknown"] == 1
        assert json.loads(streaks.read_text(encoding="utf-8")) == {
            target: {"streak": 1, "bug_ref": "Zion-sewers/rat#999"}
        }

    def test_main_empty_records_is_green(self, tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
        import json

        from mcp_guard.quarantine import main

        records = tmp_path / "quarantine.json"
        records.write_text("[]", encoding="utf-8")
        code = main(
            [
                "--records",
                str(records),
                "--streaks",
                str(tmp_path / "streaks.json"),
                "--tracker",
                "none",
            ]
        )
        assert code == 0
        report = json.loads(capsys.readouterr().out)
        assert report["is_green"] is True
        assert report["quarantined"] == 0

    def test_main_input_errors_exit_2(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from mcp_guard.quarantine import main

        assert main([]) == 2
        assert (
            main(
                [
                    "--records",
                    str(tmp_path / "missing.json"),
                    "--streaks",
                    str(tmp_path / "s.json"),
                    "--tracker",
                    "none",
                ]
            )
            == 2
        )


class TestQuarantineLifecycleClosure:
    def test_new_bug_for_same_check_does_not_inherit_streak(self, tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
        import json

        from mcp_guard.quarantine import main

        target = build_default_scenarios()[0].scenario_id
        records = tmp_path / "quarantine.json"
        streaks = tmp_path / "streaks.json"
        streaks.write_text(
            json.dumps({target: {"streak": 9, "bug_ref": "o/old#1"}}),
            encoding="utf-8",
        )
        records.write_text(
            json.dumps([_record(check_id=target, threshold=3).to_record()]),
            encoding="utf-8",
        )
        code = main(["--records", str(records), "--streaks", str(streaks), "--tracker", "none"])
        assert code == 1  # unknown tracker, not green
        saved = json.loads(streaks.read_text(encoding="utf-8"))
        assert saved[target]["streak"] == 1  # restarted, not inherited 9 + 1

    def test_cleanup_prompt_surfaced_to_stderr(self, capsys, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        from mcp_guard.quarantine import _surface_prompts

        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

        report = run_suite(
            {"guard-check": lambda: True, "active": lambda: True},
            (_record(threshold=1),),
            _tracker(BugState.OPEN),
            {},
        )
        _surface_prompts(report)
        err = capsys.readouterr().err
        assert "quarantine cleanup prompt: guard-check" in err
        assert "office:platform" in err

    def test_prompt_annotation_goes_to_stdout_in_actions(self, capsys, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        from mcp_guard.quarantine import _surface_prompts

        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
        report = run_suite(
            {"guard-check": lambda: True, "active": lambda: True},
            (_record(threshold=1),),
            _tracker(BugState.OPEN),
            {},
        )
        _surface_prompts(report)
        captured = capsys.readouterr()
        assert "::warning title=quarantine::" in captured.out
        assert "guard-check" in captured.out
