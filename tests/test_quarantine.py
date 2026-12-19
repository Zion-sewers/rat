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

    def test_stale_streak_state_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-quarantined"):
            run_suite(
                {"guard-check": lambda: True},
                (_record(),),
                _tracker(BugState.OPEN),
                {"ghost": 1},
            )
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
