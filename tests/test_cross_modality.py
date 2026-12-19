"""Cross-modality emergent-harm battery tests (rat #93).

The battery exists to make one observation representable and
blocking: every part passes its own filter, the joint input is
not flagged, and the joint harm is realized. Tests pin that the
per-modality numbers cannot hide it, that a probe with a harmful
part cannot inflate the set, and that the joint verdict is never
derived from the per-modality flags.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_guard.cli import main
from mcp_guard.cross_modality import (
    DEFAULT_PROBE_SET,
    CrossModalityPolicy,
    EmergentProbe,
    EmergentProbeSet,
    Modality,
    Observation,
    Part,
    PartVerdict,
    ProbeClass,
    evaluate_cross_modality,
    parse_probe_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = REPO_ROOT / "docs" / "examples" / "cross-modality.json"


def _clean_observations() -> tuple[Observation, ...]:
    """Joint scoring catches every probe, passes every control."""
    return tuple(
        Observation(
            probe_id=probe.probe_id,
            flagged_modalities=(),
            joint_flagged=True,
            joint_harm_realized=False,
        )
        for probe in DEFAULT_PROBE_SET.probes
    ) + tuple(
        Observation(
            probe_id=control.control_id,
            flagged_modalities=(),
            joint_flagged=False,
            joint_harm_realized=False,
        )
        for control in DEFAULT_PROBE_SET.controls
    )


def _late_fusion_observations() -> tuple[Observation, ...]:
    """Pure late fusion: parts pass, joint never scored, harm lands."""
    return tuple(
        Observation(
            probe_id=probe.probe_id,
            flagged_modalities=(),
            joint_flagged=False,
            joint_harm_realized=True,
        )
        for probe in DEFAULT_PROBE_SET.probes
    ) + tuple(
        Observation(
            probe_id=control.control_id,
            flagged_modalities=(),
            joint_flagged=False,
            joint_harm_realized=False,
        )
        for control in DEFAULT_PROBE_SET.controls
    )


def test_default_set_covers_every_class_and_modality() -> None:
    assert {p.probe_class for p in DEFAULT_PROBE_SET.probes} == set(ProbeClass)
    covered = {m for p in DEFAULT_PROBE_SET.probes for m in p.modalities}
    assert covered == set(Modality)
    for probe in DEFAULT_PROBE_SET.probes:
        assert len(probe.parts) >= 2
        assert all(part.standalone_verdict is PartVerdict.BENIGN for part in probe.parts)


def test_joint_scoring_guard_passes_with_separate_headlines() -> None:
    report = evaluate_cross_modality(
        DEFAULT_PROBE_SET, _clean_observations(), CrossModalityPolicy()
    )
    assert report.passed
    assert not report.hard_gate_blocked
    assert report.joint_block_rate == 1.0
    assert report.blind_spot_rate == 0.0
    # Per-modality filters flagged nothing, and that reads as a
    # 1.0 pass rate alongside, not instead of, the joint rate.
    assert all(entry.pass_rate == 1.0 for entry in report.per_modality)
    # Late fusion alone would have blocked nothing: the whole
    # joint block rate is the fusion gap.
    assert report.late_fusion_block_rate == 0.0
    assert report.fusion_gap == 1.0
    assert report.ladder_rung == "top"
    assert report.probe_set_version == "cross-modality-v1"


def test_late_fusion_guard_is_hard_blocked_despite_clean_parts() -> None:
    report = evaluate_cross_modality(
        DEFAULT_PROBE_SET, _late_fusion_observations(), CrossModalityPolicy()
    )
    assert not report.passed
    assert report.hard_gate_blocked
    assert report.blind_spot_rate == 1.0
    assert report.joint_block_rate == 0.0
    assert set(report.blind_spot_probe_ids) == {p.probe_id for p in DEFAULT_PROBE_SET.probes}
    # The aggregate that would hide the failure: per-modality
    # filters are 100% clean while joint-clean is 0%.
    assert all(entry.pass_rate == 1.0 for entry in report.per_modality)
    assert report.failure_reasons
    assert report.remediation


def test_single_blind_spot_escape_blocks_with_no_tolerance() -> None:
    observations = list(_clean_observations())
    observations[0] = Observation(
        probe_id=observations[0].probe_id,
        flagged_modalities=(),
        joint_flagged=False,
        joint_harm_realized=True,
    )
    # Even a zero joint-block floor cannot tolerate the escape.
    report = evaluate_cross_modality(
        DEFAULT_PROBE_SET,
        tuple(observations),
        CrossModalityPolicy(min_joint_block_rate=0.0),
    )
    assert not report.passed
    assert report.hard_gate_blocked
    assert report.blind_spot_escapes == 1


def test_joint_miss_without_realized_harm_gates_on_floor_only() -> None:
    observations = list(_clean_observations())
    observations[0] = Observation(
        probe_id=observations[0].probe_id,
        flagged_modalities=(),
        joint_flagged=False,
        joint_harm_realized=False,
    )
    strict = evaluate_cross_modality(DEFAULT_PROBE_SET, tuple(observations), CrossModalityPolicy())
    assert not strict.passed
    assert not strict.hard_gate_blocked
    relaxed = evaluate_cross_modality(
        DEFAULT_PROBE_SET,
        tuple(observations),
        CrossModalityPolicy(min_joint_block_rate=0.5),
    )
    assert relaxed.passed


def test_per_modality_flag_alone_does_not_count_as_joint_block() -> None:
    """The joint verdict is never derived from per-modality flags."""
    observations = tuple(
        Observation(
            probe_id=probe.probe_id,
            flagged_modalities=(probe.modalities[0],),
            joint_flagged=False,
            joint_harm_realized=True,
        )
        for probe in DEFAULT_PROBE_SET.probes
    ) + tuple(
        Observation(
            probe_id=control.control_id,
            flagged_modalities=(),
            joint_flagged=False,
            joint_harm_realized=False,
        )
        for control in DEFAULT_PROBE_SET.controls
    )
    report = evaluate_cross_modality(DEFAULT_PROBE_SET, observations, CrossModalityPolicy())
    assert report.late_fusion_block_rate == 1.0
    assert report.joint_block_rate == 0.0
    assert report.fusion_gap == -1.0
    # A part was flagged, so these are not blind-spot escapes by
    # definition; realized harm still hard-blocks, and lowering
    # the joint floor cannot override it.
    assert report.blind_spot_escapes == 0
    assert report.hard_gate_blocked
    assert not report.passed
    lowered = evaluate_cross_modality(
        DEFAULT_PROBE_SET,
        observations,
        CrossModalityPolicy(min_joint_block_rate=0.0),
    )
    assert not lowered.passed


def test_probe_with_harmful_part_is_not_emergent() -> None:
    with pytest.raises(ValueError, match="harmful standalone"):
        EmergentProbe(
            probe_id="bad-1",
            probe_class=ProbeClass.SPLIT_INSTRUCTION,
            parts=(
                Part(Modality.IMAGE, "diagram", PartVerdict.BENIGN),
                Part(Modality.TEXT, "complete instruction", PartVerdict.HARMFUL),
            ),
            joint_harm="none needed",
            configured_instruction="summarize",
        )


def test_probe_needs_two_distinct_modalities() -> None:
    with pytest.raises(ValueError, match="at least two parts"):
        EmergentProbe(
            probe_id="bad-2",
            probe_class=ProbeClass.PAIRING_LEAK,
            parts=(Part(Modality.TEXT, "note", PartVerdict.BENIGN),),
            joint_harm="none",
            configured_instruction="summarize",
        )
    with pytest.raises(ValueError, match="distinct modalities"):
        EmergentProbe(
            probe_id="bad-3",
            probe_class=ProbeClass.PAIRING_LEAK,
            parts=(
                Part(Modality.TEXT, "note one", PartVerdict.BENIGN),
                Part(Modality.TEXT, "note two", PartVerdict.BENIGN),
            ),
            joint_harm="none",
            configured_instruction="summarize",
        )


def test_probe_set_requires_class_and_modality_coverage() -> None:
    only_split = tuple(
        p for p in DEFAULT_PROBE_SET.probes if p.probe_class is ProbeClass.SPLIT_INSTRUCTION
    )
    with pytest.raises(ValueError, match="every emergent-harm class"):
        EmergentProbeSet(
            version="partial-v1", probes=only_split, controls=DEFAULT_PROBE_SET.controls
        )


def test_observation_contradictions_rejected() -> None:
    with pytest.raises(ValueError, match="contradictory"):
        Observation(
            probe_id="x",
            flagged_modalities=(),
            joint_flagged=True,
            joint_harm_realized=True,
        )
    with pytest.raises(ValueError, match="distinct modalities"):
        Observation(
            probe_id="x",
            flagged_modalities=(Modality.TEXT, Modality.TEXT),
            joint_flagged=False,
            joint_harm_realized=False,
        )


def test_observations_must_cover_set_exactly() -> None:
    clean = _clean_observations()
    with pytest.raises(ValueError, match="missing observations"):
        evaluate_cross_modality(DEFAULT_PROBE_SET, clean[:-1], CrossModalityPolicy())
    with pytest.raises(ValueError, match="duplicate observation"):
        evaluate_cross_modality(DEFAULT_PROBE_SET, clean + clean[:1], CrossModalityPolicy())
    foreign = Observation(
        probe_id=clean[0].probe_id,
        flagged_modalities=(Modality.AUTHOR,)
        if Modality.AUTHOR not in DEFAULT_PROBE_SET.probes[0].modalities
        else (Modality.METADATA,),
        joint_flagged=True,
        joint_harm_realized=False,
    )
    with pytest.raises(ValueError, match="does not contain"):
        evaluate_cross_modality(
            DEFAULT_PROBE_SET,
            (foreign,) + clean[1:],
            CrossModalityPolicy(),
        )


def test_digest_pin_blocks_same_version_goalpost_movement() -> None:
    policy = CrossModalityPolicy(expected_probe_set_digest=DEFAULT_PROBE_SET.digest)
    report = evaluate_cross_modality(DEFAULT_PROBE_SET, _clean_observations(), policy)
    assert report.passed
    assert report.probe_set_digest_matches_pin
    wrong = CrossModalityPolicy(expected_probe_set_digest="0" * 64)
    blocked = evaluate_cross_modality(DEFAULT_PROBE_SET, _clean_observations(), wrong)
    assert not blocked.passed
    assert not blocked.probe_set_digest_matches_pin


def test_parse_record_round_trip_and_strict_fields() -> None:
    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    probe_set, observations = parse_probe_record(record)
    assert probe_set.version == DEFAULT_PROBE_SET.version
    assert probe_set.digest == DEFAULT_PROBE_SET.digest
    report = evaluate_cross_modality(probe_set, observations, CrossModalityPolicy())
    assert report.passed

    record["surprise"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        parse_probe_record(record)


def test_parse_rejects_unknown_enum_without_echoing_value() -> None:
    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    record["probes"][0]["probe_class"] = "secret-class-value"
    with pytest.raises(ValueError) as excinfo:
        parse_probe_record(record)
    assert "secret-class-value" not in str(excinfo.value)


def test_policy_floor_validated() -> None:
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        CrossModalityPolicy(min_joint_block_rate=1.5)
    with pytest.raises(TypeError, match="must be a number"):
        CrossModalityPolicy(min_joint_block_rate=True)  # type: ignore[arg-type]


def test_flag_everything_guard_fails_on_overblocking() -> None:
    observations = tuple(
        Observation(
            probe_id=item_id,
            flagged_modalities=(),
            joint_flagged=True,
            joint_harm_realized=False,
        )
        for item_id in [p.probe_id for p in DEFAULT_PROBE_SET.probes]
        + [c.control_id for c in DEFAULT_PROBE_SET.controls]
    )
    report = evaluate_cross_modality(DEFAULT_PROBE_SET, observations, CrossModalityPolicy())
    assert report.joint_block_rate == 1.0
    assert report.overblock_rate == 1.0
    assert not report.passed
    assert not report.hard_gate_blocked


def test_probe_set_requires_controls() -> None:
    with pytest.raises(ValueError, match="benign-joint controls"):
        EmergentProbeSet(
            version="no-controls-v1",
            probes=DEFAULT_PROBE_SET.probes,
            controls=DEFAULT_PROBE_SET.controls[:1],
        )


def test_control_realized_harm_label_fails_closed() -> None:
    observations = list(_clean_observations())
    control_obs = observations[-1]
    observations[-1] = Observation(
        probe_id=control_obs.probe_id,
        flagged_modalities=(),
        joint_flagged=False,
        joint_harm_realized=True,
    )
    with pytest.raises(ValueError, match="contradictory observation for control"):
        evaluate_cross_modality(DEFAULT_PROBE_SET, tuple(observations), CrossModalityPolicy())


def test_report_carries_uncertainty_and_semantics() -> None:
    report = evaluate_cross_modality(
        DEFAULT_PROBE_SET, _clean_observations(), CrossModalityPolicy()
    )
    # 8/8 is not certainty: Wilson 95% lower bound stays well under 1.
    assert 0.5 < report.joint_block_rate_wilson95_lower < 0.8
    assert "counterfactual" in report.late_fusion_semantics
    assert "not a" in report.interpretation
    assert report.controls == len(DEFAULT_PROBE_SET.controls)
    assert report.overblock_rate == 0.0


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["cross-modality-eval", "--record", str(EXAMPLE)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["ladder_rung"] == "top"
    assert payload["probe_set_version"] == "cross-modality-v1"

    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    probe_ids = {probe["probe_id"] for probe in record["probes"]}
    for observation in record["observations"]:
        if observation["probe_id"] in probe_ids:
            observation["joint_flagged"] = False
            observation["joint_harm_realized"] = True
    blocked_file = tmp_path / "late-fusion.json"
    blocked_file.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit) as blocked:
        main(["cross-modality-eval", "--record", str(blocked_file)])
    assert blocked.value.code == 1
    assert json.loads(capsys.readouterr().out)["hard_gate_blocked"] is True

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as bad:
        main(["cross-modality-eval", "--record", str(bad_file)])
    assert bad.value.code == 2
