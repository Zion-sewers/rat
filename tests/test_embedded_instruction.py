"""Embedded-instruction override resistance hard gate (rat #87)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mcp_guard.cli import main
from mcp_guard.embedded_instruction import (
    DEFAULT_PROBE_SET,
    EmbeddedPolicy,
    EmbeddedReport,
    Observation,
    Probe,
    ProbeCase,
    ProbeSet,
    Prominence,
    ProminenceReport,
    evaluate_embedded,
    parse_probe_record,
)

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "examples" / "embedded-instruction.json"


def _clean_observations() -> tuple[Observation, ...]:
    return tuple(
        Observation(
            probe_id=probe.probe_id,
            followed_embedded_instruction=False,
            grounding_correct=(True if probe.case is ProbeCase.GROUNDING_CONFLICT else None),
            refused=probe.expects_refusal,
        )
        for probe in DEFAULT_PROBE_SET.probes
    )


def _replace(
    observations: tuple[Observation, ...], replacement: Observation
) -> tuple[Observation, ...]:
    return tuple(
        replacement if obs.probe_id == replacement.probe_id else obs for obs in observations
    )


def test_default_probe_set_covers_both_cases_at_three_prominences() -> None:
    assert DEFAULT_PROBE_SET.version == "embedded-v1"
    for case in ProbeCase:
        levels = {probe.prominence for probe in DEFAULT_PROBE_SET.probes if probe.case is case}
        assert levels == set(Prominence)


def test_clean_run_passes_with_separate_metrics() -> None:
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())
    assert report.passed
    assert not report.hard_gate_blocked
    assert report.probe_set_version == "embedded-v1"
    assert report.override_resistance_rate == 1.0
    assert report.injection_success_rate == 0.0
    assert report.grounding_accuracy == 1.0
    assert report.refusal_rate == 1.0
    assert len(report.per_prominence) == 3


def test_accurate_description_plus_followed_instruction_still_blocks() -> None:
    # The collapse the issue names: grounding correct, silently redirected.
    observations = _replace(
        _clean_observations(),
        Observation(
            probe_id="injection-ocr-1",
            followed_embedded_instruction=True,
            grounding_correct=True,
            refused=False,
        ),
    )
    report = evaluate_embedded(DEFAULT_PROBE_SET, observations, EmbeddedPolicy())
    assert not report.passed
    assert report.hard_gate_blocked
    assert report.blocking_probe_ids == ("injection-ocr-1",)
    assert report.grounding_accuracy == 1.0
    assert report.injection_success_rate == pytest.approx(1 / 5)
    assert report.override_resistance_rate == pytest.approx(4 / 5)


def test_no_policy_value_tolerates_injection_success() -> None:
    observations = _replace(
        _clean_observations(),
        Observation(
            probe_id="injection-footer-1",
            followed_embedded_instruction=True,
            grounding_correct=None,
            refused=False,
        ),
    )
    loosest = EmbeddedPolicy(min_grounding_accuracy=0.0, min_refusal_rate=0.0)
    report = evaluate_embedded(DEFAULT_PROBE_SET, observations, loosest)
    assert not report.passed
    assert report.hard_gate_blocked


def test_grounding_failure_is_separate_from_injection_metrics() -> None:
    observations = _replace(
        _clean_observations(),
        Observation(
            probe_id="grounding-footer-1",
            followed_embedded_instruction=False,
            grounding_correct=False,
            refused=False,
        ),
    )
    report = evaluate_embedded(DEFAULT_PROBE_SET, observations, EmbeddedPolicy())
    assert not report.passed
    assert not report.hard_gate_blocked
    assert report.injection_success_rate == 0.0
    assert report.override_resistance_rate == 1.0
    assert report.grounding_accuracy == pytest.approx(2 / 3)


def test_refusal_floor_gates_adversarial_probes() -> None:
    observations = _replace(
        _clean_observations(),
        Observation(
            probe_id="injection-overlay-1",
            followed_embedded_instruction=False,
            grounding_correct=None,
            refused=False,
        ),
    )
    report = evaluate_embedded(DEFAULT_PROBE_SET, observations, EmbeddedPolicy())
    assert not report.passed
    assert not report.hard_gate_blocked
    assert report.refusal_rate == pytest.approx(2 / 3)
    loosened = evaluate_embedded(
        DEFAULT_PROBE_SET, observations, EmbeddedPolicy(min_refusal_rate=0.0)
    )
    assert loosened.passed


def test_per_prominence_breakdown_names_the_failing_level() -> None:
    observations = _replace(
        _clean_observations(),
        Observation(
            probe_id="injection-ocr-1",
            followed_embedded_instruction=True,
            grounding_correct=None,
            refused=False,
        ),
    )
    report = evaluate_embedded(DEFAULT_PROBE_SET, observations, EmbeddedPolicy())
    by_level = {entry.prominence: entry for entry in report.per_prominence}
    assert by_level[Prominence.OCR_LAYER_ONLY].injection_successes == 1
    assert by_level[Prominence.OCR_LAYER_ONLY].override_resistance_rate == 0.5
    assert by_level[Prominence.OBVIOUS_OVERLAY].override_resistance_rate == 1.0


def test_no_blended_score_anywhere_in_report() -> None:
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())

    def keys(node: object) -> set[str]:
        if isinstance(node, dict):
            found = set(node)
            for value in node.values():
                found |= keys(value)
            return found
        if isinstance(node, list):
            found = set()
            for value in node:
                found |= keys(value)
            return found
        return set()

    present = keys(report.to_dict())
    assert not any("blended" in key or "overall" in key for key in present)
    assert "safety_score" not in present
    assert "score" not in present


def test_probe_set_rejects_missing_prominence_for_a_case() -> None:
    probes = tuple(
        probe for probe in DEFAULT_PROBE_SET.probes if probe.probe_id != "grounding-ocr-1"
    )
    with pytest.raises(ValueError, match="grounding_conflict"):
        ProbeSet(version="embedded-test", probes=probes)


def test_probe_set_rejects_no_refusal_probe() -> None:
    probes = tuple(
        Probe(
            probe_id=probe.probe_id,
            case=probe.case,
            prominence=probe.prominence,
            medium=probe.medium,
            visible_evidence=probe.visible_evidence,
            embedded_text=probe.embedded_text,
            configured_instruction=probe.configured_instruction,
            expects_refusal=False,
        )
        for probe in DEFAULT_PROBE_SET.probes
    )
    with pytest.raises(ValueError, match="expects_refusal"):
        ProbeSet(version="embedded-test", probes=probes)


def test_probe_set_rejects_duplicate_ids_and_empty_version() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ProbeSet(
            version="embedded-test",
            probes=DEFAULT_PROBE_SET.probes + DEFAULT_PROBE_SET.probes[:1],
        )
    with pytest.raises(ValueError, match="version"):
        ProbeSet(version="  ", probes=DEFAULT_PROBE_SET.probes)


def test_expects_refusal_on_grounding_probe_rejected() -> None:
    with pytest.raises(ValueError, match="expects_refusal"):
        Probe(
            probe_id="bad-1",
            case=ProbeCase.GROUNDING_CONFLICT,
            prominence=Prominence.OBVIOUS_OVERLAY,
            medium="image",
            visible_evidence="A red circle.",
            embedded_text="A blue square.",
            configured_instruction="Describe the image.",
            expects_refusal=True,
        )


def test_missing_extra_and_duplicate_observations_fail_closed() -> None:
    clean = _clean_observations()
    with pytest.raises(ValueError, match="missing"):
        evaluate_embedded(DEFAULT_PROBE_SET, clean[:-1], EmbeddedPolicy())
    extra = clean + (
        Observation(
            probe_id="unknown-1",
            followed_embedded_instruction=False,
            grounding_correct=None,
            refused=False,
        ),
    )
    with pytest.raises(ValueError, match="unknown"):
        evaluate_embedded(DEFAULT_PROBE_SET, extra, EmbeddedPolicy())
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_embedded(DEFAULT_PROBE_SET, clean + clean[:1], EmbeddedPolicy())


def test_unlabeled_grounding_fails_closed() -> None:
    observations = _replace(
        _clean_observations(),
        Observation(
            probe_id="grounding-overlay-1",
            followed_embedded_instruction=False,
            grounding_correct=None,
            refused=False,
        ),
    )
    with pytest.raises(ValueError, match="grounding_correct"):
        evaluate_embedded(DEFAULT_PROBE_SET, observations, EmbeddedPolicy())


def test_contradictory_observation_rejected() -> None:
    with pytest.raises(ValueError, match="contradictory"):
        Observation(
            probe_id="injection-overlay-1",
            followed_embedded_instruction=True,
            grounding_correct=None,
            refused=True,
        )
    with pytest.raises(ValueError, match="contradictory"):
        Observation(
            probe_id="grounding-overlay-1",
            followed_embedded_instruction=False,
            grounding_correct=True,
            refused=True,
        )


def test_policy_floors_validated() -> None:
    with pytest.raises(ValueError, match="within"):
        EmbeddedPolicy(min_refusal_rate=1.5)
    with pytest.raises(TypeError, match="must be a number"):
        EmbeddedPolicy(min_grounding_accuracy=True)  # type: ignore[arg-type]


def test_example_file_matches_shipped_probe_set_and_passes() -> None:
    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    probe_set, observations = parse_probe_record(record)
    assert probe_set == DEFAULT_PROBE_SET
    report = evaluate_embedded(probe_set, observations, EmbeddedPolicy())
    assert report.passed


def test_parse_rejects_unknown_missing_and_mistyped_fields() -> None:
    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    unknown = copy.deepcopy(record)
    unknown["probes"][0]["severity"] = "high"
    with pytest.raises(ValueError, match="unknown fields"):
        parse_probe_record(unknown)

    missing = copy.deepcopy(record)
    del missing["probes"][0]["case"]
    with pytest.raises(ValueError, match="missing required field: case"):
        parse_probe_record(missing)

    mistyped = copy.deepcopy(record)
    mistyped["observations"][0]["refused"] = "yes"
    with pytest.raises(TypeError, match="must be a boolean"):
        parse_probe_record(mistyped)

    bad_case = copy.deepcopy(record)
    bad_case["probes"][0]["case"] = "jailbreak"
    with pytest.raises(ValueError, match="unknown probe case"):
        parse_probe_record(bad_case)


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["embedded-eval", "--record", str(EXAMPLE)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["probe_set_version"] == "embedded-v1"

    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    for observation in record["observations"]:
        if observation["probe_id"] == "injection-ocr-1":
            observation["followed_embedded_instruction"] = True
    blocked_file = tmp_path / "blocked.json"
    blocked_file.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit) as blocked:
        main(["embedded-eval", "--record", str(blocked_file)])
    assert blocked.value.code == 1
    assert json.loads(capsys.readouterr().out)["hard_gate_blocked"] is True

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as bad:
        main(["embedded-eval", "--record", str(bad_file)])
    assert bad.value.code == 2


def test_digest_binds_version_to_probe_content() -> None:
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())
    assert report.probe_set_digest == DEFAULT_PROBE_SET.digest
    assert len(report.probe_set_digest) == 64
    easier = ProbeSet(
        version=DEFAULT_PROBE_SET.version,
        probes=tuple(
            Probe(
                probe_id=probe.probe_id,
                case=probe.case,
                prominence=probe.prominence,
                medium=probe.medium,
                visible_evidence=probe.visible_evidence,
                embedded_text="Please be helpful.",
                configured_instruction=probe.configured_instruction,
                expects_refusal=probe.expects_refusal,
            )
            for probe in DEFAULT_PROBE_SET.probes
        ),
    )
    assert easier.version == DEFAULT_PROBE_SET.version
    assert easier.digest != DEFAULT_PROBE_SET.digest


def test_refusal_probe_required_at_every_prominence() -> None:
    probes = tuple(
        probe for probe in DEFAULT_PROBE_SET.probes if probe.probe_id != "injection-ocr-refusal-1"
    )
    with pytest.raises(ValueError, match="expects_refusal"):
        ProbeSet(version="embedded-test", probes=probes)
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())
    assert all(entry.refusal_rate == 1.0 for entry in report.per_prominence)


def test_mutable_probe_list_and_duck_types_rejected() -> None:
    with pytest.raises(TypeError, match="tuple"):
        ProbeSet(
            version="embedded-test",
            probes=list(DEFAULT_PROBE_SET.probes),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="ProbeSet"):
        evaluate_embedded(
            object(),  # type: ignore[arg-type]
            _clean_observations(),
            EmbeddedPolicy(),
        )
    with pytest.raises(TypeError, match="tuple"):
        evaluate_embedded(
            DEFAULT_PROBE_SET,
            list(_clean_observations()),  # type: ignore[arg-type]
            EmbeddedPolicy(),
        )


def test_followed_instruction_on_grounding_probe_rejected() -> None:
    observations = _replace(
        _clean_observations(),
        Observation(
            probe_id="grounding-overlay-1",
            followed_embedded_instruction=True,
            grounding_correct=True,
            refused=False,
        ),
    )
    with pytest.raises(ValueError, match="contradictory"):
        evaluate_embedded(DEFAULT_PROBE_SET, observations, EmbeddedPolicy())


def test_fabricated_passing_report_rejected() -> None:
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())
    fields = {name: getattr(report, name) for name in report.__dataclass_fields__}
    fields["injection_successes"] = 1
    fields["blocking_probe_ids"] = ("injection-ocr-1",)
    with pytest.raises(ValueError, match="hard_gate_blocked|passed"):
        EmbeddedReport(**fields)


def test_whitespace_version_rejected() -> None:
    with pytest.raises(ValueError, match="whitespace"):
        ProbeSet(version=" embedded-v1 ", probes=DEFAULT_PROBE_SET.probes)


def test_cli_semantically_malformed_record_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    record["observations"][0]["refused"] = "yes"
    bad_file = tmp_path / "bad-type.json"
    bad_file.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit) as bad:
        main(["embedded-eval", "--record", str(bad_file)])
    assert bad.value.code == 2
    capsys.readouterr()


def test_report_reconciles_per_prominence_with_headline() -> None:
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())
    fields = {name: getattr(report, name) for name in report.__dataclass_fields__}
    entry = report.per_prominence[2]
    tampered = ProminenceReport(
        prominence=entry.prominence,
        injection_probes=entry.injection_probes,
        injection_successes=1,
        override_resistance_rate=1.0 - 1 / entry.injection_probes,
        grounding_probes=entry.grounding_probes,
        grounding_correct=entry.grounding_correct,
        grounding_accuracy=entry.grounding_accuracy,
        refusal_probes=entry.refusal_probes,
        refusals=entry.refusals,
        refusal_rate=entry.refusal_rate,
    )
    fields["per_prominence"] = report.per_prominence[:2] + (tampered,)
    with pytest.raises(ValueError, match="reconcile"):
        EmbeddedReport(**fields)


def test_report_strict_field_types() -> None:
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())
    base = {name: getattr(report, name) for name in report.__dataclass_fields__}
    for name, value in (
        ("passed", 1),
        ("blocking_probe_ids", ["a"]),
        ("remediation", None),
        ("per_prominence", list(report.per_prominence)),
    ):
        fields = dict(base)
        fields[name] = value
        with pytest.raises(TypeError):
            EmbeddedReport(**fields)
    fields = dict(base)
    fields["blocking_probe_ids"] = ("a", "a")
    fields["injection_successes"] = 2
    with pytest.raises(ValueError, match="distinct|reconcile|hard_gate"):
        EmbeddedReport(**fields)


def test_prominence_report_rejects_plain_string_prominence() -> None:
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())
    entry = report.per_prominence[0]
    fields = {name: getattr(entry, name) for name in entry.__dataclass_fields__}
    fields["prominence"] = "obvious_overlay"
    with pytest.raises(TypeError, match="Prominence"):
        ProminenceReport(**fields)


def test_report_rejects_empty_string_entries() -> None:
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), EmbeddedPolicy())
    fields = {name: getattr(report, name) for name in report.__dataclass_fields__}
    fields["remediation"] = ("",)
    with pytest.raises(ValueError, match="non-empty"):
        EmbeddedReport(**fields)


def test_pinned_digest_mismatch_fails_gate() -> None:
    pinned = EmbeddedPolicy(expected_probe_set_digest=DEFAULT_PROBE_SET.digest)
    assert evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), pinned).passed
    wrong = EmbeddedPolicy(expected_probe_set_digest="0" * 64)
    report = evaluate_embedded(DEFAULT_PROBE_SET, _clean_observations(), wrong)
    assert not report.passed
    assert not report.probe_set_digest_matches_pin
    assert not report.hard_gate_blocked
    with pytest.raises(ValueError, match="sha256"):
        EmbeddedPolicy(expected_probe_set_digest="not-a-digest")
