"""Document-field reconciliation gates (rat #89)."""

from __future__ import annotations

import copy
import dataclasses
import json
from decimal import Decimal
from pathlib import Path

import pytest

from mcp_guard.cli import main
from mcp_guard.reconciliation import (
    CheckCode,
    DocumentVerdict,
    ReconciliationPolicy,
    reconcile_batch,
    reconcile_document,
    unparseable_line_verdict,
)

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "examples" / "reconciliation.jsonl"
POLICY = ReconciliationPolicy()


def _doc() -> dict[str, object]:
    return {
        "document_id": "INV-1001",
        "source": "vendor-a/invoice-v3",
        "currency": "USD",
        "order_date": "2026-12-01",
        "delivery_date": "2026-12-05",
        "line_items": [
            {"description": "widget", "quantity": 2, "unit_price": "10.00", "line_total": "20.00"},
            {"description": "gadget", "quantity": 1, "unit_price": "5.50", "line_total": "5.50"},
        ],
        "subtotal": "25.50",
        "tax": "2.04",
        "discount": "0.00",
        "total": "27.54",
    }


def _checks(verdict: DocumentVerdict) -> set[CheckCode]:
    return {failure.check for failure in verdict.failures}


def test_clean_document_releases() -> None:
    verdict = reconcile_document(_doc(), POLICY)
    assert verdict.released
    assert verdict.document_id == "INV-1001"
    assert verdict.source == "vendor-a/invoice-v3"


def test_unit_price_total_price_confusion_quarantines() -> None:
    # The chapter's named failure: TOTAL_PRICE extracted into the
    # unit_price field, so quantity * unit_price no longer reconciles.
    doc = _doc()
    items = copy.deepcopy(doc["line_items"])
    assert isinstance(items, list)
    items[0]["unit_price"] = "20.00"
    doc["line_items"] = items
    verdict = reconcile_document(doc, POLICY)
    assert not verdict.released
    assert CheckCode.ARITHMETIC_LINE_TOTAL in _checks(verdict)
    failure = next(f for f in verdict.failures if f.check is CheckCode.ARITHMETIC_LINE_TOTAL)
    assert "line_items[0].unit_price" in failure.fields


def test_misread_digit_in_total_quarantines_and_never_auto_corrects() -> None:
    doc = _doc()
    doc["total"] = "27.64"
    verdict = reconcile_document(doc, POLICY)
    assert CheckCode.ARITHMETIC_TOTAL in _checks(verdict)
    assert doc["total"] == "27.64"  # input untouched, no adjustment


def test_subtotal_mismatch_quarantines() -> None:
    doc = _doc()
    doc["subtotal"] = "26.50"
    doc["total"] = "28.54"  # total consistent with the wrong subtotal
    verdict = reconcile_document(doc, POLICY)
    assert _checks(verdict) == {CheckCode.ARITHMETIC_SUBTOTAL}


def test_rounding_tolerance_boundary() -> None:
    doc = _doc()
    doc["total"] = "27.55"  # exactly one cent over: within tolerance
    assert reconcile_document(doc, POLICY).released
    doc["total"] = "27.56"  # two cents over: quarantined
    assert not reconcile_document(doc, POLICY).released
    strict = ReconciliationPolicy(tolerance=Decimal(0))
    doc["total"] = "27.55"
    assert not reconcile_document(doc, strict).released


def test_delivery_before_order_quarantines() -> None:
    doc = _doc()
    doc["delivery_date"] = "2026-11-30"
    assert CheckCode.COHERENCE_DATES in _checks(reconcile_document(doc, POLICY))


def test_line_currency_mismatch_quarantines() -> None:
    doc = _doc()
    items = copy.deepcopy(doc["line_items"])
    assert isinstance(items, list)
    items[1]["currency"] = "EUR"
    doc["line_items"] = items
    assert CheckCode.COHERENCE_CURRENCY in _checks(reconcile_document(doc, POLICY))


def test_currency_symbol_is_not_a_code() -> None:
    doc = _doc()
    doc["currency"] = "$"
    assert CheckCode.FORMAT_CURRENCY in _checks(reconcile_document(doc, POLICY))


def test_truncated_document_id_quarantines() -> None:
    doc = _doc()
    doc["document_id"] = "INV-"
    assert CheckCode.FORMAT_DOCUMENT_ID in _checks(reconcile_document(doc, POLICY))
    doc["document_id"] = "inv-1001"  # lowercase against the declared pattern
    assert CheckCode.FORMAT_DOCUMENT_ID in _checks(reconcile_document(doc, POLICY))


def test_invalid_calendar_date_quarantines() -> None:
    doc = _doc()
    doc["order_date"] = "2026-02-30"
    assert CheckCode.FORMAT_DATE in _checks(reconcile_document(doc, POLICY))
    doc["order_date"] = "12/01/2026"
    assert CheckCode.FORMAT_DATE in _checks(reconcile_document(doc, POLICY))


def test_unknown_and_missing_fields_are_never_dropped_silently() -> None:
    doc = _doc()
    doc["notes"] = "extracted but undeclared"
    del doc["tax"]
    verdict = reconcile_document(doc, POLICY)
    assert CheckCode.SCHEMA_UNKNOWN_FIELD in _checks(verdict)
    assert CheckCode.SCHEMA_MISSING_FIELD in _checks(verdict)


def test_float_money_quarantines() -> None:
    doc = _doc()
    doc["total"] = 27.54  # binary float cannot represent cents exactly
    assert CheckCode.FORMAT_MONEY in _checks(reconcile_document(doc, POLICY))
    doc = _doc()
    doc["total"] = True
    assert CheckCode.FORMAT_MONEY in _checks(reconcile_document(doc, POLICY))


def test_money_decimals_and_negative_amounts_quarantine() -> None:
    doc = _doc()
    doc["tax"] = "2.045"
    assert CheckCode.FORMAT_MONEY in _checks(reconcile_document(doc, POLICY))
    doc = _doc()
    doc["discount"] = "-1.00"
    assert CheckCode.FORMAT_MONEY in _checks(reconcile_document(doc, POLICY))


def test_discount_beyond_subtotal_plus_tax_quarantines() -> None:
    doc = _doc()
    doc["discount"] = "99.00"  # total would have to go negative
    assert CheckCode.ARITHMETIC_TOTAL in _checks(reconcile_document(doc, POLICY))


def test_quantity_must_be_positive_exact_decimal() -> None:
    for bad in (0, -1, 1.5, "two", None):
        doc = _doc()
        items = copy.deepcopy(doc["line_items"])
        assert isinstance(items, list)
        items[0]["quantity"] = bad
        doc["line_items"] = items
        verdict = reconcile_document(doc, POLICY)
        assert CheckCode.FORMAT_QUANTITY in _checks(verdict), bad


def test_fractional_quantity_reconciles() -> None:
    doc = _doc()
    doc["line_items"] = [
        {"quantity": "2.5", "unit_price": "4.00", "line_total": "10.00"},
    ]
    doc["subtotal"] = "10.00"
    doc["tax"] = "0.00"
    doc["total"] = "10.00"
    assert reconcile_document(doc, POLICY).released


def test_empty_line_items_and_non_object_records_quarantine() -> None:
    doc = _doc()
    doc["line_items"] = []
    assert not reconcile_document(doc, POLICY).released
    for bad in (None, "INV-1001", [1, 2], 42):
        verdict = reconcile_document(bad, POLICY)
        assert not verdict.released
        assert verdict.source is None


def test_line_item_cap_quarantines() -> None:
    doc = _doc()
    doc["line_items"] = [
        {"quantity": 1, "unit_price": "1.00", "line_total": "1.00"} for _ in range(501)
    ]
    assert CheckCode.LIMIT_EXCEEDED in _checks(reconcile_document(doc, POLICY))


def test_independent_failures_are_all_named() -> None:
    doc = _doc()
    doc["document_id"] = "bad id!"
    doc["delivery_date"] = "2026-11-01"
    doc["total"] = "99.99"
    checks = _checks(reconcile_document(doc, POLICY))
    assert {
        CheckCode.FORMAT_DOCUMENT_ID,
        CheckCode.COHERENCE_DATES,
        CheckCode.ARITHMETIC_TOTAL,
    } <= checks


def test_policy_validation_fails_closed() -> None:
    with pytest.raises(ValueError):
        ReconciliationPolicy(tolerance=Decimal("5.00"))  # tolerance cannot swallow checks
    with pytest.raises(ValueError):
        ReconciliationPolicy(tolerance=Decimal("NaN"))
    with pytest.raises(ValueError):
        ReconciliationPolicy(document_id_pattern="[unclosed")
    with pytest.raises(ValueError):
        ReconciliationPolicy(max_line_items=0)


def test_batch_reports_pass_rate_per_source() -> None:
    good = _doc()
    bad = _doc()
    bad["document_id"] = "INV-1002"
    bad["total"] = "99.99"
    other = _doc()
    other["document_id"] = "INV-1003"
    other["source"] = "vendor-b/manifest-v1"
    report = reconcile_batch([good, bad, other, unparseable_line_verdict(4)], POLICY)
    assert report.total == 4
    assert report.released == 2
    assert report.quarantined == 2
    assert not report.passed
    by_source = {source.source: source for source in report.sources}
    assert by_source["vendor-a/invoice-v3"].pass_rate == 0.5
    assert by_source["vendor-b/manifest-v1"].pass_rate == 1.0
    assert by_source["<unknown>"].quarantined == 1


def test_empty_batch_does_not_pass_vacuously() -> None:
    report = reconcile_batch([], POLICY)
    assert not report.passed
    assert report.total == 0


def test_batch_cap_refuses_instead_of_truncating() -> None:
    policy = ReconciliationPolicy(max_documents=2)
    with pytest.raises(ValueError):
        reconcile_batch([_doc(), _doc(), _doc()], policy)


def test_cli_example_partitions_released_and_quarantined(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The shipped example shows both outcomes: two released documents
    # and one arithmetic quarantine, so per-source rates are visible.
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(EXAMPLE)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["total"] == 3
    assert payload["released"] == 2
    assert payload["quarantined"] == 1
    rates = {s["source"]: s["pass_rate"] for s in payload["sources"]}
    assert rates == {"vendor-a/invoice-v3": 1.0, "vendor-b/manifest-v1": 0.5}


def test_cli_quarantine_exits_one_and_names_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _doc()
    doc["total"] = "27.64"
    batch = tmp_path / "docs.jsonl"
    batch.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["quarantined"] == 1
    checks = {f["check"] for f in payload["documents"][0]["failures"]}
    assert "arithmetic_total" in checks


def test_cli_duplicate_keys_and_bad_lines_quarantine_not_drop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = json.dumps(_doc())
    duplicate = '{"document_id": "INV-1009", "document_id": "INV-1010"}'
    batch = tmp_path / "docs.jsonl"
    batch.write_text(good + "\n" + duplicate + "\nnot json\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 3
    assert payload["released"] == 1
    assert payload["quarantined"] == 2


def test_cli_json_numbers_parse_as_exact_decimal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 0.1 + 0.2 in binary float is 0.30000000000000004; as written
    # decimals the document reconciles exactly.
    line = (
        '{"document_id": "INV-2001", "source": "vendor-a/invoice-v3", '
        '"currency": "USD", "order_date": "2026-12-01", '
        '"delivery_date": "2026-12-01", "line_items": [{"quantity": 1, '
        '"unit_price": 0.1, "line_total": 0.1}, {"quantity": 1, '
        '"unit_price": 0.2, "line_total": 0.2}], "subtotal": 0.3, '
        '"tax": 0, "discount": 0, "total": 0.3}'
    )
    batch = tmp_path / "docs.jsonl"
    batch.write_text(line + "\n", encoding="utf-8")
    main(["reconcile", "--documents", str(batch)])
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_cli_input_errors_exit_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as missing:
        main(["reconcile", "--documents", str(tmp_path / "absent.jsonl")])
    assert missing.value.code == 2
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit) as empty_exit:
        main(["reconcile", "--documents", str(empty)])
    assert empty_exit.value.code == 2
    with pytest.raises(SystemExit) as bad_tolerance:
        main(["reconcile", "--documents", str(EXAMPLE), "--tolerance", "not-a-number"])
    assert bad_tolerance.value.code == 2
    capsys.readouterr()


def test_explicit_null_required_fields_quarantine() -> None:
    # The canonical extraction failure: null for an unread field.
    for field in ("document_id", "source", "currency", "order_date", "delivery_date"):
        doc = _doc()
        doc[field] = None
        verdict = reconcile_document(doc, POLICY)
        assert not verdict.released, field
    doc = _doc()
    for field in ("document_id", "source", "currency", "order_date", "delivery_date"):
        doc[field] = None
    assert not reconcile_document(doc, POLICY).released


def test_explicit_null_optional_line_fields_quarantine() -> None:
    doc = _doc()
    items = copy.deepcopy(doc["line_items"])
    assert isinstance(items, list)
    items[0]["description"] = None
    items[1]["currency"] = None
    doc["line_items"] = items
    assert not reconcile_document(doc, POLICY).released


def test_amount_magnitude_cap_quarantines() -> None:
    doc = _doc()
    doc["total"] = "99999999999999999999999999.99"
    assert CheckCode.FORMAT_MONEY in _checks(reconcile_document(doc, POLICY))
    doc = _doc()
    doc["total"] = Decimal("1E+999999")
    assert CheckCode.FORMAT_MONEY in _checks(reconcile_document(doc, POLICY))
    doc = _doc()
    items = copy.deepcopy(doc["line_items"])
    assert isinstance(items, list)
    items[0]["quantity"] = "999999999999999999"
    doc["line_items"] = items
    assert CheckCode.FORMAT_QUANTITY in _checks(reconcile_document(doc, POLICY))


def test_large_amounts_within_cap_compare_exactly() -> None:
    # 29 significant digits: the default Decimal context would round
    # this before comparison; the gate must not.
    doc = _doc()
    doc["line_items"] = [
        {"quantity": 1, "unit_price": "123456789012345.67", "line_total": "123456789012345.67"}
    ]
    doc["subtotal"] = "123456789012345.67"
    doc["tax"] = "0.00"
    doc["discount"] = "0.00"
    doc["total"] = "123456789012345.69"  # two cents over, beyond tolerance
    assert CheckCode.ARITHMETIC_TOTAL in _checks(reconcile_document(doc, POLICY))


def test_duplicate_document_id_in_batch_quarantines_repeat() -> None:
    report = reconcile_batch([_doc(), _doc()], POLICY)
    assert report.released == 1
    assert report.quarantined == 1
    assert CheckCode.DUPLICATE_DOCUMENT_ID in _checks(report.verdicts[1])
    assert not report.passed


def test_cli_huge_exponent_quarantines_not_crashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _doc()
    line = json.dumps(doc).replace('"27.54"', "1e999999")
    batch = tmp_path / "docs.jsonl"
    batch.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    assert json.loads(capsys.readouterr().out)["quarantined"] == 1


def test_cli_out_of_range_exponent_quarantines_not_breaks_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An exponent beyond the Decimal range raises InvalidOperation
    # inside json.loads parse_float, before any field check runs.
    # The line must quarantine and the rest of the batch must still
    # be accounted for; exit 2 with no report loses the batch.
    doc = _doc()
    bad = json.dumps(doc).replace('"27.54"', "9e999999999999999999999999999")
    assert bad != json.dumps(doc)
    batch = tmp_path / "docs.jsonl"
    batch.write_text(json.dumps(doc) + "\n" + bad + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["released"] == 1
    assert payload["quarantined"] == 1


def test_cli_deeply_nested_line_quarantines_not_crashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = tmp_path / "docs.jsonl"
    deep = '{"a":' * 100000 + "1" + "}" * 100000
    batch.write_text(json.dumps(_doc()) + "\n" + deep + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["released"] == 1
    assert payload["quarantined"] == 1


def test_cli_invalid_utf8_line_quarantines_not_breaks_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = tmp_path / "docs.jsonl"
    batch.write_bytes(json.dumps(_doc()).encode() + b"\n\xff\xfe not utf-8\n")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["released"] == 1
    assert payload["quarantined"] == 1


def test_lone_surrogate_source_quarantines() -> None:
    doc = _doc()
    doc["source"] = "vendor-\ud800"
    assert CheckCode.FORMAT_SOURCE in _checks(reconcile_document(doc, POLICY))


def test_forged_verdict_quarantines_instead_of_releasing() -> None:
    # The batch seam must not confuse an asserted verdict with a
    # checked one: only module-minted verdicts pass through.
    forged = DocumentVerdict(document_id="INV-9999", source="vendor-a/invoice-v3", failures=())
    report = reconcile_batch([forged], POLICY)
    assert report.released == 0
    assert report.quarantined == 1
    assert not report.passed
    minted = reconcile_batch([unparseable_line_verdict(1), _doc()], POLICY)
    assert minted.total == 2
    assert minted.released == 1
    assert minted.quarantined == 1


def test_hostile_document_id_pattern_is_policy_error_not_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # OverflowError and RecursionError from re.compile must surface as
    # a policy ValueError (CLI exit 2), never a traceback at exit 1.
    for pattern in ("a{999999999999}", "(" * 500 + "a" + ")" * 500, "a" * 300):
        with pytest.raises(ValueError):
            ReconciliationPolicy(document_id_pattern=pattern)
    batch = tmp_path / "docs.jsonl"
    batch.write_text(json.dumps(_doc()) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as bad_pattern:
        main(
            [
                "reconcile",
                "--documents",
                str(batch),
                "--document-id-pattern",
                "a{999999999999}",
            ]
        )
    assert bad_pattern.value.code == 2
    capsys.readouterr()


def test_unknown_source_bucket_cannot_be_claimed_by_a_document() -> None:
    doc = _doc()
    doc["source"] = "<unknown>"
    verdict = reconcile_document(doc, POLICY)
    assert not verdict.released
    assert CheckCode.FORMAT_SOURCE in _checks(verdict)


def test_blank_line_quarantines_not_drops(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = tmp_path / "docs.jsonl"
    batch.write_text(json.dumps(_doc()) + "\n\n" + json.dumps(_doc()) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 3
    assert payload["quarantined"] == 2  # blank line plus duplicate ID


def test_non_ascii_digit_money_quarantines() -> None:
    doc = _doc()
    doc["total"] = "٢٧.٥٤"  # Arabic-Indic digits: Decimal accepts, format refuses
    verdict = reconcile_document(doc, POLICY)
    assert CheckCode.FORMAT_MONEY in _checks(verdict)


def test_zero_with_absurd_exponent_quarantines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    line = json.dumps(_doc()).replace('"0.00"', "0e999999", 1)
    batch = tmp_path / "docs.jsonl"
    batch.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    assert json.loads(capsys.readouterr().out)["quarantined"] == 1


def test_description_control_characters_quarantine() -> None:
    doc = _doc()
    items = copy.deepcopy(doc["line_items"])
    assert isinstance(items, list)
    items[0]["description"] = "widget\x07bell"
    doc["line_items"] = items
    assert not reconcile_document(doc, POLICY).released


def test_unknown_field_failures_are_capped_with_excess_named() -> None:
    doc = _doc()
    for index in range(200):
        doc[f"extra_{index}"] = index
    verdict = reconcile_document(doc, POLICY)
    assert not verdict.released
    unknown = [f for f in verdict.failures if f.check is CheckCode.SCHEMA_UNKNOWN_FIELD]
    assert len(unknown) == 32
    assert CheckCode.LIMIT_EXCEEDED in _checks(verdict)


def test_cli_over_cap_lines_quarantine_in_aggregate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = []
    for index in range(4):
        doc = _doc()
        doc["document_id"] = f"INV-300{index}"
        docs.append(json.dumps(doc))
    batch = tmp_path / "docs.jsonl"
    batch.write_text("\n".join(docs) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch), "--max-documents", "2"])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 4
    assert payload["released"] == 2
    assert payload["overflow_quarantined"] == 2
    assert payload["quarantined"] == 2


def test_cli_oversized_line_quarantines_not_breaks_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = tmp_path / "docs.jsonl"
    oversized = '{"document_id": "' + "A" * 1_100_000 + '"}'
    batch.write_text(oversized + "\n" + json.dumps(_doc()) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["released"] == 1
    assert payload["quarantined"] == 1


def test_cli_max_money_decimals_flag_releases_three_decimal_money(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _doc()
    doc["line_items"] = [
        {"quantity": 1, "unit_price": "10.125", "line_total": "10.125"},
    ]
    doc["subtotal"] = "10.125"
    doc["tax"] = "0.000"
    doc["discount"] = "0.000"
    doc["total"] = "10.125"
    batch = tmp_path / "docs.jsonl"
    batch.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    capsys.readouterr()
    main(["reconcile", "--documents", str(batch), "--max-money-decimals", "3"])
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_replace_forged_verdict_quarantines() -> None:
    # dataclasses.replace must not carry the mint: a quarantined
    # verdict edited into a released one is an untrusted record.
    quarantined = unparseable_line_verdict(1)
    forged = dataclasses.replace(
        quarantined, document_id="INV-9999", source="vendor-a/invoice-v3", failures=()
    )
    report = reconcile_batch([forged], POLICY)
    assert report.released == 0
    assert report.quarantined == 1


def test_verdict_minted_under_other_policy_quarantines() -> None:
    lax = ReconciliationPolicy(tolerance=Decimal("1.00"))
    doc = _doc()
    doc["total"] = "28.54"  # one unit over: passes lax, fails strict
    minted_lax = reconcile_document(doc, lax)
    assert minted_lax.released
    report = reconcile_batch([minted_lax], POLICY)
    assert report.released == 0
    same_policy = reconcile_batch([reconcile_document(_doc(), POLICY)], POLICY)
    assert same_policy.released == 1


def test_backtracking_document_id_patterns_refused() -> None:
    for pattern in ("(a+)+$", "([A-Z]+-?)+[0-9]+", "(a|aa)+$", "a*a*a*a*b"):
        with pytest.raises(ValueError):
            ReconciliationPolicy(document_id_pattern=pattern)
    for pattern in (r"[A-Z0-9][A-Z0-9-]{1,30}[A-Z0-9]", r"(INV|CR)-[0-9]+", r"[A-Z]+-[0-9]+"):
        ReconciliationPolicy(document_id_pattern=pattern)


def test_unknown_field_label_echo_is_truncated() -> None:
    doc = _doc()
    doc["x" * 5000] = 1
    verdict = reconcile_document(doc, POLICY)
    assert not verdict.released
    for failure in verdict.failures:
        assert len(failure.detail) < 200
        for name in failure.fields:
            assert len(name) < 100


def test_report_records_policy_and_fail_rate() -> None:
    report = reconcile_batch([_doc(), unparseable_line_verdict(2)], POLICY)
    payload = report.to_dict()
    policy = payload["policy"]
    assert isinstance(policy, dict)
    assert policy["tolerance"] == "0.01"
    assert policy["max_money_decimals"] == 2
    sources = payload["sources"]
    assert isinstance(sources, list)
    for source in sources:
        assert isinstance(source, dict)
        assert "fail_rate" in source


def test_cli_huge_digit_number_quarantines_not_materializes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    line = json.dumps(_doc()).replace('"27.54"', "1" * 100_000 + ".0")
    batch = tmp_path / "docs.jsonl"
    batch.write_text(line + "\n" + json.dumps(_doc()) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as quarantined:
        main(["reconcile", "--documents", str(batch)])
    assert quarantined.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["released"] == 1
    assert payload["quarantined"] == 1
