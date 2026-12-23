"""Deterministic document-field reconciliation gates (rat #89).

Source: eval_9 ch.9 "Evaluating Information Extraction and
Document-Understanding LLMs" (as recorded in the issue) -- ADAPTATION.
Established: deterministic post-extraction validators (arithmetic
consistency, cross-field coherence, format contracts) are standard
ingestion practice. Adaptation: the check set, the quarantine verdict
shape, and every default below are this unit's calibration, pinned by
tests. Book identity is unverified, as the issue itself states.

Extracted structured data is untrusted input by construction: OCR and
NER errors (truncated invoice numbers, UNIT_PRICE confused with
TOTAL_PRICE, misread digits) propagate silently into billing and
inventory unless the fields are reconciled against each other before
release. :func:`reconcile_document` runs three check families with no
model in the hot path:

1. Arithmetic consistency -- quantity * unit_price reconciles with
   each line total, line totals sum to the subtotal, and
   subtotal + tax - discount equals the total, each within the policy
   rounding tolerance. A violation quarantines the document; no field
   is ever adjusted to make the numbers reconcile.
2. Cross-field coherence -- delivery date is not before order date,
   and every line item that declares a currency declares the document
   currency.
3. Format contracts -- document IDs match the policy pattern, dates
   are valid ISO calendar dates, currency is a three-letter uppercase
   code, money is exact decimal with bounded decimals, quantities are
   positive. Malformed fields fail closed.

Failure routing: any failed check quarantines the document with the
check and the fields named. Silent field dropping is rejected by
construction: unknown fields, missing fields, and (at the CLI parse
boundary) duplicate JSON keys all quarantine instead of being ignored
or overwritten. :func:`reconcile_batch` reports the pass/fail rate per
document source (vendor/template) so systematic extraction failures
surface instead of averaging away.

Honest scope: no document ingestion pipeline, OCR, or extraction
substrate exists in this repo, so this module does not claim pipeline
wiring. The live consumer is the ``mcp-guard reconcile`` CLI
subcommand, the release boundary an operator places between extraction
output (JSONL, one extracted document per line) and downstream
systems: exit 0 releases the batch, exit 1 means at least one document
is quarantined, and the printed report partitions released from
quarantined with every failed check named. Wiring that boundary into a
specific pipeline is the operator's step, named here rather than
claimed.

An explicit ``null`` is a malformed extraction, not an absent field:
present-null required fields quarantine under their format check, and
present-null optional line-item fields quarantine too. A repeated
``document_id`` within one batch quarantines the repeat, so a
duplicate submission never releases twice.

Money is exact decimal, never binary float: a float money value
quarantines, because 0.1-class representation error is exactly the
digit-misread class this gate exists to catch. The CLI parses JSON
numbers as ``Decimal`` so extracted numeric fields keep their written
digits. Money fields are non-negative; credit notes and refunds (a
legitimate negative-total document class) are out of scope for this
gate and quarantine rather than pass under a sign convention nobody
declared.

The document schema is one declared invoice shape, closed on purpose:
exactly the fields ``document_id``, ``source``, ``currency``,
``order_date``, ``delivery_date``, ``line_items``, ``subtotal``,
``tax``, ``discount``, ``total`` (line items: ``quantity``,
``unit_price``, ``line_total``, optional ``description`` and
``currency``), money bounded to ``policy.max_money_decimals`` decimal
places (default 2). A document outside that shape quarantines; it is
never partially trusted. Per-source rates group by the ``source``
string declared inside the untrusted extraction, so attribution is
only as trustworthy as the extractor that wrote it. The report
partitions verdicts; it does not emit released payloads, so routing
the released subset downstream is the operator's step. Verdicts are
minted by this module only: a caller-constructed
:class:`DocumentVerdict` passed to :func:`reconcile_batch` is treated
as an untrusted record and quarantines, never as a checked result.
"""

from __future__ import annotations

import re
import signal
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, localcontext
from enum import Enum

# This unit's calibration (adaptation), pinned by tests. The tolerance
# is one cent: extraction rounding at the last written digit passes,
# a misread digit does not. The cap keeps a policy from declaring a
# tolerance so wide the arithmetic checks stop meaning anything.
_DEFAULT_DOCUMENT_ID_PATTERN = r"[A-Z0-9][A-Z0-9-]{1,30}[A-Z0-9]"
_DEFAULT_TOLERANCE = Decimal("0.01")
_MAX_TOLERANCE = Decimal("1.00")
_DEFAULT_MAX_MONEY_DECIMALS = 2
_DEFAULT_MAX_LINE_ITEMS = 500
_DEFAULT_MAX_FIELD_CHARS = 256
_DEFAULT_MAX_DOCUMENTS = 10000
_MAX_QUANTITY_DECIMALS = 3
_UNKNOWN_SOURCE = "<unknown>"
# Magnitude caps: exactness is only true inside a bounded domain. The
# default Decimal context rounds at 28 significant digits, so an
# unbounded amount would be silently rounded before comparison, which
# is auto-correction in effect. Amounts and quantities beyond the
# policy caps quarantine; arithmetic inside the caps runs under a
# widened local context so no comparison ever rounds.
_DEFAULT_MAX_AMOUNT = Decimal(1000000000000000)
_DEFAULT_MAX_QUANTITY = Decimal(1000000000000)
_MAX_CAP = Decimal(1000000000000000000000000)
_MAX_SIGNIFICANT_DIGITS = 30
_ARITHMETIC_PRECISION = 80
# A declared ID pattern is operator input, but the string it matches
# is untrusted extraction output, so match time must be bounded by
# construction, not by operator vigilance: pattern length is capped,
# compile-time OverflowError/RecursionError become ValueError,
# patterns with a repeat containing a repeat or an alternation (the
# exponential-backtracking shapes) and patterns with more than three
# unbounded repeats (the polynomial shape) are refused at policy
# construction, document IDs are length-bounded before fullmatch,
# and where the platform allows it (Unix main thread) a signal timer
# backstops the match. Residual: on Windows or in a worker thread
# the timer cannot arm, so the pattern-shape restrictions and the ID
# length bound carry the whole bound there, stated here and in the
# spec rather than hidden.
_MAX_PATTERN_CHARS = 256
_MAX_ID_MATCH_CHARS = 128
_MAX_UNBOUNDED_REPEATS = 3
_PATTERN_MATCH_TIMEOUT_SECONDS = 1.0
# Echoed unknown-field labels are truncated to this length (true
# length named) so retained verdicts stay small at batch scale.
_MAX_ECHOED_LABEL_CHARS = 64
# Failure lists are capped so a document with millions of unknown
# fields cannot expand into a millions-entry report; the excess is
# named as one limit failure with the count, never dropped silently.
_MAX_UNKNOWN_FIELD_FAILURES = 32
# Exponent magnitude cap: 0e999999 is exact zero with an absurd
# written exponent; format contracts bound the written form too.
_MAX_DECIMAL_EXPONENT = 40

_MONEY_TEXT = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_CURRENCY_CODE = re.compile(r"[A-Z]{3}")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

_DOCUMENT_FIELDS = frozenset(
    {
        "document_id",
        "source",
        "currency",
        "order_date",
        "delivery_date",
        "line_items",
        "subtotal",
        "tax",
        "discount",
        "total",
    }
)
_LINE_ITEM_FIELDS = frozenset({"description", "quantity", "unit_price", "line_total", "currency"})
_LINE_ITEM_REQUIRED = frozenset({"quantity", "unit_price", "line_total"})


class CheckCode(str, Enum):
    """Stable names for every reconciliation check that can quarantine."""

    SCHEMA_MISSING_FIELD = "schema_missing_field"
    SCHEMA_UNKNOWN_FIELD = "schema_unknown_field"
    SCHEMA_WRONG_TYPE = "schema_wrong_type"
    FORMAT_DOCUMENT_ID = "format_document_id"
    FORMAT_SOURCE = "format_source"
    FORMAT_CURRENCY = "format_currency"
    FORMAT_DATE = "format_date"
    FORMAT_MONEY = "format_money"
    FORMAT_QUANTITY = "format_quantity"
    ARITHMETIC_LINE_TOTAL = "arithmetic_line_total"
    ARITHMETIC_SUBTOTAL = "arithmetic_subtotal"
    ARITHMETIC_TOTAL = "arithmetic_total"
    COHERENCE_DATES = "coherence_dates"
    COHERENCE_CURRENCY = "coherence_currency"
    LIMIT_EXCEEDED = "limit_exceeded"
    DUPLICATE_DOCUMENT_ID = "duplicate_document_id"
    UNPARSEABLE_LINE = "unparseable_line"


def _pattern_ops(node: object) -> Iterable[tuple[str, object]]:
    """Yield (op name, argument) pairs from a parsed regex, recursively."""
    data = getattr(node, "data", node)
    if isinstance(data, (list, tuple)):
        for entry in data:
            if isinstance(entry, tuple) and len(entry) == 2 and hasattr(entry[0], "name"):
                yield entry[0].name, entry[1]
                yield from _pattern_ops(entry[1])
            else:
                yield from _pattern_ops(entry)


def _reject_backtracking_pattern(pattern: str) -> None:
    """Refuse ID patterns whose match time is not bounded by construction.

    A repeat containing a repeat or an alternation backtracks
    exponentially on a hostile ID; more than a few unbounded repeats
    backtrack polynomially. Both shapes are refused as policy errors.
    Ordinary declared ID contracts (character classes, bounded
    repeats, unquantified alternation) pass.
    """
    try:
        import importlib

        parse_pattern = importlib.import_module("re._parser").parse
    except ImportError:  # pragma: no cover - re._parser exists on 3.11+
        return
    try:
        parsed = parse_pattern(pattern)
    except (re.error, OverflowError, RecursionError, ValueError):  # compile already succeeded
        return
    unbounded = 0
    for op_name, argument in _pattern_ops(parsed):
        if op_name not in ("MAX_REPEAT", "MIN_REPEAT"):
            continue
        if not isinstance(argument, tuple) or len(argument) != 3:
            continue
        _minimum, maximum, subpattern = argument
        if str(maximum) == "MAXREPEAT":
            unbounded += 1
        for inner_name, _inner in _pattern_ops(subpattern):
            if inner_name in ("MAX_REPEAT", "MIN_REPEAT", "BRANCH"):
                raise ValueError(
                    "document_id_pattern contains a quantified group with a "
                    "nested quantifier or alternation; match time against "
                    "untrusted IDs would not be bounded"
                )
    if unbounded > _MAX_UNBOUNDED_REPEATS:
        raise ValueError(
            f"document_id_pattern has more than {_MAX_UNBOUNDED_REPEATS} "
            "unbounded repeats; match time against untrusted IDs would "
            "not be bounded"
        )


@dataclass(frozen=True)
class ReconciliationPolicy:
    """Operator-declared contracts the gate enforces.

    ``document_id_pattern`` is the declared ID contract (full match).
    ``tolerance`` bounds each arithmetic comparison. The caps bound
    work per document and per batch; exceeding one quarantines (or, for
    the batch cap, refuses) rather than truncating silently.
    """

    document_id_pattern: str = _DEFAULT_DOCUMENT_ID_PATTERN
    tolerance: Decimal = _DEFAULT_TOLERANCE
    max_money_decimals: int = _DEFAULT_MAX_MONEY_DECIMALS
    max_line_items: int = _DEFAULT_MAX_LINE_ITEMS
    max_field_chars: int = _DEFAULT_MAX_FIELD_CHARS
    max_documents: int = _DEFAULT_MAX_DOCUMENTS
    max_amount: Decimal = _DEFAULT_MAX_AMOUNT
    max_quantity: Decimal = _DEFAULT_MAX_QUANTITY

    def __post_init__(self) -> None:
        if not isinstance(self.document_id_pattern, str) or not self.document_id_pattern:
            raise ValueError("document_id_pattern must be a non-empty string")
        if len(self.document_id_pattern) > _MAX_PATTERN_CHARS:
            raise ValueError(f"document_id_pattern exceeds {_MAX_PATTERN_CHARS} characters")
        try:
            re.compile(self.document_id_pattern)
        except (re.error, OverflowError, RecursionError) as exc:
            raise ValueError(f"document_id_pattern does not compile: {exc}") from exc
        _reject_backtracking_pattern(self.document_id_pattern)
        if not isinstance(self.tolerance, Decimal) or not self.tolerance.is_finite():
            raise ValueError("tolerance must be a finite Decimal")
        if self.tolerance < 0 or self.tolerance > _MAX_TOLERANCE:
            raise ValueError(f"tolerance must be between 0 and {_MAX_TOLERANCE}")
        for cap_name, cap in (("max_amount", self.max_amount), ("max_quantity", self.max_quantity)):
            if not isinstance(cap, Decimal) or not cap.is_finite() or cap <= 0 or cap > _MAX_CAP:
                raise ValueError(f"{cap_name} must be a finite Decimal in (0, {_MAX_CAP}]")
        for name, value, low, high in (
            ("max_money_decimals", self.max_money_decimals, 0, 6),
            ("max_line_items", self.max_line_items, 1, 100000),
            ("max_field_chars", self.max_field_chars, 1, 100000),
            ("max_documents", self.max_documents, 1, 1000000),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < low or value > high:
                raise ValueError(f"{name} must be between {low} and {high}")


@dataclass(frozen=True)
class CheckFailure:
    """One failed check: which check, which fields, what was observed."""

    check: CheckCode
    fields: tuple[str, ...]
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {"check": self.check.value, "fields": list(self.fields), "detail": self.detail}


_VERDICT_MINT: object = object()


@dataclass(frozen=True)
class DocumentVerdict:
    """Release or quarantine for one extracted document.

    Verdicts are minted by this module only: ``_minted`` is not an
    init field, so neither direct construction nor
    ``dataclasses.replace`` can carry a mint, and the mint binds the
    policy the verdict was checked under (``None`` for policy-free
    unparseable-line verdicts). :func:`reconcile_batch` trusts only a
    verdict minted under its own policy; anything else is reconciled
    as an untrusted record and quarantines.
    """

    document_id: str | None
    source: str | None
    failures: tuple[CheckFailure, ...]
    _minted: object = field(default=None, init=False, repr=False, compare=False)

    def _mint(self, policy: ReconciliationPolicy | None) -> DocumentVerdict:
        object.__setattr__(self, "_minted", (_VERDICT_MINT, policy))
        return self

    @property
    def released(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict[str, object]:
        return {
            "document_id": self.document_id,
            "source": self.source,
            "released": self.released,
            "failures": [failure.to_dict() for failure in self.failures],
        }


@dataclass(frozen=True)
class SourceReport:
    """Pass/fail counts for one document source (vendor/template)."""

    source: str
    total: int
    released: int
    quarantined: int

    @property
    def pass_rate(self) -> float:
        return self.released / self.total if self.total else 0.0

    @property
    def fail_rate(self) -> float:
        return self.quarantined / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "total": self.total,
            "released": self.released,
            "quarantined": self.quarantined,
            "pass_rate": round(self.pass_rate, 6),
            "fail_rate": round(self.fail_rate, 6),
        }


@dataclass(frozen=True)
class BatchReport:
    """Verdicts for a batch plus per-source pass/fail rates.

    ``overflow_quarantined`` counts batch lines beyond
    ``policy.max_documents`` that the ingestion boundary counted
    without parsing: they quarantine in aggregate under the unknown
    source, so accounting covers every line while stored verdicts
    stay bounded by the cap.
    """

    verdicts: tuple[DocumentVerdict, ...]
    sources: tuple[SourceReport, ...]
    policy: ReconciliationPolicy
    overflow_quarantined: int = 0

    @property
    def total(self) -> int:
        return len(self.verdicts) + self.overflow_quarantined

    @property
    def released(self) -> int:
        return sum(1 for verdict in self.verdicts if verdict.released)

    @property
    def quarantined(self) -> int:
        return self.total - self.released

    @property
    def passed(self) -> bool:
        # An empty batch releases nothing; passing vacuously would let
        # a broken extractor that emits zero documents read as green.
        return self.total > 0 and self.quarantined == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "total": self.total,
            "released": self.released,
            "quarantined": self.quarantined,
            "overflow_quarantined": self.overflow_quarantined,
            "policy": {
                "document_id_pattern": self.policy.document_id_pattern,
                "tolerance": str(self.policy.tolerance),
                "max_money_decimals": self.policy.max_money_decimals,
                "max_documents": self.policy.max_documents,
            },
            "sources": [source.to_dict() for source in self.sources],
            "documents": [verdict.to_dict() for verdict in self.verdicts],
        }


def unparseable_line_verdict(line_number: int) -> DocumentVerdict:
    """Quarantine verdict for a batch line that is not one JSON document.

    The line is never dropped and its content is never echoed: the
    verdict names the line number and groups under the unknown source
    so the per-source report still accounts for every input line.
    """
    return DocumentVerdict(
        document_id=None,
        source=None,
        failures=(
            CheckFailure(
                check=CheckCode.UNPARSEABLE_LINE,
                fields=(),
                detail=f"line {line_number} is not a single JSON document object",
            ),
        ),
    )._mint(None)


def _is_trusted(verdict: DocumentVerdict, policy: ReconciliationPolicy) -> bool:
    mint = verdict._minted
    return (
        isinstance(mint, tuple)
        and len(mint) == 2
        and mint[0] is _VERDICT_MINT
        and (mint[1] is None or mint[1] == policy)
    )


def reconcile_batch(
    verdicts_or_records: Iterable[object],
    policy: ReconciliationPolicy,
    overflow_quarantined: int = 0,
) -> BatchReport:
    """Reconcile a batch and aggregate pass/fail rate per source.

    Items may be extracted-document records or verdicts minted by
    this module (the CLI passes unparseable-line verdicts through so
    no input line is dropped from the accounting). A caller-built
    :class:`DocumentVerdict` carries no mint and is reconciled as an
    untrusted record, which quarantines it. More than
    ``policy.max_documents`` items raises ``ValueError`` rather than
    silently reconciling a prefix; an ingestion boundary that counts
    excess lines without parsing them passes the count as
    ``overflow_quarantined`` so they quarantine in aggregate.
    """
    if not isinstance(policy, ReconciliationPolicy):
        raise TypeError("policy must be a ReconciliationPolicy")
    if isinstance(overflow_quarantined, bool) or not isinstance(overflow_quarantined, int):
        raise TypeError("overflow_quarantined must be an int")
    if overflow_quarantined < 0:
        raise ValueError("overflow_quarantined must be non-negative")
    verdicts: list[DocumentVerdict] = []
    for item in verdicts_or_records:
        if len(verdicts) >= policy.max_documents:
            raise ValueError(f"batch exceeds max_documents={policy.max_documents}")
        if isinstance(item, DocumentVerdict) and _is_trusted(item, policy):
            verdicts.append(item)
        else:
            verdicts.append(reconcile_document(item, policy))
    seen_ids: set[str] = set()
    deduped: list[DocumentVerdict] = []
    for verdict in verdicts:
        document_id = verdict.document_id
        if document_id is not None:
            if document_id in seen_ids:
                verdict = replace(
                    verdict,
                    failures=verdict.failures
                    + (
                        CheckFailure(
                            check=CheckCode.DUPLICATE_DOCUMENT_ID,
                            fields=("document_id",),
                            detail=(
                                "document_id already appeared earlier in this batch; "
                                "a duplicate submission quarantines instead of "
                                "releasing twice"
                            ),
                        ),
                    ),
                )
            else:
                seen_ids.add(document_id)
        deduped.append(verdict)
    verdicts = deduped
    counts: dict[str, list[int]] = {}
    for verdict in verdicts:
        bucket = counts.setdefault(verdict.source or _UNKNOWN_SOURCE, [0, 0])
        bucket[0] += 1
        if verdict.released:
            bucket[1] += 1
    if overflow_quarantined:
        bucket = counts.setdefault(_UNKNOWN_SOURCE, [0, 0])
        bucket[0] += overflow_quarantined
    sources = tuple(
        SourceReport(
            source=source,
            total=total,
            released=released,
            quarantined=total - released,
        )
        for source, (total, released) in sorted(counts.items())
    )
    return BatchReport(
        verdicts=tuple(verdicts),
        sources=sources,
        policy=policy,
        overflow_quarantined=overflow_quarantined,
    )


def reconcile_document(record: object, policy: ReconciliationPolicy) -> DocumentVerdict:
    """Run every reconciliation check on one extracted document.

    Never raises on a malformed record: malformation is a quarantine
    verdict with the failed checks named. Independent checks still run
    when others fail, so one verdict names every problem found; a
    check whose inputs are missing or malformed is skipped, never
    guessed.
    """
    if not isinstance(policy, ReconciliationPolicy):
        raise TypeError("policy must be a ReconciliationPolicy")
    with localcontext() as context:
        context.prec = _ARITHMETIC_PRECISION
        return _reconcile_document(record, policy)


def _reconcile_document(record: object, policy: ReconciliationPolicy) -> DocumentVerdict:
    failures: list[CheckFailure] = []
    if not isinstance(record, Mapping):
        return DocumentVerdict(
            document_id=None,
            source=None,
            failures=(
                CheckFailure(
                    check=CheckCode.SCHEMA_WRONG_TYPE,
                    fields=(),
                    detail="document record is not an object",
                ),
            ),
        )._mint(policy)
    fields: dict[str, object] = {}
    non_string_keys = 0
    for key, value in record.items():
        if not isinstance(key, str):
            non_string_keys += 1
        else:
            fields[key] = value
    if non_string_keys:
        failures.append(
            CheckFailure(
                check=CheckCode.SCHEMA_WRONG_TYPE,
                fields=(),
                detail=f"{non_string_keys} document field names are not strings",
            )
        )
    for name in sorted(_DOCUMENT_FIELDS - fields.keys()):
        failures.append(
            CheckFailure(
                check=CheckCode.SCHEMA_MISSING_FIELD,
                fields=(name,),
                detail=f"required field {name!r} is missing",
            )
        )
    _unknown_field_failures(sorted(fields.keys() - _DOCUMENT_FIELDS), "", failures)

    document_id = _check_document_id(fields, policy, failures)
    source = _check_source(fields, policy, failures)
    currency = _check_currency(fields, failures)
    order_date = _check_date(fields, "order_date", failures)
    delivery_date = _check_date(fields, "delivery_date", failures)
    if order_date is not None and delivery_date is not None and delivery_date < order_date:
        failures.append(
            CheckFailure(
                check=CheckCode.COHERENCE_DATES,
                fields=("order_date", "delivery_date"),
                detail=(
                    f"delivery_date {delivery_date.isoformat()} is before "
                    f"order_date {order_date.isoformat()}"
                ),
            )
        )
    line_totals = _check_line_items(fields, policy, currency, failures)
    subtotal = _check_money(fields, "subtotal", "subtotal", policy, failures)
    tax = _check_money(fields, "tax", "tax", policy, failures)
    discount = _check_money(fields, "discount", "discount", policy, failures)
    total = _check_money(fields, "total", "total", policy, failures)
    if line_totals is not None and subtotal is not None:
        _check_arithmetic(
            CheckCode.ARITHMETIC_SUBTOTAL,
            ("line_items", "subtotal"),
            sum(line_totals, Decimal(0)),
            subtotal,
            policy,
            failures,
        )
    if subtotal is not None and tax is not None and discount is not None and total is not None:
        _check_arithmetic(
            CheckCode.ARITHMETIC_TOTAL,
            ("subtotal", "tax", "discount", "total"),
            subtotal + tax - discount,
            total,
            policy,
            failures,
        )
    return DocumentVerdict(
        document_id=document_id,
        source=source,
        failures=tuple(failures),
    )._mint(policy)


def _unknown_field_failures(names: list[str], prefix: str, failures: list[CheckFailure]) -> None:
    """Name unknown fields, capped, with the excess counted not dropped."""
    for name in names[:_MAX_UNKNOWN_FIELD_FAILURES]:
        label = f"{prefix}.{name}" if prefix else name
        if len(label) > _MAX_ECHOED_LABEL_CHARS:
            label = label[:_MAX_ECHOED_LABEL_CHARS] + f"...({len(label)} chars)"
        failures.append(
            CheckFailure(
                check=CheckCode.SCHEMA_UNKNOWN_FIELD,
                fields=(label,),
                detail=f"unknown field {label} is not dropped silently",
            )
        )
    excess = len(names) - _MAX_UNKNOWN_FIELD_FAILURES
    if excess > 0:
        failures.append(
            CheckFailure(
                check=CheckCode.LIMIT_EXCEEDED,
                fields=(prefix,) if prefix else (),
                detail=(
                    f"{excess} further unknown fields not named individually; "
                    "the document quarantines regardless"
                ),
            )
        )


def _check_document_id(
    fields: Mapping[str, object],
    policy: ReconciliationPolicy,
    failures: list[CheckFailure],
) -> str | None:
    if "document_id" not in fields:
        return None
    value = fields["document_id"]
    if (
        not isinstance(value, str)
        or len(value) > policy.max_field_chars
        or len(value) > _MAX_ID_MATCH_CHARS
    ):
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_DOCUMENT_ID,
                fields=("document_id",),
                detail="document_id is not a bounded string",
            )
        )
        return None
    if not _pattern_matches(policy.document_id_pattern, value):
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_DOCUMENT_ID,
                fields=("document_id",),
                detail="document_id does not match the declared pattern",
            )
        )
    return value


class _PatternMatchTimeout(Exception):
    """Internal: the ID pattern match exceeded its time bound."""


def _pattern_matches(pattern: str, value: str) -> bool:
    """Fullmatch with a signal-timer backstop where the platform allows.

    Pattern-shape restrictions at policy construction bound match
    time by construction; this timer is the backstop for shapes the
    analysis cannot see. It arms only on the Unix main thread and
    restores the previous handler and timer. A timeout reads as no
    match: the document quarantines, the gate never hangs.
    """
    can_arm = hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    if not can_arm:
        return re.fullmatch(pattern, value) is not None
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def _raise_timeout(signum: int, frame: object) -> None:
        raise _PatternMatchTimeout

    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, _PATTERN_MATCH_TIMEOUT_SECONDS)
    try:
        return re.fullmatch(pattern, value) is not None
    except _PatternMatchTimeout:
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])


def _check_source(
    fields: Mapping[str, object],
    policy: ReconciliationPolicy,
    failures: list[CheckFailure],
) -> str | None:
    if "source" not in fields:
        return None
    value = fields["source"]
    if (
        not isinstance(value, str)
        or not value.strip()
        or value == _UNKNOWN_SOURCE
        or len(value) > policy.max_field_chars
        or any(ord(char) < 0x20 or 0xD800 <= ord(char) <= 0xDFFF for char in value)
    ):
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_SOURCE,
                fields=("source",),
                detail="source is not a bounded non-empty string",
            )
        )
        return None
    return value


def _check_currency(
    fields: Mapping[str, object],
    failures: list[CheckFailure],
) -> str | None:
    if "currency" not in fields:
        return None
    value = fields["currency"]
    if not isinstance(value, str) or _CURRENCY_CODE.fullmatch(value) is None:
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_CURRENCY,
                fields=("currency",),
                detail="currency is not a three-letter uppercase code",
            )
        )
        return None
    return value


def _check_date(
    fields: Mapping[str, object],
    name: str,
    failures: list[CheckFailure],
) -> date | None:
    if name not in fields:
        return None
    value = fields[name]
    parsed: date | None = None
    if isinstance(value, str) and _ISO_DATE.fullmatch(value) is not None:
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            parsed = None
    if parsed is None:
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_DATE,
                fields=(name,),
                detail=f"{name} is not a valid ISO calendar date (YYYY-MM-DD)",
            )
        )
    return parsed


def _parse_decimal(value: object, policy: ReconciliationPolicy) -> Decimal | None:
    """Exact decimal from str/int/Decimal; float and bool are refused."""
    if isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        parsed = value if value.is_finite() else None
    elif isinstance(value, int) or (
        isinstance(value, str)
        and len(value) <= policy.max_field_chars
        and _MONEY_TEXT.fullmatch(value) is not None
    ):
        parsed = Decimal(value)
    else:
        parsed = None
    if parsed is not None:
        digits, exponent = parsed.as_tuple().digits, parsed.as_tuple().exponent
        if len(digits) > _MAX_SIGNIFICANT_DIGITS:
            return None
        if isinstance(exponent, int) and abs(exponent) > _MAX_DECIMAL_EXPONENT:
            return None
    return parsed


def _decimal_places(value: Decimal) -> int:
    exponent = value.as_tuple().exponent
    return -exponent if isinstance(exponent, int) and exponent < 0 else 0


def _check_money(
    fields: Mapping[str, object],
    name: str,
    label: str,
    policy: ReconciliationPolicy,
    failures: list[CheckFailure],
) -> Decimal | None:
    if name not in fields:
        return None
    value = _parse_decimal(fields[name], policy)
    if value is None:
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_MONEY,
                fields=(label,),
                detail=f"{label} is not an exact decimal amount",
            )
        )
        return None
    if value < 0:
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_MONEY,
                fields=(label,),
                detail=f"{label} is negative",
            )
        )
        return None
    if value > policy.max_amount:
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_MONEY,
                fields=(label,),
                detail=f"{label} exceeds max_amount {policy.max_amount}",
            )
        )
        return None
    if _decimal_places(value) > policy.max_money_decimals:
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_MONEY,
                fields=(label,),
                detail=f"{label} has more than {policy.max_money_decimals} decimal places",
            )
        )
        return None
    return value


def _check_line_items(
    fields: Mapping[str, object],
    policy: ReconciliationPolicy,
    currency: str | None,
    failures: list[CheckFailure],
) -> list[Decimal] | None:
    """Validate line items; return line totals, or None if unusable."""
    if "line_items" not in fields:
        return None
    raw = fields["line_items"]
    if not isinstance(raw, list) or not raw:
        failures.append(
            CheckFailure(
                check=CheckCode.SCHEMA_WRONG_TYPE,
                fields=("line_items",),
                detail="line_items is not a non-empty list",
            )
        )
        return None
    if len(raw) > policy.max_line_items:
        failures.append(
            CheckFailure(
                check=CheckCode.LIMIT_EXCEEDED,
                fields=("line_items",),
                detail=f"line_items exceeds max_line_items={policy.max_line_items}",
            )
        )
        return None
    totals: list[Decimal] = []
    usable = True
    for index, entry in enumerate(raw):
        prefix = f"line_items[{index}]"
        if not isinstance(entry, Mapping):
            failures.append(
                CheckFailure(
                    check=CheckCode.SCHEMA_WRONG_TYPE,
                    fields=(prefix,),
                    detail=f"{prefix} is not an object",
                )
            )
            usable = False
            continue
        item: dict[str, object] = {}
        non_string_keys = 0
        for key, value in entry.items():
            if isinstance(key, str):
                item[key] = value
            else:
                non_string_keys += 1
        if non_string_keys:
            failures.append(
                CheckFailure(
                    check=CheckCode.SCHEMA_WRONG_TYPE,
                    fields=(prefix,),
                    detail=f"{prefix} has {non_string_keys} field names that are not strings",
                )
            )
            usable = False
        for name in sorted(_LINE_ITEM_REQUIRED - item.keys()):
            failures.append(
                CheckFailure(
                    check=CheckCode.SCHEMA_MISSING_FIELD,
                    fields=(f"{prefix}.{name}",),
                    detail=f"required field {prefix}.{name} is missing",
                )
            )
            usable = False
        _unknown_field_failures(sorted(item.keys() - _LINE_ITEM_FIELDS), prefix, failures)
        description = item.get("description")
        if "description" in item and (
            not isinstance(description, str)
            or len(description) > policy.max_field_chars
            or any(
                (ord(char) < 0x20 and char != "\t") or 0xD800 <= ord(char) <= 0xDFFF
                for char in description
            )
        ):
            failures.append(
                CheckFailure(
                    check=CheckCode.SCHEMA_WRONG_TYPE,
                    fields=(f"{prefix}.description",),
                    detail=f"{prefix}.description is not a bounded string",
                )
            )
        item_currency = item.get("currency")
        if "currency" in item:
            if (
                not isinstance(item_currency, str)
                or _CURRENCY_CODE.fullmatch(item_currency) is None
            ):
                failures.append(
                    CheckFailure(
                        check=CheckCode.FORMAT_CURRENCY,
                        fields=(f"{prefix}.currency",),
                        detail=f"{prefix}.currency is not a three-letter uppercase code",
                    )
                )
            elif currency is not None and item_currency != currency:
                failures.append(
                    CheckFailure(
                        check=CheckCode.COHERENCE_CURRENCY,
                        fields=("currency", f"{prefix}.currency"),
                        detail=(
                            f"{prefix}.currency {item_currency} differs from "
                            f"document currency {currency}"
                        ),
                    )
                )
        quantity = _check_quantity(item, prefix, policy, failures)
        unit_price = _check_money(item, "unit_price", f"{prefix}.unit_price", policy, failures)
        line_total = _check_money(item, "line_total", f"{prefix}.line_total", policy, failures)
        if quantity is None or unit_price is None or line_total is None:
            usable = False
            continue
        _check_arithmetic(
            CheckCode.ARITHMETIC_LINE_TOTAL,
            (f"{prefix}.quantity", f"{prefix}.unit_price", f"{prefix}.line_total"),
            quantity * unit_price,
            line_total,
            policy,
            failures,
        )
        totals.append(line_total)
    return totals if usable else None


def _check_quantity(
    item: Mapping[str, object],
    prefix: str,
    policy: ReconciliationPolicy,
    failures: list[CheckFailure],
) -> Decimal | None:
    if "quantity" not in item:
        return None
    value = _parse_decimal(item["quantity"], policy)
    if (
        value is None
        or value <= 0
        or value > policy.max_quantity
        or _decimal_places(value) > _MAX_QUANTITY_DECIMALS
    ):
        failures.append(
            CheckFailure(
                check=CheckCode.FORMAT_QUANTITY,
                fields=(f"{prefix}.quantity",),
                detail=f"{prefix}.quantity is not a positive exact decimal",
            )
        )
        return None
    return value


def _check_arithmetic(
    check: CheckCode,
    fields: tuple[str, ...],
    expected: Decimal,
    actual: Decimal,
    policy: ReconciliationPolicy,
    failures: list[CheckFailure],
) -> None:
    if abs(expected - actual) > policy.tolerance:
        failures.append(
            CheckFailure(
                check=check,
                fields=fields,
                detail=(
                    f"expected {expected} from the reconciled fields, "
                    f"found {actual} (tolerance {policy.tolerance})"
                ),
            )
        )
