"""Poison-pill shutdown discipline battery (rat #94).

The load-bearing tests cross real boundaries: pickle for sentinel
identity, spawn processes for the pool, and a real SIGTERM to a real
subprocess for the persisted scan state. In-process stand-ins cannot
catch the failure class this issue names.
"""

from __future__ import annotations

import json
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mcp_guard.worker_shutdown import (
    CHAOS_SCENARIOS,
    POISON_PILL,
    GuardWorkerPool,
    PoolClosedError,
    ScanIncompleteError,
    ScanState,
    ScanStateError,
    ScanStateStore,
    is_poison_pill,
    require_serialization_identity_safe,
)


def _double(value: int) -> int:
    return value * 2


def _slow_double(value: int) -> int:
    time.sleep(0.05)
    return value * 2


def _describe(value: object) -> str:
    return type(value).__name__


def _explode_on_three(value: int) -> int:
    if value == 3:
        raise RuntimeError("guard blew up on item 3")
    return value


def _sleep_forever(value: int) -> int:
    time.sleep(30)
    return value


# --- sentinel identity ---------------------------------------------------


def test_poison_pill_is_ellipsis_and_survives_pickle_identity() -> None:
    assert POISON_PILL is Ellipsis
    round_tripped = pickle.loads(pickle.dumps(POISON_PILL))
    assert round_tripped is POISON_PILL
    assert is_poison_pill(round_tripped)


def test_object_sentinel_loses_identity_through_pickle() -> None:
    # The exact trap from the issue: this is why object() is refused.
    candidate = object()
    round_tripped = pickle.loads(pickle.dumps(candidate))
    assert round_tripped is not candidate
    assert round_tripped != candidate


@pytest.mark.parametrize("candidate", [object(), None, "stop", 0, False, ()])
def test_non_ellipsis_sentinels_are_refused(candidate: object) -> None:
    with pytest.raises(ValueError, match="Ellipsis"):
        require_serialization_identity_safe(candidate)


def test_pool_refuses_object_sentinel_before_spawning() -> None:
    with pytest.raises(ValueError, match="Ellipsis"):
        GuardWorkerPool(workers=1, handler=_double, sentinel=object())


def test_is_poison_pill_is_identity_not_equality() -> None:
    assert is_poison_pill(Ellipsis)
    assert not is_poison_pill(None)
    assert not is_poison_pill("...")


# --- pool drain semantics --------------------------------------------------


def test_worker_exits_on_pill_after_draining_queued_work() -> None:
    pool: GuardWorkerPool[int, int] = GuardWorkerPool(workers=2, handler=_slow_double)
    seqs = [pool.submit(value) for value in range(6)]
    report = pool.shutdown(timeout_seconds=30.0)
    assert report.drained
    assert report.workers_exited == 2
    assert report.workers_terminated == 0
    results = pool.results()
    assert [result.seq for result in results] == seqs
    assert [result.value for result in results] == [0, 2, 4, 6, 8, 10]
    assert all(result.ok for result in results)


def test_ellipsis_payload_is_data_not_a_shutdown_signal() -> None:
    pool: GuardWorkerPool[object, str] = GuardWorkerPool(workers=1, handler=_describe)
    pool.submit(Ellipsis)
    pool.submit("after")
    report = pool.shutdown(timeout_seconds=30.0)
    assert report.drained
    assert [result.value for result in pool.results()] == ["ellipsis", "str"]


def test_handler_failure_is_recorded_and_pool_still_drains() -> None:
    pool: GuardWorkerPool[int, int] = GuardWorkerPool(
        workers=2, handler=_explode_on_three
    )
    for value in range(5):
        pool.submit(value)
    report = pool.shutdown(timeout_seconds=30.0)
    assert report.drained
    results = pool.results()
    failed = [result for result in results if not result.ok]
    assert len(failed) == 1
    assert failed[0].seq == 3
    assert failed[0].error is not None
    assert "RuntimeError" in failed[0].error
    assert [result.value for result in results if result.ok] == [0, 1, 2, 4]


def test_stuck_worker_shutdown_terminates_and_reports_not_drained() -> None:
    pool: GuardWorkerPool[int, int] = GuardWorkerPool(workers=1, handler=_sleep_forever)
    pool.submit(1)
    report = pool.shutdown(timeout_seconds=1.0)
    assert not report.drained
    assert report.workers_terminated == 1
    assert report.workers_exited == 0
    with pytest.raises(PoolClosedError, match="did not drain"):
        pool.results()


def test_submit_after_shutdown_and_double_shutdown_refused() -> None:
    pool: GuardWorkerPool[int, int] = GuardWorkerPool(workers=1, handler=_double)
    pool.submit(2)
    with pytest.raises(PoolClosedError):
        pool.results()
    assert pool.shutdown(timeout_seconds=30.0).drained
    with pytest.raises(PoolClosedError):
        pool.submit(3)
    with pytest.raises(PoolClosedError):
        pool.shutdown(timeout_seconds=30.0)


@pytest.mark.parametrize("workers", [0, -1, True])
def test_invalid_worker_count_refused(workers: int) -> None:
    with pytest.raises(ValueError, match="workers"):
        GuardWorkerPool(workers=workers, handler=_double)


# --- persisted scan state ----------------------------------------------------


def test_begin_writes_scan_incomplete_and_gate_refuses(tmp_path: Path) -> None:
    store = ScanStateStore(tmp_path / "scan.json")
    record = store.begin("scan-1")
    assert record.state is ScanState.SCAN_INCOMPLETE
    assert store.read().state.value == "scan-incomplete"
    with pytest.raises(ScanIncompleteError, match="scan-incomplete"):
        store.require_complete()


def test_mark_complete_only_path_and_gate_accepts(tmp_path: Path) -> None:
    store = ScanStateStore(tmp_path / "scan.json")
    store.begin("scan-1")
    record = store.mark_complete(scan_id="scan-1", completed_items=5, failed_items=0)
    assert record.state is ScanState.COMPLETE
    assert store.require_complete().completed_items == 5


def test_mark_complete_refuses_any_failure(tmp_path: Path) -> None:
    store = ScanStateStore(tmp_path / "scan.json")
    store.begin("scan-1")
    with pytest.raises(ScanIncompleteError, match="failed"):
        store.mark_complete(scan_id="scan-1", completed_items=4, failed_items=1)
    assert store.read().state is ScanState.SCAN_INCOMPLETE


def test_begin_replaces_stale_complete_verdict(tmp_path: Path) -> None:
    store = ScanStateStore(tmp_path / "scan.json")
    store.begin("scan-1")
    store.mark_complete(scan_id="scan-1", completed_items=1, failed_items=0)
    store.begin("scan-2")
    with pytest.raises(ScanIncompleteError):
        store.require_complete()


def test_scan_id_mismatch_refused(tmp_path: Path) -> None:
    store = ScanStateStore(tmp_path / "scan.json")
    store.begin("scan-1")
    with pytest.raises(ScanStateError, match="does not match"):
        store.mark_complete(scan_id="other", completed_items=1, failed_items=0)


@pytest.mark.parametrize(
    "raw",
    [
        "{torn json",
        json.dumps({"scan_id": "s", "state": "complete"}),
        json.dumps(
            {
                "scan_id": "s",
                "state": "clean",
                "completed_items": 1,
                "failed_items": 0,
                "interrupted": False,
            }
        ),
        json.dumps(
            {
                "scan_id": "s",
                "state": "complete",
                "completed_items": 1,
                "failed_items": 1,
                "interrupted": False,
            }
        ),
        json.dumps(
            {
                "scan_id": "s",
                "state": "complete",
                "completed_items": 1,
                "failed_items": 0,
                "interrupted": True,
            }
        ),
        json.dumps(
            {
                "scan_id": "s",
                "state": "complete",
                "completed_items": True,
                "failed_items": 0,
                "interrupted": False,
            }
        ),
        json.dumps(
            {
                "scan_id": "s",
                "state": "complete",
                "completed_items": 1,
                "failed_items": 0,
                "interrupted": False,
                "verdict": "allow",
            }
        ),
    ],
)
def test_corrupt_or_forged_state_fails_closed(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "scan.json"
    path.write_text(raw, encoding="utf-8")
    store = ScanStateStore(path)
    with pytest.raises(ScanStateError):
        store.read()
    with pytest.raises(ScanStateError):
        store.require_complete()


def test_missing_state_fails_closed(tmp_path: Path) -> None:
    store = ScanStateStore(tmp_path / "absent.json")
    with pytest.raises(ScanStateError):
        store.require_complete()


def test_sigterm_mid_scan_leaves_scan_incomplete(tmp_path: Path) -> None:
    state_path = tmp_path / "scan.json"
    ready_path = tmp_path / "ready"
    src = Path(__file__).resolve().parents[1] / "src"
    script = (
        "import time\n"
        "from pathlib import Path\n"
        "from mcp_guard.worker_shutdown import ScanStateStore, install_sigterm_guard\n"
        f"store = ScanStateStore(Path({str(state_path)!r}))\n"
        "store.begin('chaos-scan')\n"
        "install_sigterm_guard(store, 'chaos-scan')\n"
        f"Path({str(ready_path)!r}).write_text('ready')\n"
        "time.sleep(60)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src)
    proc = subprocess.Popen([sys.executable, "-c", script], env=env)
    try:
        deadline = time.monotonic() + 30.0
        while not ready_path.exists():
            assert time.monotonic() < deadline, "child never became ready"
            assert proc.poll() is None, "child died before SIGTERM"
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    store = ScanStateStore(state_path)
    record = store.read()
    assert record.state is ScanState.SCAN_INCOMPLETE
    assert record.state.value == "scan-incomplete"
    if os.name == "posix":
        assert record.interrupted
        assert proc.returncode == -signal.SIGTERM
    with pytest.raises(ScanIncompleteError):
        store.require_complete()


def test_three_chaos_scenarios_with_detection_rules() -> None:
    assert len(CHAOS_SCENARIOS) == 3
    names = [scenario.name for scenario in CHAOS_SCENARIOS]
    assert names == [
        "sigterm-mid-scan",
        "worker-handler-failure",
        "stuck-worker-shutdown-timeout",
    ]
    for scenario in CHAOS_SCENARIOS:
        assert scenario.trigger
        assert scenario.detection_rule
        assert scenario.required_state is ScanState.SCAN_INCOMPLETE
