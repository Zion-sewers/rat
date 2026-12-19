"""Pin the rat#104 Rust CI contract so it cannot silently weaken.

The issue requires, wired before the first feature PR merges: cargo test on
every PR (ubuntu-latest), clippy with -D warnings, a pinned and declared
MSRV, and a workflow step that fails if the toolchain is missing instead of
skipping. These tests read the workflow file and the crate manifest, the
same pattern as test_ci_maturity.py and test_codeql_workflow.py.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "rust.yml"
CRATE = REPO_ROOT / "crates" / "chaos-mitm"


def _doc() -> dict:
    assert WORKFLOW.exists(), f"rust.yml missing: {WORKFLOW}"
    raw = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    if "on" not in raw and True in raw:
        raw["on"] = raw.pop(True)
    return raw


def _run_lines() -> str:
    doc = _doc()
    lines = []
    for job in doc["jobs"].values():
        for step in job["steps"]:
            lines.append(str(step.get("run", "")))
    return "\n".join(lines)


def test_workflow_runs_on_push_and_pull_request() -> None:
    triggers = _doc()["on"]
    assert "push" in triggers
    assert "pull_request" in triggers


def test_ubuntu_runner() -> None:
    jobs = _doc()["jobs"]
    assert any(job.get("runs-on") == "ubuntu-latest" for job in jobs.values())


def test_cargo_test_and_clippy_gates() -> None:
    run = _run_lines()
    assert "cargo test" in run
    assert "cargo clippy" in run
    assert "-D warnings" in run


def test_toolchain_missing_fails_closed() -> None:
    run = _run_lines()
    # The verify step must exit nonzero when cargo/rustc are absent; a
    # conditional skip would silently green the job.
    assert "command -v cargo" in run
    assert "command -v rustc" in run
    assert "exit 1" in run


def test_msrv_pinned_and_declared() -> None:
    manifest = (CRATE / "Cargo.toml").read_text(encoding="utf-8")
    assert 'rust-version = "1.85"' in manifest
    toolchain = (CRATE / "rust-toolchain.toml").read_text(encoding="utf-8")
    assert 'channel = "1.85.0"' in toolchain
    assert "1.85.0" in _run_lines()


def test_crate_sources_exist() -> None:
    for relative in (
        "src/lib.rs",
        "src/main.rs",
        "README.md",
        "scenarios/example.json",
    ):
        assert (CRATE / relative).exists(), f"missing crates/chaos-mitm/{relative}"
