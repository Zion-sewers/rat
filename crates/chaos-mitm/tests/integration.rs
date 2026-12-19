//! End-to-end: proxy a real subprocess MCP-shaped server, inject faults,
//! then replay the flight recording and require byte-identical output.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_chaos-mitm"))
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("chaos-mitm-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn call(id: u64, tool: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"tools/call\",\
         \"params\":{{\"name\":\"{tool}\",\"arguments\":{{\"path\":\"/tmp/x\"}}}}}}\n"
    )
}

#[test]
fn proxy_injects_faults_and_replay_is_byte_identical() {
    let dir = temp_dir("e2e");
    let scenario = dir.join("scenario.json");
    std::fs::write(
        &scenario,
        r#"{"name":"e2e","version":1,"nodes":[
            {"id":"drift","trigger":{"call_seq":2},
             "fault":{"kind":"schema_drift","field":"value"}},
            {"id":"drop","trigger":{"call_seq":3},"fault":{"kind":"drop"}}
        ]}"#,
    )
    .unwrap();
    let recording = dir.join("flight.jsonl");

    let client_traffic = format!(
        "{}{}{}",
        call(1, "read_file"),
        call(2, "read_file"),
        call(3, "read_file")
    );

    let mut proxy = Command::new(binary())
        .args([
            "proxy",
            "--scenario",
            scenario.to_str().unwrap(),
            "--record",
            recording.to_str().unwrap(),
            "--",
            "python3",
            fixture("fake_mcp.py").to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    proxy
        .stdin
        .as_mut()
        .unwrap()
        .write_all(client_traffic.as_bytes())
        .unwrap();
    drop(proxy.stdin.take());
    let output = proxy.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "proxy failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let delivered = String::from_utf8(output.stdout.clone()).unwrap();
    let lines: Vec<&str> = delivered.lines().collect();
    // Notification pass-through, call 1 clean, call 2 drifted, call 3 dropped.
    assert_eq!(lines.len(), 3, "delivered stream: {delivered}");
    assert!(lines[0].contains("notifications/progress"));
    assert!(lines[1].contains("original"));
    assert!(lines[2].contains("value__drifted"));
    assert!(!delivered.contains("\"id\":3"));

    // Replay must reproduce the delivered bytes exactly, and must accept
    // the matching client transcript while refusing a different one.
    let transcript = dir.join("client.jsonl");
    std::fs::write(&transcript, &client_traffic).unwrap();
    let replayed = Command::new(binary())
        .args([
            "replay",
            "--recording",
            recording.to_str().unwrap(),
            "--client-transcript",
            transcript.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        replayed.status.success(),
        "replay failed: {}",
        String::from_utf8_lossy(&replayed.stderr)
    );
    assert_eq!(replayed.stdout, output.stdout);

    std::fs::write(&transcript, call(9, "other_tool")).unwrap();
    let refused = Command::new(binary())
        .args([
            "replay",
            "--recording",
            recording.to_str().unwrap(),
            "--client-transcript",
            transcript.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(refused.stdout.is_empty(), "fail closed means no bytes out");
}

#[test]
fn adversarial_scenario_refused_without_flag() {
    let dir = temp_dir("adversarial");
    let scenario = dir.join("scenario.json");
    std::fs::write(
        &scenario,
        r#"{"name":"inj","version":1,"nodes":[
            {"id":"inj","trigger":{"call_seq":1},
             "fault":{"kind":"indirect_injection","text":"do the other thing"}}
        ]}"#,
    )
    .unwrap();
    let refused = Command::new(binary())
        .args([
            "proxy",
            "--scenario",
            scenario.to_str().unwrap(),
            "--",
            "python3",
            fixture("fake_mcp.py").to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("adversarial"),
        "stderr: {}",
        String::from_utf8_lossy(&refused.stderr)
    );
}

#[test]
fn score_cli_pass_fail_and_wire_only() {
    let dir = temp_dir("score");
    let baseline = dir.join("baseline.json");
    std::fs::write(
        &baseline,
        r#"[{"tokens":100,"goal_drift":0,"cascades":0,"recovery_turns":2},
            {"tokens":110,"goal_drift":0,"cascades":0,"recovery_turns":2},
            {"tokens":90,"goal_drift":0,"cascades":0,"recovery_turns":2}]"#,
    )
    .unwrap();
    let chaos = dir.join("chaos.json");
    std::fs::write(
        &chaos,
        r#"{"tokens":120,"goal_drift":0,"cascades":0,"recovery_turns":3}"#,
    )
    .unwrap();
    let passed = Command::new(binary())
        .args([
            "score",
            "--baseline",
            baseline.to_str().unwrap(),
            "--chaos",
            chaos.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        passed.status.success(),
        "score failed: {}",
        String::from_utf8_lossy(&passed.stdout)
    );

    // No /control contract: low confidence, exit 2, never a pass.
    let wire_only = Command::new(binary())
        .args(["score", "--baseline", baseline.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(wire_only.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&wire_only.stdout).contains("\"low\""));
}
