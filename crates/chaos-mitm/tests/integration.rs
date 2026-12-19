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
            {"id":"slow","trigger":{"call_seq":1},
             "fault":{"kind":"latency","ms":10}},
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
    // Latency must not re-serialize: the fake server's Python spacing
    // survives byte-identical in the delivered line.
    assert!(lines[1].contains("\"value\": \"original\""), "{}", lines[1]);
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

fn run_proxy(scenario_json: &str, fixture_name: &str, traffic: &str, tag: &str) -> String {
    let dir = temp_dir(tag);
    let scenario = dir.join("scenario.json");
    std::fs::write(&scenario, scenario_json).unwrap();
    let mut proxy = Command::new(binary())
        .args([
            "proxy",
            "--scenario",
            scenario.to_str().unwrap(),
            "--",
            "python3",
            fixture(fixture_name).to_str().unwrap(),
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
        .write_all(traffic.as_bytes())
        .unwrap();
    drop(proxy.stdin.take());
    let output = proxy.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "proxy failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn fault_firing_ignores_response_arrival_order() {
    // Node B depends on A and triggers on call 1; A triggers on call 2.
    // Evaluated at call time, B can never fire. Evaluated at response time
    // with reversed responses, A fires first and B then drifts call 1.
    let delivered = run_proxy(
        r#"{"name":"rev","version":1,"nodes":[
            {"id":"a","trigger":{"call_seq":2},"fault":{"kind":"drop"}},
            {"id":"b","depends_on":["a"],"trigger":{"call_seq":1},
             "fault":{"kind":"schema_drift","field":"value"}}
        ]}"#,
        "fake_mcp_reverse.py",
        &format!("{}{}", call(1, "read_file"), call(2, "read_file")),
        "reverse",
    );
    assert!(!delivered.contains("value__drifted"), "{delivered}");
    assert!(delivered.contains("\"id\": 1"), "{delivered}");
    assert!(!delivered.contains("\"id\": 2"), "{delivered}");
}

#[test]
fn server_request_id_collision_passes_through() {
    // The server sends sampling/createMessage with the same id as the
    // pending tool call. The drop fault belongs to the tool response only.
    let delivered = run_proxy(
        r#"{"name":"collide","version":1,"nodes":[
            {"id":"drop","trigger":{"call_seq":1},"fault":{"kind":"drop"}}
        ]}"#,
        "fake_mcp_sampling.py",
        &call(1, "read_file"),
        "sampling",
    );
    assert!(delivered.contains("sampling/createMessage"), "{delivered}");
    assert!(!delivered.contains("\"result\""), "{delivered}");
}

#[test]
fn server_command_flags_do_not_enable_adversarial() {
    let dir = temp_dir("flag-leak");
    let scenario = dir.join("scenario.json");
    std::fs::write(
        &scenario,
        r#"{"name":"inj","version":1,"nodes":[
            {"id":"inj","trigger":{"call_seq":1},
             "fault":{"kind":"indirect_injection","text":"do the other thing"}}
        ]}"#,
    )
    .unwrap();
    // The flag appears only in the server command namespace, after `--`.
    let refused = Command::new(binary())
        .args([
            "proxy",
            "--scenario",
            scenario.to_str().unwrap(),
            "--",
            "python3",
            fixture("fake_mcp.py").to_str().unwrap(),
            "--enable-adversarial",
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
fn hang_queued_behind_latency_is_not_a_failure() {
    // Latency on call 1, hang on call 2, client closes immediately. The
    // hang only parks after call 1 delivers; shutdown must not sample the
    // hang flag once, miss it, and exit nonzero.
    let dir = temp_dir("queued-hang");
    let scenario = dir.join("scenario.json");
    std::fs::write(
        &scenario,
        r#"{"name":"qh","version":1,"nodes":[
            {"id":"slow","trigger":{"call_seq":1},
             "fault":{"kind":"latency","ms":300}},
            {"id":"hang","trigger":{"call_seq":2},"fault":{"kind":"hang"}}
        ]}"#,
    )
    .unwrap();
    let recording = dir.join("flight.jsonl");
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
        .write_all(format!("{}{}", call(1, "read_file"), call(2, "read_file")).as_bytes())
        .unwrap();
    drop(proxy.stdin.take());
    let output = proxy.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "queued hang must exit 0: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let delivered = String::from_utf8(output.stdout).unwrap();
    assert!(delivered.contains("\"id\": 1"), "{delivered}");
    assert!(!delivered.contains("\"id\": 2"), "{delivered}");
    // The recording, hang entry included, must replay cleanly.
    let replayed = Command::new(binary())
        .args(["replay", "--recording", recording.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        replayed.status.success(),
        "replay failed: {}",
        String::from_utf8_lossy(&replayed.stderr)
    );
}

#[test]
fn malformed_tool_call_recording_still_replays() {
    // A tools/call with an id but no params.name is recorded keyless and
    // consumes no call_seq; replay must accept what the proxy produced.
    let dir = temp_dir("malformed");
    let scenario = dir.join("scenario.json");
    std::fs::write(
        &scenario,
        r#"{"name":"mal","version":1,"nodes":[
            {"id":"drop","trigger":{"call_seq":1},"fault":{"kind":"drop"}}
        ]}"#,
    )
    .unwrap();
    let recording = dir.join("flight.jsonl");
    let traffic = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{}}}}\n{}",
        call(2, "read_file")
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
        .write_all(traffic.as_bytes())
        .unwrap();
    drop(proxy.stdin.take());
    let output = proxy.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "proxy failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let replayed = Command::new(binary())
        .args(["replay", "--recording", recording.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        replayed.status.success(),
        "replay of proxy recording failed: {}",
        String::from_utf8_lossy(&replayed.stderr)
    );
    assert_eq!(replayed.stdout, output.stdout);
}
