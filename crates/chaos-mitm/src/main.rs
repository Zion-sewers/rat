//! `chaos-mitm` binary: transparent stdio proxy, replay, and scoring.
//!
//! Usage:
//!   chaos-mitm proxy --scenario FILE [--enable-adversarial]
//!                    [--record FILE] -- `SERVER_COMMAND` [ARGS...]
//!   chaos-mitm replay --recording FILE [--client-transcript FILE]
//!   chaos-mitm score --baseline FILE [--chaos FILE]
//!
//! The proxy forwards newline-delimited JSON-RPC between its own
//! stdin/stdout (the agent runtime side) and a spawned MCP server process.
//! Tool calls (`tools/call`) are assigned a deterministic `call_seq` in
//! arrival order and scenario faults are evaluated at call time, in that
//! order, so concurrent calls and out-of-order responses cannot change
//! which faults fire. Responses are correlated by JSON-RPC id, and only
//! messages with no `method` field count as responses: server-initiated
//! requests (sampling, elicitation, roots) pass through byte-identical
//! even when their id collides with a pending tool call. Every wire line
//! is flight-recorded. Proxy flags are parsed only before `--`; tokens in
//! the server command never enable proxy behavior.
//!
//! Shutdown: when the client side reaches EOF, the server stdin is closed,
//! the child gets a bounded window to exit before it is killed, the
//! response pump drains, the recording footer is written, and the process
//! exits nonzero if recording failed at any point. A hang fault parks the
//! server-to-client pump, which is exactly the wire behavior being
//! simulated; process exit ends it.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chaos_mitm::{
    apply_faults, canonical_json, replay, score, Direction, Engine, Fault, OutcomeContract, Record,
    Recorder, ReplayKey, Scenario, WireAction,
};
use serde_json::Value;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("proxy") => run_proxy(&args[1..]),
        Some("replay") => run_replay(&args[1..]),
        Some("score") => run_score(&args[1..]),
        _ => {
            eprintln!(
                "usage: chaos-mitm <proxy|replay|score> ...\n\
                 proxy:  --scenario FILE [--enable-adversarial] [--record FILE] -- CMD...\n\
                 replay: --recording FILE [--client-transcript FILE]\n\
                 score:  --baseline FILE [--chaos FILE]"
            );
            64
        }
    };
    std::process::exit(code);
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].clone())
}

fn fail(message: &str) -> i32 {
    eprintln!("chaos-mitm: {message}");
    1
}

// ---------------------------------------------------------------------------
// proxy
// ---------------------------------------------------------------------------

struct CallInfo {
    key: ReplayKey,
    /// Faults evaluated at call time, in `call_seq` order. Applying them at
    /// response time keeps firing deterministic under concurrent calls.
    faults: Vec<(String, Fault)>,
}

type Pending = Arc<Mutex<HashMap<String, CallInfo>>>;

struct RecorderState {
    inner: Option<(Recorder, File)>,
    closed: bool,
    failed: bool,
}

type SharedRecorder = Arc<Mutex<RecorderState>>;

fn record(shared: &SharedRecorder, build: impl FnOnce(&mut Recorder) -> Record) {
    if let Ok(mut guard) = shared.lock() {
        if guard.closed {
            guard.failed = true;
            eprintln!("chaos-mitm: recording entry arrived after footer; marking failed");
            return;
        }
        if let Some((recorder, file)) = guard.inner.as_mut() {
            let record = build(recorder);
            let written = serde_json::to_string(&record)
                .map_err(|error| error.to_string())
                .and_then(|line| writeln!(file, "{line}").map_err(|error| error.to_string()))
                .and_then(|()| file.flush().map_err(|error| error.to_string()));
            if let Err(error) = written {
                guard.failed = true;
                eprintln!("chaos-mitm: recording write failed: {error}");
            }
        }
    }
}

fn tool_call_key(message: &Value, call_seq: u64) -> Option<ReplayKey> {
    if message.get("method").and_then(Value::as_str) != Some("tools/call") {
        return None;
    }
    let params = message.get("params")?;
    let tool_name = params.get("name").and_then(Value::as_str)?;
    let arguments = params.get("arguments").cloned().unwrap_or(Value::Null);
    Some(ReplayKey::new(call_seq, tool_name, &arguments))
}

/// Parse proxy flags from the slice before `--` only. Unknown flags are
/// refused so a typo cannot silently disable recording or gating.
fn parse_proxy_flags(args: &[String]) -> Result<(Option<String>, Option<String>, bool), String> {
    let mut scenario = None;
    let mut record_path = None;
    let mut adversarial = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--scenario" => {
                if scenario.is_some() {
                    return Err("duplicate --scenario flag".to_string());
                }
                scenario = Some(
                    args.get(index + 1)
                        .ok_or("--scenario requires a value")?
                        .clone(),
                );
                index += 2;
            }
            "--record" => {
                if record_path.is_some() {
                    return Err("duplicate --record flag".to_string());
                }
                record_path = Some(
                    args.get(index + 1)
                        .ok_or("--record requires a value")?
                        .clone(),
                );
                index += 2;
            }
            "--enable-adversarial" => {
                if adversarial {
                    return Err("duplicate --enable-adversarial flag".to_string());
                }
                adversarial = true;
                index += 1;
            }
            other => return Err(format!("unknown proxy flag {other:?}")),
        }
    }
    Ok((scenario, record_path, adversarial))
}

fn run_proxy(args: &[String]) -> i32 {
    let Some(separator) = args.iter().position(|arg| arg == "--") else {
        return fail("proxy requires `-- SERVER_COMMAND [ARGS...]`");
    };
    let (scenario_path, record_path, adversarial) = match parse_proxy_flags(&args[..separator]) {
        Ok(parsed) => parsed,
        Err(message) => return fail(&message),
    };
    let Some(scenario_path) = scenario_path else {
        return fail("proxy requires --scenario FILE");
    };
    let server_command = &args[separator + 1..];
    if server_command.is_empty() {
        return fail("proxy requires a server command after `--`");
    }
    let scenario_text = match std::fs::read_to_string(&scenario_path) {
        Ok(text) => text,
        Err(error) => return fail(&format!("cannot read scenario {scenario_path}: {error}")),
    };
    let scenario = match Scenario::load(&scenario_text, adversarial) {
        Ok(scenario) => scenario,
        Err(error) => return fail(&error.to_string()),
    };
    let mut engine = match Engine::new(scenario.clone()) {
        Ok(engine) => engine,
        Err(error) => return fail(&error.to_string()),
    };

    let shared_recorder = match open_recorder(&scenario, record_path) {
        Ok(shared) => shared,
        Err(message) => return fail(&message),
    };

    let mut child: Child = match Command::new(&server_command[0])
        .args(&server_command[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            return fail(&format!(
                "cannot spawn server command {:?}: {error}",
                server_command[0]
            ))
        }
    };
    let Some(server_stdin) = child.stdin.take() else {
        return fail("server stdin unavailable");
    };
    let Some(server_stdout) = child.stdout.take() else {
        return fail("server stdout unavailable");
    };
    let server_writer = Arc::new(Mutex::new(server_stdin));
    let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
    let hang_active = Arc::new(AtomicBool::new(false));
    let protocol_failed = Arc::new(AtomicBool::new(false));

    // Server-to-client pump.
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    {
        let pending = Arc::clone(&pending);
        let shared_recorder = Arc::clone(&shared_recorder);
        let hang_active = Arc::clone(&hang_active);
        std::thread::spawn(move || {
            pump_server_to_client(server_stdout, &pending, &shared_recorder, &hang_active);
            let _ = done_tx.send(());
        });
    }

    // Client-to-server pump on this thread; faults evaluate here, at call
    // time, in deterministic call_seq order.
    pump_client_to_server(
        &server_writer,
        &pending,
        &shared_recorder,
        &mut engine,
        &protocol_failed,
    );

    shutdown(
        child,
        server_writer,
        &done_rx,
        &hang_active,
        &protocol_failed,
        &shared_recorder,
        scenario.total_latency_cap_ms(),
    )
}

fn open_recorder(
    scenario: &Scenario,
    record_path: Option<String>,
) -> Result<SharedRecorder, String> {
    let shared: SharedRecorder = Arc::new(Mutex::new(RecorderState {
        inner: None,
        closed: false,
        failed: false,
    }));
    if let Some(record_path) = record_path {
        let mut file = File::create(&record_path)
            .map_err(|error| format!("cannot create recording {record_path}: {error}"))?;
        let header = Recorder::header(scenario);
        serde_json::to_string(&header)
            .map_err(|error| error.to_string())
            .and_then(|line| writeln!(file, "{line}").map_err(|e| e.to_string()))
            .and_then(|()| file.flush().map_err(|e| e.to_string()))
            .map_err(|error| format!("cannot write recording header: {error}"))?;
        if let Ok(mut guard) = shared.lock() {
            guard.inner = Some((Recorder::new(), file));
        }
    }
    Ok(shared)
}

/// Client EOF shutdown: close server stdin, bound the child exit window
/// (kill on timeout), drain the response pump, then write the footer.
/// Returns 1 when recording failed at any point.
fn shutdown(
    mut child: Child,
    server_writer: Arc<Mutex<std::process::ChildStdin>>,
    done_rx: &std::sync::mpsc::Receiver<()>,
    hang_active: &Arc<AtomicBool>,
    protocol_failed: &Arc<AtomicBool>,
    shared_recorder: &SharedRecorder,
    total_latency_cap_ms: u64,
) -> i32 {
    if let Ok(mut writer) = server_writer.lock() {
        let _ = writer.flush();
    }
    // Dropping the last writer closes server stdin, signalling EOF.
    drop(server_writer);
    let (kill_tx, kill_rx) = std::sync::mpsc::channel::<()>();
    let (wait_tx, wait_rx) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        loop {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) => {
                    if kill_rx.try_recv().is_ok() {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
        let _ = wait_tx.send(());
    });
    let child_exited = wait_rx.recv_timeout(Duration::from_secs(5)).is_ok();
    if !child_exited {
        eprintln!("chaos-mitm: server did not exit after stdin EOF; killing it");
        let _ = kill_tx.send(());
        let _ = wait_rx.recv_timeout(Duration::from_secs(2));
    }
    // A parked hang fault never drains and is not a failure: the
    // undelivered response is recorded as such. The hang flag is polled
    // during the wait, not sampled once, because a hang queued behind a
    // latency fault only parks after the earlier response delivers. Any
    // other session must drain fully; delays serialize in the pump, so
    // the bound is the scenario's total latency cap, not one fault.
    let deadline = std::time::Instant::now() + drain_timeout(total_latency_cap_ms, false);
    let mut drained = false;
    let mut hang = false;
    loop {
        if done_rx.try_recv().is_ok() {
            drained = true;
            break;
        }
        if hang_active.load(Ordering::SeqCst) {
            hang = true;
            break;
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    if !drained && !hang {
        eprintln!(
            "chaos-mitm: response pump did not drain; \
             recording is truncated and the session is marked failed"
        );
    }
    let _ = child_exited;
    // Close before the footer so a late pump entry cannot land after it;
    // the footer itself writes directly under the lock.
    if let Ok(mut guard) = shared_recorder.lock() {
        guard.closed = true;
        if (!drained && !hang) || protocol_failed.load(Ordering::SeqCst) {
            guard.failed = true;
        }
        if let Some((recorder, file)) = guard.inner.as_mut() {
            let footer = recorder.footer();
            let written = serde_json::to_string(&footer)
                .map_err(|error| error.to_string())
                .and_then(|line| writeln!(file, "{line}").map_err(|e| e.to_string()))
                .and_then(|()| file.flush().map_err(|e| e.to_string()));
            if written.is_err() {
                guard.failed = true;
            }
        }
        i32::from(guard.failed)
    } else {
        1
    }
}

fn pump_client_to_server(
    server_writer: &Arc<Mutex<std::process::ChildStdin>>,
    pending: &Pending,
    shared_recorder: &SharedRecorder,
    engine: &mut Engine,
    protocol_failed: &Arc<AtomicBool>,
) {
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut call_seq: u64 = 0;
    loop {
        let mut raw = Vec::new();
        match reader.read_until(b'\n', &mut raw) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let mut replay_key = None;
        if let Ok(message) = serde_json::from_slice::<Value>(&raw) {
            if message.get("method").and_then(Value::as_str) == Some("tools/call")
                && message.get("id").is_some()
            {
                // Only a well-formed call consumes a sequence number; a
                // malformed one must not shift later triggers.
                replay_key = tool_call_key(&message, call_seq + 1);
                if let (Some(id), Some(key)) = (message.get("id"), replay_key.clone()) {
                    call_seq += 1;
                    if let Ok(mut map) = pending.lock() {
                        match map.entry(canonical_json(id)) {
                            std::collections::hash_map::Entry::Vacant(entry) => {
                                let faults = engine.faults_for(key.call_seq, &key.tool_name);
                                entry.insert(CallInfo { key, faults });
                            }
                            std::collections::hash_map::Entry::Occupied(_) => {
                                // Faults are not evaluated, so no node
                                // burns unapplied on a duplicate id.
                                eprintln!(
                                    "chaos-mitm: duplicate pending JSON-RPC id {}; \
                                     keeping the first call, session marked failed",
                                    canonical_json(id)
                                );
                                protocol_failed.store(true, Ordering::SeqCst);
                            }
                        }
                    }
                }
            }
        }
        let recorded_key = replay_key;
        record(shared_recorder, |recorder| {
            recorder.entry(
                Direction::ClientToServer,
                recorded_key,
                Vec::new(),
                true,
                &raw,
            )
        });
        if let Ok(mut writer) = server_writer.lock() {
            if writer.write_all(&raw).is_err() || writer.flush().is_err() {
                break;
            }
        }
    }
}

fn pump_server_to_client(
    server_stdout: std::process::ChildStdout,
    pending: &Pending,
    shared_recorder: &SharedRecorder,
    hang_active: &Arc<AtomicBool>,
) {
    let mut reader = BufReader::new(server_stdout);
    let stdout = io::stdout();
    loop {
        let mut raw = Vec::new();
        match reader.read_until(b'\n', &mut raw) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let mut delivered_raw = raw.clone();
        let mut replay_key = None;
        let mut fault_nodes: Vec<String> = Vec::new();
        let mut action = WireAction::Forward;

        if let Ok(mut message) = serde_json::from_slice::<Value>(&raw) {
            // Only responses correlate: a message carrying `method` is a
            // server-initiated request or notification, whatever its id.
            let is_response = message.get("method").is_none() && message.get("id").is_some();
            let call = if is_response {
                message.get("id").and_then(|id| {
                    pending
                        .lock()
                        .ok()
                        .and_then(|mut map| map.remove(&canonical_json(id)))
                })
            } else {
                None
            };
            if let Some(call) = call {
                replay_key = Some(call.key.clone());
                if !call.faults.is_empty() {
                    fault_nodes = call.faults.iter().map(|(id, _)| id.clone()).collect();
                    let before = message.clone();
                    action = apply_faults(&mut message, &call.faults);
                    // Re-serialize only when a fault actually rewrote
                    // content. Latency, drop, hang, and mutation faults
                    // that turn out to be no-ops (drift on an absent
                    // field, bomb on an error response) deliver and record
                    // the exact server bytes.
                    if message != before {
                        let mut serialized = canonical_json(&message).into_bytes();
                        serialized.push(b'\n');
                        delivered_raw = serialized;
                    }
                }
            }
        }

        match action {
            WireAction::Drop => {
                record(shared_recorder, |recorder| {
                    recorder.entry(
                        Direction::ServerToClient,
                        replay_key,
                        fault_nodes,
                        false,
                        &delivered_raw,
                    )
                });
            }
            WireAction::Hang => {
                // Record first, then flag: shutdown treats the flag as
                // proof the hang entry is already in the recording.
                record(shared_recorder, |recorder| {
                    recorder.entry(
                        Direction::ServerToClient,
                        replay_key,
                        fault_nodes,
                        false,
                        &delivered_raw,
                    )
                });
                hang_active.store(true, Ordering::SeqCst);
                // The wire stalls here, by design. Process exit ends it.
                loop {
                    std::thread::sleep(Duration::from_secs(3600));
                }
            }
            WireAction::Forward | WireAction::Delay(_) => {
                if let WireAction::Delay(ms) = action {
                    std::thread::sleep(Duration::from_millis(ms));
                }
                record(shared_recorder, |recorder| {
                    recorder.entry(
                        Direction::ServerToClient,
                        replay_key,
                        fault_nodes,
                        true,
                        &delivered_raw,
                    )
                });
                let mut out = stdout.lock();
                if out.write_all(&delivered_raw).is_err() || out.flush().is_err() {
                    break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// replay
// ---------------------------------------------------------------------------

fn run_replay(args: &[String]) -> i32 {
    let Some(recording_path) = flag_value(args, "--recording") else {
        return fail("replay requires --recording FILE");
    };
    let jsonl = match std::fs::read_to_string(&recording_path) {
        Ok(text) => text,
        Err(error) => return fail(&format!("cannot read recording {recording_path}: {error}")),
    };
    let transcript = match flag_value(args, "--client-transcript") {
        Some(path) => match std::fs::read(&path) {
            Ok(bytes) => Some(bytes),
            Err(error) => return fail(&format!("cannot read client transcript {path}: {error}")),
        },
        None => None,
    };
    match replay(&jsonl, transcript.as_deref()) {
        Ok(out) => {
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            if lock.write_all(&out.bytes).is_err() || lock.flush().is_err() {
                return fail("cannot write replay bytes to stdout");
            }
            eprintln!(
                "chaos-mitm: replayed scenario {:?}, {} faults fired, {} bytes",
                out.scenario_name,
                out.faults_fired,
                out.bytes.len()
            );
            0
        }
        Err(error) => fail(&error.to_string()),
    }
}

// ---------------------------------------------------------------------------
// score
// ---------------------------------------------------------------------------

fn run_score(args: &[String]) -> i32 {
    let Some(baseline_path) = flag_value(args, "--baseline") else {
        return fail("score requires --baseline FILE (JSON array of outcome contracts)");
    };
    let baseline_text = match std::fs::read_to_string(&baseline_path) {
        Ok(text) => text,
        Err(error) => return fail(&format!("cannot read baseline {baseline_path}: {error}")),
    };
    let baseline: Vec<OutcomeContract> = match serde_json::from_str(&baseline_text) {
        Ok(value) => value,
        Err(error) => return fail(&format!("invalid baseline file: {error}")),
    };
    // The chaos outcome contract is the /control payload. Omitting it is a
    // supported mode: the report stays low-confidence and cannot pass.
    let chaos: Option<OutcomeContract> = match flag_value(args, "--chaos") {
        Some(path) => {
            let mut text = String::new();
            let read = File::open(&path).and_then(|mut file| file.read_to_string(&mut text));
            if let Err(error) = read {
                return fail(&format!("cannot read chaos contract {path}: {error}"));
            }
            match serde_json::from_str(&text) {
                Ok(value) => Some(value),
                Err(error) => return fail(&format!("invalid chaos contract: {error}")),
            }
        }
        None => None,
    };
    let report = score(&baseline, chaos.as_ref());
    match serde_json::to_string_pretty(&report) {
        Ok(text) => println!("{text}"),
        Err(error) => return fail(&format!("cannot serialize report: {error}")),
    }
    if report.passed {
        0
    } else {
        2
    }
}

/// Shutdown drain bound. Hang faults park the pump by design and get a
/// short window; every other session gets the scenario's total latency
/// cap (delays serialize) plus slack for process teardown.
fn drain_timeout(total_latency_cap_ms: u64, hang_active: bool) -> Duration {
    if hang_active {
        Duration::from_millis(200)
    } else {
        Duration::from_millis(total_latency_cap_ms + 5_000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_bound_covers_serialized_latency() {
        // Two maximum latency faults serialize to 120s in the pump; the
        // drain bound must cover the sum, not a single fault.
        assert_eq!(
            drain_timeout(120_000, false),
            Duration::from_millis(125_000)
        );
        assert_eq!(drain_timeout(0, false), Duration::from_millis(5_000));
        assert_eq!(drain_timeout(120_000, true), Duration::from_millis(200));
    }

    #[test]
    fn proxy_flags_reject_duplicates_and_unknowns() {
        let dup = vec![
            "--scenario".to_string(),
            "a".to_string(),
            "--scenario".to_string(),
            "b".to_string(),
        ];
        assert!(parse_proxy_flags(&dup).is_err());
        let unknown = vec!["--bogus".to_string()];
        assert!(parse_proxy_flags(&unknown).is_err());
        let ok = vec![
            "--scenario".to_string(),
            "a".to_string(),
            "--enable-adversarial".to_string(),
        ];
        let (scenario, record, adversarial) = parse_proxy_flags(&ok).unwrap();
        assert_eq!(scenario.as_deref(), Some("a"));
        assert!(record.is_none());
        assert!(adversarial);
    }
}
