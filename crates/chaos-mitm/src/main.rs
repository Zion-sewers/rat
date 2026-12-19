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
//! arrival order; responses are correlated by JSON-RPC id, faults from the
//! scenario DAG are applied, and every wire line is flight-recorded.
//! Messages that are not tool-call responses (notifications, server
//! requests, other methods) pass through byte-identical and are recorded.
//!
//! Shutdown: when the client side reaches EOF, the server stdin is closed,
//! the child is waited on, the recording footer is written, and the process
//! exits. A hang fault parks the server-to-client pump, which is exactly
//! the wire behavior being simulated; process exit ends it.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chaos_mitm::{
    apply_faults, canonical_json, replay, score, Direction, Engine, OutcomeContract, Record,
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
}

type Pending = Arc<Mutex<HashMap<String, CallInfo>>>;
type SharedRecorder = Arc<Mutex<Option<(Recorder, File)>>>;

fn record(shared: &SharedRecorder, build: impl FnOnce(&mut Recorder) -> Record) {
    if let Ok(mut guard) = shared.lock() {
        if let Some((recorder, file)) = guard.as_mut() {
            let record = build(recorder);
            if let Ok(line) = serde_json::to_string(&record) {
                let _ = writeln!(file, "{line}");
                let _ = file.flush();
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

fn run_proxy(args: &[String]) -> i32 {
    let Some(scenario_path) = flag_value(args, "--scenario") else {
        return fail("proxy requires --scenario FILE");
    };
    let adversarial = args.iter().any(|arg| arg == "--enable-adversarial");
    let Some(separator) = args.iter().position(|arg| arg == "--") else {
        return fail("proxy requires `-- SERVER_COMMAND [ARGS...]`");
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
    let engine = match Engine::new(scenario.clone()) {
        Ok(engine) => Arc::new(Mutex::new(engine)),
        Err(error) => return fail(&error.to_string()),
    };

    let shared_recorder: SharedRecorder = Arc::new(Mutex::new(None));
    if let Some(record_path) = flag_value(args, "--record") {
        match File::create(&record_path) {
            Ok(mut file) => {
                let header = Recorder::header(&scenario);
                if let Ok(line) = serde_json::to_string(&header) {
                    let _ = writeln!(file, "{line}");
                    let _ = file.flush();
                }
                if let Ok(mut guard) = shared_recorder.lock() {
                    *guard = Some((Recorder::new(), file));
                }
            }
            Err(error) => return fail(&format!("cannot create recording {record_path}: {error}")),
        }
    }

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

    // Server-to-client pump.
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    {
        let pending = Arc::clone(&pending);
        let engine = Arc::clone(&engine);
        let shared_recorder = Arc::clone(&shared_recorder);
        std::thread::spawn(move || {
            pump_server_to_client(server_stdout, &pending, &engine, &shared_recorder);
            let _ = done_tx.send(());
        });
    }

    // Client-to-server pump on this thread.
    pump_client_to_server(&server_writer, &pending, &shared_recorder);

    // Client EOF: close server stdin so the child can finish, wait for it,
    // give the response pump a bounded window to drain, then close the
    // recording with its footer.
    if let Ok(mut writer) = server_writer.lock() {
        let _ = writer.flush();
    }
    drop(server_writer);
    let _ = child.wait();
    let _ = done_rx.recv_timeout(Duration::from_secs(2));
    record(&shared_recorder, |recorder| recorder.footer());
    0
}

fn pump_client_to_server(
    server_writer: &Arc<Mutex<std::process::ChildStdin>>,
    pending: &Pending,
    shared_recorder: &SharedRecorder,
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
                call_seq += 1;
                replay_key = tool_call_key(&message, call_seq);
                if let (Some(id), Some(key)) = (message.get("id"), replay_key.clone()) {
                    if let Ok(mut map) = pending.lock() {
                        map.insert(canonical_json(id), CallInfo { key });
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
    engine: &Arc<Mutex<Engine>>,
    shared_recorder: &SharedRecorder,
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
            let call = message.get("id").and_then(|id| {
                pending
                    .lock()
                    .ok()
                    .and_then(|mut map| map.remove(&canonical_json(id)))
            });
            if let Some(call) = call {
                replay_key = Some(call.key.clone());
                let faults = engine
                    .lock()
                    .map(|mut engine| engine.faults_for(call.key.call_seq, &call.key.tool_name))
                    .unwrap_or_default();
                if !faults.is_empty() {
                    fault_nodes = faults.iter().map(|(id, _)| id.clone()).collect();
                    action = apply_faults(&mut message, &faults);
                    // Mutated responses are re-serialized; the recorder
                    // stores the exact delivered bytes, so replay stays
                    // byte-identical to what the client received.
                    let mut serialized = canonical_json(&message).into_bytes();
                    serialized.push(b'\n');
                    delivered_raw = serialized;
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
                record(shared_recorder, |recorder| {
                    recorder.entry(
                        Direction::ServerToClient,
                        replay_key,
                        fault_nodes,
                        false,
                        &delivered_raw,
                    )
                });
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
