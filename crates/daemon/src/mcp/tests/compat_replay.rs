// SPDX-License-Identifier: Apache-2.0
//! Freezes the MCP wire surface: a recorded session of `initialize`,
//! `tools/list` and one call to each of the 11 tools plays in order on one
//! server, and every normalized reply must equal the recorded one. A failure
//! here means a client could see a different reply than the v0.2.0 one.
//!
//! The session file is `fixtures/compat-v0.2.0.jsonl`. Its first line records
//! the rmcp version. Each later line is one exchange: the request as it is
//! sent, with `<Hn>` tokens where a handle goes, and the normalized reply
//! (`null` for a notification). Handles are random, so the replay learns each
//! token's live handle from the reply where it first appears.
//!
//! `LIAM_REGENERATE_FIXTURES=1` writes a fresh session under
//! `target/compat-regen/` and fails the test, so a regeneration never passes.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use regex::Regex;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use super::*;
use crate::config::{resolve_vocabulary, AdminConfig, ExtractionConfig};
use crate::metrics::recorder::Metrics;
use crate::metrics::sink::{Labels, MemorySink, MetricId, MetricsSink, Sample};
use liam_store::{ArbitrationCaps, ExtractorName, NewFact, FOREVER};
use rmcp::ServiceExt;

#[path = "../../../tests/support/regen.rs"]
mod regen;
use regen::{regen_decision, Decision, REGENERATE_VAR};

const SESSION_FILE: &str = "compat-v0.2.0.jsonl";
const RMCP_VERSION: &str = "3.9.0";
const AT: Millis = Millis(1_700_000_000_000);
const MASKED: &str = "<masked>";
const UNTAUGHT: &str = "before any reply has taught it";
const MAX_ATTEMPTS: u32 = 3;
const REPLY_WAIT: Duration = Duration::from_secs(20);

/// Metric names whose value is a time, a latency or memory use, so it varies
/// between runs. Every other metric in the reply is compared exactly.
const MASKED_METRICS: [&str; 12] = [
    "arm_latency_p50_ms",
    "arm_latency_p95_ms",
    "recall_latency_p50_ms",
    "recall_latency_p95_ms",
    "stage_embed_p50_ms",
    "stage_embed_p95_ms",
    "stage_store_search_p50_ms",
    "stage_store_search_p95_ms",
    "stage_issue_handles_p50_ms",
    "stage_issue_handles_p95_ms",
    "peak_rss_bytes",
    "consolidation_seconds",
];

/// Metric names the recorded reply holds that must match exactly.
const EXACT_METRICS: [&str; 3] = ["probe_recall_at_10", "rollback_count", "items_promoted"];

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/mcp/fixtures")
        .join(SESSION_FILE)
}

fn regen_out_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/compat-regen")
}

// ---- the session script, used only to record a fresh file ----

fn call(id: u32, tool: &str, arguments: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": "tools/call",
           "params": {"name": tool, "arguments": arguments}})
}

fn script() -> Vec<Value> {
    vec![
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "compat-replay", "version": "0"}}}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        call(
            3,
            "remember",
            json!({"kind": "fact", "label": "alice employer",
                "content": "Alice works at Acme", "subject": "alice-employer",
                "episode": {"facts": [],
                    "entities": [{"entity_type": "person", "name": "Alice"}],
                    "edges": [{"from": "entity:0", "to": "fact:0", "kind": "relates_to"}]}}),
        ),
        call(
            4,
            "remember",
            json!({"kind": "fact", "label": "acme products",
                "content": "Acme makes anvils"}),
        ),
        call(5, "recall", json!({"query": "Alice works at Acme", "k": 5})),
        call(
            6,
            "relate",
            json!({"from": "<H1>", "to": "<H3>", "type": "works_at"}),
        ),
        call(7, "clusters", json!({})),
        call(8, "timeline", json!({"entity": "<H2>"})),
        call(9, "facts", json!({"subject": "alice"})),
        call(
            10,
            "feedback",
            json!({"result_id": "<H1>", "correct": true}),
        ),
        call(11, "summaries", json!({"query": "Alice"})),
        call(12, "delete", json!({"subject": "alice-employer"})),
        call(13, "consolidate", json!({})),
        call(14, "metrics", json!({})),
    ]
}

// ---- handles ----

/// The live handles a session has met, in order of first appearance. Token
/// `<Hn>` stands for entry `n - 1`. A full node id and its handle share a
/// token, because a handle is the first `HANDLE_LEN` characters of the id.
/// Event ids are random too and get `<En>` tokens, which no request names.
#[derive(Default)]
struct Handles {
    live: Vec<String>,
    events: Vec<String>,
}

fn event_pattern() -> &'static Regex {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    PATTERN.get_or_init(|| {
        Regex::new(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b").unwrap()
    })
}

fn position_or_push(seen: &mut Vec<String>, item: &str) -> usize {
    seen.iter()
        .position(|known| known == item)
        .unwrap_or_else(|| {
            seen.push(item.to_string());
            seen.len() - 1
        })
}

fn handle_pattern() -> &'static Regex {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    PATTERN.get_or_init(|| {
        let part = format!("[0-9A-HJKMNP-TV-Z]{{{HANDLE_LEN}}}");
        Regex::new(&format!(r"\b({part})({part})?\b")).unwrap()
    })
}

fn token_pattern() -> &'static Regex {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    PATTERN.get_or_init(|| Regex::new(r"<H(\d+)>").unwrap())
}

impl Handles {
    /// Replaces each handle, node id and event id in `text` with its token,
    /// learning new ones.
    fn tokenize(&mut self, text: &str) -> String {
        let text = event_pattern().replace_all(text, |found: &regex::Captures| {
            format!("<E{}>", position_or_push(&mut self.events, &found[0]) + 1)
        });
        handle_pattern()
            .replace_all(&text, |found: &regex::Captures| {
                let handle = &found[1];
                if !found[0].bytes().any(|byte| byte.is_ascii_uppercase()) {
                    return found[0].to_string();
                }
                format!("<H{}>", position_or_push(&mut self.live, handle) + 1)
            })
            .into_owned()
    }

    /// Puts the live handle in place of each token, or names a token no reply
    /// has taught yet.
    fn substitute(&self, line: &str) -> Result<String, String> {
        let mut failure = None;
        let sent = token_pattern().replace_all(line, |found: &regex::Captures| {
            let number: usize = found[1].parse().unwrap_or(0);
            match number.checked_sub(1).and_then(|index| self.live.get(index)) {
                Some(handle) => handle.clone(),
                None => {
                    failure.get_or_insert_with(|| found[0].to_string());
                    String::new()
                }
            }
        });
        match failure {
            Some(token) => Err(format!("the request names {token} {UNTAUGHT}")),
            None => Ok(sent.into_owned()),
        }
    }
}

// ---- normalizer ----

fn metric_line_pattern() -> &'static Regex {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    PATTERN.get_or_init(|| {
        Regex::new(r"^([a-z0-9_]+)(\{[^}]*\})? = (\S+) \(samples (\d+)\)$").unwrap()
    })
}

/// Masks the value of a metrics line whose name is in `MASKED_METRICS`.
fn mask_metric_lines(text: &str) -> String {
    let lines: Vec<String> = text
        .split('\n')
        .map(|line| match metric_line_pattern().captures(line) {
            Some(found) if MASKED_METRICS.contains(&&found[1]) => format!(
                "{}{} = {MASKED} (samples {})",
                &found[1],
                found.get(2).map_or("", |labels| labels.as_str()),
                &found[4]
            ),
            _ => line.to_string(),
        })
        .collect();
    lines.join("\n")
}

fn normalize_value(value: &Value, handles: &mut Handles) -> Value {
    match value {
        Value::String(text) => Value::String(mask_metric_lines(&handles.tokenize(text))),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| normalize_value(item, handles))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| (key.clone(), normalize_value(item, handles)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Sorts the member lines inside each cluster of a `clusters` reply. The tool
/// promises clusters largest first and nothing about member order, which
/// follows random node ids, so only the order of the members is ignored.
fn sort_cluster_members(reply: &mut Value) {
    let Some(Value::String(text)) = reply.pointer_mut("/result/content/0/text") else {
        return;
    };
    let sorted: Vec<String> = text
        .split("\n\n")
        .map(|block| {
            let mut lines: Vec<&str> = block.split('\n').collect();
            lines.sort_unstable();
            lines.join("\n")
        })
        .collect();
    *text = sorted.join("\n\n");
}

/// Turns a live reply into the form the session file records: handles become
/// tokens and the server version and the masked metric values are masked.
/// Every key and every error message stays as it is.
fn normalize(reply: &Value, handles: &mut Handles) -> Value {
    let mut normalized = normalize_value(reply, handles);
    if let Some(version) = normalized.pointer_mut("/result/serverInfo/version") {
        *version = json!(MASKED);
    }
    normalized
}

// ---- comparison ----

fn first_difference(recorded: &Value, live: &Value, path: &str) -> Option<String> {
    match (recorded, live) {
        (Value::Object(left), Value::Object(right)) => {
            for (key, item) in left {
                let here = format!("{path}.{key}");
                match right.get(key) {
                    Some(other) => {
                        if let Some(found) = first_difference(item, other, &here) {
                            return Some(found);
                        }
                    }
                    None => return Some(format!("{here} is missing from the live reply")),
                }
            }
            right
                .keys()
                .find(|key| !left.contains_key(*key))
                .map(|key| format!("{path}.{key} is not in the recorded reply"))
        }
        (Value::Array(left), Value::Array(right)) => {
            for (index, (item, other)) in left.iter().zip(right).enumerate() {
                if let Some(found) = first_difference(item, other, &format!("{path}[{index}]")) {
                    return Some(found);
                }
            }
            (left.len() != right.len())
                .then(|| format!("{path} has {} items, recorded {}", right.len(), left.len()))
        }
        _ => (recorded != live).then(|| format!("{path}: recorded {recorded}, live {live}")),
    }
}

/// The method of a request, or the tool name for a `tools/call`.
fn label(request: &Value) -> String {
    let method = request["method"].as_str().unwrap_or("?");
    match request.pointer("/params/name").and_then(Value::as_str) {
        Some(tool) if method == "tools/call" => tool.to_string(),
        _ => method.to_string(),
    }
}

/// Names the tool a `result.tools[n]` path points at.
fn tool_at(path: &str, recorded: &Value) -> Option<String> {
    let rest = path.strip_prefix(".result.tools[")?;
    let index: usize = rest.split(']').next()?.parse().ok()?;
    let name = recorded.pointer(&format!("/result/tools/{index}/name"))?;
    name.as_str().map(str::to_string)
}

/// Compares each recorded reply with the live one, naming the first exchange
/// that differs (and the tool, for `tools/list`).
fn compare(exchanges: &[Exchange], live: &[Value]) -> Result<(), String> {
    let replies: Vec<&Exchange> = exchanges
        .iter()
        .filter(|exchange| exchange.reply.is_some())
        .collect();
    if replies.len() != live.len() {
        return Err(format!(
            "the session recorded {} replies, the live run gave {}",
            replies.len(),
            live.len()
        ));
    }
    for (exchange, live) in replies.iter().zip(live) {
        let recorded = exchange.reply.as_ref().expect("filtered to replies");
        if let Some(found) = first_difference(recorded, live, "") {
            let name = label(&exchange.request);
            let tool = tool_at(&found, recorded)
                .map(|tool| format!(" (tool {tool})"))
                .unwrap_or_default();
            return Err(format!("{name} reply differs{tool} at {found}"));
        }
    }
    Ok(())
}

// ---- the session file ----

struct Exchange {
    request: Value,
    reply: Option<Value>,
}

fn parse_session(text: &str) -> Result<Vec<Exchange>, String> {
    let mut lines = text.lines();
    let header: Value = serde_json::from_str(lines.next().ok_or("the session file is empty")?)
        .map_err(|error| format!("the header line is not JSON: {error}"))?;
    if header["rmcp"] != RMCP_VERSION {
        return Err(format!(
            "the session was recorded with rmcp {}, this build uses {RMCP_VERSION}",
            header["rmcp"]
        ));
    }
    lines
        .map(|line| {
            let mut parsed: Value = serde_json::from_str(line)
                .map_err(|error| format!("a session line is not JSON: {error}"))?;
            let reply = parsed["reply"].take();
            Ok(Exchange {
                request: parsed["request"].take(),
                reply: (!reply.is_null()).then_some(reply),
            })
        })
        .collect()
}

fn render_session(exchanges: &[Exchange]) -> String {
    let mut text = format!("{}\n", json!({"rmcp": RMCP_VERSION}));
    for exchange in exchanges {
        let reply = exchange.reply.clone().unwrap_or(Value::Null);
        text.push_str(&format!(
            "{}\n",
            json!({"request": exchange.request, "reply": reply})
        ));
    }
    text
}

// ---- the live server ----

/// A fresh server for one session: a `FixedClock` store holding one asserted
/// fact (no tool writes to the facts table), feedback on, the `ops` producer
/// as the admin, and a metrics sink with fixed readings.
async fn session_server() -> MemoryServer {
    let clock = Arc::new(FixedClock::new(AT));
    let sink = Arc::new(MemorySink::new(clock.clone()));
    let readings = [
        (MetricId::ProbeRecallAt10, 0.5),
        (MetricId::RecallLatencyP50Ms, 12.5),
        (MetricId::RecallLatencyP95Ms, 40.0),
        (MetricId::PeakRssBytes, 104_857_600.0),
        (MetricId::ConsolidationSeconds, 3.0),
        (MetricId::RollbackCount, 2.0),
        (MetricId::ItemsPromoted, 7.0),
    ];
    for (metric, value) in readings {
        sink.record(Sample {
            metric,
            value,
            labels: Labels::None,
            at: AT,
        });
    }
    let metrics = Arc::new(Metrics::new(sink, clock.clone(), 2));
    let server = server_with_clock(clock).await;
    let fact = NewFact {
        subject: "alice".into(),
        predicate: "works_at".into(),
        object: "Acme".into(),
        scope: None,
        valid_from: AT,
        valid_until: FOREVER,
        evidence_at: AT,
        confidence: 0.8,
        trust_score: 0.9,
        extractor: ExtractorName::Llm,
        extractor_version: "2".into(),
        source_event_ids: vec!["compat-seed".into()],
    };
    let spec = resolve_vocabulary(&ExtractionConfig::default()).spec(&fact.predicate);
    server
        .store()
        .await
        .expect("the store is open")
        .assert_fact(fact, &spec, "compat-replay", ArbitrationCaps::default())
        .await
        .expect("the seed fact is accepted");
    let server = server
        .with_feedback(100, 100)
        .with_admin(AdminConfig {
            producers: vec!["ops".to_string()],
        })
        .with_metrics(metrics);
    server.set_producer("ops");
    server
}

/// Plays `requests` on a fresh server and returns the normalized replies. A
/// handle is 13 characters of a ULID, so two nodes written in one millisecond
/// share a handle about once in 32,768 pairs (ADR-0001 Amendment 3). The
/// session then never teaches a later token, and only that failure replays
/// the session on a new server, which draws new ids.
async fn play(requests: &[Value]) -> Result<Vec<Value>, String> {
    let mut attempt = 1;
    loop {
        match play_once(requests).await {
            Err(error) if error.contains(UNTAUGHT) && attempt < MAX_ATTEMPTS => {
                eprintln!("attempt {attempt} hit a handle collision, replaying: {error}");
                attempt += 1;
            }
            outcome => return outcome,
        }
    }
}

/// Plays `requests` in order on one fresh server over raw newline-delimited
/// JSON-RPC and returns the normalized replies, one per request with an id.
async fn play_once(requests: &[Value]) -> Result<Vec<Value>, String> {
    let server = session_server().await;
    let (server_io, client_io) = tokio::io::duplex(256 * 1024);
    let _running = tokio::spawn(async move {
        if let Ok(running) = server.serve(server_io).await {
            let _ = running.waiting().await;
        }
    });
    let (read, mut write) = tokio::io::split(client_io);
    let mut replies = BufReader::new(read).lines();
    let mut handles = Handles::default();
    let mut normalized = Vec::new();
    for request in requests {
        let line = handles
            .substitute(&request.to_string())
            .map_err(|error| format!("{error}; replies so far: {normalized:?}"))?;
        write
            .write_all(format!("{line}\n").as_bytes())
            .await
            .map_err(|error| format!("could not send a request: {error}"))?;
        let Some(id) = request.get("id") else {
            continue;
        };
        let reply = loop {
            let line = tokio::time::timeout(REPLY_WAIT, replies.next_line())
                .await
                .map_err(|_| format!("no reply to {}", label(request)))?
                .map_err(|error| format!("could not read a reply: {error}"))?
                .ok_or("the server closed the session")?;
            let parsed: Value = serde_json::from_str(&line)
                .map_err(|error| format!("a reply is not JSON: {error}"))?;
            if parsed.get("id") == Some(id) {
                break parsed;
            }
        };
        let mut reply = normalize(&reply, &mut handles);
        if label(request) == "clusters" {
            sort_cluster_members(&mut reply);
        }
        normalized.push(reply);
    }
    Ok(normalized)
}

fn requests_of(exchanges: &[Exchange]) -> Vec<Value> {
    exchanges
        .iter()
        .map(|exchange| exchange.request.clone())
        .collect()
}

async fn check_session(committed: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(committed)
        .map_err(|error| format!("cannot read {}: {error}", committed.display()))?;
    let exchanges = parse_session(&text)?;
    let live = play(&requests_of(&exchanges)).await?;
    compare(&exchanges, &live)
}

async fn record_session(out_dir: &Path) -> Result<PathBuf, String> {
    let requests = script();
    let mut replies = play(&requests).await?.into_iter();
    let exchanges: Vec<Exchange> = requests
        .into_iter()
        .map(|request| Exchange {
            reply: request.get("id").and_then(|_| replies.next()),
            request,
        })
        .collect();
    std::fs::create_dir_all(out_dir).map_err(|error| error.to_string())?;
    let target = out_dir.join(SESSION_FILE);
    std::fs::write(&target, render_session(&exchanges)).map_err(|error| error.to_string())?;
    Ok(target)
}

async fn entry(decision: Decision, committed: &Path, regen_out: &Path) -> Result<(), String> {
    match decision {
        Decision::Check => check_session(committed).await,
        Decision::Regenerate => {
            let written = record_session(regen_out).await?;
            Err(format!(
                "wrote a fresh session to {}; review it, then run: cp {} {}",
                written.display(),
                written.display(),
                committed.display()
            ))
        }
        Decision::Refuse => Err(format!("{REGENERATE_VAR} is refused when CI is set")),
    }
}

fn recorded_exchanges() -> Vec<Exchange> {
    let text = std::fs::read_to_string(fixture_path()).expect("the session file exists");
    parse_session(&text).expect("the session file parses")
}

// ---- tests ----

#[tokio::test]
async fn the_recorded_session_replays_to_the_recorded_replies() {
    // Arrange
    let regen = std::env::var(REGENERATE_VAR).ok();
    let ci = std::env::var("CI").ok();
    let decision = regen_decision(regen.as_deref(), ci.as_deref());

    // Act
    let result = entry(decision, &fixture_path(), &regen_out_dir()).await;

    // Assert
    assert_eq!(result, Ok(()));
}

#[tokio::test]
async fn the_session_covers_tools_list_and_all_eleven_tools() {
    // Arrange
    let exchanges = recorded_exchanges();

    // Act
    let labels: Vec<String> = exchanges
        .iter()
        .map(|exchange| label(&exchange.request))
        .collect();

    // Assert
    let expected = [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "remember",
        "recall",
        "relate",
        "clusters",
        "timeline",
        "facts",
        "feedback",
        "summaries",
        "delete",
        "consolidate",
        "metrics",
    ];
    for name in expected {
        assert!(labels.iter().any(|seen| seen == name), "{name} is missing");
    }
    let listed = exchanges[2].reply.as_ref().unwrap()["result"]["tools"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(listed, 11);
}

#[tokio::test]
async fn the_session_played_twice_gives_equal_transcripts() {
    // Arrange
    let requests = requests_of(&recorded_exchanges());

    // Act
    let first = play(&requests).await.unwrap();
    let second = play(&requests).await.unwrap();

    // Assert
    assert_eq!(first.len(), second.len());
    for (one, other) in first.iter().zip(&second) {
        assert_eq!(first_difference(one, other, ""), None);
    }
}

#[tokio::test]
async fn a_renamed_argument_in_tools_list_fails_and_names_the_tool() {
    // Arrange
    let mut exchanges = recorded_exchanges();
    let live = play(&requests_of(&exchanges)).await.unwrap();
    let tools = exchanges[2].reply.as_mut().unwrap()["result"]["tools"]
        .as_array_mut()
        .unwrap();
    let recall = tools
        .iter_mut()
        .find(|tool| tool["name"] == "recall")
        .unwrap();
    let properties = recall["inputSchema"]["properties"].as_object_mut().unwrap();
    let query = properties.remove("query").unwrap();
    properties.insert("question".to_string(), query);

    // Act
    let result = compare(&exchanges, &live);

    // Assert
    let message = result.expect_err("a renamed argument must fail");
    assert!(message.contains("tool recall"), "{message}");
}

#[test]
fn a_different_handle_in_a_later_reply_changes_the_tokens() {
    // Arrange
    let reply = |text: &str| json!({"result": {"content": [{"type": "text", "text": text}]}});
    let first = reply("remembered 01HZXAAAAAAAA");
    let later_same = reply("seen 01HZXAAAAAAAA");
    let later_other = reply("seen 01HZXBBBBBBBB");
    let mut recorded = Handles::default();
    normalize(&first, &mut recorded);
    let mut live = Handles::default();
    normalize(&first, &mut live);

    // Act
    let same = normalize(&later_same, &mut recorded);
    let other = normalize(&later_other, &mut live);
    let result = first_difference(&same, &other, "");

    // Assert
    assert_eq!(same["result"]["content"][0]["text"], "seen <H1>");
    assert_eq!(other["result"]["content"][0]["text"], "seen <H2>");
    assert!(result.is_some(), "the wrong cross-reference must differ");
}

#[test]
fn an_error_reply_keeps_its_message_and_keys() {
    // Arrange
    let error = json!({"jsonrpc": "2.0", "id": 4, "error": {
        "code": -32602, "message": "metrics failed: unknown metric \"speed\"",
        "data": {"detail": "recall_latency_p50_ms = 3 (samples 1)"}}});
    let mut handles = Handles::default();

    // Act
    let normalized = normalize(&error, &mut handles);

    // Assert
    assert_eq!(normalized["error"]["message"], error["error"]["message"]);
    assert_eq!(normalized["error"]["code"], error["error"]["code"]);
    assert_eq!(
        normalized["error"]["data"]["detail"], "recall_latency_p50_ms = <masked> (samples 1)",
        "only a metrics line is ever masked"
    );
    assert!(handles.live.is_empty());
}

#[test]
fn a_request_naming_a_learned_token_is_sent_with_the_live_handle() {
    // Arrange
    let mut handles = Handles::default();
    let reply =
        json!({"result": {"content": [{"type": "text", "text": "remembered 01HZXAAAAAAAA"}]}});
    normalize(&reply, &mut handles);
    let request = call(
        6,
        "relate",
        json!({"from": "<H1>", "to": "<H1>", "type": "t"}),
    );

    // Act
    let sent = handles.substitute(&request.to_string()).unwrap();

    // Assert
    let sent: Value = serde_json::from_str(&sent).unwrap();
    assert_eq!(sent["params"]["arguments"]["from"], "01HZXAAAAAAAA");
    assert_eq!(sent["params"]["arguments"]["to"], "01HZXAAAAAAAA");
}

#[test]
fn a_request_naming_an_unlearned_token_fails_and_names_it() {
    // Arrange
    let mut handles = Handles::default();
    handles.live.push("01HZXAAAAAAAA".to_string());
    let request = call(
        6,
        "relate",
        json!({"from": "<H1>", "to": "<H2>", "type": "t"}),
    );

    // Act
    let result = handles.substitute(&request.to_string());

    // Assert
    let message = result.expect_err("<H2> was never learned");
    assert!(message.contains("<H2>"), "{message}");
}

#[test]
fn the_metrics_reply_masks_only_the_listed_keys() {
    // Arrange
    let exchanges = recorded_exchanges();
    let metrics = exchanges
        .iter()
        .find(|exchange| label(&exchange.request) == "metrics")
        .expect("the session calls metrics");
    let reply = metrics.reply.as_ref().unwrap();
    let text = reply["result"]["content"][0]["text"].as_str().unwrap();
    let keys: Vec<&str> = text
        .lines()
        .filter_map(|line| metric_line_pattern().captures(line))
        .map(|found| found.get(1).unwrap().as_str())
        .collect();

    // Act
    let unclassified: Vec<&&str> = keys
        .iter()
        .filter(|key| !MASKED_METRICS.contains(key) && !EXACT_METRICS.contains(key))
        .collect();

    // Assert
    assert!(unclassified.is_empty(), "classify {unclassified:?}");
    for key in MASKED_METRICS.iter().chain(&EXACT_METRICS) {
        assert!(keys.contains(key), "{key} is not in the recorded reply");
    }
    for found in text
        .lines()
        .filter_map(|line| metric_line_pattern().captures(line))
    {
        let masked = MASKED_METRICS.contains(&&found[1]);
        assert_eq!(&found[3] == MASKED, masked, "{}", &found[0]);
    }
}

#[test]
fn a_changed_value_of_an_unmasked_metric_fails_and_a_masked_one_passes() {
    // Arrange
    let reply = |latency: &str, promoted: &str| {
        json!({"result": {"content": [{"type": "text", "text": format!(
            "recall_latency_p50_ms = {latency} (samples 2)\nitems_promoted = {promoted} (samples 2)\nalerts: none"
        )}]}})
    };
    let mut handles = Handles::default();
    let recorded = normalize(&reply("12.5", "7"), &mut handles);

    // Act
    let masked_changed = normalize(&reply("99.9", "7"), &mut handles);
    let exact_changed = normalize(&reply("12.5", "8"), &mut handles);

    // Assert
    assert_eq!(first_difference(&recorded, &masked_changed, ""), None);
    let found = first_difference(&recorded, &exact_changed, "").expect("a count changed");
    assert!(found.contains("items_promoted"), "{found}");
}

#[tokio::test]
async fn a_regeneration_writes_under_target_compat_regen_and_fails() {
    // Arrange
    let out = regen_out_dir().join(format!("regen-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);

    // Act
    let result = entry(Decision::Regenerate, &fixture_path(), &out).await;

    // Assert
    let message = result.expect_err("a regeneration never passes");
    assert!(message.contains("target/compat-regen"), "{message}");
    assert!(out.join(SESSION_FILE).is_file());
    assert!(regen_out_dir().ends_with("target/compat-regen"));
    let _ = std::fs::remove_dir_all(&out);
}

#[tokio::test]
async fn a_refused_regeneration_fails_without_writing() {
    // Arrange
    let out = regen_out_dir().join(format!("refuse-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);

    // Act
    let result = entry(Decision::Refuse, &fixture_path(), &out).await;

    // Assert
    assert!(result.is_err());
    assert!(!out.exists());
}
