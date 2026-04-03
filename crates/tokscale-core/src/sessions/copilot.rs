//! GitHub Copilot session parser
//!
//! Parses OTEL JSONL events exported by the VS Code GitHub Copilot extension.
//!
//! Expected file location:
//!   Windows: %LOCALAPPDATA%\github-copilot\events.jsonl
//!   Linux/macOS: ~/.local/share/github-copilot/events.jsonl
//!
//! To make VS Code write this file, configure Copilot Chat OTEL file export in
//! `settings.json`:
//!
//!   {
//!     "github.copilot.chat.otel.enabled": true,
//!     "github.copilot.chat.otel.exporterType": "file",
//!     "github.copilot.chat.otel.outfile": "C:\\Users\\<user>\\AppData\\Local\\github-copilot\\events.jsonl"
//!   }
//!
//! On Linux/macOS, point `github.copilot.chat.otel.outfile` at
//! `~/.local/share/github-copilot/events.jsonl`.
//!
//! The JSONL file contains multiple event types. We extract:
//! - `gen_ai.client.inference.operation.details` — per-request model + token usage
//! - `copilot_chat.agent.turn` — per-turn aggregate tokens, used to estimate cache reads
//!
//! Cache estimation heuristic: inference events are the canonical request rows.
//! We estimate cache growth directly from same-model inference progression within
//! a resource session, then optionally apply `copilot_chat.agent.turn` hints when
//! a turn can be matched to the dominant exact inference in that turn window.
//! Trace-aware exact matches are preferred, and if input *decreases*
//! (compaction / new session), we treat that request as fresh.

use super::UnifiedMessage;
use crate::{provider_identity, TokenBreakdown};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Deserialize)]
struct OtelEvent {
    #[serde(rename = "hrTime")]
    hr_time: Option<(i64, i64)>,
    #[serde(rename = "spanContext")]
    span_context: Option<OtelSpanContext>,
    resource: Option<OtelResource>,
    attributes: Option<OtelAttributes>,
}

#[derive(Debug, Deserialize)]
struct OtelSpanContext {
    #[serde(rename = "traceId")]
    trace_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OtelResource {
    #[serde(rename = "_rawAttributes")]
    raw_attributes: Option<Vec<(String, serde_json::Value)>>,
}

#[derive(Debug, Deserialize)]
struct OtelAttributes {
    #[serde(rename = "event.name")]
    event_name: Option<String>,
    #[serde(rename = "gen_ai.response.model")]
    response_model: Option<String>,
    #[serde(rename = "gen_ai.request.model")]
    request_model: Option<String>,
    #[serde(rename = "gen_ai.response.id")]
    response_id: Option<String>,
    #[serde(rename = "gen_ai.usage.input_tokens")]
    input_tokens: Option<i64>,
    #[serde(rename = "gen_ai.usage.output_tokens")]
    output_tokens: Option<i64>,
    #[serde(rename = "turn.index")]
    turn_index: Option<i64>,
}

fn extract_resource_session_id(resource: &OtelResource) -> Option<String> {
    resource
        .raw_attributes
        .as_ref()?
        .iter()
        .find_map(|(key, val)| {
            if key == "session.id" {
                val.as_str().map(|s| s.to_string())
            } else {
                None
            }
        })
}

fn hrtime_to_timestamp_ms(hr_time: (i64, i64)) -> i64 {
    hr_time.0 * 1000 + hr_time.1 / 1_000_000
}

// ── Intermediate collection types ──────────────────────────────────────────

struct CollectedInference {
    model: String,
    provider: &'static str,
    session_id: String,
    trace_id: Option<String>,
    response_id: Option<String>,
    input_tokens: i64,
    output_tokens: i64,
    timestamp_ms: i64,
}

struct CollectedTurn {
    session_id: String,
    trace_id: Option<String>,
    turn_index: i64,
    input_tokens: i64,
    output_tokens: i64,
    timestamp_ms: i64,
}

// ── Public entry point ─────────────────────────────────────────────────────

/// Parse a Copilot OTEL JSONL file
pub fn parse_copilot_otel_file(path: &Path) -> Vec<UnifiedMessage> {
    let (inferences, turns) = collect_events(path);

    if inferences.is_empty() {
        return Vec::new();
    }

    build_messages_with_cache_estimation(inferences, turns)
}

// ── Pass 1: collect raw events ─────────────────────────────────────────────

fn collect_events(path: &Path) -> (Vec<CollectedInference>, Vec<CollectedTurn>) {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return (Vec::new(), Vec::new()),
    };

    let reader = BufReader::new(file);
    let mut inferences = Vec::with_capacity(256);
    let mut turns = Vec::with_capacity(256);
    let mut seen_response_ids: HashSet<String> = HashSet::new();
    let mut buffer = Vec::with_capacity(4096);

    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };

        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "{}" {
            continue;
        }

        // Quick filter: only keep inference and turn events
        if !trimmed.contains("gen_ai.client.inference") && !trimmed.contains("agent.turn\"") {
            continue;
        }

        buffer.clear();
        buffer.extend_from_slice(trimmed.as_bytes());
        let event: OtelEvent = match simd_json::from_slice(&mut buffer) {
            Ok(e) => e,
            Err(_) => continue,
        };

        let attrs = match &event.attributes {
            Some(a) => a,
            None => continue,
        };

        let timestamp_ms = event.hr_time.map(hrtime_to_timestamp_ms).unwrap_or(0);
        if timestamp_ms == 0 {
            continue;
        }

        let trace_id = event
            .span_context
            .as_ref()
            .and_then(|span_context| span_context.trace_id.clone());

        let session_id = event
            .resource
            .as_ref()
            .and_then(extract_resource_session_id)
            .unwrap_or_else(|| "unknown".to_string());

        match attrs.event_name.as_deref() {
            Some("gen_ai.client.inference.operation.details") => {
                let input = attrs.input_tokens.unwrap_or(0).max(0);
                let output = attrs.output_tokens.unwrap_or(0).max(0);
                if input == 0 && output == 0 {
                    continue;
                }

                let model = match attrs
                    .response_model
                    .as_deref()
                    .or(attrs.request_model.as_deref())
                {
                    Some(m) if !m.is_empty() => m.to_string(),
                    _ => continue,
                };

                let response_id = attrs.response_id.clone();
                if let Some(ref id) = response_id {
                    if !seen_response_ids.insert(id.clone()) {
                        continue;
                    }
                }

                let provider =
                    provider_identity::inferred_provider_from_model(&model).unwrap_or("copilot");

                inferences.push(CollectedInference {
                    model,
                    provider,
                    session_id,
                    trace_id,
                    response_id,
                    input_tokens: input,
                    output_tokens: output,
                    timestamp_ms,
                });
            }
            Some("copilot_chat.agent.turn") => {
                let turn_index = attrs.turn_index.unwrap_or(-1);
                if turn_index < 0 {
                    continue;
                }
                let input = attrs.input_tokens.unwrap_or(0).max(0);
                let output = attrs.output_tokens.unwrap_or(0).max(0);

                turns.push(CollectedTurn {
                    session_id,
                    trace_id,
                    turn_index,
                    input_tokens: input,
                    output_tokens: output,
                    timestamp_ms,
                });
            }
            _ => {}
        }
    }

    (inferences, turns)
}

// ── Pass 2: estimate cache reads & build messages ──────────────────────────

fn build_messages_with_cache_estimation(
    inferences: Vec<CollectedInference>,
    mut turns: Vec<CollectedTurn>,
) -> Vec<UnifiedMessage> {
    let mut cache_adjustments = estimate_same_model_stream_cache_adjustments(&inferences);

    if !turns.is_empty() {
        apply_turn_cache_hints(&inferences, &mut turns, &mut cache_adjustments);
    }

    inferences
        .into_iter()
        .enumerate()
        .map(|(i, inf)| {
            let cache_read = cache_adjustments[i].min(inf.input_tokens);
            inference_to_message(inf, cache_read)
        })
        .collect()
}

fn apply_turn_cache_hints(
    inferences: &[CollectedInference],
    turns: &mut [CollectedTurn],
    cache_adjustments: &mut [i64],
) {
    // Sort turns by (session_id, timestamp) to get chronological order.
    turns.sort_unstable_by(|a, b| {
        a.session_id
            .cmp(&b.session_id)
            .then(a.timestamp_ms.cmp(&b.timestamp_ms))
    });

    let mut prev_input: i64 = 0;
    let mut prev_turn_index: i64 = -1;
    let mut prev_session: &str = "";
    let mut prev_ts: i64 = 0;

    for turn in turns.iter() {
        // New resource session or turn index reset → new chat session.
        if turn.session_id != prev_session || turn.turn_index <= prev_turn_index {
            prev_input = 0;
            prev_turn_index = -1;
            prev_ts = 0;
        }

        let cache_read = if prev_turn_index < 0 {
            0 // first turn in this chat session
        } else if turn.input_tokens >= prev_input {
            prev_input
        } else {
            0 // compaction — can't estimate
        };

        if let Some(target_idx) = find_turn_hint_target(inferences, turn, prev_ts) {
            cache_adjustments[target_idx] = cache_adjustments[target_idx]
                .max(cache_read.min(inferences[target_idx].input_tokens));
        }

        prev_input = turn.input_tokens;
        prev_turn_index = turn.turn_index;
        prev_session = &turn.session_id;
        prev_ts = turn.timestamp_ms;
    }
}

fn estimate_same_model_stream_cache_adjustments(inferences: &[CollectedInference]) -> Vec<i64> {
    let mut sorted_indices: Vec<usize> = (0..inferences.len()).collect();
    sorted_indices.sort_unstable_by(|&left, &right| {
        inferences[left]
            .session_id
            .cmp(&inferences[right].session_id)
            .then(inferences[left].model.cmp(&inferences[right].model))
            .then(inferences[left].timestamp_ms.cmp(&inferences[right].timestamp_ms))
    });

    let mut previous_input_by_stream: HashMap<(&str, &str), i64> = HashMap::new();
    let mut cache_adjustments = vec![0; inferences.len()];

    for idx in sorted_indices {
        let inf = &inferences[idx];
        let stream_key = (inf.session_id.as_str(), inf.model.as_str());
        let previous_input = previous_input_by_stream.get(&stream_key).copied().unwrap_or(0);

        let cache_read = if inf.input_tokens >= previous_input {
            previous_input
        } else {
            0
        };

        cache_adjustments[idx] = cache_read.min(inf.input_tokens);
        previous_input_by_stream.insert(stream_key, inf.input_tokens);
    }

    cache_adjustments
}

fn find_turn_hint_target(
    inferences: &[CollectedInference],
    turn: &CollectedTurn,
    window_start_ts: i64,
) -> Option<usize> {
    let candidate_indices: Vec<usize> = inferences
        .iter()
        .enumerate()
        .filter_map(|(idx, inf)| {
            (inf.session_id == turn.session_id
                && inf.timestamp_ms > window_start_ts
                && inf.timestamp_ms <= turn.timestamp_ms)
                .then_some(idx)
        })
        .collect();

    if candidate_indices.is_empty() {
        return None;
    }

    let exact_trace_match = turn.trace_id.as_deref().and_then(|trace_id| {
        candidate_indices
            .iter()
            .copied()
            .filter(|&idx| {
                let inf = &inferences[idx];
                inf.trace_id.as_deref() == Some(trace_id)
                    && inf.input_tokens == turn.input_tokens
                    && inf.output_tokens == turn.output_tokens
            })
            .max_by_key(|&idx| inferences[idx].timestamp_ms)
    });

    let exact_match = exact_trace_match.or_else(|| {
        candidate_indices
            .iter()
            .copied()
            .filter(|&idx| {
                let inf = &inferences[idx];
                inf.input_tokens == turn.input_tokens && inf.output_tokens == turn.output_tokens
            })
            .max_by_key(|&idx| inferences[idx].timestamp_ms)
    });

    exact_match.filter(|&candidate_idx| {
        candidate_indices
            .iter()
            .copied()
            .all(|other_idx| inferences[other_idx].input_tokens <= inferences[candidate_idx].input_tokens)
    })
}

fn inference_to_message(inf: CollectedInference, cache_read: i64) -> UnifiedMessage {
    // `TokenBreakdown.input` stores non-cached input tokens. Cache reads are
    // tracked separately so totals and pricing can charge each bucket once.
    let non_cached_input = (inf.input_tokens - cache_read).max(0);

    UnifiedMessage::new_with_dedup(
        "copilot",
        inf.model,
        inf.provider,
        format!("copilot-{}", inf.session_id),
        inf.timestamp_ms,
        TokenBreakdown {
            input: non_cached_input,
            output: inf.output_tokens,
            cache_read,
            cache_write: 0,
            reasoning: 0,
        },
        0.0,
        inf.response_id,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_inference_line(
        hr_secs: i64,
        hr_nanos: i64,
        session_id: &str,
        request_model: &str,
        response_model: &str,
        response_id: &str,
        input: i64,
        output: i64,
    ) -> String {
        format!(
            r#"{{"hrTime":[{hr_secs},{hr_nanos}],"resource":{{"_rawAttributes":[["session.id","{session_id}"]]}},"attributes":{{"event.name":"gen_ai.client.inference.operation.details","gen_ai.request.model":"{request_model}","gen_ai.response.model":"{response_model}","gen_ai.response.id":"{response_id}","gen_ai.usage.input_tokens":{input},"gen_ai.usage.output_tokens":{output}}}}}"#
        )
    }

    fn make_inference_line_with_trace(
        hr_secs: i64,
        hr_nanos: i64,
        session_id: &str,
        trace_id: &str,
        request_model: &str,
        response_model: &str,
        response_id: &str,
        input: i64,
        output: i64,
    ) -> String {
        format!(
            r#"{{"hrTime":[{hr_secs},{hr_nanos}],"spanContext":{{"traceId":"{trace_id}","spanId":"span-{trace_id}","traceFlags":1}},"resource":{{"_rawAttributes":[["session.id","{session_id}"]]}},"attributes":{{"event.name":"gen_ai.client.inference.operation.details","gen_ai.request.model":"{request_model}","gen_ai.response.model":"{response_model}","gen_ai.response.id":"{response_id}","gen_ai.usage.input_tokens":{input},"gen_ai.usage.output_tokens":{output}}}}}"#
        )
    }

    fn make_turn_line(
        hr_secs: i64,
        hr_nanos: i64,
        session_id: &str,
        turn_index: i64,
        input: i64,
        output: i64,
    ) -> String {
        format!(
            r#"{{"hrTime":[{hr_secs},{hr_nanos}],"resource":{{"_rawAttributes":[["session.id","{session_id}"]]}},"attributes":{{"event.name":"copilot_chat.agent.turn","turn.index":{turn_index},"gen_ai.usage.input_tokens":{input},"gen_ai.usage.output_tokens":{output},"tool_call_count":0}}}}"#
        )
    }

    fn make_turn_line_with_trace(
        hr_secs: i64,
        hr_nanos: i64,
        session_id: &str,
        trace_id: &str,
        turn_index: i64,
        input: i64,
        output: i64,
    ) -> String {
        format!(
            r#"{{"hrTime":[{hr_secs},{hr_nanos}],"spanContext":{{"traceId":"{trace_id}","spanId":"span-{trace_id}","traceFlags":1}},"resource":{{"_rawAttributes":[["session.id","{session_id}"]]}},"attributes":{{"event.name":"copilot_chat.agent.turn","turn.index":{turn_index},"gen_ai.usage.input_tokens":{input},"gen_ai.usage.output_tokens":{output},"tool_call_count":0}}}}"#
        )
    }

    #[test]
    fn test_parse_inference_event() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "{}",
            make_inference_line(1775051910, 806000000, "sess-1", "gpt-4o-mini-2024-07-18", "gpt-4o-mini-2024-07-18", "resp-001", 253, 74)
        )
        .unwrap();
        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 1);

        let msg = &messages[0];
        assert_eq!(msg.client, "copilot");
        assert_eq!(msg.model_id, "gpt-4o-mini-2024-07-18");
        assert_eq!(msg.provider_id, "openai");
        assert_eq!(msg.tokens.input, 253);
        assert_eq!(msg.tokens.output, 74);
        assert_eq!(msg.tokens.cache_read, 0);
        assert_eq!(msg.timestamp, 1775051910806);
        assert!(msg.session_id.contains("sess-1"));
        assert_eq!(msg.dedup_key, Some("resp-001".to_string()));
    }

    #[test]
    fn test_skips_non_inference_events() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, r#"{{"hrTime":[1775051909,7000000],"attributes":{{"event.name":"copilot_chat.session.start","session.id":"abc"}}}}"#).unwrap();
        writeln!(file, r#"{{"hrTime":[1775051909,237000000],"attributes":{{"event.name":"copilot_chat.tool.call","gen_ai.tool.name":"manage_todo_list"}}}}"#).unwrap();
        writeln!(file, "{{}}").unwrap();
        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 0);
    }

    #[test]
    fn test_dedup_by_response_id() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let line = make_inference_line(1775051910, 806000000, "s1", "gpt-4o-mini", "gpt-4o-mini", "dup-id", 100, 50);
        writeln!(file, "{}", line).unwrap();
        writeln!(file, "{}", line).unwrap();
        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn test_hrtime_to_timestamp_ms() {
        assert_eq!(hrtime_to_timestamp_ms((1775051910, 806000000)), 1775051910806);
        assert_eq!(hrtime_to_timestamp_ms((1000, 0)), 1000000);
        assert_eq!(hrtime_to_timestamp_ms((0, 500000000)), 500);
    }

    #[test]
    fn test_cache_estimation_growing_context() {
        // Simulate a chat session with 3 turns where context grows each turn.
        // Turn 0: 10k input (all new)
        // Turn 1: 15k input (10k cached, 5k new)
        // Turn 2: 20k input (15k cached, 5k new)
        let mut file = tempfile::NamedTempFile::new().unwrap();

        // Turn 0: small helper + main inference, then turn event
        writeln!(file, "{}", make_inference_line(100, 100000000, "s1", "gpt-4o-mini", "gpt-4o-mini", "r0a", 200, 10)).unwrap();
        writeln!(file, "{}", make_inference_line(100, 500000000, "s1", "claude-opus-4.6", "claude-opus-4-6", "r0b", 10000, 500)).unwrap();
        writeln!(file, "{}", make_turn_line(101, 0, "s1", 0, 10000, 500)).unwrap();

        // Turn 1: main inference then turn event
        writeln!(file, "{}", make_inference_line(102, 100000000, "s1", "claude-opus-4.6", "claude-opus-4-6", "r1a", 15000, 800)).unwrap();
        writeln!(file, "{}", make_turn_line(103, 0, "s1", 1, 15000, 800)).unwrap();

        // Turn 2: main inference then turn event
        writeln!(file, "{}", make_inference_line(104, 100000000, "s1", "claude-opus-4.6", "claude-opus-4-6", "r2a", 20000, 600)).unwrap();
        writeln!(file, "{}", make_turn_line(105, 0, "s1", 2, 20000, 600)).unwrap();

        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 4); // 4 inference events

        // Turn 0 helper call (gpt-4o-mini, 200 input) — not primary, no cache
        assert_eq!(messages[0].tokens.input, 200);
        assert_eq!(messages[0].tokens.cache_read, 0);

        // Turn 0 primary (claude, 10k input) — first turn, no cache
        assert_eq!(messages[1].tokens.input, 10000);
        assert_eq!(messages[1].tokens.cache_read, 0);

        // Turn 1 primary (claude, 15k input) — prev was 10k, so 10k cached
        assert_eq!(messages[2].tokens.cache_read, 10000);
        assert_eq!(messages[2].tokens.input, 5000); // 15000 - 10000

        // Turn 2 primary (claude, 20k input) — prev was 15k, so 15k cached
        assert_eq!(messages[3].tokens.cache_read, 15000);
        assert_eq!(messages[3].tokens.input, 5000); // 20000 - 15000
    }

    #[test]
    fn test_cache_estimation_compaction_resets() {
        // If input decreases, we can't infer cache — treat all as new.
        let mut file = tempfile::NamedTempFile::new().unwrap();

        writeln!(file, "{}", make_inference_line(100, 500000000, "s1", "claude-opus-4.6", "claude-opus-4-6", "r0", 50000, 500)).unwrap();
        writeln!(file, "{}", make_turn_line(101, 0, "s1", 0, 50000, 500)).unwrap();

        // Context shrinks (compaction or new chat)
        writeln!(file, "{}", make_inference_line(102, 500000000, "s1", "claude-opus-4.6", "claude-opus-4-6", "r1", 10000, 200)).unwrap();
        writeln!(file, "{}", make_turn_line(103, 0, "s1", 1, 10000, 200)).unwrap();

        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 2);

        assert_eq!(messages[0].tokens.cache_read, 0);
        assert_eq!(messages[0].tokens.input, 50000);

        // Compaction: no cache estimation
        assert_eq!(messages[1].tokens.cache_read, 0);
        assert_eq!(messages[1].tokens.input, 10000);
    }

    #[test]
    fn test_cache_estimation_new_chat_session_resets() {
        // Turn index goes back to 0 → new chat session, reset cache.
        let mut file = tempfile::NamedTempFile::new().unwrap();

        // Chat 1
        writeln!(file, "{}", make_inference_line(100, 500000000, "s1", "claude-opus-4.6", "claude-opus-4-6", "r0", 30000, 500)).unwrap();
        writeln!(file, "{}", make_turn_line(101, 0, "s1", 0, 30000, 500)).unwrap();
        writeln!(file, "{}", make_inference_line(102, 500000000, "s1", "claude-opus-4.6", "claude-opus-4-6", "r1", 35000, 800)).unwrap();
        writeln!(file, "{}", make_turn_line(103, 0, "s1", 1, 35000, 800)).unwrap();

        // Chat 2: turn index resets to 0
        writeln!(file, "{}", make_inference_line(200, 500000000, "s1", "claude-opus-4.6", "claude-opus-4-6", "r2", 8000, 200)).unwrap();
        writeln!(file, "{}", make_turn_line(201, 0, "s1", 0, 8000, 200)).unwrap();

        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 3);

        // Chat 1, turn 0: no cache (first turn)
        assert_eq!(messages[0].tokens.cache_read, 0);
        assert_eq!(messages[0].tokens.input, 30000);

        // Chat 1, turn 1: 30k cached
        assert_eq!(messages[1].tokens.cache_read, 30000);
        assert_eq!(messages[1].tokens.input, 5000);

        // Chat 2, turn 0: reset — no cache despite prev chat had 35k
        assert_eq!(messages[2].tokens.cache_read, 0);
        assert_eq!(messages[2].tokens.input, 8000);
    }

    #[test]
    fn test_inference_to_message_splits_raw_input_into_new_and_cached() {
        let inf = CollectedInference {
            model: "gpt-5.4".to_string(),
            provider: "openai",
            session_id: "sess-1".to_string(),
            trace_id: None,
            response_id: Some("resp-1".to_string()),
            input_tokens: 15000,
            output_tokens: 600,
            timestamp_ms: 123,
        };

        let message = inference_to_message(inf, 10000);
        assert_eq!(message.tokens.input, 5000);
        assert_eq!(message.tokens.cache_read, 10000);
        assert_eq!(message.tokens.input + message.tokens.cache_read, 15000);
    }

    #[test]
    fn test_cache_estimation_uses_same_model_fallback_for_large_standalone_inference() {
        let mut file = tempfile::NamedTempFile::new().unwrap();

        writeln!(file, "{}", make_inference_line(100, 100000000, "s1", "gpt-5.4", "gpt-5.4", "r0", 10000, 400)).unwrap();
        writeln!(file, "{}", make_turn_line(101, 0, "s1", 0, 10000, 400)).unwrap();

        // This large GPT-5.4 inference is followed by a much smaller exact turn
        // match, so pure turn-based estimation would miss the reused context.
        writeln!(file, "{}", make_inference_line(102, 100000000, "s1", "gpt-5.4", "gpt-5.4", "r1", 15000, 800)).unwrap();
        writeln!(file, "{}", make_inference_line(102, 800000000, "s1", "gpt-5.4", "gpt-5.4", "r2", 2000, 50)).unwrap();
        writeln!(file, "{}", make_turn_line(103, 0, "s1", 1, 2000, 50)).unwrap();

        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 3);

        assert_eq!(messages[0].tokens.input, 10000);
        assert_eq!(messages[0].tokens.cache_read, 0);

        assert_eq!(messages[1].tokens.input, 5000);
        assert_eq!(messages[1].tokens.cache_read, 10000);

        assert_eq!(messages[2].tokens.input, 2000);
        assert_eq!(messages[2].tokens.cache_read, 0);
    }

    #[test]
    fn test_cache_estimation_uses_stream_without_turn_events() {
        let mut file = tempfile::NamedTempFile::new().unwrap();

        writeln!(file, "{}", make_inference_line(100, 100000000, "s1", "gpt-5.4", "gpt-5.4", "r0", 10000, 400)).unwrap();
        writeln!(file, "{}", make_inference_line(101, 100000000, "s1", "gpt-5.4", "gpt-5.4", "r1", 15000, 800)).unwrap();

        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 2);

        assert_eq!(messages[0].tokens.input, 10000);
        assert_eq!(messages[0].tokens.cache_read, 0);

        assert_eq!(messages[1].tokens.input, 5000);
        assert_eq!(messages[1].tokens.cache_read, 10000);
    }

    #[test]
    fn test_turn_hint_prefers_trace_aware_exact_match() {
        let mut file = tempfile::NamedTempFile::new().unwrap();

        writeln!(file, "{}", make_inference_line_with_trace(100, 100000000, "s1", "trace-turn-0", "claude-opus-4.6", "claude-opus-4-6", "r0", 10000, 500)).unwrap();
        writeln!(file, "{}", make_turn_line_with_trace(101, 0, "s1", "trace-turn-0", 0, 10000, 500)).unwrap();

        writeln!(file, "{}", make_inference_line_with_trace(102, 100000000, "s1", "trace-turn-1", "claude-opus-4.6", "claude-opus-4-6", "r1", 15000, 800)).unwrap();
        writeln!(file, "{}", make_inference_line_with_trace(102, 500000000, "s1", "trace-helper", "gpt-4o-mini", "gpt-4o-mini", "r2", 15000, 800)).unwrap();
        writeln!(file, "{}", make_turn_line_with_trace(103, 0, "s1", "trace-turn-1", 1, 15000, 800)).unwrap();

        file.flush().unwrap();

        let messages = parse_copilot_otel_file(file.path());
        assert_eq!(messages.len(), 3);

        assert_eq!(messages[0].tokens.cache_read, 0);
        assert_eq!(messages[0].tokens.input, 10000);

        assert_eq!(messages[1].tokens.cache_read, 10000);
        assert_eq!(messages[1].tokens.input, 5000);

        assert_eq!(messages[2].tokens.cache_read, 0);
        assert_eq!(messages[2].tokens.input, 15000);
    }
}
