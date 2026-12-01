//! GitHub Copilot CLI native session-state parser.
//!
//! Parses `~/.copilot/session-state/<session-id>/events.jsonl` (and flat
//! `<session-id>.jsonl`) files emitted by GitHub Copilot CLI / agent. Each LLM
//! turn emits a granular `session.usage_record` event. When a session log lacks
//! per-request usage records, cumulative `session.shutdown` deltas serve as a
//! fallback. Ported from upstream tokscale #1601 / #1605 (Copilot parts).

use super::copilot_desktop::parse_iso8601_timestamp_ms;
use super::utils::{file_modified_timestamp_ms, lossy_lines, parse_timestamp_str};
use super::{normalize_workspace_key, workspace_label_from_key, UnifiedMessage};
use crate::provider_identity::inferred_provider_from_model;
use crate::TokenBreakdown;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

const NANO_AIU_PER_USD: f64 = 1e11;

pub fn parse_copilot_session_state_file(path: &Path) -> Vec<UnifiedMessage> {
    let mut messages = Vec::new();
    let file = match File::open(path) {
        Ok(file) => file,
        Err(_) => return messages,
    };

    let fallback_timestamp = file_modified_timestamp_ms(path);
    let fallback_session_id = extract_fallback_session_id(path);
    let sidecar_cwd = read_sidecar_workspace_cwd(path);

    let mut session_id = fallback_session_id;
    let mut cwd = sidecar_cwd;
    let mut current_model: Option<String> = None;
    let mut first_event_type: Option<String> = None;
    let mut usage_records: Vec<UnifiedMessage> = Vec::new();
    let mut shutdowns: Vec<ShutdownUsage> = Vec::new();
    let mut first_usage_timestamp: Option<i64> = None;

    let reader = BufReader::new(file);
    for (line_idx, line) in lossy_lines(reader).enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let Ok(event) = serde_json::from_str::<Value>(trimmed) else {
            // Tolerate truncated or partially written lines in active files.
            continue;
        };

        let Some(event_type) = event.get("type").and_then(Value::as_str) else {
            continue;
        };

        if first_event_type.is_none() {
            first_event_type = Some(event_type.to_string());
        }

        match event_type {
            "session.start" => {
                if let Some(sid) = event
                    .pointer("/data/sessionId")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    session_id = sid.to_string();
                }
                if cwd.is_none() {
                    cwd = event
                        .pointer("/data/context/cwd")
                        .or_else(|| event.pointer("/data/context/gitRoot"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                }
            }
            "session.model_change" => {
                if let Some(new_model) = event
                    .pointer("/data/newModel")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|m| !m.is_empty() && *m != "auto")
                {
                    current_model = Some(new_model.to_string());
                }
            }
            "session.usage_record" => {
                if let Some(msg) = parse_usage_record(
                    &event,
                    &session_id,
                    current_model.as_deref(),
                    cwd.as_deref(),
                    fallback_timestamp,
                    line_idx,
                ) {
                    let ts = msg.timestamp;
                    first_usage_timestamp =
                        Some(first_usage_timestamp.map_or(ts, |existing| existing.min(ts)));
                    usage_records.push(msg);
                }
            }
            "session.shutdown" => {
                collect_shutdown_usage(&event, &mut shutdowns);
            }
            _ => {}
        }
    }

    let workspace_key = cwd.as_deref().and_then(normalize_workspace_key);
    let workspace_label = workspace_key.as_deref().and_then(workspace_label_from_key);

    if !usage_records.is_empty() {
        // If there were shutdowns timestamped strictly before the first usage_record,
        // differencing them accounts for any prefix history recorded before per-request
        // accounting began (e.g. upgraded sessions).
        if let Some(cutoff) = first_usage_timestamp {
            let prefix_shutdowns: Vec<ShutdownUsage> = shutdowns
                .into_iter()
                .filter(|s| s.timestamp_ms < cutoff)
                .collect();
            if !prefix_shutdowns.is_empty() {
                let complete = first_event_type.as_deref() == Some("session.start");
                for delta in shutdown_deltas(prefix_shutdowns, complete) {
                    let msg = shutdown_to_message(
                        &session_id,
                        workspace_key.as_deref(),
                        workspace_label.as_deref(),
                        delta,
                    );
                    if let Some(msg) = msg {
                        messages.push(msg);
                    }
                }
            }
        }

        for mut msg in usage_records {
            if msg.workspace_key.is_none() && workspace_key.is_some() {
                msg.set_workspace(workspace_key.clone(), workspace_label.clone());
            }
            messages.push(msg);
        }
    } else if !shutdowns.is_empty() {
        // No per-request records found: fall back to shutdown snapshots so older CLI
        // or shutdown-only sessions still contribute their tokens.
        let complete = first_event_type.as_deref() == Some("session.start");
        for delta in shutdown_deltas(shutdowns, complete) {
            let msg = shutdown_to_message(
                &session_id,
                workspace_key.as_deref(),
                workspace_label.as_deref(),
                delta,
            );
            if let Some(msg) = msg {
                messages.push(msg);
            }
        }
    }
    messages
}

fn parse_usage_record(
    event: &Value,
    session_id: &str,
    current_model: Option<&str>,
    cwd: Option<&str>,
    fallback_timestamp: i64,
    line_idx: usize,
) -> Option<UnifiedMessage> {
    let usage = event
        .get("data")
        .and_then(|d| d.get("usage"))
        .unwrap_or(event);

    let model_id = usage
        .get("model")
        .or_else(|| usage.get("copilot_usage_model"))
        .or_else(|| usage.get("modelDisplayName"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .or(current_model)
        .unwrap_or("unknown");
    let provider_id = inferred_provider_from_model(model_id).unwrap_or("github-copilot");

    let input_tokens = usage
        .get("inputTokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let output_tokens = usage
        .get("outputTokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let cache_read_tokens = usage
        .get("cacheReadTokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let cache_write_tokens = usage
        .get("cacheWriteTokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let reasoning_tokens = usage
        .get("reasoningTokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);

    let cache_read = cache_read_tokens.max(0);
    let cache_write = cache_write_tokens.max(0);
    let tokens = TokenBreakdown {
        input: input_tokens
            .saturating_sub(cache_read)
            .saturating_sub(cache_write)
            .max(0),
        output: output_tokens.max(0),
        cache_read,
        cache_write,
        cache_write_1h: 0,
        reasoning: reasoning_tokens.max(0),
    };

    let total_nano_aiu = usage
        .pointer("/copilotUsage/totalNanoAiu")
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
        .unwrap_or(0)
        .max(0);

    if tokens.total() == 0 && total_nano_aiu == 0 {
        return None;
    }

    let timestamp = event
        .get("timestamp")
        .and_then(Value::as_str)
        .and_then(parse_timestamp_str)
        .unwrap_or(fallback_timestamp);

    // Copilot's `cost` field is the request multiplier (quota weight), NOT USD.
    // USD is computed exclusively from `totalNanoAiu` when present.
    let cost = if total_nano_aiu > 0 {
        total_nano_aiu as f64 / NANO_AIU_PER_USD
    } else {
        0.0
    };

    let event_id = event
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("line-{line_idx}"));

    let dedup_key = format!("copilot-session-event:{}:{}", session_id, event_id);

    let mut message = UnifiedMessage::new_with_dedup(
        "copilot",
        model_id,
        provider_id,
        session_id,
        timestamp,
        tokens,
        cost,
        Some(dedup_key),
    );

    // Only a positive duration is kept, as in the other parsers: a negative
    // one fails a whole remote report.
    message.duration_ms = usage
        .get("duration")
        .and_then(Value::as_i64)
        .filter(|duration| *duration > 0);

    if total_nano_aiu > 0 {
        message.mark_provider_reported_cost();
    }

    if let Some(workspace_key) = cwd.and_then(normalize_workspace_key) {
        let workspace_label = workspace_label_from_key(&workspace_key);
        message.set_workspace(Some(workspace_key), workspace_label);
    }

    Some(message)
}

fn shutdown_to_message(
    session_id: &str,
    workspace_key: Option<&str>,
    workspace_label: Option<&str>,
    delta: ShutdownUsage,
) -> Option<UnifiedMessage> {
    let model_id = delta
        .attributed_model
        .as_deref()
        .filter(|model| !model.is_empty() && *model != "auto")
        .unwrap_or(&delta.model);
    let provider_id = inferred_provider_from_model(model_id).unwrap_or("github-copilot");

    let cache_read = delta.cache_read.max(0);
    let cache_write = delta.cache_write.max(0);
    let tokens = TokenBreakdown {
        input: delta
            .input
            .saturating_sub(cache_read)
            .saturating_sub(cache_write)
            .max(0),
        output: delta.output.max(0),
        cache_read,
        cache_write,
        cache_write_1h: 0,
        reasoning: delta.reasoning.max(0),
    };

    if tokens.total() == 0 {
        return None;
    }

    // The tracker (`modelMetrics`) counts `auto` as its own counter, so the
    // key must name the tracker model, not the resolved attribution — keying
    // by the resolved model collides a shutdown that carries both and drops
    // a row (mirrors the desktop parser's keying).
    let dedup_key = format!(
        "copilot-session-event:{}:shutdown:{}:{}",
        session_id, delta.event_id, delta.model
    );

    let mut message = UnifiedMessage::new_with_dedup(
        "copilot",
        model_id,
        provider_id,
        session_id,
        delta.timestamp_ms,
        tokens,
        0.0,
        Some(dedup_key),
    );

    if workspace_key.is_some() {
        message.set_workspace(
            workspace_key.map(str::to_string),
            workspace_label.map(str::to_string),
        );
    }

    Some(message)
}

fn extract_fallback_session_id(path: &Path) -> String {
    if path.file_name().and_then(|n| n.to_str()) == Some("events.jsonl") {
        if let Some(parent) = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
        {
            return parent.to_string();
        }
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown-copilot-session")
        .to_string()
}

fn read_sidecar_workspace_cwd(path: &Path) -> Option<String> {
    let parent = path.parent()?;
    let workspace_file = parent.join("workspace.yaml");
    // Never read the sidecar through a symlink, as discovery never follows
    // one to the event file.
    if !std::fs::symlink_metadata(&workspace_file).ok()?.is_file() {
        return None;
    }
    let content = std::fs::read_to_string(workspace_file).ok()?;
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(cwd) = trimmed.strip_prefix("cwd:") {
            let val = cwd.trim().trim_matches('"').trim_matches('\'');
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

/// One model's usage from a single `session.shutdown` record.
///
/// These carry their own timestamp, which is the only per-run timing the
/// desktop app exposes: the `sessions` row has a lifetime total and an
/// immutable `created_at`.
///
/// As read off disk the numbers are **cumulative**, not per-run: the Copilot
/// SDK's `UsageMetricsTracker` only ever adds to its per-model counters and
/// exposes no reset, and `Session.shutdown()` emits whatever the tracker holds
/// at that moment with no one-shot guard. So a session that shuts down twice
/// writes two snapshots of the same running total. [`shutdown_deltas`] turns
/// them into the per-run increments the rest of this module assumes.
#[derive(Debug, Clone)]
struct ShutdownUsage {
    /// Identity of the originating event, used to build a dedup key that
    /// survives rotation or compaction of `events.jsonl`. Position in the file
    /// would not: dropping one earlier line renumbers every record after it,
    /// so already-submitted rows would come back under new keys and be counted
    /// twice. The event's own `id` is a UUID; its `timestamp` is the fallback.
    event_id: String,
    timestamp_ms: i64,
    /// The `modelMetrics` key, trimmed. That key is the identity of the
    /// tracker counter these numbers came from, so it is what the running peak,
    /// the verbatim-record dedup, and the submitted dedup key are all grouped
    /// by. Trimming it here keeps that grouping identical to the model the
    /// emitted message is attributed to, which is trimmed too: two spellings
    /// that differ only by padding are one model everywhere or nowhere.
    model: String,
    /// Concrete model active for this shutdown when the tracker key is `auto`.
    attributed_model: Option<String>,
    input: i64,
    output: i64,
    cache_read: i64,
    cache_write: i64,
    reasoning: i64,
}

/// The five token buckets a shutdown record reports, in a fixed order so
/// cumulative snapshots can be differenced bucket-by-bucket.
type UsageBuckets = [i64; 5];

impl ShutdownUsage {
    fn buckets(&self) -> UsageBuckets {
        [
            self.input,
            self.output,
            self.cache_read,
            self.cache_write,
            self.reasoning,
        ]
    }

    fn with_buckets(self, buckets: UsageBuckets) -> Self {
        Self {
            input: buckets[0],
            output: buckets[1],
            cache_read: buckets[2],
            cache_write: buckets[3],
            reasoning: buckets[4],
            ..self
        }
    }
}

/// Convert cumulative shutdown snapshots into the usage each one actually
/// added, so summing them gives the session's usage instead of multiplying it.
///
/// Without this, a session that emitted an error shutdown at 100 tokens and a
/// routine one at 200 contributes 300 — the earlier snapshot counted twice,
/// and spread across two different days.
///
/// Snapshots are grouped by their `modelMetrics` key, which is the identity of
/// the tracker counter they were read from and the same identity the emitted
/// message is keyed and attributed by.
///
/// A snapshot that reports *less* than one before it (the tracker restarted
/// with the session, or the records arrived out of order) contributes nothing
/// rather than a negative bucket: each model's running peak is the baseline.
/// Cache-read growth is additionally capped by inclusive-input growth in the
/// same snapshot, because input includes cache reads and the two cannot safely
/// advance independently.
///
/// `complete_from_start` says whether the log still begins where the session
/// did. When it does, the first snapshot seen for a model really is that
/// model's first, and zero is the right baseline to difference it from. When
/// it does not, an earlier snapshot may have been rotated away: that snapshot's
/// increment was already submitted under a dedup key this parse can no longer
/// reproduce, so differencing the survivor from zero would re-emit it under a
/// key whose day is only ever ratcheted upwards. The survivor is treated as an
/// unknown baseline instead — it sets the peak and contributes nothing.
///
/// That is deliberately the conservative direction. On a machine that had
/// already submitted the rotated-away snapshot it is exact; on one scanning a
/// truncated log for the first time it under-reports the baseline rather than
/// re-dating it, because nothing on disk distinguishes the two cases.
fn shutdown_deltas(
    mut snapshots: Vec<ShutdownUsage>,
    complete_from_start: bool,
) -> Vec<ShutdownUsage> {
    // A record repeated verbatim — the same event written twice by a
    // re-flushed or replayed log — describes one shutdown and must count once.
    let mut seen = HashSet::new();
    snapshots.retain(|snapshot| seen.insert((snapshot.event_id.clone(), snapshot.model.clone())));

    // Order by the envelope timestamp so "previous snapshot" means what it
    // says; the sort is stable, so records sharing a timestamp keep file order.
    snapshots.sort_by_key(|snapshot| snapshot.timestamp_ms);

    let mut peaks: HashMap<String, UsageBuckets> = HashMap::new();
    let mut deltas = Vec::with_capacity(snapshots.len());
    for snapshot in snapshots {
        let current = snapshot.buckets();
        let baseline = match peaks.get(&snapshot.model) {
            Some(peak) => Some(*peak),
            None if complete_from_start => Some(UsageBuckets::default()),
            None => None,
        };

        let peak = peaks.entry(snapshot.model.clone()).or_insert(current);
        for (index, value) in current.iter().enumerate() {
            peak[index] = peak[index].max(*value);
        }

        let Some(baseline) = baseline else {
            continue;
        };
        let mut delta = UsageBuckets::default();
        for (index, value) in current.iter().enumerate() {
            delta[index] = value.saturating_sub(baseline[index]).max(0);
        }
        // `inputTokens` includes cache reads. If a reset/out-of-order snapshot
        // lowers inclusive input while raising cache reads, emitting that cache
        // growth independently would mint tokens: normalization would subtract
        // it from a zero input delta and then retain it as a cache bucket. Any
        // cache-read increment is therefore bounded by the inclusive-input
        // increment observed in the same snapshot.
        delta[2] = delta[2].min(delta[0]);
        if delta.iter().all(|bucket| *bucket == 0) {
            continue;
        }
        deltas.push(snapshot.with_buckets(delta));
    }

    // A later reset can reveal a higher cache-read composition without any
    // inclusive-input growth. The cap above prevents minting tokens, then this
    // pass uses spare cache capacity in already-authorized input increments so
    // the emitted bucket totals still match the final cache high-water. Newest
    // authorized increments receive the reclassification first; no increment
    // can hold more cache reads than inclusive input.
    for (model, peak) in &peaks {
        let target_cache = peak[2].min(peak[0]);
        let assigned_cache: i64 = deltas
            .iter()
            .filter(|delta| delta.model == *model)
            .map(|delta| delta.cache_read)
            .sum();
        let mut remaining_cache = target_cache.saturating_sub(assigned_cache);
        for delta in deltas
            .iter_mut()
            .rev()
            .filter(|delta| delta.model == *model)
        {
            let capacity = delta.input.saturating_sub(delta.cache_read);
            let reassigned = capacity.min(remaining_cache);
            delta.cache_read = delta.cache_read.saturating_add(reassigned);
            remaining_cache = remaining_cache.saturating_sub(reassigned);
            if remaining_cache == 0 {
                break;
            }
        }
    }

    deltas
}

fn collect_shutdown_usage(event: &Value, out: &mut Vec<ShutdownUsage>) {
    // The desktop app nests event payloads under `data`; a flat record is
    // accepted too so a shutdown that omits the envelope still reports usage
    // rather than silently contributing nothing.
    let payload = event.get("data").unwrap_or(event);
    // The timestamp lives on the envelope next to `id`/`parentId`, not in the
    // payload, and it is an ISO-8601 string. Reading the payload first only
    // matters for a flat record that has no envelope to read from.
    let Some(timestamp_ms) = event
        .get("timestamp")
        .or_else(|| payload.get("timestamp"))
        .and_then(Value::as_str)
        .and_then(parse_iso8601_timestamp_ms)
    else {
        return;
    };
    // `events.jsonl` is append-only in practice, but nothing guarantees it
    // stays that way, so key off the event's own identity rather than its
    // position in the file.
    let event_id = event
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            // Real records carry UUIDs. For a malformed/legacy record without
            // one, hash the stable event content: a timestamp alone collides
            // when two distinct shutdowns share the same millisecond, while a
            // file ordinal would change when earlier lines rotate away.
            let digest = Sha256::digest(event.to_string().as_bytes());
            format!("anon-{digest:x}")
        });
    let Some(metrics) = payload
        .get("modelMetrics")
        .or_else(|| event.get("modelMetrics"))
        .and_then(Value::as_object)
    else {
        return;
    };

    let current_model = payload
        .get("currentModel")
        .or_else(|| event.get("currentModel"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty() && *model != "auto")
        .map(str::to_string);

    for (model, entry) in metrics {
        let Some(usage) = entry.get("usage") else {
            continue;
        };
        let read = |key: &str| usage.get(key).and_then(Value::as_i64).unwrap_or(0).max(0);
        let tracker_model = model.trim().to_string();
        let attributed_model = match tracker_model.as_str() {
            "" | "auto" => current_model.clone(),
            _ => Some(tracker_model.clone()),
        };
        let shutdown = ShutdownUsage {
            event_id: event_id.clone(),
            timestamp_ms,
            model: tracker_model,
            attributed_model,
            input: read("inputTokens"),
            output: read("outputTokens"),
            cache_read: read("cacheReadTokens"),
            cache_write: read("cacheWriteTokens"),
            reasoning: read("reasoningTokens"),
        };
        if shutdown.input == 0
            && shutdown.output == 0
            && shutdown.cache_read == 0
            && shutdown.cache_write == 0
            && shutdown.reasoning == 0
        {
            continue;
        }
        out.push(shutdown);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn parses_usage_record_event_file_with_exact_fields() {
        let dir = tempdir().unwrap();
        let session_dir = dir.path().join("c79fb3cc-c0ef-4d0c-b212-07c79099fe36");
        std::fs::create_dir_all(&session_dir).unwrap();
        let events_path = session_dir.join("events.jsonl");

        let content = r#"{"type":"session.start","data":{"sessionId":"c79fb3cc-c0ef-4d0c-b212-07c79099fe36","context":{"cwd":"/Users/dev/myrepo"}},"id":"start-1","timestamp":"2026-11-02T10:00:00.000Z"}
{"type":"session.usage_record","data":{"usage":{"model":"gpt-6.1-sol","inputTokens":32832,"outputTokens":32,"cacheReadTokens":0,"cacheWriteTokens":32829,"reasoningTokens":0,"cost":1.0,"duration":1500,"copilotUsage":{"totalNanoAiu":181977250}}},"id":"ev-1","timestamp":"2026-11-02T10:01:00.000Z"}
{"type":"session.usage_record","data":{"usage":{"model":"gpt-6-luna","inputTokens":21363,"outputTokens":179,"cacheReadTokens":20623,"cacheWriteTokens":737,"reasoningTokens":119,"cost":1.0,"duration":2799,"copilotUsage":{"totalNanoAiu":27170850}}},"id":"ev-2","timestamp":"2026-11-02T10:02:00.000Z"}
"#;
        std::fs::write(&events_path, content).unwrap();

        let msgs = parse_copilot_session_state_file(&events_path);
        assert_eq!(msgs.len(), 2);

        // Record 1: gpt-6.1-sol
        assert_eq!(msgs[0].session_id, "c79fb3cc-c0ef-4d0c-b212-07c79099fe36");
        assert_eq!(msgs[0].model_id, "gpt-6.1-sol");
        assert_eq!(msgs[0].provider_id, "openai");
        assert_eq!(msgs[0].tokens.input, 3); // 32832 - 0 - 32829
        assert_eq!(msgs[0].tokens.output, 32);
        assert_eq!(msgs[0].tokens.cache_read, 0);
        assert_eq!(msgs[0].tokens.cache_write, 32829);
        assert_eq!(msgs[0].duration_ms, Some(1500));
        assert!((msgs[0].cost - 0.0018197725).abs() < 1e-10);
        assert_eq!(msgs[0].cost_source, crate::CostSource::ProviderReported);
        assert_eq!(msgs[0].workspace_label.as_deref(), Some("myrepo"));
        assert_eq!(
            msgs[0].dedup_key.as_deref(),
            Some("copilot-session-event:c79fb3cc-c0ef-4d0c-b212-07c79099fe36:ev-1")
        );

        // Record 2: gpt-6-luna
        assert_eq!(msgs[1].model_id, "gpt-6-luna");
        assert_eq!(msgs[1].tokens.input, 3); // 21363 - 20623 - 737
        assert_eq!(msgs[1].tokens.output, 179);
        assert_eq!(msgs[1].tokens.reasoning, 119);
        assert_eq!(msgs[1].tokens.cache_read, 20623);
        assert_eq!(msgs[1].tokens.cache_write, 737);
    }

    #[test]
    fn falls_back_to_shutdown_deltas_when_no_usage_records() {
        let dir = tempdir().unwrap();
        let session_dir = dir.path().join("sess-legacy");
        std::fs::create_dir_all(&session_dir).unwrap();
        let events_path = session_dir.join("events.jsonl");

        let content = r#"{"type":"session.start","data":{"sessionId":"sess-legacy","context":{"cwd":"/Users/dev/proj"}},"id":"start-1","timestamp":"2026-10-01T10:00:00.000Z"}
{"type":"session.shutdown","data":{"modelMetrics":{"gpt-6.1-sol":{"usage":{"inputTokens":1000,"outputTokens":100,"cacheReadTokens":500,"cacheWriteTokens":0,"reasoningTokens":10}}}},"id":"shut-1","timestamp":"2026-10-01T10:10:00.000Z"}
"#;
        std::fs::write(&events_path, content).unwrap();

        let msgs = parse_copilot_session_state_file(&events_path);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].session_id, "sess-legacy");
        assert_eq!(msgs[0].model_id, "gpt-6.1-sol");
        assert_eq!(msgs[0].tokens.input, 500); // 1000 - 500
        assert_eq!(msgs[0].tokens.output, 100);
        assert_eq!(msgs[0].tokens.cache_read, 500);
        assert_eq!(msgs[0].tokens.reasoning, 10);
    }

    /// A shutdown under an `auto` tracker key that also names the concrete
    /// attributed model must be keyed by the tracker model — the desktop
    /// parser convention. Keying by the resolved model would collide the two
    /// counter identities and drop a row.
    #[test]
    fn shutdown_dedup_key_names_the_tracker_model_not_the_resolved_one() {
        let message = shutdown_to_message(
            "sess-auto",
            None,
            None,
            ShutdownUsage {
                event_id: "shut-auto-1".to_string(),
                timestamp_ms: 1_762_000_000_000,
                model: "auto".to_string(),
                attributed_model: Some("gpt-5.2".to_string()),
                input: 100,
                output: 10,
                cache_read: 0,
                cache_write: 0,
                reasoning: 0,
            },
        )
        .expect("the shutdown carries usage");

        assert_eq!(message.model_id, "gpt-5.2");
        assert_eq!(
            message.dedup_key.as_deref(),
            Some("copilot-session-event:sess-auto:shutdown:shut-auto-1:auto")
        );
    }

    /// One shutdown holding both an `auto` counter and a concrete model's: the
    /// two tracker identities must keep distinct dedup keys, or the second
    /// row is dropped downstream.
    #[test]
    fn two_identities_in_one_shutdown_keep_distinct_rows() {
        let dir = tempdir().unwrap();
        let events_path = dir.path().join("sess-two.jsonl");
        std::fs::write(
            &events_path,
            r#"{"type":"session.start","data":{"sessionId":"sess-two"},"id":"start-1","timestamp":"2026-10-01T10:00:00.000Z"}
{"type":"session.shutdown","data":{"currentModel":"gpt-5.2","modelMetrics":{"auto":{"usage":{"inputTokens":100,"outputTokens":10}},"gpt-5.2":{"usage":{"inputTokens":40,"outputTokens":4}}}},"id":"shut-1","timestamp":"2026-10-01T10:10:00.000Z"}
"#,
        )
        .unwrap();

        let msgs = parse_copilot_session_state_file(&events_path);
        assert_eq!(msgs.len(), 2);
        let mut keys: Vec<_> = msgs.iter().filter_map(|m| m.dedup_key.as_deref()).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "copilot-session-event:sess-two:shutdown:shut-1:auto",
                "copilot-session-event:sess-two:shutdown:shut-1:gpt-5.2",
            ]
        );
        assert!(msgs.iter().all(|m| m.model_id == "gpt-5.2"));
        assert_eq!(msgs.iter().map(|m| m.tokens.input).sum::<i64>(), 140);
    }

    #[test]
    fn handles_active_session_with_trailing_incomplete_line() {
        let dir = tempdir().unwrap();
        let session_dir = dir.path().join("sess-active");
        std::fs::create_dir_all(&session_dir).unwrap();
        let events_path = session_dir.join("events.jsonl");

        let content = r#"{"type":"session.start","data":{"sessionId":"sess-active","context":{"cwd":"/Users/dev/proj"}},"id":"start-1","timestamp":"2026-11-01T10:00:00.000Z"}
{"type":"session.usage_record","data":{"usage":{"model":"gpt-6.1-sol","inputTokens":100,"outputTokens":20,"cacheReadTokens":0,"cacheWriteTokens":0,"reasoningTokens":0}},"id":"ev-1","timestamp":"2026-11-01T10:01:00.000Z"}
{"type":"session.usage_record","data":{"usage":{"model":"gpt-6.1-sol","inputTokens":20
"#;
        std::fs::write(&events_path, content).unwrap();

        let msgs = parse_copilot_session_state_file(&events_path);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].tokens.input, 100);
    }

    /// A `workspace.yaml` that is a symlink is not read; a real sibling
    /// session's sidecar still is.
    #[cfg(unix)]
    #[test]
    fn does_not_read_a_symlinked_workspace_sidecar() {
        let dir = tempdir().unwrap();
        let outside = dir.path().join("outside.yaml");
        std::fs::write(&outside, "cwd: /elsewhere/secret-repo\n").unwrap();
        let record = r#"{"type":"session.usage_record","data":{"usage":{"model":"gpt-6.1-sol","inputTokens":100,"outputTokens":20}},"id":"ev-1","timestamp":"2026-11-01T10:01:00.000Z"}
"#;
        let session = |name: &str| {
            let session_dir = dir.path().join(name);
            std::fs::create_dir_all(&session_dir).unwrap();
            let events_path = session_dir.join("events.jsonl");
            std::fs::write(&events_path, record).unwrap();
            (session_dir, events_path)
        };
        let (linked_dir, linked_events) = session("linked");
        std::os::unix::fs::symlink(&outside, linked_dir.join("workspace.yaml")).unwrap();
        let (real_dir, real_events) = session("real");
        std::fs::write(real_dir.join("workspace.yaml"), "cwd: /Users/dev/myrepo\n").unwrap();

        let linked = parse_copilot_session_state_file(&linked_events);
        assert_eq!(linked.len(), 1);
        assert_eq!(linked[0].workspace_key, None);
        assert_eq!(linked[0].workspace_label, None);
        let real = parse_copilot_session_state_file(&real_events);
        assert_eq!(real[0].workspace_label.as_deref(), Some("myrepo"));
    }

    #[test]
    fn drops_a_non_positive_duration() {
        let dir = tempdir().unwrap();
        let events_path = dir.path().join("sess-duration.jsonl");
        std::fs::write(
            &events_path,
            r#"{"type":"session.usage_record","data":{"usage":{"model":"gpt-6.1-sol","inputTokens":100,"outputTokens":20,"duration":-1}},"id":"ev-1","timestamp":"2026-11-01T10:01:00.000Z"}
{"type":"session.usage_record","data":{"usage":{"model":"gpt-6.1-sol","inputTokens":100,"outputTokens":20,"duration":0}},"id":"ev-2","timestamp":"2026-11-01T10:02:00.000Z"}
"#,
        )
        .unwrap();

        let msgs = parse_copilot_session_state_file(&events_path);
        assert_eq!(msgs.len(), 2);
        assert!(msgs.iter().all(|m| m.duration_ms.is_none()));
        assert!(msgs.iter().all(|m| m.tokens.input == 100));
    }

    #[test]
    fn ignores_cost_multiplier_when_nano_aiu_is_absent() {
        let dir = tempdir().unwrap();
        let session_dir = dir.path().join("sess-no-aiu");
        std::fs::create_dir_all(&session_dir).unwrap();
        let events_path = session_dir.join("events.jsonl");

        let content = r#"{"type":"session.start","data":{"sessionId":"sess-no-aiu"},"id":"start-1","timestamp":"2026-11-01T10:00:00.000Z"}
{"type":"session.usage_record","data":{"usage":{"model":"gpt-6.1-sol","inputTokens":100,"outputTokens":20,"cacheReadTokens":0,"cacheWriteTokens":0,"reasoningTokens":0,"cost":14.0}},"id":"ev-1","timestamp":"2026-11-01T10:01:00.000Z"}
"#;
        std::fs::write(&events_path, content).unwrap();

        let msgs = parse_copilot_session_state_file(&events_path);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].cost, 0.0);
        assert_eq!(msgs[0].cost_source, crate::CostSource::Unknown);
    }
}
