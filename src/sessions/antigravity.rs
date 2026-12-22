use super::UnifiedMessage;
use crate::{pricing, provider_identity, TokenBreakdown};
use serde_json::Value;
use std::path::Path;

fn file_modified_ms(path: &Path) -> Option<i64> {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(|time| chrono::DateTime::<chrono::Utc>::from(time).timestamp_millis())
        .filter(|&ms| ms > 0)
}

#[cfg(test)]
pub fn parse_antigravity_file(path: &Path) -> Vec<UnifiedMessage> {
    let (mut authoritative, fallback) = parse_antigravity_file_partitioned(path);
    authoritative.extend(fallback);
    authoritative
}

/// Rows split by timestamp provenance: `.0` carries the row's own timestamp,
/// `.1` the rows dated by the `session_meta` / file-mtime fallback. The family
/// gate visits `.1` after the database sources so a database row, whose
/// timestamp is authoritative, wins a duplicate response id.
pub fn parse_antigravity_file_partitioned(
    path: &Path,
) -> (Vec<UnifiedMessage>, Vec<UnifiedMessage>) {
    let content = match crate::source_health::read_to_string(path) {
        Ok(content) => content,
        Err(_) => return (Vec::new(), Vec::new()),
    };

    let fallback_file_ts = file_modified_ms(path);
    let mut authoritative = Vec::new();
    let mut fallback = Vec::new();
    let mut session_model: Option<String> = None;
    let mut session_timestamp: Option<i64> = None;
    let mut is_v2_session = false;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        let row_type = value.get("type").and_then(Value::as_str).unwrap_or("");
        match row_type {
            "session_meta" => {
                if let Some(model_id) = value
                    .get("modelId")
                    .and_then(Value::as_str)
                    .filter(|value| !value.trim().is_empty())
                {
                    session_model = Some(model_id.to_string());
                }
                session_timestamp = Some(to_safe_i64(value.get("timestamp"))).filter(|&ts| ts > 0);
                is_v2_session = value.get("version").and_then(Value::as_u64) == Some(2);
            }
            "usage" => {
                // v2 rows store `output` as response-only tokens; legacy rows
                // stored it with reasoning included.
                let row_is_v2 = is_v2_session
                    || value.get("v").and_then(Value::as_u64) == Some(2)
                    || value
                        .get("responseOutputTokens")
                        .is_some_and(|v| !v.is_null());
                let has_own_timestamp = to_safe_i64(value.get("timestamp")) > 0;
                let fallback_ts = session_timestamp.or(fallback_file_ts);
                if let Some(message) =
                    parse_usage_row(&value, session_model.as_deref(), fallback_ts, row_is_v2)
                {
                    if has_own_timestamp {
                        authoritative.push(message);
                    } else {
                        fallback.push(message);
                    }
                }
            }
            _ => {}
        }
    }

    (authoritative, fallback)
}

fn parse_usage_row(
    value: &Value,
    fallback_model: Option<&str>,
    fallback_timestamp: Option<i64>,
    is_v2_format: bool,
) -> Option<UnifiedMessage> {
    let session_id = value.get("sessionId").and_then(Value::as_str)?.to_string();
    let raw_timestamp = to_safe_i64(value.get("timestamp"));
    let timestamp = if raw_timestamp > 0 {
        raw_timestamp
    } else {
        fallback_timestamp.unwrap_or(0)
    };
    if timestamp <= 0 {
        return None;
    }

    let model_id = value
        .get("modelId")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(|text| text.to_string())
        .or_else(|| fallback_model.map(|text| text.to_string()))
        .unwrap_or_else(|| "unknown".to_string());
    let model_id = pricing::aliases::resolve_alias(&model_id)
        .unwrap_or(model_id.as_str())
        .to_string();

    let provider_id = value
        .get("providerId")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(|text| text.to_string())
        .unwrap_or_else(|| infer_provider(&model_id).to_string());
    let provider_id = provider_identity::canonical_provider(&provider_id).unwrap_or(provider_id);

    let input = to_safe_i64(value.get("input"));
    let raw_output = value
        .get("responseOutputTokens")
        .filter(|v| !v.is_null())
        .map(|v| to_safe_i64(Some(v)))
        .unwrap_or_else(|| to_safe_i64(value.get("output")));
    let cache_read = to_safe_i64(value.get("cacheRead"));
    let cache_write = to_safe_i64(value.get("cacheWrite"));
    let reasoning = to_safe_i64(value.get("reasoning"));
    // A legacy row whose reasoning exceeds its output would go negative here,
    // and one negative count fails a whole remote report; clamp at zero.
    let output = if is_v2_format {
        raw_output
    } else {
        raw_output.saturating_sub(reasoning).max(0)
    };
    if input == 0 && output == 0 && cache_read == 0 && cache_write == 0 && reasoning == 0 {
        return None;
    }

    let dedup_key = value
        .get("responseId")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(|text| text.to_string());

    Some(UnifiedMessage::new_with_dedup(
        "antigravity",
        model_id,
        provider_id,
        session_id,
        timestamp,
        TokenBreakdown {
            input,
            output,
            cache_read,
            cache_write,
            reasoning,
            cache_write_1h: 0,
        },
        0.0,
        dedup_key,
    ))
}

fn infer_provider(model: &str) -> &'static str {
    provider_identity::inferred_provider_from_model(model).unwrap_or("antigravity")
}

fn to_safe_i64(value: Option<&Value>) -> i64 {
    value
        .and_then(|inner| {
            inner
                .as_i64()
                .or_else(|| inner.as_u64().and_then(|number| i64::try_from(number).ok()))
                .or_else(|| inner.as_str().and_then(|text| text.parse::<i64>().ok()))
        })
        .unwrap_or(0)
        .max(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_usage_row_with_meta_fallback() {
        let input = r#"{"type":"session_meta","sessionId":"abc","modelId":"claude-sonnet-4.6"}
{"type":"usage","sessionId":"abc","timestamp":1711200000000,"input":12,"output":4,"cacheRead":2,"cacheWrite":0,"reasoning":1,"responseId":"resp-1"}
"#;

        let path = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(path.path(), input).unwrap();

        let messages = parse_antigravity_file(path.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].client, "antigravity");
        assert_eq!(messages[0].model_id, "claude-sonnet-4-6");
        assert_eq!(messages[0].tokens.input, 12);
        assert_eq!(messages[0].tokens.reasoning, 1);
        assert_eq!(messages[0].dedup_key.as_deref(), Some("resp-1"));
    }

    #[test]
    fn parse_usage_row_resolves_placeholder_model_alias() {
        let input = r#"{"type":"usage","sessionId":"abc","modelId":"MODEL_PLACEHOLDER_M26","timestamp":1711200000000,"input":12,"output":4,"cacheRead":2,"cacheWrite":0,"reasoning":1}
"#;

        let path = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(path.path(), input).unwrap();

        let messages = parse_antigravity_file(path.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "claude-opus-4-6");
        assert_eq!(messages[0].provider_id, "anthropic");
    }

    #[test]
    fn parse_usage_row_resolves_current_placeholder_models() {
        let input = r#"{"type":"usage","sessionId":"abc","modelId":"model_placeholder_m84","timestamp":1711200000000,"input":12,"output":4,"cacheRead":2,"cacheWrite":0,"reasoning":1}
{"type":"usage","sessionId":"abc","modelId":"model_placeholder_m16","timestamp":1711200000001,"input":8,"output":3,"cacheRead":0,"cacheWrite":0,"reasoning":0}
"#;

        let path = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(path.path(), input).unwrap();

        let messages = parse_antigravity_file(path.path());
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].model_id, "gemini-3-flash-preview");
        assert_eq!(messages[0].provider_id, "google");
        assert_eq!(messages[1].model_id, "gemini-3.1-pro");
        assert_eq!(messages[1].provider_id, "google");
    }

    fn parse_text(content: &str) -> (Vec<UnifiedMessage>, Vec<UnifiedMessage>, i64) {
        let path = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(path.path(), content).unwrap();
        let mtime = file_modified_ms(path.path()).unwrap();
        let (auth, fallback) = parse_antigravity_file_partitioned(path.path());
        (auth, fallback, mtime)
    }

    #[test]
    fn legacy_row_output_excludes_reasoning() {
        // No `v:2`, no responseOutputTokens: `output` included reasoning.
        let (auth, _, _) = parse_text(
            r#"{"type":"usage","sessionId":"s","modelId":"claude-sonnet-4.6","timestamp":1711200000000,"input":12,"output":10,"reasoning":4}
"#,
        );
        assert_eq!(auth[0].tokens.output, 6);
        assert_eq!(auth[0].tokens.reasoning, 4);
    }

    #[test]
    fn legacy_row_output_is_clamped_at_zero_when_reasoning_exceeds_it() {
        let (auth, _, _) = parse_text(
            r#"{"type":"usage","sessionId":"s","modelId":"claude-sonnet-4.6","timestamp":1711200000000,"input":12,"output":1,"cacheRead":2,"cacheWrite":3,"reasoning":5}
"#,
        );
        assert_eq!(auth.len(), 1);
        assert_eq!(auth[0].tokens.output, 0);
        assert_eq!(auth[0].tokens.reasoning, 5);
        assert_eq!(auth[0].tokens.input, 12);
        assert_eq!(auth[0].tokens.cache_read, 2);
        assert_eq!(auth[0].tokens.cache_write, 3);
    }

    #[test]
    fn v2_rows_keep_output_and_read_cache_write() {
        // Control: every v2 marker leaves `output` untouched.
        let (auth, _, _) = parse_text(
            r#"{"type":"session_meta","sessionId":"s","modelId":"claude-sonnet-4.6","version":2}
{"type":"usage","sessionId":"s","timestamp":1711200000000,"input":12,"output":10,"cacheRead":2,"cacheWrite":3,"reasoning":4}
{"type":"session_meta","sessionId":"s","modelId":"claude-sonnet-4.6"}
{"type":"usage","sessionId":"s","timestamp":1711200000001,"v":2,"input":12,"output":10,"cacheWrite":3,"reasoning":4}
{"type":"usage","sessionId":"s","timestamp":1711200000002,"input":12,"output":99,"responseOutputTokens":10,"cacheWrite":3,"reasoning":4}
"#,
        );
        assert_eq!(auth.len(), 3);
        for message in &auth {
            assert_eq!(message.tokens.output, 10);
            assert_eq!(message.tokens.reasoning, 4);
            assert_eq!(message.tokens.cache_write, 3);
        }
        assert_eq!(auth[0].tokens.cache_read, 2);
    }

    #[test]
    fn missing_timestamp_falls_back_to_session_meta_then_mtime() {
        let (auth, fallback, _) = parse_text(
            r#"{"type":"session_meta","sessionId":"s","modelId":"claude-sonnet-4.6","timestamp":1711100000000}
{"type":"usage","sessionId":"s","timestamp":null,"input":5,"output":1}
{"type":"usage","sessionId":"s","timestamp":1711200000000,"input":6,"output":1}
"#,
        );
        assert_eq!(auth.len(), 1);
        assert_eq!(auth[0].timestamp, 1711200000000);
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].timestamp, 1711100000000);

        let (auth, fallback, mtime) = parse_text(
            r#"{"type":"session_meta","sessionId":"s","modelId":"claude-sonnet-4.6"}
{"type":"usage","sessionId":"s","input":5,"output":1}
{"type":"usage","sessionId":"s","timestamp":0,"input":7,"output":1}
"#,
        );
        assert!(auth.is_empty());
        assert_eq!(fallback.len(), 2);
        assert!(fallback.iter().all(|m| m.timestamp == mtime));
    }
}
