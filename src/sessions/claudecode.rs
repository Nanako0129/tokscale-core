//! Claude Code session parser
//!
//! Parses JSONL files from ~/.claude/projects/

use super::utils::{
    extract_i64, extract_string, file_modified_timestamp_ms, parse_timestamp_value,
    read_file_or_none,
};
use super::{
    normalize_agent_name, normalize_workspace_key, workspace_label_from_key, UnifiedMessage,
};
use crate::{pricing, provider_identity, TokenBreakdown};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

type ParentSubagentTypeCache = HashMap<PathBuf, HashMap<String, String>>;

/// Shrink reusable per-file JSONL line buffers after processing any line larger
/// than 1 MiB so one giant tool output does not pin multi-megabyte capacity for
/// the rest of the file.
const LINE_BUFFER_SHRINK_THRESHOLD: usize = 1024 * 1024;
const LINE_BUFFER_RETAINED_CAP: usize = 64 * 1024;

fn shrink_vec_if_oversized(buf: &mut Vec<u8>) {
    if buf.capacity() > LINE_BUFFER_SHRINK_THRESHOLD {
        buf.clear();
        buf.shrink_to(LINE_BUFFER_RETAINED_CAP);
    }
}

/// Lossless byte-level pre-filter for Claude JSONL lines once `sidechain_detected`
/// is already established. Any line that can change parser state or emit usage
/// must contain one of these JSON string markers (or a `\u` escape that could
/// spell one). Lines like `progress`, `file-history-snapshot`, `system`, and
/// `queue-operation` without these markers are skipped before `simd_json`.
fn claude_line_may_carry_usage_or_turn(trimmed: &str) -> bool {
    trimmed.contains("\"assistant\"")
        || trimmed.contains("\"user\"")
        || trimmed.contains("\"tool_result\"")
        || trimmed.contains("\"message_start\"")
        || trimmed.contains("\"message_delta\"")
        || trimmed.contains("\"message_stop\"")
        || trimmed.contains("\"usage\"")
        || trimmed.contains("\\u")
}

/// Lossless pre-filter for `process_claude_headless_line`: headless lines either
/// carry a stream event (`message_start`/`message_delta`/`message_stop`) or a
/// `usage` object.
fn claude_line_may_be_headless(trimmed: &str) -> bool {
    trimmed.contains("\"message_start\"")
        || trimmed.contains("\"message_delta\"")
        || trimmed.contains("\"message_stop\"")
        || trimmed.contains("\"usage\"")
        || trimmed.contains("\\u")
}

/// Lossless pre-filter for `extract_claude_tool_result_message` when
/// `allow_char_estimate == false`: explicit tool-result token counts only read
/// `input_tokens`, `token_count`, `tokens`, or `usage`.
fn claude_line_may_carry_explicit_tool_tokens(trimmed: &str) -> bool {
    trimmed.contains("\"input_tokens\"")
        || trimmed.contains("\"token_count\"")
        || trimmed.contains("\"tokens\"")
        || trimmed.contains("\"usage\"")
        || trimmed.contains("\\u")
}

/// Claude Code entry structure (from JSONL files)
#[derive(Debug, Deserialize)]
pub struct ClaudeEntry {
    #[serde(rename = "type")]
    pub entry_type: String,
    pub timestamp: Option<String>,
    pub message: Option<ClaudeMessage>,
    /// Request ID for deduplication (used with message.id)
    #[serde(rename = "requestId")]
    pub request_id: Option<String>,
    /// True for subagent (sidechain) transcript lines
    #[serde(rename = "isSidechain", default)]
    pub is_sidechain: bool,
    /// Stable subagent identifier within its parent session
    #[serde(rename = "agentId")]
    pub agent_id: Option<String>,
    /// Parent session UUID (present on every sidechain line)
    #[serde(rename = "sessionId")]
    pub session_id: Option<String>,
    /// Optional billing or routing provider emitted by wrappers around Claude Code.
    #[serde(rename = "providerId", alias = "provider_id", alias = "provider")]
    pub provider_id: Option<String>,
}

/// Meta sidecar written next to nested-layout sidechain transcripts.
/// e.g. `agent-abc123.meta.json` alongside `agent-abc123.jsonl`
#[derive(Debug, Deserialize)]
struct AgentMetaFile {
    #[serde(rename = "agentType")]
    agent_type: Option<String>,
}

#[derive(Debug, Clone)]
struct CcMirrorVariantMetadata {
    name: String,
    provider_id: Option<String>,
}

impl CcMirrorVariantMetadata {
    fn client_id(&self) -> String {
        format!("cc-mirror/{}", sanitize_cc_mirror_segment(&self.name))
    }
}

#[derive(Debug, Deserialize)]
pub struct ClaudeMessage {
    pub model: Option<String>,
    pub usage: Option<ClaudeUsage>,
    /// Message ID for deduplication (used with requestId)
    pub id: Option<String>,
    /// Optional billing or routing provider emitted by wrappers around Claude Code.
    #[serde(rename = "providerId", alias = "provider_id", alias = "provider")]
    pub provider_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ClaudeUsage {
    pub input_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub cache_read_input_tokens: Option<i64>,
    pub cache_creation_input_tokens: Option<i64>,
    /// Present since Anthropic introduced the 1-hour cache TTL, absent on
    /// older transcripts. When it is present its `ephemeral_1h_input_tokens`
    /// is read into `TokenBreakdown::cache_write_1h` and priced at 2x base
    /// input, with the remainder of the write staying on the 5-minute rate.
    ///
    /// When it is absent the whole write prices at the 5-minute rate, as
    /// every turn did before the split existed. That conflates "this turn
    /// predates the split" with "this turn wrote no 1h cache", which is
    /// deliberate: the transcript carries no evidence separating them, and
    /// inventing a split for a turn that reported none would rewrite history
    /// rather than read it.
    pub cache_creation: Option<ClaudeCacheCreation>,
    /// Optional server-side calls. Kept as raw JSON so an unknown or malformed
    /// shape can never invalidate the parent's totals; only well-formed
    /// `advisor_message` entries are interpreted (`claude_advisor_messages`).
    pub iterations: Option<Value>,
}

impl ClaudeUsage {
    /// Whether this usage object describes the prompt/caching split rather than
    /// being a bare snapshot of the whole prompt (upstream #1392).
    ///
    /// Fork deviations from upstream, which counts any cache key as a split:
    /// - the line must STATE `input_tokens`. A split line silent about input
    ///   makes no claim about the remainder, so it must not mark the key as
    ///   split-reporting (that made a later real split take the max against
    ///   the snapshot, an order dependence);
    /// - an all-zero line (zero cache keys AND zero input) carries no
    ///   information and must not erase a snapshot's real input. A zero cache
    ///   with a nonzero input is still a real final figure: a prompt that
    ///   never reached the cache minimum reports exactly that.
    fn reports_cache_split(&self) -> bool {
        let has_cache_key =
            self.cache_read_input_tokens.is_some() || self.cache_creation_input_tokens.is_some();
        let has_signal = self.input_tokens.unwrap_or(0) != 0
            || self.cache_read_input_tokens.unwrap_or(0) != 0
            || self.cache_creation_input_tokens.unwrap_or(0) != 0;
        has_cache_key && self.input_tokens.is_some() && has_signal
    }

    /// The reported 1h portion, floored at zero but NOT clamped to the total.
    /// The clamp runs once per file after duplicate assembly (upstream #1376),
    /// so a split that arrives before the summed total is not lost.
    fn cache_write_1h_raw(&self) -> i64 {
        self.cache_creation
            .as_ref()
            .and_then(|c| c.ephemeral_1h_input_tokens)
            .unwrap_or(0)
            .max(0)
    }
}

/// The per-TTL split of `cache_creation_input_tokens`, which is their sum.
///
/// Anthropic bills a 5-minute cache write at 1.25x base input and a 1-hour
/// write at 2x, so a transcript that reports only the total is priced as if
/// every write were the cheaper kind. Measured over 84,713 assistant turns
/// carrying a cache write, the two fields summed to the reported total in
/// every single one; the clamp at the call sites is defence against a
/// malformed payload, not a case this corpus produced.
#[derive(Debug, Deserialize)]
pub struct ClaudeCacheCreation {
    pub ephemeral_1h_input_tokens: Option<i64>,
}

/// The 1h portion of a turn's cache write, clamped to the total.
///
/// The two numbers come from independent JSON fields, so a payload that
/// reports a larger split than total would otherwise make the derived 5m
/// bucket (`cache_write - cache_write_1h`) negative. `tiered_cost` clamps a
/// negative bucket to zero internally, which would silently drop the write
/// from the bill instead of surfacing the bad payload; clamping here keeps
/// the invariant `cache_write_1h <= cache_write` that the pricing split and
/// every fold depend on.
fn clamp_cache_write_1h(cache_write: i64, cache_write_1h: i64) -> i64 {
    cache_write_1h.max(0).min(cache_write.max(0))
}

/// Tier 1 of subagent resolution on its own: the sibling `.meta.json` sidecar's
/// `agentType`, which needs nothing but the transcript path.
///
/// Split out because the retained-message refresh can reach this tier and no
/// other: tiers 2 and 3 need a parent session id and a parent-subagent cache
/// that the refresh has no access to.
pub(crate) fn subagent_name_from_meta_sidecar(path: &Path) -> Option<String> {
    let stem = path.file_stem().and_then(|s| s.to_str())?;
    let meta_path = path.with_file_name(format!("{}.meta.json", stem));
    let text = std::fs::read_to_string(&meta_path).ok()?;
    let meta = serde_json::from_str::<AgentMetaFile>(&text).ok()?;
    let agent_type = meta.agent_type?;
    if agent_type.trim().is_empty() {
        return None;
    }
    Some(normalize_agent_name(&agent_type))
}

/// Resolve the subagent display name for a sidechain transcript file.
///
/// Tier 1: Read the sibling `.meta.json` sidecar for the `agentType` field.
/// Tier 2: Scan the parent session JSONL for the tool_use that spawned this agent.
/// Tier 3: Fall back to a generic "claude-code-subagent" label.
fn resolve_subagent_name(
    path: &Path,
    parent_session_id: Option<&str>,
    entry_agent_id: Option<&str>,
    parent_cache: &mut ParentSubagentTypeCache,
) -> String {
    let stem = match path.file_stem().and_then(|s| s.to_str()) {
        Some(s) => s,
        None => return normalize_agent_name("claude-code-subagent"),
    };

    // Tier 1: sibling meta.json (e.g. agent-abc123.meta.json next to agent-abc123.jsonl)
    if let Some(from_meta) = subagent_name_from_meta_sidecar(path) {
        return from_meta;
    }

    // Tier 2: parent session tool_use inference
    let lookup_agent_id = entry_agent_id
        .filter(|agent_id| !agent_id.trim().is_empty())
        .map(|agent_id| agent_id.to_string())
        .or_else(|| sidechain_agent_id_from_stem(stem));
    if let (Some(parent_id), Some(agent_id)) = (parent_session_id, lookup_agent_id.as_deref()) {
        if let Some(parent_path) = find_parent_session_path(path, parent_id) {
            if let Some(subagent_type) =
                lookup_subagent_type_in_parent(&parent_path, agent_id, parent_cache)
            {
                return normalize_agent_name(&subagent_type);
            }
        }
    }

    // Tier 3: generic fallback (still visible in the Agents tab)
    normalize_agent_name("claude-code-subagent")
}

/// True for nested-layout workflow orchestration journals
/// (`.../<session>/subagents/**/journal.jsonl`).
///
/// Claude Code writes a `journal.jsonl` alongside `agent-*.jsonl` transcripts to
/// record subagent workflow orchestration (spawn/verdict/result events). It shares
/// the `.jsonl` extension and lives under the recursively-scanned project dir, so
/// the dir-walk discovers it — but it is metadata, NOT a message transcript, and
/// must never be ingested as usage. Its lines carry `type: "started"`/`"result"`
/// (not `user`/`assistant`) so they currently parse to zero usage, but we drop it
/// explicitly so a future journal schema can't silently leak token-like fields.
fn is_workflow_journal(path: &Path) -> bool {
    if path.file_name().and_then(|n| n.to_str()) != Some("journal.jsonl") {
        return false;
    }
    path.ancestors()
        .any(|ancestor| ancestor.file_name().and_then(|n| n.to_str()) == Some("subagents"))
}

/// Locate the parent main-session JSONL for a sidechain transcript.
///
/// Nested layout: `.../projects/<key>/<session>/subagents/agent-X.jsonl`
///   → parent at `.../projects/<key>/<session>.jsonl`
/// Deep nested layout (workflows): `.../projects/<key>/<session>/subagents/workflows/<wf>/agent-X.jsonl`
///   → parent at `.../projects/<key>/<session>.jsonl`
/// Flat layout: `.../projects/<key>/agent-X.jsonl`
///   → parent at `.../projects/<key>/<session-id>.jsonl`
fn parent_session_paths(sidechain_path: &Path, parent_session_id: &str) -> Vec<PathBuf> {
    let parent_filename = format!("{}.jsonl", parent_session_id);
    let mut candidates = Vec::with_capacity(2);

    // Nested layout: locate the `subagents` directory anywhere in the ancestry.
    // The session dir is its parent and the project dir its grandparent, so the
    // parent session file sits at `<project>/<session>.jsonl`. Anchoring on the
    // `subagents` marker (rather than a fixed depth) handles both the shallow
    // `subagents/agent-X.jsonl` and the deeper `subagents/workflows/<wf>/agent-X.jsonl`.
    for ancestor in sidechain_path.ancestors() {
        if ancestor.file_name().and_then(|n| n.to_str()) == Some("subagents") {
            if let Some(project_dir) = ancestor.parent().and_then(|d| d.parent()) {
                candidates.push(project_dir.join(&parent_filename));
            }
            break;
        }
    }

    // Flat layout, and the existing nested-layout fallback: parent dir is one
    // level up. Preserve this as the lower-priority candidate when nested.
    if let Some(parent_dir) = sidechain_path.parent() {
        let candidate = parent_dir.join(parent_filename);
        if !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    }
    candidates
}

fn find_parent_session_path(sidechain_path: &Path, parent_session_id: &str) -> Option<PathBuf> {
    parent_session_paths(sidechain_path, parent_session_id)
        .into_iter()
        .find(|path| path.exists())
}

/// How far the parent probe reads before giving up. A sidechain transcript's
/// first row is already a sidechain row in practice, so the probe stops almost
/// immediately; this cap only prevents a mislabeled or corrupt file that
/// matches the `agent-*` / `subagents/` layout but carries no sidechain row
/// from triggering a whole-file read on every warm cache validation.
const PARENT_PROBE_MAX_BYTES: u64 = 8 * 1024 * 1024;

// Per-thread call counter for the fingerprint tests: they assert that a warm
// check does not probe a parent again.
#[cfg(test)]
thread_local! {
    pub(crate) static PARENT_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Resolve the parent transcript that can influence a sidechain's cached agent
/// attribution. The probe follows the parser until its first parseable
/// sidechain row, then returns every candidate in parser precedence order.
/// Missing candidates are retained so their later appearance invalidates the
/// cache. The fingerprint asks for them only when the `.meta.json` tier cannot
/// name the subagent.
pub(crate) fn parent_session_paths_for_cache(sidechain_path: &Path) -> Vec<PathBuf> {
    #[cfg(test)]
    PARENT_PROBES.with(|probes| probes.set(probes.get() + 1));
    parent_session_paths_for_cache_bounded(sidechain_path, PARENT_PROBE_MAX_BYTES)
}

/// Cap-parameterized core of [`parent_session_paths_for_cache`]. The current
/// line is always read and parsed in full, so a marker on the first row is
/// found regardless of `max_probe_bytes`; the cap only bounds how many *later*
/// rows a marker-less file is scanned for before the probe gives up.
fn parent_session_paths_for_cache_bounded(
    sidechain_path: &Path,
    max_probe_bytes: u64,
) -> Vec<PathBuf> {
    if is_workflow_journal(sidechain_path) {
        return Vec::new();
    }
    let likely_nested = sidechain_path
        .ancestors()
        .any(|ancestor| ancestor.file_name().and_then(|name| name.to_str()) == Some("subagents"));
    let likely_flat = sidechain_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .is_some_and(|stem| stem.starts_with("agent-"));
    if !likely_nested && !likely_flat {
        return Vec::new();
    }

    let Ok(file) = std::fs::File::open(sidechain_path) else {
        return Vec::new();
    };
    let mut reader = BufReader::new(file);
    let mut consumed: u64 = 0;
    let mut line = String::new();
    loop {
        line.clear();
        let read = match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(read) => read,
            Err(_) => break,
        };
        consumed = consumed.saturating_add(read as u64);
        if let Ok(entry) = serde_json::from_str::<ClaudeEntry>(line.trim_end()) {
            if entry.is_sidechain {
                if let Some(parent_session_id) = entry
                    .session_id
                    .as_deref()
                    .filter(|session_id| !session_id.trim().is_empty())
                {
                    return parent_session_paths(sidechain_path, parent_session_id);
                }
            }
        }
        if consumed >= max_probe_bytes {
            break;
        }
    }

    Vec::new()
}

/// Scan a parent session JSONL to recover `subagent_type` for a given `agent_id`.
///
/// The parent session contains:
/// - Assistant messages with `tool_use` blocks (`name: "Agent"`, `input.subagent_type`)
/// - User messages with `tool_result` blocks whose text contains `agentId: <hex>`
///
/// We join on `tool_use_id` to map `agentId → subagent_type`.
fn lookup_subagent_type_in_parent(
    parent_path: &Path,
    target_agent_id: &str,
    parent_cache: &mut ParentSubagentTypeCache,
) -> Option<String> {
    if !parent_cache.contains_key(parent_path) {
        parent_cache.insert(
            parent_path.to_path_buf(),
            build_parent_subagent_type_lookup(parent_path)?,
        );
    }

    parent_cache
        .get(parent_path)
        .and_then(|lookup| lookup.get(target_agent_id).cloned())
}

fn build_parent_subagent_type_lookup(parent_path: &Path) -> Option<HashMap<String, String>> {
    let file = std::fs::File::open(parent_path).ok()?;
    let reader = BufReader::new(file);

    // tool_use.id → subagent_type
    let mut tool_use_types: HashMap<String, String> = HashMap::new();
    // tool_use_id → agentId (from tool_result text)
    let mut agent_id_links: HashMap<String, String> = HashMap::new();

    for line in crate::sessions::utils::readable_lines(reader) {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Quick pre-filter: skip lines that can't contain what we need
        let has_subagent_type = trimmed.contains("subagent_type");
        let has_agent_id_text = trimmed.contains("agentId:");
        if !has_subagent_type && !has_agent_id_text {
            continue;
        }

        let value: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => continue,
        };

        let content = match value
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_array())
        {
            Some(arr) => arr,
            None => continue,
        };

        for block in content {
            let block_type = block.get("type").and_then(|t| t.as_str()).unwrap_or("");

            match block_type {
                "tool_use" if has_subagent_type => {
                    if let (Some(id), Some(subagent_type)) = (
                        block.get("id").and_then(|i| i.as_str()),
                        block
                            .get("input")
                            .and_then(|inp| inp.get("subagent_type"))
                            .and_then(|s| s.as_str()),
                    ) {
                        tool_use_types.insert(id.to_string(), subagent_type.to_string());
                    }
                }
                "tool_result" if has_agent_id_text => {
                    let tool_use_id = match block.get("tool_use_id").and_then(|i| i.as_str()) {
                        Some(id) => id.to_string(),
                        None => continue,
                    };
                    // Walk content blocks looking for "agentId: <hex>" in text
                    let result_content = match block.get("content").and_then(|c| c.as_array()) {
                        Some(arr) => arr,
                        None => continue,
                    };
                    for cb in result_content {
                        if let Some(text) = cb.get("text").and_then(|t| t.as_str()) {
                            if let Some(aid) = extract_agent_id_from_text(text) {
                                agent_id_links.insert(tool_use_id.clone(), aid);
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut subagent_types = HashMap::new();
    for (tool_use_id, agent_id) in &agent_id_links {
        if let Some(subagent_type) = tool_use_types.get(tool_use_id) {
            subagent_types.insert(agent_id.clone(), subagent_type.clone());
        }
    }

    Some(subagent_types)
}

fn sidechain_agent_id_from_stem(stem: &str) -> Option<String> {
    let agent_stem = stem.strip_prefix("agent-")?;
    if !agent_stem.contains('-') {
        return Some(agent_stem.to_string());
    }

    let trailing_segment = agent_stem.rsplit('-').next()?;
    if trailing_segment.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(trailing_segment.to_string())
    } else {
        Some(agent_stem.to_string())
    }
}

/// Extract the `agentId` hex string from a tool_result text block.
/// Matches the pattern `agentId: <alphanumeric>` written by Claude Code's Agent tool.
fn extract_agent_id_from_text(text: &str) -> Option<String> {
    let marker = "agentId: ";
    let pos = text.find(marker)?;
    let start = pos + marker.len();
    let rest = &text[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_alphanumeric())
        .unwrap_or(rest.len());
    if end > 0 {
        Some(rest[..end].to_string())
    } else {
        None
    }
}

/// Parse a Claude Code JSONL file
pub fn parse_claude_file(path: &Path) -> Vec<UnifiedMessage> {
    let home_dir = dirs::home_dir();
    parse_claude_file_with_home(path, home_dir.as_deref())
}

pub fn parse_claude_file_with_home(path: &Path, home_dir: Option<&Path>) -> Vec<UnifiedMessage> {
    let mut parent_cache = ParentSubagentTypeCache::new();
    parse_claude_file_with_cache_and_home(path, &mut parent_cache, home_dir)
}

pub fn parse_claude_file_with_cache(
    path: &Path,
    parent_cache: &mut ParentSubagentTypeCache,
) -> Vec<UnifiedMessage> {
    let home_dir = dirs::home_dir();
    parse_claude_file_with_cache_and_home(path, parent_cache, home_dir.as_deref())
}

/// Test seam: how many times each path was parsed, so a test can tell a warm
/// cache hit (no parse) from a re-parse. Keyed by path because lanes parse on
/// worker threads and other tests run in parallel.
#[cfg(test)]
static PARSE_CALLS: std::sync::Mutex<Option<HashMap<PathBuf, usize>>> = std::sync::Mutex::new(None);

#[cfg(test)]
fn note_parse_for_test(path: &Path) {
    *PARSE_CALLS
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .entry(path.to_path_buf())
        .or_default() += 1;
}

#[cfg(test)]
pub(crate) fn parse_calls_for_test(path: &Path) -> usize {
    PARSE_CALLS
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|calls| calls.get(path).copied())
        .unwrap_or(0)
}

pub fn parse_claude_file_with_cache_and_home(
    path: &Path,
    parent_cache: &mut ParentSubagentTypeCache,
    home_dir: Option<&Path>,
) -> Vec<UnifiedMessage> {
    parse_claude_file_internal(path, parent_cache, home_dir, false).messages
}

/// One parse of a transcript, plus the point a later parse can continue from
/// if the file only grows in the meantime (upstream #1461).
pub(crate) struct ClaudeParse {
    pub messages: Vec<UnifiedMessage>,
    pub checkpoint: Option<ClaudeCheckpoint>,
    /// A read or open error ended the parse early. `messages` are the complete
    /// lines parsed before the error (a partially read line is dropped), not
    /// the file's whole truth, so the caller must not cache them.
    pub read_failed: bool,
}

/// Where a parse stopped, and enough to prove a later parse may continue from
/// there instead of byte 0. A resume is only sound if the bytes before
/// `consumed_offset` are the bytes this parse read (`prefix_sha256`) and the
/// messages handed back with it are the ones it produced (`message_digest`).
/// Everything else the loop carries from line to line is in `state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ClaudeCheckpoint {
    client_id: String,
    metadata_provider_hint: Option<String>,
    consumed_offset: u64,
    prefix_sha256: [u8; 32],
    message_count: usize,
    message_digest: [u8; 32],
    /// Digest of every other resume-relevant field: shards carry no checksum,
    /// so a valid-looking mutation of parser state must make the checkpoint
    /// unusable rather than alter appended rows.
    integrity_digest: [u8; 32],
    /// `cache_write_1h` values the end-of-file clamp lowered, by message
    /// index. A streamed duplicate after the checkpoint merges against the
    /// unclamped value, exactly as in a full parse.
    unclamped_cache_write_1h: Vec<(usize, i64)>,
    state: ClaudeParseState,
}

/// The parse loop's line-to-line state, minus the dedup index, which is
/// rebuilt from the messages (`claude_dedup_index`). The fork has no
/// `suppress_unattributed_tool_results`: it drops `<synthetic>` outright.
/// `split_reporting_dedup_keys` is the S1a stated-input rule's state.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct ClaudeParseState {
    session_id: String,
    provider_confidences: Vec<u8>,
    split_reporting_dedup_keys: HashSet<String>,
    pending_turn_start: bool,
    pending_request_start_timestamp_ms: Option<i64>,
    last_model: Option<String>,
    last_provider_hint: Option<String>,
    sidechain_agent: Option<String>,
    sidechain_detected: bool,
}

impl ClaudeCheckpoint {
    fn computed_integrity_digest(&self) -> Option<[u8; 32]> {
        // HashSet iteration is randomized, so canonicalize before hashing.
        let mut split_keys = self
            .state
            .split_reporting_dedup_keys
            .iter()
            .collect::<Vec<_>>();
        split_keys.sort_unstable();
        let state = (
            &self.state.session_id,
            &self.state.provider_confidences,
            split_keys,
            self.state.pending_turn_start,
            self.state.pending_request_start_timestamp_ms,
            &self.state.last_model,
            &self.state.last_provider_hint,
            &self.state.sidechain_agent,
            self.state.sidechain_detected,
        );
        let bytes = bincode::serialize(&(
            &self.client_id,
            &self.metadata_provider_hint,
            self.consumed_offset,
            self.prefix_sha256,
            self.message_count,
            self.message_digest,
            &self.unclamped_cache_write_1h,
            state,
        ))
        .ok()?;
        Some(Sha256::digest(bytes).into())
    }

    /// Layout tag of the bytes a shard stores for a checkpoint. A future
    /// change to the checkpoint's fields bumps it, and old bytes then decode to
    /// `None` -- the entry loses its resume point and nothing else.
    const WIRE_VERSION: u8 = 1;

    pub(crate) fn encode(&self) -> Option<Vec<u8>> {
        let mut bytes = vec![Self::WIRE_VERSION];
        bincode::serialize_into(&mut bytes, self).ok()?;
        Some(bytes)
    }

    /// `None` for a foreign layout, undecodable bytes or a checkpoint that
    /// fails its integrity digest.
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let (&version, body) = bytes.split_first()?;
        if version != Self::WIRE_VERSION {
            return None;
        }
        let checkpoint: Self = bincode::deserialize(body).ok()?;
        checkpoint.has_valid_integrity().then_some(checkpoint)
    }

    pub(crate) fn has_valid_integrity(&self) -> bool {
        self.computed_integrity_digest()
            .is_some_and(|digest| digest == self.integrity_digest)
    }

    #[cfg(all(test, target_arch = "aarch64", target_os = "macos"))]
    pub(crate) fn corrupt_state_for_test(&mut self) {
        self.state.pending_turn_start = !self.state.pending_turn_start;
    }
}

/// What a transcript's path and environment decide, independently of content.
struct ClaudeFileContext {
    workspace_key: Option<String>,
    workspace_label: Option<String>,
    client_id: String,
    metadata_provider_hint: Option<String>,
    file_session_id: String,
    fallback_timestamp: i64,
    /// A `.json` transcript may be a headless document rather than JSONL,
    /// which depends on the whole file, so it never checkpoints.
    is_json: bool,
}

impl ClaudeFileContext {
    fn new(path: &Path, home_dir: Option<&Path>) -> Self {
        let (workspace_key, workspace_label) = claude_workspace_from_path(path);
        let cc_mirror_metadata = cc_mirror_variant_metadata_from_path(path, home_dir);
        let client_id = cc_mirror_metadata
            .as_ref()
            .map(CcMirrorVariantMetadata::client_id)
            .unwrap_or_else(|| "claude".to_string());
        let metadata_provider_hint = cc_mirror_metadata.and_then(|metadata| metadata.provider_id);
        Self {
            workspace_key,
            workspace_label,
            client_id,
            metadata_provider_hint,
            file_session_id: path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string(),
            fallback_timestamp: file_modified_timestamp_ms(path),
            is_json: path.extension().and_then(|s| s.to_str()) == Some("json"),
        }
    }
}

/// Where `parse_claude_lines` starts: byte 0 with nothing parsed, or a
/// verified checkpoint with the messages produced before it.
struct ClaudeParseStart {
    /// `None` keeps the ordinary non-resumable parser off checkpoint work.
    prefix_hasher: Option<Sha256>,
    consumed_offset: u64,
    messages: Vec<UnifiedMessage>,
    state: ClaudeParseState,
}

const CLAUDE_READ_BUFFER_BYTES: usize = 64 * 1024;

/// Checkpoints (and so resume) exist only on macOS arm64, the one target
/// measured: with sha2's `asm` feature (see Cargo.toml) the whole-prefix hash of
/// a 361 MB transcript takes 131 ms against 672 ms for the portable backend,
/// which is slower than parsing the same bytes. Every other target, x86_64
/// included, does not hash the transcript prefix, takes no checkpoint and
/// never resumes. It still verifies the integrity digest of checkpoint bytes
/// it loads from a shard a macOS arm64 build wrote into a shared cache
/// (`ClaudeCheckpoint::decode` is ungated); UPSTREAM.md has the details. What
/// changes on every target is read-error handling: a read or open error ends
/// the parse, which is then neither cached nor retained (`read_failed`).
pub(crate) const CLAUDE_CHECKPOINTS: bool = cfg!(all(target_arch = "aarch64", target_os = "macos"));

/// Opens a transcript; the test seam can make it fail (`ReadFault::Open`).
fn open_transcript(path: &Path) -> std::io::Result<crate::source_health::SourceFile> {
    #[cfg(test)]
    if let Some(ReadFault::Open) = read_fault_for_test(path) {
        let error = std::io::Error::other("injected open error");
        crate::source_health::note_io(&error);
        return Err(error);
    }
    crate::source_health::open(path)
}

/// Test seam: make the parse of `path` fail to open, or fail every read after
/// some bytes (of the whole file for a full parse, of the part after the
/// checkpoint for a resume).
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum ReadFault {
    Open,
    ReadsAfter(u64),
}

#[cfg(test)]
static READ_FAULTS: std::sync::Mutex<Option<HashMap<PathBuf, ReadFault>>> =
    std::sync::Mutex::new(None);

#[cfg(test)]
pub(crate) fn set_read_fault_for_test(path: &Path, fault: Option<ReadFault>) {
    let mut faults = READ_FAULTS.lock().unwrap();
    let faults = faults.get_or_insert_with(HashMap::new);
    match fault {
        Some(fault) => faults.insert(path.to_path_buf(), fault),
        None => faults.remove(path),
    };
}

#[cfg(test)]
fn read_fault_for_test(path: &Path) -> Option<ReadFault> {
    READ_FAULTS.lock().unwrap().as_ref()?.get(path).copied()
}

/// Yields at most `remaining` bytes of `inner`, then fails reads. The failures
/// are finite (then EOF) so a parser that keeps retrying ends with a wrong
/// result instead of hanging the suite; the always-failing case is covered by
/// a bounded test of its own.
#[cfg(test)]
struct FailAfter<R> {
    inner: R,
    remaining: u64,
    failures_left: u32,
}

#[cfg(test)]
impl<R> FailAfter<R> {
    fn new(inner: R, remaining: u64) -> Self {
        Self {
            inner,
            remaining,
            failures_left: 1000,
        }
    }
}

#[cfg(test)]
impl<R: std::io::Read> std::io::Read for FailAfter<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.remaining == 0 {
            if self.failures_left == 0 {
                return Ok(0);
            }
            self.failures_left -= 1;
            return Err(std::io::Error::other("injected read error"));
        }
        let limit = buf
            .len()
            .min(usize::try_from(self.remaining).unwrap_or(usize::MAX));
        let read = self.inner.read(&mut buf[..limit])?;
        self.remaining -= read as u64;
        Ok(read)
    }
}

/// Parse a transcript from its first byte, ending in a checkpoint when one is
/// safe to take.
pub(crate) fn parse_claude_file_with_checkpoint(
    path: &Path,
    home_dir: Option<&Path>,
) -> ClaudeParse {
    let mut parent_cache = ParentSubagentTypeCache::new();
    parse_claude_file_internal(path, &mut parent_cache, home_dir, true)
}

/// Continue a transcript's parse from `checkpoint`, given the messages the
/// checkpointed parse produced (the first `message_count` of
/// `cached_messages`; retained history after them is ignored).
///
/// Returns `None` whenever the result could differ from a full parse: the
/// file did not grow past the checkpoint, its bytes before the checkpoint
/// changed, the cached messages are not the ones the checkpoint was taken
/// with, or the path now resolves to a different client. The caller then
/// parses the whole file.
pub(crate) fn resume_claude_file(
    path: &Path,
    home_dir: Option<&Path>,
    checkpoint: &ClaudeCheckpoint,
    cached_messages: &[UnifiedMessage],
) -> Option<ClaudeParse> {
    if !CLAUDE_CHECKPOINTS || is_workflow_journal(path) {
        return None;
    }
    let context = ClaudeFileContext::new(path, home_dir);
    if context.is_json
        || context.client_id != checkpoint.client_id
        || context.metadata_provider_hint != checkpoint.metadata_provider_hint
        || !checkpoint.has_valid_integrity()
        || checkpoint.state.provider_confidences.len() != checkpoint.message_count
    {
        return None;
    }

    let file = open_transcript(path).ok()?;
    if file.metadata().ok()?.len() <= checkpoint.consumed_offset {
        return None;
    }

    let mut messages = cached_messages.get(..checkpoint.message_count)?.to_vec();
    if claude_message_digest(&messages)? != checkpoint.message_digest {
        return None;
    }
    for &(index, cache_write_1h) in &checkpoint.unclamped_cache_write_1h {
        messages.get_mut(index)?.tokens.cache_write_1h = cache_write_1h;
    }

    let mut reader = BufReader::with_capacity(CLAUDE_READ_BUFFER_BYTES, file);
    let mut prefix_hasher = Sha256::new();
    let mut remaining = checkpoint.consumed_offset;
    while remaining > 0 {
        let chunk = reader.fill_buf().ok()?;
        if chunk.is_empty() {
            return None;
        }
        let take = chunk
            .len()
            .min(usize::try_from(remaining).unwrap_or(usize::MAX));
        prefix_hasher.update(&chunk[..take]);
        reader.consume(take);
        remaining -= take as u64;
    }
    if prefix_hasher.clone().finalize()[..] != checkpoint.prefix_sha256[..] {
        return None;
    }
    // `date` is local-time and was derived when the prefix was first parsed,
    // possibly under another time zone. Re-derive it, as a cold parse and the
    // cache-hit path do (the digest covers the cached form). Only a resume
    // that will go ahead pays for the walk.
    for message in &mut messages {
        message.refresh_derived_fields();
    }

    let mut parent_cache = ParentSubagentTypeCache::new();
    let start = ClaudeParseStart {
        prefix_hasher: Some(prefix_hasher),
        consumed_offset: checkpoint.consumed_offset,
        messages,
        state: checkpoint.state.clone(),
    };
    #[cfg(test)]
    if let Some(ReadFault::ReadsAfter(after_bytes)) = read_fault_for_test(path) {
        let reader = BufReader::new(FailAfter::new(reader, after_bytes));
        return Some(parse_claude_lines(
            path,
            &context,
            reader,
            start,
            &mut parent_cache,
        ));
    }
    Some(parse_claude_lines(
        path,
        &context,
        reader,
        start,
        &mut parent_cache,
    ))
}

fn parse_claude_file_internal(
    path: &Path,
    parent_cache: &mut ParentSubagentTypeCache,
    home_dir: Option<&Path>,
    capture_checkpoint: bool,
) -> ClaudeParse {
    let no_messages = || ClaudeParse {
        messages: Vec::new(),
        checkpoint: None,
        read_failed: false,
    };
    // Workflow orchestration journals are metadata, not transcripts — never ingest.
    if is_workflow_journal(path) {
        return no_messages();
    }
    #[cfg(test)]
    note_parse_for_test(path);

    let context = ClaudeFileContext::new(path, home_dir);

    if context.is_json {
        let json_messages = parse_claude_headless_json(
            path,
            &context.file_session_id,
            context.fallback_timestamp,
            context.workspace_key.clone(),
            context.workspace_label.clone(),
            &context.client_id,
            context.metadata_provider_hint.as_deref(),
        );
        if !json_messages.is_empty() {
            return ClaudeParse {
                messages: json_messages,
                checkpoint: None,
                read_failed: false,
            };
        }
    }

    #[cfg(test)]
    let injected = read_fault_for_test(path);
    // An open that fails is not an empty file: do not let it cache as one.
    let Ok(file) = open_transcript(path) else {
        return ClaudeParse {
            read_failed: true,
            ..no_messages()
        };
    };

    let reader = BufReader::with_capacity(CLAUDE_READ_BUFFER_BYTES, file);
    let start = ClaudeParseStart {
        prefix_hasher: (capture_checkpoint && CLAUDE_CHECKPOINTS).then(Sha256::new),
        consumed_offset: 0,
        messages: Vec::with_capacity(64),
        state: ClaudeParseState {
            session_id: context.file_session_id.clone(),
            provider_confidences: Vec::with_capacity(64),
            ..ClaudeParseState::default()
        },
    };
    #[cfg(test)]
    if let Some(ReadFault::ReadsAfter(after_bytes)) = injected {
        let reader = BufReader::new(FailAfter::new(reader, after_bytes));
        return parse_claude_lines(path, &context, reader, start, parent_cache);
    }
    parse_claude_lines(path, &context, reader, start, parent_cache)
}

/// Maps each dedup key to the index of its first message, as the parse loop
/// built it: every keyed message the loop pushes registers its key first.
fn claude_dedup_index(messages: &[UnifiedMessage]) -> HashMap<String, usize> {
    let mut index = HashMap::with_capacity(messages.len());
    for (position, message) in messages.iter().enumerate() {
        if let Some(key) = message.dedup_key.as_ref() {
            index.entry(key.clone()).or_insert(position);
        }
    }
    index
}

fn claude_message_digest(messages: &[UnifiedMessage]) -> Option<[u8; 32]> {
    let mut hasher = Sha256::new();
    let mut bytes = Vec::new();
    for message in messages {
        bytes.clear();
        bincode::serialize_into(&mut bytes, message).ok()?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    Some(hasher.finalize().into())
}

fn parse_claude_lines<R: BufRead>(
    path: &Path,
    context: &ClaudeFileContext,
    mut reader: R,
    start: ClaudeParseStart,
    parent_cache: &mut ParentSubagentTypeCache,
) -> ClaudeParse {
    let client_id = &context.client_id;
    let metadata_provider_hint = context.metadata_provider_hint.as_deref();
    let workspace_key = &context.workspace_key;
    let workspace_label = &context.workspace_label;
    let fallback_timestamp = context.fallback_timestamp;

    let ClaudeParseStart {
        mut prefix_hasher,
        mut consumed_offset,
        mut messages,
        state,
    } = start;
    let ClaudeParseState {
        mut session_id,
        mut provider_confidences,
        mut split_reporting_dedup_keys,
        mut pending_turn_start,
        mut pending_request_start_timestamp_ms,
        mut last_model,
        mut last_provider_hint,
        mut sidechain_agent,
        mut sidechain_detected,
    } = state;
    // `processed_hashes` maps dedup_key to the index in `messages` of the first occurrence.
    // CC's streaming API writes the same messageId:requestId multiple times as the
    // response streams in; later entries often carry more complete token counts.
    // We merge duplicates using per-field max to always keep the highest value seen
    // for each token type, ensuring we capture the most complete record.
    //
    // `split_reporting_dedup_keys` holds the dedup keys whose stored `input` came
    // from a usage object that reports the prompt/caching split, and is therefore
    // safe to max against. See `merge_claude_duplicate`.
    //
    // `pending_turn_start` tracks whether the previous entry was a user message,
    // so the next assistant message can be marked as a turn start.
    //
    // Sidechain detection state is resolved lazily on the first parseable entry.
    let mut processed_hashes = claude_dedup_index(&messages);
    let mut headless_state = ClaudeHeadlessState::default();
    let mut buffer = Vec::with_capacity(4096);
    let mut raw_line = Vec::with_capacity(4096);
    // The file's last byte, once read, decides whether the final line was
    // complete. A resume starts right after a newline.
    let mut ends_with_newline = consumed_offset > 0;
    // Set once anything read so far depends on more than the bytes before the
    // current offset: a message stamped with the file's mtime (which moves as
    // the file grows), a headless message, or a read error.
    let mut checkpoint_blocked = context.is_json;
    let mut read_failed = false;

    loop {
        shrink_vec_if_oversized(&mut raw_line);
        shrink_vec_if_oversized(&mut buffer);
        raw_line.clear();
        match reader.read_until(b'\n', &mut raw_line) {
            Ok(0) => break,
            Ok(read) => {
                if let Some(prefix_hasher) = prefix_hasher.as_mut() {
                    prefix_hasher.update(&raw_line);
                }
                consumed_offset += read as u64;
                ends_with_newline = raw_line.last() == Some(&b'\n');
            }
            Err(error) => {
                crate::source_health::note_io(&error);
                // A persistent error (EIO) would never reach `Ok(0)`: keep what
                // was parsed so far and stop. The caller must not cache it.
                checkpoint_blocked = true;
                read_failed = true;
                break;
            }
        }
        // A line that is not UTF-8 is skipped, as `BufRead::lines` would.
        let (trim_start, trim_end, may_have_tool_tokens, may_be_headless, human_turn) = {
            let Ok(line) = std::str::from_utf8(&raw_line) else {
                continue;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if sidechain_detected && !claude_line_may_carry_usage_or_turn(trimmed) {
                continue;
            }
            let trim_start = line.len() - line.trim_start().len();
            let trim_end = line.trim_end().len();
            let human_turn = (trimmed.contains("\"user\"") || trimmed.contains("\\u"))
                && is_human_turn(trimmed);
            (
                trim_start,
                trim_end,
                claude_line_may_carry_explicit_tool_tokens(trimmed),
                claude_line_may_be_headless(trimmed),
                human_turn,
            )
        };

        let mut handled = false;
        // Parse directly in place on `raw_line` (zero extra copy) unless a
        // fallback path (`extract_claude_tool_result_message` or
        // `process_claude_headless_line`) may still need the unmutated UTF-8
        // slice after `simd_json::from_slice`.
        let keep_raw_line = may_have_tool_tokens || may_be_headless;
        let parsed_entry = if keep_raw_line {
            buffer.clear();
            buffer.extend_from_slice(&raw_line[trim_start..trim_end]);
            simd_json::from_slice::<ClaudeEntry>(&mut buffer)
        } else {
            simd_json::from_slice::<ClaudeEntry>(&mut raw_line[trim_start..trim_end])
        };
        if let Ok(entry) = parsed_entry {
            // Detect sidechain on the first parseable entry (any type).
            // All lines in a subagent file carry isSidechain: true.
            if !sidechain_detected {
                sidechain_detected = true;
                if entry.is_sidechain {
                    // Use parent session ID to fix inflated session counts
                    if let Some(ref parent_id) = entry.session_id {
                        session_id = parent_id.clone();
                    }
                    sidechain_agent = Some(resolve_subagent_name(
                        path,
                        entry.session_id.as_deref(),
                        entry.agent_id.as_deref(),
                        parent_cache,
                    ));
                }
            }

            if entry.entry_type == "user" || entry.entry_type == "tool_result" {
                let tool_result_message = if may_have_tool_tokens {
                    let trimmed = std::str::from_utf8(&raw_line[trim_start..trim_end])
                        .expect("raw_line slice already validated as UTF-8");
                    extract_claude_tool_result_message(
                        trimmed,
                        ClaudeToolResultContext {
                            entry: &entry,
                            last_model: last_model.as_deref(),
                            last_provider_hint: last_provider_hint.as_deref(),
                            client_id,
                            default_provider_hint: metadata_provider_hint,
                            session_id: &session_id,
                            fallback_timestamp,
                            workspace_key: workspace_key.clone(),
                            workspace_label: workspace_label.clone(),
                            sidechain_agent: sidechain_agent.clone(),
                            allow_char_estimate: false,
                        },
                    )
                } else {
                    None
                };

                let entry_timestamp_ms = parse_claude_entry_timestamp(entry.timestamp.as_deref());
                // Without the entry's own timestamp the result may be stamped
                // with the file's mtime.
                if tool_result_message.is_some() && entry_timestamp_ms.is_none() {
                    checkpoint_blocked = true;
                }

                if let Some(timestamp_ms) = entry_timestamp_ms {
                    pending_request_start_timestamp_ms = Some(timestamp_ms);
                }

                if entry.entry_type == "user" && human_turn {
                    pending_turn_start = true;
                }

                if let Some(tool_message) = tool_result_message {
                    if let Some(ref dedup_key) = tool_message.dedup_key {
                        if let Some(&existing_idx) = processed_hashes.get(dedup_key) {
                            merge_claude_tool_result_duplicate(
                                &mut messages[existing_idx],
                                tool_message.tokens.input,
                                tool_message.timestamp,
                            );
                            continue;
                        }
                        processed_hashes.insert(dedup_key.clone(), messages.len());
                    }
                    let provider_confidence =
                        stored_claude_provider_confidence(&tool_message.provider_id);
                    messages.push(tool_message);
                    provider_confidences.push(provider_confidence);
                }
                continue;
            }

            // Only process assistant messages with usage data
            if entry.entry_type == "assistant" {
                let message = match entry.message {
                    Some(m) => m,
                    None => continue,
                };

                if let Some(model) = message.model.as_deref() {
                    last_model = Some(model.to_string());
                    last_provider_hint = message
                        .provider_id
                        .as_deref()
                        .or(entry.provider_id.as_deref())
                        .map(str::to_string);
                }

                let usage = match message.usage {
                    Some(u) => u,
                    None => continue,
                };

                let duplicate_provider_choice = claude_provider_choice_from_parts(
                    message.model.as_deref(),
                    message
                        .provider_id
                        .as_deref()
                        .or(entry.provider_id.as_deref())
                        .or(metadata_provider_hint),
                );

                // Build dedup key for global deduplication (messageId:requestId composite).
                // For streaming responses, merge using per-field max to capture the most
                // complete token counts across all duplicate entries. Advisor usage may
                // arrive on a later duplicate, so it is processed after the parent is
                // assembled rather than skipping the whole duplicate row.
                let pending_hash = match (&message.id, &entry.request_id) {
                    (Some(msg_id), Some(req_id)) => Some(format!("{msg_id}:{req_id}")),
                    (Some(msg_id), None) => Some(format!("message:{msg_id}")),
                    _ => None,
                };
                let existing_idx = pending_hash
                    .as_ref()
                    .and_then(|hash| processed_hashes.get(hash).copied());
                let parent_idx = if let Some(existing_idx) = existing_idx {
                    let hash = pending_hash.as_ref().unwrap();
                    merge_claude_duplicate(
                        &mut messages[existing_idx],
                        &usage,
                        parse_claude_entry_timestamp(entry.timestamp.as_deref()),
                        split_reporting_dedup_keys.contains(hash),
                    );
                    if usage.reports_cache_split() {
                        split_reporting_dedup_keys.insert(hash.clone());
                    }
                    if let Some(choice) = duplicate_provider_choice {
                        update_claude_provider_id(
                            &mut messages[existing_idx].provider_id,
                            &mut provider_confidences[existing_idx],
                            choice,
                        );
                    }
                    existing_idx
                } else {
                    let raw_model = match message.model {
                        Some(m) => m,
                        None => continue,
                    };
                    if is_synthetic_placeholder_model(&raw_model) {
                        continue;
                    }
                    let provider_choice = claude_provider_choice(
                        &raw_model,
                        message
                            .provider_id
                            .as_deref()
                            .or(entry.provider_id.as_deref())
                            .or(metadata_provider_hint),
                    );
                    let provider_confidence = provider_choice.confidence;
                    let model = canonicalize_claude_model(&raw_model);

                    let parsed_timestamp = parse_claude_entry_timestamp(entry.timestamp.as_deref());
                    if pending_request_start_timestamp_ms.is_none() && parsed_timestamp.is_none() {
                        checkpoint_blocked = true;
                    }
                    let timestamp = pending_request_start_timestamp_ms
                        .unwrap_or_else(|| parsed_timestamp.unwrap_or(fallback_timestamp));
                    let duration_ms =
                        duration_between_ms(pending_request_start_timestamp_ms, parsed_timestamp);

                    // Insert dedup index only after all checks pass, right before push
                    let dedup_key = pending_hash.inspect(|hash| {
                        processed_hashes.insert(hash.clone(), messages.len());
                        if usage.reports_cache_split() {
                            split_reporting_dedup_keys.insert(hash.clone());
                        }
                    });

                    let mut unified = UnifiedMessage::new_with_dedup(
                        client_id.clone(),
                        model,
                        provider_choice.id,
                        session_id.clone(),
                        timestamp,
                        TokenBreakdown {
                            input: usage.input_tokens.unwrap_or(0).max(0),
                            output: usage.output_tokens.unwrap_or(0).max(0),
                            cache_read: usage.cache_read_input_tokens.unwrap_or(0).max(0),
                            cache_write: usage.cache_creation_input_tokens.unwrap_or(0).max(0),
                            reasoning: 0,
                            // Unclamped on purpose: a snapshot whose summed
                            // total is missing while the 1h split is present
                            // would otherwise lose the split before a later
                            // duplicate supplies the total. The invariant is
                            // restored once per file after assembly.
                            cache_write_1h: usage.cache_write_1h_raw(),
                        },
                        0.0,
                        dedup_key,
                    );
                    unified.duration_ms = duration_ms;
                    unified.agent = sidechain_agent.clone();
                    unified.set_workspace(workspace_key.clone(), workspace_label.clone());
                    // Mark the first assistant response after a user message as a turn start
                    if pending_turn_start {
                        unified.is_turn_start = true;
                        pending_turn_start = false;
                    }
                    messages.push(unified);
                    provider_confidences.push(provider_confidence);
                    // Consume the pending request-start timestamp so a back-to-back
                    // assistant message with no intervening user entry doesn't reuse
                    // it and report an inflated duration. Streaming duplicates of
                    // this same message have already been captured in the dedup map
                    // above, so they merge via merge_claude_duplicate without needing
                    // the global pending value again.
                    pending_request_start_timestamp_ms = None;
                    messages.len() - 1
                };

                let advisors = claude_advisor_messages(&usage, &messages[parent_idx]);
                for (mut advisor, advisor_usage) in advisors {
                    let choice = claude_provider_choice(
                        &advisor.model_id,
                        message
                            .provider_id
                            .as_deref()
                            .or(entry.provider_id.as_deref())
                            .or(metadata_provider_hint),
                    );
                    if let Some(ref key) = advisor.dedup_key {
                        if let Some(&index) = processed_hashes.get(key) {
                            // An advisor is supplementary usage, not another timed turn.
                            merge_claude_duplicate(
                                &mut messages[index],
                                &advisor_usage,
                                None,
                                split_reporting_dedup_keys.contains(key),
                            );
                            if advisor_usage.reports_cache_split() {
                                split_reporting_dedup_keys.insert(key.clone());
                            }
                            update_claude_provider_id(
                                &mut messages[index].provider_id,
                                &mut provider_confidences[index],
                                choice,
                            );
                            continue;
                        }
                        processed_hashes.insert(key.clone(), messages.len());
                        if advisor_usage.reports_cache_split() {
                            split_reporting_dedup_keys.insert(key.clone());
                        }
                    }
                    advisor.provider_id = choice.id;
                    messages.push(advisor);
                    provider_confidences.push(choice.confidence);
                }
                handled = true;
            }
        }

        if handled || !may_be_headless {
            continue;
        }

        let trimmed = std::str::from_utf8(&raw_line[trim_start..trim_end])
            .expect("raw_line slice already validated as UTF-8");
        if let Some(message) = process_claude_headless_line(
            trimmed,
            &session_id,
            &mut headless_state,
            fallback_timestamp,
            client_id,
            metadata_provider_hint,
        ) {
            // A headless message may carry the file's mtime as its timestamp.
            checkpoint_blocked = true;
            let mut message = message;
            message.set_workspace(workspace_key.clone(), workspace_label.clone());
            let provider_confidence = stored_claude_provider_confidence(&message.provider_id);
            messages.push(message);
            provider_confidences.push(provider_confidence);
        }
    }

    // A headless stream still open at the end of the file is completed below
    // from whatever it accumulated; the lines after it would change that.
    if headless_state != ClaudeHeadlessState::default() {
        checkpoint_blocked = true;
    }
    if let Some(message) = finalize_headless_state(
        &mut headless_state,
        &session_id,
        fallback_timestamp,
        client_id,
        metadata_provider_hint,
    ) {
        let mut message = message;
        message.set_workspace(workspace_key.clone(), workspace_label.clone());
        let provider_confidence = stored_claude_provider_confidence(&message.provider_id);
        messages.push(message);
        provider_confidences.push(provider_confidence);
    }

    // Duplicate assembly is done, so `cache_write_1h <= cache_write` is
    // restored here (upstream #1376), against the assembled total.
    let mut unclamped_cache_write_1h = Vec::new();
    for (index, message) in messages.iter_mut().enumerate() {
        let clamped =
            clamp_cache_write_1h(message.tokens.cache_write, message.tokens.cache_write_1h);
        if clamped != message.tokens.cache_write_1h {
            unclamped_cache_write_1h.push((index, message.tokens.cache_write_1h));
        }
        message.tokens.cache_write_1h = clamped;
    }

    // A last line without its newline may still be being written, so only a
    // parse that ended on a complete line can be continued.
    let checkpoint = if checkpoint_blocked || !ends_with_newline {
        None
    } else {
        prefix_hasher.and_then(|prefix_hasher| {
            let message_digest = claude_message_digest(&messages)?;
            let mut checkpoint = ClaudeCheckpoint {
                client_id: client_id.clone(),
                metadata_provider_hint: context.metadata_provider_hint.clone(),
                consumed_offset,
                prefix_sha256: prefix_hasher.finalize().into(),
                message_count: messages.len(),
                message_digest,
                integrity_digest: [0; 32],
                unclamped_cache_write_1h,
                state: ClaudeParseState {
                    session_id,
                    provider_confidences,
                    split_reporting_dedup_keys,
                    pending_turn_start,
                    pending_request_start_timestamp_ms,
                    last_model,
                    last_provider_hint,
                    sidechain_agent,
                    sidechain_detected,
                },
            };
            checkpoint.integrity_digest = checkpoint.computed_integrity_digest()?;
            Some(checkpoint)
        })
    };

    ClaudeParse {
        messages,
        checkpoint,
        read_failed,
    }
}

// Top-level usage already sums the main-model iterations, excluding advisors.
// Each advisor keeps its position in the original array so repeated snapshots
// and forked transcripts identify the same call, including same-model advisors.
fn claude_advisor_messages(
    usage: &ClaudeUsage,
    parent: &UnifiedMessage,
) -> Vec<(UnifiedMessage, ClaudeUsage)> {
    let Some(iterations) = usage.iterations.as_ref().and_then(Value::as_array) else {
        return Vec::new();
    };
    iterations
        .iter()
        .enumerate()
        .filter_map(|(index, iteration)| {
            if iteration.get("type").and_then(Value::as_str) != Some("advisor_message") {
                return None;
            }
            let model = iteration.get("model").and_then(Value::as_str)?;
            if model.trim().is_empty() || is_synthetic_placeholder_model(model) {
                return None;
            }
            // A malformed optional iteration must not discard the parent's usage.
            let usage: ClaudeUsage = serde_json::from_value(iteration.clone()).ok()?;
            let mut advisor = UnifiedMessage::new_with_dedup(
                parent.client.clone(),
                canonicalize_claude_model(model),
                parent.provider_id.clone(),
                parent.session_id.clone(),
                parent.timestamp,
                TokenBreakdown {
                    input: usage.input_tokens.unwrap_or(0).max(0),
                    output: usage.output_tokens.unwrap_or(0).max(0),
                    cache_read: usage.cache_read_input_tokens.unwrap_or(0).max(0),
                    cache_write: usage.cache_creation_input_tokens.unwrap_or(0).max(0),
                    reasoning: 0,
                    cache_write_1h: usage.cache_write_1h_raw(),
                },
                0.0,
                parent
                    .dedup_key
                    .as_ref()
                    .map(|key| format!("{key}:advisor:{index}")),
            );
            advisor.message_count = 0;
            advisor.agent.clone_from(&parent.agent);
            advisor.set_workspace(parent.workspace_key.clone(), parent.workspace_label.clone());
            Some((advisor, usage))
        })
        .collect()
}

fn claude_workspace_from_path(path: &Path) -> (Option<String>, Option<String>) {
    let components: Vec<String> = path
        .components()
        .map(|component| component.as_os_str().to_string_lossy().to_string())
        .collect();

    for window in components.windows(3) {
        if window[0] == ".claude" && window[1] == "projects" {
            let key = normalize_workspace_key(&window[2]);
            let label = key.as_deref().and_then(workspace_label_from_key);
            return (key, label);
        }
    }

    for window in components.windows(5) {
        if window[0] == ".cc-mirror" && window[2] == "config" && window[3] == "projects" {
            let key = normalize_workspace_key(&window[4]);
            let label = key.as_deref().and_then(workspace_label_from_key);
            return (key, label);
        }
    }

    for window in components.windows(2).rev() {
        if window[0] == "projects" {
            let key = normalize_workspace_key(&window[1]);
            let label = key.as_deref().and_then(workspace_label_from_key);
            return (key, label);
        }
    }

    (None, None)
}

fn sanitize_cc_mirror_segment(raw: &str) -> String {
    let mut segment: String = raw
        .trim()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                ch.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();

    while segment.contains("--") {
        segment = segment.replace("--", "-");
    }
    let mut segment = segment
        .trim_matches(|ch| matches!(ch, '-' | '_' | '.'))
        .to_string();
    if segment.len() > 96 {
        segment.truncate(96);
        segment = segment
            .trim_matches(|ch| matches!(ch, '-' | '_' | '.'))
            .to_string();
    }
    if segment.is_empty() {
        "variant".to_string()
    } else {
        segment
    }
}

fn cc_mirror_provider_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.eq_ignore_ascii_case("mirror") {
        return Some("anthropic".to_string());
    }
    provider_identity::canonical_provider(trimmed)
}

fn cc_mirror_variant_metadata_from_path(
    path: &Path,
    home_dir: Option<&Path>,
) -> Option<CcMirrorVariantMetadata> {
    let variant_dir = crate::cc_mirror::variant_dir_from_session_path(path, home_dir)?;
    let variant_name = variant_dir.file_name()?.to_string_lossy().to_string();
    let variant_path = crate::cc_mirror::variant_file_path(&variant_dir);
    let metadata = crate::cc_mirror::read_variant_file(&variant_path);

    let name = metadata
        .as_ref()
        .and_then(|metadata| metadata.name.as_deref())
        .filter(|name| !name.trim().is_empty())
        .unwrap_or(&variant_name)
        .to_string();
    let provider_id = metadata
        .as_ref()
        .and_then(|metadata| {
            metadata
                .provider_id
                .as_deref()
                .or(metadata.provider.as_deref())
        })
        .and_then(cc_mirror_provider_id);

    Some(CcMirrorVariantMetadata { name, provider_id })
}

fn parse_claude_entry_timestamp(timestamp: Option<&str>) -> Option<i64> {
    timestamp
        .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
        .map(|dt| dt.timestamp_millis())
}

fn duration_between_ms(start_ms: Option<i64>, end_ms: Option<i64>) -> Option<i64> {
    let duration = end_ms?.saturating_sub(start_ms?);
    (duration > 0).then_some(duration)
}

fn merge_claude_duplicate(
    existing: &mut UnifiedMessage,
    usage: &ClaudeUsage,
    parsed_timestamp: Option<i64>,
    existing_input_is_split: bool,
) {
    // Per-field max merge: each token field is updated independently.
    let t = &mut existing.tokens;
    // `input` is the exception (upstream #1392). It is only comparable across
    // entries when each reports the prompt/caching split (the uncached
    // remainder). An entry without cache keys is a bare prompt snapshot whose
    // whole-prompt figure must not be maxed against a sibling's remainder.
    // When only one side reports the split, that side wins outright; when both
    // or neither do, the units agree and the max stands.
    match (usage.reports_cache_split(), existing_input_is_split) {
        // Unreachable today (`reports_cache_split` requires a stated input);
        // kept so a future loosening of that rule can't zero a snapshot's input.
        (true, false) => {
            if let Some(input) = usage.input_tokens {
                t.input = input.max(0);
            }
        }
        (false, true) => {}
        (true, true) | (false, false) => {
            t.input = t.input.max(usage.input_tokens.unwrap_or(0).max(0));
        }
    }
    t.output = t.output.max(usage.output_tokens.unwrap_or(0).max(0));
    t.cache_read = t
        .cache_read
        .max(usage.cache_read_input_tokens.unwrap_or(0).max(0));
    t.cache_write = t
        .cache_write
        .max(usage.cache_creation_input_tokens.unwrap_or(0).max(0));
    // No clamp against the running total: an intermediate partial total would
    // discard a larger split before a later duplicate supplies the full total.
    t.cache_write_1h = t.cache_write_1h.max(usage.cache_write_1h_raw());

    if let Some(timestamp_ms) = parsed_timestamp {
        if timestamp_ms >= existing.timestamp {
            let new_duration = timestamp_ms.saturating_sub(existing.timestamp);
            if new_duration > 0 {
                // Duplicates can arrive out of order (e.g. late-processed
                // streaming chunks), so never let a later-processed duplicate
                // with an earlier completion timestamp shrink a duration
                // already established by another duplicate.
                existing.duration_ms = Some(existing.duration_ms.unwrap_or(0).max(new_duration));
            }
        }
    }
}

/// `input` for two cached copies of one message (upstream #1396, applied to the
/// save-merge's per-field max). The per-message split flag of
/// `merge_claude_duplicate` does not survive the cache, so presence of cached
/// tokens stands in for it: the cache-bearing copy's input wins outright when
/// it states a positive remainder; otherwise (both, neither, or silent) max.
///
/// Known limitation: the cached `TokenBreakdown` stores "stated input 0" and
/// "input missing" both as 0, so a fully cached turn that stated input 0
/// (cache_read > 0) merged with a cached bare snapshot keeps the snapshot's
/// input here in either order, while a cold parse of the same lines gives 0.
/// How often this occurs is not measured; recorded in UPSTREAM.md.
pub(crate) fn merge_cached_input(existing: &TokenBreakdown, stored: &TokenBreakdown) -> i64 {
    let has_cache = |t: &TokenBreakdown| t.cache_read > 0 || t.cache_write > 0;
    match (has_cache(existing), has_cache(stored)) {
        (true, false) if existing.input > 0 => existing.input,
        (false, true) if stored.input > 0 => stored.input,
        _ => existing.input.max(stored.input),
    }
}

fn merge_claude_tool_result_duplicate(
    existing: &mut UnifiedMessage,
    input_tokens: i64,
    timestamp_ms: i64,
) {
    existing.tokens.input = existing.tokens.input.max(input_tokens.max(0));
    if timestamp_ms >= existing.timestamp {
        existing.set_timestamp(timestamp_ms);
    }
}

struct ClaudeToolResultUsage {
    input_tokens: i64,
    dedup_key: Option<String>,
}

/// The segment that marks a dedup key as scoped to one transcript file.
/// `tool_result_dedup_key` puts the session id — which is the transcript's
/// file stem — behind it.
const PATH_SCOPED_KEY_MARKER: &str = ":tool_result:";

/// Whether a dedup key this parser mints identifies its message by content
/// wherever that message happens to be written.
///
/// Assistant keys are `messageId:requestId` (or `message:{id}` when the
/// transcript recorded no request id). Both come straight out of the API
/// response, so the same turn replayed into a forked transcript keys
/// identically and the two copies collapse at the cross-file dedup.
/// Tool-result keys do not: they embed the session id, so the same tool result
/// under a new filename is a different key and both copies count.
///
/// Only globally stable keys may be carried across an in-place rewrite. A
/// retained path-scoped copy could never collapse against a live replay of
/// itself, so retaining one would double count its input tokens.
pub(crate) fn dedup_key_is_globally_stable(key: &str) -> bool {
    !key.contains(PATH_SCOPED_KEY_MARKER)
}

/// Rebuild the parser-derived context on a message retained across an
/// in-place transcript rewrite (see RET-CLAUDE-001), so it reflects the
/// *current* parse of `path` rather than the parse that first cached it.
///
/// `client`, `provider_id` and the workspace fields are recomputed from
/// `path`/`home_dir` exactly as a fresh parse would derive them — a
/// `cc-mirror/variant.json` name or provider edit changes the Claude
/// fingerprint without touching the transcript body, and a retained message
/// must not keep the stale values from the parse that originally cached it.
/// `provider_id` is rebuilt from zero confidence, not seeded from the
/// retained message's own stale value: `stored_claude_provider_confidence`
/// on that value would reflect the cached parse's provider, and
/// `update_claude_provider_id` only overrides on strictly higher confidence,
/// so a stale non-Anthropic hint could outrank the current parse's Anthropic
/// or default candidate and survive the very refresh meant to reconcile it.
/// Seeding at zero lets the current parse's candidate win unconditionally,
/// matching what a fresh parse of `path` would produce.
///
/// `agent` (sidechain resolution) is uniform across every message a single
/// parse of one file produces, so the caller threads it through from a live
/// sibling in this same scan (`live_agent`) instead of re-deriving it here;
/// re-deriving it would need the file's first raw entry and a parent-session
/// cache, neither of which is reachable at this point. When the live parse
/// produced no sibling at all (the whole file's messages are now retained),
/// `live_agent` is `None` and the message's agent is left as-is: the cached
/// agent is the last successful resolution for that turn, and with no live
/// evidence to replace it, it is better than clearing it to the main/unknown
/// bucket.
///
/// Token counts, timestamps and the dedup key are intrinsic to the message
/// and are left untouched.
pub(crate) fn refresh_retained_message_context(
    message: &mut UnifiedMessage,
    path: &Path,
    home_dir: Option<&Path>,
    live_agent: Option<&str>,
) {
    let (workspace_key, workspace_label) = claude_workspace_from_path(path);
    message.set_workspace(workspace_key, workspace_label);

    let cc_mirror_metadata = cc_mirror_variant_metadata_from_path(path, home_dir);
    message.client = cc_mirror_metadata
        .as_ref()
        .map(CcMirrorVariantMetadata::client_id)
        .unwrap_or_else(|| "claude".to_string());

    let provider_hint = cc_mirror_metadata
        .as_ref()
        .and_then(|metadata| metadata.provider_id.as_deref());
    let mut confidence = 0;
    if let Some(choice) =
        claude_provider_choice_from_parts(Some(message.model_id.as_str()), provider_hint)
    {
        update_claude_provider_id(&mut message.provider_id, &mut confidence, choice);
    }

    if let Some(agent) = live_agent {
        message.agent = Some(agent.to_string());
    } else if let Some(from_meta) = subagent_name_from_meta_sidecar(path) {
        // No live sibling is not the same as no current metadata. The sibling
        // `.meta.json` is part of this file's fingerprint, so a change to it
        // reparsed the entry in the first place; reading it here keeps a
        // retained-only sidechain turn from staying on the agent name that was
        // current when it was cached. Tiers 2 and 3 of `resolve_subagent_name`
        // stay out of reach -- they need a parent session id and cache this
        // call does not have -- so a transcript with no sidecar still keeps
        // its cached agent rather than falling back to the generic label.
        message.agent = Some(from_meta);
    }
}

/// A tool_use id is only unique within the conversation that issued it, so the
/// key is deliberately scoped to the session. See `dedup_key_is_globally_stable`
/// for what that costs.
fn tool_result_dedup_key(client_id: &str, session_id: &str, usage_key: &str) -> String {
    format!("{client_id}{PATH_SCOPED_KEY_MARKER}{session_id}:{usage_key}")
}

struct ClaudeToolResultContext<'a> {
    entry: &'a ClaudeEntry,
    last_model: Option<&'a str>,
    last_provider_hint: Option<&'a str>,
    client_id: &'a str,
    default_provider_hint: Option<&'a str>,
    session_id: &'a str,
    fallback_timestamp: i64,
    workspace_key: Option<String>,
    workspace_label: Option<String>,
    sidechain_agent: Option<String>,
    /// Whether char-based token estimation may be used as a fallback when no
    /// explicit tool-result token count is present. Nothing sets it true: the
    /// next assistant turn's usage already covers the same text, so an
    /// estimate counts it twice. The flag stays to match upstream's shape.
    allow_char_estimate: bool,
}

fn extract_claude_tool_result_message(
    line: &str,
    context: ClaudeToolResultContext<'_>,
) -> Option<UnifiedMessage> {
    let value: Value = serde_json::from_str(line).ok()?;
    let usage = extract_claude_tool_result_usage(&value, context.allow_char_estimate)?;

    let raw_model = extract_claude_model(&value)
        .or_else(|| {
            context
                .entry
                .message
                .as_ref()
                .and_then(|message| message.model.clone())
        })
        .or_else(|| context.last_model.map(str::to_string))
        .unwrap_or_else(|| "unknown".to_string());
    if is_synthetic_placeholder_model(&raw_model) {
        return None;
    }
    let provider_hint = extract_claude_provider(&value)
        .or_else(|| {
            context
                .entry
                .message
                .as_ref()
                .and_then(|message| message.provider_id.clone())
        })
        .or_else(|| context.entry.provider_id.clone())
        .or_else(|| context.last_provider_hint.map(str::to_string))
        .or_else(|| context.default_provider_hint.map(str::to_string));

    let provider_choice = claude_provider_choice(&raw_model, provider_hint.as_deref());
    let model = canonicalize_claude_model(&raw_model);
    let timestamp = parse_claude_entry_timestamp(context.entry.timestamp.as_deref())
        .or_else(|| extract_claude_timestamp(&value))
        .unwrap_or(context.fallback_timestamp);

    let mut message = UnifiedMessage::new_with_dedup(
        context.client_id,
        model,
        provider_choice.id,
        context.session_id.to_string(),
        timestamp,
        TokenBreakdown {
            input: usage.input_tokens,
            output: 0,
            cache_read: 0,
            cache_write: 0,
            reasoning: 0,
            cache_write_1h: 0,
        },
        0.0,
        usage
            .dedup_key
            .map(|key| tool_result_dedup_key(context.client_id, context.session_id, &key)),
    );
    message.message_count = 0;
    message.agent = context.sidechain_agent;
    message.set_workspace(context.workspace_key, context.workspace_label);
    Some(message)
}

fn extract_claude_tool_result_usage(
    value: &Value,
    allow_char_estimate: bool,
) -> Option<ClaudeToolResultUsage> {
    let mut total_tokens = 0;
    let mut first_dedup_id: Option<String> = None;
    let mut seen_ids = HashSet::new();

    for tool_result in claude_tool_result_values(value) {
        let tool_result_id = extract_tool_result_id(tool_result);
        if let Some(id) = tool_result_id.as_ref() {
            if !seen_ids.insert(id.clone()) {
                continue;
            }
        }
        if first_dedup_id.is_none() {
            first_dedup_id = tool_result_id;
        }
        total_tokens +=
            extract_tool_result_input_tokens(tool_result, allow_char_estimate).unwrap_or(0);
    }

    if total_tokens <= 0 {
        return None;
    }

    Some(ClaudeToolResultUsage {
        input_tokens: total_tokens,
        dedup_key: first_dedup_id.map(|id| format!("tool_result:{id}")),
    })
}

fn claude_tool_result_values(value: &Value) -> Vec<&Value> {
    let mut results = Vec::new();

    if value
        .get("type")
        .and_then(|kind| kind.as_str())
        .is_some_and(|kind| kind == "tool_result")
    {
        results.push(value);
    }

    if let Some(tool_result) = value.get("tool_result") {
        results.push(tool_result);
    }

    if let Some(message_tool_result) = value
        .get("message")
        .and_then(|message| message.get("tool_result"))
    {
        results.push(message_tool_result);
    }

    if let Some(content) = value
        .get("message")
        .and_then(|message| message.get("content"))
        .or_else(|| value.get("content"))
    {
        collect_tool_result_blocks(content, &mut results);
    }

    results
}

fn collect_tool_result_blocks<'a>(value: &'a Value, results: &mut Vec<&'a Value>) {
    if let Some(blocks) = value.as_array() {
        for block in blocks {
            if block
                .get("type")
                .and_then(|kind| kind.as_str())
                .is_some_and(|kind| kind == "tool_result")
            {
                results.push(block);
            }
        }
    }
}

fn extract_tool_result_id(tool_result: &Value) -> Option<String> {
    extract_string(tool_result.get("tool_use_id"))
        .or_else(|| extract_string(tool_result.get("id")))
        .or_else(|| extract_string(tool_result.get("tool_result_id")))
}

fn extract_tool_result_input_tokens(tool_result: &Value, allow_char_estimate: bool) -> Option<i64> {
    explicit_tool_result_input_tokens(tool_result).or_else(|| {
        if !allow_char_estimate {
            return None;
        }
        let chars = tool_result_output_char_count(tool_result);
        (chars > 0).then(|| estimate_tokens_from_chars(chars))
    })
}

fn explicit_tool_result_input_tokens(tool_result: &Value) -> Option<i64> {
    for candidate in [
        tool_result.get("input_tokens"),
        tool_result.get("token_count"),
        tool_result.get("tokens"),
        tool_result
            .get("usage")
            .and_then(|usage| usage.get("input_tokens")),
        tool_result
            .get("tool_output")
            .and_then(|tool_output| tool_output.get("input_tokens")),
        tool_result
            .get("tool_output")
            .and_then(|tool_output| tool_output.get("token_count")),
        tool_result
            .get("tool_output")
            .and_then(|tool_output| tool_output.get("tokens")),
        tool_result
            .get("tool_output")
            .and_then(|tool_output| tool_output.get("usage"))
            .and_then(|usage| usage.get("input_tokens")),
    ] {
        if let Some(tokens) = extract_i64(candidate) {
            return Some(tokens.max(0));
        }
    }
    None
}

fn tool_result_output_char_count(tool_result: &Value) -> usize {
    let mut chars = 0;

    if let Some(output) = tool_result
        .get("tool_output")
        .and_then(|tool_output| tool_output.get("output"))
        .and_then(|output| output.as_str())
    {
        chars += output.chars().count();
    }

    match tool_result.get("content") {
        Some(content) if content.is_string() => {
            chars += content
                .as_str()
                .map(str::chars)
                .map(Iterator::count)
                .unwrap_or(0);
        }
        Some(content) => {
            chars += tool_result_content_output_chars(content);
        }
        None => {}
    }

    chars
}

fn tool_result_content_output_chars(content: &Value) -> usize {
    content
        .as_array()
        .map(|blocks| {
            blocks
                .iter()
                .map(|block| {
                    block
                        .get("tool_output")
                        .and_then(|tool_output| tool_output.get("output"))
                        .and_then(|output| output.as_str())
                        .or_else(|| block.get("text").and_then(|text| text.as_str()))
                        .map(str::chars)
                        .map(Iterator::count)
                        .unwrap_or(0)
                })
                .sum()
        })
        .unwrap_or(0)
}

fn estimate_tokens_from_chars(chars: usize) -> i64 {
    // Claude Code tool outputs may not include token metadata. Match the
    // existing Kiro fallback of one token per four characters, rounded up.
    chars.div_ceil(4) as i64
}

fn canonicalize_claude_model(model: &str) -> String {
    pricing::aliases::resolve_alias(model)
        .unwrap_or(model)
        .to_string()
}

/// Claude Code stamps `<synthetic>` on assistant turns it fabricates locally
/// (cancelled requests, injected continuations) — these never hit a real model,
/// carry no real cost, and only show up as a phantom zero-token row. Drop them.
fn is_synthetic_placeholder_model(model: &str) -> bool {
    model.trim() == "<synthetic>"
}

#[derive(Default, PartialEq)]
struct ClaudeHeadlessState {
    model: Option<String>,
    provider_id: Option<String>,
    input: i64,
    output: i64,
    cache_read: i64,
    cache_write: i64,
    cache_write_1h: i64,
    timestamp_ms: Option<i64>,
}

fn parse_claude_headless_json(
    path: &Path,
    session_id: &str,
    fallback_timestamp: i64,
    workspace_key: Option<String>,
    workspace_label: Option<String>,
    client_id: &str,
    default_provider_hint: Option<&str>,
) -> Vec<UnifiedMessage> {
    let Some(data) = read_file_or_none(path) else {
        return Vec::new();
    };

    let mut bytes = data;
    let value: Value = match simd_json::from_slice(&mut bytes) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };

    let mut messages = Vec::with_capacity(1);
    if let Some(message) = extract_claude_headless_message(
        &value,
        session_id,
        fallback_timestamp,
        client_id,
        default_provider_hint,
    ) {
        let mut message = message;
        message.set_workspace(workspace_key, workspace_label);
        messages.push(message);
    }

    messages
}

fn process_claude_headless_line(
    line: &str,
    session_id: &str,
    state: &mut ClaudeHeadlessState,
    fallback_timestamp: i64,
    client_id: &str,
    default_provider_hint: Option<&str>,
) -> Option<UnifiedMessage> {
    let mut bytes = line.as_bytes().to_vec();
    let value: Value = simd_json::from_slice(&mut bytes).ok()?;

    let event_type = value.get("type").and_then(|val| val.as_str()).unwrap_or("");
    let mut completed_message: Option<UnifiedMessage> = None;

    match event_type {
        "message_start" => {
            completed_message = finalize_headless_state(
                state,
                session_id,
                fallback_timestamp,
                client_id,
                default_provider_hint,
            );

            state.model = extract_claude_model(&value);
            state.provider_id = extract_claude_provider(&value);
            state.timestamp_ms = extract_claude_timestamp(&value).or(state.timestamp_ms);
            if let Some(usage) = value
                .get("message")
                .and_then(|msg| msg.get("usage"))
                .or_else(|| value.get("usage"))
            {
                update_claude_usage(state, usage);
            }
        }
        "message_delta" => {
            if let Some(usage) = value
                .get("usage")
                .or_else(|| value.get("delta").and_then(|delta| delta.get("usage")))
            {
                update_claude_usage(state, usage);
            }
        }
        "message_stop" => {
            completed_message = finalize_headless_state(
                state,
                session_id,
                fallback_timestamp,
                client_id,
                default_provider_hint,
            );
        }
        _ => {
            if let Some(message) = extract_claude_headless_message(
                &value,
                session_id,
                fallback_timestamp,
                client_id,
                default_provider_hint,
            ) {
                completed_message = Some(message);
            }
        }
    }

    completed_message
}

fn extract_claude_headless_message(
    value: &Value,
    session_id: &str,
    fallback_timestamp: i64,
    client_id: &str,
    default_provider_hint: Option<&str>,
) -> Option<UnifiedMessage> {
    let usage = value
        .get("usage")
        .or_else(|| value.get("message").and_then(|msg| msg.get("usage")))?;
    let raw_model = extract_claude_model(value)?;
    if is_synthetic_placeholder_model(&raw_model) {
        return None;
    }
    let provider_hint = extract_claude_provider(value);
    let provider_id = claude_provider_id(
        &raw_model,
        provider_hint.as_deref().or(default_provider_hint),
    );
    let model = canonicalize_claude_model(&raw_model);
    let timestamp = extract_claude_timestamp(value).unwrap_or(fallback_timestamp);

    Some(UnifiedMessage::new(
        client_id,
        model,
        provider_id,
        session_id.to_string(),
        timestamp,
        TokenBreakdown {
            input: extract_i64(usage.get("input_tokens")).unwrap_or(0).max(0),
            output: extract_i64(usage.get("output_tokens")).unwrap_or(0).max(0),
            cache_read: extract_i64(usage.get("cache_read_input_tokens"))
                .unwrap_or(0)
                .max(0),
            cache_write: extract_i64(usage.get("cache_creation_input_tokens"))
                .unwrap_or(0)
                .max(0),
            reasoning: 0,
            cache_write_1h: clamp_cache_write_1h(
                extract_i64(usage.get("cache_creation_input_tokens")).unwrap_or(0),
                usage
                    .get("cache_creation")
                    .and_then(|c| extract_i64(c.get("ephemeral_1h_input_tokens")))
                    .unwrap_or(0),
            ),
        },
        0.0,
    ))
}

/// Internal Claude Code system/tool tags that should NOT be counted as human turns.
/// User prompts containing arbitrary HTML/XML (e.g. `<div>hello</div>`) are still
/// counted, only this narrow allowlist is excluded.
const CLAUDECODE_INTERNAL_USER_TAGS: &[&str] = &[
    "<local-command-stdout>",
    "<local-command-stderr>",
    "<command-name>",
    "<command-message>",
    "<system-reminder>",
    "<bash-input>",
    "<bash-stdout>",
    "<bash-stderr>",
];

/// Returns true if a `type: "user"` JSONL entry is genuine human input (not tool results or system messages).
fn is_human_turn(raw_line: &str) -> bool {
    if let Some(pos) = raw_line.find("\"content\":") {
        let after = &raw_line[pos + 10..];
        let after_trimmed = after.trim_start();
        if after_trimmed.starts_with('[') {
            return false;
        }
        if let Some(content_start) = after_trimmed.strip_prefix('"') {
            // Only filter out content that begins with a known internal tag.
            // Anything else (including `<div>`, `<table>`, etc. in genuine prompts)
            // is treated as a real human turn.
            for tag in CLAUDECODE_INTERNAL_USER_TAGS {
                if content_start.starts_with(tag) {
                    return false;
                }
            }
            return true;
        }
    }
    false
}

fn extract_claude_model(value: &Value) -> Option<String> {
    extract_string(value.get("model")).or_else(|| {
        value
            .get("message")
            .and_then(|msg| extract_string(msg.get("model")))
    })
}

fn extract_claude_provider(value: &Value) -> Option<String> {
    extract_string(value.get("providerId"))
        .or_else(|| extract_string(value.get("provider_id")))
        .or_else(|| extract_string(value.get("provider")))
        .or_else(|| {
            value.get("message").and_then(|msg| {
                extract_string(msg.get("providerId"))
                    .or_else(|| extract_string(msg.get("provider_id")))
                    .or_else(|| extract_string(msg.get("provider")))
            })
        })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ClaudeProviderChoice {
    id: String,
    confidence: u8,
}

impl ClaudeProviderChoice {
    fn new(id: impl Into<String>, confidence: u8) -> Self {
        Self {
            id: id.into(),
            confidence,
        }
    }
}

const CLAUDE_PROVIDER_DEFAULT_CONFIDENCE: u8 = 1;
const CLAUDE_PROVIDER_INFERRED_CONFIDENCE: u8 = 2;
const CLAUDE_PROVIDER_EXPLICIT_CONFIDENCE: u8 = 3;

fn claude_provider_id(model: &str, provider_hint: Option<&str>) -> String {
    claude_provider_choice(model, provider_hint).id
}

fn claude_provider_choice_from_parts(
    model: Option<&str>,
    provider_hint: Option<&str>,
) -> Option<ClaudeProviderChoice> {
    match model {
        Some(model) => Some(claude_provider_choice(model, provider_hint)),
        None => claude_provider_choice_from_hint(None, provider_hint),
    }
}

fn claude_provider_choice(model: &str, provider_hint: Option<&str>) -> ClaudeProviderChoice {
    if let Some(choice) = claude_provider_choice_from_hint(Some(model), provider_hint) {
        return choice;
    }

    let inferred = provider_identity::inferred_provider_from_model(model);

    if let Some(provider) = provider_from_model_prefix(model) {
        return ClaudeProviderChoice::new(provider, CLAUDE_PROVIDER_EXPLICIT_CONFIDENCE);
    }

    if let Some(provider) = inferred {
        return ClaudeProviderChoice::new(provider, CLAUDE_PROVIDER_INFERRED_CONFIDENCE);
    }

    ClaudeProviderChoice::new("unknown", 0)
}

fn claude_provider_choice_from_hint(
    model: Option<&str>,
    provider_hint: Option<&str>,
) -> Option<ClaudeProviderChoice> {
    let hint = provider_hint.and_then(provider_identity::canonical_provider)?;

    if hint == "anthropic" {
        if let Some(inferred_provider) =
            model.and_then(provider_identity::inferred_provider_from_model)
        {
            if inferred_provider != "anthropic" {
                return Some(ClaudeProviderChoice::new(
                    inferred_provider,
                    CLAUDE_PROVIDER_INFERRED_CONFIDENCE,
                ));
            }
        }
        return Some(ClaudeProviderChoice::new(
            hint,
            CLAUDE_PROVIDER_DEFAULT_CONFIDENCE,
        ));
    }

    Some(ClaudeProviderChoice::new(
        hint,
        CLAUDE_PROVIDER_EXPLICIT_CONFIDENCE,
    ))
}

fn update_claude_provider_id(
    existing: &mut String,
    existing_confidence: &mut u8,
    candidate: ClaudeProviderChoice,
) {
    if candidate.confidence > *existing_confidence {
        *existing_confidence = candidate.confidence;
        *existing = candidate.id;
    }
}

fn stored_claude_provider_confidence(provider_id: &str) -> u8 {
    match provider_identity::canonical_provider(provider_id) {
        None => 0,
        Some(provider) if provider == "anthropic" => CLAUDE_PROVIDER_DEFAULT_CONFIDENCE,
        Some(_) => CLAUDE_PROVIDER_INFERRED_CONFIDENCE,
    }
}

fn provider_from_model_prefix(model: &str) -> Option<String> {
    if model.trim().contains('/') {
        provider_identity::canonical_provider(model)
    } else {
        None
    }
}

fn extract_claude_timestamp(value: &Value) -> Option<i64> {
    value
        .get("timestamp")
        .or_else(|| value.get("created_at"))
        .or_else(|| value.get("message").and_then(|msg| msg.get("created_at")))
        .and_then(parse_timestamp_value)
}

fn update_claude_usage(state: &mut ClaudeHeadlessState, usage: &Value) {
    if let Some(input) = extract_i64(usage.get("input_tokens")) {
        state.input = state.input.max(input);
    }
    if let Some(output) = extract_i64(usage.get("output_tokens")) {
        state.output = state.output.max(output);
    }
    if let Some(cache_read) = extract_i64(usage.get("cache_read_input_tokens")) {
        state.cache_read = state.cache_read.max(cache_read);
    }
    if let Some(cache_write) = extract_i64(usage.get("cache_creation_input_tokens")) {
        state.cache_write = state.cache_write.max(cache_write);
    }
    if let Some(cache_write_1h) = usage
        .get("cache_creation")
        .and_then(|c| extract_i64(c.get("ephemeral_1h_input_tokens")))
    {
        state.cache_write_1h = state.cache_write_1h.max(cache_write_1h);
    }
}

fn finalize_headless_state(
    state: &mut ClaudeHeadlessState,
    session_id: &str,
    fallback_timestamp: i64,
    client_id: &str,
    default_provider_hint: Option<&str>,
) -> Option<UnifiedMessage> {
    let raw_model = state.model.clone()?;
    if is_synthetic_placeholder_model(&raw_model) {
        *state = ClaudeHeadlessState::default();
        return None;
    }
    let provider_id = claude_provider_id(
        &raw_model,
        state.provider_id.as_deref().or(default_provider_hint),
    );
    let model = canonicalize_claude_model(&raw_model);
    let timestamp = state.timestamp_ms.unwrap_or(fallback_timestamp);
    if state.input == 0 && state.output == 0 && state.cache_read == 0 && state.cache_write == 0 {
        *state = ClaudeHeadlessState::default();
        return None;
    }

    let message = UnifiedMessage::new(
        client_id,
        model,
        provider_id,
        session_id.to_string(),
        timestamp,
        TokenBreakdown {
            input: state.input.max(0),
            output: state.output.max(0),
            cache_read: state.cache_read.max(0),
            cache_write: state.cache_write.max(0),
            reasoning: 0,
            cache_write_1h: clamp_cache_write_1h(state.cache_write, state.cache_write_1h),
        },
        0.0,
    );

    *state = ClaudeHeadlessState::default();
    Some(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::{NamedTempFile, TempDir};

    fn parse_claude_file(path: &std::path::Path) -> Vec<UnifiedMessage> {
        super::parse_claude_file_with_home(path, None)
    }

    #[test]
    fn is_human_turn_counts_html_user_prompt() {
        let line = r#"{"type":"user","message":{"content":"<div>hello</div>"}}"#;
        assert!(is_human_turn(line));
    }

    #[test]
    fn is_human_turn_skips_internal_tool_tags() {
        for tag in CLAUDECODE_INTERNAL_USER_TAGS {
            let line =
                format!(r#"{{"type":"user","message":{{"content":"{tag}some output</...>"}}}}"#);
            assert!(
                !is_human_turn(&line),
                "expected tag {tag} to be filtered as non-human"
            );
        }
    }

    #[test]
    fn is_human_turn_skips_array_content() {
        let line = r#"{"type":"user","message":{"content":[{"type":"tool_result"}]}}"#;
        assert!(!is_human_turn(line));
    }

    #[test]
    fn test_claude_prefilter_sidechain_unicode_headless_and_oversized_lines() {
        let mut oversized_vec = Vec::with_capacity(LINE_BUFFER_SHRINK_THRESHOLD + 64);
        oversized_vec.push(b'x');
        shrink_vec_if_oversized(&mut oversized_vec);
        assert!(oversized_vec.capacity() <= LINE_BUFFER_RETAINED_CAP);

        let big_output = "z".repeat(LINE_BUFFER_SHRINK_THRESHOLD + 4096);
        let content = format!(
            concat!(
                // Line 1 is `progress` with isSidechain:true — must NOT be pre-filtered before sidechain_detected.
                r#"{{"type":"progress","isSidechain":true,"sessionId":"parent-sess-99","agentId":"agent-7"}}"#, "\n",
                // Subsequent non-usage/non-turn lines (skipped by pre-filter).
                r#"{{"type":"progress","data":{{"blob":"{big}"}}}}"#, "\n",
                r#"{{"type":"file-history-snapshot","snapshot":{{}}}}"#, "\n",
                // Oversized `user` tool_result WITHOUT explicit token keys: skips DOM parse, still records timestamp for duration.
                r#"{{"type":"user","timestamp":"2026-10-01T10:00:00.000Z","message":{{"content":[{{"type":"tool_result","content":"{big}"}}]}}}}"#, "\n",
                // Unicode-escaped `"assistant"` and `"usage"` keys must NOT be skipped.
                r#"{{"type":"\u0061ssistant","timestamp":"2026-10-01T10:00:02.500Z","requestId":"req-u1","message":{{"id":"msg-u1","model":"claude-sonnet-4-5","\u0075sage":{{"input_tokens":12,"output_tokens":8}}}}}}"#, "\n",
                // Explicit tool_result token count with Unicode-escaped key must still be parsed.
                r#"{{"type":"tool_result","timestamp":"2026-10-01T10:00:03.000Z","tool_use_id":"tu-1","input_\u0074okens":77}}"#, "\n",
                // Unicode-escaped headless usage line (no `type` field).
                r#"{{"model":"claude-sonnet-4-5","\u0075sage":{{"input_tokens":40,"output_tokens":10}}}}"#, "\n"
            ),
            big = big_output
        );
        let (_dir, path) = create_project_file(&content, "proj-prefilter", "agent-7.jsonl");
        let messages = parse_claude_file(&path);
        assert_eq!(messages.len(), 3);

        // 1. Unicode-escaped assistant turn: inherited sidechain parent session + duration from oversized user line.
        assert_eq!(messages[0].session_id, "parent-sess-99");
        assert!(messages[0].agent.is_some());
        assert_eq!(messages[0].tokens.input, 12);
        assert_eq!(messages[0].tokens.output, 8);
        assert_eq!(messages[0].duration_ms, Some(2500));
        assert!(!messages[0].is_turn_start);

        // 2. Explicit tool_result usage with Unicode-escaped key.
        assert_eq!(messages[1].tokens.input, 77);
        assert_eq!(messages[1].message_count, 0);

        // 3. Unicode-escaped headless line.
        assert_eq!(messages[2].tokens.input, 40);
        assert_eq!(messages[2].tokens.output, 10);
    }

    #[test]
    fn parent_probe_resolves_first_row_marker_under_tiny_budget() {
        let session_id = "11111111-2222-3333-4444-555555555555";
        let content =
            format!("{{\"isSidechain\":true,\"sessionId\":\"{session_id}\",\"type\":\"user\"}}\n");
        let (_dir, path) = create_project_file(&content, "proj", "agent-abc.jsonl");

        // The current row is always parsed in full, so a first-row marker is
        // found even with a probe budget smaller than the row itself.
        let candidates = parent_session_paths_for_cache_bounded(&path, 8);
        assert!(candidates.iter().any(|candidate| {
            candidate.file_name().and_then(|name| name.to_str())
                == Some("11111111-2222-3333-4444-555555555555.jsonl")
        }));
    }

    #[test]
    fn parent_probe_stops_at_byte_cap_for_late_marker() {
        let session_id = "11111111-2222-3333-4444-555555555555";
        let mut content = String::new();
        while content.len() < 4096 {
            content.push_str("{\"type\":\"summary\",\"isSidechain\":false}\n");
        }
        content.push_str(&format!(
            "{{\"isSidechain\":true,\"sessionId\":\"{session_id}\",\"type\":\"user\"}}\n"
        ));
        let (_dir, path) = create_project_file(&content, "proj", "agent-late.jsonl");

        // A budget smaller than the marker's offset gives up before reaching it.
        assert!(parent_session_paths_for_cache_bounded(&path, 1024).is_empty());
        // An ample budget still finds it — the cap only bounds marker-less scans.
        assert!(!parent_session_paths_for_cache_bounded(&path, 1024 * 1024).is_empty());
    }

    fn create_test_file(content: &str) -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(content.as_bytes()).unwrap();
        file.flush().unwrap();
        file
    }

    fn create_project_file(
        content: &str,
        project: &str,
        filename: &str,
    ) -> (TempDir, std::path::PathBuf) {
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join(project)
            .join(filename);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();
        (temp_dir, path)
    }

    fn create_cc_mirror_project_file(
        content: &str,
        variant: &str,
        provider: &str,
        project: &str,
        filename: &str,
    ) -> (TempDir, std::path::PathBuf) {
        let temp_dir = tempfile::tempdir().unwrap();
        let variant_dir = temp_dir.path().join(".cc-mirror").join(variant);
        let config_dir = variant_dir.join("config");
        let path = config_dir.join("projects").join(project).join(filename);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            variant_dir.join("variant.json"),
            serde_json::json!({
                "name": variant,
                "provider": provider,
                "configDir": config_dir,
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(&path, content).unwrap();
        (temp_dir, path)
    }

    fn create_transcript_file(content: &str, filename: &str) -> (TempDir, std::path::PathBuf) {
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir
            .path()
            .join(".claude")
            .join("transcripts")
            .join(filename);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();
        (temp_dir, path)
    }

    /// The shape here is copied from a real transcript: `cache_creation` is a
    /// sibling of `cache_creation_input_tokens`, and the two ephemeral fields
    /// sum to it. Over 84,713 assistant turns in the corpus this was measured
    /// against, that sum held every time.
    #[test]
    fn the_one_hour_portion_of_a_cache_write_is_read_from_the_transcript() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-sonnet-4-6","usage":{"input_tokens":2,"output_tokens":1002,"cache_read_input_tokens":26470,"cache_creation_input_tokens":40575,"cache_creation":{"ephemeral_1h_input_tokens":30000,"ephemeral_5m_input_tokens":10575}}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].tokens.cache_write, 40575,
            "the total keeps its meaning: it is the whole write, not the 5m half"
        );
        assert_eq!(
            messages[0].tokens.cache_write_1h, 30000,
            "the 1h portion is a subset of that total"
        );
    }

    /// A transcript written before Anthropic split the field has no
    /// `cache_creation` object at all. Reporting zero there is what keeps the
    /// whole write on the 5-minute rate, which is how it was priced before
    /// this change -- inventing a split for a turn that reported none would
    /// rewrite history the transcript carries no evidence about.
    #[test]
    fn a_transcript_predating_the_split_reports_no_one_hour_portion() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50,"cache_read_input_tokens":10,"cache_creation_input_tokens":5}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.cache_write, 5);
        assert_eq!(messages[0].tokens.cache_write_1h, 0);
    }

    /// The two numbers come from independent fields, so nothing in the format
    /// stops a payload reporting a larger split than total. Clamping at the
    /// parser keeps the invariant every fold and the pricing subtraction
    /// depend on, rather than letting a negative 5m bucket reach
    /// `tiered_cost`, which would clamp it to zero and drop the write.
    #[test]
    fn a_one_hour_portion_larger_than_the_total_is_clamped_at_the_parser() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-sonnet-4-6","usage":{"input_tokens":2,"output_tokens":10,"cache_creation_input_tokens":100,"cache_creation":{"ephemeral_1h_input_tokens":9999,"ephemeral_5m_input_tokens":0}}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.cache_write, 100);
        assert_eq!(
            messages[0].tokens.cache_write_1h, 100,
            "clamped to the total, never above it"
        );
    }

    #[test]
    fn test_deduplication_skips_duplicate_entries() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:02.000Z","requestId":"req_002","message":{"id":"msg_002","model":"claude-3-5-sonnet","usage":{"input_tokens":200,"output_tokens":100}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(
            messages.len(),
            2,
            "Should deduplicate to 2 messages (first duplicate skipped)"
        );
        assert_eq!(messages[0].tokens.input, 100);
        assert_eq!(messages[1].tokens.input, 200);
    }

    #[test]
    fn test_parse_cc_mirror_claude_variant_attributes_client_provider_and_workspace() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50,"cache_read_input_tokens":10,"cache_creation_input_tokens":5}}}"#;

        let (_temp_dir, path) = create_cc_mirror_project_file(
            content,
            "zai-worker",
            "zai",
            "-Users-example-work",
            "session.jsonl",
        );

        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].client, "cc-mirror/zai-worker");
        assert_eq!(messages[0].provider_id, "zai");
        assert_eq!(messages[0].model_id, "claude-3-5-sonnet");
        assert_eq!(messages[0].tokens.input, 100);
        assert_eq!(messages[0].tokens.output, 50);
        assert_eq!(messages[0].tokens.cache_read, 10);
        assert_eq!(messages[0].tokens.cache_write, 5);
        assert_eq!(
            messages[0].workspace_key.as_deref(),
            Some("-Users-example-work")
        );
        assert_eq!(
            messages[0].workspace_label.as_deref(),
            Some("-Users-example-work")
        );
    }

    #[test]
    fn test_cc_mirror_variant_client_segment_is_submit_safe() {
        assert_eq!(sanitize_cc_mirror_segment(" zaicc "), "zaicc");
        assert_eq!(sanitize_cc_mirror_segment("../Zai CC!"), "zai-cc");
        assert_eq!(sanitize_cc_mirror_segment("..."), "variant");
        assert_eq!(sanitize_cc_mirror_segment(&"a".repeat(120)).len(), 96);
    }

    #[test]
    fn test_deduplication_keeps_max_output_for_streaming_duplicates() {
        // CC streaming writes the same messageId:requestId multiple times.
        // The first entry has a partial output_tokens count; the last has the
        // final (largest) count. We must keep the entry with the highest
        // output_tokens, not the first-seen entry.
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":31}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":31}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.200Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":300}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(
            messages.len(),
            1,
            "Streaming duplicates should collapse to one entry"
        );
        assert_eq!(
            messages[0].tokens.output, 300,
            "Should keep the max output_tokens"
        );
        assert_eq!(messages[0].tokens.input, 10);
    }

    #[test]
    fn test_deduplication_per_field_max_not_just_output() {
        // Later entry has same output but higher input - should still update input
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":100,"cache_read_input_tokens":5}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":50,"output_tokens":100,"cache_read_input_tokens":20}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.output, 100);
        assert_eq!(
            messages[0].tokens.input, 50,
            "Should keep max input even if output unchanged"
        );
        assert_eq!(
            messages[0].tokens.cache_read, 20,
            "Should keep max cache_read even if output unchanged"
        );
    }

    #[test]
    fn test_deduplication_higher_first_lower_later() {
        // First entry has higher output than later - should keep first's higher values
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":500}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":100}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].tokens.output, 500,
            "Should keep max output (first entry)"
        );
        assert_eq!(
            messages[0].tokens.input, 100,
            "Should keep max input (first entry)"
        );
    }

    #[test]
    fn test_deduplication_promotes_provider_hint_from_later_duplicate() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","provider":"openrouter/anthropic","model":"claude-3-5-sonnet","usage":{"input_tokens":120,"output_tokens":75}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].provider_id, "openrouter");
        assert_eq!(messages[0].tokens.input, 120);
        assert_eq!(messages[0].tokens.output, 75);
    }

    #[test]
    fn test_deduplication_promotes_provider_hint_without_later_model() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","provider":"openrouter/anthropic","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","usage":{"input_tokens":120,"output_tokens":75}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].provider_id, "openrouter");
        assert_eq!(messages[0].tokens.input, 120);
        assert_eq!(messages[0].tokens.output, 75);
    }

    #[test]
    fn test_deduplication_preserves_explicit_provider_against_later_inference() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","provider":"openrouter/anthropic","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":120,"output_tokens":75}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].provider_id, "openrouter");
        assert_eq!(messages[0].tokens.input, 120);
        assert_eq!(messages[0].tokens.output, 75);
    }

    #[test]
    fn test_deduplication_skips_model_none_without_stale_index() {
        // First entry has id+requestId+usage but model=null → skipped, no push.
        // Second entry is a valid duplicate. Must not panic on stale index.
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","usage":{"input_tokens":10,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":100}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(
            messages.len(),
            1,
            "Only the entry with model should be kept"
        );
        assert_eq!(messages[0].tokens.output, 100);
    }

    #[test]
    fn test_deduplication_allows_same_message_different_request() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_002","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":150,"output_tokens":75}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(
            messages.len(),
            2,
            "Different requestId should not be deduplicated"
        );
    }

    #[test]
    fn test_deduplication_uses_message_id_without_request_id_and_keeps_final_duration() {
        let content = r#"{"type":"user","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Hello"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","message":{"id":"msg_stream","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":25}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:03.500Z","message":{"id":"msg_stream","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":250}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.output, 250);
        assert_eq!(messages[0].timestamp, 1_733_047_200_000);
        assert_eq!(messages[0].duration_ms, Some(3500));
        assert_eq!(messages[0].dedup_key.as_deref(), Some("message:msg_stream"));
    }

    /// History retention across an in-place transcript rewrite is only sound
    /// for keys that identify a message by content across files. This pins
    /// which of the parser's own key shapes qualify, so a future key change
    /// trips here rather than silently making a retained copy double count.
    #[test]
    fn test_only_content_derived_dedup_keys_are_globally_stable() {
        // Classify keys the parser actually mints, not literals or keys this
        // test builds with the same helper it is checking. Retention carries
        // every key this classifier calls stable across an in-place rewrite,
        // so a future parser change that introduces another file-scoped shape
        // has to trip here rather than silently widening what is retained.
        // The tool result needs an explicit count to reach the parser at all.
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"user","timestamp":"2024-12-01T10:00:01.000Z","message":{"content":[{"type":"tool_result","tool_use_id":"tu_001","content":"file contents here","input_tokens":5}]}}
{"type":"assistant","timestamp":"2024-12-01T10:00:02.000Z","message":{"id":"msg_002","model":"claude-3-5-sonnet","usage":{"input_tokens":200,"output_tokens":80}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());
        let keys: Vec<String> = messages
            .iter()
            .filter_map(|message| message.dedup_key.clone())
            .collect();

        let (file_scoped, content_derived): (Vec<&String>, Vec<&String>) =
            keys.iter().partition(|key| key.contains(":tool_result:"));

        assert_eq!(
            file_scoped.len(),
            1,
            "fixture must produce exactly one tool-result key, got {keys:?}"
        );
        assert_eq!(
            content_derived.len(),
            2,
            "fixture must produce both assistant key shapes, got {keys:?}"
        );
        // `messageId:requestId` and the `message:{id}` fallback when the
        // transcript recorded no request id.
        assert!(content_derived
            .iter()
            .any(|key| key.starts_with("msg_001:")));
        assert!(content_derived
            .iter()
            .any(|key| key.as_str() == "message:msg_002"));

        for key in &file_scoped {
            assert!(
                !dedup_key_is_globally_stable(key),
                "a key scoped to one transcript must never be retained: {key}"
            );
        }
        for key in &content_derived {
            assert!(
                dedup_key_is_globally_stable(key),
                "content-derived assistant keys must survive a rewrite: {key}"
            );
        }
    }

    #[test]
    fn test_dedup_merge_duration_is_monotonic_across_out_of_order_duplicates() {
        // Regression: several streaming duplicates of one message can be
        // processed out of order (e.g. a late-arriving chunk carrying an
        // earlier completion timestamp than one already merged). The start
        // anchor (existing.timestamp) must survive every merge, and
        // duration_ms must never shrink below a value already established by
        // an earlier-processed duplicate — it must track the latest
        // (largest) end timestamp seen so far.
        let content = r#"{"type":"user","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Hello"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_multi","message":{"id":"msg_multi","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":30}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:05.000Z","requestId":"req_multi","message":{"id":"msg_multi","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":100}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:02.000Z","requestId":"req_multi","message":{"id":"msg_multi","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:07.000Z","requestId":"req_multi","message":{"id":"msg_multi","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":200}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(
            messages.len(),
            1,
            "all streaming duplicates should collapse to one message"
        );
        assert_eq!(
            messages[0].timestamp, 1_733_047_200_000,
            "the start anchor must survive every merge (the user entry's timestamp)"
        );
        assert_eq!(
            messages[0].duration_ms,
            Some(7_000),
            "duration_ms must equal the latest end timestamp minus the start \
             anchor (7s), not shrink when an out-of-order duplicate with an \
             earlier timestamp is merged"
        );
        assert_eq!(
            messages[0].tokens.output, 200,
            "token fields keep the per-field max across all duplicates"
        );
    }

    #[test]
    fn test_pending_request_start_is_cleared_between_assistant_messages() {
        // Regression: previously, the user-entry timestamp was set into
        // `pending_request_start_timestamp_ms` and never cleared after the
        // first assistant message consumed it. A subsequent assistant message
        // with no intervening user entry would then reuse the stale start
        // timestamp and report a wildly inflated duration.
        let content = r#"{"type":"user","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Hello"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:01:30.000Z","requestId":"req_002","message":{"id":"msg_002","model":"claude-3-5-sonnet","usage":{"input_tokens":200,"output_tokens":80}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 2);
        assert_eq!(
            messages[0].duration_ms,
            Some(1_000),
            "first assistant should report duration vs the user entry (1s)"
        );
        assert_eq!(
            messages[1].duration_ms, None,
            "second assistant has no preceding user entry; duration must NOT \
             reuse the stale pending_request_start_timestamp_ms"
        );
    }

    #[test]
    fn test_entries_without_dedup_fields_still_processed() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":200,"output_tokens":100}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(
            messages.len(),
            2,
            "Entries without messageId/requestId should still be processed"
        );
    }

    #[test]
    fn test_user_messages_ignored() {
        let content = r#"{"type":"user","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Hello"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1, "User messages should be ignored");
        assert_eq!(messages[0].tokens.input, 100);
    }

    #[test]
    fn test_turn_start_detection() {
        // Simulate: user asks → assistant responds → tool_result (as user) → assistant responds
        //         → real user asks again → assistant responds
        // Expected: 2 turns (tool_result should NOT count as a turn)
        let content = r#"{"type":"user","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Hello"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"user","timestamp":"2024-12-01T10:00:02.000Z","message":{"content":[{"type":"tool_result","tool_use_id":"tu_001","content":"file contents here"}]}}
{"type":"assistant","timestamp":"2024-12-01T10:00:03.000Z","requestId":"req_002","message":{"id":"msg_002","model":"claude-3-5-sonnet","usage":{"input_tokens":200,"output_tokens":80}}}
{"type":"user","timestamp":"2024-12-01T10:00:04.000Z","message":{"content":"Thanks, now do X"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:05.000Z","requestId":"req_003","message":{"id":"msg_003","model":"claude-3-5-sonnet","usage":{"input_tokens":300,"output_tokens":120}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(
            messages.len(),
            3,
            "Should include 3 assistant messages; the tool_result carries no explicit tokens"
        );
        let assistant_messages: Vec<_> = messages
            .iter()
            .filter(|message| message.tokens.output > 0)
            .collect();
        assert_eq!(
            assistant_messages.len(),
            3,
            "Should have 3 assistant usage messages"
        );

        // First assistant after first human user → turn start
        assert!(
            assistant_messages[0].is_turn_start,
            "First response should be turn start"
        );
        // Assistant after tool_result → NOT a new turn
        assert!(
            !assistant_messages[1].is_turn_start,
            "Response after tool_result should NOT be turn start"
        );
        // First assistant after second human user → turn start
        assert!(
            assistant_messages[2].is_turn_start,
            "Response after real user input should be turn start"
        );

        let turn_count: usize = messages.iter().filter(|m| m.is_turn_start).count();
        assert_eq!(turn_count, 2, "Should detect 2 turns");
    }

    #[test]
    fn test_turn_start_ignores_system_messages() {
        // XML-tagged content like <local-command-stdout> should not count as turns
        let content = r#"{"type":"user","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Do something"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"user","timestamp":"2024-12-01T10:00:02.000Z","message":{"content":"<local-command-stdout>ok</local-command-stdout>"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:03.000Z","requestId":"req_002","message":{"id":"msg_002","model":"claude-3-5-sonnet","usage":{"input_tokens":200,"output_tokens":80}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 2);
        assert!(
            messages[0].is_turn_start,
            "First response after human input is a turn"
        );
        assert!(
            !messages[1].is_turn_start,
            "Response after local-command should NOT be a turn"
        );

        let turn_count: usize = messages.iter().filter(|m| m.is_turn_start).count();
        assert_eq!(turn_count, 1);
    }

    #[test]
    fn test_turn_start_without_user_message() {
        // No user message → no turn starts (e.g. headless or partial log)
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":200,"output_tokens":100}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 2);
        assert!(!messages[0].is_turn_start);
        assert!(!messages[1].is_turn_start);
    }

    #[test]
    fn test_token_breakdown_parsing() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":1000,"output_tokens":500,"cache_read_input_tokens":200,"cache_creation_input_tokens":100}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 1000);
        assert_eq!(messages[0].tokens.output, 500);
        assert_eq!(messages[0].tokens.cache_read, 200);
        assert_eq!(messages[0].tokens.cache_write, 100);
        assert_eq!(messages[0].tokens.reasoning, 0);
    }

    #[test]
    fn test_tool_result_without_explicit_tokens_is_not_counted() {
        let content = r#"{"type":"user","timestamp":"2026-05-27T10:00:00.000Z","message":{"model":"anthropic/claude-4-6-sonnet","content":[{"type":"tool_result","tool_use_id":"toolu_input","tool_output":{"output":"abcdefghijklmnop"}}]}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert!(
            messages.is_empty(),
            "the next assistant turn's usage already covers this text"
        );
    }

    #[test]
    fn test_cc_mirror_tool_result_keeps_variant_client_and_provider() {
        let content = r#"{"type":"user","timestamp":"2026-05-27T10:00:00.000Z","message":{"model":"sonnet","content":[{"type":"tool_result","tool_use_id":"toolu_cc_mirror","tool_output":{"input_tokens":7,"output":"tool output"}}]}}"#;

        let (_temp_dir, path) = create_cc_mirror_project_file(
            content,
            "zai-worker",
            "zai",
            "project-one",
            "session.jsonl",
        );
        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].client, "cc-mirror/zai-worker");
        assert_eq!(messages[0].provider_id, "zai");
        assert_eq!(messages[0].model_id, "sonnet");
        assert_eq!(messages[0].tokens.input, 7);
        assert_eq!(messages[0].message_count, 0);
    }

    #[test]
    fn test_tool_result_duplicate_uses_max_input_tokens() {
        let content = r#"{"type":"tool_result","timestamp":"2026-05-27T10:00:00.000Z","model":"anthropic/claude-4-6-sonnet","tool_result":{"tool_use_id":"toolu_stream","tool_output":{"output":"abcdefghijklmnop","input_tokens":4}}}
{"type":"tool_result","timestamp":"2026-05-27T10:00:00.100Z","model":"anthropic/claude-4-6-sonnet","tool_result":{"tool_use_id":"toolu_stream","tool_output":{"output":"abcdefghijklmnopqrstuvwxyzabcd","input_tokens":8}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "claude-sonnet-4-6");
        assert_eq!(messages[0].provider_id, "anthropic");
        assert_eq!(messages[0].tokens.input, 8);
        assert_eq!(messages[0].timestamp, 1_779_876_000_100);
    }

    #[test]
    fn test_tool_result_repeated_in_same_record_is_not_counted_twice() {
        let content = r#"{"type":"tool_result","timestamp":"2026-05-27T10:00:00.000Z","model":"anthropic/claude-4-6-sonnet","tool_result":{"tool_use_id":"toolu_same","tool_output":{"output":"abcdefghijklmnop","input_tokens":4}},"message":{"content":[{"type":"tool_result","tool_use_id":"toolu_same","tool_output":{"output":"abcdefghijklmnop","input_tokens":4}}]}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 4);
    }

    #[test]
    fn test_tool_result_with_explicit_token_metadata_is_counted() {
        let content = r#"{"type":"user","timestamp":"2026-05-27T10:00:00.000Z","message":{"model":"claude-sonnet-4-6","content":[{"type":"tool_result","tool_use_id":"toolu_metadata","tool_output":{"output":"abcdefghijklmnopqrstuvwxyzabcd","input_tokens":3}}]}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 3);
        assert_eq!(messages[0].tokens.output, 0);
        let expected_dedup_key = format!(
            "claude:tool_result:{}:tool_result:toolu_metadata",
            messages[0].session_id
        );
        assert_eq!(
            messages[0].dedup_key.as_deref(),
            Some(expected_dedup_key.as_str())
        );
        assert_eq!(messages[0].message_count, 0);
    }

    #[test]
    fn test_assistant_usage_with_tool_use_is_not_estimated_from_prompt_text() {
        let content = r#"{"type":"assistant","timestamp":"2026-05-27T10:00:00.000Z","message":{"id":"msg_tool_use","model":"claude-sonnet-4-6","content":[{"type":"tool_use","id":"toolu_1","name":"Read","input":{"file_path":"/tmp/large.txt"}}],"usage":{"input_tokens":100,"output_tokens":50}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 100);
        assert_eq!(messages[0].tokens.output, 50);
    }

    #[test]
    fn test_anthropic_prefixed_claude_model_is_canonicalized() {
        let content = r#"{"type":"assistant","timestamp":"2026-05-27T10:00:00.000Z","message":{"model":"anthropic/claude-4-6-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "claude-sonnet-4-6");
        assert_eq!(messages[0].provider_id, "anthropic");
    }

    #[test]
    fn test_multi_provider_models_infer_provider_from_model() {
        let content = r#"{"type":"assistant","timestamp":"2026-02-18T10:00:00.000Z","message":{"model":"claude-opus-4-6","usage":{"input_tokens":100,"output_tokens":10}}}
{"type":"assistant","timestamp":"2026-02-18T10:00:01.000Z","message":{"model":"gpt-5.3-codex","usage":{"input_tokens":200,"output_tokens":20}}}
{"type":"assistant","timestamp":"2026-02-18T10:00:02.000Z","message":{"model":"gemini-3-flash-preview","usage":{"input_tokens":300,"output_tokens":30}}}
{"type":"assistant","timestamp":"2026-02-18T10:00:03.000Z","message":{"model":"MiniMax-M2.1","usage":{"input_tokens":400,"output_tokens":40}}}
{"type":"assistant","timestamp":"2026-02-18T10:00:04.000Z","message":{"model":"<synthetic>","usage":{"input_tokens":500,"output_tokens":50}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        // The `<synthetic>` placeholder row is dropped (Claude Code fabricates
        // it locally; it never hit a real model), leaving four real models.
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].provider_id, "anthropic");
        assert_eq!(messages[1].provider_id, "openai");
        assert_eq!(messages[2].provider_id, "google");
        assert_eq!(messages[3].provider_id, "minimax");
    }

    #[test]
    fn test_synthetic_placeholder_model_is_dropped() {
        let content = r#"{"type":"assistant","timestamp":"2026-02-18T10:00:00.000Z","message":{"model":"claude-opus-4-6","usage":{"input_tokens":100,"output_tokens":10}}}
{"type":"assistant","timestamp":"2026-02-18T10:00:04.000Z","message":{"model":"<synthetic>","usage":{"input_tokens":500,"output_tokens":50}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "claude-opus-4-6");
    }

    #[test]
    fn test_multi_provider_models_prefer_specific_model_over_default_anthropic_hint() {
        let content = r#"{"type":"assistant","provider":"anthropic","timestamp":"2026-02-18T10:00:00.000Z","message":{"model":"gpt-5.3-codex","usage":{"input_tokens":200,"output_tokens":20}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "gpt-5.3-codex");
        assert_eq!(messages[0].provider_id, "openai");
    }

    #[test]
    fn test_multi_provider_models_preserve_reseller_provider_hint() {
        let content = r#"{"type":"assistant","timestamp":"2026-02-18T10:00:00.000Z","message":{"provider":"openrouter/anthropic","model":"claude-opus-4-6","usage":{"input_tokens":100,"output_tokens":10}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "claude-opus-4-6");
        assert_eq!(messages[0].provider_id, "openrouter");
    }

    #[test]
    fn test_headless_json_output() {
        let content = r#"{"type":"message","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":120,"output_tokens":60,"cache_read_input_tokens":10}}}"#;
        let file = tempfile::Builder::new().suffix(".json").tempfile().unwrap();
        std::fs::write(file.path(), content).unwrap();

        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "claude-3-5-sonnet");
        assert_eq!(messages[0].tokens.input, 120);
        assert_eq!(messages[0].tokens.output, 60);
        assert_eq!(messages[0].tokens.cache_read, 10);
    }

    #[test]
    fn test_headless_json_output_drops_synthetic_placeholder() {
        let content = r#"{"type":"message","message":{"model":"<synthetic>","usage":{"input_tokens":120,"output_tokens":60}}}"#;
        let file = tempfile::Builder::new().suffix(".json").tempfile().unwrap();
        std::fs::write(file.path(), content).unwrap();

        assert!(parse_claude_file(file.path()).is_empty());
    }

    #[test]
    fn test_headless_stream_output_drops_synthetic_placeholder() {
        let content = r#"{"type":"message_start","timestamp":"2025-01-01T00:00:00Z","message":{"id":"msg_1","model":"<synthetic>","usage":{"input_tokens":200}}}
{"type":"message_delta","usage":{"output_tokens":80}}
{"type":"message_stop"}"#;
        let file = create_test_file(content);

        assert!(parse_claude_file(file.path()).is_empty());
    }

    #[test]
    fn test_headless_json_output_infers_subprovider() {
        let content = r#"{"type":"message","message":{"model":"gpt-5.3-codex","usage":{"input_tokens":120,"output_tokens":60,"cache_read_input_tokens":10}}}"#;
        let file = tempfile::Builder::new().suffix(".json").tempfile().unwrap();
        std::fs::write(file.path(), content).unwrap();

        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "gpt-5.3-codex");
        assert_eq!(messages[0].provider_id, "openai");
    }

    #[test]
    fn test_headless_json_output_keeps_workspace_metadata() {
        let content = r#"{"type":"message","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":120,"output_tokens":60,"cache_read_input_tokens":10}}}"#;
        let (_dir, path) = create_project_file(content, "myproject", "session.json");

        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].workspace_key.as_deref(), Some("myproject"));
        assert_eq!(messages[0].workspace_label.as_deref(), Some("myproject"));
    }

    #[test]
    fn test_headless_stream_output() {
        let content = r#"{"type":"message_start","timestamp":"2025-01-01T00:00:00Z","message":{"id":"msg_1","model":"claude-3-5-sonnet","usage":{"input_tokens":200,"cache_read_input_tokens":20,"cache_creation_input_tokens":5}}}
{"type":"message_delta","usage":{"output_tokens":80}}
{"type":"message_stop"}"#;
        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "claude-3-5-sonnet");
        assert_eq!(messages[0].tokens.input, 200);
        assert_eq!(messages[0].tokens.output, 80);
        assert_eq!(messages[0].tokens.cache_read, 20);
        assert_eq!(messages[0].tokens.cache_write, 5);
    }

    #[test]
    fn test_headless_stream_output_infers_subprovider() {
        let content = r#"{"type":"message_start","timestamp":"2026-02-18T10:00:00Z","message":{"id":"msg_1","model":"gemini-3-pro-preview","usage":{"input_tokens":200,"cache_read_input_tokens":20}}}
{"type":"message_delta","usage":{"output_tokens":80}}
{"type":"message_stop"}"#;
        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "gemini-3-pro-preview");
        assert_eq!(messages[0].provider_id, "google");
        assert_eq!(messages[0].tokens.input, 200);
        assert_eq!(messages[0].tokens.output, 80);
    }

    #[test]
    fn test_workspace_metadata_from_claude_project_path() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;
        let (_dir, path) = create_project_file(content, "myproject", "session.jsonl");

        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].workspace_key, Some("myproject".to_string()));
        assert_eq!(messages[0].workspace_label, Some("myproject".to_string()));
    }

    #[test]
    fn test_wrapper_transcript_with_usage_is_parsed() {
        let content = r#"{"type":"user","timestamp":"2026-04-01T10:00:00.000Z","message":{"content":"Wrapped prompt"}}
{"type":"assistant","timestamp":"2026-04-01T10:00:01.000Z","requestId":"req_wrapper","message":{"id":"msg_wrapper","model":"claude-sonnet-4","usage":{"input_tokens":123,"output_tokens":45,"cache_read_input_tokens":67,"cache_creation_input_tokens":8}}}"#;
        let (_dir, path) = create_transcript_file(content, "ses_123456789012345678901234567.jsonl");

        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].session_id, "ses_123456789012345678901234567");
        assert_eq!(messages[0].model_id, "claude-sonnet-4");
        assert_eq!(messages[0].tokens.input, 123);
        assert_eq!(messages[0].tokens.output, 45);
        assert_eq!(messages[0].tokens.cache_read, 67);
        assert_eq!(messages[0].tokens.cache_write, 8);
        assert_eq!(messages[0].workspace_key, None);
        assert_eq!(messages[0].workspace_label, None);
    }

    #[test]
    fn test_wrapper_transcript_without_usage_is_skipped() {
        let content = r#"{"type":"user","timestamp":"2026-04-01T10:00:00.000Z","message":{"content":"Wrapped prompt"}}
{"type":"tool_use","timestamp":"2026-04-01T10:00:01.000Z","message":{"content":"Run tool"}}
{"type":"tool_result","timestamp":"2026-04-01T10:00:02.000Z","message":{"content":"Tool result"}}"#;
        let (_dir, path) = create_transcript_file(content, "ses_765432109876543210987654321.jsonl");

        let messages = parse_claude_file(&path);

        assert!(
            messages.is_empty(),
            "wrapper transcripts without usage metadata must not be estimated"
        );
    }

    #[test]
    fn test_bare_transcript_with_tool_outputs_is_not_estimated() {
        let content = r#"{"type":"tool_use","timestamp":"2026-04-01T10:00:00.000Z","tool_name":"read","tool_input":{"filePath":"/src/main.rs"}}
{"type":"tool_result","timestamp":"2026-04-01T10:00:01.000Z","tool_name":"read","tool_input":{"filePath":"/src/main.rs"},"tool_output":{"output":"fn main() {\n    println!(\"Hello, world!\");\n}\n"}}
{"type":"tool_use","timestamp":"2026-04-01T10:00:02.000Z","tool_name":"bash","tool_input":{"command":"cargo build"}}
{"type":"tool_result","timestamp":"2026-04-01T10:00:03.000Z","tool_name":"bash","tool_input":{"command":"cargo build"},"tool_output":{"output":"   Compiling myproject v0.1.0\n    Finished dev [unoptimized + debuginfo] target(s) in 2.34s\n"}}"#;
        let (_dir, path) = create_transcript_file(content, "ses_aabbccdd11223344556677889.jsonl");

        let messages = parse_claude_file(&path);

        assert!(
            messages.is_empty(),
            "bare transcripts with only tool outputs must not produce estimated token messages"
        );
    }

    #[test]
    fn test_project_transcript_with_tool_outputs_is_not_estimated() {
        let content = r#"{"type":"tool_result","timestamp":"2026-04-01T10:00:01.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_001","content":[{"type":"text","text":"fn main() { println!(\"hello\"); }"}]}]}}"#;
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join("myproject")
            .join("ses_project123.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();

        let messages = parse_claude_file(&path);

        assert!(
            messages.is_empty(),
            "the assistant turn that follows already bills this content"
        );
    }

    #[test]
    fn test_reported_input_is_not_inflated_by_tool_result_text() {
        // A real transcript's shape: no metadata on the tool result, and the
        // next turn reporting that text under cache_creation_input_tokens.
        let content = r#"{"type":"user","timestamp":"2026-04-01T10:00:00.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_001","content":"fn main() { println!(\"hello\"); }"}]}}
{"type":"assistant","timestamp":"2026-04-01T10:00:01.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-sonnet-4-6","usage":{"input_tokens":2,"cache_creation_input_tokens":1551,"cache_read_input_tokens":88518,"output_tokens":367}}}"#;
        let (_dir, path) = create_project_file(content, "myproject", "ses_inflation1122.jsonl");

        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 2);
        assert_eq!(messages[0].tokens.cache_write, 1551);
        assert_eq!(messages[0].tokens.cache_read, 88518);
        assert_eq!(messages[0].tokens.output, 367);
    }

    #[test]
    fn test_bare_transcript_with_explicit_tool_result_tokens_is_counted() {
        // Nothing is char-estimated, but an explicit count is still honored.
        let content = r#"{"type":"tool_result","timestamp":"2026-04-01T10:00:01.000Z","tool_name":"read","input_tokens":42,"tool_output":{"output":"fn main() {\n    println!(\"Hello, world!\");\n}\n"}}"#;
        let (_dir, path) = create_transcript_file(content, "ses_explicit112233445566778899.jsonl");

        let messages = parse_claude_file(&path);

        assert_eq!(
            messages.len(),
            1,
            "bare transcripts must still count explicit tool-result token usage"
        );
        assert_eq!(messages[0].tokens.input, 42);
    }

    #[test]
    fn test_transcripts_dir_under_project_keeps_its_workspace() {
        let content = r#"{"type":"tool_result","timestamp":"2026-04-01T10:00:01.000Z","tool_name":"read","input_tokens":42,"tool_output":{"output":"fn main() {\n    println!(\"Hello, world!\");\n}\n"}}"#;
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir
            .path()
            .join("projects")
            .join("myproject")
            .join("transcripts")
            .join("ses_scoped112233445566778899.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();

        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].workspace_key, Some("myproject".to_string()));
    }

    // --- Sidechain / Agent tracking tests ---

    /// Helper: create a sidechain JSONL file and optional meta sidecar in a nested layout.
    fn create_sidechain_files(
        project: &str,
        parent_session: &str,
        agent_file_stem: &str,
        jsonl_content: &str,
        meta_content: Option<&str>,
    ) -> (TempDir, std::path::PathBuf) {
        let temp_dir = tempfile::tempdir().unwrap();
        let subagents_dir = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join(project)
            .join(parent_session)
            .join("subagents");
        std::fs::create_dir_all(&subagents_dir).unwrap();

        let jsonl_path = subagents_dir.join(format!("{}.jsonl", agent_file_stem));
        std::fs::write(&jsonl_path, jsonl_content).unwrap();

        if let Some(meta) = meta_content {
            let meta_path = subagents_dir.join(format!("{}.meta.json", agent_file_stem));
            std::fs::write(&meta_path, meta).unwrap();
        }

        (temp_dir, jsonl_path)
    }

    #[test]
    fn test_sidechain_nested_with_meta_sidecar() {
        let jsonl = r#"{"type":"user","isSidechain":true,"sessionId":"parent-uuid-001","agentId":"abc123","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Find files"}}
{"type":"assistant","isSidechain":true,"sessionId":"parent-uuid-001","agentId":"abc123","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_s01","message":{"id":"msg_s01","model":"claude-3-5-sonnet","usage":{"input_tokens":200,"output_tokens":80,"cache_read_input_tokens":50}}}"#;
        let meta = r#"{"agentType":"explore","description":"Find session creation UI"}"#;

        let (_dir, path) = create_sidechain_files(
            "myproject",
            "parent-uuid-001",
            "agent-abc123",
            jsonl,
            Some(meta),
        );
        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Explore".to_string()),
            "Should resolve agent name from meta sidecar and normalize"
        );
        assert_eq!(
            messages[0].session_id, "parent-uuid-001",
            "Should use parent session ID from transcript, not filename"
        );
        assert_eq!(messages[0].tokens.input, 200);
        assert_eq!(messages[0].tokens.output, 80);
        assert_eq!(messages[0].tokens.cache_read, 50);
    }

    #[test]
    fn test_sidechain_nested_without_meta_falls_back() {
        let jsonl = r#"{"type":"user","isSidechain":true,"sessionId":"parent-uuid-002","agentId":"def456","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Do something"}}
{"type":"assistant","isSidechain":true,"sessionId":"parent-uuid-002","agentId":"def456","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_s02","message":{"id":"msg_s02","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":40}}}"#;

        let (_dir, path) =
            create_sidechain_files("myproject", "parent-uuid-002", "agent-def456", jsonl, None);
        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Claude Code Subagent".to_string()),
            "Without meta sidecar, should fall back to generic label"
        );
        assert_eq!(messages[0].session_id, "parent-uuid-002");
    }

    /// Helper: create a deep nested-layout workflow transcript
    /// `.../projects/<project>/<parent_session>/subagents/workflows/<wf>/<agent_stem>.jsonl`.
    fn create_workflow_files(
        project: &str,
        parent_session: &str,
        workflow: &str,
        file_stem: &str,
        jsonl_content: &str,
        meta_content: Option<&str>,
    ) -> (TempDir, std::path::PathBuf) {
        let temp_dir = tempfile::tempdir().unwrap();
        let workflow_dir = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join(project)
            .join(parent_session)
            .join("subagents")
            .join("workflows")
            .join(workflow);
        std::fs::create_dir_all(&workflow_dir).unwrap();

        let jsonl_path = workflow_dir.join(format!("{}.jsonl", file_stem));
        std::fs::write(&jsonl_path, jsonl_content).unwrap();

        if let Some(meta) = meta_content {
            let meta_path = workflow_dir.join(format!("{}.meta.json", file_stem));
            std::fs::write(&meta_path, meta).unwrap();
        }

        (temp_dir, jsonl_path)
    }

    #[test]
    fn test_workflow_agent_transcript_counts_tokens() {
        // #815: agent-*.jsonl nested under subagents/workflows/<wf>/ is a real
        // transcript and its usage must be counted, keyed to the parent session.
        let jsonl = r#"{"type":"user","isSidechain":true,"sessionId":"wf-parent-001","agentId":"wfa1","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"do work"}}
{"type":"assistant","isSidechain":true,"sessionId":"wf-parent-001","agentId":"wfa1","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_wf1","message":{"id":"msg_wf1","model":"claude-3-5-sonnet","usage":{"input_tokens":500,"output_tokens":200,"cache_read_input_tokens":100,"cache_creation_input_tokens":40}}}"#;
        let meta = r#"{"agentType":"workflow-subagent","spawnDepth":1}"#;

        let (_dir, path) = create_workflow_files(
            "myproject",
            "wf-parent-001",
            "wf_de048031",
            "agent-wfa1",
            jsonl,
            Some(meta),
        );
        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].session_id, "wf-parent-001",
            "deep nested transcript must key to the parent session, not the file/workflow"
        );
        assert_eq!(messages[0].tokens.input, 500);
        assert_eq!(messages[0].tokens.output, 200);
        assert_eq!(messages[0].tokens.cache_read, 100);
        assert_eq!(messages[0].tokens.cache_write, 40);
        assert_eq!(
            messages[0].agent,
            Some("Workflow Subagent".to_string()),
            "Tier 1 meta sidecar next to the deep nested transcript should resolve the name"
        );
    }

    #[test]
    fn test_workflow_journal_not_ingested() {
        // #815 CRITICAL: journal.jsonl is workflow orchestration metadata, not a
        // transcript. Even if it grows lines that superficially resemble usage, the
        // parser must drop the whole file.
        let journal = r#"{"type":"started","key":"v2:abc","agentId":"wfa1"}
{"type":"result","key":"v2:abc","agentId":"wfa1","result":{"verdict":"needs_fixes","summary":"Input tokens are estimated"}}
{"type":"assistant","isSidechain":true,"sessionId":"wf-parent-002","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_j","message":{"id":"msg_j","model":"claude-3-5-sonnet","usage":{"input_tokens":9999,"output_tokens":9999}}}"#;

        let (_dir, path) = create_workflow_files(
            "myproject",
            "wf-parent-002",
            "wf_journal",
            "journal",
            journal,
            None,
        );
        assert_eq!(path.file_name().unwrap().to_str().unwrap(), "journal.jsonl");
        let messages = parse_claude_file(&path);

        assert!(
            messages.is_empty(),
            "journal.jsonl must never be ingested, even with usage-shaped lines; got {:?}",
            messages
        );
    }

    #[test]
    fn test_tier2_deep_nested_workflow_recovers_agent() {
        // Deep nested layout without a meta sidecar: agent name must be recovered
        // from the parent session tool_use, proving find_parent_session_path walks
        // up past the extra workflows/<wf>/ levels.
        let temp_dir = tempfile::tempdir().unwrap();
        let project_dir = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join("myproject");
        std::fs::create_dir_all(&project_dir).unwrap();

        let parent_session_id = "deep-parent-uuid";
        let parent_content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"id":"msg_dp","model":"claude-3-5-sonnet","role":"assistant","content":[{"type":"tool_use","id":"toolu_deep","name":"Agent","input":{"subagent_type":"code-reviewer","prompt":"review"}}],"usage":{"input_tokens":80,"output_tokens":40}}}
{"type":"user","timestamp":"2024-12-01T10:00:01.000Z","message":{"role":"user","content":[{"tool_use_id":"toolu_deep","type":"tool_result","content":[{"type":"text","text":"agentId: deepagent1 (use SendMessage)"}]}]}}"#;
        std::fs::write(
            project_dir.join(format!("{}.jsonl", parent_session_id)),
            parent_content,
        )
        .unwrap();

        let workflow_dir = project_dir
            .join(parent_session_id)
            .join("subagents")
            .join("workflows")
            .join("wf_deep");
        std::fs::create_dir_all(&workflow_dir).unwrap();
        let sidechain_content = r#"{"type":"user","isSidechain":true,"sessionId":"deep-parent-uuid","agentId":"deepagent1","timestamp":"2024-12-01T10:00:00.500Z","message":{"content":"task"}}
{"type":"assistant","isSidechain":true,"sessionId":"deep-parent-uuid","agentId":"deepagent1","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_deep","message":{"id":"msg_deep","model":"claude-3-5-sonnet","usage":{"input_tokens":300,"output_tokens":120}}}"#;
        let sidechain_path = workflow_dir.join("agent-deepagent1.jsonl");
        std::fs::write(&sidechain_path, sidechain_content).unwrap();

        let messages = parse_claude_file(&sidechain_path);

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Code Reviewer".to_string()),
            "Tier 2 must resolve the agent name across the deep workflows/<wf>/ nesting"
        );
        assert_eq!(messages[0].session_id, parent_session_id);
        assert_eq!(messages[0].tokens.input, 300);
    }

    #[test]
    fn test_sidechain_flat_legacy_layout() {
        // Flat layout: agent file lives directly under the project dir, no meta sidecar
        let jsonl = r#"{"type":"user","isSidechain":true,"sessionId":"legacy-session-001","agentId":"ac0c74c","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Warmup"}}
{"type":"assistant","isSidechain":true,"sessionId":"legacy-session-001","agentId":"ac0c74c","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_l01","message":{"id":"msg_l01","model":"claude-3-5-sonnet","usage":{"input_tokens":150,"output_tokens":60}}}"#;

        let (_dir, path) = create_project_file(jsonl, "myproject", "agent-ac0c74c.jsonl");
        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Claude Code Subagent".to_string()),
            "Legacy flat layout has no meta → Tier 3 fallback"
        );
        assert_eq!(
            messages[0].session_id, "legacy-session-001",
            "Should use parent session ID from transcript body"
        );
    }

    #[test]
    fn test_sidechain_session_id_correction() {
        // Multiple sidechain files from the same parent should share the parent's session_id
        let make_jsonl = |agent_id: &str, req: &str, msg: &str| {
            format!(
                r#"{{"type":"user","isSidechain":true,"sessionId":"shared-parent-uuid","agentId":"{agent_id}","timestamp":"2024-12-01T10:00:00.000Z","message":{{"content":"task"}}}}
{{"type":"assistant","isSidechain":true,"sessionId":"shared-parent-uuid","agentId":"{agent_id}","timestamp":"2024-12-01T10:00:01.000Z","requestId":"{req}","message":{{"id":"{msg}","model":"claude-3-5-sonnet","usage":{{"input_tokens":100,"output_tokens":50}}}}}}"#
            )
        };

        let (_dir1, path1) = create_sidechain_files(
            "myproject",
            "shared-parent-uuid",
            "agent-aaa",
            &make_jsonl("aaa", "req_a", "msg_a"),
            Some(r#"{"agentType":"explore"}"#),
        );
        let (_dir2, path2) = create_sidechain_files(
            "myproject",
            "shared-parent-uuid",
            "agent-bbb",
            &make_jsonl("bbb", "req_b", "msg_b"),
            Some(r#"{"agentType":"executor"}"#),
        );
        let (_dir3, path3) = create_sidechain_files(
            "myproject",
            "shared-parent-uuid",
            "agent-ccc",
            &make_jsonl("ccc", "req_c", "msg_c"),
            None,
        );

        let msgs1 = parse_claude_file(&path1);
        let msgs2 = parse_claude_file(&path2);
        let msgs3 = parse_claude_file(&path3);

        // All three should share the parent session ID
        assert_eq!(msgs1[0].session_id, "shared-parent-uuid");
        assert_eq!(msgs2[0].session_id, "shared-parent-uuid");
        assert_eq!(msgs3[0].session_id, "shared-parent-uuid");

        // Agent names should differ
        assert_eq!(msgs1[0].agent, Some("Explore".to_string()));
        assert_eq!(msgs2[0].agent, Some("Executor".to_string()));
        assert_eq!(msgs3[0].agent, Some("Claude Code Subagent".to_string()));
    }

    #[test]
    fn test_sidechain_token_totals_preserved() {
        // Verify that sidechain parsing doesn't change token accounting
        let sidechain_jsonl = r#"{"type":"user","isSidechain":true,"sessionId":"parent-001","agentId":"xyz","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"task"}}
{"type":"assistant","isSidechain":true,"sessionId":"parent-001","agentId":"xyz","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_t1","message":{"id":"msg_t1","model":"claude-3-5-sonnet","usage":{"input_tokens":1000,"output_tokens":500,"cache_read_input_tokens":200,"cache_creation_input_tokens":100}}}
{"type":"assistant","isSidechain":true,"sessionId":"parent-001","agentId":"xyz","timestamp":"2024-12-01T10:00:02.000Z","requestId":"req_t2","message":{"id":"msg_t2","model":"claude-3-5-sonnet","usage":{"input_tokens":800,"output_tokens":300,"cache_read_input_tokens":150,"cache_creation_input_tokens":50}}}"#;

        let (_dir, path) = create_sidechain_files(
            "myproject",
            "parent-001",
            "agent-xyz",
            sidechain_jsonl,
            Some(r#"{"agentType":"code-reviewer"}"#),
        );
        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 2);

        let total_input: i64 = messages.iter().map(|m| m.tokens.input).sum();
        let total_output: i64 = messages.iter().map(|m| m.tokens.output).sum();
        let total_cache_read: i64 = messages.iter().map(|m| m.tokens.cache_read).sum();
        let total_cache_write: i64 = messages.iter().map(|m| m.tokens.cache_write).sum();

        assert_eq!(total_input, 1800, "input: 1000 + 800");
        assert_eq!(total_output, 800, "output: 500 + 300");
        assert_eq!(total_cache_read, 350, "cache_read: 200 + 150");
        assert_eq!(total_cache_write, 150, "cache_write: 100 + 50");

        // Both messages should have the same agent
        assert_eq!(messages[0].agent, Some("Code Reviewer".to_string()));
        assert_eq!(messages[1].agent, Some("Code Reviewer".to_string()));
    }

    #[test]
    fn test_main_session_no_agent_regression() {
        // Non-sidechain (main session) files must produce agent: None
        let content = r#"{"type":"user","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"Hello"}}
{"type":"assistant","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_m01","message":{"id":"msg_m01","model":"claude-3-5-sonnet","usage":{"input_tokens":500,"output_tokens":200}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:02.000Z","requestId":"req_m02","message":{"id":"msg_m02","model":"claude-3-5-sonnet","usage":{"input_tokens":600,"output_tokens":250}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 2);
        assert_eq!(
            messages[0].agent, None,
            "Main session messages must not have an agent"
        );
        assert_eq!(messages[1].agent, None);
    }

    #[test]
    fn test_main_session_with_is_sidechain_false() {
        // Explicit isSidechain: false should be treated as main session
        let content = r#"{"type":"assistant","isSidechain":false,"timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;

        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent, None,
            "isSidechain=false should not set agent"
        );
    }

    #[test]
    fn test_sidechain_dedup_preserves_agent() {
        // Streaming duplicates within a sidechain file should still carry the agent
        let jsonl = r#"{"type":"user","isSidechain":true,"sessionId":"parent-dedup","agentId":"dd1","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"task"}}
{"type":"assistant","isSidechain":true,"sessionId":"parent-dedup","agentId":"dd1","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_d1","message":{"id":"msg_d1","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":30}}}
{"type":"assistant","isSidechain":true,"sessionId":"parent-dedup","agentId":"dd1","timestamp":"2024-12-01T10:00:01.100Z","requestId":"req_d1","message":{"id":"msg_d1","model":"claude-3-5-sonnet","usage":{"input_tokens":10,"output_tokens":300}}}"#;

        let (_dir, path) = create_sidechain_files(
            "myproject",
            "parent-dedup",
            "agent-dd1",
            jsonl,
            Some(r#"{"agentType":"architect"}"#),
        );
        let messages = parse_claude_file(&path);

        assert_eq!(
            messages.len(),
            1,
            "Streaming duplicates should collapse to one"
        );
        assert_eq!(
            messages[0].tokens.output, 300,
            "Should keep max output_tokens"
        );
        assert_eq!(
            messages[0].agent,
            Some("Architect".to_string()),
            "Deduped message should retain agent"
        );
        assert_eq!(messages[0].session_id, "parent-dedup");
    }

    #[test]
    fn test_sidechain_meta_with_omc_prefix_agent() {
        // Meta file might contain oh-my-claudecode: prefixed agent types
        let jsonl = r#"{"type":"user","isSidechain":true,"sessionId":"parent-omc","agentId":"omc1","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"task"}}
{"type":"assistant","isSidechain":true,"sessionId":"parent-omc","agentId":"omc1","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_omc","message":{"id":"msg_omc","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;

        let (_dir, path) = create_sidechain_files(
            "myproject",
            "parent-omc",
            "agent-omc1",
            jsonl,
            Some(r#"{"agentType":"oh-my-claudecode:code-reviewer"}"#),
        );
        let messages = parse_claude_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Code Reviewer".to_string()),
            "Should strip oh-my-claudecode: prefix and normalize"
        );
    }

    #[test]
    fn test_sidechain_without_session_id_uses_filename() {
        // Edge case: sidechain entry without sessionId should fall back to filename stem
        let jsonl = r#"{"type":"user","isSidechain":true,"agentId":"noid","timestamp":"2024-12-01T10:00:00.000Z","message":{"content":"task"}}
{"type":"assistant","isSidechain":true,"agentId":"noid","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_no","message":{"id":"msg_no","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;

        let file = create_test_file(jsonl);
        let messages = parse_claude_file(file.path());

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Claude Code Subagent".to_string()),
            "Still detected as sidechain"
        );
        // session_id should be the file stem (fallback)
        let expected_stem = file
            .path()
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(messages[0].session_id, expected_stem);
    }

    // --- Tier 2: parent session tool_use inference tests ---

    #[test]
    fn test_tier2_recovers_agent_from_parent_tool_use() {
        // Nested layout: sidechain without meta, but parent session has matching tool_use
        let temp_dir = tempfile::tempdir().unwrap();
        let project_dir = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join("myproject");
        std::fs::create_dir_all(&project_dir).unwrap();

        // Create parent session file with tool_use (Agent) and tool_result (agentId)
        let parent_session_id = "parent-tier2-uuid";
        let parent_content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"id":"msg_p1","model":"claude-3-5-sonnet","role":"assistant","content":[{"type":"tool_use","id":"toolu_abc","name":"Agent","input":{"subagent_type":"document-specialist","prompt":"Research something"}}],"usage":{"input_tokens":100,"output_tokens":50}}}
{"type":"user","timestamp":"2024-12-01T10:00:01.000Z","message":{"role":"user","content":[{"tool_use_id":"toolu_abc","type":"tool_result","content":[{"type":"text","text":"Found the docs"},{"type":"text","text":"agentId: t2agent1 (use SendMessage with to: 't2agent1' to continue this agent)\n<usage>total_tokens: 5000</usage>"}]}]}}"#;
        let parent_path = project_dir.join(format!("{}.jsonl", parent_session_id));
        std::fs::write(&parent_path, parent_content).unwrap();

        // Create sidechain file (nested layout, no meta sidecar)
        let subagents_dir = project_dir.join(parent_session_id).join("subagents");
        std::fs::create_dir_all(&subagents_dir).unwrap();
        let sidechain_content = r#"{"type":"user","isSidechain":true,"sessionId":"parent-tier2-uuid","agentId":"t2agent1","timestamp":"2024-12-01T10:00:00.500Z","message":{"content":"Research something"}}
{"type":"assistant","isSidechain":true,"sessionId":"parent-tier2-uuid","agentId":"t2agent1","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_t2","message":{"id":"msg_t2","model":"claude-3-5-sonnet","usage":{"input_tokens":300,"output_tokens":120}}}"#;
        let sidechain_path = subagents_dir.join("agent-t2agent1.jsonl");
        std::fs::write(&sidechain_path, sidechain_content).unwrap();

        let messages = parse_claude_file(&sidechain_path);

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Document Specialist".to_string()),
            "Tier 2 should recover agent name from parent tool_use"
        );
        assert_eq!(messages[0].session_id, parent_session_id);
    }

    #[test]
    fn test_tier2_flat_layout_recovers_agent() {
        // Flat layout: sidechain file in same dir as parent, no meta sidecar
        let temp_dir = tempfile::tempdir().unwrap();
        let project_dir = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join("myproject");
        std::fs::create_dir_all(&project_dir).unwrap();

        let parent_session_id = "flat-parent-uuid";
        let parent_content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"id":"msg_fp","model":"claude-3-5-sonnet","role":"assistant","content":[{"type":"tool_use","id":"toolu_flat","name":"Agent","input":{"subagent_type":"explore","prompt":"Find files"}}],"usage":{"input_tokens":50,"output_tokens":30}}}
{"type":"user","timestamp":"2024-12-01T10:00:01.000Z","message":{"role":"user","content":[{"tool_use_id":"toolu_flat","type":"tool_result","content":[{"type":"text","text":"agentId: flatagent1 (use SendMessage)"}]}]}}"#;
        std::fs::write(
            project_dir.join(format!("{}.jsonl", parent_session_id)),
            parent_content,
        )
        .unwrap();

        let sidechain_content = r#"{"type":"user","isSidechain":true,"sessionId":"flat-parent-uuid","agentId":"flatagent1","timestamp":"2024-12-01T10:00:00.500Z","message":{"content":"task"}}
{"type":"assistant","isSidechain":true,"sessionId":"flat-parent-uuid","agentId":"flatagent1","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_flat","message":{"id":"msg_flat","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;
        std::fs::write(
            project_dir.join("agent-flatagent1.jsonl"),
            sidechain_content,
        )
        .unwrap();

        let messages = parse_claude_file(&project_dir.join("agent-flatagent1.jsonl"));

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Explore".to_string()),
            "Tier 2 should work for flat layout too"
        );
    }

    #[test]
    fn test_tier1_takes_precedence_over_tier2() {
        // When meta sidecar exists, Tier 1 wins even if parent has a different subagent_type
        let temp_dir = tempfile::tempdir().unwrap();
        let project_dir = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join("myproject");
        std::fs::create_dir_all(&project_dir).unwrap();

        let parent_session_id = "precedence-parent";
        let parent_content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"id":"msg_prec","model":"claude-3-5-sonnet","role":"assistant","content":[{"type":"tool_use","id":"toolu_prec","name":"Agent","input":{"subagent_type":"wrong-type","prompt":"task"}}],"usage":{"input_tokens":50,"output_tokens":30}}}
{"type":"user","timestamp":"2024-12-01T10:00:01.000Z","message":{"role":"user","content":[{"tool_use_id":"toolu_prec","type":"tool_result","content":[{"type":"text","text":"agentId: precagent1 done"}]}]}}"#;
        std::fs::write(
            project_dir.join(format!("{}.jsonl", parent_session_id)),
            parent_content,
        )
        .unwrap();

        let subagents_dir = project_dir.join(parent_session_id).join("subagents");
        std::fs::create_dir_all(&subagents_dir).unwrap();

        let sidechain_content = r#"{"type":"user","isSidechain":true,"sessionId":"precedence-parent","agentId":"precagent1","timestamp":"2024-12-01T10:00:00.500Z","message":{"content":"task"}}
{"type":"assistant","isSidechain":true,"sessionId":"precedence-parent","agentId":"precagent1","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_prec","message":{"id":"msg_prec2","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;
        std::fs::write(
            subagents_dir.join("agent-precagent1.jsonl"),
            sidechain_content,
        )
        .unwrap();
        std::fs::write(
            subagents_dir.join("agent-precagent1.meta.json"),
            r#"{"agentType":"code-reviewer"}"#,
        )
        .unwrap();

        let messages = parse_claude_file(&subagents_dir.join("agent-precagent1.jsonl"));

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].agent,
            Some("Code Reviewer".to_string()),
            "Tier 1 (meta sidecar) should take precedence over Tier 2 (parent lookup)"
        );
    }

    #[test]
    fn test_extract_agent_id_from_text() {
        assert_eq!(
            extract_agent_id_from_text(
                "agentId: a8f80f8f33163def2 (use SendMessage with to: 'a8f80f8f33163def2')"
            ),
            Some("a8f80f8f33163def2".to_string())
        );
        assert_eq!(
            extract_agent_id_from_text("agentId: abc123\n<usage>total_tokens: 5000</usage>"),
            Some("abc123".to_string())
        );
        assert_eq!(extract_agent_id_from_text("no agent id here"), None);
        assert_eq!(
            extract_agent_id_from_text("agentId: "),
            None,
            "Empty agent id should return None"
        );
    }

    #[test]
    fn test_sidechain_agent_id_from_stem_extracts_aside_question_suffix() {
        assert_eq!(
            sidechain_agent_id_from_stem("agent-aside_question-0320a3d71bc1d01e"),
            Some("0320a3d71bc1d01e".to_string())
        );
        assert_eq!(
            sidechain_agent_id_from_stem("agent-flatagent1"),
            Some("flatagent1".to_string())
        );
    }

    #[test]
    fn test_tier2_uses_entry_agent_id_when_filename_prefix_differs() {
        let temp_dir = tempfile::tempdir().unwrap();
        let project_dir = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join("myproject");
        std::fs::create_dir_all(&project_dir).unwrap();

        let parent_session_id = "aside-parent-uuid";
        let parent_content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"id":"msg_aside_parent","model":"claude-3-5-sonnet","role":"assistant","content":[{"type":"tool_use","id":"toolu_aside","name":"Agent","input":{"subagent_type":"writer","prompt":"Summarize findings"}}],"usage":{"input_tokens":50,"output_tokens":30}}}
{"type":"user","timestamp":"2024-12-01T10:00:01.000Z","message":{"role":"user","content":[{"tool_use_id":"toolu_aside","type":"tool_result","content":[{"type":"text","text":"agentId: 0320a3d71bc1d01e (use SendMessage)"}]}]}}"#;
        std::fs::write(
            project_dir.join(format!("{}.jsonl", parent_session_id)),
            parent_content,
        )
        .unwrap();

        let subagents_dir = project_dir.join(parent_session_id).join("subagents");
        std::fs::create_dir_all(&subagents_dir).unwrap();
        let sidechain_content = r#"{"type":"user","isSidechain":true,"sessionId":"aside-parent-uuid","agentId":"0320a3d71bc1d01e","timestamp":"2024-12-01T10:00:00.500Z","message":{"content":"task"}}
{"type":"assistant","isSidechain":true,"sessionId":"aside-parent-uuid","agentId":"0320a3d71bc1d01e","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_aside","message":{"id":"msg_aside","model":"claude-3-5-sonnet","usage":{"input_tokens":100,"output_tokens":50}}}"#;
        let sidechain_path = subagents_dir.join("agent-aside_question-0320a3d71bc1d01e.jsonl");
        std::fs::write(&sidechain_path, sidechain_content).unwrap();

        let messages = parse_claude_file(&sidechain_path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].agent, Some("Writer".to_string()));
    }

    #[test]
    fn test_parent_subagent_lookup_cache_reuses_parsed_parent_results() {
        let temp_dir = tempfile::tempdir().unwrap();
        let parent_path = temp_dir.path().join("parent.jsonl");
        let initial_parent = r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"toolu_a","name":"Agent","input":{"subagent_type":"explore"}},{"type":"tool_use","id":"toolu_b","name":"Agent","input":{"subagent_type":"executor"}}]}}
{"type":"user","message":{"content":[{"tool_use_id":"toolu_a","type":"tool_result","content":[{"type":"text","text":"agentId: cacheA"}]},{"tool_use_id":"toolu_b","type":"tool_result","content":[{"type":"text","text":"agentId: cacheB"}]}]}}"#;
        std::fs::write(&parent_path, initial_parent).unwrap();

        let mut parent_cache = ParentSubagentTypeCache::new();
        assert_eq!(
            lookup_subagent_type_in_parent(&parent_path, "cacheA", &mut parent_cache),
            Some("explore".to_string())
        );

        std::fs::write(
            &parent_path,
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"toolu_b","name":"Agent","input":{"subagent_type":"writer"}}]}}"#,
        )
        .unwrap();

        assert_eq!(
            lookup_subagent_type_in_parent(&parent_path, "cacheB", &mut parent_cache),
            Some("executor".to_string())
        );
    }

    #[test]
    fn test_tier2_multiple_agents_in_same_parent() {
        // Parent spawns multiple agents; each sidechain should get the correct type
        let temp_dir = tempfile::tempdir().unwrap();
        let project_dir = temp_dir
            .path()
            .join(".claude")
            .join("projects")
            .join("myproject");
        std::fs::create_dir_all(&project_dir).unwrap();

        let parent_session_id = "multi-agent-parent";
        let parent_content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","message":{"id":"msg_ma1","model":"claude-3-5-sonnet","role":"assistant","content":[{"type":"tool_use","id":"toolu_m1","name":"Agent","input":{"subagent_type":"explore","prompt":"find files"}}],"usage":{"input_tokens":50,"output_tokens":30}}}
{"type":"user","timestamp":"2024-12-01T10:00:01.000Z","message":{"role":"user","content":[{"tool_use_id":"toolu_m1","type":"tool_result","content":[{"type":"text","text":"agentId: multiA1 done"}]}]}}
{"type":"assistant","timestamp":"2024-12-01T10:00:02.000Z","message":{"id":"msg_ma2","model":"claude-3-5-sonnet","role":"assistant","content":[{"type":"tool_use","id":"toolu_m2","name":"Agent","input":{"subagent_type":"executor","prompt":"implement feature"}}],"usage":{"input_tokens":60,"output_tokens":40}}}
{"type":"user","timestamp":"2024-12-01T10:00:03.000Z","message":{"role":"user","content":[{"tool_use_id":"toolu_m2","type":"tool_result","content":[{"type":"text","text":"agentId: multiB2 done"}]}]}}"#;
        std::fs::write(
            project_dir.join(format!("{}.jsonl", parent_session_id)),
            parent_content,
        )
        .unwrap();

        let subagents_dir = project_dir.join(parent_session_id).join("subagents");
        std::fs::create_dir_all(&subagents_dir).unwrap();

        let make_sidechain = |agent_id: &str| {
            format!(
                r#"{{"type":"user","isSidechain":true,"sessionId":"{parent_session_id}","agentId":"{agent_id}","timestamp":"2024-12-01T10:00:00.500Z","message":{{"content":"task"}}}}
{{"type":"assistant","isSidechain":true,"sessionId":"{parent_session_id}","agentId":"{agent_id}","timestamp":"2024-12-01T10:00:01.000Z","requestId":"req_{agent_id}","message":{{"id":"msg_{agent_id}","model":"claude-3-5-sonnet","usage":{{"input_tokens":100,"output_tokens":50}}}}}}"#
            )
        };

        std::fs::write(
            subagents_dir.join("agent-multiA1.jsonl"),
            make_sidechain("multiA1"),
        )
        .unwrap();
        std::fs::write(
            subagents_dir.join("agent-multiB2.jsonl"),
            make_sidechain("multiB2"),
        )
        .unwrap();

        let msgs_a = parse_claude_file(&subagents_dir.join("agent-multiA1.jsonl"));
        let msgs_b = parse_claude_file(&subagents_dir.join("agent-multiB2.jsonl"));

        assert_eq!(
            msgs_a[0].agent,
            Some("Explore".to_string()),
            "First agent should be explore"
        );
        assert_eq!(
            msgs_b[0].agent,
            Some("Executor".to_string()),
            "Second agent should be executor"
        );
    }
}

/// S1a parser correctness ports: upstream #1376 (1h clamp after assembly),
/// #1392 (bare prompt snapshot vs real cache split), #1398 (advisor
/// `usage.iterations`). Fixtures follow the upstream tests.
#[cfg(test)]
mod s1a_tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn create_test_file(content: &str) -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(content.as_bytes()).unwrap();
        file.flush().unwrap();
        file
    }

    fn parse_claude_file(path: &Path) -> Vec<UnifiedMessage> {
        super::parse_claude_file_with_home(path, None)
    }

    #[test]
    fn test_1h_split_before_the_summed_total_survives_duplicate_assembly() {
        let split_first = r#"{"type":"assistant","timestamp":"2026-09-21T10:00:00.000Z","requestId":"req_split","sessionId":"repro","message":{"id":"msg_split","role":"assistant","model":"claude-fable-5-1","usage":{"input_tokens":0,"output_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":100000}}}}
{"type":"assistant","timestamp":"2026-09-21T10:00:01.000Z","requestId":"req_split","sessionId":"repro","message":{"id":"msg_split","role":"assistant","model":"claude-fable-5-1","usage":{"input_tokens":0,"output_tokens":0,"cache_read_input_tokens":0,"cache_creation_input_tokens":100000}}}"#;
        let file = create_test_file(split_first);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.cache_write, 100000);
        assert_eq!(messages[0].tokens.cache_write_1h, 100000);

        let total_first = r#"{"type":"assistant","timestamp":"2026-09-21T10:00:00.000Z","requestId":"req_total","sessionId":"repro","message":{"id":"msg_total","role":"assistant","model":"claude-fable-5-1","usage":{"input_tokens":0,"output_tokens":0,"cache_read_input_tokens":0,"cache_creation_input_tokens":100000}}}
{"type":"assistant","timestamp":"2026-09-21T10:00:01.000Z","requestId":"req_total","sessionId":"repro","message":{"id":"msg_total","role":"assistant","model":"claude-fable-5-1","usage":{"input_tokens":0,"output_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":100000}}}}"#;
        let file = create_test_file(total_first);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.cache_write, 100000);
        assert_eq!(messages[0].tokens.cache_write_1h, 100000);
    }

    #[test]
    fn test_1h_split_larger_than_the_final_total_is_still_clamped() {
        let content = r#"{"type":"assistant","timestamp":"2026-09-21T10:00:00.000Z","requestId":"req_c","message":{"id":"msg_c","model":"claude-fable-5-1","usage":{"cache_creation_input_tokens":100,"cache_creation":{"ephemeral_1h_input_tokens":500}}}}"#;
        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages[0].tokens.cache_write, 100);
        assert_eq!(messages[0].tokens.cache_write_1h, 100);
    }

    #[test]
    fn test_deduplication_prefers_split_over_prompt_snapshot() {
        let content = r#"{"type":"assistant","apiBlockIndex":0,"timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","content":[{"type":"thinking","thinking":"..."}],"usage":{"input_tokens":42494,"output_tokens":0}}}
{"type":"assistant","apiBlockIndex":1,"timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","content":[{"type":"text","text":"..."}],"usage":{"input_tokens":265,"output_tokens":120,"cache_read_input_tokens":42000,"cache_creation_input_tokens":0}}}"#;
        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 265);
        assert_eq!(messages[0].tokens.cache_read, 42000);
        assert_eq!(messages[0].tokens.output, 120);
    }

    #[test]
    fn test_deduplication_prefers_split_over_prompt_snapshot_when_snapshot_is_last() {
        let content = r#"{"type":"assistant","apiBlockIndex":1,"timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","content":[{"type":"text","text":"..."}],"usage":{"input_tokens":265,"output_tokens":120,"cache_read_input_tokens":42000,"cache_creation_input_tokens":0}}}
{"type":"assistant","apiBlockIndex":0,"timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","content":[{"type":"thinking","thinking":"..."}],"usage":{"input_tokens":42494,"output_tokens":0}}}"#;
        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 265);
        assert_eq!(messages[0].tokens.cache_read, 42000);
        assert_eq!(messages[0].tokens.output, 120);
    }

    #[test]
    fn test_deduplication_keeps_max_input_when_no_entry_reports_cache_split() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"some-local-model","usage":{"input_tokens":10,"output_tokens":5}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"some-local-model","usage":{"input_tokens":50,"output_tokens":5}}}"#;
        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 50);
    }

    #[test]
    fn test_deduplication_treats_zero_valued_cache_keys_as_a_reported_split() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":30,"output_tokens":5,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":30,"output_tokens":5,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}"#;
        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 30);
        assert_eq!(messages[0].tokens.cache_read, 0);
    }

    #[test]
    fn test_deduplication_keeps_input_when_a_split_entry_omits_input_tokens() {
        let content = r#"{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"input_tokens":42494,"output_tokens":0}}}
{"type":"assistant","timestamp":"2024-12-01T10:00:00.100Z","requestId":"req_001","message":{"id":"msg_001","model":"claude-3-5-sonnet","usage":{"output_tokens":120,"cache_read_input_tokens":42000,"cache_creation_input_tokens":0}}}"#;
        let file = create_test_file(content);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 42494);
        assert_eq!(messages[0].tokens.cache_read, 42000);
        assert_eq!(messages[0].tokens.output, 120);
    }

    fn usage_line(usage: &str) -> String {
        format!(
            r#"{{"type":"assistant","timestamp":"2024-12-01T10:00:00.000Z","requestId":"req_o","message":{{"id":"msg_o","model":"claude-3-5-sonnet","usage":{{{usage}}}}}}}"#
        )
    }

    fn merged_input(usages: &[&str]) -> i64 {
        let content = usages
            .iter()
            .map(|u| usage_line(u))
            .collect::<Vec<_>>()
            .join("\n");
        let file = create_test_file(&content);
        let messages = parse_claude_file(file.path());
        assert_eq!(messages.len(), 1);
        messages[0].tokens.input
    }

    #[test]
    fn test_split_reporting_does_not_depend_on_a_silent_split_line() {
        // Fork fix (not upstream): a cache-split line that omits input_tokens
        // must not mark the key as split-reporting, or a later real split
        // would take the max against the snapshot.
        let snapshot = r#""input_tokens":42494,"output_tokens":0"#;
        let silent = r#""output_tokens":120,"cache_read_input_tokens":42000,"cache_creation_input_tokens":0"#;
        let real = r#""input_tokens":265,"output_tokens":120,"cache_read_input_tokens":42000,"cache_creation_input_tokens":0"#;
        for order in [
            [snapshot, silent, real],
            [real, silent, snapshot],
            [silent, snapshot, real],
            [snapshot, real, silent],
        ] {
            assert_eq!(merged_input(&order), 265, "order {order:?}");
        }
    }

    #[test]
    fn test_an_all_zero_line_does_not_erase_a_snapshots_input() {
        // Fork fix (not upstream): zero cache keys with input 0 say nothing,
        // so they must not overwrite a bare snapshot's real input.
        let snapshot = r#""input_tokens":500,"output_tokens":0"#;
        let zeros = r#""input_tokens":0,"output_tokens":5,"cache_read_input_tokens":0,"cache_creation_input_tokens":0"#;
        assert_eq!(merged_input(&[snapshot, zeros]), 500);
        assert_eq!(merged_input(&[zeros, snapshot]), 500);
    }

    #[test]
    fn test_zero_cache_with_nonzero_input_is_a_real_final_figure() {
        // Key-less snapshots (44,939) followed by split entries whose cache keys
        // are explicit zeroes but whose input is 44,696 resolve to 44,696.
        let snapshot = r#""input_tokens":44939,"output_tokens":0"#;
        let split = r#""input_tokens":44696,"output_tokens":9,"cache_read_input_tokens":0,"cache_creation_input_tokens":0"#;
        assert_eq!(merged_input(&[snapshot, snapshot, split]), 44696);
        assert_eq!(merged_input(&[split, snapshot]), 44696);
    }

    #[test]
    fn test_merge_cached_input_ignores_a_cache_bearing_copy_with_input_zero() {
        let t = |input, cache_read| TokenBreakdown {
            input,
            cache_read,
            ..Default::default()
        };
        // Cache-bearing copy carrying input 0 (stated or missing, the cache
        // cannot tell): the snapshot's input stays.
        assert_eq!(merge_cached_input(&t(0, 42_000), &t(500, 0)), 500);
        assert_eq!(merge_cached_input(&t(500, 0), &t(0, 42_000)), 500);
        // Cache-bearing copy with a positive remainder wins over the snapshot.
        assert_eq!(merge_cached_input(&t(265, 42_000), &t(42_494, 0)), 265);
        assert_eq!(merge_cached_input(&t(42_494, 0), &t(265, 42_000)), 265);
        // Neither (a zero-cache real figure vs a snapshot) cannot be told apart
        // once cached, so max stands; the in-file merge already resolved it.
        assert_eq!(merge_cached_input(&t(44_696, 0), &t(44_939, 0)), 44_939);
    }

    fn fixture() -> Value {
        // Public, trimmed transcript from upstream #1386; main iterations sum
        // to the top-level usage.
        json!({
            "type": "assistant", "timestamp": "2026-10-02T20:10:51.000Z",
            "requestId": "req_adv", "sessionId": "repro",
            "message": {"id": "msg_adv", "model": "claude-opus-5-5", "usage": {
                "input_tokens": 4, "output_tokens": 779,
                "cache_read_input_tokens": 224791, "cache_creation_input_tokens": 1763,
                "iterations": [
                    {"type": "message", "input_tokens": 2, "output_tokens": 351,
                     "cache_read_input_tokens": 112066, "cache_creation_input_tokens": 659},
                    {"type": "advisor_message", "model": "claude-fable-5-1",
                     "input_tokens": 114995, "output_tokens": 2343,
                     "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
                    {"type": "message", "input_tokens": 2, "output_tokens": 428,
                     "cache_read_input_tokens": 112725, "cache_creation_input_tokens": 1104}
                ]
            }}
        })
    }

    fn parse(records: &[Value]) -> Vec<UnifiedMessage> {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join(".claude/projects/-tmp-repro/repro.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            &path,
            records
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        parse_claude_file(&path)
    }

    #[test]
    fn advisor_usage_is_attributed_without_recounting_main_iterations() {
        let user = json!({"type": "user", "timestamp": "2026-10-02T20:10:50.000Z",
                          "message": {"content": "review this"}});
        let messages = parse(&[user, fixture()]);
        assert_eq!(messages.len(), 2);
        let main = &messages[0];
        assert_eq!(
            (
                main.tokens.input,
                main.tokens.output,
                main.tokens.cache_read,
                main.tokens.cache_write
            ),
            (4, 779, 224791, 1763)
        );
        assert_eq!(main.message_count, 1);
        assert!(main.is_turn_start);
        assert_eq!(main.duration_ms, Some(1000));
        let advisor = &messages[1];
        assert_eq!(advisor.model_id, "claude-fable-5-1");
        assert_eq!(advisor.provider_id, "anthropic");
        assert_eq!(
            (advisor.tokens.input, advisor.tokens.output),
            (114995, 2343)
        );
        assert_eq!(
            advisor.dedup_key.as_deref(),
            Some("msg_adv:req_adv:advisor:1")
        );
        assert!(dedup_key_is_globally_stable(
            advisor.dedup_key.as_deref().unwrap()
        ));
        assert_eq!(advisor.timestamp, main.timestamp);
        assert_eq!(advisor.workspace_key, main.workspace_key);
        assert_eq!(advisor.session_id, main.session_id);
        assert_eq!(advisor.message_count, 0);
        assert!(!advisor.is_turn_start);
        assert_eq!(advisor.duration_ms, None);
    }

    #[test]
    fn advisor_usage_on_later_sidechain_duplicate_merges_complete_tokens() {
        let mut completed = fixture();
        completed["isSidechain"] = json!(true);
        let mut first = completed.clone();
        first["message"]["usage"]
            .as_object_mut()
            .unwrap()
            .remove("iterations");
        let mut partial = completed.clone();
        partial["message"]["usage"]["iterations"][1]["output_tokens"] = json!(100);
        partial["message"]["usage"]["iterations"][1]["cache_creation"] =
            json!({"ephemeral_1h_input_tokens": 30});
        completed["message"]["usage"]["iterations"][1]["cache_creation_input_tokens"] = json!(40);
        let messages = parse(&[first, partial, completed.clone(), completed]);
        assert_eq!(messages.len(), 2);
        let advisor = &messages[1];
        assert_eq!(
            (
                advisor.tokens.input,
                advisor.tokens.output,
                advisor.tokens.cache_write,
                advisor.tokens.cache_write_1h
            ),
            (114995, 2343, 40, 30)
        );
        assert_eq!(advisor.agent, messages[0].agent);
        assert!(advisor.agent.is_some());
        assert_eq!(advisor.session_id, "repro");
        assert_eq!(advisor.duration_ms, None);
    }

    #[test]
    fn advisor_usage_keeps_separate_calls_for_same_model_and_missing_request_id() {
        let mut record = fixture();
        record.as_object_mut().unwrap().remove("requestId");
        record["message"]["usage"]["iterations"] = json!([
            {"type": "advisor_message", "model": "claude-opus-5-5", "input_tokens": 10, "output_tokens": 2},
            {"type": "advisor_message", "model": "claude-opus-5-5", "input_tokens": 20, "output_tokens": 3}
        ]);
        let messages = parse(&[record.clone(), record]);
        assert_eq!(messages.len(), 3);
        assert_eq!(messages.iter().map(|m| m.tokens.input).sum::<i64>(), 34);
        assert_eq!(messages.iter().map(|m| m.tokens.output).sum::<i64>(), 784);
        assert_eq!(messages.iter().map(|m| m.message_count).sum::<i32>(), 1);
        assert_eq!(
            messages[1].dedup_key.as_deref(),
            Some("message:msg_adv:advisor:0")
        );
        assert_eq!(
            messages[2].dedup_key.as_deref(),
            Some("message:msg_adv:advisor:1")
        );
    }

    #[test]
    fn advisor_usage_does_not_invalidate_parent_for_unknown_or_malformed_iterations() {
        for iterations in [
            Value::Null,
            json!({"future": true}),
            json!([
                {"type": "message", "input_tokens": "unknown"},
                {"type": "advisor_message", "model": "claude-fable-5-1", "input_tokens": "unknown"},
                {"type": "advisor_message", "input_tokens": 100},
                {"type": "advisor_message", "model": "<synthetic>", "input_tokens": 100}
            ]),
        ] {
            let mut record = fixture();
            record["message"]["usage"]["iterations"] = iterations;
            let messages = parse(&[record]);
            assert_eq!(messages.len(), 1);
            assert_eq!(
                (messages[0].tokens.input, messages[0].tokens.output),
                (4, 779)
            );
        }
        let mut record = fixture();
        record["message"]["usage"]
            .as_object_mut()
            .unwrap()
            .remove("iterations");
        assert_eq!(parse(&[record]).len(), 1);
    }
}

#[cfg(all(test, target_arch = "aarch64", target_os = "macos"))]
mod resume_tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    /// One line of every shape the parse loop carries state across: a human
    /// turn, a response streamed in two lines whose 1-hour split arrives before
    /// its total, a summary row, a tool result with explicit tokens and a later
    /// duplicate of it, a `<synthetic>` notice (dropped, as the fork does) and a
    /// model-less tool result after it, a response with an advisor iteration, a blank line, CRLF, a
    /// line that is not JSON and one that is not UTF-8.
    fn fixture_lines() -> Vec<Vec<u8>> {
        [
            r#"{"type":"user","timestamp":"2026-10-01T10:00:00.000Z","message":{"role":"user","content":"hello"}}"#,
            r#"{"type":"assistant","timestamp":"2026-10-01T10:00:01.000Z","requestId":"req_a","message":{"id":"msg_a","model":"claude-sonnet-4-5","usage":{"input_tokens":3,"output_tokens":1,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":500}}}}"#,
            r#"{"type":"assistant","timestamp":"2026-10-01T10:00:04.000Z","requestId":"req_a","message":{"id":"msg_a","model":"claude-sonnet-4-5","usage":{"input_tokens":3,"output_tokens":50,"cache_read_input_tokens":10,"cache_creation_input_tokens":800}}}"#,
            r#"{"type":"summary","summary":"a summary","leafUuid":"leaf-1"}"#,
            r#"{"type":"user","timestamp":"2026-10-01T10:00:05.000Z","message":{"model":"claude-sonnet-4-5","content":[{"type":"tool_result","tool_use_id":"toolu_1","tool_output":{"output":"abc","input_tokens":3}}]}}"#,
            r#"{"type":"assistant","timestamp":"2026-10-01T10:00:06.000Z","message":{"id":"msg_syn","model":"<synthetic>","usage":{"input_tokens":0,"output_tokens":0}}}"#,
            r#"{"type":"user","timestamp":"2026-10-01T10:00:07.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_2","content":"XXXXXXXX"}]}}"#,
            "",
            r#"{"type":"user","timestamp":"2026-10-01T10:01:00.000Z","message":{"role":"user","content":"next"}}"#,
            r#"{"type":"assistant","timestamp":"2026-10-01T10:01:02.000Z","requestId":"req_b","message":{"id":"msg_b","model":"claude-opus-5-5","usage":{"input_tokens":4,"output_tokens":10,"iterations":[{"type":"message","input_tokens":4,"output_tokens":10},{"type":"advisor_message","model":"claude-fable-5-1","input_tokens":100,"output_tokens":5}]}}}"#,
            "{not json",
            r#"{"type":"assistant","timestamp":"2026-10-01T10:01:03.000Z","requestId":"req_b","message":{"id":"msg_b","model":"claude-opus-5-5","usage":{"input_tokens":4,"output_tokens":20,"iterations":[{"type":"message","input_tokens":4,"output_tokens":20},{"type":"advisor_message","model":"claude-fable-5-1","input_tokens":100,"output_tokens":9}]}}}"#,
            r#"{"type":"assistant","timestamp":"2026-10-01T10:01:09.000Z","message":{"id":"msg_c","model":"claude-sonnet-4-5","usage":{"input_tokens":7,"output_tokens":8}}}"#,
            r#"{"type":"user","timestamp":"2026-10-01T10:01:10.000Z","message":{"model":"claude-sonnet-4-5","content":[{"type":"tool_result","tool_use_id":"toolu_1","tool_output":{"output":"abc","input_tokens":9}}]}}"#,
        ]
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let mut bytes = line.as_bytes().to_vec();
            bytes.extend_from_slice(if index == 3 { b"\r\n" } else { b"\n" });
            bytes
        })
        .chain(std::iter::once(b"\xff\xfe not utf-8\n".to_vec()))
        .collect()
    }

    fn transcript_path(dir: &TempDir) -> std::path::PathBuf {
        let path = dir
            .path()
            .join(".claude")
            .join("projects")
            .join("-tmp-demo")
            .join("session.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        path
    }

    fn append(path: &Path, lines: &[Vec<u8>]) {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        for line in lines {
            file.write_all(line).unwrap();
        }
    }

    #[test]
    fn test_resume_from_every_line_boundary_matches_a_full_parse() {
        let lines = fixture_lines();
        for cut in 1..lines.len() {
            let dir = TempDir::new().unwrap();
            let path = transcript_path(&dir);
            append(&path, &lines[..cut]);
            let first = parse_claude_file_with_checkpoint(&path, None);
            let checkpoint = first
                .checkpoint
                .unwrap_or_else(|| panic!("a complete prefix of {cut} lines checkpoints"));

            append(&path, &lines[cut..]);
            let resumed = resume_claude_file(&path, None, &checkpoint, &first.messages)
                .unwrap_or_else(|| panic!("a transcript grown after line {cut} resumes"));
            let full = parse_claude_file_with_checkpoint(&path, None);

            assert!(full.messages.len() >= 4, "the fixture produces messages");
            assert_eq!(resumed.messages, full.messages, "messages after line {cut}");
            assert_eq!(
                resumed.checkpoint, full.checkpoint,
                "checkpoint after line {cut}"
            );
        }
    }

    #[test]
    fn test_resume_chains_across_appends() {
        let lines = fixture_lines();
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        append(&path, &lines[..2]);
        let mut parsed = parse_claude_file_with_checkpoint(&path, None);
        for chunk in [2..6, 6..11, 11..lines.len()] {
            append(&path, &lines[chunk.clone()]);
            let checkpoint = parsed.checkpoint.take().expect("every chunk ends a line");
            parsed = resume_claude_file(&path, None, &checkpoint, &parsed.messages)
                .unwrap_or_else(|| panic!("resume before lines {chunk:?}"));
        }
        let full = parse_claude_file_with_checkpoint(&path, None);
        assert_eq!(parsed.messages, full.messages);
        assert_eq!(parsed.checkpoint, full.checkpoint);
    }

    #[test]
    fn test_resume_refuses_a_rewritten_prefix_a_truncation_and_an_unchanged_file() {
        let lines = fixture_lines();
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        append(&path, &lines[..5]);
        let first = parse_claude_file_with_checkpoint(&path, None);
        let checkpoint = first.checkpoint.clone().unwrap();

        // Same size: nothing to continue.
        assert!(resume_claude_file(&path, None, &checkpoint, &first.messages).is_none());

        // Rewritten in place to the same length, then grown.
        let original = std::fs::read(&path).unwrap();
        let rewritten = String::from_utf8(original.clone()).unwrap().replacen(
            "\"output_tokens\":50",
            "\"output_tokens\":60",
            1,
        );
        assert_eq!(rewritten.len(), original.len());
        std::fs::write(&path, rewritten).unwrap();
        append(&path, &lines[5..]);
        assert!(resume_claude_file(&path, None, &checkpoint, &first.messages).is_none());

        // Truncated below the checkpoint.
        std::fs::write(&path, &original[..original.len() / 2]).unwrap();
        assert!(resume_claude_file(&path, None, &checkpoint, &first.messages).is_none());

        // Truncated, then written past the checkpoint again with other bytes.
        std::fs::write(&path, b"").unwrap();
        append(&path, &lines[1..]);
        assert!(std::fs::metadata(&path).unwrap().len() > original.len() as u64);
        assert!(resume_claude_file(&path, None, &checkpoint, &first.messages).is_none());
    }

    #[test]
    fn test_resume_refuses_cached_messages_the_checkpoint_was_not_taken_with() {
        let lines = fixture_lines();
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        append(&path, &lines[..5]);
        let first = parse_claude_file_with_checkpoint(&path, None);
        let checkpoint = first.checkpoint.clone().unwrap();
        append(&path, &lines[5..]);
        assert!(resume_claude_file(&path, None, &checkpoint, &first.messages).is_some());

        let mut changed = first.messages.clone();
        changed[0].tokens.output += 1;
        assert!(resume_claude_file(&path, None, &checkpoint, &changed).is_none());

        let shorter = &first.messages[..first.messages.len() - 1];
        assert!(resume_claude_file(&path, None, &checkpoint, shorter).is_none());

        // Retained history after the live messages does not disturb a resume.
        let mut with_retained = first.messages.clone();
        with_retained.push(first.messages[0].clone());
        assert!(resume_claude_file(&path, None, &checkpoint, &with_retained).is_some());
    }

    #[test]
    fn test_resume_refuses_checkpoint_with_corrupted_parser_state() {
        let lines = fixture_lines();
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        append(&path, &lines[..5]);
        let first = parse_claude_file_with_checkpoint(&path, None);
        let mut checkpoint = first.checkpoint.clone().unwrap();
        append(&path, &lines[5..]);
        assert!(resume_claude_file(&path, None, &checkpoint, &first.messages).is_some());

        checkpoint.corrupt_state_for_test();
        assert!(
            resume_claude_file(&path, None, &checkpoint, &first.messages).is_none(),
            "a valid-looking parser-state mutation must force a full parse"
        );
    }

    #[test]
    fn test_no_checkpoint_where_the_end_of_the_file_still_decides_the_result() {
        let timed = r#"{"type":"assistant","timestamp":"2026-10-01T10:00:01.000Z","requestId":"req_a","message":{"id":"msg_a","model":"claude-sonnet-4-5","usage":{"input_tokens":3,"output_tokens":1}}}"#;
        let cases: [(&str, String); 5] = [
            ("a last line without its newline", timed.to_string()),
            (
                "a response with no timestamp of its own or of its request",
                r#"{"type":"assistant","requestId":"req_u","message":{"id":"msg_u","model":"claude-sonnet-4-5","usage":{"input_tokens":3,"output_tokens":1}}}"#
                    .to_string()
                    + "\n",
            ),
            (
                "a tool result with no timestamp",
                r#"{"type":"user","message":{"model":"claude-sonnet-4-5","content":[{"type":"tool_result","tool_use_id":"toolu_u","tool_output":{"output":"abc","input_tokens":3}}]}}"#
                    .to_string()
                    + "\n",
            ),
            (
                "a headless stream still open",
                format!(
                    "{timed}\n{}\n",
                    r#"{"type":"message_start","message":{"model":"claude-sonnet-4-5","usage":{"input_tokens":5,"output_tokens":1}}}"#
                ),
            ),
            (
                "a completed headless message",
                format!(
                    "{timed}\n{}\n{}\n",
                    r#"{"type":"message_start","timestamp":"2026-10-01T10:00:02.000Z","message":{"model":"claude-sonnet-4-5","usage":{"input_tokens":5,"output_tokens":1}}}"#,
                    r#"{"type":"message_stop"}"#
                ),
            ),
        ];
        for (case, content) in cases {
            let dir = TempDir::new().unwrap();
            let path = transcript_path(&dir);
            std::fs::write(&path, &content).unwrap();
            let parsed = parse_claude_file_with_checkpoint(&path, None);
            assert!(!parsed.messages.is_empty(), "{case}: the fixture parses");
            assert!(parsed.checkpoint.is_none(), "{case}: no checkpoint");
        }

        // The control: the same response, timed and complete, does checkpoint.
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        std::fs::write(&path, format!("{timed}\n")).unwrap();
        assert!(parse_claude_file_with_checkpoint(&path, None)
            .checkpoint
            .is_some());

        // A `.json` transcript can be a headless document, decided by the
        // whole file. Two lines are not one JSON document, so this one is
        // read as JSONL, and still does not checkpoint.
        let json_path = path.with_extension("json");
        let second = timed.replace("msg_a", "msg_b").replace("req_a", "req_b");
        std::fs::write(&json_path, format!("{timed}\n{second}\n")).unwrap();
        let parsed = parse_claude_file_with_checkpoint(&json_path, None);
        assert_eq!(parsed.messages.len(), 2);
        assert!(parsed.checkpoint.is_none());
    }

    #[test]
    fn test_reused_message_digest_buffer_preserves_the_wire_digest() {
        let lines = fixture_lines();
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        append(&path, &lines);
        let messages = parse_claude_file_with_checkpoint(&path, None).messages;

        let mut allocating_hasher = Sha256::new();
        for message in &messages {
            let bytes = bincode::serialize(message).unwrap();
            allocating_hasher.update((bytes.len() as u64).to_le_bytes());
            allocating_hasher.update(&bytes);
        }
        let allocating_digest: [u8; 32] = allocating_hasher.finalize().into();
        assert_eq!(claude_message_digest(&messages), Some(allocating_digest));
    }

    #[test]
    fn test_checkpointed_parse_matches_the_plain_parse() {
        let lines = fixture_lines();
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        append(&path, &lines);
        let checkpointed = parse_claude_file_with_checkpoint(&path, None);
        let mut parent_cache = ParentSubagentTypeCache::new();
        let plain = parse_claude_file_internal(&path, &mut parent_cache, None, false);
        assert_eq!(checkpointed.messages, plain.messages);
        assert!(checkpointed.checkpoint.is_some());
        assert!(
            plain.checkpoint.is_none(),
            "the plain parser must not construct a discarded checkpoint"
        );
    }

    /// A usage line for the S1a rules below, each a distinct second so every
    /// cut is a line boundary.
    fn s1a_line(second: u32, usage: &str) -> Vec<u8> {
        format!(
            r#"{{"type":"assistant","timestamp":"2026-10-01T10:00:{second:02}.000Z","requestId":"req_o","message":{{"id":"msg_o","model":"claude-3-5-sonnet","usage":{{{usage}}}}}}}"#
        )
        .into_bytes()
        .into_iter()
        .chain(*b"\n")
        .collect()
    }

    /// Resume from every boundary and require the cold result, returning it.
    fn assert_resume_equals_cold_at_every_cut(lines: &[Vec<u8>]) -> Vec<UnifiedMessage> {
        for cut in 1..lines.len() {
            let dir = TempDir::new().unwrap();
            let path = transcript_path(&dir);
            append(&path, &lines[..cut]);
            let first = parse_claude_file_with_checkpoint(&path, None);
            let checkpoint = first.checkpoint.expect("a complete prefix checkpoints");
            append(&path, &lines[cut..]);
            let resumed = resume_claude_file(&path, None, &checkpoint, &first.messages)
                .unwrap_or_else(|| panic!("resume after line {cut}"));
            let full = parse_claude_file_with_checkpoint(&path, None);
            assert_eq!(resumed.messages, full.messages, "cut {cut}");
            assert_eq!(resumed.checkpoint, full.checkpoint, "cut {cut}");
        }
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        append(&path, lines);
        parse_claude_file_with_checkpoint(&path, None).messages
    }

    #[test]
    fn test_s1a_input_rule_holds_across_a_resume_in_any_order() {
        let snapshot = r#""input_tokens":42494,"output_tokens":0"#;
        let silent = r#""output_tokens":120,"cache_read_input_tokens":42000,"cache_creation_input_tokens":0"#;
        let real = r#""input_tokens":265,"output_tokens":120,"cache_read_input_tokens":42000,"cache_creation_input_tokens":0"#;
        for order in [
            [snapshot, silent, real],
            [real, silent, snapshot],
            [silent, snapshot, real],
            [snapshot, real, silent],
            [silent, real, snapshot],
            [real, snapshot, silent],
        ] {
            let lines: Vec<_> = order
                .iter()
                .enumerate()
                .map(|(i, usage)| s1a_line(i as u32, usage))
                .collect();
            let messages = assert_resume_equals_cold_at_every_cut(&lines);
            assert_eq!(messages.len(), 1);
            assert_eq!(messages[0].tokens.input, 265, "order {order:?}");
        }
    }

    #[test]
    fn test_an_all_zero_line_does_not_erase_a_snapshots_input_across_a_resume() {
        let snapshot = r#""input_tokens":500,"output_tokens":0"#;
        let zeros = r#""input_tokens":0,"output_tokens":5,"cache_read_input_tokens":0,"cache_creation_input_tokens":0"#;
        for order in [[snapshot, zeros], [zeros, snapshot]] {
            let lines: Vec<_> = order
                .iter()
                .enumerate()
                .map(|(i, usage)| s1a_line(i as u32, usage))
                .collect();
            let messages = assert_resume_equals_cold_at_every_cut(&lines);
            assert_eq!(messages[0].tokens.input, 500, "order {order:?}");
        }
    }

    #[test]
    fn test_a_1h_split_before_its_total_survives_a_resume_between_the_two_lines() {
        let lines = vec![
            s1a_line(
                0,
                r#""cache_creation":{"ephemeral_1h_input_tokens":100000}"#,
            ),
            s1a_line(1, r#""cache_creation_input_tokens":100000"#),
        ];
        let messages = assert_resume_equals_cold_at_every_cut(&lines);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.cache_write, 100000);
        assert_eq!(messages[0].tokens.cache_write_1h, 100000);
    }

    /// `date` is local-time and was derived when the prefix was first parsed,
    /// possibly under another time zone. The production entry point must
    /// re-derive it for the cached prefix: here the cache holds a deliberately
    /// wrong date (the digest and integrity digest are recomputed so the
    /// checkpoint still verifies), and the resumed prefix must carry what a
    /// cold parse derives in this process.
    #[test]
    fn test_resume_rederives_the_prefix_date() {
        let line = |n: u32| {
            format!(
                r#"{{"type":"assistant","timestamp":"2026-10-01T12:{n:02}:00.000Z","requestId":"r{n}","message":{{"id":"m{n}","model":"claude-sonnet-4-5","usage":{{"input_tokens":3,"output_tokens":1}}}}}}"#
            )
            .into_bytes()
            .into_iter()
            .chain(*b"\n")
            .collect::<Vec<u8>>()
        };
        let dir = TempDir::new().unwrap();
        let path = transcript_path(&dir);
        append(&path, &[line(0), line(1)]);
        let first = parse_claude_file_with_checkpoint(&path, None);
        let mut checkpoint = first.checkpoint.clone().unwrap();
        let mut cached = first.messages.clone();
        for message in &mut cached {
            message.date = "1999-01-01".to_string();
        }
        checkpoint.message_digest = claude_message_digest(&cached).unwrap();
        checkpoint.integrity_digest = checkpoint.computed_integrity_digest().unwrap();
        append(&path, &[line(2)]);

        let resumed = resume_claude_file(&path, None, &checkpoint, &cached).unwrap();
        let cold = parse_claude_file_with_checkpoint(&path, None);
        assert_eq!(resumed.messages, cold.messages);
        assert_ne!(resumed.messages[0].date, "1999-01-01");
    }

    #[test]
    fn test_advisor_rows_on_resumed_lines_match_a_full_parse() {
        let advisor = |output: u32| {
            format!(
                r#"{{"type":"assistant","timestamp":"2026-10-01T10:00:0{output}.000Z","requestId":"req_adv","message":{{"id":"msg_adv","model":"claude-opus-5-5","usage":{{"input_tokens":4,"output_tokens":{output},"iterations":[{{"type":"message","input_tokens":4,"output_tokens":{output}}},{{"type":"advisor_message","model":"claude-fable-5-1","input_tokens":100,"output_tokens":{output}}}]}}}}}}"#
            )
            .into_bytes()
            .into_iter()
            .chain(*b"\n")
            .collect::<Vec<u8>>()
        };
        let lines = vec![advisor(1), advisor(5), advisor(9)];
        let messages = assert_resume_equals_cold_at_every_cut(&lines);
        assert_eq!(messages.len(), 2, "parent plus one advisor row");
        let advisor_row = messages
            .iter()
            .find(|m| m.model_id.contains("fable"))
            .expect("advisor row");
        assert_eq!(advisor_row.tokens.output, 9);
    }
}

#[cfg(test)]
mod checkpoint_gate_tests {
    use super::*;
    use tempfile::TempDir;

    fn transcript(dir: &TempDir) -> std::path::PathBuf {
        let path = dir.path().join(".claude/projects/-tmp-demo/session.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        path
    }

    /// Targets other than macOS arm64 take no checkpoint; on macOS arm64 the
    /// same file checkpoints.
    #[test]
    fn test_checkpoints_exist_only_on_macos_arm64() {
        let dir = TempDir::new().unwrap();
        let path = transcript(&dir);
        std::fs::write(
            &path,
            "{\"type\":\"assistant\",\"timestamp\":\"2026-10-01T10:00:01.000Z\",\"requestId\":\"r\",\"message\":{\"id\":\"m\",\"model\":\"claude-sonnet-4-5\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n",
        )
        .unwrap();
        let parsed = parse_claude_file_with_checkpoint(&path, None);
        assert_eq!(parsed.messages.len(), 1);
        assert_eq!(parsed.checkpoint.is_some(), CLAUDE_CHECKPOINTS);
    }

    struct AlwaysErr;
    impl std::io::Read for AlwaysErr {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("EIO"))
        }
    }

    fn empty_start(context: &ClaudeFileContext) -> ClaudeParseStart {
        ClaudeParseStart {
            prefix_hasher: Some(Sha256::new()),
            consumed_offset: 0,
            messages: Vec::new(),
            state: ClaudeParseState {
                session_id: context.file_session_id.clone(),
                ..ClaudeParseState::default()
            },
        }
    }

    /// A reader that fails on every read must end the parse (it once spun),
    /// report the failure and take no checkpoint. Bounded, so a regression
    /// fails in seconds instead of hanging the suite.
    #[test]
    fn test_a_persistent_read_error_ends_the_parse() {
        let (done, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let path = Path::new("/nonexistent/.claude/projects/-tmp-demo/session.jsonl");
            let context = ClaudeFileContext::new(path, None);
            let reader = BufReader::new(AlwaysErr);
            let mut parent_cache = ParentSubagentTypeCache::new();
            let parsed = parse_claude_lines(
                path,
                &context,
                reader,
                empty_start(&context),
                &mut parent_cache,
            );
            let _ = done.send((
                parsed.messages.len(),
                parsed.checkpoint.is_none(),
                parsed.read_failed,
            ));
        });
        let outcome = result
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the parse must terminate on a persistent read error");
        assert_eq!(outcome, (0, true, true));
    }

    /// An error in the middle keeps what was read before it, flags the parse
    /// incomplete and takes no checkpoint.
    #[test]
    fn test_a_read_error_mid_file_keeps_earlier_messages_and_flags_the_parse() {
        let dir = TempDir::new().unwrap();
        let path = transcript(&dir);
        let line = |n: u32| {
            format!(
                "{{\"type\":\"assistant\",\"timestamp\":\"2026-10-01T10:00:0{n}.000Z\",\"requestId\":\"r{n}\",\"message\":{{\"id\":\"m{n}\",\"model\":\"claude-sonnet-4-5\",\"usage\":{{\"input_tokens\":3,\"output_tokens\":1}}}}}}\n"
            )
        };
        let first = line(1);
        std::fs::write(&path, format!("{first}{}", line(2))).unwrap();
        set_read_fault_for_test(&path, Some(ReadFault::ReadsAfter(first.len() as u64)));
        let parsed = parse_claude_file_with_checkpoint(&path, None);
        set_read_fault_for_test(&path, None);
        assert_eq!(parsed.messages.len(), 1);
        assert!(parsed.read_failed);
        assert!(parsed.checkpoint.is_none());
        let healthy = parse_claude_file_with_checkpoint(&path, None);
        assert_eq!(healthy.messages.len(), 2);
        assert!(!healthy.read_failed);
    }
}
