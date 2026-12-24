//! Antigravity generation database parser
//!
//! The Antigravity CLI (the terminal agent, distinct from the Antigravity IDE)
//! stores each conversation as a SQLite database under
//! `~/.gemini/antigravity-cli/conversations/<uuid>.db`; IDE extensions write the
//! same format under `~/.gemini/antigravity/conversations/<uuid>.db`, parsed
//! here for the `antigravity-extension` client. Unlike the IDE-backed
//! [`super::antigravity`] source — which depends on a *running* language server
//! reachable over RPC and caches JSONL under the config dir — the CLI usage is
//! already on disk and can be read directly. No RPC, no `antigravity sync`.
//!
//! Each `gen_metadata` row is one generation encoded as the same
//! `GeneratorMetadata` protobuf the IDE returns over
//! `GetCascadeTrajectoryGeneratorMetadata`. The repository has no `.proto` /
//! prost decoder (the IDE path receives JSON because the language server does
//! the proto→JSON conversion), so this module ships a tiny wire-format reader
//! and pulls only the few fields it needs. The field numbers below were
//! read from real databases and the protobuf descriptors of the installed
//! Antigravity binaries (`#9 + #10 == #3`, i.e. thinking + response output ==
//! total output; `#5`/cacheRead only appears once a cached prefix exists and
//! grows with the conversation). Mapping follows upstream tokscale #1611:
//!
//! - `gen_metadata.#1`            → chatModel message
//!   - `#19` (string)            → responseModel (e.g. `gemini-3-flash-a`)
//!   - `#20` (repeated `{#1: key, #2: value}` map entries) → `model_enum`
//!     (`MODEL_PLACEHOLDER_M318`), the service-side identity of the model that
//!     served the turn; sibling keys are `trajectory_id`, `last_step_index`, …
//!   - `#9.#4` = `{#1: seconds, #2: nanos}` → per-generation wall-clock time
//!     (agy <= 1.1.17; 1.1.18+ dropped it, see `read_step_timestamps`)
//!   - `#4`                      → usage message
//!     - `#1` (varint)           → model enum, `1000 + N` for
//!       `MODEL_PLACEHOLDER_M<N>` (e.g. 1132); NOT a token count
//!     - `#2` (varint)           → input tokens
//!     - `#3` (varint)           → total output tokens (`#9 + #10`)
//!     - `#4` (varint)           → cacheWrite tokens
//!     - `#5` (varint)           → cacheRead tokens
//!     - `#9` (varint)           → thinking / reasoning output tokens
//!     - `#10` (varint)          → response (text) output tokens
//!     - `#11` (string)          → responseId (dedup key)
//! - `trajectory_metadata_blob.#2` = `{#1: seconds, #2: nanos}` → created-at
//! - `trajectory_metadata_blob.#1.#1` (string)                  → workspace URI
//! - `steps` rows with `step_type = 15` (one per model turn):
//!   - `metadata.#1` = `{#1: seconds, #2: nanos}` → turn wall-clock time
//!   - `metadata.#9.#11` (string)  → responseId, same value as `usage.#11`
//!   - `metadata.#20.#3` (varint)  → generation index, same value as `gen_metadata.idx`

use super::utils::open_readonly_sqlite;
use super::{normalize_workspace_key, workspace_label_from_key, UnifiedMessage};
use crate::message_cache::{FingerprintStatus, SourceFingerprint};
use crate::source_health::NoteSqlite;
use crate::{pricing, provider_identity, TokenBreakdown};
use rusqlite::Connection;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Parse an Antigravity CLI conversation database.
pub fn parse_antigravity_cli_file(path: &Path) -> Vec<UnifiedMessage> {
    parse_antigravity_db_file(path, CLI_CLIENT)
}

/// Parse an Antigravity IDE extension conversation database
/// (`~/.gemini/antigravity/conversations/<uuid>.db`): the same `gen_metadata`
/// format as the CLI, attributed to `antigravity-extension`.
pub fn parse_antigravity_extension_file(path: &Path) -> Vec<UnifiedMessage> {
    parse_antigravity_db_file(path, EXTENSION_CLIENT)
}

/// Maximum number of parsed conversation databases kept in memory at once.
/// It has to be more than there are: a scan reads all of them in turn, so one
/// too many evicts each before its next use, and every scan parses them all
/// again (about 20 s for 3,900). It only bounds memory over long uptimes or
/// temporary-directory churn.
const MAX_PARSED_DB_MEMO_ENTRIES: usize = 65_536;

/// Identifies the code and tables that turn a database into messages, model
/// aliases included: results another version saved are not used.
pub(crate) fn db_parser_digest() -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for source in [
        include_str!("antigravity_cli.rs"),
        include_str!("mod.rs"),
        include_str!("utils.rs"),
        include_str!("../pricing/aliases.rs"),
        include_str!("../provider_identity.rs"),
    ] {
        hasher.update(source.len().to_le_bytes());
        hasher.update(source);
    }
    hasher.finalize().into()
}

/// A memo entry as `held_file` saves it.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct SavedDb {
    path: PathBuf,
    extension: bool,
    fingerprint: SourceFingerprint,
    messages: Vec<UnifiedMessage>,
}

/// The memo's entries, for the next process.
pub(crate) fn parsed_dbs() -> Vec<SavedDb> {
    let Ok(memo) = parsed_db_memo().lock() else {
        return Vec::new();
    };
    let entries = memo.entries.iter();
    entries
        // serde cannot write a path that is not UTF-8.
        .filter(|((path, _), _)| path.to_str().is_some())
        .map(|((path, client), entry)| SavedDb {
            path: path.clone(),
            extension: *client == EXTENSION_CLIENT,
            fingerprint: entry.fingerprint.clone(),
            messages: entry.messages.clone(),
        })
        .collect()
}

/// Puts what an earlier process saved in the memo, where this one has not
/// parsed the database itself. Each is still checked against its files; those
/// without one are dropped here, as nothing would ask for them again.
pub(crate) fn remember_parsed_dbs(mut saved: Vec<SavedDb>) {
    saved.retain(|db| db.path.exists());
    for mut db in saved {
        // The time zone can be another one now.
        for message in &mut db.messages {
            message.date = super::timestamp_to_date(message.timestamp);
        }
        let client = if db.extension {
            EXTENSION_CLIENT
        } else {
            CLI_CLIENT
        };
        let key = (db.path, client);
        // For each one again: a scan that a user waits for must not wait for
        // a background thread to go through them all.
        let Ok(mut memo) = parsed_db_memo().lock() else {
            return;
        };
        if !memo.entries.contains_key(&key) {
            memo.insert_with_cap(
                key,
                db.fingerprint,
                db.messages,
                MAX_PARSED_DB_MEMO_ENTRIES,
            );
        }
    }
}

const CLI_CLIENT: &str = "antigravity-cli";
const EXTENSION_CLIENT: &str = "antigravity-extension";

/// Parsed result of one conversation database, kept for as long as the
/// database and its `-wal` keep the same fingerprint.
struct ParsedDb {
    fingerprint: SourceFingerprint,
    messages: Vec<UnifiedMessage>,
    last_used: u64,
}

#[derive(Default)]
struct ParsedDbMemo {
    next_tick: u64,
    entries: HashMap<(PathBuf, &'static str), ParsedDb>,
}

impl ParsedDbMemo {
    fn bump_tick(&mut self) -> u64 {
        self.next_tick = self.next_tick.wrapping_add(1);
        self.next_tick
    }

    fn fingerprint(&self, key: &(PathBuf, &'static str)) -> Option<SourceFingerprint> {
        self.entries.get(key).map(|entry| entry.fingerprint.clone())
    }

    fn get_messages(&mut self, key: &(PathBuf, &'static str)) -> Option<Vec<UnifiedMessage>> {
        let tick = self.bump_tick();
        let entry = self.entries.get_mut(key)?;
        entry.last_used = tick;
        Some(entry.messages.clone())
    }

    fn insert_with_cap(
        &mut self,
        key: (PathBuf, &'static str),
        fingerprint: SourceFingerprint,
        messages: Vec<UnifiedMessage>,
        cap: usize,
    ) {
        if cap == 0 {
            self.entries.clear();
            return;
        }
        if !self.entries.contains_key(&key) && self.entries.len() >= cap {
            if let Some(evict_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&evict_key);
            }
        }
        let tick = self.bump_tick();
        self.entries.insert(
            key,
            ParsedDb {
                fingerprint,
                messages,
                last_used: tick,
            },
        );
    }

    fn remove(&mut self, key: &(PathBuf, &'static str)) {
        self.entries.remove(key);
    }
}

/// Every scan used to open every conversation database again. Opening a
/// WAL-mode SQLite file creates its `-shm` (and the OS writes it out), so a
/// machine with ~1,300 finished agy conversations wrote ~230 MB per 5 minutes
/// just to re-read databases that had not changed. The memo skips the open
/// while the fingerprint (size, mtime and samples of the db and its `-wal`)
/// is unchanged; checking it only stats and samples the files.
fn parsed_db_memo() -> &'static Mutex<ParsedDbMemo> {
    static MEMO: OnceLock<Mutex<ParsedDbMemo>> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(ParsedDbMemo::default()))
}

fn parse_antigravity_db_file(path: &Path, client: &'static str) -> Vec<UnifiedMessage> {
    let key = (path.to_path_buf(), client);
    let cached = parsed_db_memo()
        .lock()
        .ok()
        .and_then(|memo| memo.fingerprint(&key));
    match SourceFingerprint::check_sqlite_path(path, cached.as_ref()) {
        Some(FingerprintStatus::Unchanged) => {
            if let Some(messages) = parsed_db_memo()
                .lock()
                .ok()
                .and_then(|mut memo| memo.get_messages(&key))
            {
                return messages;
            }
            parse_antigravity_db_file_uncached(path, client).unwrap_or_default()
        }
        Some(FingerprintStatus::Changed(fingerprint)) => {
            match parse_antigravity_db_file_uncached(path, client) {
                Some(messages) => {
                    if let Ok(mut memo) = parsed_db_memo().lock() {
                        memo.insert_with_cap(
                            key,
                            fingerprint,
                            messages.clone(),
                            MAX_PARSED_DB_MEMO_ENTRIES,
                        );
                    }
                    messages
                }
                // Operational/environmental SQLite error (e.g. SQLITE_BUSY,
                // SQLITE_READONLY_DIRECTORY, I/O error): drop any stale entry
                // and do NOT cache an empty result under the current fingerprint.
                None => {
                    if let Ok(mut memo) = parsed_db_memo().lock() {
                        memo.remove(&key);
                    }
                    Vec::new()
                }
            }
        }
        // The database (or a sidecar) could not be read: parse without caching
        // and drop any stale entry so a later readable state reparses.
        None => {
            if let Ok(mut memo) = parsed_db_memo().lock() {
                memo.remove(&key);
            }
            parse_antigravity_db_file_uncached(path, client).unwrap_or_default()
        }
    }
}

/// Errors that prove the file itself permanently lacks the queried Antigravity
/// schema (`no such table` / `no such column` or `SQLITE_NOTADB`). Every other
/// SQLite error (`DatabaseBusy`, `DatabaseLocked`, `ReadOnly`, `PermissionDenied`,
/// `SystemIoFailure`, `CannotOpen`, ...) fails closed as non-cacheable so
/// operational failures never pin an empty memo entry.
fn is_permanent_schema_absence(err: &rusqlite::Error) -> bool {
    match err {
        rusqlite::Error::SqliteFailure(ffi, Some(msg))
            if ffi.code == rusqlite::ErrorCode::Unknown =>
        {
            msg.contains("no such table") || msg.contains("no such column")
        }
        rusqlite::Error::SqliteFailure(ffi, _) => ffi.code == rusqlite::ErrorCode::NotADatabase,
        _ => false,
    }
}

fn is_row_value_error(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::InvalidColumnType(_, _, _)
            | rusqlite::Error::FromSqlConversionFailure(_, _, _)
            | rusqlite::Error::Utf8Error(_)
    )
}

/// Uncached parses per path, so parallel tests can count their own opens.
#[cfg(test)]
fn uncached_parse_counts() -> &'static Mutex<HashMap<PathBuf, usize>> {
    static COUNTS: OnceLock<Mutex<HashMap<PathBuf, usize>>> = OnceLock::new();
    COUNTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Parse one Antigravity SQLite database without consulting the memo.
///
/// Returns `Some(messages)` when the database was opened and queried cleanly
/// (including when `gen_metadata` is absent because the file is not an
/// Antigravity generation database), or `None` on any operational SQLite error
/// (`SQLITE_BUSY`, `SQLITE_LOCKED`, `SQLITE_READONLY*`, I/O error, etc.) so
/// the caller will not pin an empty or partial result under an unchanged
/// fingerprint.
fn parse_antigravity_db_file_uncached(
    path: &Path,
    client: &'static str,
) -> Option<Vec<UnifiedMessage>> {
    #[cfg(test)]
    {
        *uncached_parse_counts()
            .lock()
            .unwrap()
            .entry(path.to_path_buf())
            .or_insert(0) += 1;
    }
    let conn = open_readonly_sqlite(path)?;

    let session_id = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("unknown")
        .to_string();

    let (timestamp, workspace_key, workspace_label) = read_trajectory_meta(&conn, path)?;

    let mut stmt = match conn
        .prepare("SELECT idx, data FROM gen_metadata ORDER BY idx")
        .noted()
    {
        Ok(stmt) => stmt,
        // Not an Antigravity generation database (table missing or non-SQLite
        // file) — cacheable empty result so we don't reopen it every scan.
        Err(err) if is_permanent_schema_absence(&err) => return Some(Vec::new()),
        Err(_) => return None,
    };
    let rows = match stmt
        .query_map([], |row| {
            Ok((row.get::<_, Option<i64>>(0)?, row.get::<_, Vec<u8>>(1)?))
        })
        .noted()
    {
        Ok(rows) => rows,
        Err(err) if is_permanent_schema_absence(&err) => return Some(Vec::new()),
        Err(_) => return None,
    };

    let step_timestamps = read_step_timestamps(&conn)?;

    let mut messages = Vec::new();
    let mut seen_response_ids: HashSet<String> = HashSet::new();
    for row in rows.map(NoteSqlite::noted) {
        let (gen_idx, blob) = match row {
            Ok(pair) => pair,
            Err(err) if is_row_value_error(&err) => continue,
            Err(_) => return None,
        };
        // `timestamp` is the session-created fallback; each row prefers its own
        // per-generation wall-clock stamp (see `parse_gen_metadata`).
        if let Some(mut message) = parse_gen_metadata(
            &blob,
            client,
            &session_id,
            timestamp,
            &step_timestamps,
            gen_idx,
            &mut seen_response_ids,
        ) {
            if workspace_key.is_some() {
                message.set_workspace(workspace_key.clone(), workspace_label.clone());
            }
            messages.push(message);
        }
    }

    Some(messages)
}

fn parse_gen_metadata(
    blob: &[u8],
    client: &'static str,
    session_id: &str,
    session_timestamp: i64,
    step_timestamps: &StepTimestamps,
    gen_idx: Option<i64>,
    seen_response_ids: &mut HashSet<String>,
) -> Option<UnifiedMessage> {
    let chat_model = message_field(blob, 1)?;
    let usage = message_field(chat_model, 4)?;

    // Per-generation wall-clock time fallback chain:
    // 1. `chatModel.#9.#4` (native Timestamp {#1 seconds, #2 nanos}), agy <= 1.1.17
    // 2. `steps` turn joined on responseId (`usage.#11`)
    // 3. `steps` turn joined on generation index (`gen_metadata.idx`)
    // 4. session-created fallback `session_timestamp`
    let native = message_field(chat_model, 9)
        .and_then(|gen| message_field(gen, 4))
        .and_then(proto_timestamp_ms)
        .filter(|&ms| ms > 0);

    let by_response_id = message_field(usage, 11)
        .and_then(|resp_id| step_timestamps.by_response_id.get(resp_id))
        .and_then(StepTimestamp::unique);
    let by_gen_idx = gen_idx
        .and_then(|idx| step_timestamps.by_gen_idx.get(&idx))
        .and_then(StepTimestamp::unique);

    let timestamp = native
        .or(by_response_id)
        .or(by_gen_idx)
        .unwrap_or(session_timestamp);

    // #1 is the model enum (1000 + N), not tokens, and is ignored here: input
    // is #2, cache write #4, cache read #5, reasoning #9, response output #10.
    // A row without #10 falls back to total output (#3) minus reasoning.
    // Clamp untrusted u64 varints into i64 (a corrupt/malicious blob could
    // encode a value > i64::MAX, which `as i64` would wrap to a negative count).
    let to_i64 = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
    let input = to_i64(varint_field(usage, 2).unwrap_or(0));
    let total_output = to_i64(varint_field(usage, 3).unwrap_or(0));
    let cache_write = to_i64(varint_field(usage, 4).unwrap_or(0));
    let cache_read = to_i64(varint_field(usage, 5).unwrap_or(0));
    let reasoning = to_i64(varint_field(usage, 9).unwrap_or(0));
    // Clamped at zero: a row whose reasoning exceeds its total would go
    // negative, and one negative count fails a whole remote report.
    let output = match to_i64(varint_field(usage, 10).unwrap_or(0)) {
        0 => total_output.saturating_sub(reasoning).max(0),
        response => response,
    };
    if input == 0 && output == 0 && cache_read == 0 && cache_write == 0 && reasoning == 0 {
        return None;
    }

    let dedup_key = string_field(usage, 11)
        .filter(|text| !text.trim().is_empty())
        .map(|text| text.to_string());
    if let Some(key) = &dedup_key {
        if !seen_response_ids.insert(key.clone()) {
            return None;
        }
    }

    // A responseModel *name* decides the identity whenever the row has one. A
    // row with no name still carries `#20`'s `model_enum`, which names the model
    // the service actually served; a *known* enum is used so those rows keep a
    // real model identity instead of collapsing into `unknown`. An enum with no
    // alias is never guessed at: the row stays `unknown`, as it always did.
    let model_name = string_field(chat_model, 19).filter(|text| !text.trim().is_empty());
    let model_id = match model_name {
        Some(name) => pricing::aliases::resolve_alias(name).unwrap_or(name),
        None => map_string_field(chat_model, 20, "model_enum")
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .and_then(pricing::aliases::resolve_alias)
            .unwrap_or("unknown"),
    }
    .to_string();
    let provider_id = provider_identity::inferred_provider_from_model(&model_id)
        .unwrap_or("antigravity")
        .to_string();

    Some(UnifiedMessage::new_with_dedup(
        client,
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

/// Read the session-level created-at timestamp and workspace from the single
/// `trajectory_metadata_blob` row. This timestamp dates the conversation as a
/// whole and is the per-row fallback for any `gen_metadata` row missing its own
/// `#9.#4` wall-clock stamp. Falls back to the file mtime when the blob is
/// absent or undecodable.
fn read_trajectory_meta(
    conn: &Connection,
    path: &Path,
) -> Option<(i64, Option<String>, Option<String>)> {
    let blob: Option<Vec<u8>> = match conn
        .query_row(
            "SELECT data FROM trajectory_metadata_blob LIMIT 1",
            [],
            |row| row.get::<_, Vec<u8>>(0),
        )
        .noted()
    {
        Ok(blob) => Some(blob),
        Err(rusqlite::Error::QueryReturnedNoRows) => None,
        Err(err) if is_permanent_schema_absence(&err) || is_row_value_error(&err) => None,
        Err(_) => return None,
    };

    let mut timestamp = None;
    let mut workspace_key = None;
    let mut workspace_label = None;

    if let Some(blob) = &blob {
        timestamp = session_created_ms(blob).filter(|&ms| ms > 0);

        if let Some(uri) = message_field(blob, 1).and_then(|folder| string_field(folder, 1)) {
            if let Some(path_str) = file_uri_to_path(uri) {
                workspace_key = normalize_workspace_key(&path_str);
                workspace_label = workspace_key.as_deref().and_then(workspace_label_from_key);
            }
        }
    }

    let timestamp = timestamp.unwrap_or_else(|| file_modified_ms(path));
    Some((timestamp, workspace_key, workspace_label))
}

fn session_created_ms(blob: &[u8]) -> Option<i64> {
    proto_timestamp_ms(message_field(blob, 2)?)
}

/// One resolved step timestamp candidate for a join key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepTimestamp {
    Unique(i64),
    Ambiguous,
}

impl StepTimestamp {
    fn unique(&self) -> Option<i64> {
        match self {
            Self::Unique(ms) if *ms > 0 => Some(*ms),
            _ => None,
        }
    }

    fn record<K: std::hash::Hash + Eq>(map: &mut HashMap<K, Self>, key: K, ms: i64) {
        map.entry(key)
            .and_modify(|slot| *slot = Self::Ambiguous)
            .or_insert(Self::Unique(ms));
    }
}

/// Per-turn timestamps recovered from the `steps` table, keyed both ways the
/// table can be joined to `gen_metadata`.
#[derive(Debug, Default)]
struct StepTimestamps {
    /// `metadata.#9.#11` responseId.
    by_response_id: HashMap<Vec<u8>, StepTimestamp>,
    /// `metadata.#20.#3` generation index.
    by_gen_idx: HashMap<i64, StepTimestamp>,
}

/// Read per-turn wall-clock times from the `steps` table (upstream #1327, for
/// issue #1184). agy 1.1.18 stopped writing `chatModel.#9.#4`, which left every
/// turn dated at session start; the model-turn rows here still carry the time.
///
/// Local deviation from upstream: a key seen on more than one turn is marked
/// `Ambiguous` and answers nothing, where upstream keeps the last row. Dating a
/// turn at session start is the known conservative fallback; picking one of two
/// competing times can put tokens in the wrong day with nothing to flag it.
/// On 1035 real rows (2026-09-25) no responseId was duplicated, and every
/// generation-index hit agreed with its responseId (824/824), so the two rules
/// agree on observed data.
fn read_step_timestamps(conn: &Connection) -> Option<StepTimestamps> {
    let mut timestamps = StepTimestamps::default();
    let mut stmt = match conn
        .prepare("SELECT metadata FROM steps WHERE step_type = 15 AND metadata IS NOT NULL")
        .noted()
    {
        Ok(stmt) => stmt,
        Err(err) if is_permanent_schema_absence(&err) => return Some(timestamps),
        Err(_) => return None,
    };
    let rows = match stmt.query_map([], |row| row.get::<_, Vec<u8>>(0)).noted() {
        Ok(rows) => rows,
        Err(err) if is_permanent_schema_absence(&err) => return Some(timestamps),
        Err(_) => return None,
    };

    for row in rows.map(NoteSqlite::noted) {
        let metadata = match row {
            Ok(metadata) => metadata,
            Err(err) if is_row_value_error(&err) => continue,
            Err(_) => return None,
        };
        let Some(ms) = message_field(&metadata, 1)
            .and_then(proto_timestamp_ms)
            .filter(|&ms| ms > 0)
        else {
            continue;
        };
        if let Some(key) = message_field(&metadata, 9)
            .and_then(|m9| message_field(m9, 11))
            .filter(|k| !k.is_empty())
        {
            StepTimestamp::record(&mut timestamps.by_response_id, key.to_vec(), ms);
        }
        if let Some(idx) = message_field(&metadata, 20)
            .and_then(|m20| varint_field(m20, 3))
            .and_then(|idx| i64::try_from(idx).ok())
        {
            StepTimestamp::record(&mut timestamps.by_gen_idx, idx, ms);
        }
    }

    Some(timestamps)
}

/// Decode a protobuf `{#1: seconds, #2: nanos}` Timestamp message to epoch ms.
/// Shared by the session-created stamp and the per-generation `#9.#4` stamp.
///
/// `seconds` is an unbounded wire varint, so a malformed blob can carry a value
/// whose `* 1000` overflows `i64` and panics in debug builds. Use checked
/// arithmetic and return `None` on overflow to keep the module's
/// "malformed data degrades to `None`, never panics" contract.
///
/// `nanos` is range-validated against the protobuf Timestamp spec (must be
/// `0..=999_999_999`); an out-of-range or negative `nanos` marks the whole
/// stamp as malformed (`None`) so the caller's `ms > 0` filter and
/// session-timestamp fallback take over instead of producing a skewed time.
fn proto_timestamp_ms(ts: &[u8]) -> Option<i64> {
    let seconds = varint_field(ts, 1)? as i64;
    let nanos = i64::try_from(varint_field(ts, 2).unwrap_or(0)).ok()?;
    if !(0..=999_999_999).contains(&nanos) {
        return None;
    }
    seconds.checked_mul(1000)?.checked_add(nanos / 1_000_000)
}

fn file_modified_ms(path: &Path) -> i64 {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(|time| chrono::DateTime::<chrono::Utc>::from(time).timestamp_millis())
        .unwrap_or(0)
}

/// Convert a `file://` URI to a filesystem path, percent-decoding UTF-8 escapes
/// (workspace paths on cloud drives can be percent-encoded CJK). After the
/// scheme the remainder is `authority + path`; the three shapes RFC 8089 (and
/// Antigravity) produce are handled:
/// - `file:///C:/x`        → `C:/x`            (empty authority, Windows drive: drop the leading slash)
/// - `file:///home/x`      → `/home/x`         (empty authority, POSIX absolute: keep as-is)
/// - `file://host/share/x` → `//host/share/x`  (non-empty authority → UNC: restore the leading `//`)
fn file_uri_to_path(uri: &str) -> Option<String> {
    let decoded = percent_decode(uri.strip_prefix("file://")?);
    let bytes = decoded.as_bytes();
    let path = if bytes.first() == Some(&b'/') {
        // Empty authority. Drop the slash before a Windows drive letter
        // (`/C:/...`); keep POSIX absolute paths untouched.
        if bytes.len() >= 3 && bytes[2] == b':' {
            decoded[1..].to_string()
        } else {
            decoded
        }
    } else {
        // Non-empty authority (`host/share/...`) is a UNC path; restore the
        // leading `//` so `normalize_workspace_key` preserves the UNC prefix
        // instead of collapsing it into the path body.
        format!("//{decoded}")
    };
    Some(path)
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_value(bytes[i + 1]), hex_value(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Minimal protobuf wire-format reader (no prost / schema dependency).
// ---------------------------------------------------------------------------

enum Wire<'a> {
    Varint(u64),
    Len(&'a [u8]),
    Fixed64,
    Fixed32,
}

struct ProtoReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_varint(&mut self) -> Option<u64> {
        let mut result: u64 = 0;
        let mut shift = 0u32;
        loop {
            let byte = *self.buf.get(self.pos)?;
            self.pos += 1;
            result |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Some(result);
            }
            shift += 7;
            if shift >= 64 {
                return None;
            }
        }
    }

    /// Yield the next `(field_number, value)` pair, or `None` at end-of-buffer
    /// or on a malformed/unsupported wire type. Group wire types (3/4) are
    /// deprecated and never appear here; we stop rather than risk desync.
    fn next_field(&mut self) -> Option<(u64, Wire<'a>)> {
        if self.pos >= self.buf.len() {
            return None;
        }
        let tag = self.read_varint()?;
        let field = tag >> 3;
        let wire = match tag & 0x7 {
            0 => Wire::Varint(self.read_varint()?),
            1 => {
                self.pos = self.pos.checked_add(8).filter(|&p| p <= self.buf.len())?;
                Wire::Fixed64
            }
            2 => {
                let len = self.read_varint()? as usize;
                let end = self.pos.checked_add(len).filter(|&p| p <= self.buf.len())?;
                let bytes = &self.buf[self.pos..end];
                self.pos = end;
                Wire::Len(bytes)
            }
            5 => {
                self.pos = self.pos.checked_add(4).filter(|&p| p <= self.buf.len())?;
                Wire::Fixed32
            }
            _ => return None,
        };
        Some((field, wire))
    }
}

/// First length-delimited (sub-message / string / bytes) value for `field`.
fn message_field(buf: &[u8], field: u64) -> Option<&[u8]> {
    let mut reader = ProtoReader::new(buf);
    while let Some((found, wire)) = reader.next_field() {
        if found == field {
            if let Wire::Len(bytes) = wire {
                return Some(bytes);
            }
        }
    }
    None
}

/// First varint value for `field`.
fn varint_field(buf: &[u8], field: u64) -> Option<u64> {
    let mut reader = ProtoReader::new(buf);
    while let Some((found, wire)) = reader.next_field() {
        if found == field {
            if let Wire::Varint(value) = wire {
                return Some(value);
            }
        }
    }
    None
}

/// First UTF-8 string value for `field`.
fn string_field(buf: &[u8], field: u64) -> Option<&str> {
    message_field(buf, field).and_then(|bytes| std::str::from_utf8(bytes).ok())
}

/// Value of one key in a repeated protobuf map field.
///
/// `chatModel.#20` is a list of `{#1: key, #2: value}` entries (`model_enum`,
/// `trajectory_id`, `last_step_index`, …), so [`message_field`] — which returns
/// the *first* entry of a field — would answer with whichever key the service
/// wrote first. Scan every entry and match on the key instead.
fn map_string_field<'a>(buf: &'a [u8], field: u64, key: &str) -> Option<&'a str> {
    let mut reader = ProtoReader::new(buf);
    while let Some((found, wire)) = reader.next_field() {
        if found != field {
            continue;
        }
        let Wire::Len(entry) = wire else {
            continue;
        };
        if string_field(entry, 1) == Some(key) {
            if let Some(value) = string_field(entry, 2) {
                return Some(value);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::{params, Connection};

    fn enc_varint(field: u64, value: u64) -> Vec<u8> {
        let mut out = encode_varint(field << 3);
        out.extend(encode_varint(value));
        out
    }

    fn enc_len(field: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = encode_varint((field << 3) | 2);
        out.extend(encode_varint(payload.len() as u64));
        out.extend_from_slice(payload);
        out
    }

    fn encode_varint(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
        out
    }

    fn build_gen_metadata() -> Vec<u8> {
        build_gen_metadata_with_model("gemini-3-flash-a")
    }

    fn build_gen_metadata_with_model(model: &str) -> Vec<u8> {
        build_gen_metadata_full(model, Some(b"resp-1"), None)
    }

    fn build_gen_metadata_full(
        model: &str,
        response_id: Option<&[u8]>,
        native_ts: Option<(u64, u64)>,
    ) -> Vec<u8> {
        let mut usage = Vec::new();
        usage.extend(enc_varint(1, 1132)); // model enum (M132), not tokens
        usage.extend(enc_varint(2, 500)); // input
        usage.extend(enc_varint(3, 340)); // total output
        usage.extend(enc_varint(5, 16000)); // cacheRead
        usage.extend(enc_varint(9, 40)); // thinking
        usage.extend(enc_varint(10, 300)); // response output
        if let Some(resp_id) = response_id {
            usage.extend(enc_len(11, resp_id)); // responseId
        }

        let mut chat_model = Vec::new();
        chat_model.extend(enc_len(4, &usage));
        if let Some((sec, nano)) = native_ts {
            let mut gen_time = Vec::new();
            gen_time.extend(enc_varint(1, sec));
            gen_time.extend(enc_varint(2, nano));
            let gen9 = enc_len(4, &gen_time);
            chat_model.extend(enc_len(9, &gen9));
        }
        chat_model.extend(enc_len(19, model.as_bytes()));

        enc_len(1, &chat_model)
    }

    /// `name`/`model_enum` are written as `chatModel.#19` and, when present, as
    /// the `model_enum` entry of the `#20` map, preceded by a decoy
    /// `last_step_index` entry so a first-match reader would return the wrong
    /// value (real databases carry several `#20` entries).
    fn build_gen_metadata_with_name_and_enum(
        name: Option<&str>,
        model_enum: Option<&str>,
    ) -> Vec<u8> {
        let mut usage = Vec::new();
        usage.extend(enc_varint(1, 1132));
        usage.extend(enc_varint(2, 500));
        usage.extend(enc_varint(10, 300));
        usage.extend(enc_len(11, b"resp-1"));

        let mut chat_model = Vec::new();
        chat_model.extend(enc_len(4, &usage));
        if let Some(name) = name {
            chat_model.extend(enc_len(19, name.as_bytes()));
        }
        if let Some(model_enum) = model_enum {
            let mut decoy = Vec::new();
            decoy.extend(enc_len(1, b"last_step_index"));
            decoy.extend(enc_len(2, b"0"));
            chat_model.extend(enc_len(20, &decoy));

            let mut entry = Vec::new();
            entry.extend(enc_len(1, b"model_enum"));
            entry.extend(enc_len(2, model_enum.as_bytes()));
            chat_model.extend(enc_len(20, &entry));
        }
        enc_len(1, &chat_model)
    }

    fn build_step_metadata_raw(response_id: Option<&[u8]>, ts_bytes: Option<&[u8]>) -> Vec<u8> {
        let mut metadata = Vec::new();
        if let Some(ts) = ts_bytes {
            metadata.extend(enc_len(1, ts));
        }
        if let Some(resp_id) = response_id {
            let mut m9 = Vec::new();
            m9.extend(enc_len(11, resp_id));
            metadata.extend(enc_len(9, &m9));
        }
        metadata
    }

    fn build_step_metadata(response_id: &[u8], seconds: u64, nanos: u64) -> Vec<u8> {
        let mut ts = Vec::new();
        ts.extend(enc_varint(1, seconds));
        ts.extend(enc_varint(2, nanos));
        build_step_metadata_raw(Some(response_id), Some(&ts))
    }

    fn assert_standard_message_fields(msg: &UnifiedMessage, expected_dedup: Option<&str>) {
        assert_eq!(msg.client, "antigravity-cli");
        assert_eq!(msg.model_id, "gemini-3.5-flash-high");
        assert_eq!(msg.provider_id, "google");
        assert_eq!(msg.tokens.input, 500);
        assert_eq!(msg.tokens.output, 300);
        assert_eq!(msg.tokens.cache_read, 16000);
        assert_eq!(msg.tokens.reasoning, 40);
        assert_eq!(msg.tokens.cache_write, 0);
        assert_eq!(msg.dedup_key.as_deref(), expected_dedup);
    }

    fn build_trajectory_meta() -> Vec<u8> {
        let workspace = enc_len(1, b"file:///C:/Users/Frank/obsidian-vault");
        let created = {
            let mut created = Vec::new();
            created.extend(enc_varint(1, 1_781_502_653)); // seconds
            created.extend(enc_varint(2, 0)); // nanos
            created
        };
        let mut blob = Vec::new();
        blob.extend(enc_len(1, &workspace));
        blob.extend(enc_len(2, &created));
        blob
    }

    fn parse_gen_metadata_default(
        blob: &[u8],
        session_id: &str,
        session_timestamp: i64,
        step_timestamps: &StepTimestamps,
        seen_response_ids: &mut HashSet<String>,
    ) -> Option<UnifiedMessage> {
        parse_gen_metadata(
            blob,
            "antigravity-cli",
            session_id,
            session_timestamp,
            step_timestamps,
            None,
            seen_response_ids,
        )
    }

    #[test]
    fn overlarge_varint_token_counts_are_clamped_not_wrapped() {
        // A corrupt/malicious blob encoding a varint > i64::MAX must clamp to a
        // non-negative i64 (saturating), never wrap `as i64` to a negative count.
        let mut usage = Vec::new();
        usage.extend(enc_varint(2, u64::MAX)); // huge input
        usage.extend(enc_varint(10, u64::MAX)); // huge output
        usage.extend(enc_len(11, b"resp-overflow"));
        let mut chat_model = Vec::new();
        chat_model.extend(enc_len(4, &usage));
        chat_model.extend(enc_len(19, b"gemini-3-flash-a"));
        let blob = enc_len(1, &chat_model);

        let mut seen = HashSet::new();
        let msg =
            parse_gen_metadata_default(&blob, "s", 1_000, &StepTimestamps::default(), &mut seen)
                .expect("parses");
        assert_eq!(msg.tokens.output, i64::MAX);
        assert_eq!(msg.tokens.input, i64::MAX); // clamped, not negative
        assert!(msg.tokens.input >= 0 && msg.tokens.output >= 0);
    }

    fn uncached_parses_of(path: &Path) -> usize {
        uncached_parse_counts()
            .lock()
            .unwrap()
            .get(path)
            .copied()
            .unwrap_or(0)
    }

    fn write_minimal_conversation_db(path: &Path) {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
            params![build_gen_metadata()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();
    }

    #[test]
    fn unchanged_database_is_not_reopened_on_the_next_scan() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memo-unchanged.db");
        write_minimal_conversation_db(&path);

        let first = parse_antigravity_cli_file(&path);
        let second = parse_antigravity_cli_file(&path);
        assert_eq!(first, second);
        assert_eq!(first.len(), 1);
        assert_eq!(
            uncached_parses_of(&path),
            1,
            "second scan must reuse the memo"
        );

        // A real change to the database invalidates the memo.
        std::thread::sleep(std::time::Duration::from_millis(20));
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (1, ?1, 0)",
                params![build_gen_metadata()],
            )
            .unwrap();
        }
        let _ = parse_antigravity_cli_file(&path);
        assert_eq!(
            uncached_parses_of(&path),
            2,
            "a changed database must be reparsed"
        );
        let _ = parse_antigravity_cli_file(&path);
        assert_eq!(uncached_parses_of(&path), 2);
    }

    #[test]
    fn a_saved_database_is_not_reopened_by_the_next_process() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memo-saved.db");
        write_minimal_conversation_db(&path);
        let first = parse_antigravity_cli_file(&path);
        let saved = || -> Vec<SavedDb> {
            // Only this test's: the memo is shared with parallel tests.
            let mut saved = parsed_dbs();
            saved.retain(|db| db.path == path);
            bincode::deserialize(&bincode::serialize(&saved).unwrap()).unwrap()
        };
        let forget = || {
            let mut memo = parsed_db_memo().lock().unwrap();
            memo.remove(&(path.clone(), CLI_CLIENT));
        };
        let mut before = saved();
        assert_eq!(before.len(), 1);
        before[0].messages[0].date = "saved in another time zone".to_string();
        forget();
        assert!(saved().is_empty(), "control");
        remember_parsed_dbs(before);
        assert_eq!(parse_antigravity_cli_file(&path), first);
        assert_eq!(uncached_parses_of(&path), 1);

        // Changed while no process ran.
        let before = saved();
        forget();
        std::thread::sleep(std::time::Duration::from_millis(20));
        Connection::open(&path)
            .unwrap()
            .execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (1, ?1, 0)",
                params![build_gen_metadata()],
            )
            .unwrap();
        remember_parsed_dbs(before);
        let _ = parse_antigravity_cli_file(&path);
        assert_eq!(uncached_parses_of(&path), 2, "parsed again");
    }

    #[test]
    fn wal_only_write_invalidates_the_memo() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memo-wal.db");
        write_minimal_conversation_db(&path);
        let writer = Connection::open(&path).unwrap();
        writer.execute_batch("PRAGMA journal_mode=WAL;").unwrap();

        let _ = parse_antigravity_cli_file(&path);
        let before = uncached_parses_of(&path);
        // The writer stays open, so this row lives only in `-wal`.
        std::thread::sleep(std::time::Duration::from_millis(20));
        writer
            .execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (1, ?1, 0)",
                params![build_gen_metadata()],
            )
            .unwrap();
        let _ = parse_antigravity_cli_file(&path);
        assert_eq!(
            uncached_parses_of(&path),
            before + 1,
            "a -wal-only write must be reparsed"
        );
    }

    #[test]
    fn cli_and_extension_memos_do_not_share_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memo-client.db");
        write_minimal_conversation_db(&path);
        let cli = parse_antigravity_cli_file(&path);
        let ext = parse_antigravity_extension_file(&path);
        assert_eq!(cli[0].client, "antigravity-cli");
        assert_eq!(ext[0].client, "antigravity-extension");
    }

    #[test]
    fn locked_database_failure_is_not_memoized() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memo-busy.db");
        write_minimal_conversation_db(&path);

        // Hold an exclusive transaction so the read-only parser hits SQLITE_BUSY
        // while the database file itself remains unchanged on disk.
        let locker = Connection::open(&path).unwrap();
        locker.execute_batch("BEGIN EXCLUSIVE;").unwrap();
        let while_locked = parse_antigravity_cli_file(&path);
        assert!(while_locked.is_empty(), "locked DB returns empty");
        assert_eq!(uncached_parses_of(&path), 1);

        // Release without modifying the file: the next scan must NOT serve a
        // cached empty result for the unchanged fingerprint.
        locker.execute_batch("ROLLBACK;").unwrap();
        drop(locker);

        let after_unlock = parse_antigravity_cli_file(&path);
        assert_eq!(
            after_unlock.len(),
            1,
            "transient SQLITE_BUSY must not pin an empty memo entry"
        );
        assert_eq!(uncached_parses_of(&path), 2);
        // Once cleanly parsed, the subsequent scan reuses the memo.
        let cached_again = parse_antigravity_cli_file(&path);
        assert_eq!(cached_again.len(), 1);
        assert_eq!(uncached_parses_of(&path), 2);
    }

    #[test]
    fn parsed_db_memo_evicts_least_recently_used_at_cap() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("a.db");
        let p2 = dir.path().join("b.db");
        let p3 = dir.path().join("c.db");
        for p in [&p1, &p2, &p3] {
            write_minimal_conversation_db(p);
        }
        let fp = |p: &Path| match SourceFingerprint::check_sqlite_path(p, None) {
            Some(FingerprintStatus::Changed(fp)) => fp,
            other => panic!("expected Changed fingerprint, got {other:?}"),
        };

        let mut memo = ParsedDbMemo::default();
        let k1 = (p1.clone(), "antigravity-cli");
        let k2 = (p2.clone(), "antigravity-cli");
        let k3 = (p3.clone(), "antigravity-cli");

        memo.insert_with_cap(k1.clone(), fp(&p1), Vec::new(), 2);
        memo.insert_with_cap(k2.clone(), fp(&p2), Vec::new(), 2);
        // Touch k1 so k2 becomes least recently used.
        assert!(memo.get_messages(&k1).is_some());
        memo.insert_with_cap(k3.clone(), fp(&p3), Vec::new(), 2);

        assert_eq!(memo.entries.len(), 2);
        assert!(memo.fingerprint(&k1).is_some(), "recently used k1 kept");
        assert!(memo.fingerprint(&k2).is_none(), "LRU k2 evicted");
        assert!(memo.fingerprint(&k3).is_some(), "newly inserted k3 kept");
    }

    /// What `agy` does to every conversation at once: open it, change nothing,
    /// close it. That deletes the `-wal`, and the next read makes a new one.
    #[test]
    fn a_database_another_program_only_opened_and_closed_is_not_parsed_again() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memo-reopened.db");
        let wal = PathBuf::from(format!("{}-wal", path.display()));
        let writer = Connection::open(&path).unwrap();
        writer
            .execute_batch(
                "PRAGMA journal_mode=WAL;
                 CREATE TABLE gen_metadata (idx integer, data blob, size integer);
                 CREATE TABLE trajectory_metadata_blob (id text, data blob);",
            )
            .unwrap();
        writer
            .execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
                params![build_gen_metadata()],
            )
            .unwrap();
        drop(writer);

        let first = parse_antigravity_cli_file(&path);
        assert_eq!((first.len(), uncached_parses_of(&path)), (1, 1));
        let made_by_reading = std::fs::metadata(&wal).unwrap();
        assert_eq!(made_by_reading.len(), 0);

        let visitor = Connection::open(&path).unwrap();
        visitor
            .query_row("SELECT count(*) FROM gen_metadata", [], |_| Ok(()))
            .unwrap();
        drop(visitor);
        assert!(!wal.exists(), "the last writer to close deletes the -wal");
        assert_eq!(parse_antigravity_cli_file(&path), first);
        assert_eq!(uncached_parses_of(&path), 1, "absent after empty");

        std::fs::write(&wal, b"").unwrap();
        assert_eq!(parse_antigravity_cli_file(&path), first);
        assert_eq!(uncached_parses_of(&path), 1, "empty after absent");
    }

    #[test]
    fn cleanly_closed_wal_database_hits_memo_on_second_scan_without_recreating_shm() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memo-wal-closed.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "PRAGMA journal_mode=WAL;
                 CREATE TABLE gen_metadata (idx integer, data blob, size integer);
                 CREATE TABLE trajectory_metadata_blob (id text, data blob);",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
                params![build_gen_metadata()],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
                params![build_trajectory_meta()],
            )
            .unwrap();
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")
                .unwrap();
        }
        let wal_path = PathBuf::from(format!("{}-wal", path.display()));
        let shm_path = PathBuf::from(format!("{}-shm", path.display()));
        assert!(
            !wal_path.exists() && !shm_path.exists(),
            "checkpointed closed WAL DB starts without -wal/-shm"
        );

        let first = parse_antigravity_cli_file(&path);
        assert_eq!(first.len(), 1);
        assert_eq!(uncached_parses_of(&path), 1);

        // Remove any -shm created by call 1, then scan again: call 2 must hit
        // the memo directly and must NOT reopen SQLite or recreate -shm.
        let _ = std::fs::remove_file(&shm_path);
        assert!(!shm_path.exists());
        std::thread::sleep(std::time::Duration::from_millis(25));

        let second = parse_antigravity_cli_file(&path);
        assert_eq!(second, first);
        assert_eq!(
            uncached_parses_of(&path),
            1,
            "second scan of cleanly closed WAL DB must hit memo"
        );
        assert!(
            !shm_path.exists(),
            "second scan must not recreate -shm on disk"
        );
    }

    #[cfg(unix)]
    #[test]
    fn readonly_directory_failure_on_wal_db_is_not_memoized() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("ro-wal");
        std::fs::create_dir_all(&sub).unwrap();
        let path = sub.join("memo-ro-wal.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "PRAGMA journal_mode=WAL;
                 CREATE TABLE gen_metadata (idx integer, data blob, size integer);
                 CREATE TABLE trajectory_metadata_blob (id text, data blob);",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
                params![build_gen_metadata()],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
                params![build_trajectory_meta()],
            )
            .unwrap();
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")
                .unwrap();
        }

        // Make parent dir read-only so SQLite cannot create -shm (SQLITE_READONLY_DIRECTORY).
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o555)).unwrap();
        let while_ro = parse_antigravity_cli_file(&path);
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(while_ro.is_empty(), "RO dir blocks WAL -shm creation");
        assert_eq!(uncached_parses_of(&path), 1);

        // Once permissions are restored without touching the DB, the next scan
        // must reparse and succeed rather than serving a memoized empty result.
        let after_restore = parse_antigravity_cli_file(&path);
        assert_eq!(
            after_restore.len(),
            1,
            "SQLITE_READONLY_DIRECTORY must not pin an empty memo entry"
        );
        assert_eq!(uncached_parses_of(&path), 2);
        let cached = parse_antigravity_cli_file(&path);
        assert_eq!(cached.len(), 1);
        assert_eq!(uncached_parses_of(&path), 2);
    }

    #[test]
    fn parses_tokens_model_and_workspace_from_db() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("session-test.db");

        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
                 CREATE TABLE trajectory_metadata_blob (id text, data blob);",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
                params![build_gen_metadata()],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
                params![build_trajectory_meta()],
            )
            .unwrap();
        }

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        let message = &messages[0];
        assert_eq!(message.client, "antigravity-cli");
        // `gemini-3-flash-a` (raw #19 responseModel) is alias-resolved to the
        // priced canonical model so cost lookups don't fall through to 0.
        // Per upstream (models.ts@603e3ea), this legacy M132 response model
        // belongs to the Gemini 3.5 Flash High tier, not the retired preview
        // family.
        assert_eq!(message.model_id, "gemini-3.5-flash-high");
        assert_eq!(message.provider_id, "google");
        assert_eq!(message.session_id, "session-test");
        assert_eq!(message.tokens.input, 500); // #2 only; #1 is the model enum
        assert_eq!(message.tokens.cache_read, 16000);
        assert_eq!(message.tokens.output, 300);
        assert_eq!(message.tokens.reasoning, 40);
        assert_eq!(message.dedup_key.as_deref(), Some("resp-1"));
        assert_eq!(message.timestamp, 1_781_502_653_000);
        assert_eq!(
            message.workspace_key.as_deref(),
            Some("C:/Users/Frank/obsidian-vault")
        );
        assert_eq!(message.workspace_label.as_deref(), Some("obsidian-vault"));
    }

    #[test]
    fn parses_antigravity_extension_database_with_shared_format() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("extension-conversation.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch("CREATE TABLE gen_metadata (idx integer, data blob, size integer);")
                .unwrap();
            conn.execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
                params![build_gen_metadata()],
            )
            .unwrap();
        }

        let messages = parse_antigravity_extension_file(&path);

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].client, "antigravity-extension");
        assert_eq!(messages[0].session_id, "extension-conversation");
        assert_eq!(messages[0].dedup_key.as_deref(), Some("resp-1"));
        assert_eq!(messages[0].tokens.input, 500);
    }

    #[test]
    fn resolves_current_antigravity_cli_response_model() {
        let blob = build_gen_metadata_with_model("gemini-3-flash-agent");
        let mut seen = HashSet::new();

        let message = parse_gen_metadata_default(
            &blob,
            "session",
            1_000,
            &StepTimestamps::default(),
            &mut seen,
        )
        .unwrap();

        assert_eq!(message.model_id, "gemini-3.5-flash-high");
        assert_eq!(message.provider_id, "google");
    }

    #[test]
    fn per_generation_timestamp_overrides_session_fallback() {
        // chatModel.#9.#4 = {#1: seconds, #2: nanos} is the per-turn wall-clock
        // stamp. When present it dates the row; when absent the row falls back
        // to the session-created timestamp passed in. (Verified against real
        // databases: every gen_metadata row carries a distinct, monotonic
        // #9.#4 stamp >= the session-created time.)
        let session_fallback = 111_000_i64;

        let mut usage = Vec::new();
        usage.extend(enc_varint(2, 500)); // input
        usage.extend(enc_varint(10, 300)); // output
        usage.extend(enc_len(11, b"with-time")); // responseId

        // #9 wraps a sub-message whose #4 is the {seconds, nanos} Timestamp.
        let mut gen_time = Vec::new();
        gen_time.extend(enc_varint(1, 1_781_000_000)); // seconds
        gen_time.extend(enc_varint(2, 250_000_000)); // nanos -> +250ms
        let gen9 = enc_len(4, &gen_time);

        let mut chat_model = Vec::new();
        chat_model.extend(enc_len(4, &usage));
        chat_model.extend(enc_len(9, &gen9));
        chat_model.extend(enc_len(19, b"gemini-3-flash-a"));
        let blob = enc_len(1, &chat_model);

        let mut seen = HashSet::new();
        let message = parse_gen_metadata_default(
            &blob,
            "s",
            session_fallback,
            &StepTimestamps::default(),
            &mut seen,
        )
        .unwrap();
        assert_eq!(
            message.timestamp,
            1_781_000_000 * 1000 + 250,
            "per-generation #9.#4 timestamp must override the session fallback"
        );

        // The same row shape without #9 falls back to the session timestamp
        // (build_gen_metadata carries no #9.#4).
        let mut seen2 = HashSet::new();
        let fallback_msg = parse_gen_metadata_default(
            &build_gen_metadata(),
            "s",
            session_fallback,
            &StepTimestamps::default(),
            &mut seen2,
        )
        .unwrap();
        assert_eq!(
            fallback_msg.timestamp, session_fallback,
            "a row without #9.#4 must use the session-created fallback"
        );
    }

    #[test]
    fn dedupes_repeated_response_ids_and_skips_zero_usage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dupes.db");

        // Two rows share responseId "dup"; a third row has all-zero usage.
        let mut zero_usage = Vec::new();
        zero_usage.extend(enc_len(11, b"zero"));
        let mut zero_chat = Vec::new();
        zero_chat.extend(enc_len(4, &zero_usage));
        zero_chat.extend(enc_len(19, b"gemini-3-flash-a"));
        let zero_blob = enc_len(1, &zero_chat);

        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch("CREATE TABLE gen_metadata (idx integer, data blob, size integer);")
                .unwrap();
            for (idx, blob) in [
                (0, build_gen_metadata()),
                (1, build_gen_metadata()),
                (2, zero_blob),
            ] {
                conn.execute(
                    "INSERT INTO gen_metadata (idx, data, size) VALUES (?1, ?2, 0)",
                    params![idx, blob],
                )
                .unwrap();
            }
        }

        let messages = parse_antigravity_cli_file(&path);
        // Only the first "resp-1" row survives; the duplicate and the
        // zero-usage row are dropped. Missing trajectory_metadata_blob table is
        // tolerated (timestamp falls back to file mtime).
        assert_eq!(messages.len(), 1);
        assert!(messages[0].timestamp > 0);
    }

    #[test]
    fn flash_route_labels_fold_onto_the_base_model_and_unknown_ones_do_not() {
        let cases = [
            ("gemini-3.8-flash", "gemini-3.8-flash"),
            ("gemini-3.8-flash-control", "gemini-3.8-flash"),
            ("gemini-3.8-flash-high", "gemini-3.8-flash"),
            ("gemini-3.8-flash-low", "gemini-3.8-flash"),
            ("gemini-3.8-flash-tiered", "gemini-3.8-flash"),
            ("gemini-3.8-flash-n", "gemini-3.8-flash"),
            ("gemini-3.8-flash-foo", "gemini-3.8-flash-foo"),
            ("gemini-3.8-live", "gemini-3.8-live"),
        ];
        for (name, expected) in cases {
            let blob = build_gen_metadata_with_model(name);
            let mut seen = HashSet::new();
            let msg = parse_gen_metadata_default(
                &blob,
                "s",
                1_000,
                &StepTimestamps::default(),
                &mut seen,
            )
            .expect("parses");
            assert_eq!(msg.model_id, expected, "name: {name}");
            // The provider hint is derived from the folded id and stays google.
            if name.starts_with("gemini-3.8-flash") {
                assert_eq!(msg.provider_id, "google", "name: {name}");
            }
        }
    }

    fn parsed_model(name: Option<&str>, model_enum: Option<&str>) -> UnifiedMessage {
        let blob = build_gen_metadata_with_name_and_enum(name, model_enum);
        let mut seen = HashSet::new();
        parse_gen_metadata_default(&blob, "s", 1_000, &StepTimestamps::default(), &mut seen)
            .expect("parses")
    }

    #[test]
    fn model_enum_identifies_a_row_that_has_no_response_model() {
        let cases = [
            (Some("MODEL_PLACEHOLDER_M318"), "gemini-3.8-flash", "google"),
            (Some("MODEL_PLACEHOLDER_M322"), "gemini-3.8-flash", "google"),
            (
                Some("MODEL_PLACEHOLDER_M35"),
                "claude-sonnet-4-6",
                "anthropic",
            ),
            (
                Some("MODEL_PLACEHOLDER_M26"),
                "claude-opus-4-6",
                "anthropic",
            ),
            // An enum nobody mapped is never guessed at.
            (Some("MODEL_PLACEHOLDER_M999"), "unknown", "antigravity"),
            (None, "unknown", "antigravity"),
        ];
        for (model_enum, expected, provider) in cases {
            let msg = parsed_model(None, model_enum);
            assert_eq!(msg.model_id, expected, "enum: {model_enum:?}");
            assert_eq!(msg.provider_id, provider, "enum: {model_enum:?}");
        }
    }

    #[test]
    fn model_enum_is_trimmed_before_alias_resolution() {
        // `resolve_alias` lowercases but does not trim, so an enum carrying
        // surrounding whitespace used to miss its alias and fall to `unknown`.
        let msg = parsed_model(None, Some("  MODEL_PLACEHOLDER_M318\n"));
        assert_eq!(msg.model_id, "gemini-3.8-flash");
        // A whitespace-only enum is no enum.
        let msg = parsed_model(None, Some(" \t "));
        assert_eq!(msg.model_id, "unknown");
    }

    #[test]
    fn a_response_model_name_wins_over_the_model_enum() {
        // Even a name no alias knows beats a mapped enum: the name is what the
        // service reported for this turn.
        let msg = parsed_model(Some("gemini-3.8-live"), Some("MODEL_PLACEHOLDER_M318"));
        assert_eq!(msg.model_id, "gemini-3.8-live");
        let msg = parsed_model(
            Some("gemini-3.8-flash-control"),
            Some("MODEL_PLACEHOLDER_M322"),
        );
        assert_eq!(msg.model_id, "gemini-3.8-flash");
        // A blank name counts as no name.
        let msg = parsed_model(Some("  "), Some("MODEL_PLACEHOLDER_M318"));
        assert_eq!(msg.model_id, "gemini-3.8-flash");
    }

    #[test]
    fn model_enum_is_matched_by_key_not_by_position() {
        // The decoy `last_step_index` entry precedes `model_enum` in the blob.
        let blob = build_gen_metadata_with_name_and_enum(None, Some("MODEL_PLACEHOLDER_M318"));
        let chat_model = message_field(&blob, 1).unwrap();
        assert_eq!(
            map_string_field(chat_model, 20, "model_enum"),
            Some("MODEL_PLACEHOLDER_M318")
        );
        assert_eq!(
            map_string_field(chat_model, 20, "last_step_index"),
            Some("0")
        );
        assert_eq!(map_string_field(chat_model, 20, "absent"), None);
    }

    #[test]
    fn emitted_model_string_resolves_to_priced_alias() {
        // The parser emits the raw `#19` responseModel (`gemini-3-flash-a`) and
        // relies on the alias table to map it onto a priced model. Without the
        // alias the cost would resolve to 0, so lock the resolution here at the
        // unit level (an end-to-end calculate_cost path needs the live pricing
        // dataset, which is unavailable in unit tests).
        assert_eq!(
            pricing::aliases::resolve_alias("gemini-3-flash-a"),
            Some("gemini-3.5-flash-high")
        );
    }

    fn usage_blob(fields: &[(u64, u64)]) -> Vec<u8> {
        let mut usage = Vec::new();
        for &(field, value) in fields {
            usage.extend(enc_varint(field, value));
        }
        usage.extend(enc_len(11, b"mapping-1"));
        let mut chat_model = Vec::new();
        chat_model.extend(enc_len(4, &usage));
        chat_model.extend(enc_len(19, b"gemini-3-flash-a"));
        enc_len(1, &chat_model)
    }

    fn parse_usage_blob(fields: &[(u64, u64)]) -> Option<UnifiedMessage> {
        let mut seen = HashSet::new();
        parse_gen_metadata_default(
            &usage_blob(fields),
            "session",
            0,
            &StepTimestamps::default(),
            &mut seen,
        )
    }

    #[test]
    fn usage_fields_map_to_distinct_token_fields() {
        // #1 is the model enum (1000 + N) and must contribute nothing.
        let message = parse_usage_blob(&[
            (1, 1132),
            (2, 500),
            (3, 340),
            (4, 7000),
            (5, 16000),
            (9, 40),
            (10, 300),
        ])
        .unwrap();
        assert_eq!(message.tokens.input, 500);
        assert_eq!(message.tokens.output, 300);
        assert_eq!(message.tokens.reasoning, 40);
        assert_eq!(message.tokens.cache_write, 7000);
        assert_eq!(message.tokens.cache_read, 16000);
        assert_eq!(message.tokens.cache_write_1h, 0);
        // The contract: reasoning + output == the stored total (#3).
        assert_eq!(message.tokens.output + message.tokens.reasoning, 340);
    }

    #[test]
    fn missing_response_output_falls_back_to_total_minus_reasoning() {
        let message = parse_usage_blob(&[(1, 1132), (2, 500), (3, 340), (9, 40)]).unwrap();
        assert_eq!(message.tokens.output, 300);
        assert_eq!(message.tokens.reasoning, 40);
    }

    #[test]
    fn fallback_output_is_clamped_at_zero_when_reasoning_exceeds_total() {
        let message = parse_usage_blob(&[(1, 1132), (2, 500), (3, 10), (9, 40)]).unwrap();
        assert_eq!(message.tokens.output, 0);
        assert_eq!(message.tokens.reasoning, 40);
        assert_eq!(message.tokens.input, 500);
    }

    #[test]
    fn cache_write_only_row_is_not_skipped() {
        let message = parse_usage_blob(&[(1, 1132), (4, 123)]).unwrap();
        assert_eq!(message.tokens.cache_write, 123);
        assert_eq!(message.tokens.input, 0);
        // The enum alone is not usage.
        assert!(parse_usage_blob(&[(1, 1132)]).is_none());
    }

    #[test]
    fn malformed_blob_returns_none_without_panic() {
        let mut seen = HashSet::new();
        // Empty buffer: no chatModel sub-message.
        assert!(
            parse_gen_metadata_default(&[], "s", 0, &StepTimestamps::default(), &mut seen)
                .is_none()
        );
        // Garbage bytes that do not form a valid wire-format message.
        assert!(parse_gen_metadata_default(
            &[0xff, 0xff, 0xff, 0xff],
            "s",
            0,
            &StepTimestamps::default(),
            &mut seen
        )
        .is_none());
        // A length-delimited #1 whose declared length overruns the buffer:
        // exercises the ProtoReader bounds check (must stop, not index OOB).
        let truncated = [(1u8 << 3) | 2, 0x7f, 0x01, 0x02];
        assert!(parse_gen_metadata_default(
            &truncated,
            "s",
            0,
            &StepTimestamps::default(),
            &mut seen
        )
        .is_none());
        // Valid outer #1 wrapping a #4 usage whose declared length overruns:
        // the inner reader must bail without panicking.
        let inner = [(4u8 << 3) | 2, 0x40, 0x00];
        let mut outer = vec![(1u8 << 3) | 2, inner.len() as u8];
        outer.extend_from_slice(&inner);
        assert!(
            parse_gen_metadata_default(&outer, "s", 0, &StepTimestamps::default(), &mut seen)
                .is_none()
        );
    }

    #[test]
    fn proto_timestamp_ms_overflow_returns_none_without_panic() {
        // A malformed Timestamp can carry a `seconds` varint whose `* 1000`
        // overflows i64. Debug builds (overflow-checks = on) would panic on the
        // unchecked multiply; the decode must degrade to None instead, matching
        // the module's malformed-data contract.
        let mut overflow = Vec::new();
        overflow.extend(enc_varint(1, i64::MAX as u64)); // seconds -> *1000 overflows
        overflow.extend(enc_varint(2, 0)); // nanos
        assert_eq!(proto_timestamp_ms(&overflow), None);

        // The boundary case: largest `seconds` whose *1000 still fits i64 must
        // decode, proving the guard rejects only genuine overflow.
        let ok_seconds = i64::MAX / 1000;
        let mut ok = Vec::new();
        ok.extend(enc_varint(1, ok_seconds as u64));
        ok.extend(enc_varint(2, 0));
        assert_eq!(proto_timestamp_ms(&ok), Some(ok_seconds * 1000));

        // A normal, in-range stamp still decodes (seconds + nanos -> ms).
        let mut normal = Vec::new();
        normal.extend(enc_varint(1, 1_781_000_000));
        normal.extend(enc_varint(2, 250_000_000)); // +250ms
        assert_eq!(
            proto_timestamp_ms(&normal),
            Some(1_781_000_000 * 1000 + 250)
        );
    }

    #[test]
    fn proto_timestamp_ms_rejects_out_of_range_nanos() {
        // The protobuf Timestamp spec requires `nanos` in 0..=999_999_999.
        // An out-of-range `nanos` marks the stamp malformed (None) rather than
        // producing a skewed time. 1_000_000_000 (== one extra second) is the
        // first invalid value above the inclusive upper bound.
        let mut bad_nanos = Vec::new();
        bad_nanos.extend(enc_varint(1, 1_781_000_000)); // valid seconds
        bad_nanos.extend(enc_varint(2, 1_000_000_000)); // nanos out of range
        assert_eq!(proto_timestamp_ms(&bad_nanos), None);

        // A nanos varint large enough to be negative once cast to i64 is also
        // rejected (never wraps to a bogus negative offset).
        let mut huge_nanos = Vec::new();
        huge_nanos.extend(enc_varint(1, 1_781_000_000));
        huge_nanos.extend(enc_varint(2, u64::MAX));
        assert_eq!(proto_timestamp_ms(&huge_nanos), None);

        // The inclusive upper bound is accepted (999_999_999 ns -> +999 ms).
        let mut max_nanos = Vec::new();
        max_nanos.extend(enc_varint(1, 1_781_000_000));
        max_nanos.extend(enc_varint(2, 999_999_999));
        assert_eq!(
            proto_timestamp_ms(&max_nanos),
            Some(1_781_000_000 * 1000 + 999)
        );

        // End-to-end: a gen_metadata row whose #9.#4 carries out-of-range nanos
        // must fall back to the session-created timestamp (the caller's invalid
        // -> None -> session fallback path), not adopt a skewed per-turn stamp.
        let session_fallback = 222_000_i64;
        let mut usage = Vec::new();
        usage.extend(enc_varint(2, 500)); // input
        usage.extend(enc_varint(10, 300)); // output
        usage.extend(enc_len(11, b"bad-nanos")); // responseId

        let mut gen_time = Vec::new();
        gen_time.extend(enc_varint(1, 1_781_000_000)); // seconds
        gen_time.extend(enc_varint(2, 1_000_000_000)); // nanos out of range
        let gen9 = enc_len(4, &gen_time);

        let mut chat_model = Vec::new();
        chat_model.extend(enc_len(4, &usage));
        chat_model.extend(enc_len(9, &gen9));
        chat_model.extend(enc_len(19, b"gemini-3-flash-a"));
        let blob = enc_len(1, &chat_model);

        let mut seen = HashSet::new();
        let message = parse_gen_metadata_default(
            &blob,
            "s",
            session_fallback,
            &StepTimestamps::default(),
            &mut seen,
        )
        .unwrap();
        assert_eq!(
            message.timestamp, session_fallback,
            "out-of-range per-generation nanos must fall back to the session timestamp"
        );
    }

    #[test]
    fn file_uri_to_path_handles_windows_posix_and_unc() {
        // Empty authority + Windows drive: drop the slash before the drive.
        assert_eq!(
            file_uri_to_path("file:///C:/Users/Frank/obsidian-vault").as_deref(),
            Some("C:/Users/Frank/obsidian-vault")
        );
        // Empty authority + POSIX absolute: keep as-is.
        assert_eq!(
            file_uri_to_path("file:///home/frank/project").as_deref(),
            Some("/home/frank/project")
        );
        // Non-empty authority is a UNC path; the host must survive as `//host`.
        assert_eq!(
            file_uri_to_path("file://server/share/code").as_deref(),
            Some("//server/share/code")
        );
        // Percent-encoded UTF-8 (CJK) decodes to valid characters.
        assert_eq!(
            file_uri_to_path("file:///D:/%E6%88%91%E7%9A%84").as_deref(),
            Some("D:/我的")
        );
        // Anything without the scheme prefix is rejected.
        assert_eq!(file_uri_to_path("not-a-file-uri"), None);
    }

    #[test]
    fn native_timestamp_takes_precedence_over_step_and_session() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("native-precedence.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);
             CREATE TABLE steps (idx integer, step_type integer, metadata blob);",
        )
        .unwrap();

        let native_sec = 1_783_000_000u64;
        let native_nano = 250_000_000u64;
        let expected_native_ms = 1_783_000_000 * 1000 + 250;

        let step_sec = 1_782_000_000u64;
        let step_nano = 100_000_000u64;

        conn.execute(
            "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
            params![build_gen_metadata_full(
                "gemini-3-flash-a",
                Some(b"resp-1"),
                Some((native_sec, native_nano))
            )],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (0, 15, ?1)",
            params![build_step_metadata(b"resp-1", step_sec, step_nano)],
        )
        .unwrap();
        drop(conn);

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        let msg = &messages[0];
        assert_eq!(msg.timestamp, expected_native_ms);
        assert_standard_message_fields(msg, Some("resp-1"));
    }

    #[test]
    fn steps_join_succeeds_when_native_timestamp_absent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("steps-join.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);
             CREATE TABLE steps (idx integer, step_type integer, metadata blob);",
        )
        .unwrap();

        let step_sec = 1_782_000_000u64;
        let step_nano = 100_000_000u64;
        let expected_step_ms = 1_782_000_000 * 1000 + 100;

        conn.execute(
            "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
            params![build_gen_metadata_full(
                "gemini-3-flash-a",
                Some(b"resp-1"),
                None
            )],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (0, 15, ?1)",
            params![build_step_metadata(b"resp-1", step_sec, step_nano)],
        )
        .unwrap();
        drop(conn);

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        let msg = &messages[0];
        assert_eq!(msg.timestamp, expected_step_ms);
        assert_standard_message_fields(msg, Some("resp-1"));
    }

    #[test]
    fn join_fallback_when_generation_has_no_response_id() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("no-response-id.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);
             CREATE TABLE steps (idx integer, step_type integer, metadata blob);",
        )
        .unwrap();

        conn.execute(
            "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
            params![build_gen_metadata_full("gemini-3-flash-a", None, None)],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (0, 15, ?1)",
            params![build_step_metadata(b"resp-1", 1_782_000_000, 0)],
        )
        .unwrap();
        drop(conn);

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        let msg = &messages[0];
        assert_eq!(msg.timestamp, 1_781_502_653_000);
        assert_standard_message_fields(msg, None);
    }

    #[test]
    fn join_fallback_when_multiple_steps_match_response_id() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ambiguous-steps.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);
             CREATE TABLE steps (idx integer, step_type integer, metadata blob);",
        )
        .unwrap();

        conn.execute(
            "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
            params![build_gen_metadata_full(
                "gemini-3-flash-a",
                Some(b"resp-1"),
                None
            )],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();
        // Two steps with same responseId (different timestamps) -> ambiguous
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (0, 15, ?1)",
            params![build_step_metadata(b"resp-1", 1_782_000_000, 0)],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (1, 15, ?1)",
            params![build_step_metadata(b"resp-1", 1_782_500_000, 0)],
        )
        .unwrap();
        drop(conn);

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        let msg = &messages[0];
        assert_eq!(msg.timestamp, 1_781_502_653_000);
        assert_standard_message_fields(msg, Some("resp-1"));
    }

    #[test]
    fn join_fallback_when_multiple_steps_have_identical_timestamps() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("identical-ambiguous-steps.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);
             CREATE TABLE steps (idx integer, step_type integer, metadata blob);",
        )
        .unwrap();

        conn.execute(
            "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
            params![build_gen_metadata_full(
                "gemini-3-flash-a",
                Some(b"resp-1"),
                None
            )],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();
        // Two steps with same responseId and identical timestamps -> ambiguous
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (0, 15, ?1)",
            params![build_step_metadata(b"resp-1", 1_782_000_000, 0)],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (1, 15, ?1)",
            params![build_step_metadata(b"resp-1", 1_782_000_000, 0)],
        )
        .unwrap();
        drop(conn);

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        let msg = &messages[0];
        assert_eq!(msg.timestamp, 1_781_502_653_000);
        assert_standard_message_fields(msg, Some("resp-1"));
    }

    #[test]
    fn join_fallback_when_step_timestamp_is_invalid() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("invalid-step-time.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);
             CREATE TABLE steps (idx integer, step_type integer, metadata blob);",
        )
        .unwrap();

        conn.execute(
            "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
            params![build_gen_metadata_full(
                "gemini-3-flash-a",
                Some(b"resp-1"),
                None
            )],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();

        // Step timestamp carries out-of-range nanos (1_000_000_000)
        let mut bad_ts = Vec::new();
        bad_ts.extend(enc_varint(1, 1_782_000_000));
        bad_ts.extend(enc_varint(2, 1_000_000_000));
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (0, 15, ?1)",
            params![build_step_metadata_raw(Some(b"resp-1"), Some(&bad_ts))],
        )
        .unwrap();
        drop(conn);

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        let msg = &messages[0];
        assert_eq!(msg.timestamp, 1_781_502_653_000);
        assert_standard_message_fields(msg, Some("resp-1"));
    }

    #[test]
    fn join_fallback_when_steps_table_missing_or_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing-steps.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);",
        )
        .unwrap();

        conn.execute(
            "INSERT INTO gen_metadata (idx, data, size) VALUES (0, ?1, 0)",
            params![build_gen_metadata_full(
                "gemini-3-flash-a",
                Some(b"resp-1"),
                None
            )],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();
        drop(conn);

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        let msg = &messages[0];
        assert_eq!(msg.timestamp, 1_781_502_653_000);
        assert_standard_message_fields(msg, Some("resp-1"));
    }

    #[test]
    fn read_step_timestamps_filters_and_marks_ambiguous() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE steps (idx integer, step_type integer, metadata blob);")
            .unwrap();

        // 1. Valid step_type=15
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (0, 15, ?1)",
            params![build_step_metadata(b"key-unique", 1_782_000_000, 0)],
        )
        .unwrap();

        // 2. step_type != 15 should be ignored
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (1, 14, ?1)",
            params![build_step_metadata(b"key-ignored-type", 1_782_000_000, 0)],
        )
        .unwrap();

        // 3. metadata NULL should be ignored
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (2, 15, NULL)",
            [],
        )
        .unwrap();

        // 4. Duplicate keys become Ambiguous
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (3, 15, ?1)",
            params![build_step_metadata(b"key-ambig", 1_782_000_000, 0)],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, metadata) VALUES (4, 15, ?1)",
            params![build_step_metadata(b"key-ambig", 1_782_100_000, 0)],
        )
        .unwrap();

        let map = read_step_timestamps(&conn)
            .expect("step timestamps")
            .by_response_id;
        assert_eq!(
            map.get(b"key-unique".as_slice()),
            Some(&StepTimestamp::Unique(1_782_000_000_000))
        );
        assert_eq!(map.get(b"key-ignored-type".as_slice()), None);
        assert_eq!(
            map.get(b"key-ambig".as_slice()),
            Some(&StepTimestamp::Ambiguous)
        );
    }

    fn build_row_with_gen9(gen9: &[u8], response_id: &str) -> Vec<u8> {
        let mut usage = Vec::new();
        usage.extend(enc_varint(2, 500)); // input
        usage.extend(enc_varint(10, 300)); // output
        usage.extend(enc_len(11, response_id.as_bytes())); // responseId

        let mut chat_model = Vec::new();
        chat_model.extend(enc_len(4, &usage));
        chat_model.extend(enc_len(9, gen9));
        chat_model.extend(enc_len(19, b"gemini-3-flash-a"));
        enc_len(1, &chat_model)
    }

    fn build_step_meta(seconds: i64, resp_id: Option<&str>, gen_idx: Option<u64>) -> Vec<u8> {
        let mut ts = Vec::new();
        ts.extend(enc_varint(1, seconds as u64));
        ts.extend(enc_varint(2, 0));

        let mut meta = Vec::new();
        meta.extend(enc_len(1, &ts));
        if let Some(resp_id) = resp_id {
            meta.extend(enc_len(9, &enc_len(11, resp_id.as_bytes())));
        }
        if let Some(gen_idx) = gen_idx {
            meta.extend(enc_len(20, &enc_varint(3, gen_idx)));
        }
        meta
    }

    /// A 1.1.18-shaped database: `#9` carries cache metadata instead of `#9.#4`.
    fn write_modern_db(path: &Path, rows: &[(i64, &str)], steps: &[Vec<u8>]) {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(
            "CREATE TABLE gen_metadata (idx integer, data blob, size integer);
             CREATE TABLE trajectory_metadata_blob (id text, data blob);
             CREATE TABLE steps (idx integer, step_type integer, metadata blob);",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?1)",
            params![build_trajectory_meta()],
        )
        .unwrap();
        let cache_metadata = enc_len(10, b"cache metadata payload that is not a timestamp");
        for (idx, resp_id) in rows {
            conn.execute(
                "INSERT INTO gen_metadata (idx, data, size) VALUES (?1, ?2, 0)",
                params![idx, build_row_with_gen9(&cache_metadata, resp_id)],
            )
            .unwrap();
        }
        for (i, meta) in steps.iter().enumerate() {
            conn.execute(
                "INSERT INTO steps (idx, step_type, metadata) VALUES (?1, 15, ?2)",
                params![i as i64, meta],
            )
            .unwrap();
        }
    }

    // Ported from upstream #1327.
    #[test]
    fn steps_table_dates_modern_agy_turns_by_response_id() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("steps-timestamp.db");
        let session_created_ms = 1_781_502_653_000_i64;
        let turn1_seconds = 1_789_200_000_i64;
        let turn2_seconds = 1_789_217_157_i64;
        write_modern_db(
            &path,
            &[(0, "resp-step-1"), (1, "resp-step-2")],
            &[
                build_step_meta(turn1_seconds, Some("resp-step-1"), None),
                build_step_meta(turn2_seconds, Some("resp-step-2"), None),
            ],
        );

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].timestamp, turn1_seconds * 1_000);
        assert_eq!(messages[1].timestamp, turn2_seconds * 1_000);
        assert!(messages.iter().all(|m| m.timestamp != session_created_ms));
    }

    // Ported from upstream #1327: the join key is the real `gen_metadata.idx`,
    // not the row's position, so gaps in idx must still line up.
    #[test]
    fn steps_table_dates_modern_agy_turns_by_gen_idx_with_gaps() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("steps-gap-timestamp.db");
        let session_created_ms = 1_781_502_653_000_i64;
        let turn1_seconds = 1_789_200_000_i64;
        let turn2_seconds = 1_789_217_157_i64;
        write_modern_db(
            &path,
            &[(3, ""), (7, "")],
            &[
                build_step_meta(turn1_seconds, None, Some(3)),
                build_step_meta(turn2_seconds, None, Some(7)),
            ],
        );

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].timestamp, turn1_seconds * 1_000);
        assert_eq!(messages[1].timestamp, turn2_seconds * 1_000);
        assert!(messages.iter().all(|m| m.timestamp != session_created_ms));
    }

    #[test]
    fn response_id_join_takes_precedence_over_gen_idx() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("steps-precedence.db");
        let by_id_seconds = 1_789_200_000_i64;
        let by_idx_seconds = 1_789_300_000_i64;
        write_modern_db(
            &path,
            &[(0, "resp-1")],
            &[
                build_step_meta(by_id_seconds, Some("resp-1"), None),
                build_step_meta(by_idx_seconds, None, Some(0)),
            ],
        );

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].timestamp, by_id_seconds * 1_000);
    }

    #[test]
    fn gen_idx_join_falls_back_to_session_when_ambiguous() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("steps-gen-idx-ambiguous.db");
        write_modern_db(
            &path,
            &[(4, "")],
            &[
                build_step_meta(1_789_200_000, None, Some(4)),
                build_step_meta(1_789_300_000, None, Some(4)),
            ],
        );

        let messages = parse_antigravity_cli_file(&path);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].timestamp, 1_781_502_653_000);
    }
}
