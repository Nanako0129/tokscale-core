//! The parsed messages of sources that have not changed, kept in memory in a
//! compact form, so a scan reads only the sources that did change.
//!
//! A held source stands for a cache hit, nothing more: its rows are the cached
//! messages before pricing, dating, filtering and cross-file dedup, and the
//! scan applies those to every row in path order as it does to a cached entry.
//!
//! Off by default. It costs about 100 bytes per message, which only a process
//! that scans again and again gets back. [`crate::hold_unchanged_sources`]
//! turns it on. It holds something only where [`file_stamp`] works (macOS,
//! local APFS); elsewhere every lookup misses.

use crate::message_cache::{
    file_stamp, stamps_settled, CachedSourceEntry, FileStamp, SourceFingerprint,
};
use crate::sessions::{utils::file_modified_timestamp_ms, UnifiedMessage};
use crate::TokenBreakdown;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

static ENABLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    if !on {
        lock().clear();
    }
}

/// Seconds added to the time a source was read, so that a test need not wait
/// for its files to settle.
#[cfg(test)]
pub(crate) static TEST_SETTLED_FOR: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(crate) fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// 128 bits of a dedup key, never 0. Sets of these replace sets of keys; two
/// keys of one history sharing a value is out of reach.
pub(crate) fn key_hash(key: &str) -> u128 {
    let half = |salt: u8| {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        salt.hash(&mut hasher);
        key.hash(&mut hasher);
        hasher.finish()
    };
    ((u128::from(half(1)) << 64) | u128::from(half(2))).max(1)
}

/// The numbers of one message. Its text fields are in `HotSource::contexts`.
pub(crate) struct HotRow {
    /// `key_hash` of the dedup key, 0 without one. Two halves, because a
    /// `u128` would align every row to 16 bytes.
    key: [u64; 2],
    /// For a message without a time of its own, its file's modification time,
    /// which is one of the stamps and so stays right while the source is held.
    pub timestamp: i64,
    tokens: TokenBreakdown,
    cost: f64,
    /// `i64::MIN` for none.
    duration_ms: i64,
    message_count: i32,
    context: u32,
    is_turn_start: bool,
    /// See `CachedSourceEntry::retained_keys`.
    pub retained: bool,
}

pub(crate) struct HotSource {
    files: Vec<PathBuf>,
    stamps: Vec<Option<FileStamp>>,
    /// One message per distinct set of text fields, without dedup keys.
    pub contexts: Vec<UnifiedMessage>,
    pub rows: Vec<HotRow>,
}

impl HotRow {
    pub(crate) fn context(&self) -> usize {
        self.context as usize
    }

    pub(crate) fn key(&self) -> Option<u128> {
        let key = (u128::from(self.key[0]) << 64) | u128::from(self.key[1]);
        (key != 0).then_some(key)
    }

    /// Turns `message`, a copy of this row's context that an earlier row may
    /// have priced, into this row's message (without its dedup key).
    pub(crate) fn fill(&self, context: &UnifiedMessage, message: &mut UnifiedMessage) {
        message.agent.clone_from(&context.agent);
        message.cost_source = context.cost_source;
        message.timestamp = self.timestamp;
        message.tokens = self.tokens.clone();
        message.cost = self.cost;
        message.duration_ms = (self.duration_ms != i64::MIN).then_some(self.duration_ms);
        message.message_count = self.message_count;
        message.is_turn_start = self.is_turn_start;
    }
}

impl HotSource {
    /// `started` is before the first read of the source, and `entry` is what
    /// that read confirmed or parsed, `None` for a source without messages.
    /// Every file must have settled by `started`, so that its stamp now is the
    /// stamp of what was read.
    pub(crate) fn build(
        path: &Path,
        fingerprint: &SourceFingerprint,
        started: SystemTime,
        entry: Option<&CachedSourceEntry>,
    ) -> Option<Self> {
        let mut files = vec![path.to_path_buf()];
        files.extend(
            fingerprint
                .related_files
                .iter()
                .map(|file| file.path.to_path_buf()),
        );
        let stamps = files
            .iter()
            .map(|file| file_stamp(file))
            .collect::<Option<Vec<_>>>()?;
        #[cfg(test)]
        let started = started + Duration::from_secs(TEST_SETTLED_FOR.load(Ordering::Relaxed));
        if !stamps_settled(&files, &stamps, started) {
            return None;
        }
        let (contexts, rows) = entry
            .map(|entry| compact(entry, file_modified_timestamp_ms(path)))
            .unwrap_or_default();
        Some(Self {
            files,
            stamps,
            contexts,
            rows,
        })
    }

    fn is_current(&self) -> bool {
        self.files
            .iter()
            .zip(&self.stamps)
            .all(|(file, stamp)| file_stamp(file).as_ref() == Some(stamp))
    }
}

fn compact(entry: &CachedSourceEntry, file_timestamp: i64) -> (Vec<UnifiedMessage>, Vec<HotRow>) {
    let fallback: HashSet<usize> = entry.fallback_timestamp_indices.iter().copied().collect();
    let mut contexts: Vec<UnifiedMessage> = Vec::new();
    let mut rows = Vec::with_capacity(entry.messages.len());
    let mut last = 0;
    for (index, message) in entry.messages.iter().enumerate() {
        if !contexts
            .get(last)
            .is_some_and(|context| same_text(context, message))
        {
            last = contexts
                .iter()
                .position(|context| same_text(context, message))
                .unwrap_or_else(|| {
                    contexts.push(UnifiedMessage {
                        dedup_key: None,
                        dedup_aliases: Vec::new(),
                        ..message.clone()
                    });
                    contexts.len() - 1
                });
        }
        let key = match message.dedup_key.as_deref() {
            None | Some("") => 0,
            Some(key) => key_hash(key),
        };
        rows.push(HotRow {
            key: [(key >> 64) as u64, key as u64],
            timestamp: if fallback.contains(&index) {
                file_timestamp
            } else {
                message.timestamp
            },
            tokens: message.tokens.clone(),
            cost: message.cost,
            duration_ms: message.duration_ms.unwrap_or(i64::MIN),
            message_count: message.message_count,
            context: last as u32,
            is_turn_start: message.is_turn_start,
            retained: message
                .dedup_key
                .as_ref()
                .is_some_and(|key| entry.retained_keys.contains(key)),
        });
    }
    (contexts, rows)
}

/// Whether two messages differ only in what a [`HotRow`] carries, and in
/// `date`, which every scan that reads it assigns from the timestamp.
fn same_text(a: &UnifiedMessage, b: &UnifiedMessage) -> bool {
    a.client == b.client
        && a.model_id == b.model_id
        && a.provider_id == b.provider_id
        && a.session_id == b.session_id
        && a.workspace_key == b.workspace_key
        && a.workspace_label == b.workspace_label
        && a.agent == b.agent
        && a.cost_source == b.cost_source
}

/// Which lane read a source, for which home: a Claude source's client depends
/// on the home its cc-mirror variants are looked up in.
pub(crate) type Lane<'a> = (&'static str, &'a Path);

struct Held {
    source: Arc<HotSource>,
    used: Instant,
}

/// lane → home → source path.
type Store = HashMap<&'static str, HashMap<PathBuf, HashMap<PathBuf, Held>>>;
static STORE: LazyLock<Mutex<Store>> = LazyLock::new(Mutex::default);

/// A source no scan asked for in this long was deleted, or its folder was
/// removed from the settings.
const UNUSED_LIMIT: Duration = Duration::from_secs(24 * 60 * 60);

fn lock() -> MutexGuard<'static, Store> {
    STORE.lock().unwrap_or_else(|p| p.into_inner())
}

/// For each path, its held source if every file it came from is unchanged.
/// All misses when holding is off.
pub(crate) fn lookup(lane: Lane, paths: &[PathBuf]) -> Vec<Option<Arc<HotSource>>> {
    use rayon::prelude::*;
    let mut found: Vec<Option<Arc<HotSource>>> = vec![None; paths.len()];
    if !is_enabled() {
        return found;
    }
    if let Some(held) = lock().get_mut(lane.0).and_then(|by| by.get_mut(lane.1)) {
        let now = Instant::now();
        for (path, slot) in paths.iter().zip(&mut found) {
            if let Some(held) = held.get_mut(path) {
                held.used = now;
                *slot = Some(Arc::clone(&held.source));
            }
        }
        held.retain(|_, held| now.duration_since(held.used) < UNUSED_LIMIT);
    }
    found
        .into_par_iter()
        .map(|source| source.filter(|source| source.is_current()))
        .collect()
}

pub(crate) fn hold(lane: Lane, built: Vec<(PathBuf, HotSource)>) {
    if built.is_empty() {
        return;
    }
    let mut store = lock();
    // Checked under the lock `set_enabled` clears under.
    if !is_enabled() {
        return;
    }
    let held = store
        .entry(lane.0)
        .or_default()
        .entry(lane.1.to_path_buf())
        .or_default();
    let used = Instant::now();
    held.extend(built.into_iter().map(|(path, source)| {
        let source = Arc::new(source);
        (path, Held { source, used })
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message_cache::CacheIdentity;
    use crate::sessions::CostSource;
    use crate::ClientId;

    fn message(model: &str, timestamp: i64, key: Option<&str>) -> UnifiedMessage {
        let mut message = UnifiedMessage::new(
            "codex",
            model,
            "openai",
            "session",
            timestamp,
            TokenBreakdown {
                input: timestamp,
                ..Default::default()
            },
            0.5,
        );
        message.dedup_key = key.map(str::to_string);
        message
    }

    #[test]
    fn rows_give_back_their_messages() {
        let mut timed = message("a", 3, None);
        timed.duration_ms = Some(0);
        timed.is_turn_start = true;
        timed.agent = Some("agent".to_string());
        timed.cost_source = CostSource::ProviderReported;
        let messages = vec![
            message("a", 1, Some("k")),
            message("b", 2, Some("")),
            timed,
            message("a", 4, Some("k")),
        ];
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("a.jsonl");
        std::fs::write(&path, "x").unwrap();
        let mut entry = CachedSourceEntry::new(
            CacheIdentity::for_client(ClientId::Codex),
            &path,
            SourceFingerprint::from_path(&path).unwrap(),
            messages.clone(),
            vec![3],
            None,
        );
        entry.retained_keys.insert("k".to_string());

        let (contexts, rows) = compact(&entry, 99);

        assert_eq!(
            contexts.len(),
            3,
            "the last message shares the first's text"
        );
        let keys: Vec<_> = rows.iter().map(HotRow::key).collect();
        let key = Some(key_hash("k"));
        assert_eq!(keys, [key, None, None, key]);
        assert!(rows
            .iter()
            .map(|row| row.retained)
            .eq([true, false, false, true]));
        let mut scratch = contexts.clone();
        for (row, mut original) in rows.iter().zip(messages) {
            let context = row.context();
            row.fill(&contexts[context], &mut scratch[context]);
            original.dedup_key = None;
            original.date.clone_from(&scratch[context].date);
            if original.timestamp == 4 {
                original.timestamp = 99;
            }
            assert_eq!(scratch[context], original);
            // What pricing and the headless label leave for the next row.
            scratch[context].cost = 7.0;
            scratch[context].cost_source = CostSource::Estimated;
            scratch[context].agent = Some("headless".to_string());
        }
    }
}
