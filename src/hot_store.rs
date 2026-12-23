//! The parsed messages of sources that have not changed, kept in memory in a
//! compact form, so a scan reads only the sources that did change.
//!
//! A held source stands for a cache hit, nothing more: its rows are the cached
//! messages before pricing, dating, filtering and cross-file dedup, and the
//! scan applies those to every row in path order as it does to a cached entry.
//!
//! Off by default. It costs about 100 bytes per message, which only a process
//! that scans again and again gets back. [`crate::hold_unchanged_sources`]
//! turns it on. It holds something only where [`file_stamp`] works and can be
//! trusted (local APFS on macOS, local NTFS on Windows); elsewhere every lookup
//! misses.

use crate::held_file::SavedLane;
use crate::message_cache::{
    file_stamp, stamps_settled, CacheShardKey, CachedSourceEntry, FileStamp, SavedShardStamps,
    ShardStamps, SourceFingerprint,
};
use crate::sessions::{utils::file_modified_timestamp_ms, UnifiedMessage};
use crate::TokenBreakdown;
use serde::{Deserialize, Serialize};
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
        // In the order `read_saved` takes them.
        let mut read = READ.lock().unwrap_or_else(|p| p.into_inner());
        read.clear();
        lock().clear();
    }
}

/// Cache folders whose file (see `held_file`) this process has read.
static READ: LazyLock<Mutex<HashSet<PathBuf>>> = LazyLock::new(Mutex::default);

/// Takes up what an earlier process saved for this cache folder, once. Only the
/// process's own has a file, see [`save`].
pub(crate) fn read_saved(cache_root: &Path) {
    let is_read = || {
        let read = READ.lock().unwrap_or_else(|p| p.into_inner());
        read.contains(cache_root)
    };
    if !is_enabled() || is_read() {
        return;
    }
    // Without a lock: the first scan can be a background one on a thread that
    // hardly gets any CPU, and one that a user waits for must not wait for it.
    // Both then read the file, and the second finds everything in place.
    let saved = crate::held_file::load(cache_root);
    crate::sessions::antigravity_cli::remember_parsed_dbs(saved.databases);
    let lanes: Vec<(Lane, HeldLane)> = saved
        .lanes
        .into_iter()
        .map(|(lane, saved)| {
            let mut held = HeldLane::new();
            let used = held.used;
            held.shards = Some(saved.shards);
            held.known.extend(saved.known);
            let sources = saved.sources.into_iter();
            held.sources
                .extend(sources.map(|(path, source)| (path, Held { source, used })));
            (lane, held)
        })
        .collect();
    let mut read = READ.lock().unwrap_or_else(|p| p.into_inner());
    if !is_enabled() || !read.insert(cache_root.to_path_buf()) {
        return;
    }
    let mut store = lock();
    for (lane, held) in lanes {
        // Not over what a scan of this process has put there.
        store.entry(lane).or_insert(held);
    }
}

/// Writes what is held for the process's own cache folder to its file. Not for
/// the folder of an explicit source context: its owner can clear that folder,
/// and must not find usage in it again when this process ends.
pub(crate) fn save() {
    // In the order `read_saved` takes them.
    let read = READ.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let Some(root) = crate::message_cache::resolved_cache_root(None) else {
        return;
    };
    // Before its file was read, it has more than this process does.
    if !is_enabled() || !read.contains(&root) {
        return;
    }
    let mut lanes = Vec::new();
    for (lane, held) in lock().iter() {
        // Without `shards` no scan of it has finished.
        let Some(shards) = held.shards.clone() else {
            continue;
        };
        if lane.cache_root.as_ref() == Some(&root) {
            // Those of the last scan: the others would never age out.
            let sources = held.sources.iter().filter(|(_, it)| it.used >= held.used);
            let saved = SavedLane {
                shards,
                known: held.known.iter().cloned().collect(),
                sources: sources
                    .map(|(path, held)| (path.clone(), Arc::clone(&held.source)))
                    .collect(),
            };
            lanes.push((lane.clone(), saved));
        }
    }
    let databases = crate::sessions::antigravity_cli::parsed_dbs();
    if lanes.is_empty() && databases.is_empty() {
        return;
    }
    if let Err(error) = crate::held_file::save(&root, &lanes, &databases) {
        tracing::warn!(kind = ?error.kind(), "held sources were not saved");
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

#[derive(Clone, Serialize, Deserialize)]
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

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct HotSource {
    files: Vec<PathBuf>,
    stamps: Vec<Option<FileStamp>>,
    /// The cache shard the rows came from, for a lane whose entries hold turns
    /// that are no longer in the files: another process can add some.
    shard: Option<(usize, Option<FileStamp>)>,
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
    /// stamp of what was read. `shards` is for a lane that retains turns.
    pub(crate) fn build(
        path: &Path,
        fingerprint: &SourceFingerprint,
        started: SystemTime,
        shards: Option<&ShardStamps>,
        entry: Option<&CachedSourceEntry>,
    ) -> Option<Self> {
        let shard = match shards {
            Some(shards) => Some(shards.of(path)?),
            None => None,
        };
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
        // A file deleted since it was read has no stamp that could show it, and
        // one that grew under an open writer may not have a new change time yet
        // (Windows promises that only for when the writer closes it).
        let related = fingerprint.related_files.iter();
        let sizes = std::iter::once(Some(fingerprint.size))
            .chain(related.map(|file| file.exists.then_some(file.size)));
        if !stamps
            .iter()
            .map(|stamp| stamp.map(|stamp| stamp.size()))
            .eq(sizes)
        {
            return None;
        }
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
            shard,
            contexts,
            rows,
        })
    }

    pub(crate) fn has_utf8_paths(&self) -> bool {
        self.files.iter().all(|file| file.to_str().is_some())
    }

    pub(crate) fn is_well_formed(&self) -> bool {
        self.files.len() == self.stamps.len()
            && self.rows.iter().all(|row| row.context() < self.contexts.len())
    }

    /// See `held_file`: the same volume under another device number.
    pub(crate) fn move_device(&mut self, from: u64, to: u64) {
        let shard = self.shard.iter_mut().filter_map(|(_, stamp)| stamp.as_mut());
        for stamp in self.stamps.iter_mut().flatten().chain(shard) {
            stamp.move_device(from, to);
        }
    }

    fn is_current(&self, shards: Option<&ShardStamps>) -> bool {
        let shard_is_current = match (self.shard, shards) {
            (Some(shard), Some(shards)) => shards.is_current(shard),
            (None, None) => true,
            _ => false,
        };
        shard_is_current && self.files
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

/// What a source's rows depend on besides its files.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Lane {
    pub client: &'static str,
    /// A Claude source's client depends on the home its cc-mirror variants are
    /// looked up in.
    pub home: PathBuf,
    /// Retained turns are only in the cache folder they were written to.
    pub cache_root: Option<PathBuf>,
}

struct Held {
    source: Arc<HotSource>,
    used: Instant,
}

struct HeldLane {
    used: Instant,
    sources: HashMap<PathBuf, Held>,
    /// The paths of all scans, without those pruned since their file went.
    known: HashSet<PathBuf>,
    /// The cache shards as the last scan found them. Every entry of a shard
    /// that has not changed since is of a known path, or its file existed then.
    shards: Option<SavedShardStamps>,
}

impl HeldLane {
    fn new() -> Self {
        Self {
            used: Instant::now(),
            sources: HashMap::new(),
            known: HashSet::new(),
            shards: None,
        }
    }
}

type Store = HashMap<Lane, HeldLane>;
static STORE: LazyLock<Mutex<Store>> = LazyLock::new(Mutex::default);

/// A source no scan asked for in this long was deleted, or its folder was
/// removed from the settings.
const UNUSED_LIMIT: Duration = Duration::from_secs(24 * 60 * 60);

fn lock() -> MutexGuard<'static, Store> {
    STORE.lock().unwrap_or_else(|p| p.into_inner())
}

#[derive(Default)]
pub(crate) struct Lookup {
    /// For each path, its held source if every file it came from is unchanged.
    pub held: Vec<Option<Arc<HotSource>>>,
    /// Known paths whose file is gone. Their cache entries have to be pruned: a
    /// new file at such a path would inherit the old one's history.
    pub gone: Vec<PathBuf>,
    /// Shards written since the last scan, by this process or another. They can
    /// have entries of files that are gone and were never known here. `None`
    /// before the first scan.
    pub changed: Option<HashSet<CacheShardKey>>,
}

/// All misses when holding is off. `retains`: whether the lane's entries hold
/// turns that are no longer in the files (see `HotSource::shard`). What is held
/// for a path that `may_hold` turns down is dropped. `is_deleted` tells a
/// deleted file from one that is out of reach.
pub(crate) fn lookup(
    lane: &Lane,
    paths: &[PathBuf],
    shards: &ShardStamps,
    retains: bool,
    may_hold: &dyn Fn(&Path) -> bool,
    is_deleted: &(dyn Fn(&Path) -> bool + Sync),
) -> Lookup {
    use rayon::prelude::*;
    let mut found: Vec<Option<Arc<HotSource>>> = vec![None; paths.len()];
    let mut store = lock();
    // Checked under the lock `set_enabled` clears under.
    if !is_enabled() {
        return Lookup {
            held: found,
            ..Lookup::default()
        };
    }
    let now = Instant::now();
    let this = store.entry(lane.clone()).or_insert_with(HeldLane::new);
    this.used = now;
    for (path, slot) in paths.iter().zip(&mut found) {
        if !may_hold(path) {
            this.sources.remove(path);
        } else if let Some(held) = this.sources.get_mut(path) {
            held.used = now;
            *slot = Some(Arc::clone(&held.source));
        }
    }
    let changed = this
        .shards
        .as_ref()
        .map(|earlier| shards.changed_since(earlier));
    let scanned: HashSet<&PathBuf> = paths.iter().collect();
    let unlisted: Vec<PathBuf> = this
        .known
        .iter()
        .filter(|path| !scanned.contains(path))
        .cloned()
        .collect();
    this.sources
        .retain(|_, held| now.duration_since(held.used) < UNUSED_LIMIT);
    store.retain(|_, lane| now.duration_since(lane.used) < UNUSED_LIMIT);
    drop(store);
    // Not under the lock: a folder that is gone from the settings may be slow.
    // What is only out of reach stays known: its file may still go.
    let gone = unlisted
        .into_par_iter()
        .filter(|path| is_deleted(path))
        .collect();
    let held = found
        .into_par_iter()
        .map(|source| source.filter(|source| source.is_current(retains.then_some(shards))))
        .collect();
    Lookup {
        held,
        gone,
        changed,
    }
}

/// Call at the end of a scan of `paths`, with the `shards` its `lookup` got and
/// what that found gone. `unsaved`: the shards that were not read, or not
/// written after pruning, `None` for all. The next lookup finds theirs again.
pub(crate) fn scanned(
    lane: &Lane,
    paths: &[PathBuf],
    shards: &ShardStamps,
    gone: &[PathBuf],
    unsaved: Option<HashSet<usize>>,
) {
    if let Some(this) = lock().get_mut(lane) {
        if let Some(unsaved) = unsaved {
            this.shards = Some(shards.to_saved(&unsaved));
            for path in gone {
                if !unsaved.contains(&shards.index_of(path)) {
                    this.known.remove(path);
                    this.sources.remove(path);
                }
            }
        }
        for path in paths {
            if !this.known.contains(path) {
                this.known.insert(path.clone());
            }
        }
    }
}

pub(crate) fn hold(lane: &Lane, built: Vec<(PathBuf, HotSource)>) {
    if built.is_empty() {
        return;
    }
    let mut store = lock();
    // Checked under the lock `set_enabled` clears under.
    if !is_enabled() {
        return;
    }
    let held = store.entry(lane.clone()).or_insert_with(HeldLane::new);
    let used = Instant::now();
    held.sources.extend(built.into_iter().map(|(path, source)| {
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

    /// The sidecar was read, then deleted before the stamps were taken.
    #[cfg(any(target_os = "macos", windows))]
    #[test]
    fn a_source_whose_sidecar_is_gone_again_is_not_held() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("agent-1.jsonl");
        let sidecar = dir.path().join("agent-1.meta.json");
        std::fs::write(&path, "x").unwrap();
        std::fs::write(&sidecar, "{}").unwrap();
        let mut fingerprint = SourceFingerprint::from_path(&path).unwrap();
        fingerprint.related_files = vec![crate::message_cache::RelatedFileFingerprint {
            suffix: "meta".to_string(),
            path: crate::message_cache::CachedPath::from_path(&sidecar),
            exists: true,
            size: 2,
            modified_ns: 0,
            sample_hashes: Vec::new(),
            content_hash: [0; 32],
        }];
        let later = SystemTime::now() + Duration::from_secs(10);
        let build = || HotSource::build(&path, &fingerprint, later, None, None);
        assert!(build().is_some(), "control");
        std::fs::remove_file(&sidecar).unwrap();
        assert!(build().is_none());
    }

    /// A turn was appended after the read, and the change time does not say so.
    #[cfg(any(target_os = "macos", windows))]
    #[test]
    fn a_source_that_grew_after_it_was_read_is_not_held() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("a.jsonl");
        std::fs::write(&path, "x").unwrap();
        let fingerprint = SourceFingerprint::from_path(&path).unwrap();
        let later = SystemTime::now() + Duration::from_secs(10);
        let build = || HotSource::build(&path, &fingerprint, later, None, None);
        assert!(build().is_some(), "control");
        std::fs::write(&path, "xy").unwrap();
        assert!(build().is_none());
    }
}
