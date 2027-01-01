use crate::clients::ClientId;
use crate::sessions::codex::CodexParseState;
use crate::source_health::{classify_io, ReadErrorClass, ReadLog};
use crate::UnifiedMessage;
use bincode::Options;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant, UNIX_EPOCH};

// CACHE_FORMAT_VERSION changes only when the serialized storage layout or a
// cross-client type such as UnifiedMessage changes incompatibly. Parser-only
// changes belong in parser_version() so one client cannot evict every other
// client's cached transcripts.
// 2: Related-file fingerprints now retain their paths and whether they were
// absent when cached. Claude sidechain parent candidates can therefore be
// revalidated without reparsing the sidechain on every warm scan, while a
// later-created parent transcript still invalidates the entry.
// 3: CachedSourceEntry gained `retained_keys`, a new positional field shared
// by every namespace's serialized entries — Codex, Grok, Copilot and all
// others, not just Claude. This is a storage-layout change, not a
// parser-only one, so it belongs here rather than in a single client's
// parser_version: the envelope's format_version gate must reject every
// namespace's pre-bump shard by version before any of them are decoded
// against the new 8-field layout. This invalidates every namespace's cached
// shards once.
// 4: TokenBreakdown gained `cache_write_1h`, appended to a type every
// namespace's payload embeds. Unlike 2 and 3 this bump does not discard the
// old shards: a retaining namespace's format-3 payload is decoded through
// `mod format3` and carried forward, so the turns a compacting rewrite took
// out of a Claude transcript survive it. Everything else still goes cold,
// which costs those namespaces nothing.
const CACHE_FORMAT_VERSION: u32 = 4;
// Claude stores the point a grown transcript resumes from beside each cached
// entry (upstream #1461), in an envelope of its own: a new field on
// CachedSourceEntry would need a generic CACHE_FORMAT_VERSION bump, and Claude
// entries hold retained history a reparse cannot rebuild. A Claude shard
// written at CACHE_FORMAT_VERSION still loads, without checkpoints. Upstream
// spends 3, 4, 12 and 13 (12 = its Claude envelope); this value stays clear of
// them so neither side can read the other's layout as its own. An older engine
// reads this envelope as Stale, so rolling back needs the Claude-cache backup.
const CLAUDE_CACHE_FORMAT_VERSION: u32 = 100;
const _: () = assert!(
    CLAUDE_CACHE_FORMAT_VERSION != CACHE_FORMAT_VERSION
        && CLAUDE_CACHE_FORMAT_VERSION != 3
        && CLAUDE_CACHE_FORMAT_VERSION != 12
        && CLAUDE_CACHE_FORMAT_VERSION != 13
);
// V2 intentionally starts cold and leaves source-message-cache.bin untouched:
// the monolith did not record a trustworthy parser owner for migration.
const CACHE_SHARD_DIRNAME: &str = "source-message-cache-v2";
const CACHE_LOCK_FILENAME: &str = "source-message-cache.lock";
const CACHE_SHARD_COUNT: usize = 256;
const MAX_CACHE_SHARD_BYTES: u64 = 256 * 1024 * 1024;
const FINGERPRINT_SAMPLE_BYTES: usize = 4096;
const FINGERPRINT_SAMPLE_POINTS: usize = 5;
const HASH_BUFFER_BYTES: usize = 64 * 1024;
// ponytail: clear all at 256 entries; upgrade to LRU only if multi-root churn is measured.
const RETAINED_SHARD_MEMO_MAX_ENTRIES: usize = 256;
const RETAINED_SHARD_LOCK_STRIPES: usize = 64;

#[cfg(test)]
thread_local! {
    static FULL_HASH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
static RETAINED_SHARD_DECODE_CALLS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static CLAUDE_CHECKPOINT_DECODE_CALLS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    static ASSERT_MEMO_UNLOCKED_ON_DECODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn reset_claude_checkpoint_decode_call_count() {
    CLAUDE_CHECKPOINT_DECODE_CALLS.store(0, Ordering::SeqCst);
}

#[cfg(test)]
pub(crate) fn claude_checkpoint_decode_call_count() -> usize {
    CLAUDE_CHECKPOINT_DECODE_CALLS.load(Ordering::SeqCst)
}

#[cfg(test)]
thread_local! {
    /// Namespaces a lazy cache tried to read on this thread, in order.
    static NAMESPACE_READS: std::cell::RefCell<Vec<&'static str>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    /// Shard files a cache read on this thread, as (namespace, index), in order.
    static SHARD_READS: std::cell::RefCell<Vec<(&'static str, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Drains this thread's shard-read log.
#[cfg(test)]
pub(crate) fn take_shard_reads() -> Vec<(&'static str, usize)> {
    SHARD_READS.with(|reads| std::mem::take(&mut *reads.borrow_mut()))
}

/// The shard index `path` lands in under `identity`.
#[cfg(test)]
pub(crate) fn shard_index_for_test(identity: CacheIdentity, path: &Path) -> usize {
    CacheKey::new(identity, path).shard().index
}

/// Drains this thread's lazy namespace-read log.
#[cfg(test)]
pub(crate) fn take_namespace_reads() -> Vec<&'static str> {
    NAMESPACE_READS.with(|reads| std::mem::take(&mut *reads.borrow_mut()))
}

fn cache_dir() -> Option<PathBuf> {
    if crate::paths::is_config_dir_overridden()
        || dirs::config_dir().is_some()
        || cfg!(target_os = "macos") && dirs::home_dir().is_some()
    {
        Some(crate::paths::get_cache_dir())
    } else {
        fallback_cache_dir()
    }
}

#[cfg(test)]
fn cache_shard_dir() -> Option<PathBuf> {
    Some(cache_dir()?.join(CACHE_SHARD_DIRNAME))
}

fn fallback_cache_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .map(|path| path.join("tokscale"))
        .or_else(user_scoped_temp_dir)
}

#[cfg(unix)]
fn user_scoped_temp_dir() -> Option<PathBuf> {
    let uid = unsafe { libc::geteuid() };
    Some(std::env::temp_dir().join(format!("tokscale-uid-{uid}")))
}

#[cfg(not(unix))]
fn user_scoped_temp_dir() -> Option<PathBuf> {
    std::env::var_os("USERNAME")
        .or_else(|| std::env::var_os("USER"))
        .map(|user| {
            let mut path = std::env::temp_dir();
            path.push(format!("tokscale-user-{}", user.to_string_lossy()));
            path
        })
}

fn ensure_cache_dir(dir: &Path) -> std::io::Result<()> {
    if let Ok(metadata) = fs::symlink_metadata(dir) {
        if metadata.file_type().is_symlink() || !metadata.file_type().is_dir() {
            return Err(std::io::Error::other(
                "cache directory is not a real directory",
            ));
        }
    }
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn warn_cache_failure_once(context: &'static str, _path: &Path, _error: &impl std::fmt::Display) {
    // Cache persistence is fail-soft. Report only the bounded category: the
    // configured cache root and native error can contain profile information,
    // and local report callers must never copy either into stderr or tracing.
    tracing::warn!(%context, "source message cache failure");

    // Most non-TUI commands (including `submit`) do not install a tracing
    // subscriber. Surface the bounded category directly once per process so a
    // permanently cold cache can never fail silently again.
    static WARNED_CONTEXTS: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let warned = WARNED_CONTEXTS.get_or_init(|| Mutex::new(HashSet::new()));
    if warned.lock().is_ok_and(|mut warned| warned.insert(context)) {
        eprintln!("tokscale: warning: {context}");
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FileSampleHash {
    pub offset: u64,
    pub len: u64,
    pub hash: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SourceFingerprint {
    pub size: u64,
    pub modified_ns: u64,
    pub sample_hashes: Vec<FileSampleHash>,
    pub content_hash: [u8; 32],
    pub related_files: Vec<RelatedFileFingerprint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RelatedFileFingerprint {
    pub suffix: String,
    pub path: CachedPath,
    pub exists: bool,
    pub size: u64,
    pub modified_ns: u64,
    pub sample_hashes: Vec<FileSampleHash>,
    pub content_hash: [u8; 32],
}

/// Metadata siblings a Grok `updates.jsonl` session depends on.
/// Keep this list aligned with the parser fingerprint and live-tail probes.
pub(crate) const GROK_METADATA_SIBLINGS: [&str; 3] =
    ["signals.json", "summary.json", "events.jsonl"];

/// The files beside a Grok source that its parser also reads. The unified log
/// has none.
pub(crate) fn grok_metadata_siblings(path: &Path) -> &'static [&'static str] {
    match path.file_name().and_then(|name| name.to_str()) {
        Some("unified.jsonl") => &[],
        Some("usage.json") => &["meta.json", "grok-session-model"],
        _ => &GROK_METADATA_SIBLINGS,
    }
}

fn grok_sibling_paths(path: &Path) -> impl Iterator<Item = (String, PathBuf)> + '_ {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    grok_metadata_siblings(path)
        .iter()
        .map(move |name| (name.to_string(), parent.join(name)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FingerprintStatus {
    /// Size and nanosecond mtime still match for the source and every parser
    /// sidecar, and their bounded samples still match. No full-file SHA-256 was
    /// computed, so a warm scan reads at most 20 KiB per watched file.
    Unchanged,
    /// Metadata changed, so a complete fingerprint was rebuilt to distinguish
    /// a real content change from a metadata-only touch.
    Changed(SourceFingerprint),
}

impl SourceFingerprint {
    pub(crate) fn from_path(path: &Path) -> Option<Self> {
        Self::from_path_with_related(path, std::iter::empty())
    }

    #[cfg(test)]
    pub(crate) fn from_path_samples_only(path: &Path) -> Option<Self> {
        Self::from_path_with_related_mode(path, std::iter::empty(), ContentHashMode::SamplesOnly)
    }

    #[cfg(test)]
    pub(crate) fn from_sqlite_path(path: &Path) -> Option<Self> {
        let related_paths = ["-wal"]
            .into_iter()
            .map(|suffix| (suffix.to_string(), append_path_suffix(path, suffix)));
        Self::from_path_with_related_mode(path, related_paths, ContentHashMode::SamplesOnly)
    }

    /// Fingerprint for Copilot Desktop's SQLite database, WAL, and dynamic
    /// `session-state/*/events.jsonl` dependencies. Any unreadable dependency
    /// fails open to a cache miss instead of serving a DB-only stale entry.
    #[cfg(test)]
    pub(crate) fn from_copilot_desktop_path(path: &Path) -> Option<Self> {
        let related_paths = copilot_desktop_related_paths(path)?;
        Self::from_path_with_related_mode(path, related_paths, ContentHashMode::SamplesOnly)
    }

    pub(crate) fn check_copilot_desktop_path_samples_only(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        let related_paths = copilot_desktop_related_paths(path)?;
        Self::check_path_with_related_mode(
            path,
            related_paths,
            cached,
            ContentHashMode::SamplesOnly,
        )
    }

    #[cfg(test)]
    pub(crate) fn from_jcode_path(path: &Path) -> Option<Self> {
        let related_paths = std::iter::once((
            ".journal.jsonl".to_string(),
            crate::sessions::jcode::jcode_journal_path(path),
        ));
        Self::from_path_with_related_mode(path, related_paths, ContentHashMode::SamplesOnly)
    }

    /// Fingerprint for a Roo-family task (`ui_messages.json`) and its sibling
    /// `api_conversation_history.json`. `parse_roo_kilo_file` reads the history
    /// sibling for the model and agent, so a history-only rewrite (the UI file
    /// unchanged) must still invalidate the cache or reports keep stale
    /// model/agent/pricing.
    #[cfg(test)]
    pub(crate) fn from_roo_path(path: &Path) -> Option<Self> {
        let history = crate::sessions::roocode::history_path_for_ui_messages(path);
        let related_paths = std::iter::once(("api_conversation_history.json".to_string(), history));
        Self::from_path_with_related_mode(path, related_paths, ContentHashMode::SamplesOnly)
    }

    /// Fingerprint for a Claude Code JSONL file that may have a sibling `.meta.json`
    /// sidecar. When the sidecar appears or changes (e.g. after a Claude Code upgrade),
    /// the fingerprint changes and the cache invalidates.
    #[cfg(test)]
    pub(crate) fn from_claude_code_path_with_home(
        path: &Path,
        home_dir: Option<&Path>,
    ) -> Option<Self> {
        let (related, _) = claude_code_related_paths(path, home_dir, None);

        Self::from_path_with_related_mode(path, related, ContentHashMode::SamplesOnly)
    }

    /// Fingerprint for a Grok source and every sibling read by its parser for
    /// rollup and session metadata.
    #[cfg(test)]
    pub(crate) fn from_grok_path(path: &Path) -> Option<Self> {
        Self::from_path_with_related_mode(
            path,
            grok_sibling_paths(path),
            ContentHashMode::SamplesOnly,
        )
    }

    /// Fingerprint for a Kiro source file. IDE sessions consume a sibling
    /// `messages.jsonl`, while CLI `*.json` headers consume same-stem `*.jsonl`.
    /// Global-storage and `.chat` snapshots are self-contained.
    #[cfg(test)]
    pub(crate) fn from_kiro_path(path: &Path) -> Option<Self> {
        let Some(messages) = crate::sessions::kiro::kiro_related_messages_path(path) else {
            return Self::from_path_samples_only(path);
        };
        let related_paths = std::iter::once(("messages.jsonl".to_string(), messages));
        Self::from_path_with_related_mode(path, related_paths, ContentHashMode::SamplesOnly)
    }

    #[cfg(test)]
    pub(crate) fn from_droid_path(path: &Path) -> Option<Self> {
        let Some(jsonl) = crate::sessions::droid::droid_jsonl_path(path) else {
            return Self::from_path_samples_only(path);
        };
        let related_paths = std::iter::once(("session.jsonl".to_string(), jsonl));
        Self::from_path_with_related_mode(path, related_paths, ContentHashMode::SamplesOnly)
    }

    #[cfg(test)]
    pub(crate) fn from_kimi_path(path: &Path) -> Option<Self> {
        if crate::sessions::kimi::is_kimi_code_path(path) {
            return Self::from_path_samples_only(path);
        }
        let Some(config) = crate::sessions::kimi::kimi_config_path(path) else {
            return Self::from_path_samples_only(path);
        };
        let related_paths = std::iter::once(("config.json".to_string(), config));
        Self::from_path_with_related_mode(path, related_paths, ContentHashMode::SamplesOnly)
    }

    pub(crate) fn check_path(path: &Path, cached: Option<&Self>) -> Option<FingerprintStatus> {
        Self::check_path_with_related(path, std::iter::empty(), cached)
    }

    /// Check a non-Codex source without rebuilding its write-only whole-file
    /// hash when metadata or samples changed. Codex uses `check_path` because
    /// its incremental resume state compares the full content hash; generic
    /// parsers only need the bounded samples for invalidation.
    pub(crate) fn check_path_samples_only(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        Self::check_path_with_related_mode(
            path,
            std::iter::empty(),
            cached,
            ContentHashMode::SamplesOnly,
        )
    }

    pub(crate) fn check_sqlite_path(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        let related_paths = ["-wal"]
            .into_iter()
            .map(|suffix| (suffix.to_string(), append_path_suffix(path, suffix)));
        // SQLite databases can be tens of GB; skip the whole-file content hash
        // (size + mtime + samples detect changes, and no SQLite source reads
        // content_hash). See ContentHashMode.
        Self::check_path_with_related_mode(
            path,
            related_paths,
            cached,
            ContentHashMode::SamplesOnly,
        )
    }

    pub(crate) fn check_jcode_path_samples_only(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        Self::check_jcode_path_with_mode(path, cached, ContentHashMode::SamplesOnly)
    }

    fn check_jcode_path_with_mode(
        path: &Path,
        cached: Option<&Self>,
        mode: ContentHashMode,
    ) -> Option<FingerprintStatus> {
        let related_paths = std::iter::once((
            ".journal.jsonl".to_string(),
            crate::sessions::jcode::jcode_journal_path(path),
        ));
        Self::check_path_with_related_mode(path, related_paths, cached, mode)
    }

    pub(crate) fn check_roo_path_samples_only(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        Self::check_roo_path_with_mode(path, cached, ContentHashMode::SamplesOnly)
    }

    fn check_roo_path_with_mode(
        path: &Path,
        cached: Option<&Self>,
        mode: ContentHashMode,
    ) -> Option<FingerprintStatus> {
        let history = crate::sessions::roocode::history_path_for_ui_messages(path);
        let related_paths = std::iter::once(("api_conversation_history.json".to_string(), history));
        Self::check_path_with_related_mode(path, related_paths, cached, mode)
    }

    pub(crate) fn check_claude_code_path_with_home_samples_only(
        path: &Path,
        cached: Option<&Self>,
        home_dir: Option<&Path>,
    ) -> Option<FingerprintStatus> {
        Self::check_claude_code_path_with_home_mode(
            path,
            cached,
            home_dir,
            ContentHashMode::SamplesOnly,
        )
    }

    fn check_claude_code_path_with_home_mode(
        path: &Path,
        cached: Option<&Self>,
        home_dir: Option<&Path>,
        mode: ContentHashMode,
    ) -> Option<FingerprintStatus> {
        let primary_matches =
            cached.and_then(|fingerprint| primary_fingerprint_matches(path, fingerprint));
        let (related, parents_assumed_empty) = claude_code_related_paths(
            path,
            home_dir,
            cached.filter(|_| primary_matches == Some(true)),
        );

        let status = Self::check_path_with_related_mode_and_primary(
            path,
            related.clone(),
            cached,
            mode,
            primary_matches,
        );
        if parents_assumed_empty && matches!(status, Some(FingerprintStatus::Changed(_))) {
            // The empty parent list was only reused, never proved: something
            // changed, so look for the parent again for the new fingerprint.
            let (probed, _) = claude_code_related_paths(path, home_dir, None);
            if probed != related {
                return Self::from_path_with_related_mode(path, probed, mode)
                    .map(FingerprintStatus::Changed);
            }
        }
        status
    }

    /// As the other samples-only checks, except that a session this process
    /// has already verified is not read again while its files' [`FileStamp`]s
    /// are unchanged.
    pub(crate) fn check_grok_path_samples_only(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        Self::check_grok_path_at(path, cached, std::time::SystemTime::now())
    }

    fn check_grok_path_at(
        path: &Path,
        cached: Option<&Self>,
        now: std::time::SystemTime,
    ) -> Option<FingerprintStatus> {
        static VERIFIED: LazyLock<Mutex<HashMap<PathBuf, VerifiedSource>>> =
            LazyLock::new(Mutex::default);
        let check = || Self::check_grok_path_with_mode(path, cached, ContentHashMode::SamplesOnly);
        let Some(cached) = cached else {
            return check();
        };
        // Stamped before any read, so a write during the read moves them.
        let Some(stamps) = grok_file_stamps(path) else {
            return check();
        };
        if VERIFIED.lock().is_ok_and(|verified| {
            verified
                .get(path)
                .is_some_and(|known| known.stamps == stamps && known.fingerprint == *cached)
        }) {
            return Some(FingerprintStatus::Unchanged);
        }
        let status = check();
        if status == Some(FingerprintStatus::Unchanged) && stamps_are_reliable(path, &stamps, now) {
            if let Ok(mut verified) = VERIFIED.lock() {
                verified.insert(
                    path.to_path_buf(),
                    VerifiedSource {
                        stamps,
                        fingerprint: cached.clone(),
                    },
                );
            }
        }
        status
    }

    fn check_grok_path_with_mode(
        path: &Path,
        cached: Option<&Self>,
        mode: ContentHashMode,
    ) -> Option<FingerprintStatus> {
        Self::check_path_with_related_mode(path, grok_sibling_paths(path), cached, mode)
    }

    pub(crate) fn check_kiro_path_samples_only(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        Self::check_kiro_path_with_mode(path, cached, ContentHashMode::SamplesOnly)
    }

    fn check_kiro_path_with_mode(
        path: &Path,
        cached: Option<&Self>,
        mode: ContentHashMode,
    ) -> Option<FingerprintStatus> {
        let Some(messages) = crate::sessions::kiro::kiro_related_messages_path(path) else {
            return Self::check_path_with_related_mode(path, std::iter::empty(), cached, mode);
        };
        let related_paths = std::iter::once(("messages.jsonl".to_string(), messages));
        Self::check_path_with_related_mode(path, related_paths, cached, mode)
    }

    pub(crate) fn check_droid_path_samples_only(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        Self::check_droid_path_with_mode(path, cached, ContentHashMode::SamplesOnly)
    }

    fn check_droid_path_with_mode(
        path: &Path,
        cached: Option<&Self>,
        mode: ContentHashMode,
    ) -> Option<FingerprintStatus> {
        let Some(jsonl) = crate::sessions::droid::droid_jsonl_path(path) else {
            return Self::check_path_with_related_mode(path, std::iter::empty(), cached, mode);
        };
        let related_paths = std::iter::once(("session.jsonl".to_string(), jsonl));
        Self::check_path_with_related_mode(path, related_paths, cached, mode)
    }

    pub(crate) fn check_kimi_path_samples_only(
        path: &Path,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus> {
        Self::check_kimi_path_with_mode(path, cached, ContentHashMode::SamplesOnly)
    }

    fn check_kimi_path_with_mode(
        path: &Path,
        cached: Option<&Self>,
        mode: ContentHashMode,
    ) -> Option<FingerprintStatus> {
        if crate::sessions::kimi::is_kimi_code_path(path) {
            return Self::check_path_with_related_mode(path, std::iter::empty(), cached, mode);
        }
        let Some(config) = crate::sessions::kimi::kimi_config_path(path) else {
            return Self::check_path_with_related_mode(path, std::iter::empty(), cached, mode);
        };
        let related_paths = std::iter::once(("config.json".to_string(), config));
        Self::check_path_with_related_mode(path, related_paths, cached, mode)
    }

    fn check_path_with_related<I>(
        path: &Path,
        related_paths: I,
        cached: Option<&Self>,
    ) -> Option<FingerprintStatus>
    where
        I: IntoIterator<Item = (String, PathBuf)>,
    {
        Self::check_path_with_related_mode(path, related_paths, cached, ContentHashMode::Full)
    }

    fn check_path_with_related_mode<I>(
        path: &Path,
        related_paths: I,
        cached: Option<&Self>,
        mode: ContentHashMode,
    ) -> Option<FingerprintStatus>
    where
        I: IntoIterator<Item = (String, PathBuf)>,
    {
        Self::check_path_with_related_mode_and_primary(path, related_paths, cached, mode, None)
    }

    fn check_path_with_related_mode_and_primary<I>(
        path: &Path,
        related_paths: I,
        cached: Option<&Self>,
        mode: ContentHashMode,
        primary_matches: Option<bool>,
    ) -> Option<FingerprintStatus>
    where
        I: IntoIterator<Item = (String, PathBuf)>,
    {
        let related_paths: Vec<(String, PathBuf)> = related_paths.into_iter().collect();
        let cache_hit = cached.is_some_and(|fingerprint| {
            primary_matches
                .unwrap_or_else(|| primary_fingerprint_matches(path, fingerprint).unwrap_or(false))
                && related_fingerprint_metadata_matches(&related_paths, fingerprint)
                    .unwrap_or(false)
        });
        if cache_hit {
            return Some(FingerprintStatus::Unchanged);
        }

        Self::from_path_with_related_mode(path, related_paths, mode).map(FingerprintStatus::Changed)
    }

    fn from_path_with_related<I>(path: &Path, related_paths: I) -> Option<Self>
    where
        I: IntoIterator<Item = (String, PathBuf)>,
    {
        Self::from_path_with_related_mode(path, related_paths, ContentHashMode::Full)
    }

    fn from_path_with_related_mode<I>(
        path: &Path,
        related_paths: I,
        mode: ContentHashMode,
    ) -> Option<Self>
    where
        I: IntoIterator<Item = (String, PathBuf)>,
    {
        let (size, modified_ns, sample_hashes, content_hash) = file_fingerprint_parts(path, mode)?;
        let mut related_files: Vec<RelatedFileFingerprint> = related_paths
            .into_iter()
            .map(|(suffix, related_path)| {
                RelatedFileFingerprint::from_path(suffix, &related_path, mode)
            })
            .collect::<Option<_>>()?;
        related_files.sort_by(|left, right| left.suffix.cmp(&right.suffix));

        Some(Self {
            size,
            modified_ns,
            sample_hashes,
            content_hash,
            related_files,
        })
    }
}

#[cfg(windows)]
#[path = "file_stamp_windows.rs"]
mod windows_stamp;

/// NTFS has 128-bit file identifiers to give; `held_file` has another format
/// number for them.
#[cfg(windows)]
type FileId = [u64; 2];
#[cfg(not(windows))]
type FileId = u64;

/// Identity and change times of one file. A write moves the change time, and a
/// rename over the path changes the identifier.
///
/// On macOS no API can set the change time back, and a store through a memory
/// map moves it once the page is written back. On NTFS neither holds: a program
/// can set it back, and a store through a map does not move it at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(any(target_os = "macos", windows)), allow(dead_code))] // no stamps
pub(crate) struct FileStamp {
    /// The device number; on Windows the volume serial number.
    dev: u64,
    ino: FileId,
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl FileStamp {
    pub(crate) fn device(&self) -> u64 {
        self.dev
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    /// Not on Windows: a volume keeps its serial number across restarts and
    /// drive letters, so another one is another volume.
    pub(crate) fn move_device(&mut self, from: u64, to: u64) {
        if !cfg!(windows) && self.dev == from {
            self.dev = to;
        }
    }
}

/// The versions that decide whether cached Claude and Codex messages are what
/// this build would parse.
pub(crate) fn cache_generation() -> Vec<u32> {
    vec![
        CACHE_FORMAT_VERSION,
        CLAUDE_CACHE_FORMAT_VERSION,
        parser_version(ClientId::Claude),
        parser_version(ClientId::Codex),
    ]
}

struct VerifiedSource {
    stamps: Vec<Option<FileStamp>>,
    fingerprint: SourceFingerprint,
}

/// A change time younger than this is not remembered: a second write within
/// the file system's timestamp granularity would leave it as it is.
const STAMP_SETTLE_SECS: i64 = 2;

/// The files a Grok fingerprint reads, `None` per absent sibling. `None`
/// overall (always, outside macOS and Windows) means nothing can be remembered.
fn grok_file_stamps(path: &Path) -> Option<Vec<Option<FileStamp>>> {
    grok_fingerprint_files(path)
        .iter()
        .map(|file| file_stamp(file))
        .collect()
}

fn grok_fingerprint_files(path: &Path) -> Vec<PathBuf> {
    std::iter::once(path.to_path_buf())
        .chain(grok_sibling_paths(path).map(|(_, sibling)| sibling))
        .collect()
}

/// `Some(None)` for a file that does not exist.
#[cfg(target_os = "macos")]
pub(crate) fn file_stamp(path: &Path) -> Option<Option<FileStamp>> {
    use std::os::unix::fs::MetadataExt;
    match fs::metadata(path) {
        Ok(meta) => Some(Some(FileStamp {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.size(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
        })),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Some(None),
        Err(_) => None,
    }
}

#[cfg(windows)]
pub(crate) use windows_stamp::file_stamp;

#[cfg(not(any(target_os = "macos", windows)))]
pub(crate) fn file_stamp(_path: &Path) -> Option<Option<FileStamp>> {
    None
}

/// The folder a scan reads its cache from: `context`'s, or the process's own.
pub(crate) fn resolved_cache_root(
    context: Option<&crate::ResolvedLocalSourceContext>,
) -> Option<PathBuf> {
    match context {
        Some(context) => context.source_cache_dir().map(Path::to_path_buf),
        None => cache_dir(),
    }
}

/// The stamps of one namespace's shard files. Each save replaces a shard's
/// file, so an unchanged stamp means that no process has written to it.
#[derive(Clone)]
pub(crate) struct ShardStamps {
    identity: CacheIdentity,
    by_index: SavedShardStamps,
}

/// The stamps alone, as `held_file` saves them. `None` is one not to trust.
pub(crate) type SavedShardStamps = Vec<Option<Option<FileStamp>>>;

impl ShardStamps {
    /// Take them before reading the shards: a write in between then counts as
    /// a change.
    pub(crate) fn read(cache_root: Option<&Path>, identity: CacheIdentity) -> Self {
        // Elsewhere a stamp may be an old answer of the file system's own cache.
        let folder = cache_root
            .map(|root| root.join(CACHE_SHARD_DIRNAME).join(identity.namespace))
            .filter(|folder| on_trusted_volume(folder, None));
        let by_index = (0..CACHE_SHARD_COUNT)
            .map(|index| file_stamp(&folder.as_ref()?.join(shard_filename(index))))
            .collect();
        Self { identity, by_index }
    }

    /// The shard `path` is cached in, and its stamp if there is one to trust.
    pub(crate) fn of(&self, path: &Path) -> Option<(usize, Option<FileStamp>)> {
        let index = self.index_of(path);
        Some((index, self.by_index[index]?))
    }

    pub(crate) fn is_current(&self, (index, stamp): (usize, Option<FileStamp>)) -> bool {
        self.by_index.get(index) == Some(&Some(stamp))
    }

    /// The shards that some process may have written to since `earlier`.
    pub(crate) fn changed_since(&self, earlier: &SavedShardStamps) -> HashSet<CacheShardKey> {
        (0..CACHE_SHARD_COUNT)
            .filter(|&index| {
                let now = self.by_index[index];
                now.is_none() || earlier.get(index) != Some(&now)
            })
            .map(|index| CacheShardKey {
                namespace: self.identity.namespace.to_string(),
                index,
            })
            .collect()
    }

    /// The stamps, except those of `unsaved` shards: these count as changed
    /// from then on.
    pub(crate) fn to_saved(&self, unsaved: &HashSet<usize>) -> SavedShardStamps {
        let mut stamps = self.by_index.clone();
        for &index in unsaved {
            stamps[index] = None;
        }
        stamps
    }

    pub(crate) fn index_of(&self, path: &Path) -> usize {
        CacheKey::new(self.identity, path).shard().index
    }
}

/// The shards `sources` are cached in.
pub(crate) fn shards_of(sources: &[(CacheIdentity, &Path)]) -> HashSet<CacheShardKey> {
    sources
        .iter()
        .map(|(identity, path)| CacheKey::new(*identity, path).shard())
        .collect()
}

/// Whether unchanged stamps will keep meaning unchanged content: every change
/// time is settled, and every file is on a volume whose file system keeps a
/// real change time (see [`on_trusted_volume`]).
fn stamps_are_reliable(
    path: &Path,
    stamps: &[Option<FileStamp>],
    now: std::time::SystemTime,
) -> bool {
    stamps_settled(&grok_fingerprint_files(path), stamps, now)
}

pub(crate) fn stamps_settled(
    files: &[PathBuf],
    stamps: &[Option<FileStamp>],
    now: std::time::SystemTime,
) -> bool {
    let Ok(now) = now.duration_since(UNIX_EPOCH) else {
        return false;
    };
    let settled_before = now.as_secs() as i64 - STAMP_SETTLE_SECS;
    files.iter().zip(stamps).all(|(file, stamp)| {
        stamp.is_none_or(|stamp| {
            stamp.changed.0 < settled_before && on_trusted_volume(file, Some(&stamp))
        })
    })
}

/// Paths with a component of this name count as on a volume that does not
/// qualify. A name, not a folder: a scan may spell a temporary folder through
/// its links.
#[cfg(test)]
pub(crate) static TEST_UNTRUSTED: Mutex<Option<&str>> = Mutex::new(None);

/// A local APFS volume on macOS, a local NTFS one on Windows. FAT and network
/// file systems need not keep a change time. `stamp` is that of `path`, if it
/// has been taken.
fn on_trusted_volume(path: &Path, stamp: Option<&FileStamp>) -> bool {
    #[cfg(test)]
    if let Some(name) = *TEST_UNTRUSTED.lock().unwrap_or_else(|p| p.into_inner()) {
        if path.iter().any(|component| component == name) {
            return false;
        }
    }
    #[cfg(windows)]
    return windows_stamp::on_local_ntfs(path, stamp.map(FileStamp::device));
    #[cfg(not(windows))]
    {
        let _ = stamp;
        on_local_apfs(path)
    }
}

#[cfg(target_os = "macos")]
fn on_local_apfs(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut stats = std::mem::MaybeUninit::<libc::statfs>::zeroed();
    // SAFETY: `path` is NUL-terminated and `stats` is a writable `statfs`.
    if unsafe { libc::statfs(path.as_ptr(), stats.as_mut_ptr()) } != 0 {
        return false;
    }
    // SAFETY: a successful `statfs` initialised it, and `f_fstypename` is
    // NUL-terminated.
    let stats = unsafe { stats.assume_init() };
    let name = unsafe { std::ffi::CStr::from_ptr(stats.f_fstypename.as_ptr()) };
    stats.f_flags & libc::MNT_LOCAL as u32 != 0 && name.to_bytes() == b"apfs"
}

#[cfg(not(any(target_os = "macos", windows)))]
fn on_local_apfs(_path: &Path) -> bool {
    false
}

fn copilot_desktop_related_paths(path: &Path) -> Option<Vec<(String, PathBuf)>> {
    let root = path.parent().unwrap_or_else(|| Path::new("."));
    File::open(path).ok()?;
    let events = crate::sessions::copilot_desktop::session_state_event_paths(path).ok()?;
    let mut related_paths = Vec::new();

    let wal_path = append_path_suffix(path, "-wal");
    match fs::metadata(&wal_path) {
        Ok(metadata) if metadata.is_file() => {
            // SQLite has to open an empty one as well.
            File::open(&wal_path).ok()?;
            if metadata.len() > 0 {
                related_paths.push(("-wal".to_string(), wal_path));
            }
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return None,
    }

    for event in events {
        File::open(&event).ok()?;
        let label = event
            .strip_prefix(root)
            .unwrap_or(&event)
            .to_string_lossy()
            .into_owned();
        related_paths.push((label, event));
    }
    Some(related_paths)
}

impl RelatedFileFingerprint {
    fn from_path(suffix: String, path: &Path, mode: ContentHashMode) -> Option<Self> {
        let cached_path = CachedPath::from_path(path);
        let absent = |suffix, path| Self {
            suffix,
            path,
            exists: false,
            size: 0,
            modified_ns: 0,
            sample_hashes: Vec::new(),
            content_hash: [0; 32],
        };
        match path.metadata() {
            Ok(metadata) if is_empty_wal(&suffix, metadata.len()) => {
                Some(absent(suffix, cached_path))
            }
            Ok(_) => {
                let (size, modified_ns, sample_hashes, content_hash) =
                    file_fingerprint_parts(path, mode)?;
                Some(Self {
                    suffix,
                    path: cached_path,
                    exists: true,
                    size,
                    modified_ns,
                    sample_hashes,
                    content_hash,
                })
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Some(absent(suffix, cached_path))
            }
            Err(_) => None,
        }
    }
}

/// Related files of a Claude Code transcript, and whether the parent list was
/// assumed empty rather than looked up. `warm` is the cached fingerprint when
/// the transcript itself is unchanged, so its probed parent paths can be
/// reused instead of re-reading the file head.
///
/// The parent session only names a subagent when tier 1 (the `.meta.json`
/// `agentType`) cannot, so a resolving tier 1 leaves it out and a parent append
/// stops invalidating every subagent of that session. `.meta.json` stays
/// related: rewriting it re-evaluates this rule, and tier 1 is evaluated on
/// every check.
///
/// A cached fingerprint with no parent entry may have dropped them while tier 1
/// resolved, so the parent must be probed again when anything changes. Probing
/// reads up to `PARENT_PROBE_MAX_BYTES`, so a warm check does not do it up
/// front: it assumes the empty list (second return value `true`) and the caller
/// probes only if that fingerprint turns out `Changed`. The probe's answer
/// depends only on the transcript, so with the transcript and every related
/// file unchanged a correctly cached empty list stays correct; the gaps below
/// are the cases where the cached list was wrong to begin with.
///
/// Known gaps. A meta rewritten to a non-resolving one, or deleted, between the
/// tier-1 read and the snapshot of it taken for the fingerprint can leave a
/// parent-less entry whose recorded meta matches the file, so no later check
/// repairs it; it lasts until the meta or the transcript changes. An unreadable
/// meta gives no fingerprint, so every scan does a full parse; an entry cached
/// before the meta became unreadable is neither replaced nor removed, and the
/// parent is not probed for it while the transcript is unchanged (once the
/// transcript changes, the probe runs up front and its result is discarded).
fn claude_code_related_paths(
    path: &Path,
    home_dir: Option<&Path>,
    warm: Option<&SourceFingerprint>,
) -> (Vec<(String, PathBuf)>, bool) {
    let mut related = Vec::new();

    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        let meta_filename = format!("{}.meta.json", stem);
        related.push((".meta.json".to_string(), path.with_file_name(meta_filename)));
    }

    if let Some(variant_path) = crate::cc_mirror::variant_file_for_session_path(path, home_dir) {
        related.push(("cc-mirror/variant.json".to_string(), variant_path));
    }

    if crate::sessions::claudecode::subagent_name_from_meta_sidecar(path).is_some() {
        return (related, false);
    }

    let cached_parents = warm.map(cached_claude_parent_paths).unwrap_or_default();
    let assumed_empty = warm.is_some() && cached_parents.is_empty();
    let parents = match warm {
        Some(_) => cached_parents,
        None => probe_claude_parent_paths(path),
    };
    related.extend(parents);
    (related, assumed_empty)
}

fn probe_claude_parent_paths(path: &Path) -> Vec<(String, PathBuf)> {
    crate::sessions::claudecode::parent_session_paths_for_cache(path)
        .into_iter()
        .enumerate()
        .map(|(index, parent_path)| (format!("parent-session-{index}.jsonl"), parent_path))
        .collect()
}

fn cached_claude_parent_paths(cached: &SourceFingerprint) -> Vec<(String, PathBuf)> {
    cached
        .related_files
        .iter()
        .filter(|related| related.suffix.starts_with("parent-session-"))
        .map(|related| (related.suffix.clone(), related.path.to_path_buf()))
        .collect()
}

fn primary_fingerprint_matches(path: &Path, cached: &SourceFingerprint) -> Option<bool> {
    let (size, modified_ns) = metadata_signature(path).ok()?;
    if size != cached.size || modified_ns != cached.modified_ns {
        return Some(false);
    }
    Some(compute_sample_hashes(path, size)? == cached.sample_hashes)
}

fn metadata_signature(path: &Path) -> std::io::Result<(u64, u64)> {
    let metadata = path.metadata()?;
    let modified_ns = metadata
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map_err(std::io::Error::other)?
        .as_nanos() as u64;
    Ok((metadata.len(), modified_ns))
}

/// Whether a file, named by its path or its suffix, holds nothing and so counts
/// as absent: an empty `-wal`.
/// SQLite deletes the `-wal` when the last connection that may write closes,
/// and makes a new, empty one, with a new time, when a database is opened to
/// read. With its time compared, every database another program had only opened
/// and closed was parsed again: 3,960 of them for 7 with new content.
pub(crate) fn is_empty_wal(name: impl AsRef<std::ffi::OsStr>, size: u64) -> bool {
    size == 0 && name.as_ref().as_encoded_bytes().ends_with(b"-wal")
}

fn related_fingerprint_metadata_matches(
    related_paths: &[(String, PathBuf)],
    cached: &SourceFingerprint,
) -> Option<bool> {
    if cached.related_files.len() != related_paths.len() {
        return Some(false);
    }

    for (suffix, related_path) in related_paths {
        let Some(related) = cached
            .related_files
            .iter()
            .find(|related| related.suffix == *suffix)
        else {
            return Some(false);
        };
        if related.path != CachedPath::from_path(related_path) {
            return Some(false);
        }
        // An entry written before empty files counted as absent can have one.
        let recorded = related.exists && !is_empty_wal(suffix, related.size);
        match metadata_signature(related_path) {
            Ok((size, _)) if is_empty_wal(suffix, size) => {
                if recorded {
                    return Some(false);
                }
            }
            Ok((size, modified_ns)) => {
                if !related.exists || related.size != size || related.modified_ns != modified_ns {
                    return Some(false);
                }
                if compute_sample_hashes(related_path, size)? != related.sample_hashes {
                    return Some(false);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if recorded {
                    return Some(false);
                }
            }
            Err(_) => return None,
        }
    }

    Some(true)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CodexIncrementalCache {
    pub state: CodexParseState,
    pub consumed_offset: u64,
    pub ends_with_newline: bool,
    pub prefix_hash: [u8; 32],
}

#[cfg(unix)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct CachedPath(Vec<u8>);

#[cfg(unix)]
impl CachedPath {
    /// Stores the raw OS string with no normalisation, so two `Path`s that
    /// name the same file but differ byte for byte are different cache keys.
    /// On Windows that includes mixed separators: a `join("a/b")` literal and
    /// the all-backslash path a directory walk produces will not match.
    pub(crate) fn from_path(path: &Path) -> Self {
        use std::os::unix::ffi::OsStrExt;

        Self(path.as_os_str().as_bytes().to_vec())
    }

    pub(crate) fn to_path_buf(&self) -> PathBuf {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        PathBuf::from(OsString::from_vec(self.0.clone()))
    }

    fn update_digest(&self, hasher: &mut Sha256) {
        hasher.update(&self.0);
    }
}

#[cfg(windows)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct CachedPath(Vec<u16>);

#[cfg(windows)]
impl CachedPath {
    pub(crate) fn from_path(path: &Path) -> Self {
        use std::os::windows::ffi::OsStrExt;

        Self(path.as_os_str().encode_wide().collect())
    }

    pub(crate) fn to_path_buf(&self) -> PathBuf {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;

        PathBuf::from(OsString::from_wide(&self.0))
    }

    fn update_digest(&self, hasher: &mut Sha256) {
        for code_unit in &self.0 {
            hasher.update(code_unit.to_le_bytes());
        }
    }
}

#[cfg(not(any(unix, windows)))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct CachedPath(String);

#[cfg(not(any(unix, windows)))]
impl CachedPath {
    pub(crate) fn from_path(path: &Path) -> Self {
        Self(path.to_string_lossy().into_owned())
    }

    pub(crate) fn to_path_buf(&self) -> PathBuf {
        PathBuf::from(&self.0)
    }

    fn update_digest(&self, hasher: &mut Sha256) {
        hasher.update(self.0.as_bytes());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CacheIdentity {
    namespace: &'static str,
    parser_version: u32,
}

impl CacheIdentity {
    pub(crate) fn namespace(self) -> &'static str {
        self.namespace
    }

    pub(crate) fn for_client(client: ClientId) -> Self {
        Self {
            namespace: client.as_str(),
            parser_version: parser_version(client),
        }
    }

    pub(crate) const fn synthetic() -> Self {
        Self {
            namespace: "synthetic",
            parser_version: 1,
        }
    }

    fn current_for_namespace(namespace: &str) -> Option<Self> {
        if namespace == "synthetic" {
            return Some(Self::synthetic());
        }
        ClientId::from_str(namespace).map(Self::for_client)
    }

    fn all() -> impl Iterator<Item = Self> {
        ClientId::iter()
            .map(Self::for_client)
            .chain(std::iter::once(Self::synthetic()))
    }
}

fn parser_version(client: ClientId) -> u32 {
    match client {
        // These clients accumulated parser-only invalidations under the old
        // global schema. Their independent counters start from those histories
        // so future changes have an obvious local version to increment.
        // 5: Codex's `reasoning_output_tokens` is a subset of `output_tokens`
        // and is now split out of the `output` bucket instead of being carried
        // in both (see `CodexTotals::into_tokens`). Without this bump, an
        // unchanged transcript that already has a format-4 shard would keep
        // returning the pre-split `UnifiedMessage`, so historical rows would
        // stay double-priced. Codex has no retention path, so the bump only
        // makes the cache cold — everything is recoverable by re-parsing.
        // 6: Codex turn detection now also recognizes the `item_completed`
        // `UserMessage` payload that Codex 0.145+ emits in place of a
        // `user_message` event, so `is_turn_start` is set on transcripts that
        // previously produced none. Skipping this bump would confine the
        // correction to transcripts nobody has parsed yet: `get` treats a
        // matching version as a hit, and a rollout whose fingerprint has not
        // changed is never re-parsed, so every existing user would keep seeing
        // zero turns. Cold-rebuild only, for the same reason as 5.
        ClientId::Codex => 6,
        ClientId::Jcode => 4,
        // 5: Copilot Desktop's `events.jsonl` metadata reader now reads past a
        // non-UTF-8 line (`lossy_lines`) instead of stopping, and the desktop
        // DB entry can be served for an unchanged fingerprint, so only the
        // bump lets truncated metadata re-read.
        // 6: Copilot CLI `session-state` event files are a new source cached
        // under this namespace. The bump rebuilds shards written before it
        // existed cold, so the three Copilot sources are selected from one
        // consistent generation.
        ClientId::Copilot => 6,
        // 4: session files are now read past a non-UTF-8 line instead of
        // stopping at the first one (upstream `cfe1304a`, #1031). A Grok
        // session file that is never appended to again keeps its fingerprint,
        // so only this bump discards the truncated parse.
        // 5: `costUsdTicks` is 1e-10 USD, not 1e-9, so stored reported costs
        // were ten times too high, and `reasoningTokens`, a subset of
        // `outputTokens`, was counted twice. Grok retains no history, so the
        // bump is a cold re-parse.
        ClientId::Grok => 5,
        // 3: `.jsonl.zst` archives (and the `.jsonl.deleted.<ts>.zst` /
        // `.jsonl.reset.<ts>.zst` forms the scanner already matched) were read
        // as plain text and cached as empty; they now decode (upstream #1285).
        // Those archives never change on disk, so without the bump the empty
        // entries would be served forever. The same bump covers dropping
        // compaction checkpoint snapshots from discovery (upstream #1293).
        ClientId::OpenClaw => 3,
        // 2: the shared Roo/Kilo/Cline task-log parser now takes each entry's
        // `modelInfo` model (and provider when `apiProtocol` is silent), so
        // Cline 4.x tasks stop resolving to `unknown/unknown` (upstream
        // #1340). All three clients share `parse_roo_kilo_file`, so all three
        // re-parse.
        // 3: a positive `cost` is provider-reported instead of re-priced,
        // Roo/Kilo Code `tokensIn` has the cache buckets it already contains
        // subtracted out (Cline's stay disjoint), and a bare `apiProtocol` no
        // longer outranks the provider named by the model id (upstream #1406).
        // A finished task's files never change, so its fingerprint keeps
        // matching and only this bump discards a v2 entry's double-counted
        // input and mislabeled provider. These namespaces retain no history
        // beyond the files, so the stale entry is simply re-parsed.
        ClientId::RooCode | ClientId::KiloCode | ClientId::Cline => 3,
        // 3: `Input (w/ Cache Write)` is read as the cache-write bucket instead
        // of being reduced by `Input (w/o Cache Write)`, and any numeric
        // exported Cost (including an explicit `$0.00`) is provider-reported
        // (upstream #1154). Cached rows hold the old tokens and cost source.
        // No bump for usage-events JSON (#1247): the CSV parse is unchanged, and
        // the source cache is keyed per path, so a new `usage[.account].json`
        // has no entry to be stale.
        // 4: events whose model starts with `grok-bot` are tagged client
        // `grok-bot` instead of `cursor`; cached parses hold the old tag.
        ClientId::Cursor => 4,
        // 2: Pi messages now carry a cross-session dedup key (upstream #1323),
        // and a cached v1 entry has none, so fork copies would keep counting
        // once per session file until re-parsed.
        // 3: the `pi` lane no longer scans `~/.omp/agent/sessions` (that root
        // is the `omp` client's now). Pi's parse is unchanged; the bump makes
        // existing Pi shards stale so entries cached for OMP files stop being
        // loaded on every scan and are dropped when the shards are rewritten.
        // Costs one cold re-parse of `~/.pi`.
        // Pi shares `parse_pi_format_file` with Kimchi, Senpi and Omp; a parse
        // change bumps all of them together.
        ClientId::Pi => 3,
        // 2: These parser output shapes now preserve source cost provenance;
        // Mux additionally splits mixed known/unknown token buckets.
        ClientId::Amp | ClientId::MiMoCode | ClientId::Mux => 2,
        // 2: Claude gained retention of history-only turns dropped by a
        // Claude Code transcript rewrite (see RET-CLAUDE-001 in
        // UPSTREAM.md). This records the parse-semantics change, not a
        // storage-layout change — the new `CachedSourceEntry::retained_keys`
        // field that retention needed is a shared bincode layout change
        // covered by `CACHE_FORMAT_VERSION` instead, since every namespace's
        // serialized entries gained the field, not just Claude's.
        //
        // 3: tool_result input tokens are no longer char-estimated. A bump
        // here used to discard retained-only turns; an entry behind the
        // current version is now kept and read through `retainable_history`.
        // A `CACHE_FORMAT_VERSION` bump alongside one still discards them.
        //
        // 4: the cache write is split into its 1h and 5m portions, read from
        // `usage.cache_creation.ephemeral_1h_input_tokens`. Without this bump
        // the fix reaches nobody who already has a cache: `get` returns an
        // entry whose own `parser_version` matches as a hit, so a transcript
        // whose fingerprint has not changed is never re-parsed, and its
        // `cache_write_1h` stays zero and its cost stays at the old value.
        // Cold-cache verification passes either way, which is exactly why
        // the acceptance for this change is a warm-cache measurement.
        // 5: the 1h split is clamped after duplicate assembly (a split that
        // arrived before its total is kept), a bare prompt snapshot no longer
        // maxes `input` against a real cache split, and advisor
        // `usage.iterations` become their own rows. A v4 shard keeps its
        // retained-only turns across this bump (non-lossy upgrade); the
        // converse does not hold: a pv-4 engine reads a pv-5 shard as Stale.
        ClientId::Claude => 5,
        // 2: Droid's cumulative session tokenUsage is now anchored on the
        // settings file's mtime (floored at providerLockTimestamp, via
        // parse_lock_timestamp/resolve_usage_timestamp) instead of the lock
        // timestamp alone, and — when the sibling transcript has assistant
        // replies — apportioned across them by context/output weight
        // (apportion) instead of emitted as one record per session. A
        // finished session's settings.json is never rewritten again, so its
        // fingerprint stays valid forever and only this bump discards a v1
        // entry's single lock-anchored record. Vendor-local numbering: never
        // copy upstream's parser_version 7 (see UPSTREAM.md).
        // 3: each apportioned record carries its own turn's reply count
        // (`turn.replies`) instead of the session's whole count riding
        // on the first record, so a multi-day session's message count follows
        // the dates of its replies (upstream #1579). A finished session's
        // settings.json and transcript never change, so its fingerprint keeps
        // matching and only this bump discards a v2 entry's first-record
        // counts. Droid retains no history (see `retained_history_key_filter`),
        // so the stale entry is simply re-parsed.
        ClientId::Droid => 3,
        // 2: OpenCode 2.x renamed the session metadata table `session` ->
        // `session_v2`, so the v2 `session_message` parse now falls back to
        // the renamed join table. An unchanged database fingerprint whose
        // version-1 entry cached the dropped-empty result would otherwise
        // keep reporting zero OpenCode usage; the bump makes the namespace
        // cold so every source re-parses with the corrected query.
        ClientId::OpenCode => 2,
        // 1: ZCode's v2 SQLite parser (upstream `parse_zcode_sqlite`). An
        // explicit arm so the next ZCode parser change has a local counter
        // to increment instead of sharing the default.
        ClientId::Zcode => 1,
        // 1: Augment's session-snapshot parser (upstream `parse_augment_file`).
        ClientId::Augment => 1,
        // 1: Muse Code's session parser (upstream `parse_muse_file` at
        // `fe72e1f9`, which already carries #1355's provider metadata;
        // upstream's own counter is 3 — vendor-local numbering).
        ClientId::Muse => 1,
        // 1: Reasonix's stats parser (upstream `parse_reasonix_file`, which
        // upstream versions 4 after its #1095 reader change; vendor-local
        // numbering starts here because no older Reasonix entry exists).
        ClientId::Reasonix => 1,
        // 2: CLI sessions carrying Kiro credits now hold a provider-reported
        // cost, and IDE turns take their request count from `requestIds`
        // (upstream #1342, credits and message_count only; token counts
        // unchanged). A finished session's files never change again, so
        // without the bump its v1 entry would keep cost 0 and message_count 1
        // forever. The SQLite source gets the same changes but is parsed on
        // every scan, never cached. Vendor-local numbering.
        ClientId::Kiro => 2,
        // 1: Hindsight's usage-ledger parser (upstream `parse_hindsight_file`
        // plus the vendor-local `split_cached_input`).
        ClientId::Hindsight => 1,
        // 2: Qwen Code's `promptTokenCount` already contains the cached
        // prefix and, on OpenAI-compatible providers, `candidatesTokenCount`
        // already contains `thoughtsTokenCount`. The parser now splits both
        // subsets out (upstream #1527, #1531 together: upstream's v3 is this
        // fork's v2 because the fork shipped neither step, vendor-local
        // numbering). A transcript that is never appended to keeps its
        // fingerprint, so only this bump discards the double-counted v1 parse.
        ClientId::Qwen => 2,
        // 1: Kimchi's Pi-format parser (`parse_pi_format_file`, session-scoped
        // keys). Kimchi shares that parser with Pi: a parse change that bumps
        // `ClientId::Pi` must bump this arm too, or warm Kimchi caches keep
        // the old output.
        ClientId::Kimchi => 1,
        // 1: Senpi's Pi-format parser (`parse_pi_format_file`, cross-session
        // keys). Shared with Pi, Kimchi and Omp: a parse change bumps all four.
        ClientId::Senpi => 1,
        // 1: Oh My Pi's Pi-format parser (`parse_pi_format_file`,
        // cross-session keys). Shared with Pi, Kimchi and Senpi: bump all four
        // together.
        ClientId::Omp => 1,
        // 1: DSH's event-log parser (`parse_dsh_file`, one message per
        // completed step). Vendor-local numbering: no upstream DSH parser
        // exists. DSH is a new client, so no shipped cache holds an older
        // DSH entry to invalidate.
        ClientId::Dsh => 1,
        _ => 1,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CacheKey {
    namespace: String,
    path: CachedPath,
}

impl CacheKey {
    fn new(identity: CacheIdentity, path: &Path) -> Self {
        Self {
            namespace: identity.namespace.to_string(),
            path: CachedPath::from_path(path),
        }
    }

    fn from_entry(entry: &CachedSourceEntry) -> Self {
        Self {
            namespace: entry.parser_namespace.clone(),
            path: entry.path.clone(),
        }
    }

    fn shard(&self) -> CacheShardKey {
        let mut hasher = Sha256::new();
        hasher.update(self.namespace.as_bytes());
        hasher.update([0]);
        self.path.update_digest(&mut hasher);
        let digest = hasher.finalize();
        CacheShardKey {
            namespace: self.namespace.clone(),
            index: usize::from(digest[0]) % CACHE_SHARD_COUNT,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CacheShardKey {
    namespace: String,
    index: usize,
}

/// The payload shape of `CACHE_FORMAT_VERSION` 3, kept so its shards can be
/// read after a bump rather than discarded.
///
/// Only `TokenBreakdown` differs from the current types -- format 4 appends
/// `cache_write_1h` to it -- but bincode is positional, so the whole chain
/// down to the field has to be spelled out to decode the old bytes.
///
/// A namespace with no retention loses nothing by going cold, so this exists
/// for the one that does: for Claude the cache is the only copy of turns a
/// compacting rewrite removed from the file, and a format bump would delete
/// them exactly as a parser_version bump does.
mod format3 {
    use super::{CachedPath, CodexIncrementalCache, SourceFingerprint};
    use crate::sessions::CostSource;
    use serde::Deserialize;
    use std::collections::HashSet;

    #[derive(Deserialize)]
    pub(super) struct TokenBreakdown {
        pub input: i64,
        pub output: i64,
        pub cache_read: i64,
        pub cache_write: i64,
        pub reasoning: i64,
    }

    #[derive(Deserialize)]
    pub(super) struct UnifiedMessage {
        pub client: String,
        pub model_id: String,
        pub provider_id: String,
        pub session_id: String,
        pub workspace_key: Option<String>,
        pub workspace_label: Option<String>,
        pub timestamp: i64,
        pub date: String,
        pub tokens: TokenBreakdown,
        pub cost: f64,
        pub cost_source: CostSource,
        pub duration_ms: Option<i64>,
        pub message_count: i32,
        pub agent: Option<String>,
        pub dedup_key: Option<String>,
        pub dedup_aliases: Vec<String>,
        pub is_turn_start: bool,
    }

    #[derive(Deserialize)]
    pub(super) struct CachedSourceEntry {
        pub parser_namespace: String,
        pub parser_version: u32,
        pub path: CachedPath,
        pub fingerprint: SourceFingerprint,
        pub messages: Vec<UnifiedMessage>,
        pub fallback_timestamp_indices: Vec<usize>,
        pub codex_incremental: Option<CodexIncrementalCache>,
        pub retained_keys: HashSet<String>,
    }
}

impl From<format3::TokenBreakdown> for crate::TokenBreakdown {
    fn from(old: format3::TokenBreakdown) -> Self {
        Self {
            input: old.input,
            output: old.output,
            cache_read: old.cache_read,
            cache_write: old.cache_write,
            reasoning: old.reasoning,
            // Format 3 predates the split; the whole write is 5-minute as far
            // as anything that read those bytes was concerned.
            cache_write_1h: 0,
        }
    }
}

impl From<format3::UnifiedMessage> for UnifiedMessage {
    fn from(old: format3::UnifiedMessage) -> Self {
        Self {
            client: old.client,
            model_id: old.model_id,
            provider_id: old.provider_id,
            session_id: old.session_id,
            workspace_key: old.workspace_key,
            workspace_label: old.workspace_label,
            timestamp: old.timestamp,
            date: old.date,
            tokens: old.tokens.into(),
            cost: old.cost,
            cost_source: old.cost_source,
            duration_ms: old.duration_ms,
            message_count: old.message_count,
            agent: old.agent,
            dedup_key: old.dedup_key,
            dedup_aliases: old.dedup_aliases,
            is_turn_start: old.is_turn_start,
        }
    }
}

impl From<format3::CachedSourceEntry> for CachedSourceEntry {
    fn from(old: format3::CachedSourceEntry) -> Self {
        Self {
            // The entry keeps the version that wrote it. `get` filters on that
            // and so hides it from cache hits -- this build did not produce
            // these messages -- while `retainable_history` does not filter and
            // still reaches the turns only this copy holds.
            parser_namespace: old.parser_namespace,
            parser_version: old.parser_version,
            path: old.path,
            fingerprint: old.fingerprint,
            messages: old.messages.into_iter().map(Into::into).collect(),
            fallback_timestamp_indices: old.fallback_timestamp_indices,
            codex_incremental: old.codex_incremental,
            retained_keys: old.retained_keys,
            claude_checkpoint: None,
        }
    }
}

/// Whether a shard written under `format_version` can be carried forward.
///
/// Only for a namespace that retains history; everything else is cheaper to
/// re-parse than to migrate, and going cold costs it nothing.
fn format_version_is_migratable(namespace: &str, format_version: u32) -> bool {
    format_version == 3 && retained_history_key_filter(namespace).is_some()
}

/// Claude checkpoint held either as raw versioned wire bytes (when loaded from
/// a shard) or as an already-decoded struct (when produced by a fresh parse).
///
/// Keeping shard checkpoints raw avoids deserializing and SHA-256-verifying
/// thousands of checkpoints on warm cache hits, shard rewrites, or
/// `retained_state_change_token` probes; only a changed transcript attempting
/// to resume decodes it.
#[derive(Debug, Clone)]
pub(crate) enum StoredClaudeCheckpoint {
    Raw(Vec<u8>),
    Decoded(Box<crate::sessions::claudecode::ClaudeCheckpoint>),
}

impl StoredClaudeCheckpoint {
    fn decode(&self) -> Option<Cow<'_, crate::sessions::claudecode::ClaudeCheckpoint>> {
        match self {
            Self::Decoded(checkpoint) => Some(Cow::Borrowed(checkpoint.as_ref())),
            Self::Raw(bytes) => {
                #[cfg(test)]
                CLAUDE_CHECKPOINT_DECODE_CALLS.fetch_add(1, Ordering::SeqCst);
                crate::sessions::claudecode::ClaudeCheckpoint::decode(bytes).map(Cow::Owned)
            }
        }
    }

    fn wire_bytes(&self) -> Option<Cow<'_, [u8]>> {
        match self {
            Self::Raw(bytes) => Some(Cow::Borrowed(bytes.as_slice())),
            Self::Decoded(checkpoint) => checkpoint.encode().map(Cow::Owned),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CachedSourceEntry {
    parser_namespace: String,
    parser_version: u32,
    pub path: CachedPath,
    pub fingerprint: SourceFingerprint,
    /// Not always a pure function of the source file. For a namespace that
    /// `retained_history_key_filter` covers, this can hold messages the live
    /// file no longer contains, and re-parsing will not reproduce them — the
    /// cache is the only copy. That is what makes a parser_version bump for
    /// those namespaces lossy rather than merely cold.
    pub messages: Vec<UnifiedMessage>,
    pub fallback_timestamp_indices: Vec<usize>,
    pub codex_incremental: Option<CodexIncrementalCache>,
    /// Dedup keys within `messages` that were carried forward by
    /// `retain_observed_messages` rather than produced by a live parse of
    /// this entry's fingerprinted bytes. Always empty for a namespace
    /// `retained_history_key_filter` does not cover. Persisted so the
    /// live-outranks-retained guarantee in `lib.rs` holds on a cache hit, not
    /// only on the scan that first computed it — see RET-CLAUDE-001 in
    /// UPSTREAM.md. This is the field whose addition forced the
    /// `CACHE_FORMAT_VERSION` bump to 3, since it changes bincode's
    /// positional layout for every namespace's serialized entries, not just
    /// Claude's.
    pub retained_keys: HashSet<String>,
    /// Claude-only point a later scan of a grown transcript continues from.
    /// Not part of the positional layout (so no generic format bump): the
    /// Claude envelope serializes it beside the entry as versioned bytes.
    #[serde(skip)]
    pub claude_checkpoint: Option<StoredClaudeCheckpoint>,
}

impl CachedSourceEntry {
    /// Whether dropping `other` loses nothing: each of its turns is here too,
    /// with at least its tokens (one copy can be from before a turn was final).
    fn has_all_turns_of(&self, other: &Self) -> bool {
        let turns: HashMap<&str, &crate::TokenBreakdown> = self
            .messages
            .iter()
            .filter_map(|m| Some((m.dedup_key.as_deref()?, &m.tokens)))
            .collect();
        self.messages.len() >= other.messages.len()
            && other.messages.iter().all(|m| {
                let Some(key) = m.dedup_key.as_deref() else {
                    return true;
                };
                turns.get(key).is_some_and(|mine| {
                    mine.input >= m.tokens.input
                        && mine.output >= m.tokens.output
                        && mine.cache_read >= m.tokens.cache_read
                        && mine.cache_write >= m.tokens.cache_write
                        && mine.reasoning >= m.tokens.reasoning
                })
            })
    }

    pub(crate) fn new(
        identity: CacheIdentity,
        path: &Path,
        fingerprint: SourceFingerprint,
        messages: Vec<UnifiedMessage>,
        fallback_timestamp_indices: Vec<usize>,
        codex_incremental: Option<CodexIncrementalCache>,
    ) -> Self {
        Self {
            parser_namespace: identity.namespace.to_string(),
            parser_version: identity.parser_version,
            path: CachedPath::from_path(path),
            fingerprint,
            messages,
            fallback_timestamp_indices,
            codex_incremental,
            retained_keys: HashSet::new(),
            claude_checkpoint: None,
        }
    }

    /// Attach the point a later Claude scan resumes from. It describes the
    /// first `message_count` messages of this entry, which are the live parse;
    /// retained history follows them.
    pub(crate) fn with_claude_checkpoint(
        mut self,
        checkpoint: Option<crate::sessions::claudecode::ClaudeCheckpoint>,
    ) -> Self {
        self.claude_checkpoint = checkpoint.map(|cp| StoredClaudeCheckpoint::Decoded(Box::new(cp)));
        self
    }

    fn with_raw_claude_checkpoint(mut self, bytes: Option<Vec<u8>>) -> Self {
        self.claude_checkpoint = bytes.map(StoredClaudeCheckpoint::Raw);
        self
    }

    /// Decode and integrity-verify the stored Claude checkpoint on demand.
    /// Returns `None` if no checkpoint was stored or if raw bytes fail to
    /// decode or verify.
    pub(crate) fn decode_claude_checkpoint(
        &self,
    ) -> Option<Cow<'_, crate::sessions::claudecode::ClaudeCheckpoint>> {
        self.claude_checkpoint
            .as_ref()
            .and_then(StoredClaudeCheckpoint::decode)
    }

    /// Tag which of `self.messages`' dedup keys are retained carry-overs
    /// rather than the live parse's own output. Only the Claude retention
    /// lanes in `lib.rs` call this.
    pub(crate) fn with_retained_keys(mut self, retained_keys: HashSet<String>) -> Self {
        self.retained_keys = retained_keys;
        self
    }

    /// Whether writing this entry can wait, given that `previous` is what the
    /// cache held for the same source: what was sampled of the source is still
    /// there (so it did not get shorter), and no turn has newly gone missing
    /// from it. Anything else is a rewrite, and `previous` may then be all
    /// that is left of what it held. The file time must not go back either:
    /// [`merge_generations`] would take `previous` for the newer one.
    fn appends_to(&self, previous: &CachedSourceEntry) -> bool {
        self.parser_namespace == previous.parser_namespace
            && self.parser_version == previous.parser_version
            && self.fingerprint.modified_ns >= previous.fingerprint.modified_ns
            && self.retained_keys.is_subset(&previous.retained_keys)
            && samples_still_match(
                &self.path.to_path_buf(),
                &previous.fingerprint.sample_hashes,
            )
    }

    fn identity_is_current(&self) -> bool {
        CacheIdentity::current_for_namespace(&self.parser_namespace)
            .is_some_and(|identity| identity.parser_version == self.parser_version)
    }

    /// Behind the current parser version, in a namespace whose history is
    /// worth carrying across the gap.
    fn is_migratable(&self) -> bool {
        parser_version_is_migratable(&self.parser_namespace, self.parser_version)
    }

    /// Carry forward keyed messages an entry already on disk holds for this
    /// same path and this one does not.
    ///
    /// Two processes can scan at once — a running TUI and a `tokscale submit`,
    /// say. Each loads the entry, parses, and saves back, and the last writer
    /// replaces the other's entry wholesale. For most namespaces that is
    /// harmless: the loser's messages come from the same bytes and reappear on
    /// the next scan. For a namespace that retains history it is not, because
    /// the messages the loser observed are gone from the live file too, so
    /// nothing will ever put them back.
    ///
    /// Same filter as the parse-time merge: a key that is only unique within
    /// one file must not outlive the bytes that produced it.
    ///
    /// A message this union pulls in from `stored` for a key `self` does not
    /// already describe carries `stored`'s content and provenance with it.
    /// For a key both entries already describe, `stored`'s live copy always
    /// wins over `self`'s retained one — both the label and the message
    /// content, not just the label, or a stale retained partial could be
    /// relabeled live and win a future cross-file dedup race it never
    /// earned (see RET-CLAUDE-001). When the two entries describe different
    /// generations of the file (different fingerprints), `stored`'s per-key
    /// labels are not trusted at all — see the fingerprint handling below —
    /// so a key it holds is only ever absorbed as retained-by-definition,
    /// and only when `self` does not already know that key some other way.
    fn absorb_retained_history(&mut self, stored: &CachedSourceEntry) {
        let Some(key_is_globally_stable) = retained_history_key_filter(&self.parser_namespace)
        else {
            return;
        };
        // A stored entry from a different parser version describes a layout
        // this one does not agree with; let the wholesale replace stand.
        if stored.parser_namespace != self.parser_namespace
            || stored.parser_version != self.parser_version
        {
            return;
        }
        // A stored entry with a different fingerprint can be this same
        // process's own earlier scan of an older generation of the file
        // (e.g. the pre-rewrite bytes), or a concurrent writer's scan of a
        // *different* generation than this entry's — two writers can
        // straddle a rewrite, one loading the full pre-rewrite file and the
        // other the freshly compacted one. Either way, `stored`'s
        // retained/live *labels* described a different generation and must
        // not be inherited: a key this generation retains because
        // compaction just dropped it can legitimately have been live in
        // that older, pre-rewrite entry, and blending that stale label in
        // would incorrectly un-retain it (see RET-CLAUDE-001's "third scan"
        // regression).
        //
        // What is still safe across a fingerprint mismatch is the message
        // *content* for a key this entry has never observed at all: from
        // this generation's point of view such a key is retained by
        // definition, whatever `stored` called it — this is what keeps a
        // rewrite straddled by two writers from losing a turn neither
        // writer's own parse of its own generation could reproduce.
        let same_fingerprint = stored.fingerprint == self.fingerprint;
        let path = self.path.to_path_buf();

        let mut self_keys: HashMap<String, usize> = self
            .messages
            .iter()
            .enumerate()
            .filter_map(|(index, message)| message.dedup_key.clone().map(|key| (key, index)))
            .collect();
        for message in &stored.messages {
            let Some(key) = message.dedup_key.as_ref() else {
                continue;
            };
            if !key_is_globally_stable(key) {
                continue;
            }
            let stored_is_retained = stored.retained_keys.contains(key);

            match self_keys.get(key) {
                None => {
                    // Not previously in self: absorb the message. Under a
                    // matching fingerprint, inherit stored's label as-is;
                    // under a mismatch, stored's label is untrusted, so
                    // treat it as retained by definition — this generation
                    // never produced it on its own.
                    let is_retained = if same_fingerprint {
                        stored_is_retained
                    } else {
                        true
                    };
                    let mut absorbed = message.clone();
                    // `stored` may have been cached before a related-metadata
                    // edit (a `cc-mirror/variant.json` change, say) that this
                    // entry's own parse already reflects. Rebuild the
                    // parser-derived context against the current on-disk
                    // state so the absorbed copy does not carry `stored`'s
                    // stale client/provider/workspace — see RET-CLAUDE-001.
                    // No live sibling agent is available at merge time, so
                    // `agent` is left as the last resolution, same as the
                    // parse-time refresh does when a file's whole history is
                    // retained.
                    crate::sessions::claudecode::refresh_retained_message_context(
                        &mut absorbed,
                        &path,
                        None,
                        None,
                    );
                    self.messages.push(absorbed);
                    if is_retained {
                        self.retained_keys.insert(key.clone());
                    }
                    self_keys.insert(key.clone(), self.messages.len() - 1);
                }
                Some(&index) => {
                    // Both entries hold their own copy of this key. No copy is
                    // ever authoritative over the other on content, whatever
                    // their fingerprints or labels say, because every way the
                    // two can differ is the same disagreement: one observed the
                    // turn before its usage was final, the other after.
                    //
                    // Two scanners can fingerprint the same partial file and
                    // have the response complete between their parses, so even
                    // two *live* copies under one fingerprint can disagree.
                    // Writers spanning more than one rewrite can retain a
                    // partial and a completed form into one fingerprint, so
                    // matching retained labels do not imply matching content
                    // either. And across a fingerprint mismatch neither side
                    // can reparse what the other saw once compaction drops the
                    // turn. Each of those was once handled by preferring a
                    // side, and each preference turned out to discard real
                    // usage.
                    //
                    // So content is always reconciled field by field -- the
                    // per-field max convention `merge_claude_duplicate` uses
                    // to fold same-file streaming duplicates in
                    // `sessions/claudecode.rs`. Only the *label* still depends
                    // on the case, below.
                    let existing = &mut self.messages[index];
                    let stored_tokens = &message.tokens;
                    // `input` is the one field that is not a plain max: a bare
                    // prompt snapshot's whole-prompt figure must not beat the
                    // cache-bearing copy's uncached remainder (upstream #1396).
                    existing.tokens.input = crate::sessions::claudecode::merge_cached_input(
                        &existing.tokens,
                        stored_tokens,
                    );
                    existing.tokens.output = existing.tokens.output.max(stored_tokens.output);
                    existing.tokens.cache_read =
                        existing.tokens.cache_read.max(stored_tokens.cache_read);
                    existing.tokens.cache_write =
                        existing.tokens.cache_write.max(stored_tokens.cache_write);
                    // Taken with `cache_write` rather than derived from it: the
                    // 1h portion is reported separately by the API, so a merge
                    // that kept only the total would zero the split on every
                    // cache hit and quietly return the pricing to a flat 5m rate.
                    existing.tokens.cache_write_1h = existing
                        .tokens
                        .cache_write_1h
                        .max(stored_tokens.cache_write_1h);
                    existing.tokens.reasoning =
                        existing.tokens.reasoning.max(stored_tokens.reasoning);
                    // `duration_ms` grows the same way in
                    // `merge_claude_duplicate`, and for the same reason: a
                    // completion record arriving after a mid-turn snapshot
                    // lengthens the response, and an earlier timestamp must
                    // never shrink one. Reconciling only the token fields
                    // would leave a completed timing on the floor whenever
                    // the partial writer saves last, understating the
                    // response in model performance metrics on every later
                    // cache hit.
                    if let Some(stored_duration) = message.duration_ms {
                        existing.duration_ms =
                            Some(existing.duration_ms.unwrap_or(0).max(stored_duration));
                    }
                    // `is_turn_start` marks the first assistant reply after
                    // genuine human input, and `aggregator.rs` counts those
                    // markers into `turns_by_client` without re-deriving them.
                    // A rewrite that drops the preceding user row makes the
                    // compacted parse record `false` where the full generation
                    // recorded `true`; keeping only this side's marker would
                    // retire a turn that did happen. The marker is a claim that
                    // something was observed, so either side asserting it wins.
                    existing.is_turn_start |= message.is_turn_start;
                    // Cost tracks the token counts just reconciled above. Left
                    // alone it would describe whichever copy this entry started
                    // from while the tokens describe both, which is a worse
                    // state than either copy on its own.
                    existing.cost = existing.cost.max(message.cost);
                    crate::sessions::claudecode::refresh_retained_message_context(
                        existing, &path, None, None,
                    );
                    // The one case where a label changes: `stored` parsed this
                    // key live from the same generation, so the merged copy is
                    // no longer a carry-forward and must not be deferred behind
                    // live messages on a later scan. Across a fingerprint
                    // mismatch `stored`'s label describes another generation
                    // and is untrusted; when both are retained there is
                    // nothing to change.
                    if same_fingerprint && !stored_is_retained {
                        self.retained_keys.remove(key);
                    }
                }
            }
        }
    }
}

/// The dedup-key filter for namespaces whose entries carry history the live
/// file may no longer contain, or `None` for namespaces that do not retain
/// history.
///
/// Mirrors the `HistoryRetention` choice each lane makes in `lib.rs`. It has
/// to exist here as well because the save merge is the other place a retained
/// message can be dropped, and it must honor the same contract.
fn retained_history_key_filter(namespace: &str) -> Option<fn(&str) -> bool> {
    (namespace == ClientId::Claude.as_str())
        .then_some(crate::sessions::claudecode::dedup_key_is_globally_stable)
}

/// The oldest version a namespace's shard can be migrated from, or `None` for
/// one that loses nothing by running cold. Same namespaces as
/// `retained_history_key_filter`.
///
/// Claude's version 1 predates `retained_keys` and so predates the format
/// 2 -> 3 layout change: its payload has one field fewer than the current
/// struct, whatever the format gate says.
fn oldest_migratable_parser_version(namespace: &str) -> Option<u32> {
    // 2 is Claude's: version 1 predates `retained_keys` and the format 2 -> 3
    // layout change, so its payload is a field short. Others bring their own.
    retained_history_key_filter(namespace).map(|_| 2)
}

/// Whether an entry on `parser_version` can be carried across to the current
/// one. A downgrade cannot: this build cannot know what a newer one wrote.
fn parser_version_is_migratable(namespace: &str, parser_version: u32) -> bool {
    CacheIdentity::current_for_namespace(namespace)
        .is_some_and(|current| parser_version < current.parser_version)
        && oldest_migratable_parser_version(namespace)
            .is_some_and(|oldest| parser_version >= oldest)
}

/// The envelope is deliberately independent from CachedSourceEntry's binary
/// layout. A parser version can therefore be checked before its payload is
/// deserialized, so (for example) a CodexParseState layout change cannot make
/// Claude's independently sharded cache unreadable.
///
/// For a retaining namespace the version here is the writer's, not a claim
/// about the contents: a rewrite carries migratable entries forward at their
/// own version. Readers judge `CachedSourceEntry::parser_version` instead.
#[derive(Debug, Serialize, Deserialize)]
struct CachedShardEnvelope {
    format_version: u32,
    parser_namespace: String,
    parser_version: u32,
    payload: Vec<u8>,
}

#[derive(Debug, Clone)]
enum DeletionReason {
    Invalidated(SourceFingerprint),
    Missing,
}

/// The longest a tick's append-only results stay unwritten while this process
/// runs, whether or not a full refresh happens. Writing one means rewriting
/// its whole shard, so a session in progress costs its full size each time.
/// What a crash loses is parsed again from the source, unless the source was
/// rewritten without it before the next scan.
const MAX_DEFER: Duration = Duration::from_secs(30 * 60);

/// Entries a tick parsed but did not write, per cache folder. Every loader in
/// this process lays them over what it reads, and any save that rewrites their
/// shard merges them in. No other save writes them, unless a write failed: full
/// refreshes come every few minutes, and would undo the wait.
#[derive(Default)]
struct PendingWrites {
    roots: HashMap<PathBuf, PendingRoot>,
    flusher_running: bool,
}

struct PendingRoot {
    entries: HashMap<CacheKey, CachedSourceEntry>,
    /// When the flusher thread writes them if nothing else has.
    deadline: Instant,
    /// Set when they are to be written, and gone with them once they are. The
    /// next full refresh repeats a write that failed: it may hold a turn that
    /// its source no longer has.
    write_due: bool,
}

static PENDING: LazyLock<Mutex<PendingWrites>> = LazyLock::new(Mutex::default);
static PENDING_CHANGED: Condvar = Condvar::new();

#[cfg(test)]
thread_local! {
    static DEFER_WINDOW: std::cell::Cell<Duration> = const { std::cell::Cell::new(MAX_DEFER) };
}

fn defer_window() -> Duration {
    #[cfg(test)]
    return DEFER_WINDOW.get();
    #[cfg(not(test))]
    MAX_DEFER
}

fn pending_writes() -> MutexGuard<'static, PendingWrites> {
    PENDING.lock().unwrap_or_else(PoisonError::into_inner)
}

impl PendingWrites {
    /// Starts the thread that enforces the time bound. `false` means it could
    /// not be started, so nothing may be deferred.
    fn ensure_flusher(&mut self) -> bool {
        self.flusher_running = self.flusher_running
            || std::thread::Builder::new()
                .name("tokscale-cache-flush".to_string())
                .spawn(flush_overdue_writes)
                .is_ok();
        self.flusher_running
    }

    fn hold(&mut self, root: &Path, key: CacheKey, mut entry: CachedSourceEntry) {
        let pending = self
            .roots
            .entry(root.to_path_buf())
            .or_insert_with(|| PendingRoot {
                entries: HashMap::new(),
                deadline: Instant::now() + defer_window(),
                write_due: false,
            });
        if let Some(older) = pending.entries.remove(&key) {
            entry = merge_generations(entry, Some(older));
        }
        pending.entries.insert(key, entry);
        PENDING_CHANGED.notify_all();
    }

    fn forget(&mut self, root: &Path, keys: impl Fn(&CacheKey, &CachedSourceEntry) -> bool) {
        if let Some(pending) = self.roots.get_mut(root) {
            pending.entries.retain(|key, entry| !keys(key, entry));
            if pending.entries.is_empty() {
                self.roots.remove(root);
            }
        }
    }
}

/// One entry from two copies of the same source: the newer generation of the
/// file is kept and absorbs whatever only the other one still holds.
fn merge_generations(
    mut ours: CachedSourceEntry,
    other: Option<CachedSourceEntry>,
) -> CachedSourceEntry {
    let Some(mut other) = other else {
        return ours;
    };
    if other.parser_version == ours.parser_version
        && other.fingerprint.modified_ns > ours.fingerprint.modified_ns
    {
        other.absorb_retained_history(&ours);
        other
    } else {
        ours.absorb_retained_history(&other);
        ours
    }
}

fn flush_overdue_writes() {
    let mut pending = pending_writes();
    loop {
        let Some(next) = pending.roots.values().map(|root| root.deadline).min() else {
            pending.flusher_running = false;
            return;
        };
        let now = Instant::now();
        if next > now {
            pending = PENDING_CHANGED
                .wait_timeout(pending, next - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            continue;
        }
        let due: Vec<PathBuf> = pending
            .roots
            .iter_mut()
            .filter(|(_, root)| root.deadline <= now)
            .map(|(path, root)| {
                // A save that fails leaves the entries for the next window.
                root.deadline = now + MAX_DEFER;
                path.clone()
            })
            .collect();
        drop(pending);
        for root in due {
            SourceMessageCache::open_to_write_held(&root).save_if_dirty();
        }
        pending = pending_writes();
    }
}

/// Writes every result a tick is still holding in memory. Call it before the
/// process exits normally; see [`MAX_DEFER`] for what happens without it.
/// Returns `false` if something could not be written and is still held.
pub fn flush_pending_cache_writes() -> bool {
    let roots: Vec<PathBuf> = pending_writes().roots.keys().cloned().collect();
    for root in &roots {
        SourceMessageCache::open_to_write_held(root).save_if_dirty();
    }
    let pending = pending_writes();
    roots.iter().all(|root| !pending.roots.contains_key(root))
}

#[derive(Default)]
pub(crate) struct SourceMessageCache {
    pub entries: HashMap<CacheKey, CachedSourceEntry>,
    dirty: bool,
    dirty_keys: HashSet<CacheKey>,
    deleted_keys: HashMap<CacheKey, DeletionReason>,
    rewrite_shards: HashSet<CacheShardKey>,
    cache_root: Option<PathBuf>,
    cache_root_is_resolved: bool,
    /// Set by [`Self::open`]: namespaces are read on first use through
    /// [`Self::ensure_namespace_loaded`] instead of all at construction.
    lazy: bool,
    /// Namespaces already read (or attempted, so a failing read is not
    /// retried per file) by a lazy cache.
    loaded_namespaces: HashSet<&'static str>,
    /// Set by [`Self::load_for_sources`]: the only shards it read. A lookup
    /// outside them would miss silently, so debug builds assert on it.
    bounded_shards: Option<HashSet<CacheShardKey>>,
    /// Set by [`Self::open_to_write_held`] and [`Self::write_held_too`]: its
    /// save writes every held entry.
    writes_held: bool,
    /// Dirty keys of a bounded cache that were not plain appends, so their
    /// shard is written by this save.
    urgent_keys: HashSet<CacheKey>,
    /// The roots this scan walks. A missing source counts as deleted only
    /// under one of them that is itself still readable.
    scan_roots: Vec<PathBuf>,
    /// What the scan using this cache could not read.
    pub(crate) reads: ReadLog,
    /// Shards that failed to load. This cache never saves them: what it holds
    /// for them lacks what only the file has.
    unreadable_shards: HashSet<CacheShardKey>,
    /// Namespaces whose lock or directory could not be read.
    unloaded_namespaces: HashSet<&'static str>,
}

/// Whether a cached source was deleted, as opposed to being out of reach: an
/// unmounted disk or a revoked permission must not drop the history only the
/// cache still holds. A path under no known root is kept.
pub(crate) fn source_is_deleted(path: &Path, roots: &[PathBuf]) -> bool {
    let not_found = |result: std::io::Result<fs::Metadata>| {
        result.is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    };
    if !not_found(fs::metadata(path)) {
        return false;
    }
    let Some(root) = roots
        .iter()
        .filter(|root| path != root.as_path() && path.starts_with(root))
        .max_by_key(|root| root.components().count())
    else {
        return false;
    };
    // A link on the way that leads nowhere is a volume that is away, not a
    // deletion.
    let dangling = path
        .ancestors()
        .take_while(|ancestor| *ancestor != root.as_path())
        .any(|ancestor| {
            fs::symlink_metadata(ancestor).is_ok_and(|metadata| metadata.is_symlink())
                && fs::metadata(ancestor).is_err()
        });
    !dangling && fs::read_dir(root).is_ok()
}

impl SourceMessageCache {
    /// The roots of the scan this cache serves. Call before the first lookup:
    /// pruning happens as each namespace is loaded.
    pub(crate) fn set_scan_roots(&mut self, roots: Vec<PathBuf>) {
        self.scan_roots = roots;
    }

    /// The entry that stands in for a source whose read failed.
    pub(crate) fn fallback(
        &self,
        identity: CacheIdentity,
        path: &Path,
    ) -> Option<&CachedSourceEntry> {
        self.get(identity, path)
            .filter(|entry| !entry.messages.is_empty())
    }

    /// A lazy cache for the streaming report path: reads no shard here.
    ///
    /// Each lane calls [`Self::ensure_namespace_loaded`] before its first
    /// lookup and [`Self::release_clean_namespace`] after its last, so a scan
    /// holds only the namespaces it is still reading, not every namespace the
    /// machine has cached (local patch modelled on upstream #1108).
    pub(crate) fn open() -> Self {
        Self::open_with_root(cache_dir(), false)
    }

    pub(crate) fn open_from_root(cache_root: Option<&Path>) -> Self {
        Self::open_with_root(cache_root.map(Path::to_path_buf), true)
    }

    /// Makes the save of this cache write every held entry of its folder.
    pub(crate) fn write_held_too(&mut self) {
        self.writes_held = true;
    }

    /// A cache with nothing of its own, to write what [`PENDING`] owes `root`.
    fn open_to_write_held(root: &Path) -> Self {
        Self {
            writes_held: true,
            ..Self::open_from_root(Some(root))
        }
    }

    fn open_with_root(cache_root: Option<PathBuf>, cache_root_is_resolved: bool) -> Self {
        Self {
            cache_root,
            cache_root_is_resolved,
            lazy: true,
            ..Self::default()
        }
    }

    /// Reads `identity`'s namespace the first time a lazy cache needs it, then
    /// prunes that namespace's entries whose source is gone. A no-op for an
    /// eager cache, which [`Self::load`] already filled.
    pub(crate) fn ensure_namespace_loaded(&mut self, identity: CacheIdentity) {
        if !self.lazy || !self.loaded_namespaces.insert(identity.namespace) {
            return;
        }
        #[cfg(test)]
        NAMESPACE_READS.with(|reads| reads.borrow_mut().push(identity.namespace));
        let Some(root) = self.cache_root.clone() else {
            return;
        };
        // Copied before reading, so a save in between is in the shard instead.
        let pending = Self::pending_entries(&root, |key| key.namespace == identity.namespace);
        self.read_namespace_locked(&root, identity);
        self.overlay(pending);
        self.prune_missing_files_in(Some(identity.namespace));
        self.prune_second_names(identity);
    }

    /// Prunes entries of sources that this scan does not cover and that are
    /// also cached under their real path. A config folder that links to another
    /// one leaves a full second set when it is removed from the settings, and
    /// nothing else ever drops it, because its paths still exist. Turns that
    /// only such an entry has are kept.
    fn prune_second_names(&mut self, identity: CacheIdentity) {
        if self.scan_roots.is_empty() {
            return;
        }
        let mut real_folders: HashMap<PathBuf, Option<PathBuf>> = HashMap::new();
        let mut second_names = Vec::new();
        for (key, entry) in &self.entries {
            if key.namespace != identity.namespace {
                continue;
            }
            let path = key.path.to_path_buf();
            if self.scan_roots.iter().any(|root| path.starts_with(root)) {
                continue;
            }
            let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else {
                continue;
            };
            let real = real_folders
                .entry(folder.to_path_buf())
                .or_insert_with(|| fs::canonicalize(folder).ok());
            if let Some(real) = real.as_ref().filter(|real| real.as_path() != folder) {
                let real = CacheKey::new(identity, &real.join(name));
                if self
                    .entries
                    .get(&real)
                    .is_some_and(|real| real.has_all_turns_of(entry))
                {
                    second_names.push((key.clone(), entry.fingerprint.clone()));
                }
            }
        }
        for (key, fingerprint) in second_names {
            self.entries.remove(&key);
            self.dirty_keys.remove(&key);
            self.deleted_keys
                .insert(key, DeletionReason::Invalidated(fingerprint));
            self.dirty = true;
        }
    }

    fn read_namespace_locked(&mut self, root: &Path, identity: CacheIdentity) {
        let shard_root = root.join(CACHE_SHARD_DIRNAME);
        let lock_path = root.join(CACHE_LOCK_FILENAME);
        if let Err(error) = ensure_cache_dir(&shard_root) {
            warn_cache_failure_once(
                "source message cache directory is unavailable",
                &shard_root,
                &error,
            );
            self.record_unloaded(identity, &shard_root, &error);
            return;
        }
        let lock_file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
        {
            Ok(file) => file,
            Err(error) => {
                warn_cache_failure_once(
                    "source message cache lock is unavailable",
                    &lock_path,
                    &error,
                );
                self.record_unloaded(identity, &lock_path, &error);
                return;
            }
        };
        if let Err(error) = fs2::FileExt::lock_shared(&lock_file) {
            warn_cache_failure_once("source message cache lock failed", &lock_path, &error);
            self.record_unloaded(identity, &lock_path, &error);
            return;
        }
        self.read_namespace_with_mode(
            &shard_root,
            identity,
            MAX_CACHE_SHARD_BYTES,
            ClaudeCheckpointLoad::Skip,
        );
        drop(lock_file);
    }

    /// Loads and decodes a single Claude source's checkpoint on demand from
    /// its shard on disk when lazy loading skipped checkpoint bytes. Only
    /// decodes when the on-disk entry still matches `expected_fingerprint`.
    pub(crate) fn load_claude_checkpoint_from_disk(
        &self,
        path: &Path,
        expected_fingerprint: &SourceFingerprint,
    ) -> Option<Cow<'static, crate::sessions::claudecode::ClaudeCheckpoint>> {
        if !self.lazy {
            return None;
        }
        let root = self.cache_root.as_deref()?;
        let shard_root = root.join(CACHE_SHARD_DIRNAME);
        let lock_path = root.join(CACHE_LOCK_FILENAME);
        let lock_file = OpenOptions::new().read(true).open(&lock_path).ok()?;
        fs2::FileExt::lock_shared(&lock_file).ok()?;
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let target_key = CacheKey::new(identity, path);
        let shard_key = target_key.shard();
        let shard_file = shard_path(&shard_root, &shard_key);
        let status = read_shard_with_limit_mode(
            &shard_file,
            identity,
            MAX_CACHE_SHARD_BYTES,
            ClaudeCheckpointLoad::LazyRaw,
        );
        drop(lock_file);
        let ShardReadStatus::Loaded(entries) = status else {
            return None;
        };
        entries
            .into_iter()
            .find(|entry| {
                CacheKey::from_entry(entry) == target_key
                    && entry.parser_version == identity.parser_version
                    && entry.fingerprint == *expected_fingerprint
            })
            .and_then(|entry| {
                entry
                    .decode_claude_checkpoint()
                    .map(|c| Cow::Owned(c.into_owned()))
            })
    }

    /// Drops a lazy cache's clean entries for `identity`'s namespace once its
    /// lane has finished. Dirty entries stay for `save_if_dirty`, which re-reads
    /// every shard it rewrites from disk and merges dirty entries against the
    /// on-disk shard, preserving clean sibling entries (including retained
    /// Claude history and raw checkpoints).
    pub(crate) fn release_clean_namespace(&mut self, identity: CacheIdentity) {
        if !self.lazy {
            return;
        }
        let dirty_keys = &self.dirty_keys;
        self.entries
            .retain(|key, _| key.namespace != identity.namespace || dirty_keys.contains(key));
    }

    /// A lookup in a lazy cache before its namespace was loaded would read
    /// nothing and silently fall back to a cold re-parse.
    fn debug_assert_loaded(&self, identity: CacheIdentity) {
        debug_assert!(
            !self.lazy || self.loaded_namespaces.contains(identity.namespace),
            "namespace {} looked up before ensure_namespace_loaded",
            identity.namespace
        );
    }

    /// A bounded cache holds only the shards it was asked for; a lookup of a
    /// key outside them would miss silently, so the caller's key list is wrong.
    fn debug_assert_listed(&self, key: &CacheKey) {
        debug_assert!(
            self.bounded_shards
                .as_ref()
                .is_none_or(|shards| shards.contains(&key.shard())),
            "{:?} looked up but not listed in load_for_sources",
            key.path.to_path_buf()
        );
    }

    pub(crate) fn load() -> Self {
        Self::load_with_root_and_limit(cache_dir(), MAX_CACHE_SHARD_BYTES, false)
    }

    #[cfg(test)]
    pub(crate) fn load_from_root(cache_root: Option<&Path>) -> Self {
        Self::load_with_root_and_limit(
            cache_root.map(Path::to_path_buf),
            MAX_CACHE_SHARD_BYTES,
            true,
        )
    }

    #[cfg(test)]
    fn load_with_limit(max_shard_bytes: u64) -> Self {
        Self::load_with_root_and_limit(cache_dir(), max_shard_bytes, false)
    }

    /// Like [`Self::load`], but reads only the shards that `sources` map to.
    /// Admit rules, lock and size limit are `load`'s, via the same
    /// [`Self::read_shard`]. Sources not listed are simply absent from memory:
    /// `save_if_dirty` re-reads every shard it rewrites from disk, so their
    /// entries survive a save. A source that is looked up but not listed
    /// misses (re-parse; for a history-retaining lane, retained turns are
    /// missing from that call's output), so the list must cover every lookup.
    /// Two things a full `load` does that this does not, both for unread
    /// shards: a stale or invalid shard is not queued for rewrite, and
    /// `prune_missing_files()` only sees entries of the shards that were read,
    /// so entries of deleted sources in unread shards stay on disk until a
    /// full load.
    pub(crate) fn load_for_sources(sources: &[(CacheIdentity, &Path)]) -> Self {
        Self::load_with_root_and_limit_for(
            cache_dir(),
            MAX_CACHE_SHARD_BYTES,
            false,
            Some(shards_of(sources)),
        )
    }

    pub(crate) fn load_for_sources_from_root(
        cache_root: Option<&Path>,
        sources: &[(CacheIdentity, &Path)],
    ) -> Self {
        Self::load_with_root_and_limit_for(
            cache_root.map(Path::to_path_buf),
            MAX_CACHE_SHARD_BYTES,
            true,
            Some(shards_of(sources)),
        )
    }

    /// Like [`Self::load_for_sources_from_root`], with the shards themselves.
    pub(crate) fn load_shards_from_root(
        cache_root: Option<&Path>,
        shards: HashSet<CacheShardKey>,
    ) -> Self {
        Self::load_with_root_and_limit_for(
            cache_root.map(Path::to_path_buf),
            MAX_CACHE_SHARD_BYTES,
            true,
            Some(shards),
        )
    }

    fn load_with_root_and_limit(
        cache_root: Option<PathBuf>,
        max_shard_bytes: u64,
        cache_root_is_resolved: bool,
    ) -> Self {
        Self::load_with_root_and_limit_for(
            cache_root,
            max_shard_bytes,
            cache_root_is_resolved,
            None,
        )
    }

    /// `only`: `None` reads every namespace, `Some` just those sources' shards.
    /// Unwritten entries are laid over the result, whether or not the disk
    /// read worked.
    fn load_with_root_and_limit_for(
        cache_root: Option<PathBuf>,
        max_shard_bytes: u64,
        cache_root_is_resolved: bool,
        only: Option<HashSet<CacheShardKey>>,
    ) -> Self {
        // Copied before reading, so a save in between is in the shard instead.
        let pending = cache_root.as_deref().map_or_else(Vec::new, |root| {
            Self::pending_entries(root, |key| {
                only.as_ref()
                    .is_none_or(|shards| shards.contains(&key.shard()))
            })
        });
        let mut cache =
            Self::read_from_disk(cache_root, max_shard_bytes, cache_root_is_resolved, only);
        cache.overlay(pending);
        cache
    }

    fn read_from_disk(
        cache_root: Option<PathBuf>,
        max_shard_bytes: u64,
        cache_root_is_resolved: bool,
        only: Option<HashSet<CacheShardKey>>,
    ) -> Self {
        let unloaded = || Self {
            cache_root: if cache_root_is_resolved {
                cache_root.clone()
            } else {
                None
            },
            cache_root_is_resolved,
            ..Self::default()
        };
        let failed_load = |path: &Path, error: &std::io::Error| {
            let mut cache = unloaded();
            match &only {
                Some(shards) => {
                    let namespaces: HashSet<&str> =
                        shards.iter().map(|shard| shard.namespace.as_str()).collect();
                    for identity in namespaces
                        .into_iter()
                        .filter_map(CacheIdentity::current_for_namespace)
                    {
                        cache.record_unloaded(identity, path, error);
                    }
                }
                // A full load belongs to no one client.
                None => {
                    if let Some(class) = classify_io(error) {
                        cache.reads.record("cache", path, class);
                        cache
                            .unloaded_namespaces
                            .extend(CacheIdentity::all().map(|identity| identity.namespace));
                    }
                }
            }
            cache
        };
        let Some(root) = cache_root.as_deref() else {
            return unloaded();
        };
        let shard_root = root.join(CACHE_SHARD_DIRNAME);
        let lock_path = root.join(CACHE_LOCK_FILENAME);
        if let Err(error) = ensure_cache_dir(&shard_root) {
            warn_cache_failure_once(
                "source message cache directory is unavailable",
                &shard_root,
                &error,
            );
            return failed_load(&shard_root, &error);
        }
        let lock_file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
        {
            Ok(file) => file,
            Err(error) => {
                warn_cache_failure_once(
                    "source message cache lock is unavailable",
                    &lock_path,
                    &error,
                );
                return failed_load(&lock_path, &error);
            }
        };
        if let Err(error) = fs2::FileExt::lock_shared(&lock_file) {
            warn_cache_failure_once("source message cache lock failed", &lock_path, &error);
            return failed_load(&lock_path, &error);
        }

        let mut cache = Self {
            cache_root: cache_root.clone(),
            cache_root_is_resolved,
            ..Self::default()
        };
        match only {
            None => {
                for identity in CacheIdentity::all() {
                    cache.read_namespace(&shard_root, identity, max_shard_bytes);
                }
            }
            Some(shards) => {
                for shard_key in &shards {
                    if let Some(identity) =
                        CacheIdentity::current_for_namespace(&shard_key.namespace)
                    {
                        cache.read_shard(
                            &shard_path(&shard_root, shard_key),
                            shard_key.clone(),
                            identity,
                            max_shard_bytes,
                        );
                    }
                }
                cache.bounded_shards = Some(shards);
            }
        }

        cache.dirty = !cache.rewrite_shards.is_empty();
        cache
    }

    /// Notes that `identity`'s entries could not be loaded.
    fn record_unloaded(&mut self, identity: CacheIdentity, path: &Path, error: &std::io::Error) {
        if let Some(class) = classify_io(error) {
            self.reads.record(identity.namespace, path, class);
            self.unloaded_namespaces.insert(identity.namespace);
        }
    }

    /// Whether entries of `path` may be on disk but failed to load.
    pub(crate) fn lacks(&self, identity: CacheIdentity, path: &Path) -> bool {
        self.unloaded_namespaces.contains(identity.namespace)
            || self
                .unreadable_shards
                .contains(&CacheKey::new(identity, path).shard())
    }

    fn pending_entries(
        root: &Path,
        wanted: impl Fn(&CacheKey) -> bool,
    ) -> Vec<(CacheKey, CachedSourceEntry)> {
        pending_writes()
            .roots
            .get(root)
            .map_or_else(Vec::new, |pending| {
                pending
                    .entries
                    .iter()
                    .filter(|(key, _)| wanted(key))
                    .map(|(key, entry)| (key.clone(), entry.clone()))
                    .collect()
            })
    }

    /// Lays unwritten entries over what was read from disk. They stay clean:
    /// the pending store keeps owing the write.
    fn overlay(&mut self, pending: Vec<(CacheKey, CachedSourceEntry)>) {
        for (key, entry) in pending {
            let entry = merge_generations(entry, self.entries.remove(&key));
            self.entries.insert(key, entry);
        }
    }

    /// Reads one namespace's shards into `entries`; the caller holds the shared
    /// cache lock. Shared by the eager [`Self::load`] and the lazy
    /// [`Self::ensure_namespace_loaded`] so both admit exactly the same
    /// entries (current or migratable).
    fn read_namespace(&mut self, shard_root: &Path, identity: CacheIdentity, max_shard_bytes: u64) {
        self.read_namespace_with_mode(
            shard_root,
            identity,
            max_shard_bytes,
            ClaudeCheckpointLoad::LazyRaw,
        );
    }

    fn read_namespace_with_mode(
        &mut self,
        shard_root: &Path,
        identity: CacheIdentity,
        max_shard_bytes: u64,
        checkpoint_load: ClaudeCheckpointLoad,
    ) {
        let parser_dir = shard_root.join(identity.namespace);
        let read_dir = match fs::read_dir(&parser_dir) {
            Ok(read_dir) => read_dir,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => {
                warn_cache_failure_once(
                    "source message cache parser directory is unreadable",
                    &parser_dir,
                    &error,
                );
                self.record_unloaded(identity, &parser_dir, &error);
                return;
            }
        };

        for dir_entry in read_dir {
            let dir_entry = match dir_entry {
                Ok(dir_entry) => dir_entry,
                Err(error) => {
                    self.record_unloaded(identity, &parser_dir, &error);
                    continue;
                }
            };
            let Some(index) = parse_shard_filename(&dir_entry.file_name()) else {
                continue;
            };
            let shard_key = CacheShardKey {
                namespace: identity.namespace.to_string(),
                index,
            };
            self.read_shard_with_mode(
                &dir_entry.path(),
                shard_key,
                identity,
                max_shard_bytes,
                checkpoint_load,
            );
        }
        self.dirty |= !self.rewrite_shards.is_empty();
    }

    /// Reads one shard file into `entries` with the admit rules shared by every
    /// loader; the caller holds the shared cache lock.
    fn read_shard(
        &mut self,
        path: &Path,
        shard_key: CacheShardKey,
        identity: CacheIdentity,
        max_shard_bytes: u64,
    ) {
        self.read_shard_with_mode(
            path,
            shard_key,
            identity,
            max_shard_bytes,
            ClaudeCheckpointLoad::LazyRaw,
        );
    }

    fn read_shard_with_mode(
        &mut self,
        path: &Path,
        shard_key: CacheShardKey,
        identity: CacheIdentity,
        max_shard_bytes: u64,
        checkpoint_load: ClaudeCheckpointLoad,
    ) {
        #[cfg(test)]
        SHARD_READS.with(|reads| {
            reads
                .borrow_mut()
                .push((identity.namespace, shard_key.index))
        });
        match read_shard_with_limit_mode(path, identity, max_shard_bytes, checkpoint_load) {
            ShardReadStatus::Loaded(entries) => {
                for entry in entries {
                    let key = CacheKey::from_entry(&entry);
                    // A migratable entry is kept: `get` hides it from
                    // readers that want a whole source, and it holds
                    // the only copy of turns compaction took out of
                    // the file. Keeping it leaves the shard clean.
                    if key.shard() == shard_key
                        && (entry.identity_is_current() || entry.is_migratable())
                    {
                        self.entries.insert(key, entry);
                    } else {
                        self.rewrite_shards.insert(shard_key.clone());
                    }
                }
            }
            ShardReadStatus::Missing => {}
            ShardReadStatus::Stale => {
                self.rewrite_shards.insert(shard_key);
            }
            ShardReadStatus::Invalid(error) => {
                warn_cache_failure_once("source message cache shard is invalid", path, &error);
                self.rewrite_shards.insert(shard_key);
            }
            // Its sources are parsed again, without the history the shard
            // holds, so this scan is incomplete. The file stays as it is.
            ShardReadStatus::Unreadable(error) => {
                warn_cache_failure_once("source message cache shard is unreadable", path, &error);
                self.reads.record(
                    identity.namespace,
                    path,
                    classify_io(&error).unwrap_or(ReadErrorClass::Io),
                );
                self.unreadable_shards.insert(shard_key);
            }
        }
    }

    pub(crate) fn insert(&mut self, entry: CachedSourceEntry) {
        let key = CacheKey::from_entry(&entry);
        // Only a tick's cache defers, so only it pays for the comparison.
        if self.bounded_shards.is_some()
            && (self.deleted_keys.contains_key(&key)
                || self
                    .entries
                    .get(&key)
                    .is_some_and(|previous| !entry.appends_to(previous)))
        {
            self.urgent_keys.insert(key.clone());
        }
        self.entries.insert(key.clone(), entry);
        self.deleted_keys.remove(&key);
        self.dirty_keys.insert(key);
        self.dirty = true;
    }

    pub(crate) fn get(&self, identity: CacheIdentity, path: &Path) -> Option<&CachedSourceEntry> {
        self.debug_assert_loaded(identity);
        let key = CacheKey::new(identity, path);
        self.debug_assert_listed(&key);
        self.entries.get(&key).filter(|entry| {
            entry.parser_namespace == identity.namespace
                && entry.parser_version == identity.parser_version
        })
    }

    /// Removes and returns a clean, version-matching entry for single-use
    /// streaming replay so the caller can move its messages without cloning.
    /// Dirty entries are never removed (callers fall back to `get` + clone).
    pub(crate) fn take_clean(
        &mut self,
        identity: CacheIdentity,
        path: &Path,
    ) -> Option<CachedSourceEntry> {
        self.debug_assert_loaded(identity);
        let key = CacheKey::new(identity, path);
        self.debug_assert_listed(&key);
        if self.dirty_keys.contains(&key) {
            return None;
        }
        let matches = self.entries.get(&key).is_some_and(|entry| {
            entry.parser_namespace == identity.namespace
                && entry.parser_version == identity.parser_version
        });
        if !matches {
            return None;
        }
        self.entries.remove(&key)
    }

    /// What retention may carry forward for `path`, including from an entry an
    /// older parser version wrote. `get` hides those, since they are not a
    /// source this build would produce, but their history is still the only
    /// copy of turns a compacting rewrite took out of the file.
    pub(crate) fn retainable_history(
        &self,
        identity: CacheIdentity,
        path: &Path,
    ) -> &[UnifiedMessage] {
        self.debug_assert_loaded(identity);
        let key = CacheKey::new(identity, path);
        self.debug_assert_listed(&key);
        // No version filter: `load` admits only current-or-migratable entries
        // and `insert` builds current ones.
        self.entries
            .get(&key)
            .map_or(&[][..], |entry| entry.messages.as_slice())
    }

    pub(crate) fn remove(&mut self, identity: CacheIdentity, path: &Path) {
        let key = CacheKey::new(identity, path);
        if let Some(entry) = self.entries.remove(&key) {
            self.dirty_keys.remove(&key);
            self.deleted_keys
                .insert(key, DeletionReason::Invalidated(entry.fingerprint));
            self.dirty = true;
        }
    }

    pub(crate) fn prune_missing_files(&mut self) {
        self.prune_missing_files_in(None);
    }

    /// The shards of `identity`'s that it could not read, or has changes for
    /// that are not written. `None` for all.
    pub(crate) fn unsaved_shards(&self, identity: CacheIdentity) -> Option<HashSet<usize>> {
        if self.unloaded_namespaces.contains(identity.namespace) {
            return None;
        }
        let of_keys = self.dirty_keys.iter().chain(self.deleted_keys.keys());
        let shards = of_keys
            .filter(|key| key.namespace == identity.namespace)
            .map(CacheKey::shard)
            .chain(self.rewrite_shards.iter().cloned())
            .chain(self.unreadable_shards.iter().cloned());
        Some(
            shards
                .filter(|shard| shard.namespace == identity.namespace)
                .map(|shard| shard.index)
                .collect(),
        )
    }

    pub(crate) fn scan_roots(&self) -> &[PathBuf] {
        &self.scan_roots
    }

    pub(crate) fn prune_missing_files_of(&mut self, identity: CacheIdentity) {
        self.prune_missing_files_in(Some(identity.namespace));
    }

    /// Prunes entries whose source is gone, in one namespace or (`None`) all.
    fn prune_missing_files_in(&mut self, namespace: Option<&str>) {
        let removed_keys: Vec<CacheKey> = self
            .entries
            .keys()
            .filter(|key| namespace.is_none_or(|namespace| key.namespace == namespace))
            .filter(|key| source_is_deleted(&key.path.to_path_buf(), &self.scan_roots))
            .cloned()
            .collect();

        for key in removed_keys {
            self.entries.remove(&key);
            self.dirty_keys.remove(&key);
            self.deleted_keys.insert(key, DeletionReason::Missing);
            self.dirty = true;
        }
    }

    pub(crate) fn save_if_dirty(&mut self) {
        self.save_if_dirty_with_limit(MAX_CACHE_SHARD_BYTES);
    }

    /// A tick's cache (one from [`Self::load_for_sources`]) holds plain
    /// appends back in [`PENDING`]. Held entries are written along with a shard
    /// that is written anyway, or all by a cache with `writes_held` and, if
    /// that or a tick's own write failed, by the next full refresh.
    fn save_if_dirty_with_limit(&mut self, max_shard_bytes: u64) {
        let tick = self.bounded_shards.is_some();
        if !self.dirty && tick {
            return;
        }

        let root = if self.cache_root_is_resolved {
            self.cache_root.clone()
        } else {
            self.cache_root.clone().or_else(cache_dir)
        };
        let Some(root) = root else {
            return;
        };
        // Held until the shards are written, so no other thread of this
        // process adds to what this save is about to write and forget.
        let mut pending = pending_writes();
        let write_due = pending.roots.get_mut(&root).is_some_and(|held| {
            held.write_due |= self.writes_held;
            held.write_due && !tick
        });
        if !self.dirty && !write_due {
            return;
        }

        // A removal also cancels the write that was owed.
        pending.forget(&root, |key, entry| match self.deleted_keys.get(key) {
            Some(DeletionReason::Missing) => {
                source_is_deleted(&key.path.to_path_buf(), &self.scan_roots)
            }
            Some(DeletionReason::Invalidated(expected)) => entry.fingerprint == *expected,
            None => false,
        });

        if tick {
            self.defer_appends(&root, &mut pending);
            if self.dirty_keys.is_empty()
                && self.deleted_keys.is_empty()
                && self.rewrite_shards.is_empty()
            {
                self.dirty = false;
                return;
            }
        }

        let shard_root = root.join(CACHE_SHARD_DIRNAME);
        if let Err(error) = ensure_cache_dir(&shard_root) {
            warn_cache_failure_once(
                "source message cache directory is unavailable",
                &shard_root,
                &error,
            );
            self.keep_unsaved(&root, &mut pending);
            return;
        }
        let lock_path = root.join(CACHE_LOCK_FILENAME);
        let lock_file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
        {
            Ok(file) => file,
            Err(error) => {
                warn_cache_failure_once(
                    "source message cache lock is unavailable",
                    &lock_path,
                    &error,
                );
                self.keep_unsaved(&root, &mut pending);
                return;
            }
        };
        if let Err(error) = fs2::FileExt::lock_exclusive(&lock_file) {
            warn_cache_failure_once("source message cache lock failed", &lock_path, &error);
            self.keep_unsaved(&root, &mut pending);
            return;
        }

        // Bucket dirty and deleted keys by shard up front. CacheKey::shard()
        // computes a SHA-256 digest, so grouping once keeps hashing at O(keys).
        // The previous per-shard `.filter(|k| k.shard() == shard_key)` recomputed
        // that digest for every key on every shard — O(shards * keys) — which
        // dominated cold-cache builds (hundreds of shards * tens of thousands of
        // files re-hashed).
        let mut dirty_by_shard: HashMap<CacheShardKey, Vec<CacheKey>> = HashMap::new();
        for key in &self.dirty_keys {
            dirty_by_shard
                .entry(key.shard())
                .or_default()
                .push(key.clone());
        }
        let mut deleted_by_shard: HashMap<CacheShardKey, Vec<(CacheKey, DeletionReason)>> =
            HashMap::new();
        for (key, reason) in &self.deleted_keys {
            deleted_by_shard
                .entry(key.shard())
                .or_default()
                .push((key.clone(), reason.clone()));
        }

        let mut affected_shards = self.rewrite_shards.clone();
        affected_shards.extend(dirty_by_shard.keys().cloned());
        affected_shards.extend(deleted_by_shard.keys().cloned());

        let mut pending_by_shard: HashMap<CacheShardKey, Vec<CacheKey>> = HashMap::new();
        if let Some(held) = pending.roots.get(&root) {
            for key in held.entries.keys() {
                pending_by_shard
                    .entry(key.shard())
                    .or_default()
                    .push(key.clone());
            }
        }
        if write_due {
            affected_shards.extend(pending_by_shard.keys().cloned());
        }

        let mut successful_shards = HashSet::new();
        for shard_key in affected_shards {
            if self.unreadable_shards.contains(&shard_key) {
                continue;
            }
            let Some(identity) = CacheIdentity::current_for_namespace(&shard_key.namespace) else {
                continue;
            };
            let parser_dir = shard_root.join(identity.namespace);
            if let Err(error) = ensure_cache_dir(&parser_dir) {
                warn_cache_failure_once(
                    "source message cache parser directory is unavailable",
                    &parser_dir,
                    &error,
                );
                continue;
            }
            let final_path = shard_path(&shard_root, &shard_key);

            let mut merged_entries: HashMap<CacheKey, CachedSourceEntry> =
                match read_shard_with_limit(&final_path, identity, max_shard_bytes) {
                    ShardReadStatus::Loaded(entries) => entries
                        .into_iter()
                        // A pre-bump entry on disk is kept here too, or a path
                        // this scan never reached loses its history.
                        .filter(|entry| entry.identity_is_current() || entry.is_migratable())
                        .map(|entry| (CacheKey::from_entry(&entry), entry))
                        .filter(|(key, _)| key.shard() == shard_key)
                        .collect(),
                    ShardReadStatus::Missing | ShardReadStatus::Stale => HashMap::new(),
                    ShardReadStatus::Invalid(error) => {
                        warn_cache_failure_once(
                            "source message cache shard is invalid",
                            &final_path,
                            &error,
                        );
                        HashMap::new()
                    }
                    // Writing now would drop what only this file holds. The
                    // shard is not marked saved, so a tick's results are held
                    // for the next try and a full refresh parses again.
                    ShardReadStatus::Unreadable(error) => {
                        warn_cache_failure_once(
                            "source message cache shard is unreadable",
                            &final_path,
                            &error,
                        );
                        continue;
                    }
                };

            if let Some(deleted) = deleted_by_shard.get(&shard_key) {
                for (key, reason) in deleted {
                    let should_remove = match reason {
                        DeletionReason::Missing => {
                            source_is_deleted(&key.path.to_path_buf(), &self.scan_roots)
                        }
                        DeletionReason::Invalidated(expected) => merged_entries
                            .get(key)
                            .is_some_and(|entry| entry.fingerprint == *expected),
                    };
                    if should_remove {
                        merged_entries.remove(key);
                    }
                }
            }
            if let Some(held) = pending_by_shard.get(&shard_key) {
                for key in held {
                    if let Some(entry) = pending
                        .roots
                        .get(&root)
                        .and_then(|held| held.entries.get(key))
                    {
                        let entry = merge_generations(entry.clone(), merged_entries.remove(key));
                        merged_entries.insert(key.clone(), entry);
                    }
                }
            }
            if let Some(dirty) = dirty_by_shard.get(&shard_key) {
                for key in dirty {
                    if let Some(entry) = self.entries.get(key) {
                        let mut entry = entry.clone();
                        // Another process holding the lock before us may have
                        // stored history for this same path that our in-memory
                        // entry never saw. Union it in rather than replacing
                        // wholesale — see `absorb_retained_history`.
                        if let Some(stored) = merged_entries.remove(key) {
                            entry.absorb_retained_history(&stored);
                        }
                        merged_entries.insert(key.clone(), entry);
                    }
                }
            }

            let mut entries: Vec<CachedSourceEntry> = merged_entries.into_values().collect();
            entries.sort_by_key(|left| left.path.to_path_buf());
            match write_shard_with_limit(&final_path, identity, &entries, max_shard_bytes) {
                Ok(()) => {
                    successful_shards.insert(shard_key);
                }
                Err(error) => {
                    warn_cache_failure_once(
                        "source message cache shard could not be saved; future scans may remain cold",
                        &final_path,
                        &error,
                    );
                }
            }
        }

        pending.forget(&root, |key, _| successful_shards.contains(&key.shard()));
        self.keep_unsaved_keys(&root, &mut pending, |key| {
            !successful_shards.contains(&key.shard())
        });
        self.dirty_keys
            .retain(|key| !successful_shards.contains(&key.shard()));
        self.deleted_keys
            .retain(|key, _| !successful_shards.contains(&key.shard()));
        self.rewrite_shards
            .retain(|shard| !successful_shards.contains(shard));
        self.dirty = !(self.dirty_keys.is_empty()
            && self.deleted_keys.is_empty()
            && self.rewrite_shards.is_empty());
    }

    /// Moves the dirty entries whose shard nothing forces out of this save
    /// into the pending store.
    fn defer_appends(&mut self, root: &Path, pending: &mut PendingWrites) {
        let written: HashSet<CacheShardKey> = self
            .urgent_keys
            .iter()
            .chain(self.deleted_keys.keys())
            .map(CacheKey::shard)
            .chain(self.rewrite_shards.iter().cloned())
            .collect();
        let held: Vec<CacheKey> = self
            .dirty_keys
            .iter()
            .filter(|key| !written.contains(&key.shard()))
            .cloned()
            .collect();
        if held.is_empty() || !pending.ensure_flusher() {
            return;
        }
        for key in held {
            self.dirty_keys.remove(&key);
            if let Some(entry) = self.entries.get(&key) {
                pending.hold(root, key, entry.clone());
            }
        }
    }

    /// Keeps what a tick's failed save could not write, for the next try. Any
    /// other save can hold the whole history, which must not stay in memory
    /// while the folder cannot be written; the next scan parses it again.
    fn keep_unsaved(&mut self, root: &Path, pending: &mut PendingWrites) {
        self.keep_unsaved_keys(root, pending, |_| true);
    }

    fn keep_unsaved_keys(
        &mut self,
        root: &Path,
        pending: &mut PendingWrites,
        unsaved: impl Fn(&CacheKey) -> bool,
    ) {
        // Only a tick's results are held: see `keep_unsaved`.
        if self.bounded_shards.is_none() {
            return;
        }
        let keys: Vec<&CacheKey> = self.dirty_keys.iter().filter(|key| unsaved(key)).collect();
        if keys.is_empty() || !pending.ensure_flusher() {
            return;
        }
        for key in keys {
            if let Some(entry) = self.entries.get(key) {
                pending.hold(root, key.clone(), entry.clone());
            }
        }
        if let Some(held) = pending.roots.get_mut(root) {
            held.write_due = true;
        }
    }
}

fn shard_filename(index: usize) -> String {
    format!("shard-{index:02x}.bin")
}

fn parse_shard_filename(filename: &std::ffi::OsStr) -> Option<usize> {
    let filename = filename.to_str()?;
    let encoded = filename.strip_prefix("shard-")?.strip_suffix(".bin")?;
    let index = usize::from_str_radix(encoded, 16).ok()?;
    (index < CACHE_SHARD_COUNT).then_some(index)
}

fn shard_path(root: &Path, key: &CacheShardKey) -> PathBuf {
    root.join(&key.namespace).join(shard_filename(key.index))
}

type RetainedShardRecords = HashMap<CacheKey, Vec<[u8; 32]>>;

#[derive(Debug, Clone)]
struct RetainedShardMemo {
    fingerprint: SourceFingerprint,
    records: Arc<RetainedShardRecords>,
}

static RETAINED_SHARD_MEMO: OnceLock<Mutex<HashMap<PathBuf, RetainedShardMemo>>> = OnceLock::new();
static RETAINED_SHARD_LOCKS: OnceLock<Box<[Mutex<()>]>> = OnceLock::new();

fn retained_shard_memo() -> &'static Mutex<HashMap<PathBuf, RetainedShardMemo>> {
    RETAINED_SHARD_MEMO.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Striped per-shard lock acquired before shard I/O in
/// `retained_state_change_token`. Serializes overlapping probes of the same
/// shard path (preventing duplicate decodes) while keeping the global
/// `RETAINED_SHARD_MEMO` lock free during disk I/O and deserialization.
///
/// Lock ordering invariant: a stripe lock is always acquired before
/// `retained_shard_memo()`, at most one stripe lock is held at a time, and
/// `retained_shard_memo()` is always a leaf lock.
fn retained_shard_lock(path: &Path) -> &'static Mutex<()> {
    let locks = RETAINED_SHARD_LOCKS.get_or_init(|| {
        (0..RETAINED_SHARD_LOCK_STRIPES)
            .map(|_| Mutex::new(()))
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut hasher);
    &locks[(hasher.finish() as usize) % locks.len()]
}

fn memoize_retained_shard(
    memo: &mut HashMap<PathBuf, RetainedShardMemo>,
    path: PathBuf,
    value: RetainedShardMemo,
) {
    if !memo.contains_key(&path) && memo.len() == RETAINED_SHARD_MEMO_MAX_ENTRIES {
        memo.clear();
    }
    memo.insert(path, value);
}

#[cfg(test)]
fn reset_retained_shard_decode_call_count() {
    RETAINED_SHARD_DECODE_CALLS.store(0, Ordering::SeqCst);
}

#[cfg(test)]
fn retained_shard_decode_call_count() -> usize {
    RETAINED_SHARD_DECODE_CALLS.load(Ordering::SeqCst)
}

/// Hash the retained Claude messages for the exact source paths in a scan.
///
/// This probe is deliberately read-only: it opens only the canonical Claude
/// shard files selected by the requested cache keys and never loads the cache,
/// enumerates directories, or creates a lock/cache directory. A missing,
/// stale, or unreadable shard contributes no retained messages.
pub(crate) fn retained_state_change_token(
    cache_root: Option<&Path>,
    source_paths: &[PathBuf],
) -> u64 {
    let identity = CacheIdentity::for_client(ClientId::Claude);
    let requested_keys: HashMap<CacheKey, u64> = source_paths
        .iter()
        .enumerate()
        .map(|(index, path)| (CacheKey::new(identity, path), index as u64))
        .collect();
    let shard_keys: HashSet<CacheShardKey> = requested_keys.keys().map(CacheKey::shard).collect();
    let mut record_digests: Vec<[u8; 32]> = Vec::new();

    if let Some(cache_root) = cache_root {
        let shard_root = cache_root.join(CACHE_SHARD_DIRNAME);
        for shard_key in shard_keys {
            let path = shard_path(&shard_root, &shard_key);
            let stripe_guard = retained_shard_lock(&path)
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let cached = {
                let Ok(memo) = retained_shard_memo().lock() else {
                    continue;
                };
                memo.get(&path)
                    .map(|entry| (entry.fingerprint.clone(), Arc::clone(&entry.records)))
            };
            let fingerprint = SourceFingerprint::check_path_samples_only(
                &path,
                cached.as_ref().map(|(fp, _)| fp),
            );
            let records = match fingerprint {
                Some(FingerprintStatus::Unchanged) => {
                    let (_, cached_records) = cached.expect(
                        "check_path_samples_only returns Unchanged only when cached fingerprint is Some",
                    );
                    cached_records
                }
                Some(FingerprintStatus::Changed(fingerprint)) => {
                    #[cfg(test)]
                    {
                        RETAINED_SHARD_DECODE_CALLS.fetch_add(1, Ordering::SeqCst);
                        ASSERT_MEMO_UNLOCKED_ON_DECODE.with(|check| {
                            if check.get() {
                                assert!(
                                    retained_shard_memo().try_lock().is_ok(),
                                    "RETAINED_SHARD_MEMO lock must not be held during shard I/O"
                                );
                            }
                        });
                    }
                    let shard_status = read_shard_with_limit_mode(
                        &path,
                        identity,
                        MAX_CACHE_SHARD_BYTES,
                        ClaudeCheckpointLoad::Skip,
                    );
                    match shard_status {
                        ShardReadStatus::Loaded(entries) => {
                            let mut records: RetainedShardRecords = HashMap::new();
                            for entry in entries {
                                let entry_key = CacheKey::from_entry(&entry);
                                // Current only: a pre-bump entry reaches no
                                // report until a re-parse moves this token.
                                if !entry.identity_is_current() || entry_key.shard() != shard_key {
                                    continue;
                                }
                                let retained_keys = entry.retained_keys;
                                let digests: Vec<[u8; 32]> = entry
                                    .messages
                                    .into_iter()
                                    .filter_map(|message| {
                                        let dedup_key = message.dedup_key.as_ref()?;
                                        if !retained_keys.contains(dedup_key) {
                                            return None;
                                        }
                                        let serialized =
                                            bincode::options().serialize(&message).ok()?;
                                        Some(Sha256::digest(serialized).into())
                                    })
                                    .collect();
                                if !digests.is_empty() {
                                    records.insert(entry_key, digests);
                                }
                            }
                            let records = Arc::new(records);
                            if let Ok(mut memo) = retained_shard_memo().lock() {
                                memoize_retained_shard(
                                    &mut memo,
                                    path.clone(),
                                    RetainedShardMemo {
                                        fingerprint,
                                        records: Arc::clone(&records),
                                    },
                                );
                            }
                            records
                        }
                        ShardReadStatus::Stale | ShardReadStatus::Invalid(_) => {
                            let empty = Arc::new(HashMap::new());
                            if let Ok(mut memo) = retained_shard_memo().lock() {
                                memoize_retained_shard(
                                    &mut memo,
                                    path.clone(),
                                    RetainedShardMemo {
                                        fingerprint,
                                        records: Arc::clone(&empty),
                                    },
                                );
                            }
                            empty
                        }
                        ShardReadStatus::Missing | ShardReadStatus::Unreadable(_) => {
                            if let Ok(mut memo) = retained_shard_memo().lock() {
                                memo.remove(&path);
                            }
                            continue;
                        }
                    }
                }
                None => {
                    if let Ok(mut memo) = retained_shard_memo().lock() {
                        memo.remove(&path);
                    }
                    continue;
                }
            };
            drop(stripe_guard);

            for (entry_key, message_digests) in records.iter() {
                let Some(source_index) = requested_keys.get(entry_key) else {
                    continue;
                };
                let mut path_hasher = Sha256::new();
                entry_key.path.update_digest(&mut path_hasher);
                let path_digest = path_hasher.finalize();
                for message_digest in message_digests {
                    let mut record_hasher = Sha256::new();
                    record_hasher.update(b"tokscale-retained-state-v1:record");
                    record_hasher.update(source_index.to_le_bytes());
                    record_hasher.update(path_digest);
                    record_hasher.update(message_digest);
                    record_digests.push(record_hasher.finalize().into());
                }
            }
        }
    }

    record_digests.sort_unstable();
    let mut hasher = Sha256::new();
    if record_digests.is_empty() {
        hasher.update(b"tokscale-retained-state-v1:empty");
    } else {
        hasher.update(b"tokscale-retained-state-v1:records");
        for digest in record_digests {
            hasher.update(digest);
        }
    }
    let digest = hasher.finalize();
    u64::from_le_bytes(
        digest[..8]
            .try_into()
            .expect("SHA-256 digest is at least 8 bytes"),
    )
}

enum ShardReadStatus {
    Missing,
    Stale,
    Invalid(String),
    /// The file could not be read. It may be intact, so it is never rewritten
    /// from what was (not) read.
    Unreadable(std::io::Error),
    Loaded(Vec<CachedSourceEntry>),
}

#[cfg(test)]
fn read_shard(path: &Path, identity: CacheIdentity) -> ShardReadStatus {
    read_shard_with_limit(path, identity, MAX_CACHE_SHARD_BYTES)
}

/// Rewrite every shard of `identity`'s namespace to an older parser version,
/// envelope and entries alike. Stands in for what an older build left behind.
///
/// Sweeps the namespace directory rather than deriving one shard from a source
/// path: the caller's spelling of that path need not match the one the scanner
/// stored, and on Windows it does not.
#[cfg(test)]
pub(crate) fn set_shard_parser_version_for_test(identity: CacheIdentity, parser_version: u32) {
    let dir = cache_shard_dir()
        .expect("a sandboxed cache root")
        .join(identity.namespace);
    let shards: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("the namespace directory the caller just populated")
        .filter_map(Result::ok)
        .filter(|entry| parse_shard_filename(&entry.file_name()).is_some())
        .map(|entry| entry.path())
        .collect();
    assert!(!shards.is_empty(), "no shard was written under {dir:?}");

    for path in shards {
        let file = File::open(&path).unwrap();
        let mut envelope: CachedShardEnvelope = bincode::options()
            .with_limit(MAX_CACHE_SHARD_BYTES)
            .deserialize_from(BufReader::new(file))
            .expect("a shard this build wrote");
        if envelope.format_version == CLAUDE_CACHE_FORMAT_VERSION {
            let mut entries: Vec<(CachedSourceEntry, Option<Vec<u8>>)> = bincode::options()
                .with_limit(MAX_CACHE_SHARD_BYTES)
                .deserialize(&envelope.payload)
                .expect("a payload this build wrote");
            for (entry, _) in entries.iter_mut() {
                entry.parser_version = parser_version;
            }
            envelope.payload = bincode::options().serialize(&entries).unwrap();
        } else {
            let mut entries: Vec<CachedSourceEntry> = bincode::options()
                .with_limit(MAX_CACHE_SHARD_BYTES)
                .deserialize(&envelope.payload)
                .expect("a payload this build wrote");
            for entry in entries.iter_mut() {
                entry.parser_version = parser_version;
            }
            envelope.payload = bincode::options().serialize(&entries).unwrap();
        }
        envelope.parser_version = parser_version;
        let mut writer = BufWriter::new(File::create(&path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &envelope)
            .unwrap();
        writer.flush().unwrap();
    }
}

#[derive(Clone, Copy)]
enum ClaudeCheckpointLoad {
    /// Keep raw checkpoint wire bytes for lazy decoding on transcript resume.
    LazyRaw,
    /// Skip checkpoint wire bytes without allocating (used by probes that only
    /// inspect messages and `retained_keys`).
    Skip,
}

struct SkipByteSeq;

impl<'de> Deserialize<'de> for SkipByteSeq {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = SkipByteSeq;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a byte sequence")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                while seq.next_element::<u8>()?.is_some() {}
                Ok(SkipByteSeq)
            }

            fn visit_bytes<E>(self, _value: &[u8]) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(SkipByteSeq)
            }

            fn visit_borrowed_bytes<E>(self, _value: &'de [u8]) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(SkipByteSeq)
            }
        }

        // bincode encodes Vec<u8> and &[u8] identically (length prefix + raw bytes),
        // so deserialize_bytes advances the slice cursor in O(1) without calling
        // next_element::<u8>() per byte.
        deserializer.deserialize_bytes(Visitor)
    }
}

/// A refused file, or a directory in the shard's place, stays that way: it is
/// treated as invalid, so the next save replaces it. Any other failure may
/// pass, and the file is left as it is.
fn shard_read_error(error: std::io::Error) -> ShardReadStatus {
    match error.kind() {
        std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::IsADirectory => {
            ShardReadStatus::Invalid(error.to_string())
        }
        _ => ShardReadStatus::Unreadable(error),
    }
}

fn read_shard_with_limit(
    path: &Path,
    identity: CacheIdentity,
    max_shard_bytes: u64,
) -> ShardReadStatus {
    read_shard_with_limit_mode(
        path,
        identity,
        max_shard_bytes,
        ClaudeCheckpointLoad::LazyRaw,
    )
}

fn read_shard_with_limit_mode(
    path: &Path,
    identity: CacheIdentity,
    max_shard_bytes: u64,
    checkpoint_load: ClaudeCheckpointLoad,
) -> ShardReadStatus {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return ShardReadStatus::Missing
        }
        Err(error) => return shard_read_error(error),
    };
    let metadata = match file.metadata() {
        Ok(metadata) => metadata,
        Err(error) => return shard_read_error(error),
    };
    if metadata.len() > max_shard_bytes {
        return ShardReadStatus::Invalid(format!(
            "{} bytes exceeds the {}-byte shard limit",
            metadata.len(),
            max_shard_bytes
        ));
    }

    let envelope: CachedShardEnvelope = match bincode::options()
        .with_limit(max_shard_bytes)
        .deserialize_from(BufReader::new(file))
    {
        Ok(envelope) => envelope,
        Err(error) => {
            return match *error {
                // A file that ends early is truncated, which is corruption.
                bincode::ErrorKind::Io(io) if io.kind() != std::io::ErrorKind::UnexpectedEof => {
                    shard_read_error(io)
                }
                other => ShardReadStatus::Invalid(other.to_string()),
            };
        }
    };
    if envelope.format_version == CLAUDE_CACHE_FORMAT_VERSION {
        if envelope.parser_namespace != ClientId::Claude.as_str()
            || envelope.parser_namespace != identity.namespace
        {
            return ShardReadStatus::Stale;
        }
        if envelope.parser_version != identity.parser_version
            && !parser_version_is_migratable(&envelope.parser_namespace, envelope.parser_version)
        {
            return ShardReadStatus::Stale;
        }
        // Keep raw wire bytes without decoding or integrity-verifying until
        // `resume_claude_source` actually needs them (or skip them altogether
        // for read-only retained-state probes). A checkpoint that later fails
        // to decode or verify still costs only the resume, never the entry.
        return match checkpoint_load {
            ClaudeCheckpointLoad::LazyRaw => match bincode::options()
                .with_limit(max_shard_bytes)
                .deserialize::<Vec<(CachedSourceEntry, Option<Vec<u8>>)>>(&envelope.payload)
            {
                Ok(entries) => ShardReadStatus::Loaded(
                    entries
                        .into_iter()
                        .map(|(entry, bytes)| entry.with_raw_claude_checkpoint(bytes))
                        .collect(),
                ),
                Err(error) => ShardReadStatus::Invalid(error.to_string()),
            },
            ClaudeCheckpointLoad::Skip => match bincode::options()
                .with_limit(max_shard_bytes)
                .deserialize::<Vec<(CachedSourceEntry, Option<SkipByteSeq>)>>(&envelope.payload)
            {
                Ok(entries) => {
                    ShardReadStatus::Loaded(entries.into_iter().map(|(entry, _)| entry).collect())
                }
                Err(error) => ShardReadStatus::Invalid(error.to_string()),
            },
        };
    }
    // A retaining namespace's older shard is decoded through its own layout
    // rather than dropped. Rejecting it here is what makes a format bump lose
    // the turns a compacting rewrite already took out of the source file.
    let migrating_format = envelope.format_version != CACHE_FORMAT_VERSION;
    if migrating_format
        && !format_version_is_migratable(&envelope.parser_namespace, envelope.format_version)
    {
        return ShardReadStatus::Stale;
    }
    if envelope.parser_namespace != identity.namespace {
        return ShardReadStatus::Stale;
    }
    // An older version of a retaining namespace is decoded rather than
    // dropped; each entry carries its own version, so the caller judges them
    // one at a time.
    if envelope.parser_version != identity.parser_version
        && !parser_version_is_migratable(&envelope.parser_namespace, envelope.parser_version)
    {
        return ShardReadStatus::Stale;
    }

    if migrating_format {
        return match bincode::options()
            .with_limit(max_shard_bytes)
            .deserialize::<Vec<format3::CachedSourceEntry>>(&envelope.payload)
        {
            Ok(entries) => {
                ShardReadStatus::Loaded(entries.into_iter().map(Into::into).collect())
            }
            Err(error) => ShardReadStatus::Invalid(error.to_string()),
        };
    }

    match bincode::options()
        .with_limit(max_shard_bytes)
        .deserialize(&envelope.payload)
    {
        Ok(entries) => ShardReadStatus::Loaded(entries),
        Err(error) => ShardReadStatus::Invalid(error.to_string()),
    }
}

fn write_shard_with_limit(
    final_path: &Path,
    identity: CacheIdentity,
    entries: &[CachedSourceEntry],
    max_shard_bytes: u64,
) -> std::io::Result<()> {
    let is_claude = identity.namespace == ClientId::Claude.as_str();
    let payload = if is_claude {
        let wire: Vec<(&CachedSourceEntry, Option<Cow<'_, [u8]>>)> = entries
            .iter()
            .map(|entry| {
                (
                    entry,
                    entry
                        .claude_checkpoint
                        .as_ref()
                        .and_then(StoredClaudeCheckpoint::wire_bytes),
                )
            })
            .collect();
        bincode::options()
            .with_limit(max_shard_bytes)
            .serialize(&wire)
    } else {
        bincode::options()
            .with_limit(max_shard_bytes)
            .serialize(entries)
    }
    .map_err(std::io::Error::other)?;
    let envelope = CachedShardEnvelope {
        format_version: if is_claude {
            CLAUDE_CACHE_FORMAT_VERSION
        } else {
            CACHE_FORMAT_VERSION
        },
        parser_namespace: identity.namespace.to_string(),
        parser_version: identity.parser_version,
        payload,
    };
    let parent = final_path
        .parent()
        .ok_or_else(|| std::io::Error::other("cache shard has no parent directory"))?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let tmp_path = parent.join(format!(
        ".{}.{}.{nanos:x}.tmp",
        final_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("source-message-cache"),
        std::process::id(),
    ));

    // INVARIANT: shard writes use atomic temp-file replacement. Never remove
    // the canonical shard before the replacement is completely serialized and
    // fsynced, or one failed large shard write could destroy its last good copy.
    // Only retaining namespaces (Claude) re-open and fsync the final path after
    // rename; non-retaining shards skip that second barrier.
    let write_result = (|| -> std::io::Result<()> {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::new(file);
        bincode::options()
            .with_limit(max_shard_bytes)
            .serialize_into(&mut writer, &envelope)
            .map_err(std::io::Error::other)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        crate::fs_atomic::replace_file(&tmp_path, final_path)?;
        if retained_history_key_filter(identity.namespace).is_some() {
            let final_file = OpenOptions::new().read(true).write(true).open(final_path)?;
            final_file.sync_all()?;
        }
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

fn read_sample_hash_with_buf(
    file: &mut File,
    offset: u64,
    len: usize,
    stack_buf: &mut [u8; FINGERPRINT_SAMPLE_BYTES],
) -> Option<FileSampleHash> {
    if len == 0 {
        return Some(FileSampleHash {
            offset,
            len: 0,
            hash: 0,
        });
    }

    file.seek(SeekFrom::Start(offset)).ok()?;
    let hash = if len <= stack_buf.len() {
        let slice = &mut stack_buf[..len];
        file.read_exact(slice).ok()?;
        hash_bytes(slice)
    } else {
        let mut heap_buf = vec![0_u8; len];
        file.read_exact(&mut heap_buf).ok()?;
        hash_bytes(&heap_buf)
    };

    Some(FileSampleHash {
        offset,
        len: len as u64,
        hash,
    })
}

#[cfg(test)]
thread_local! {
    static SAMPLE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn compute_sample_hashes(path: &Path, size: u64) -> Option<Vec<FileSampleHash>> {
    #[cfg(test)]
    SAMPLE_READS.set(SAMPLE_READS.get() + 1);
    if size == 0 {
        return Some(Vec::new());
    }

    let mut file = File::open(path).ok()?;
    let offsets = sample_offsets(size);
    let mut stack_buf = [0_u8; FINGERPRINT_SAMPLE_BYTES];
    offsets
        .into_iter()
        .map(|(offset, len)| read_sample_hash_with_buf(&mut file, offset, len, &mut stack_buf))
        .collect()
}

/// Whether the bytes `samples` were taken from still read the same.
fn samples_still_match(path: &Path, samples: &[FileSampleHash]) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut buffer = [0_u8; FINGERPRINT_SAMPLE_BYTES];
    samples.iter().all(|sample| {
        read_sample_hash_with_buf(&mut file, sample.offset, sample.len as usize, &mut buffer)
            .as_ref()
            == Some(sample)
    })
}

fn sample_offsets(size: u64) -> Vec<(u64, usize)> {
    let sample_len = size.min(FINGERPRINT_SAMPLE_BYTES as u64) as usize;
    if sample_len == 0 {
        return Vec::new();
    }

    let max_offset = size.saturating_sub(sample_len as u64);
    let mut offsets = if max_offset == 0 {
        vec![0]
    } else {
        vec![
            0,
            max_offset / 4,
            max_offset / 2,
            max_offset.saturating_mul(3) / 4,
            max_offset,
        ]
    };
    offsets.sort_unstable();
    offsets.dedup();
    offsets.truncate(FINGERPRINT_SAMPLE_POINTS);
    offsets
        .into_iter()
        .map(|offset| (offset, sample_len))
        .collect()
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Whether a fingerprint carries a whole-file `content_hash`.
///
/// Validation uses size + mtime + samples ([`primary_fingerprint_matches`] and
/// [`related_fingerprint_metadata_matches`]) for every source. Only Codex reads
/// `content_hash` for incremental resume;
/// generic parsers and SQLite sources store a zero sentinel so changed or cold
/// files do not pay for a second whole-file hash that cannot affect parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContentHashMode {
    Full,
    SamplesOnly,
}

fn file_fingerprint_parts(
    path: &Path,
    mode: ContentHashMode,
) -> Option<(u64, u64, Vec<FileSampleHash>, [u8; 32])> {
    let metadata = path.metadata().ok()?;
    let size = metadata.len();
    let modified_ns = metadata
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos() as u64;
    let sample_hashes = compute_sample_hashes(path, size)?;
    let content_hash = match mode {
        ContentHashMode::Full => hash_prefix(path, size)?,
        ContentHashMode::SamplesOnly => [0_u8; 32],
    };
    Some((size, modified_ns, sample_hashes, content_hash))
}

pub(crate) fn append_path_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = OsString::from(path.as_os_str());
    os.push(suffix);
    PathBuf::from(os)
}

/// Compatibility wrapper for the local live-tail mtime probe.
pub(crate) fn jcode_journal_path(path: &Path) -> PathBuf {
    crate::sessions::jcode::jcode_journal_path(path)
}

fn hash_prefix(path: &Path, len: u64) -> Option<[u8; 32]> {
    #[cfg(test)]
    FULL_HASH_CALLS.with(|calls| calls.set(calls.get() + 1));

    let mut file = File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut remaining = len;
    let mut buffer = [0_u8; HASH_BUFFER_BYTES];

    while remaining > 0 {
        let bytes_to_read = remaining.min(HASH_BUFFER_BYTES as u64) as usize;
        let read = file.read(&mut buffer[..bytes_to_read]).ok()?;
        if read == 0 {
            return None;
        }
        hasher.update(&buffer[..read]);
        remaining -= read as u64;
    }

    Some(hasher.finalize().into())
}

#[cfg(test)]
fn full_hash_call_count() -> usize {
    FULL_HASH_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn build_codex_incremental_cache(
    path: &Path,
    consumed_offset: u64,
    state: CodexParseState,
) -> Option<CodexIncrementalCache> {
    let ends_with_newline = consumed_offset == 0 || file_ends_with_newline(path, consumed_offset);
    if !ends_with_newline {
        return None;
    }

    Some(CodexIncrementalCache {
        state,
        consumed_offset,
        ends_with_newline,
        prefix_hash: hash_prefix(path, consumed_offset)?,
    })
}

/// Build Codex incremental state when the caller already hashed the complete
/// consumed prefix. Full-file Codex fingerprints are also the prefix hash when
/// `consumed_offset` equals the current file size, so accepting that digest
/// avoids a second read of the transcript.
pub(crate) fn build_codex_incremental_cache_with_prefix_hash(
    path: &Path,
    consumed_offset: u64,
    state: CodexParseState,
    prefix_hash: [u8; 32],
) -> Option<CodexIncrementalCache> {
    let ends_with_newline = consumed_offset == 0 || file_ends_with_newline(path, consumed_offset);
    if !ends_with_newline {
        return None;
    }

    Some(CodexIncrementalCache {
        state,
        consumed_offset,
        ends_with_newline,
        prefix_hash,
    })
}

fn file_ends_with_newline(path: &Path, size: u64) -> bool {
    if size == 0 {
        return true;
    }

    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(_) => return false,
    };
    if file.seek(SeekFrom::Start(size.saturating_sub(1))).is_err() {
        return false;
    }

    let mut byte = [0_u8; 1];
    file.read_exact(&mut byte).is_ok() && byte[0] == b'\n'
}

pub(crate) fn codex_prefix_matches(path: &Path, cached: &CodexIncrementalCache) -> bool {
    if cached.consumed_offset > 0 && !cached.ends_with_newline {
        return false;
    }

    match hash_prefix(path, cached.consumed_offset) {
        Some(prefix_hash) => prefix_hash == cached.prefix_hash,
        None => false,
    }
}

pub(crate) fn codex_cache_entry_matches_fingerprint(
    cached: &CachedSourceEntry,
    fingerprint: &SourceFingerprint,
) -> bool {
    let Some(codex_incremental) = cached.codex_incremental.as_ref() else {
        return false;
    };

    codex_incremental.consumed_offset == fingerprint.size
        && codex_incremental.ends_with_newline
        && codex_incremental.prefix_hash == fingerprint.content_hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TokenBreakdown;
    use std::io::Write;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use tempfile::{NamedTempFile, TempDir};

    #[test]
    fn from_roo_path_invalidates_on_history_only_change() {
        // parse_roo_kilo_file reads model/agent from the sibling
        // api_conversation_history.json, so a history-only rewrite (ui_messages
        // byte-identical) must change the fingerprint or the cache serves stale
        // model/agent/pricing.
        let dir = TempDir::new().unwrap();
        let ui = dir.path().join("ui_messages.json");
        std::fs::write(&ui, b"[]").unwrap();
        let history = dir.path().join("api_conversation_history.json");
        std::fs::write(&history, b"<model>claude-sonnet-4</model>").unwrap();

        let roo_before = SourceFingerprint::from_roo_path(&ui).unwrap();
        let plain_before = SourceFingerprint::from_path(&ui).unwrap();

        // Rewrite the history only; leave ui_messages.json byte-identical.
        std::fs::write(&history, b"<model>claude-opus-4</model>").unwrap();

        let roo_after = SourceFingerprint::from_roo_path(&ui).unwrap();
        let plain_after = SourceFingerprint::from_path(&ui).unwrap();

        assert_ne!(
            roo_before, roo_after,
            "a history-only change must alter the roo fingerprint"
        );
        assert_eq!(
            plain_before, plain_after,
            "from_path ignores the history sibling (control)"
        );
    }

    fn restore_env_var(key: &str, value: Option<impl AsRef<std::ffi::OsStr>>) {
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    /// Pin every env var the cache resolvers consult so the test stays
    /// inside `temp_home`. CI runners can leak `XDG_CONFIG_HOME` /
    /// `XDG_CACHE_HOME` from the host, which would resolve cache shards outside
    /// the sandbox. `dirs::config_dir()` uses Windows Known Folders instead of
    /// HOME/XDG, so `TOKSCALE_CONFIG_DIR` must also be pinned explicitly there.
    /// Returns the previous values so the caller can restore.
    fn sandbox_cache_env(
        temp_home: &std::path::Path,
    ) -> (
        Option<std::ffi::OsString>,
        Option<std::ffi::OsString>,
        Option<std::ffi::OsString>,
        Option<std::ffi::OsString>,
    ) {
        let prev_home = std::env::var_os("HOME");
        let prev_xdg_config = std::env::var_os("XDG_CONFIG_HOME");
        let prev_xdg_cache = std::env::var_os("XDG_CACHE_HOME");
        let prev_override = std::env::var_os("TOKSCALE_CONFIG_DIR");
        unsafe {
            std::env::set_var("HOME", temp_home);
            std::env::set_var("XDG_CONFIG_HOME", temp_home.join(".config"));
            std::env::set_var("XDG_CACHE_HOME", temp_home.join(".cache"));
            std::env::set_var("TOKSCALE_CONFIG_DIR", temp_home);
        }
        (prev_home, prev_xdg_config, prev_xdg_cache, prev_override)
    }

    fn restore_cache_env(
        prev: (
            Option<std::ffi::OsString>,
            Option<std::ffi::OsString>,
            Option<std::ffi::OsString>,
            Option<std::ffi::OsString>,
        ),
    ) {
        restore_env_var("HOME", prev.0);
        restore_env_var("XDG_CONFIG_HOME", prev.1);
        restore_env_var("XDG_CACHE_HOME", prev.2);
        restore_env_var("TOKSCALE_CONFIG_DIR", prev.3);
    }

    fn write_temp_file(content: &[u8]) -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(content).unwrap();
        file.flush().unwrap();
        file
    }

    fn test_entry(identity: CacheIdentity, path: &Path, session_id: &str) -> CachedSourceEntry {
        CachedSourceEntry::new(
            identity,
            path,
            SourceFingerprint::from_path(path).unwrap(),
            vec![UnifiedMessage::new(
                identity.namespace,
                "gpt-5",
                "provider",
                session_id,
                1,
                TokenBreakdown {
                    input: 1,
                    output: 2,
                    cache_read: 3,
                    cache_write: 0,
                    reasoning: 0,
                    cache_write_1h: 0,
                },
                0.0,
            )],
            Vec::new(),
            None,
        )
    }

    fn claude_checkpointed_entry(dir: &TempDir) -> CachedSourceEntry {
        let source = dir.path().join("session.jsonl");
        std::fs::write(
            &source,
            r#"{"type":"assistant","timestamp":"2026-10-01T10:00:01.000Z","requestId":"req_a","message":{"id":"msg_a","model":"claude-sonnet-4-5","usage":{"input_tokens":3,"output_tokens":1}}}
"#,
        )
        .unwrap();
        let parsed = crate::sessions::claudecode::parse_claude_file_with_checkpoint(&source, None);
        // Checkpoints exist only on macOS arm64; elsewhere the entry is the
        // same, without one.
        assert_eq!(
            parsed.checkpoint.is_some(),
            crate::sessions::claudecode::CLAUDE_CHECKPOINTS
        );
        CachedSourceEntry::new(
            CacheIdentity::for_client(ClientId::Claude),
            &source,
            SourceFingerprint::from_path(&source).unwrap(),
            parsed.messages,
            Vec::new(),
            None,
        )
        .with_claude_checkpoint(parsed.checkpoint)
    }

    fn read_envelope(shard: &Path) -> CachedShardEnvelope {
        bincode::options()
            .deserialize_from(BufReader::new(File::open(shard).unwrap()))
            .unwrap()
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    #[serial_test::serial]
    fn test_claude_envelope_round_trips_the_checkpoint_and_is_distinct() {
        let dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let entry = claude_checkpointed_entry(&dir);
        let shard = dir.path().join("shard.bin");
        write_shard_with_limit(
            &shard,
            identity,
            std::slice::from_ref(&entry),
            MAX_CACHE_SHARD_BYTES,
        )
        .unwrap();

        let envelope = read_envelope(&shard);
        assert_eq!(envelope.format_version, CLAUDE_CACHE_FORMAT_VERSION);
        assert_eq!(CACHE_FORMAT_VERSION, 4, "the generic format does not move");
        let ShardReadStatus::Loaded(entries) = read_shard(&shard, identity) else {
            panic!("a Claude envelope loads");
        };
        assert_eq!(entries.len(), 1);
        assert!(matches!(
            entries[0].claude_checkpoint,
            Some(StoredClaudeCheckpoint::Raw(_))
        ));
        assert_eq!(
            entries[0].decode_claude_checkpoint().as_deref(),
            entry.decode_claude_checkpoint().as_deref()
        );
        assert!(entries[0].decode_claude_checkpoint().is_some());
        assert_eq!(entries[0].messages, entry.messages);

        // Another namespace keeps the generic format.
        let other = CacheIdentity::for_client(ClientId::Codex);
        let other_shard = dir.path().join("other.bin");
        let other_entry = test_entry(other, &dir.path().join("session.jsonl"), "s");
        write_shard_with_limit(&other_shard, other, &[other_entry], MAX_CACHE_SHARD_BYTES).unwrap();
        assert_eq!(
            read_envelope(&other_shard).format_version,
            CACHE_FORMAT_VERSION
        );
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    #[serial_test::serial]
    fn test_claude_checkpoint_bytes_that_fail_to_decode_cost_only_the_checkpoint() {
        let dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let entry = claude_checkpointed_entry(&dir);
        let shard = dir.path().join("shard.bin");
        let good = entry.decode_claude_checkpoint().unwrap().encode().unwrap();

        let mut corrupted_cp = entry.decode_claude_checkpoint().unwrap().into_owned();
        corrupted_cp.corrupt_state_for_test();
        let mut other_layout = good.clone();
        other_layout[0] ^= 0xff;
        let mut truncated = good.clone();
        truncated.truncate(good.len() / 2);
        let state_mutated = corrupted_cp.encode().unwrap();

        for (case, bytes) in [
            ("a valid-looking mutation of parser state", state_mutated),
            ("a future wire version", other_layout),
            ("truncated bytes", truncated),
        ] {
            let payload = bincode::options()
                .serialize(&vec![(&entry, Some(bytes))])
                .unwrap();
            let envelope = CachedShardEnvelope {
                format_version: CLAUDE_CACHE_FORMAT_VERSION,
                parser_namespace: identity.namespace.to_string(),
                parser_version: identity.parser_version,
                payload,
            };
            std::fs::write(&shard, bincode::options().serialize(&envelope).unwrap()).unwrap();
            reset_claude_checkpoint_decode_call_count();
            let ShardReadStatus::Loaded(entries) = read_shard(&shard, identity) else {
                panic!("{case}: the entry still loads");
            };
            assert_eq!(
                claude_checkpoint_decode_call_count(),
                0,
                "{case}: read_shard must not eagerly decode checkpoint bytes"
            );
            assert!(entries[0].decode_claude_checkpoint().is_none(), "{case}");
            assert_eq!(
                claude_checkpoint_decode_call_count(),
                1,
                "{case}: lazy decode runs once on demand"
            );
            assert_eq!(entries[0].messages, entry.messages, "{case}");
        }
    }

    #[test]
    fn test_claude_shard_at_the_shared_format_loads_without_a_checkpoint() {
        let dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let entry = claude_checkpointed_entry(&dir);
        // The layout every Claude shard had before the envelope: the entries
        // alone, at CACHE_FORMAT_VERSION.
        let envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: identity.namespace.to_string(),
            parser_version: identity.parser_version,
            payload: bincode::options().serialize(&vec![&entry]).unwrap(),
        };
        let shard = dir.path().join("shard.bin");
        std::fs::write(&shard, bincode::options().serialize(&envelope).unwrap()).unwrap();

        let ShardReadStatus::Loaded(entries) = read_shard(&shard, identity) else {
            panic!("a format-{CACHE_FORMAT_VERSION} Claude shard still loads");
        };
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].messages, entry.messages);
        // On macOS arm64 `entry` carries a checkpoint; the format-4 payload
        // must not, because `claude_checkpoint` is `#[serde(skip)]`.
        assert!(entries[0].claude_checkpoint.is_none());
    }

    #[test]
    fn test_claude_envelope_read_by_another_namespace_is_stale() {
        let dir = TempDir::new().unwrap();
        let entry = claude_checkpointed_entry(&dir);
        let shard = dir.path().join("shard.bin");
        write_shard_with_limit(
            &shard,
            CacheIdentity::for_client(ClientId::Claude),
            &[entry],
            MAX_CACHE_SHARD_BYTES,
        )
        .unwrap();
        let other = CacheIdentity::for_client(ClientId::Codex);
        let mut foreign = read_envelope(&shard);
        foreign.parser_namespace = other.namespace.to_string();
        foreign.parser_version = other.parser_version;
        std::fs::write(&shard, bincode::options().serialize(&foreign).unwrap()).unwrap();
        assert!(matches!(read_shard(&shard, other), ShardReadStatus::Stale));
    }

    fn keyed_message(namespace: &str, session_id: &str, dedup_key: &str) -> UnifiedMessage {
        UnifiedMessage::new_with_dedup(
            namespace,
            "claude-3-5-sonnet",
            "anthropic",
            session_id,
            1,
            TokenBreakdown {
                input: 1,
                output: 2,
                ..Default::default()
            },
            0.0,
            Some(dedup_key.to_string()),
        )
    }

    fn entry_with_messages(
        identity: CacheIdentity,
        path: &Path,
        messages: Vec<UnifiedMessage>,
    ) -> CachedSourceEntry {
        CachedSourceEntry::new(
            identity,
            path,
            SourceFingerprint::from_path(path).unwrap(),
            messages,
            Vec::new(),
            None,
        )
    }

    fn write_sources_in_distinct_shards(
        dir: &TempDir,
        identity: CacheIdentity,
    ) -> (PathBuf, PathBuf) {
        let first = dir.path().join("source-0.jsonl");
        std::fs::write(&first, b"source-0\n").unwrap();
        let first_shard = CacheKey::new(identity, &first).shard();

        for index in 1..=CACHE_SHARD_COUNT * 2 {
            let candidate = dir.path().join(format!("source-{index}.jsonl"));
            std::fs::write(&candidate, format!("source-{index}\n")).unwrap();
            if CacheKey::new(identity, &candidate).shard() != first_shard {
                return (first, candidate);
            }
        }

        panic!("failed to find paths in distinct cache shards");
    }

    fn write_sources_in_same_shard(dir: &TempDir, identity: CacheIdentity) -> (PathBuf, PathBuf) {
        let mut paths_by_shard = HashMap::new();
        for index in 0..=CACHE_SHARD_COUNT * 4 {
            let candidate = dir.path().join(format!("source-{index}.jsonl"));
            std::fs::write(&candidate, format!("source-{index}\n")).unwrap();
            let shard = CacheKey::new(identity, &candidate).shard();
            if let Some(first) = paths_by_shard.insert(shard, candidate.clone()) {
                return (first, candidate);
            }
        }

        panic!("failed to find paths in the same cache shard");
    }

    #[test]
    #[serial_test::serial]
    fn test_retained_state_change_token_tracks_only_report_visible_claude_state() {
        reset_retained_shard_decode_call_count();
        let source_dir = TempDir::new().unwrap();
        let cache_root = TempDir::new().unwrap();
        let live_cache_root = TempDir::new().unwrap();
        let source = source_dir.path().join("session.jsonl");
        std::fs::write(&source, b"source\n").unwrap();
        let source_metadata = std::fs::metadata(&source).unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let dedup_key = "message:req";
        let mut retained_entry = entry_with_messages(
            identity,
            &source,
            vec![keyed_message("claude", "session", dedup_key)],
        );
        retained_entry.retained_keys.insert(dedup_key.to_string());

        let empty =
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source));
        let mut cache = SourceMessageCache::load_from_root(Some(cache_root.path()));
        cache.insert(retained_entry.clone());
        cache.save_if_dirty();
        let retained =
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source));
        assert_ne!(retained, empty);
        assert_eq!(
            retained_shard_decode_call_count(),
            1,
            "the first observation must decode the selected shard once"
        );
        assert_eq!(
            retained,
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source)),
            "unchanged retained state must be stable"
        );
        assert_eq!(
            retained_shard_decode_call_count(),
            1,
            "an unchanged repeated probe must reuse the compact memo"
        );

        let mut live_entry = retained_entry.clone();
        live_entry.retained_keys.clear();
        let live_before = retained_state_change_token(
            Some(live_cache_root.path()),
            std::slice::from_ref(&source),
        );
        let mut live_cache = SourceMessageCache::load_from_root(Some(live_cache_root.path()));
        live_cache.insert(live_entry);
        live_cache.save_if_dirty();
        assert_eq!(
            live_before,
            retained_state_change_token(
                Some(live_cache_root.path()),
                std::slice::from_ref(&source),
            ),
            "live-only cache creation must not change the retained-state token"
        );

        let shard_root = cache_root.path().join(CACHE_SHARD_DIRNAME);
        let shard_path = shard_path(&shard_root, &CacheKey::new(identity, &source).shard());
        let before_delete = retained_shard_decode_call_count();
        std::fs::remove_file(&shard_path).unwrap();
        assert_ne!(
            retained,
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source)),
            "deleting the requested shard must retire its retained state"
        );
        assert_eq!(
            retained_shard_decode_call_count(),
            before_delete,
            "a deleted shard has no readable fingerprint to decode"
        );

        cache.insert(retained_entry.clone());
        cache.save_if_dirty();
        let before_corrupt = retained_shard_decode_call_count();
        std::fs::write(&shard_path, b"corrupt").unwrap();
        assert_ne!(
            retained,
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source)),
            "a corrupt requested shard must retire its retained state"
        );
        assert_eq!(
            retained_shard_decode_call_count(),
            before_corrupt + 1,
            "a changed corrupt shard is decoded once before its empty memo is reused"
        );

        cache.insert(retained_entry.clone());
        cache.save_if_dirty();
        let mut replacement = retained_entry;
        replacement.messages[0].tokens.output = 99;
        cache.insert(replacement);
        cache.save_if_dirty();
        let before_replacement = retained_shard_decode_call_count();
        assert_ne!(
            retained,
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source)),
            "a changed retained message must change the token"
        );
        assert_eq!(
            retained_shard_decode_call_count(),
            before_replacement + 1,
            "a valid replacement must decode once after its fingerprint changes"
        );
        let source_metadata_after = std::fs::metadata(&source).unwrap();
        assert_eq!(source_metadata.len(), source_metadata_after.len());
        assert_eq!(
            source_metadata.modified().unwrap(),
            source_metadata_after.modified().unwrap()
        );

        let other_source = source_dir.path().join("other-session.jsonl");
        std::fs::write(&other_source, b"other source\n").unwrap();
        let shared_key = "shared:req";
        let mut first = entry_with_messages(
            identity,
            &source,
            vec![keyed_message("claude", "first", shared_key)],
        );
        first.messages[0].tokens.output = 50;
        first.retained_keys.insert(shared_key.to_string());
        let mut second = entry_with_messages(
            identity,
            &other_source,
            vec![keyed_message("claude", "second", shared_key)],
        );
        second.messages[0].tokens.output = 999;
        second.retained_keys.insert(shared_key.to_string());
        let association_root = TempDir::new().unwrap();
        let mut association_cache =
            SourceMessageCache::load_from_root(Some(association_root.path()));
        association_cache.insert(first.clone());
        association_cache.insert(second.clone());
        association_cache.save_if_dirty();
        let paths = [source.clone(), other_source];
        let association_before = retained_state_change_token(Some(association_root.path()), &paths);

        std::mem::swap(&mut first.messages, &mut second.messages);
        association_cache.insert(first);
        association_cache.insert(second);
        association_cache.save_if_dirty();
        assert_ne!(
            association_before,
            retained_state_change_token(Some(association_root.path()), &paths),
            "moving unequal retained copies between ordered sources must change the token"
        );
    }

    #[test]
    #[serial_test::serial]
    fn test_retained_state_change_token_serializes_overlapping_shard_decodes() {
        reset_retained_shard_decode_call_count();
        let source_dir = TempDir::new().unwrap();
        let cache_root = TempDir::new().unwrap();
        let source = source_dir.path().join("session.jsonl");
        std::fs::write(&source, b"source\n").unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let dedup_key = "message:req";
        let mut retained_entry = entry_with_messages(
            identity,
            &source,
            vec![keyed_message("claude", "session", dedup_key)],
        );
        retained_entry.retained_keys.insert(dedup_key.to_string());

        let mut cache = SourceMessageCache::load_from_root(Some(cache_root.path()));
        cache.insert(retained_entry.clone());
        cache.save_if_dirty();

        let run_overlapping = |root: &Path, source: &Path| {
            let barrier = Arc::new(Barrier::new(3));
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let barrier = Arc::clone(&barrier);
                    let root = root.to_path_buf();
                    let source = source.to_path_buf();
                    thread::spawn(move || {
                        barrier.wait();
                        retained_state_change_token(Some(root.as_path()), &[source])
                    })
                })
                .collect();
            barrier.wait();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect::<Vec<_>>()
        };

        let first_tokens = run_overlapping(cache_root.path(), &source);
        assert_eq!(first_tokens[0], first_tokens[1]);
        assert_eq!(retained_shard_decode_call_count(), 1);

        let mut replacement = retained_entry;
        replacement.messages[0].tokens.output = 999_999;
        cache.insert(replacement);
        cache.save_if_dirty();

        let changed_tokens = run_overlapping(cache_root.path(), &source);
        assert_ne!(first_tokens[0], changed_tokens[0]);
        assert_eq!(changed_tokens[0], changed_tokens[1]);
        assert_eq!(retained_shard_decode_call_count(), 2);

        assert_eq!(
            changed_tokens[0],
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source))
        );
        assert_eq!(retained_shard_decode_call_count(), 2);
    }

    #[test]
    fn test_retained_shard_memo_clears_at_capacity() {
        let source = NamedTempFile::new().unwrap();
        let fingerprint = SourceFingerprint::from_path_samples_only(source.path()).unwrap();
        let value = RetainedShardMemo {
            fingerprint,
            records: Arc::new(HashMap::new()),
        };
        let mut memo = HashMap::new();

        for index in 0..RETAINED_SHARD_MEMO_MAX_ENTRIES {
            memoize_retained_shard(
                &mut memo,
                PathBuf::from(format!("shard-{index}")),
                value.clone(),
            );
        }
        assert_eq!(memo.len(), RETAINED_SHARD_MEMO_MAX_ENTRIES);

        memoize_retained_shard(&mut memo, PathBuf::from("overflow"), value);
        assert_eq!(memo.len(), 1);
    }

    #[test]
    #[serial_test::serial]
    fn test_retained_state_change_token_skips_checkpoint_decode_and_releases_global_mutex_during_io(
    ) {
        reset_retained_shard_decode_call_count();
        reset_claude_checkpoint_decode_call_count();
        let source_dir = TempDir::new().unwrap();
        let cache_root = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let mut entry = claude_checkpointed_entry(&source_dir);
        let source = entry.path.to_path_buf();
        let retained_key = "retained:req_skip_cp".to_string();
        entry
            .messages
            .push(keyed_message("claude", "session", &retained_key));
        entry.retained_keys.insert(retained_key);

        let mut cache = SourceMessageCache::load_from_root(Some(cache_root.path()));
        cache.insert(entry);
        cache.save_if_dirty();

        ASSERT_MEMO_UNLOCKED_ON_DECODE.with(|flag| flag.set(true));
        let token_cold =
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source));
        let token_warm =
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source));
        ASSERT_MEMO_UNLOCKED_ON_DECODE.with(|flag| flag.set(false));

        assert_eq!(token_cold, token_warm);
        assert_eq!(retained_shard_decode_call_count(), 1);
        assert_eq!(
            claude_checkpoint_decode_call_count(),
            0,
            "retained_state_change_token must skip checkpoint decoding"
        );

        let shard_root = cache_root.path().join(CACHE_SHARD_DIRNAME);
        let path = shard_path(&shard_root, &CacheKey::new(identity, &source).shard());
        let first_ptr = {
            let memo = retained_shard_memo().lock().unwrap();
            Arc::as_ptr(&memo.get(&path).unwrap().records)
        };
        assert_eq!(
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source)),
            token_cold
        );
        let second_ptr = {
            let memo = retained_shard_memo().lock().unwrap();
            Arc::as_ptr(&memo.get(&path).unwrap().records)
        };
        assert_eq!(
            first_ptr, second_ptr,
            "warm hit reuses the same Arc<HashMap> without replacing or cloning it"
        );

        retained_shard_memo().lock().unwrap().clear();
        let token_recomputed =
            retained_state_change_token(Some(cache_root.path()), std::slice::from_ref(&source));
        assert_eq!(token_recomputed, token_cold);
        assert_eq!(claude_checkpoint_decode_call_count(), 0);
    }

    fn cache_shard_path(identity: CacheIdentity, path: &Path) -> PathBuf {
        let root = cache_shard_dir().unwrap();
        shard_path(&root, &CacheKey::new(identity, path).shard())
    }

    #[test]
    #[serial_test::serial]
    fn test_resolved_root_survives_fail_soft_load_without_live_fallback() {
        let profile_a = TempDir::new().unwrap();
        let profile_b = TempDir::new().unwrap();
        let captured_root = profile_a.path().join("cache");
        std::fs::create_dir_all(&captured_root).unwrap();
        std::fs::write(
            captured_root.join(CACHE_SHARD_DIRNAME),
            b"not a directory\n",
        )
        .unwrap();

        let prev_env = sandbox_cache_env(profile_a.path());
        let mut cache = SourceMessageCache::load_from_root(Some(&captured_root));
        let retained_root = cache.cache_root.clone();
        let retained_resolved_flag = cache.cache_root_is_resolved;

        unsafe {
            std::env::set_var("TOKSCALE_CONFIG_DIR", profile_b.path());
        }
        cache.dirty = true;
        cache.save_if_dirty();
        let live_cache_created = profile_b.path().join("cache").exists();
        restore_cache_env(prev_env);

        assert_eq!(retained_root.as_deref(), Some(captured_root.as_path()));
        assert!(
            retained_resolved_flag,
            "a failed resolved-root load must retain resolved ownership"
        );
        assert!(
            !live_cache_created,
            "a dirty save must not fall back to the live profile after a resolved-root load fails"
        );
    }

    #[test]
    fn test_codex_prefix_matches_appended_file() {
        let file = write_temp_file(b"line-1\nline-2\n");
        let fingerprint = SourceFingerprint::from_path(file.path()).unwrap();
        let incremental_cache = build_codex_incremental_cache(
            file.path(),
            fingerprint.size,
            CodexParseState::default(),
        )
        .unwrap();

        let mut reopened = file.reopen().unwrap();
        reopened.seek(SeekFrom::End(0)).unwrap();
        reopened.write_all(b"line-3\n").unwrap();
        reopened.flush().unwrap();

        assert!(codex_prefix_matches(file.path(), &incremental_cache,));
    }

    #[test]
    fn test_codex_incremental_cache_reuses_full_hash() {
        let file = write_temp_file(b"line-1\nline-2\n");
        let fingerprint = SourceFingerprint::from_path(file.path()).unwrap();
        let full_hashes_before = full_hash_call_count();

        let incremental_cache = build_codex_incremental_cache_with_prefix_hash(
            file.path(),
            fingerprint.size,
            CodexParseState::default(),
            fingerprint.content_hash,
        )
        .unwrap();

        assert_eq!(
            full_hash_call_count(),
            full_hashes_before,
            "a supplied Codex fingerprint must avoid a second whole-file SHA-256"
        );
        assert_eq!(incremental_cache.prefix_hash, fingerprint.content_hash);
        assert!(incremental_cache.ends_with_newline);
    }

    #[test]
    fn test_check_path_returns_unchanged_for_matching_metadata_and_samples() {
        let file = write_temp_file(&vec![b'a'; 32 * 1024]);
        let fingerprint = SourceFingerprint::from_path(file.path()).unwrap();
        let full_hashes_before = full_hash_call_count();

        let status = SourceFingerprint::check_path(file.path(), Some(&fingerprint)).unwrap();

        assert!(matches!(status, FingerprintStatus::Unchanged));
        assert_eq!(
            full_hash_call_count(),
            full_hashes_before,
            "an unchanged fingerprint must not compute a full SHA-256"
        );
    }

    #[test]
    fn test_check_path_returns_changed_when_sample_changes_with_same_metadata() {
        let original = vec![b'a'; 32 * 1024];
        let file = write_temp_file(&original);
        let fingerprint = SourceFingerprint::from_path(file.path()).unwrap();
        let original_signature = metadata_signature(file.path()).unwrap();
        let original_modified = std::fs::metadata(file.path()).unwrap().modified().unwrap();

        let mut rewritten = original;
        rewritten[0] = b'z';
        std::fs::write(file.path(), rewritten).unwrap();
        File::options()
            .write(true)
            .open(file.path())
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(original_modified))
            .unwrap();
        assert_eq!(metadata_signature(file.path()).unwrap(), original_signature);
        let full_hashes_before = full_hash_call_count();

        let status = SourceFingerprint::check_path(file.path(), Some(&fingerprint)).unwrap();

        let FingerprintStatus::Changed(changed) = status else {
            panic!("changed sample must rebuild the full fingerprint");
        };
        assert_ne!(changed, fingerprint);
        assert_eq!(
            full_hash_call_count(),
            full_hashes_before + 1,
            "a changed sample must rebuild the full fingerprint"
        );
    }

    #[test]
    fn test_generic_sources_skip_full_hash() {
        let original = vec![b'a'; 64 * 1024];
        let file = write_temp_file(&original);
        let fingerprint = SourceFingerprint::from_path(file.path()).unwrap();
        let original_signature = metadata_signature(file.path()).unwrap();
        let original_modified = std::fs::metadata(file.path()).unwrap().modified().unwrap();

        let mut rewritten = original;
        rewritten[0] = b'z';
        std::fs::write(file.path(), rewritten).unwrap();
        File::options()
            .write(true)
            .open(file.path())
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(original_modified))
            .unwrap();
        assert_eq!(metadata_signature(file.path()).unwrap(), original_signature);

        let full_hashes_before = full_hash_call_count();
        let status =
            SourceFingerprint::check_path_samples_only(file.path(), Some(&fingerprint)).unwrap();
        let FingerprintStatus::Changed(changed) = status else {
            panic!("changed sample must invalidate a generic source");
        };
        assert_eq!(
            full_hash_call_count(),
            full_hashes_before,
            "generic source fingerprints must not compute a whole-file SHA-256"
        );
        assert_eq!(changed.content_hash, [0_u8; 32]);

        let full_hashes_before = full_hash_call_count();
        let cold = SourceFingerprint::check_path_samples_only(file.path(), None).unwrap();
        let FingerprintStatus::Changed(cold) = cold else {
            panic!("an uncached generic source must build a fingerprint");
        };
        assert_eq!(full_hash_call_count(), full_hashes_before);
        assert_eq!(cold.content_hash, [0_u8; 32]);
    }

    #[test]
    fn test_sqlite_fingerprint_skips_full_hash() {
        let file = write_temp_file(&vec![b'a'; 64 * 1024]);
        let full_hashes_before = full_hash_call_count();

        let fingerprint = SourceFingerprint::from_sqlite_path(file.path()).unwrap();

        assert_eq!(
            full_hash_call_count(),
            full_hashes_before,
            "a SQLite fingerprint must not compute a whole-file SHA-256"
        );
        assert_eq!(
            fingerprint.content_hash, [0_u8; 32],
            "a SQLite fingerprint stores a zero content_hash sentinel"
        );
        assert!(
            !fingerprint.sample_hashes.is_empty(),
            "samples still guard SQLite change detection"
        );
    }

    #[test]
    fn test_sqlite_check_detects_change_without_full_hash() {
        let original = vec![b'a'; 64 * 1024];
        let file = write_temp_file(&original);
        let fingerprint = SourceFingerprint::from_sqlite_path(file.path()).unwrap();

        // Unchanged: metadata + samples match, no full hash.
        let full_hashes_before = full_hash_call_count();
        let status = SourceFingerprint::check_sqlite_path(file.path(), Some(&fingerprint)).unwrap();
        assert!(matches!(status, FingerprintStatus::Unchanged));

        // Changed: a same-size rewrite with a rolled-back mtime is still caught
        // by the samples, and still without a whole-file hash.
        let original_modified = std::fs::metadata(file.path()).unwrap().modified().unwrap();
        let mut rewritten = original;
        rewritten[0] = b'z';
        std::fs::write(file.path(), rewritten).unwrap();
        File::options()
            .write(true)
            .open(file.path())
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(original_modified))
            .unwrap();

        let status = SourceFingerprint::check_sqlite_path(file.path(), Some(&fingerprint)).unwrap();
        assert!(matches!(status, FingerprintStatus::Changed(_)));
        assert_eq!(
            full_hash_call_count(),
            full_hashes_before,
            "SQLite change detection must never compute a whole-file SHA-256"
        );
    }

    #[test]
    fn test_source_fingerprint_changes_for_same_size_rewrite() {
        let file = write_temp_file(b"aaaa\nbbbb\ncccc\n");
        let before = SourceFingerprint::from_path(file.path()).unwrap();

        std::fs::write(file.path(), b"aaaa\nzzzz\ncccc\n").unwrap();

        let after = SourceFingerprint::from_path(file.path()).unwrap();
        assert_ne!(before, after);
    }

    #[test]
    fn test_source_fingerprint_changes_for_large_same_size_unsampled_rewrite() {
        let mut original = vec![b'a'; 128 * 1024];
        original.extend_from_slice(b"\n");
        let file = write_temp_file(&original);
        let before = SourceFingerprint::from_path(file.path()).unwrap();

        let mut rewritten = original.clone();
        rewritten[73 * 1024] = b'z';
        std::fs::write(file.path(), &rewritten).unwrap();

        let after = SourceFingerprint::from_path(file.path()).unwrap();
        assert_ne!(before, after);
    }

    #[test]
    fn test_sqlite_source_fingerprint_tracks_sidecar_changes() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("history.db");
        std::fs::write(&db_path, b"main-db").unwrap();

        let base = SourceFingerprint::from_sqlite_path(&db_path).unwrap();

        let wal_path = append_path_suffix(&db_path, "-wal");
        std::fs::write(&wal_path, b"wal-1").unwrap();
        let with_wal = SourceFingerprint::from_sqlite_path(&db_path).unwrap();
        assert_ne!(base, with_wal);

        std::fs::write(&wal_path, b"wal-2").unwrap();
        let updated_wal = SourceFingerprint::from_sqlite_path(&db_path).unwrap();
        assert_ne!(with_wal, updated_wal);

        let before_shm = SourceFingerprint::from_sqlite_path(&db_path).unwrap();
        let shm_path = append_path_suffix(&db_path, "-shm");
        std::fs::write(&shm_path, b"shm-1").unwrap();
        let with_shm = SourceFingerprint::from_sqlite_path(&db_path).unwrap();
        assert_eq!(before_shm, with_shm);
    }

    #[test]
    fn test_copilot_desktop_dynamic_event_set_adds_and_removes() {
        let dir = TempDir::new().unwrap();
        let copilot_root = dir.path().join(".copilot");
        let db_path = copilot_root.join("copilot.db");
        std::fs::create_dir_all(&copilot_root).unwrap();
        std::fs::write(&db_path, b"database\n").unwrap();

        let without_events = SourceFingerprint::from_copilot_desktop_path(&db_path).unwrap();
        let event_path = copilot_root
            .join("session-state/session-1")
            .join("events.jsonl");
        std::fs::create_dir_all(event_path.parent().unwrap()).unwrap();
        std::fs::write(&event_path, b"event\n").unwrap();
        assert!(matches!(
            SourceFingerprint::check_copilot_desktop_path_samples_only(
                &db_path,
                Some(&without_events),
            ),
            Some(FingerprintStatus::Changed(_))
        ));

        let with_events = SourceFingerprint::from_copilot_desktop_path(&db_path).unwrap();
        std::fs::remove_file(&event_path).unwrap();
        assert!(matches!(
            SourceFingerprint::check_copilot_desktop_path_samples_only(
                &db_path,
                Some(&with_events),
            ),
            Some(FingerprintStatus::Changed(_))
        ));
    }

    #[test]
    fn test_related_path_identity_and_set_changes_miss_warm_cache() {
        let dir = TempDir::new().unwrap();
        let primary_path = dir.path().join("primary.jsonl");
        let first_related = dir.path().join("first.json");
        let second_related = dir.path().join("second.json");
        std::fs::write(&primary_path, b"primary\n").unwrap();
        std::fs::write(&first_related, b"same\n").unwrap();
        std::fs::write(&second_related, b"same\n").unwrap();
        let first_modified = std::fs::metadata(&first_related)
            .unwrap()
            .modified()
            .unwrap();
        File::options()
            .write(true)
            .open(&second_related)
            .unwrap()
            .set_modified(first_modified)
            .unwrap();

        let cached = SourceFingerprint::from_path_with_related_mode(
            &primary_path,
            vec![("dependency".to_string(), first_related.clone())],
            ContentHashMode::SamplesOnly,
        )
        .unwrap();
        assert!(matches!(
            SourceFingerprint::check_path_with_related_mode(
                &primary_path,
                vec![("dependency".to_string(), first_related.clone())],
                Some(&cached),
                ContentHashMode::SamplesOnly,
            ),
            Some(FingerprintStatus::Unchanged)
        ));

        assert!(matches!(
            SourceFingerprint::check_path_with_related_mode(
                &primary_path,
                vec![("dependency".to_string(), second_related.clone())],
                Some(&cached),
                ContentHashMode::SamplesOnly,
            ),
            Some(FingerprintStatus::Changed(_))
        ));
        assert!(matches!(
            SourceFingerprint::check_path_with_related_mode(
                &primary_path,
                vec![
                    ("dependency".to_string(), first_related),
                    ("extra".to_string(), second_related),
                ],
                Some(&cached),
                ContentHashMode::SamplesOnly,
            ),
            Some(FingerprintStatus::Changed(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_related_non_not_found_read_failure_returns_none() {
        let dir = TempDir::new().unwrap();
        let primary_path = dir.path().join("primary.jsonl");
        let related_path = dir.path().join("dependency.json");
        std::fs::write(&primary_path, b"primary\n").unwrap();
        std::fs::write(&related_path, b"dependency\n").unwrap();
        let mut cached = SourceFingerprint::from_path_with_related_mode(
            &primary_path,
            vec![("dependency".to_string(), related_path.clone())],
            ContentHashMode::SamplesOnly,
        )
        .unwrap();

        std::fs::remove_file(&related_path).unwrap();
        std::fs::create_dir(&related_path).unwrap();
        let (size, modified_ns) = metadata_signature(&related_path).unwrap();
        cached.related_files[0].size = size;
        cached.related_files[0].modified_ns = modified_ns;
        assert!(
            SourceFingerprint::check_path_with_related_mode(
                &primary_path,
                vec![("dependency".to_string(), related_path)],
                Some(&cached),
                ContentHashMode::SamplesOnly,
            )
            .is_none(),
            "a non-NotFound related read failure must fail open to a cold parse"
        );
    }

    #[test]
    fn test_jcode_fingerprint_tracks_journal_sidecar_changes() {
        let dir = TempDir::new().unwrap();
        let session_path = dir.path().join("session_fixture.json");
        std::fs::write(&session_path, br#"{"messages":[]}"#).unwrap();

        let base = SourceFingerprint::from_jcode_path(&session_path).unwrap();

        let journal_path = dir.path().join("session_fixture.journal.jsonl");
        std::fs::write(
            &journal_path,
            br#"{"append_messages":[]}
"#,
        )
        .unwrap();
        let with_journal = SourceFingerprint::from_jcode_path(&session_path).unwrap();
        assert_ne!(base, with_journal);

        std::fs::write(
            &journal_path,
            br#"{"append_messages":[{"id":"assistant_1"}]}
"#,
        )
        .unwrap();
        let updated_journal = SourceFingerprint::from_jcode_path(&session_path).unwrap();
        assert_ne!(with_journal, updated_journal);
    }

    /// A check of a Grok session with `now` moved past the settle window, and
    /// the number of files it sampled.
    #[cfg(any(target_os = "macos", windows))]
    fn grok_check_counting_reads(
        updates: &Path,
        cached: &SourceFingerprint,
        settled_for: u64,
    ) -> (FingerprintStatus, usize) {
        let now = std::time::SystemTime::now() + std::time::Duration::from_secs(settled_for);
        SAMPLE_READS.set(0);
        let status = SourceFingerprint::check_grok_path_at(updates, Some(cached), now).unwrap();
        (status, SAMPLE_READS.get())
    }

    #[cfg(any(target_os = "macos", windows))]
    #[test]
    fn test_grok_verified_session_is_not_read_again() {
        let dir = TempDir::new().unwrap();
        let updates = dir.path().join("updates.jsonl");
        std::fs::write(&updates, b"update-1\n").unwrap();
        std::fs::write(dir.path().join("signals.json"), b"{}").unwrap();
        let cached = SourceFingerprint::from_grok_path(&updates).unwrap();

        // Just written: verified by reading, and not remembered.
        for _ in 0..2 {
            let (status, reads) = grok_check_counting_reads(&updates, &cached, 0);
            assert_eq!((status, reads), (FingerprintStatus::Unchanged, 2));
        }
        // Settled: the first check reads and remembers, the next one does not.
        let (_, reads) = grok_check_counting_reads(&updates, &cached, 10);
        assert_eq!(reads, 2);
        let (status, reads) = grok_check_counting_reads(&updates, &cached, 10);
        assert_eq!((status, reads), (FingerprintStatus::Unchanged, 0));

        // Another cached fingerprint for the same files is verified afresh.
        let mut other = cached.clone();
        other.sample_hashes[0].hash ^= 1;
        let (status, _) = grok_check_counting_reads(&updates, &other, 10);
        assert!(
            matches!(status, FingerprintStatus::Changed(_)),
            "{status:?}"
        );
    }

    #[cfg(any(target_os = "macos", windows))]
    #[test]
    fn test_grok_memory_does_not_hide_a_change() {
        let dir = TempDir::new().unwrap();
        let updates = dir.path().join("updates.jsonl");
        std::fs::write(&updates, b"update-1\n").unwrap();
        let remember = || {
            let cached = SourceFingerprint::from_grok_path(&updates).unwrap();
            grok_check_counting_reads(&updates, &cached, 10);
            assert_eq!(grok_check_counting_reads(&updates, &cached, 10).1, 0);
            // `settled_for` skips the two seconds a real scan waits. Windows
            // moves its file times in steps of up to 16 ms, so a rewrite right
            // here could keep the change time.
            std::thread::sleep(std::time::Duration::from_millis(50));
            cached
        };
        let changed = |cached: &SourceFingerprint| {
            matches!(
                grok_check_counting_reads(&updates, cached, 10).0,
                FingerprintStatus::Changed(_)
            )
        };
        let rewrite_keeping_size_and_mtime = |bytes: &[u8]| {
            let modified = std::fs::metadata(&updates).unwrap().modified().unwrap();
            std::fs::write(&updates, bytes).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&updates)
                .unwrap()
                .set_modified(modified)
                .unwrap();
        };

        // In place, same size, mtime restored: only the change time moves.
        let cached = remember();
        rewrite_keeping_size_and_mtime(b"update-2\n");
        assert!(changed(&cached), "same-size rewrite with a restored mtime");

        // Renamed over, same size and mtime.
        let cached = remember();
        let modified = std::fs::metadata(&updates).unwrap().modified().unwrap();
        let replacement = dir.path().join("replacement");
        std::fs::write(&replacement, b"update-3\n").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        std::fs::rename(&replacement, &updates).unwrap();
        assert!(changed(&cached), "replaced file");

        // A sibling that appears.
        let cached = remember();
        std::fs::write(dir.path().join("summary.json"), b"{}").unwrap();
        assert!(changed(&cached), "new sibling");
    }

    #[test]
    fn test_grok_fingerprint_tracks_signals_sidecar_changes() {
        let dir = TempDir::new().unwrap();
        let updates_path = dir.path().join("updates.jsonl");
        std::fs::write(&updates_path, b"update\n").unwrap();

        let base = SourceFingerprint::from_grok_path(&updates_path).unwrap();

        let signals_path = dir.path().join("signals.json");
        std::fs::write(&signals_path, br#"{"input":1}"#).unwrap();
        let with_signals = SourceFingerprint::from_grok_path(&updates_path).unwrap();
        assert_ne!(base, with_signals);

        std::fs::write(&signals_path, br#"{"input":2}"#).unwrap();
        let updated_signals = SourceFingerprint::from_grok_path(&updates_path).unwrap();
        assert_ne!(with_signals, updated_signals);
    }

    #[test]
    fn test_grok_fingerprint_tracks_summary_and_events_sidecar_changes() {
        let dir = TempDir::new().unwrap();
        let updates_path = dir.path().join("updates.jsonl");
        std::fs::write(&updates_path, b"update\n").unwrap();

        let base = SourceFingerprint::from_grok_path(&updates_path).unwrap();

        let summary_path = dir.path().join("summary.json");
        std::fs::write(&summary_path, br#"{"model":"grok-3"}"#).unwrap();
        let with_summary = SourceFingerprint::from_grok_path(&updates_path).unwrap();
        assert_ne!(base, with_summary);

        std::fs::write(&summary_path, br#"{"model":"grok-4"}"#).unwrap();
        let updated_summary = SourceFingerprint::from_grok_path(&updates_path).unwrap();
        assert_ne!(with_summary, updated_summary);

        let events_path = dir.path().join("events.jsonl");
        std::fs::write(&events_path, b"event-1\n").unwrap();
        let with_events = SourceFingerprint::from_grok_path(&updates_path).unwrap();
        assert_ne!(updated_summary, with_events);

        std::fs::write(&events_path, b"event-2\n").unwrap();
        let updated_events = SourceFingerprint::from_grok_path(&updates_path).unwrap();
        assert_ne!(with_events, updated_events);
    }

    #[test]
    fn test_kiro_ide_fingerprint_tracks_messages_sidecar_changes() {
        let dir = TempDir::new().unwrap();
        let sess_dir = dir.path().join("workspace-a/sess_02f1c107");
        std::fs::create_dir_all(&sess_dir).unwrap();
        let session_path = sess_dir.join("session.json");
        std::fs::write(&session_path, br#"{"schemaVersion":"1.0.0"}"#).unwrap();

        let base = SourceFingerprint::from_kiro_path(&session_path).unwrap();

        // messages.jsonl appearing (session.json untouched) must invalidate.
        let messages_path = sess_dir.join("messages.jsonl");
        std::fs::write(
            &messages_path,
            br#"{"role":"user","content":"hello"}
"#,
        )
        .unwrap();
        let with_messages = SourceFingerprint::from_kiro_path(&session_path).unwrap();
        assert_ne!(base, with_messages);

        // An append landing after the last session.json write must invalidate.
        std::fs::write(
            &messages_path,
            br#"{"role":"user","content":"hello"}
{"role":"assistant","content":"world"}
"#,
        )
        .unwrap();
        let updated_messages = SourceFingerprint::from_kiro_path(&session_path).unwrap();
        assert_ne!(with_messages, updated_messages);

        // A CLI source records its absent same-stem JSONL sidecar so a later
        // creation invalidates the cache without reparsing the primary file.
        let cli_path = dir.path().join("cli-session.json");
        std::fs::write(&cli_path, b"{}").unwrap();
        let cli_fingerprint = SourceFingerprint::from_kiro_path(&cli_path).unwrap();
        assert!(cli_fingerprint.related_files.iter().any(|related| {
            related.suffix == "messages.jsonl"
                && related.path.to_path_buf() == dir.path().join("cli-session.jsonl")
                && !related.exists
        }));
    }

    #[test]
    fn test_kiro_cli_fingerprint_tracks_same_stem_jsonl_changes() {
        let dir = TempDir::new().unwrap();
        let session_path = dir.path().join("cli-session.json");
        std::fs::write(&session_path, br#"{"sessionId":"session-1"}"#).unwrap();

        let base = SourceFingerprint::from_kiro_path(&session_path).unwrap();
        assert!(matches!(
            SourceFingerprint::check_kiro_path_samples_only(&session_path, Some(&base)),
            Some(FingerprintStatus::Unchanged)
        ));

        let messages_path = dir.path().join("cli-session.jsonl");
        std::fs::write(&messages_path, b"message-1\n").unwrap();
        assert!(matches!(
            SourceFingerprint::check_kiro_path_samples_only(&session_path, Some(&base)),
            Some(FingerprintStatus::Changed(_))
        ));
        let with_messages = SourceFingerprint::from_kiro_path(&session_path).unwrap();
        assert_ne!(base, with_messages);

        std::fs::write(&messages_path, b"message-2\n").unwrap();
        let updated_messages = SourceFingerprint::from_kiro_path(&session_path).unwrap();
        assert_ne!(with_messages, updated_messages);

        std::fs::remove_file(&messages_path).unwrap();
        assert!(matches!(
            SourceFingerprint::check_kiro_path_samples_only(&session_path, Some(&updated_messages),),
            Some(FingerprintStatus::Changed(_))
        ));
    }

    #[test]
    fn test_droid_fingerprint_tracks_fallback_jsonl_changes() {
        let dir = TempDir::new().unwrap();
        let settings_path = dir.path().join("session.settings.json");
        std::fs::write(&settings_path, br#"{"tokenUsage":{"inputTokens":1}}"#).unwrap();

        let base = SourceFingerprint::from_droid_path(&settings_path).unwrap();

        let jsonl_path = dir.path().join("session.jsonl");
        std::fs::write(&jsonl_path, b"Model: Claude Sonnet 4\n").unwrap();
        let with_jsonl = SourceFingerprint::from_droid_path(&settings_path).unwrap();
        assert_ne!(base, with_jsonl);

        std::fs::write(&jsonl_path, b"Model: Claude Opus 4\n").unwrap();
        let updated_jsonl = SourceFingerprint::from_droid_path(&settings_path).unwrap();
        assert_ne!(with_jsonl, updated_jsonl);
    }

    #[test]
    fn test_kimi_fingerprint_tracks_legacy_config_but_keeps_kimi_code_self_contained() {
        let dir = TempDir::new().unwrap();
        let legacy_path = dir.path().join(".kimi/sessions/group/session/wire.jsonl");
        std::fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        std::fs::write(&legacy_path, b"usage\n").unwrap();

        let legacy_base = SourceFingerprint::from_kimi_path(&legacy_path).unwrap();
        let legacy_config = dir.path().join(".kimi/config.json");
        std::fs::write(&legacy_config, br#"{"model":"kimi-k2"}"#).unwrap();
        let legacy_with_config = SourceFingerprint::from_kimi_path(&legacy_path).unwrap();
        assert_ne!(legacy_base, legacy_with_config);

        std::fs::write(&legacy_config, br#"{"model":"kimi-k3"}"#).unwrap();
        let legacy_updated_config = SourceFingerprint::from_kimi_path(&legacy_path).unwrap();
        assert_ne!(legacy_with_config, legacy_updated_config);

        let code_path = dir
            .path()
            .join(".kimi-code/sessions/workspace/session/agents/main/wire.jsonl");
        std::fs::create_dir_all(code_path.parent().unwrap()).unwrap();
        std::fs::write(&code_path, b"usage.record\n").unwrap();
        let code_base = SourceFingerprint::from_kimi_path(&code_path).unwrap();
        assert_eq!(
            code_base,
            SourceFingerprint::from_path_samples_only(&code_path).unwrap()
        );

        assert!(crate::sessions::kimi::kimi_config_path(&code_path).is_none());
        let unrelated_config = dir.path().join(".kimi-code/config.json");
        std::fs::write(&unrelated_config, br#"{"model":"unrelated"}"#).unwrap();
        let code_with_config = SourceFingerprint::from_kimi_path(&code_path).unwrap();
        assert_eq!(code_base, code_with_config);
    }

    #[test]
    fn test_claude_sidechain_fingerprint_tracks_nested_parent_session_changes() {
        let dir = TempDir::new().unwrap();
        let project_dir = dir.path().join("projects/project-one");
        let sidechain_path = project_dir
            .join("parent-session/subagents")
            .join("agent-child.jsonl");
        std::fs::create_dir_all(sidechain_path.parent().unwrap()).unwrap();
        std::fs::write(
            &sidechain_path,
            concat!(
                r#"{"type":"assistant","isSidechain":true,"sessionId":"parent-session","agentId":"child","timestamp":"2026-01-01T00:00:00Z","requestId":"req-1","message":{"id":"msg-1","model":"claude-sonnet-4","usage":{"input_tokens":1,"output_tokens":1}}}"#,
                "\n"
            ),
        )
        .unwrap();

        let parent_path =
            crate::sessions::claudecode::parent_session_paths_for_cache(&sidechain_path)
                .into_iter()
                .next()
                .unwrap();
        assert_eq!(parent_path, project_dir.join("parent-session.jsonl"));
        let base =
            SourceFingerprint::from_claude_code_path_with_home(&sidechain_path, None).unwrap();

        std::fs::write(&parent_path, b"parent transcript 1\n").unwrap();
        let with_parent =
            SourceFingerprint::from_claude_code_path_with_home(&sidechain_path, None).unwrap();
        assert_ne!(base, with_parent);

        std::fs::write(&parent_path, b"parent transcript 2\n").unwrap();
        let updated_parent =
            SourceFingerprint::from_claude_code_path_with_home(&sidechain_path, None).unwrap();
        assert_ne!(with_parent, updated_parent);
    }

    #[test]
    fn test_claude_sidechain_fingerprint_tracks_flat_parent_session_changes() {
        let dir = TempDir::new().unwrap();
        let project_dir = dir.path().join("projects/project-one");
        std::fs::create_dir_all(&project_dir).unwrap();
        let sidechain_path = project_dir.join("agent-child.jsonl");
        let mut sidechain = format!("{}\n", "x".repeat(4096)).repeat(65);
        sidechain.push_str(concat!(
            r#"{"type":"assistant","isSidechain":true,"sessionId":"flat-parent","agentId":"child","timestamp":"2026-01-01T00:00:00Z","requestId":"req-1","message":{"id":"msg-1","model":"claude-sonnet-4","usage":{"input_tokens":1,"output_tokens":1}}}"#,
            "\n"
        ));
        std::fs::write(&sidechain_path, sidechain).unwrap();

        let parent_path =
            crate::sessions::claudecode::parent_session_paths_for_cache(&sidechain_path)
                .into_iter()
                .next()
                .unwrap();
        assert_eq!(parent_path, project_dir.join("flat-parent.jsonl"));
        let base =
            SourceFingerprint::from_claude_code_path_with_home(&sidechain_path, None).unwrap();

        std::fs::write(&parent_path, b"flat parent 1\n").unwrap();
        let with_parent =
            SourceFingerprint::from_claude_code_path_with_home(&sidechain_path, None).unwrap();
        assert_ne!(base, with_parent);

        std::fs::write(&parent_path, b"flat parent 2\n").unwrap();
        let updated_parent =
            SourceFingerprint::from_claude_code_path_with_home(&sidechain_path, None).unwrap();
        assert_ne!(with_parent, updated_parent);
    }

    #[test]
    fn test_claude_sidechain_warm_check_reuses_cached_parent_dependencies() {
        let dir = TempDir::new().unwrap();
        let project_dir = dir.path().join("projects/project-one");
        std::fs::create_dir_all(&project_dir).unwrap();
        let sidechain_path = project_dir.join("agent-child.jsonl");
        let mut sidechain = format!("{}\n", "x".repeat(4096)).repeat(65);
        sidechain.push_str(concat!(
            r#"{"type":"assistant","isSidechain":true,"sessionId":"flat-parent","agentId":"child","timestamp":"2026-01-01T00:00:00Z","requestId":"req-1","message":{"id":"msg-1","model":"claude-sonnet-4","usage":{"input_tokens":1,"output_tokens":1}}}"#,
            "\n"
        ));
        std::fs::write(&sidechain_path, sidechain).unwrap();

        let cached =
            SourceFingerprint::from_claude_code_path_with_home(&sidechain_path, None).unwrap();
        let parent_path = project_dir.join("flat-parent.jsonl");
        assert!(cached.related_files.iter().any(|related| {
            related.suffix == "parent-session-0.jsonl"
                && related.path.to_path_buf() == parent_path
                && !related.exists
        }));
        assert!(matches!(
            SourceFingerprint::check_claude_code_path_with_home_samples_only(
                &sidechain_path,
                Some(&cached),
                None,
            ),
            Some(FingerprintStatus::Unchanged)
        ));

        std::fs::write(&parent_path, b"parent transcript\n").unwrap();
        assert!(matches!(
            SourceFingerprint::check_claude_code_path_with_home_samples_only(
                &sidechain_path,
                Some(&cached),
                None,
            ),
            Some(FingerprintStatus::Changed(_))
        ));
    }

    /// A nested subagent transcript with its parent session and a `.meta.json`
    /// path (not yet written): `(sidechain, parent, meta)`.
    fn s1c_subagent_fixture(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let project_dir = dir.join("projects/project-one");
        let subagents = project_dir.join("parent-session/subagents");
        std::fs::create_dir_all(&subagents).unwrap();
        let sidechain = subagents.join("agent-child.jsonl");
        std::fs::write(
            &sidechain,
            concat!(
                r#"{"type":"assistant","isSidechain":true,"sessionId":"parent-session","agentId":"child","timestamp":"2026-01-01T00:00:00Z","requestId":"req-1","message":{"id":"msg-1","model":"claude-sonnet-4","usage":{"input_tokens":1,"output_tokens":1}}}"#,
                "\n"
            ),
        )
        .unwrap();
        let parent = project_dir.join("parent-session.jsonl");
        std::fs::write(&parent, b"parent line 1\n").unwrap();
        (sidechain, parent, subagents.join("agent-child.meta.json"))
    }

    fn s1c_append(path: &Path, text: &str) {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .append(true)
            .open(path)
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
    }

    fn s1c_check(path: &Path, cached: Option<&SourceFingerprint>) -> FingerprintStatus {
        SourceFingerprint::check_claude_code_path_with_home_samples_only(path, cached, None)
            .expect("fingerprintable")
    }

    fn s1c_has_parent(fingerprint: &SourceFingerprint) -> bool {
        fingerprint
            .related_files
            .iter()
            .any(|related| related.suffix.starts_with("parent-session-"))
    }

    /// The parent session only names a subagent when `.meta.json` cannot, so a
    /// resolving `agentType` leaves it out and a parent append is a cache hit.
    #[test]
    fn test_claude_subagent_with_resolving_meta_survives_a_parent_append() {
        let dir = TempDir::new().unwrap();
        let (sidechain, parent, meta) = s1c_subagent_fixture(dir.path());
        std::fs::write(&meta, br#"{"agentType":"explore"}"#).unwrap();

        let FingerprintStatus::Changed(cached) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        assert!(!s1c_has_parent(&cached));
        assert!(cached
            .related_files
            .iter()
            .any(|r| r.suffix == ".meta.json" && r.exists));

        s1c_append(&parent, "parent line 2\n");
        assert!(matches!(
            s1c_check(&sidechain, Some(&cached)),
            FingerprintStatus::Unchanged
        ));

        // The meta itself stays related: rewriting it is still a change.
        std::fs::write(&meta, br#"{"agentType":"plan"}"#).unwrap();
        assert!(matches!(
            s1c_check(&sidechain, Some(&cached)),
            FingerprintStatus::Changed(_)
        ));
    }

    #[test]
    fn test_claude_subagent_without_meta_reparses_on_a_parent_append() {
        let dir = TempDir::new().unwrap();
        let (sidechain, parent, _meta) = s1c_subagent_fixture(dir.path());

        let FingerprintStatus::Changed(cached) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        assert!(s1c_has_parent(&cached));
        assert!(matches!(
            s1c_check(&sidechain, Some(&cached)),
            FingerprintStatus::Unchanged
        ));
        s1c_append(&parent, "parent line 2\n");
        assert!(matches!(
            s1c_check(&sidechain, Some(&cached)),
            FingerprintStatus::Changed(_)
        ));
    }

    /// Fixture (a): a `.meta.json` that exists but does not resolve a name
    /// (no `agentType`, an empty or blank one, invalid JSON) still depends on
    /// the parent.
    #[test]
    fn test_claude_subagent_with_unresolving_meta_reparses_on_a_parent_append() {
        for body in [
            r#"{}"#,
            r#"{"other":1}"#,
            r#"{"agentType":""}"#,
            r#"{"agentType":"  "}"#,
            r#"not json"#,
        ] {
            let dir = TempDir::new().unwrap();
            let (sidechain, parent, meta) = s1c_subagent_fixture(dir.path());
            std::fs::write(&meta, body).unwrap();

            let FingerprintStatus::Changed(cached) = s1c_check(&sidechain, None) else {
                panic!("a cold check fingerprints");
            };
            assert!(s1c_has_parent(&cached), "{body}");
            s1c_append(&parent, "parent line 2\n");
            assert!(
                matches!(
                    s1c_check(&sidechain, Some(&cached)),
                    FingerprintStatus::Changed(_)
                ),
                "{body}"
            );
        }
    }

    /// Fixture (b): the cached fingerprint was taken while the meta resolved
    /// (no parent entry). Rewriting the meta without an `agentType` while the
    /// transcript is unchanged must probe the parent again, or a later parent
    /// append would never be seen.
    #[test]
    fn test_claude_subagent_regains_its_parent_when_the_meta_stops_resolving() {
        let dir = TempDir::new().unwrap();
        let (sidechain, parent, meta) = s1c_subagent_fixture(dir.path());
        std::fs::write(&meta, br#"{"agentType":"explore"}"#).unwrap();
        let FingerprintStatus::Changed(resolving) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        assert!(!s1c_has_parent(&resolving));

        std::fs::write(&meta, br#"{}"#).unwrap();
        let FingerprintStatus::Changed(rescanned) = s1c_check(&sidechain, Some(&resolving)) else {
            panic!("the meta rewrite changes the fingerprint");
        };
        assert!(s1c_has_parent(&rescanned));
        assert!(matches!(
            s1c_check(&sidechain, Some(&rescanned)),
            FingerprintStatus::Unchanged
        ));

        s1c_append(&parent, "parent line 2\n");
        assert!(matches!(
            s1c_check(&sidechain, Some(&rescanned)),
            FingerprintStatus::Changed(_)
        ));
    }

    /// A subagent-layout transcript with no meta and no parent to find is
    /// probed when first fingerprinted and not again on warm checks: the
    /// probe runs only after a `Changed` fingerprint, and nothing changed.
    #[test]
    fn test_claude_subagent_without_meta_or_parent_is_probed_once() {
        use crate::sessions::claudecode::PARENT_PROBES;
        let dir = TempDir::new().unwrap();
        let (sidechain, _parent, _meta) = s1c_subagent_fixture(dir.path());
        std::fs::write(
            &sidechain,
            "{\"type\":\"user\",\"message\":{\"content\":\"hi\"}}\n",
        )
        .unwrap();

        let probes = || PARENT_PROBES.with(|probes| probes.get());
        let FingerprintStatus::Changed(cached) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        assert!(!s1c_has_parent(&cached));
        let after_cold = probes();
        assert!(after_cold >= 1);
        for _ in 0..2 {
            assert!(matches!(
                s1c_check(&sidechain, Some(&cached)),
                FingerprintStatus::Unchanged
            ));
        }
        assert_eq!(probes(), after_cold, "warm checks must not probe again");
    }

    /// A resolving `.meta.json` that appears after the transcript was cached
    /// with its parent invalidates the entry; the new fingerprint has no
    /// parent, so a later parent append is a hit.
    #[test]
    fn test_claude_subagent_meta_appearing_later_drops_the_parent() {
        let dir = TempDir::new().unwrap();
        let (sidechain, parent, meta) = s1c_subagent_fixture(dir.path());
        let FingerprintStatus::Changed(with_parent) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        assert!(s1c_has_parent(&with_parent));

        std::fs::write(&meta, br#"{"agentType":"explore"}"#).unwrap();
        let FingerprintStatus::Changed(resolved) = s1c_check(&sidechain, Some(&with_parent)) else {
            panic!("the meta appearing changes the fingerprint");
        };
        assert!(!s1c_has_parent(&resolved));

        s1c_append(&parent, "parent line 2\n");
        assert!(matches!(
            s1c_check(&sidechain, Some(&resolved)),
            FingerprintStatus::Unchanged
        ));
    }

    /// The cached entry has no meta and no parents (as after a meta that was
    /// deleted and recreated while the parents were dropped); a non-resolving
    /// meta then appears with the transcript unchanged. The parent must be
    /// probed again, or a later parent append would never be seen.
    #[test]
    fn test_claude_subagent_meta_recreated_non_resolving_regains_the_parent() {
        let dir = TempDir::new().unwrap();
        let (sidechain, parent, meta) = s1c_subagent_fixture(dir.path());
        let FingerprintStatus::Changed(mut cached) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        cached
            .related_files
            .retain(|related| !related.suffix.starts_with("parent-session-"));
        assert!(!s1c_has_parent(&cached));
        assert!(matches!(
            s1c_check(&sidechain, Some(&cached)),
            FingerprintStatus::Unchanged
        ));

        std::fs::write(&meta, br#"{}"#).unwrap();
        let FingerprintStatus::Changed(rescanned) = s1c_check(&sidechain, Some(&cached)) else {
            panic!("the meta appearing changes the fingerprint");
        };
        assert!(s1c_has_parent(&rescanned));
        s1c_append(&parent, "parent line 2\n");
        assert!(matches!(
            s1c_check(&sidechain, Some(&rescanned)),
            FingerprintStatus::Changed(_)
        ));
    }

    /// A subagent-layout file whose meta exists but does not resolve and whose
    /// probe finds no parent is probed when first fingerprinted and not again
    /// while the transcript and the meta are unchanged.
    #[test]
    fn test_claude_subagent_with_unresolving_meta_and_no_parent_is_probed_once() {
        use crate::sessions::claudecode::PARENT_PROBES;
        let dir = TempDir::new().unwrap();
        let (sidechain, _parent, meta) = s1c_subagent_fixture(dir.path());
        std::fs::write(
            &sidechain,
            "{\"type\":\"user\",\"message\":{\"content\":\"hi\"}}\n",
        )
        .unwrap();
        std::fs::write(&meta, br#"{}"#).unwrap();

        let probes = || PARENT_PROBES.with(|probes| probes.get());
        let FingerprintStatus::Changed(cached) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        assert!(!s1c_has_parent(&cached));
        let after_cold = probes();
        assert!(after_cold >= 1);
        for _ in 0..2 {
            assert!(matches!(
                s1c_check(&sidechain, Some(&cached)),
                FingerprintStatus::Unchanged
            ));
        }
        assert_eq!(probes(), after_cold, "warm checks must not probe again");

        // Rewriting the meta is a change, and the parent is probed again.
        std::fs::write(&meta, br#"{"other":1}"#).unwrap();
        assert!(matches!(
            s1c_check(&sidechain, Some(&cached)),
            FingerprintStatus::Changed(_)
        ));
        assert!(probes() > after_cold);
    }

    /// The documented gap: a fingerprint whose parents were dropped while the
    /// meta resolved, but whose recorded meta is the current non-resolving file
    /// (a rewrite between the tier-1 read and the fingerprint's snapshot), is
    /// not repaired by the next check. The next change to the meta repairs it.
    #[test]
    fn test_claude_subagent_parent_dropped_for_a_raced_meta_waits_for_a_change() {
        let dir = TempDir::new().unwrap();
        let (sidechain, _parent, meta) = s1c_subagent_fixture(dir.path());
        std::fs::write(&meta, br#"{"agentType":"explore"}"#).unwrap();
        let FingerprintStatus::Changed(mut cached) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        assert!(!s1c_has_parent(&cached));

        std::fs::write(&meta, br#"{}"#).unwrap();
        let rewritten = SourceFingerprint::from_claude_code_path_with_home(&sidechain, None)
            .unwrap()
            .related_files
            .into_iter()
            .find(|related| related.suffix == ".meta.json")
            .unwrap();
        cached
            .related_files
            .retain(|related| related.suffix != ".meta.json");
        cached.related_files.push(rewritten);
        cached
            .related_files
            .sort_by(|left, right| left.suffix.cmp(&right.suffix));

        assert!(matches!(
            s1c_check(&sidechain, Some(&cached)),
            FingerprintStatus::Unchanged
        ));
        std::fs::write(&meta, br#"{"other":1}"#).unwrap();
        let FingerprintStatus::Changed(repaired) = s1c_check(&sidechain, Some(&cached)) else {
            panic!("a changed meta is noticed");
        };
        assert!(s1c_has_parent(&repaired));
    }

    /// A fingerprint written before this rule lists the parent for a resolving
    /// meta. It misses once, and the fingerprint that replaces it has no parent.
    #[test]
    fn test_claude_subagent_old_fingerprint_with_resolving_meta_converges() {
        let dir = TempDir::new().unwrap();
        let (sidechain, _parent, meta) = s1c_subagent_fixture(dir.path());
        let FingerprintStatus::Changed(no_meta) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        std::fs::write(&meta, br#"{"agentType":"explore"}"#).unwrap();
        let FingerprintStatus::Changed(mut old) = s1c_check(&sidechain, None) else {
            panic!("a cold check fingerprints");
        };
        old.related_files.extend(
            no_meta
                .related_files
                .iter()
                .filter(|related| related.suffix.starts_with("parent-session-"))
                .cloned(),
        );
        old.related_files
            .sort_by(|left, right| left.suffix.cmp(&right.suffix));
        assert!(s1c_has_parent(&old));

        let FingerprintStatus::Changed(new) = s1c_check(&sidechain, Some(&old)) else {
            panic!("the old fingerprint misses once");
        };
        assert!(!s1c_has_parent(&new));
        assert!(matches!(
            s1c_check(&sidechain, Some(&new)),
            FingerprintStatus::Unchanged
        ));
    }

    /// An unreadable `.meta.json` fails open: no fingerprint, so the caller
    /// parses cold.
    #[cfg(unix)]
    #[test]
    fn test_claude_subagent_with_unreadable_meta_has_no_fingerprint() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new().unwrap();
        let (sidechain, _parent, meta) = s1c_subagent_fixture(dir.path());
        std::fs::write(&meta, br#"{"agentType":"explore"}"#).unwrap();
        std::fs::set_permissions(&meta, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::File::open(&meta).is_ok() {
            return; // running as root: permissions do not apply
        }
        assert!(SourceFingerprint::from_claude_code_path_with_home(&sidechain, None).is_none());
        assert!(
            SourceFingerprint::check_claude_code_path_with_home_samples_only(
                &sidechain, None, None
            )
            .is_none()
        );
    }

    #[test]
    fn test_claude_code_fingerprint_tracks_meta_sidecar_changes() {
        let dir = TempDir::new().unwrap();
        let jsonl_path = dir.path().join("agent-abc123.jsonl");
        std::fs::write(&jsonl_path, b"jsonl-content").unwrap();

        // No meta sidecar → baseline fingerprint
        let base = SourceFingerprint::from_claude_code_path_with_home(&jsonl_path, None).unwrap();

        // Add meta sidecar → fingerprint changes
        let meta_path = dir.path().join("agent-abc123.meta.json");
        std::fs::write(&meta_path, br#"{"agentType":"explore"}"#).unwrap();
        let with_meta =
            SourceFingerprint::from_claude_code_path_with_home(&jsonl_path, None).unwrap();
        assert_ne!(
            base, with_meta,
            "Adding meta sidecar should change fingerprint"
        );

        // Update meta sidecar → fingerprint changes again
        std::fs::write(&meta_path, br#"{"agentType":"executor"}"#).unwrap();
        let updated_meta =
            SourceFingerprint::from_claude_code_path_with_home(&jsonl_path, None).unwrap();
        assert_ne!(
            with_meta, updated_meta,
            "Updating meta sidecar should change fingerprint"
        );

        // Main session file (no agent- prefix) → unaffected by unrelated meta files
        let main_path = dir.path().join("session-uuid.jsonl");
        std::fs::write(&main_path, b"main-session").unwrap();
        let main_fp1 =
            SourceFingerprint::from_claude_code_path_with_home(&main_path, None).unwrap();
        // Create a meta file with the main session stem (unlikely in practice)
        let main_meta = dir.path().join("session-uuid.meta.json");
        std::fs::write(&main_meta, br#"{"agentType":"x"}"#).unwrap();
        let main_fp2 =
            SourceFingerprint::from_claude_code_path_with_home(&main_path, None).unwrap();
        assert_ne!(
            main_fp1, main_fp2,
            "Claude Code fingerprints always track .meta.json if it exists"
        );
    }

    #[test]
    fn test_claude_code_fingerprint_tracks_cc_mirror_variant_metadata_changes() {
        let dir = TempDir::new().unwrap();
        let variant_dir = dir.path().join(".cc-mirror/kimi-code");
        let config_dir = variant_dir.join("config");
        let project_dir = config_dir.join("projects/project-one");
        std::fs::create_dir_all(&project_dir).unwrap();
        let jsonl_path = project_dir.join("session.jsonl");
        std::fs::write(&jsonl_path, b"jsonl-content").unwrap();

        let variant_path = variant_dir.join("variant.json");
        std::fs::write(
            &variant_path,
            serde_json::json!({
                "name": "kimi-code",
                "provider": "kimi",
                "configDir": config_dir,
            })
            .to_string(),
        )
        .unwrap();
        let with_kimi =
            SourceFingerprint::from_claude_code_path_with_home(&jsonl_path, None).unwrap();

        std::fs::write(
            &variant_path,
            serde_json::json!({
                "name": "kimi-code",
                "provider": "minimax",
                "configDir": config_dir,
            })
            .to_string(),
        )
        .unwrap();
        let with_minimax =
            SourceFingerprint::from_claude_code_path_with_home(&jsonl_path, None).unwrap();

        assert_ne!(
            with_kimi, with_minimax,
            "Changing cc-mirror provider metadata should invalidate parsed Claude cache entries"
        );
    }

    #[test]
    fn test_claude_code_fingerprint_tracks_cc_mirror_custom_config_dir_metadata_changes() {
        let dir = TempDir::new().unwrap();
        let variant_dir = dir.path().join(".cc-mirror/kimi-code");
        let config_dir = dir.path().join("mirror-configs/kimi-code");
        let project_dir = config_dir.join("projects/project-one");
        std::fs::create_dir_all(&project_dir).unwrap();
        let jsonl_path = project_dir.join("session.jsonl");
        std::fs::write(&jsonl_path, b"jsonl-content").unwrap();

        std::fs::create_dir_all(&variant_dir).unwrap();
        let variant_path = variant_dir.join("variant.json");
        std::fs::write(
            &variant_path,
            serde_json::json!({
                "name": "kimi-code",
                "provider": "kimi",
                "configDir": config_dir,
            })
            .to_string(),
        )
        .unwrap();
        let with_kimi =
            SourceFingerprint::from_claude_code_path_with_home(&jsonl_path, Some(dir.path()))
                .unwrap();

        std::fs::write(
            &variant_path,
            serde_json::json!({
                "name": "kimi-code",
                "provider": "minimax",
                "configDir": config_dir,
            })
            .to_string(),
        )
        .unwrap();
        let with_minimax =
            SourceFingerprint::from_claude_code_path_with_home(&jsonl_path, Some(dir.path()))
                .unwrap();

        assert_ne!(
            with_kimi, with_minimax,
            "Changing cc-mirror metadata should invalidate cache entries for custom configDir layouts"
        );
    }

    #[test]
    fn test_codex_incremental_cache_requires_newline_boundary() {
        let file = write_temp_file(b"line-1\nline-2");

        assert!(build_codex_incremental_cache(
            file.path(),
            file.as_file().metadata().unwrap().len(),
            CodexParseState::default(),
        )
        .is_none());
    }

    #[test]
    fn test_codex_prefix_matches_rejects_middle_rewrite_with_same_tail() {
        let file = write_temp_file(b"aaaa\nbbbb\ncccc\n");
        let fingerprint = SourceFingerprint::from_path(file.path()).unwrap();
        let incremental_cache = build_codex_incremental_cache(
            file.path(),
            fingerprint.size,
            CodexParseState::default(),
        )
        .unwrap();

        std::fs::write(file.path(), b"aaaa\nzzzz\ncccc\nmore\n").unwrap();

        assert!(!codex_prefix_matches(file.path(), &incremental_cache));
    }

    #[test]
    fn test_codex_prefix_matches_rejects_large_unsampled_rewrite() {
        let mut original = vec![b'a'; 128 * 1024];
        original.extend_from_slice(b"\n");
        let file = write_temp_file(&original);
        let fingerprint = SourceFingerprint::from_path(file.path()).unwrap();
        let incremental_cache = build_codex_incremental_cache(
            file.path(),
            fingerprint.size,
            CodexParseState::default(),
        )
        .unwrap();

        let mut rewritten = original.clone();
        rewritten[73 * 1024] = b'z';
        rewritten.extend_from_slice(b"appended\n");
        std::fs::write(file.path(), rewritten).unwrap();

        assert!(!codex_prefix_matches(file.path(), &incremental_cache));
    }

    #[test]
    #[serial_test::serial]
    fn test_source_message_cache_round_trips_across_distinct_shards() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let (path_one, path_two) = write_sources_in_distinct_shards(&source_dir, identity);
        let shard_one = cache_shard_path(identity, &path_one);
        let shard_two = cache_shard_path(identity, &path_two);
        assert_ne!(shard_one, shard_two);

        let mut cache = SourceMessageCache::default();
        cache.insert(test_entry(identity, &path_one, "session-1"));
        cache.insert(test_entry(identity, &path_two, "session-2"));
        cache.save_if_dirty();

        assert!(shard_one.is_file());
        assert!(shard_two.is_file());
        let loaded = SourceMessageCache::load();
        assert_eq!(loaded.entries.len(), 2);
        assert!(loaded.get(identity, &path_one).is_some());
        assert!(loaded.get(identity, &path_two).is_some());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_aggregate_cache_can_exceed_individual_shard_limit() {
        const TEST_SHARD_LIMIT: u64 = 32 * 1024;

        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let (path_one, path_two) = write_sources_in_distinct_shards(&source_dir, identity);

        let mut entry_one = test_entry(identity, &path_one, "session-1");
        entry_one.messages[0].model_id = "a".repeat(20 * 1024);
        let mut entry_two = test_entry(identity, &path_two, "session-2");
        entry_two.messages[0].model_id = "b".repeat(20 * 1024);

        let mut cache = SourceMessageCache::default();
        cache.insert(entry_one);
        cache.insert(entry_two);
        cache.save_if_dirty_with_limit(TEST_SHARD_LIMIT);
        assert!(
            !cache.dirty,
            "both independently bounded shards should save"
        );

        let shard_one = cache_shard_path(identity, &path_one);
        let shard_two = cache_shard_path(identity, &path_two);
        let size_one = std::fs::metadata(&shard_one).unwrap().len();
        let size_two = std::fs::metadata(&shard_two).unwrap().len();
        assert!(size_one <= TEST_SHARD_LIMIT);
        assert!(size_two <= TEST_SHARD_LIMIT);
        assert!(size_one + size_two > TEST_SHARD_LIMIT);

        let loaded = SourceMessageCache::load();
        assert!(loaded.get(identity, &path_one).is_some());
        assert!(loaded.get(identity, &path_two).is_some());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_corrupt_shard_does_not_hide_entries_from_other_shards() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let (corrupt_path, valid_path) = write_sources_in_distinct_shards(&source_dir, identity);

        let mut cache = SourceMessageCache::default();
        cache.insert(test_entry(identity, &corrupt_path, "corrupt-session"));
        cache.insert(test_entry(identity, &valid_path, "valid-session"));
        cache.save_if_dirty();

        let corrupt_shard = cache_shard_path(identity, &corrupt_path);
        std::fs::write(&corrupt_shard, b"not a bincode shard").unwrap();
        assert!(matches!(
            read_shard(&corrupt_shard, identity),
            ShardReadStatus::Invalid(_)
        ));

        let loaded = SourceMessageCache::load();
        assert!(loaded.get(identity, &corrupt_path).is_none());
        assert_eq!(
            loaded.get(identity, &valid_path).unwrap().messages[0].session_id,
            "valid-session"
        );
        assert!(
            loaded.dirty,
            "the corrupt shard should be scheduled for rewrite"
        );

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_stale_parser_shard_is_skipped_before_decoding_garbage_payload() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"claude\n");
        let claude = CacheIdentity::for_client(ClientId::Claude);
        let codex = CacheIdentity::for_client(ClientId::Codex);

        let mut seed = SourceMessageCache::default();
        seed.insert(test_entry(claude, source.path(), "claude-session"));
        seed.save_if_dirty();

        let stale_key = CacheShardKey {
            namespace: codex.namespace.to_string(),
            index: 0,
        };
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let stale_envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: codex.namespace.to_string(),
            parser_version: codex.parser_version.saturating_sub(1),
            payload: b"deliberately invalid entry payload".to_vec(),
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &stale_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert!(matches!(
            read_shard(&stale_path, codex),
            ShardReadStatus::Stale
        ));
        let mut loaded = SourceMessageCache::load();
        assert_eq!(loaded.entries.len(), 1);
        assert!(loaded.get(claude, source.path()).is_some());
        assert!(loaded.rewrite_shards.contains(&stale_key));

        loaded.save_if_dirty();
        assert!(matches!(
            read_shard(&stale_path, codex),
            ShardReadStatus::Loaded(entries) if entries.is_empty()
        ));
        assert!(SourceMessageCache::load()
            .get(claude, source.path())
            .is_some());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_pi_v2_shard_for_an_omp_file_is_no_longer_loaded() {
        // Pi v2 cached files under `~/.omp/agent/sessions` while the `pi`
        // lane still scanned that root. The v3 bump must make such a shard
        // stale, so it is neither served nor kept in memory.
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"omp transcript\n");
        let current = CacheIdentity::for_client(ClientId::Pi);
        assert_eq!(current.parser_version, 3);
        let stale = CacheIdentity {
            namespace: current.namespace,
            parser_version: 2,
        };

        let stale_key = CacheKey::new(current, source.path()).shard();
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let stale_envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: stale.namespace.to_string(),
            parser_version: stale.parser_version,
            payload: b"old Pi payload for an OMP file".to_vec(),
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &stale_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert!(matches!(
            read_shard(&stale_path, current),
            ShardReadStatus::Stale
        ));
        let loaded = SourceMessageCache::load();
        assert!(loaded.get(current, source.path()).is_none());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_mux_v1_shard_is_rejected_before_new_parser_identity_can_hit() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"mux\n");
        let current = CacheIdentity::for_client(ClientId::Mux);
        let stale = CacheIdentity {
            namespace: current.namespace,
            parser_version: 1,
        };
        assert_eq!(current.parser_version, 2);

        let stale_key = CacheKey::new(current, source.path()).shard();
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let stale_envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: stale.namespace.to_string(),
            parser_version: stale.parser_version,
            payload: b"deliberately invalid old Mux payload".to_vec(),
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &stale_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert!(matches!(
            read_shard(&stale_path, current),
            ShardReadStatus::Stale
        ));
        let loaded = SourceMessageCache::load();
        assert!(loaded.get(current, source.path()).is_none());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_copilot_parser_v3_same_fingerprint_rebuilds_merged_duration() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(
            br#"{"type":"span","traceId":"trace-duplicate","spanId":"span-duplicate","name":"chat gpt-5.4-mini","startTime":[1775934260,0],"endTime":[1775934270,0],"attributes":{"gen_ai.operation.name":"chat","gen_ai.response.model":"gpt-5.4-mini","gen_ai.usage.input_tokens":10,"gen_ai.usage.output_tokens":20}}
{"type":"span","traceId":"trace-duplicate","spanId":"span-duplicate","name":"chat gpt-5.4-mini","startTime":[1775934255,0],"endTime":[1775934261,0],"attributes":{"gen_ai.operation.name":"chat","gen_ai.response.model":"gpt-5.4-mini","gen_ai.usage.input_tokens":30,"gen_ai.usage.output_tokens":50}}
"#,
        );
        let current = CacheIdentity::for_client(ClientId::Copilot);
        let stale = CacheIdentity {
            namespace: current.namespace,
            parser_version: 3,
        };
        let fingerprint = SourceFingerprint::from_path(source.path()).unwrap();
        let mut stale_message = UnifiedMessage::new(
            "copilot",
            "gpt-5.4-mini",
            "openai",
            "trace-duplicate",
            1_775_934_255_000,
            TokenBreakdown {
                input: 30,
                output: 50,
                ..Default::default()
            },
            0.0,
        );
        stale_message.duration_ms = Some(10_000);
        let stale_entry = CachedSourceEntry::new(
            stale,
            source.path(),
            fingerprint.clone(),
            vec![stale_message],
            Vec::new(),
            None,
        );
        let payload = bincode::options().serialize(&vec![stale_entry]).unwrap();
        let stale_key = CacheKey::new(current, source.path()).shard();
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let stale_envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: stale.namespace.to_string(),
            parser_version: stale.parser_version,
            payload,
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &stale_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert_eq!(
            SourceFingerprint::from_path(source.path()).unwrap(),
            fingerprint,
            "the parser-only invalidation must rebuild an unchanged source"
        );
        assert!(matches!(
            read_shard(&stale_path, current),
            ShardReadStatus::Stale
        ));
        let mut cache = SourceMessageCache::load();
        assert!(cache.get(current, source.path()).is_none());

        let rebuilt_messages = crate::sessions::copilot::parse_copilot_file(source.path());
        assert_eq!(rebuilt_messages.len(), 1);
        assert_eq!(rebuilt_messages[0].timestamp, 1_775_934_255_000);
        assert_eq!(rebuilt_messages[0].duration_ms, Some(15_000));
        cache.insert(CachedSourceEntry::new(
            current,
            source.path(),
            fingerprint,
            rebuilt_messages,
            Vec::new(),
            None,
        ));
        cache.save_if_dirty();

        let loaded = SourceMessageCache::load();
        assert_eq!(
            loaded.get(current, source.path()).unwrap().messages[0].duration_ms,
            Some(15_000)
        );
        restore_cache_env(prev_env);
    }

    /// A finished Qwen transcript is never appended to, so its fingerprint stays
    /// valid and only the parser-version bump discards the v1 parse that counted
    /// the cached prefix and the reasoning twice. The stale shard is written at
    /// the literal shipped version 1 (not `parser_version - 1`) under the
    /// unchanged source's current fingerprint, and both the streaming and the
    /// materialized lane must rebuild it and rewrite the shard at version 2.
    #[test]
    #[serial_test::serial]
    fn test_qwen_v1_same_fingerprint_shard_is_rebuilt_by_every_lane() {
        let cache_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(cache_home.path());
        let source_home = TempDir::new().unwrap();
        let chats = source_home.path().join(".qwen/projects/demo/chats");
        std::fs::create_dir_all(&chats).unwrap();
        let written = chats.join("session1.jsonl");
        std::fs::write(
            &written,
            br#"{"type": "assistant", "model": "qwen3.5-plus", "timestamp": "2026-02-23T14:24:56.857Z", "sessionId": "session1", "usageMetadata": {"promptTokenCount": 10000, "candidatesTokenCount": 300, "totalTokenCount": 10300, "cachedContentTokenCount": 9000, "thoughtsTokenCount": 120}}
"#,
        )
        .unwrap();
        let home = source_home.path().to_str().unwrap();
        let clients = ["qwen".to_string()];
        // Cache keys preserve the scanner-returned path spelling. On Windows the
        // explicit-home resolver joins with `/` (`<home>/.qwen/projects\demo\..`)
        // while `TempDir::join` produces `\`, which hashes to a different shard,
        // so the seeded shard and the shard the lanes rewrite would not be the
        // same file. Seed and read back under the production scanner spelling.
        let scanned = crate::scanner::scan_all_clients_with_scanner_settings(
            home,
            &clients,
            false,
            &crate::scanner::ScannerSettings::default(),
        );
        let scanned = scanned.get(ClientId::Qwen);
        assert_eq!(scanned.len(), 1, "the scanner must find the written file");
        assert_eq!(
            std::fs::canonicalize(&scanned[0]).unwrap(),
            std::fs::canonicalize(&written).unwrap()
        );
        let path = scanned[0].clone();

        let current = CacheIdentity::for_client(ClientId::Qwen);
        let stale = CacheIdentity {
            namespace: current.namespace,
            parser_version: 1,
        };
        // The lanes fingerprint with `from_path_samples_only`; seed the same one so
        // only the version gate separates the v1 entry from a cache hit.
        let fingerprint = SourceFingerprint::from_path_samples_only(&path).unwrap();
        let stale_path = shard_path(
            &cache_shard_dir().unwrap(),
            &CacheKey::new(current, &path).shard(),
        );
        // What the v1 parser cached: cache and reasoning counted twice.
        let seed_v1_shard = || {
            let stale_message = UnifiedMessage::new(
                "qwen",
                "qwen3.5-plus",
                "qwen",
                "session1",
                1_771_856_696_857,
                TokenBreakdown {
                    input: 10_000,
                    output: 300,
                    cache_read: 9_000,
                    reasoning: 120,
                    ..Default::default()
                },
                0.0,
            );
            let stale_entry = CachedSourceEntry::new(
                stale,
                &path,
                fingerprint.clone(),
                vec![stale_message],
                Vec::new(),
                None,
            );
            let payload = bincode::options().serialize(&vec![stale_entry]).unwrap();
            ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
            let envelope = CachedShardEnvelope {
                format_version: CACHE_FORMAT_VERSION,
                parser_namespace: stale.namespace.to_string(),
                parser_version: stale.parser_version,
                payload,
            };
            let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
            bincode::options()
                .serialize_into(&mut writer, &envelope)
                .unwrap();
            writer.flush().unwrap();
            drop(writer);
            assert!(
                matches!(read_shard(&stale_path, current), ShardReadStatus::Stale),
                "a version-1 shard must be Stale to the current parser"
            );
            assert_eq!(
                SourceFingerprint::from_path_samples_only(&path).unwrap(),
                fingerprint
            );
        };
        let assert_rebuilt = |messages: &[UnifiedMessage], lane: &str| {
            assert_eq!(messages.len(), 1, "{lane}");
            let tokens = &messages[0].tokens;
            assert_eq!(
                (
                    tokens.input,
                    tokens.output,
                    tokens.reasoning,
                    tokens.cache_read
                ),
                (1_000, 180, 120, 9_000),
                "{lane} must not replay the v1 double-counted buckets"
            );
            assert_eq!(tokens.total(), 10_300, "{lane}");
            // The rebuilt entry replaces the v1 shard at the current version.
            match read_shard(&stale_path, current) {
                ShardReadStatus::Loaded(entries) => {
                    assert_eq!(entries.len(), 1, "{lane}");
                    assert_eq!(entries[0].parser_version, 2, "{lane}");
                    assert_eq!(entries[0].messages[0].tokens.input, 1_000, "{lane}");
                }
                _ => panic!("{lane} must rewrite the shard at the current version"),
            }
        };

        seed_v1_shard();
        let mut streamed = Vec::new();
        crate::scan_messages_streaming(
            home,
            &clients,
            None,
            false,
            &crate::scanner::ScannerSettings::default(),
            &|_m: &UnifiedMessage| true,
            &mut |m: &UnifiedMessage| streamed.push(m.clone()),
        );
        assert_rebuilt(&streamed, "streaming lane");

        seed_v1_shard();
        let materialized = crate::parse_all_messages_with_pricing_with_env_strategy(
            home,
            &clients,
            None,
            false,
            &crate::scanner::ScannerSettings::default(),
            None,
        );
        assert_rebuilt(&materialized, "materialized lane");
        restore_cache_env(prev_env);
    }

    /// A finished Roo/Kilo/Cline task is never rewritten, so its fingerprint
    /// stays valid and only the parser-version bump discards the v2 parse that
    /// kept the cache buckets in input, took the provider from the wire
    /// protocol and re-priced a cost the extension had reported. The stale
    /// shard is written at the literal shipped version 2 (not
    /// `parser_version - 1`) under the unchanged task's current fingerprint,
    /// and every cached lane must rebuild it and rewrite the shard at version
    /// 3: the env-strategy streaming and materialized lanes, and the
    /// source-context streaming lane both apps report through. (The fork has
    /// no cached materialized lane over a source context: its count lane,
    /// `parse_local_clients_with_source_context`, parses without the cache.)
    /// One shard per client: the three have separate namespaces, versions and
    /// (for Cline) input rules.
    #[test]
    #[serial_test::serial]
    fn test_roo_family_v2_same_fingerprint_shard_is_rebuilt_by_every_lane() {
        let cache_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(cache_home.path());
        for (client, input_after_rebuild) in [
            (ClientId::RooCode, 300),
            (ClientId::KiloCode, 300),
            // Cline keeps its buckets disjoint, so input stays as written.
            (ClientId::Cline, 1_000),
        ] {
            let name = client.as_str();
            let source_home = TempDir::new().unwrap();
            let home = source_home.path().to_str().unwrap();
            let task_dir = PathBuf::from(client.data().resolve_path_with_env_strategy(home, false))
                .join("task-warm");
            std::fs::create_dir_all(&task_dir).unwrap();
            let written = task_dir.join("ui_messages.json");
            std::fs::write(
                &written,
                r#"[{"type":"say","say":"api_req_started","ts":1748038758034,"text":"{\"cost\":0.25,\"tokensIn\":1000,\"tokensOut\":10,\"cacheReads\":600,\"cacheWrites\":100,\"apiProtocol\":\"openai\"}"}]"#,
            )
            .unwrap();
            std::fs::write(
                task_dir.join("api_conversation_history.json"),
                "<environment_details>\n<model>anthropic/claude-sonnet-4</model>\n</environment_details>",
            )
            .unwrap();

            // Cache keys preserve the scanner-returned path spelling, which on
            // Windows differs from `TempDir::join`'s (`/` against `\`) and
            // would hash to another shard, and the two scanners spell a root
            // differently from each other. Each lane is therefore seeded under
            // the spelling of the scanner it uses.
            let clients = [name.to_string()];
            let settings = crate::scanner::ScannerSettings::default();
            let context = crate::ResolvedLocalSourceContext::capture(
                Some(source_home.path().to_path_buf()),
                false,
                settings.clone(),
            )
            .unwrap();
            let env_scan = crate::scanner::scan_all_clients_with_scanner_settings(
                home, &clients, false, &settings,
            );
            let context_scan =
                crate::scanner::scan_all_clients_with_source_context(&context, &clients).unwrap();
            let scanned_path = |scan: &crate::scanner::ScanResult, which: &str| {
                let found = scan.get(client);
                assert_eq!(
                    found.len(),
                    1,
                    "{name}: the {which} scanner must find the task"
                );
                assert_eq!(
                    std::fs::canonicalize(&found[0]).unwrap(),
                    std::fs::canonicalize(&written).unwrap()
                );
                found[0].clone()
            };
            let env_path = scanned_path(&env_scan, "env-strategy");
            let context_path = scanned_path(&context_scan, "source-context");

            let current = CacheIdentity::for_client(client);
            assert_eq!(current.parser_version, 3, "{name}");
            let stale = CacheIdentity {
                namespace: current.namespace,
                parser_version: 2,
            };
            // Every lane fingerprints a Roo-family task with its history
            // sibling folded in (`from_roo_path` / `check_roo_path_samples_only`);
            // seed that same fingerprint so only the version gate separates
            // the v2 entry from a cache hit.
            // The fingerprint embeds the history sibling's path, so it carries
            // the same scanner spelling: compute it per lane path.
            let fingerprint_of = |path: &Path| SourceFingerprint::from_roo_path(path).unwrap();
            let shard_for = |path: &Path| {
                shard_path(
                    &cache_shard_dir().unwrap(),
                    &CacheKey::new(current, path).shard(),
                )
            };
            let seed_v2_shard = |path: &Path| {
                let stale_path = shard_for(path);
                let fingerprint = fingerprint_of(path);
                // What the v2 parser cached: input gross of cache, provider
                // from the wire protocol, cost left to the estimator.
                let stale_message = UnifiedMessage::new(
                    name,
                    "anthropic/claude-sonnet-4",
                    "openai",
                    "task-warm",
                    1_748_038_758_034,
                    TokenBreakdown {
                        input: 1_000,
                        output: 10,
                        cache_read: 600,
                        cache_write: 100,
                        ..Default::default()
                    },
                    0.25,
                );
                let stale_entry = CachedSourceEntry::new(
                    stale,
                    path,
                    fingerprint.clone(),
                    vec![stale_message],
                    Vec::new(),
                    None,
                );
                let payload = bincode::options().serialize(&vec![stale_entry]).unwrap();
                ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
                let envelope = CachedShardEnvelope {
                    format_version: CACHE_FORMAT_VERSION,
                    parser_namespace: stale.namespace.to_string(),
                    parser_version: stale.parser_version,
                    payload,
                };
                let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
                bincode::options()
                    .serialize_into(&mut writer, &envelope)
                    .unwrap();
                writer.flush().unwrap();
                drop(writer);
                assert!(
                    matches!(read_shard(&stale_path, current), ShardReadStatus::Stale),
                    "{name}: a version-2 shard must be Stale to the current parser"
                );
                assert_eq!(fingerprint_of(path), fingerprint);
            };
            let assert_rebuilt = |messages: &[UnifiedMessage], path: &Path, lane: &str| {
                assert_eq!(messages.len(), 1, "{name} {lane}");
                let message = &messages[0];
                assert_eq!(
                    message.tokens.input, input_after_rebuild,
                    "{name} {lane} must not replay the v2 input"
                );
                assert_eq!(message.tokens.cache_read, 600, "{name} {lane}");
                assert_eq!(message.provider_id, "anthropic", "{name} {lane}");
                assert!(message.has_authoritative_cost(), "{name} {lane}");
                // The rebuilt entry replaces the v2 shard at the current version.
                match read_shard(&shard_for(path), current) {
                    ShardReadStatus::Loaded(entries) => {
                        assert_eq!(entries.len(), 1, "{name} {lane}");
                        assert_eq!(entries[0].parser_version, 3, "{name} {lane}");
                        assert_eq!(
                            entries[0].fingerprint,
                            fingerprint_of(path),
                            "{name} {lane}"
                        );
                        assert_eq!(entries[0].messages[0].provider_id, "anthropic");
                    }
                    _ => panic!("{name} {lane} must rewrite the shard at the current version"),
                }
            };

            seed_v2_shard(&env_path);
            let mut streamed = Vec::new();
            crate::scan_messages_streaming(
                home,
                &clients,
                None,
                false,
                &settings,
                &|_m: &UnifiedMessage| true,
                &mut |m: &UnifiedMessage| streamed.push(m.clone()),
            );
            assert_rebuilt(&streamed, &env_path, "streaming lane");

            seed_v2_shard(&env_path);
            let materialized = crate::parse_all_messages_with_pricing_with_env_strategy(
                home, &clients, None, false, &settings, None,
            );
            assert_rebuilt(&materialized, &env_path, "materialized lane");

            seed_v2_shard(&context_path);
            let mut context_streamed = Vec::new();
            crate::scan_messages_streaming_with_context(
                &context,
                &clients,
                None,
                None,
                &|_m: &UnifiedMessage| true,
                &mut |m: &UnifiedMessage| context_streamed.push(m.clone()),
            )
            .unwrap();
            assert_rebuilt(
                &context_streamed,
                &context_path,
                "source-context streaming lane",
            );
        }
        restore_cache_env(prev_env);
    }

    /// A shard written before RET-CLAUDE-001 (`CachedSourceEntry` without
    /// `retained_keys`) is tagged Claude `parser_version = 1`. Its payload's
    /// binary layout no longer matches the current 8-field struct, so
    /// decoding it directly would either error out on missing trailing bytes
    /// or, in the worst case, misalign fields — the version gate in
    /// `read_shard_with_limit` has to reject it by version before ever
    /// attempting `bincode::deserialize` on the payload. This hand-rolls the
    /// pre-bump 7-field layout rather than using the current
    /// `CachedSourceEntry`, so the test actually exercises the layout change
    /// the bump exists for, not just a version-number label.
    #[test]
    #[serial_test::serial]
    fn test_claude_v1_shard_is_rejected_before_its_payload_is_decoded() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"legacy claude transcript\n");
        let claude = CacheIdentity::for_client(ClientId::Claude);
        let legacy = CacheIdentity {
            namespace: claude.namespace,
            parser_version: 1,
        };
        assert_ne!(
            claude.parser_version, 1,
            "this test requires Claude to be versioned past the pre-retention layout"
        );

        #[derive(Serialize)]
        struct LegacyCachedSourceEntry {
            parser_namespace: String,
            parser_version: u32,
            path: CachedPath,
            fingerprint: SourceFingerprint,
            messages: Vec<UnifiedMessage>,
            fallback_timestamp_indices: Vec<usize>,
            codex_incremental: Option<CodexIncrementalCache>,
        }

        let legacy_entry = LegacyCachedSourceEntry {
            parser_namespace: legacy.namespace.to_string(),
            parser_version: legacy.parser_version,
            path: CachedPath::from_path(source.path()),
            fingerprint: SourceFingerprint::from_path(source.path()).unwrap(),
            messages: vec![keyed_message(
                legacy.namespace,
                "session",
                "msg_legacy:req_legacy",
            )],
            fallback_timestamp_indices: Vec::new(),
            codex_incremental: None,
        };
        let payload = bincode::options().serialize(&vec![legacy_entry]).unwrap();
        let stale_key = CacheKey::new(claude, source.path()).shard();
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let stale_envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: legacy.namespace.to_string(),
            parser_version: legacy.parser_version,
            payload,
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &stale_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert!(
            matches!(read_shard(&stale_path, claude), ShardReadStatus::Stale),
            "a v1 shard must be rejected by the version gate before its payload — which no \
             longer matches CachedSourceEntry's field layout — is ever decoded"
        );

        let loaded = SourceMessageCache::load();
        assert!(
            loaded.get(claude, source.path()).is_none(),
            "a stale-version shard is a cache miss, not a misread entry"
        );

        restore_cache_env(prev_env);
    }

    /// RET-CLAUDE-001 bumped `CACHE_FORMAT_VERSION`, not just Claude's
    /// `parser_version`, because `retained_keys` was added to
    /// `CachedSourceEntry`, which every namespace's shard uses. A shard
    /// written by a client this branch never touches (Codex, still on
    /// `parser_version` 4) under the pre-bump format must therefore also be
    /// rejected by the format gate before its 7-field payload is ever
    /// decoded against the new 8-field struct — proving the invalidation is
    /// format-wide, not scoped to Claude's own version bump. This hand-rolls
    /// the pre-bump layout rather than reusing the current
    /// `CachedSourceEntry`, so the test fails if `CACHE_FORMAT_VERSION` is
    /// reverted to 2.
    /// Writes a format-3 shard by hand and returns its path.
    ///
    /// Hand-rolled rather than built from the current types, because the point
    /// is the old positional layout: `TokenBreakdown` gained `cache_write_1h`
    /// in format 4, so a shard serialized from today's structs would not be
    /// the bytes this is meant to read.
    fn seed_format3_shard(
        identity: CacheIdentity,
        source: &Path,
        dedup_key: &str,
        retained: &[&str],
    ) -> PathBuf {
        #[derive(Serialize)]
        struct Format3TokenBreakdown {
            input: i64,
            output: i64,
            cache_read: i64,
            cache_write: i64,
            reasoning: i64,
        }
        #[derive(Serialize)]
        struct Format3UnifiedMessage {
            client: String,
            model_id: String,
            provider_id: String,
            session_id: String,
            workspace_key: Option<String>,
            workspace_label: Option<String>,
            timestamp: i64,
            date: String,
            tokens: Format3TokenBreakdown,
            cost: f64,
            cost_source: crate::sessions::CostSource,
            duration_ms: Option<i64>,
            message_count: i32,
            agent: Option<String>,
            dedup_key: Option<String>,
            dedup_aliases: Vec<String>,
            is_turn_start: bool,
        }
        #[derive(Serialize)]
        struct Format3CachedSourceEntry {
            parser_namespace: String,
            parser_version: u32,
            path: CachedPath,
            fingerprint: SourceFingerprint,
            messages: Vec<Format3UnifiedMessage>,
            fallback_timestamp_indices: Vec<usize>,
            codex_incremental: Option<CodexIncrementalCache>,
            retained_keys: HashSet<String>,
        }

        let entry = Format3CachedSourceEntry {
            parser_namespace: identity.namespace.to_string(),
            parser_version: identity.parser_version,
            path: CachedPath::from_path(source),
            fingerprint: SourceFingerprint::from_path(source).unwrap(),
            messages: vec![Format3UnifiedMessage {
                client: identity.namespace.to_string(),
                model_id: "claude-3-5-sonnet".to_string(),
                provider_id: "anthropic".to_string(),
                session_id: "session".to_string(),
                workspace_key: None,
                workspace_label: None,
                timestamp: 1,
                date: "2026-01-01".to_string(),
                tokens: Format3TokenBreakdown {
                    input: 11,
                    output: 22,
                    cache_read: 33,
                    cache_write: 44,
                    reasoning: 0,
                },
                cost: 0.5,
                cost_source: crate::sessions::CostSource::default(),
                duration_ms: None,
                message_count: 1,
                agent: None,
                dedup_key: Some(dedup_key.to_string()),
                dedup_aliases: Vec::new(),
                is_turn_start: false,
            }],
            fallback_timestamp_indices: Vec::new(),
            codex_incremental: None,
            retained_keys: retained.iter().map(|k| (*k).to_string()).collect(),
        };

        let payload = bincode::options().serialize(&vec![entry]).unwrap();
        let path = shard_path(
            &cache_shard_dir().unwrap(),
            &CacheKey::new(identity, source).shard(),
        );
        ensure_cache_dir(path.parent().unwrap()).unwrap();
        let envelope = CachedShardEnvelope {
            format_version: 3,
            parser_namespace: identity.namespace.to_string(),
            parser_version: identity.parser_version,
            payload,
        };
        let mut writer = BufWriter::new(File::create(&path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &envelope)
            .unwrap();
        writer.flush().unwrap();
        path
    }

    #[test]
    #[serial_test::serial]
    fn test_a_format3_claude_shard_is_migrated_rather_than_discarded() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"claude transcript\n");
        let claude = CacheIdentity::for_client(ClientId::Claude);

        let path = seed_format3_shard(claude, source.path(), "msg_old:req_old", &[]);

        match read_shard(&path, claude) {
            ShardReadStatus::Loaded(entries) => {
                assert_eq!(entries.len(), 1, "the format-3 payload must decode");
                let tokens = &entries[0].messages[0].tokens;
                assert_eq!(
                    (tokens.input, tokens.output, tokens.cache_read, tokens.cache_write),
                    (11, 22, 33, 44),
                    "every pre-existing lane must survive the layout change"
                );
                assert_eq!(
                    tokens.cache_write_1h, 0,
                    "format 3 predates the split, so the whole write reads as 5-minute"
                );
            }
            ShardReadStatus::Stale => {
                panic!("a format-3 Claude shard was rejected instead of migrated")
            }
            ShardReadStatus::Missing => panic!("the seeded shard was not found"),
            ShardReadStatus::Invalid(error) => {
                panic!("the format-3 payload failed to decode: {error}")
            }
            ShardReadStatus::Unreadable(error) => panic!("the shard was not read: {error}"),
        }

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_a_format3_shard_keeps_the_history_only_its_copy_holds() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"compacted claude transcript\n");
        let claude = CacheIdentity::for_client(ClientId::Claude);

        seed_format3_shard(claude, source.path(), "msg_kept:req_kept", &["msg_kept:req_kept"]);

        let loaded = SourceMessageCache::load();
        let history = loaded.retainable_history(claude, source.path());
        assert_eq!(
            history.len(),
            1,
            "a retained turn is the only copy left once a rewrite drops it from the file, \
             so a format bump that cannot read it deletes it"
        );
        assert_eq!(history[0].dedup_key.as_deref(), Some("msg_kept:req_kept"));

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_a_format3_shard_without_retention_still_goes_cold() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"codex transcript\n");
        let codex = CacheIdentity::for_client(ClientId::Codex);

        let path = seed_format3_shard(codex, source.path(), "msg_codex:req_codex", &[]);

        assert!(
            matches!(read_shard(&path, codex), ShardReadStatus::Stale),
            "migration is for the namespace whose cache is the only copy; everything else \
             is cheaper to re-parse, and going cold costs it nothing"
        );

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_non_claude_legacy_shard_is_rejected_by_the_format_bump_before_its_payload_is_decoded() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"legacy codex transcript\n");
        let codex = CacheIdentity::for_client(ClientId::Codex);

        #[derive(Serialize)]
        struct LegacyCachedSourceEntry {
            parser_namespace: String,
            parser_version: u32,
            path: CachedPath,
            fingerprint: SourceFingerprint,
            messages: Vec<UnifiedMessage>,
            fallback_timestamp_indices: Vec<usize>,
            codex_incremental: Option<CodexIncrementalCache>,
        }

        let legacy_entry = LegacyCachedSourceEntry {
            parser_namespace: codex.namespace.to_string(),
            parser_version: codex.parser_version,
            path: CachedPath::from_path(source.path()),
            fingerprint: SourceFingerprint::from_path(source.path()).unwrap(),
            messages: vec![keyed_message(
                codex.namespace,
                "session",
                "msg_legacy_codex:req_legacy",
            )],
            fallback_timestamp_indices: Vec::new(),
            codex_incremental: None,
        };
        let payload = bincode::options().serialize(&vec![legacy_entry]).unwrap();
        let stale_key = CacheKey::new(codex, source.path()).shard();
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let stale_envelope = CachedShardEnvelope {
            format_version: 2,
            parser_namespace: codex.namespace.to_string(),
            parser_version: codex.parser_version,
            payload,
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &stale_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert!(
            matches!(read_shard(&stale_path, codex), ShardReadStatus::Stale),
            "a pre-bump-format Codex shard must be rejected by the format gate before its \
             payload — which no longer matches CachedSourceEntry's field layout — is ever \
             decoded, even though its namespace and parser_version still match current"
        );

        let loaded = SourceMessageCache::load();
        assert!(
            loaded.get(codex, source.path()).is_none(),
            "a stale-format shard is a cache miss, not a misread entry"
        );

        restore_cache_env(prev_env);
    }

    /// Write a shard for `source` under `identity` and hand back its path.
    fn seed_shard(
        identity: CacheIdentity,
        source: &Path,
        entries: Vec<CachedSourceEntry>,
    ) -> PathBuf {
        let payload = bincode::options().serialize(&entries).unwrap();
        let key = CacheKey::new(identity, source).shard();
        let path = shard_path(&cache_shard_dir().unwrap(), &key);
        ensure_cache_dir(path.parent().unwrap()).unwrap();
        let envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: identity.namespace.to_string(),
            parser_version: identity.parser_version,
            payload,
        };
        let mut writer = BufWriter::new(File::create(&path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &envelope)
            .unwrap();
        writer.flush().unwrap();
        path
    }

    /// Everywhere but Claude a version bump is meant to run cold.
    #[test]
    #[serial_test::serial]
    fn test_a_non_retaining_namespace_still_goes_stale_on_a_version_bump() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"legacy codex transcript\n");
        let codex = CacheIdentity::for_client(ClientId::Codex);
        let older = CacheIdentity {
            namespace: codex.namespace,
            parser_version: codex.parser_version - 1,
        };

        let entry = CachedSourceEntry::new(
            older,
            source.path(),
            SourceFingerprint::from_path(source.path()).unwrap(),
            vec![keyed_message(codex.namespace, "session", "msg_codex:req")],
            Vec::new(),
            None,
        );
        let path = seed_shard(older, source.path(), vec![entry]);

        assert!(
            matches!(read_shard(&path, codex), ShardReadStatus::Stale),
            "only a namespace that retains history is worth migrating"
        );

        restore_cache_env(prev_env);
    }

    /// A pre-bump entry is hidden from `get`, so every reader re-parses, while
    /// its messages stay reachable for retention to draw on.
    #[test]
    #[serial_test::serial]
    fn test_a_pre_bump_entry_is_hidden_from_get_but_its_history_is_not() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"claude transcript\n");
        let claude = CacheIdentity::for_client(ClientId::Claude);
        let older = CacheIdentity {
            namespace: claude.namespace,
            parser_version: claude.parser_version - 1,
        };

        let entry = CachedSourceEntry::new(
            older,
            source.path(),
            SourceFingerprint::from_path(source.path()).unwrap(),
            vec![keyed_message(claude.namespace, "session", "msg_live:req")],
            Vec::new(),
            None,
        );
        let path = seed_shard(older, source.path(), vec![entry]);

        assert!(
            matches!(read_shard(&path, claude), ShardReadStatus::Loaded(_)),
            "the shard decodes even though its entries are behind"
        );
        let loaded = SourceMessageCache::load();
        assert!(
            loaded.get(claude, source.path()).is_none(),
            "a pre-bump entry is not a source this build would produce"
        );
        assert_eq!(
            loaded.retainable_history(claude, source.path()).len(),
            1,
            "its messages are still the only copy retention could draw on"
        );

        restore_cache_env(prev_env);
    }

    /// The rewrite a load queues carries forward only what the scan touched,
    /// so a path the scan never reaches is where history is lost for good.
    #[test]
    #[serial_test::serial]
    fn test_a_migrated_entry_survives_a_save_that_never_reparsed_it() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"claude transcript\n");
        let claude = CacheIdentity::for_client(ClientId::Claude);
        let older = CacheIdentity {
            namespace: claude.namespace,
            parser_version: claude.parser_version - 1,
        };

        let entry = CachedSourceEntry::new(
            older,
            source.path(),
            SourceFingerprint::from_path(source.path()).unwrap(),
            vec![
                keyed_message(claude.namespace, "session", "msg_live:req_live"),
                keyed_message(claude.namespace, "session", "msg_kept:req_kept"),
            ],
            Vec::new(),
            None,
        )
        .with_retained_keys(HashSet::from(["msg_kept:req_kept".to_string()]));
        seed_shard(older, source.path(), vec![entry]);

        // A scan that never reaches this path: load, then save.
        let mut cache = SourceMessageCache::load();
        assert!(
            !cache.dirty,
            "a pre-bump entry is kept as it is, so there is nothing to rewrite"
        );
        cache.save_if_dirty();

        let reloaded = SourceMessageCache::load();
        assert_eq!(
            reloaded.retainable_history(claude, source.path()).len(),
            2,
            "history that only the cache holds must outlive the save"
        );
        assert!(
            reloaded.get(claude, source.path()).is_none(),
            "still behind the current version, so a reader still re-parses"
        );

        restore_cache_env(prev_env);
    }

    /// Pins the downgrade loss documented in the upgrade plan: a shard written
    /// at Claude pv 5 is Stale to an engine that only knows pv 4, so that
    /// engine rewrites it from an empty map and drops the retained-only turns.
    /// Restoring the pre-upgrade `claude/` backup is the only lossless rollback.
    #[test]
    #[serial_test::serial]
    fn test_a_claude_pv5_shard_read_with_a_pv4_identity_is_stale() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"claude transcript\n");
        let claude = CacheIdentity::for_client(ClientId::Claude);
        assert_eq!(claude.parser_version, 5);

        let entry = CachedSourceEntry::new(
            claude,
            source.path(),
            SourceFingerprint::from_path(source.path()).unwrap(),
            vec![keyed_message(
                claude.namespace,
                "session",
                "msg_kept:req_kept",
            )],
            Vec::new(),
            None,
        )
        .with_retained_keys(HashSet::from(["msg_kept:req_kept".to_string()]));
        let path = seed_shard(claude, source.path(), vec![entry]);

        assert!(matches!(
            read_shard(&path, claude),
            ShardReadStatus::Loaded(_)
        ));
        let pv4 = CacheIdentity {
            namespace: claude.namespace,
            parser_version: 4,
        };
        assert!(
            matches!(read_shard(&path, pv4), ShardReadStatus::Stale),
            "a downgrade cannot read what a newer build wrote"
        );

        restore_cache_env(prev_env);
    }

    /// Shared body for the Grok same-fingerprint parser-invalidation tests:
    /// a shard written under an older parser version, with an unchanged
    /// source file, must be treated as stale and cold-rebuilt rather than
    /// trusted. Parameterized over the stale version so both the v1->v2 and
    /// v2->v3 (generation-scoped parent retro attribution) invalidations are
    /// covered.
    fn run_grok_parser_same_fingerprint_rebuild(stale_parser_version: u32) {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let source = source_dir.path().join("unified.jsonl");
        std::fs::write(
            &source,
            concat!(
                "{\"ts\":\"2023-11-14T22:13:20Z\",\"pid\":7,\"sid\":\"child-cache\",\"msg\":\"shell.turn.inference_done\",\"ctx\":{\"loop_index\":1,\"prompt_tokens\":10,\"completion_tokens\":2}}\n",
                "{\"ts\":\"2023-11-14T22:13:21Z\",\"pid\":7,\"msg\":\"subagent completed\",\"ctx\":{\"subagent_id\":\"child-cache\",\"effective_model\":\"grok-4.7\"}}\n",
            ),
        )
        .unwrap();
        let current = CacheIdentity::for_client(ClientId::Grok);
        let stale = CacheIdentity {
            namespace: current.namespace,
            parser_version: stale_parser_version,
        };
        let fingerprint = SourceFingerprint::from_grok_path(&source).unwrap();
        let stale_message = UnifiedMessage::new(
            "grok",
            "grok-unknown",
            "xai",
            "child-cache",
            1_700_000_000_000,
            TokenBreakdown {
                input: 10,
                output: 2,
                ..Default::default()
            },
            0.0,
        );
        let stale_entry = CachedSourceEntry::new(
            stale,
            &source,
            fingerprint.clone(),
            vec![stale_message],
            Vec::new(),
            None,
        );
        let payload = bincode::options().serialize(&vec![stale_entry]).unwrap();
        let stale_key = CacheKey::new(current, &source).shard();
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let stale_envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: stale.namespace.to_string(),
            parser_version: stale.parser_version,
            payload,
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &stale_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert_eq!(
            SourceFingerprint::from_grok_path(&source).unwrap(),
            fingerprint,
            "the parser-only invalidation must rebuild an unchanged source"
        );
        assert!(matches!(
            read_shard(&stale_path, current),
            ShardReadStatus::Stale
        ));
        let mut cache = SourceMessageCache::load();
        assert!(cache.get(current, &source).is_none());

        let rebuilt_messages = crate::sessions::grok::parse_grok_unified_log_file(&source);
        assert_eq!(rebuilt_messages.len(), 1);
        assert_eq!(rebuilt_messages[0].model_id, "grok-4.7");
        cache.insert(CachedSourceEntry::new(
            current,
            &source,
            fingerprint,
            rebuilt_messages.clone(),
            Vec::new(),
            None,
        ));
        cache.save_if_dirty();

        let loaded = SourceMessageCache::load();
        assert_eq!(
            loaded.get(current, &source).unwrap().messages,
            rebuilt_messages
        );
        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_grok_parser_v1_same_fingerprint_rebuilds_model_attribution() {
        run_grok_parser_same_fingerprint_rebuild(1);
    }

    /// Cursor parser identity 3 -> 4: events whose model starts with `grok-bot`
    /// are tagged client `grok-bot` instead of `cursor`. A synced or CLI
    /// `usage*.json` is unchanged on disk, so its fingerprint is unchanged and
    /// only the identity bump can deliver the new tag to a cached parse.
    ///
    /// The control step caches the old-tag parse at the CURRENT identity and
    /// shows it is served as a hit (so the harness is not inert); relabelling
    /// the same shard to parser_version 3 must then force a re-parse.
    #[test]
    #[serial_test::serial]
    fn test_cursor_parser_v3_same_fingerprint_reparses_grok_bot_tag() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_home = TempDir::new().unwrap();
        let cache_dir = source_home.path().join(".config/tokscale/cursor-cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let source = cache_dir.join("usage.json");
        std::fs::write(
            &source,
            r#"{"usageEventsDisplay":[{"timestamp":"1760000000000","model":"grok-bot-default","kind":"k","conversationId":"bot-1","tokenUsage":{"inputTokens":100,"outputTokens":10,"totalCents":200}}]}"#,
        )
        .unwrap();
        let home = source_home.path().to_str().unwrap().to_string();
        let parse = || {
            let pricing =
                crate::pricing::PricingService::new(Default::default(), Default::default());
            crate::parse_all_messages_with_pricing_with_env_strategy(
                &home,
                // Both ids: the materialized path keeps only requested clients,
                // and the tag decides which of the two a message carries.
                &["cursor".to_string(), "grok-bot".to_string()],
                Some(&pricing),
                false,
                &crate::scanner::ScannerSettings::default(),
                None,
            )
        };
        let current = CacheIdentity::for_client(ClientId::Cursor);

        // Populate the cache with a current parse, then rewrite its message to
        // what a parser_version 3 build cached: client `cursor`.
        let first = parse();
        // Key the cache by the scanner's own spelling of the path (mixed
        // separators on Windows), not the one the fixture was written with.
        let source = crate::scanner::scan_all_clients_with_scanner_settings(
            &home,
            &["cursor".to_string()],
            false,
            &crate::scanner::ScannerSettings::default(),
        )
        .get(ClientId::Cursor)[0]
            .clone();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].client, "grok-bot");
        let mut cache = SourceMessageCache::load();
        let entry = cache
            .get(current, &source)
            .expect("cursor shard written")
            .clone();
        let mut old_messages = entry.messages.clone();
        old_messages[0].client = "cursor".to_string();
        cache.insert(CachedSourceEntry::new(
            current,
            &source,
            entry.fingerprint.clone(),
            old_messages,
            entry.fallback_timestamp_indices.clone(),
            None,
        ));
        cache.save_if_dirty();

        // Control: same identity, unchanged source -> the cached old tag is served.
        assert_eq!(
            parse()[0].client,
            "cursor",
            "control: cache hit serves the old tag"
        );

        // The shard as a parser_version 3 build left it -> stale -> re-parsed.
        set_shard_parser_version_for_test(current, 3);
        assert_eq!(parse()[0].client, "grok-bot");
        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_grok_parser_v2_same_fingerprint_rebuilds_model_attribution() {
        run_grok_parser_same_fingerprint_rebuild(2);
    }

    /// Parser 4 stored Grok's reported cost ten times too high and counted
    /// reasoning twice. A finished session keeps its fingerprint, so only the
    /// version bump replaces that entry.
    #[test]
    #[serial_test::serial]
    fn test_grok_parser_v4_same_fingerprint_rebuilds_cost_and_reasoning() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_home = TempDir::new().unwrap();
        let session_dir = source_home
            .path()
            .join(".grok/sessions/%2Fworkspace/session-v4");
        std::fs::create_dir_all(&session_dir).unwrap();
        let source = session_dir.join("updates.jsonl");
        std::fs::write(
            &source,
            "{\"method\":\"session/update\",\"params\":{\"sessionId\":\"session-v4\",\"update\":{\"sessionUpdate\":\"turn_completed\",\"prompt_id\":\"p1\",\"usage\":{\"inputTokens\":372794,\"outputTokens\":8021,\"totalTokens\":380815,\"cachedReadTokens\":314112,\"reasoningTokens\":4144,\"costUsdTicks\":2597236000,\"modelUsage\":{\"grok-4.5-build\":{\"inputTokens\":372794,\"outputTokens\":8021,\"totalTokens\":380815,\"cachedReadTokens\":314112,\"reasoningTokens\":4144,\"costUsdTicks\":2597236000}}}},\"_meta\":{\"agentTimestampMs\":1700000002000}}}\n",
        )
        .unwrap();

        // Key the cache by the scanner's own spelling of the path (mixed
        // separators on Windows), not the one the fixture was written with.
        // Otherwise the parser 4 entry below is never looked up there.
        let home = source_home.path().to_str().unwrap();
        let source = crate::scanner::scan_all_clients_with_scanner_settings(
            home,
            &["grok".to_string()],
            false,
            &crate::scanner::ScannerSettings::default(),
        )
        .get(ClientId::Grok)[0]
            .clone();

        let current = CacheIdentity::for_client(ClientId::Grok);
        let v4 = CacheIdentity {
            namespace: current.namespace,
            parser_version: 4,
        };
        let mut v4_message = UnifiedMessage::new_with_dedup(
            "grok",
            "grok-4.5-build",
            "xai",
            "session-v4",
            1_700_000_002_000,
            TokenBreakdown {
                input: 58_682,
                output: 8_021,
                cache_read: 314_112,
                reasoning: 4_144,
                ..Default::default()
            },
            2.597236,
            Some("grok:session-v4:turn:p1".to_string()),
        );
        v4_message.mark_provider_reported_cost();
        let fingerprint = SourceFingerprint::from_grok_path(&source).unwrap();
        let v4_entry =
            CachedSourceEntry::new(v4, &source, fingerprint, vec![v4_message], Vec::new(), None);
        let shard = shard_path(
            &cache_shard_dir().unwrap(),
            &CacheKey::new(v4, &source).shard(),
        );
        ensure_cache_dir(shard.parent().unwrap()).unwrap();
        write_shard_with_limit(&shard, v4, &[v4_entry], MAX_CACHE_SHARD_BYTES).unwrap();

        let mut streamed = Vec::new();
        crate::scan_messages_streaming(
            home,
            &["grok".to_string()],
            None,
            false,
            &crate::scanner::ScannerSettings::default(),
            &|_m: &UnifiedMessage| true,
            &mut |m: &UnifiedMessage| streamed.push(m.clone()),
        );

        assert_eq!(streamed.len(), 1);
        assert!(
            (streamed[0].cost - 0.2597236).abs() < 1e-12,
            "got {}",
            streamed[0].cost
        );
        assert_eq!(streamed[0].tokens.output, 3_877);
        assert_eq!(streamed[0].tokens.reasoning, 4_144);
        assert_eq!(streamed[0].tokens.total(), 380_815);
        match read_shard(&shard, current) {
            ShardReadStatus::Loaded(entries) => {
                assert_eq!(entries.len(), 1);
                assert_eq!(entries[0].parser_version, 5);
            }
            _ => panic!("the scan must rewrite the shard at the current version"),
        }

        restore_cache_env(prev_env);
    }

    /// Codex parser identity 5 -> 6: turn detection now also recognizes the
    /// `item_completed` `UserMessage` payload Codex 0.145+ emits instead of a
    /// `user_message` event.
    ///
    /// Every rollout a user already has is unchanged on disk, so its
    /// fingerprint is unchanged, so the only thing that can make the
    /// correction reach it is the identity bump. A test that parses a fresh
    /// file proves the parser; this proves the delivery. Without the bump the
    /// stale entry below is served as a hit and `is_turn_start` stays false
    /// forever.
    #[test]
    #[serial_test::serial]
    fn test_codex_parser_v5_same_fingerprint_rebuilds_item_completed_turns() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let source = source_dir
            .path()
            .join("rollout-2026-01-01T00-00-00-abc.jsonl");
        std::fs::write(
            &source,
            concat!(
                r#"{"timestamp":"2026-01-01T00:00:01Z","type":"turn_context","payload":{"model":"gpt-5.2"}}"#,
                "\n",
                r#"{"timestamp":"2026-01-01T00:00:02Z","type":"event_msg","payload":{"type":"item_completed","item":{"type":"UserMessage","content":[{"type":"text","text":"hello"}]}}}"#,
                "\n",
                r#"{"timestamp":"2026-01-01T00:00:03Z","type":"event_msg","payload":{"type":"token_count","info":{"last_token_usage":{"input_tokens":10,"cached_input_tokens":2,"output_tokens":3}}}}"#,
                "\n",
            ),
        )
        .unwrap();

        let current = CacheIdentity::for_client(ClientId::Codex);
        assert_eq!(
            current.parser_version, 6,
            "this regression is pinned to the identity the fix ships under"
        );
        let stale = CacheIdentity {
            namespace: current.namespace,
            parser_version: 5,
        };
        let fingerprint = SourceFingerprint::from_path(&source).unwrap();

        // What a version-5 parse of that same file produced: the usage, with
        // no turn marker.
        let mut stale_message = UnifiedMessage::new(
            "codex",
            "gpt-5.2",
            "openai",
            "abc",
            1_767_225_601_000,
            TokenBreakdown {
                input: 8,
                output: 3,
                cache_read: 2,
                ..Default::default()
            },
            0.0,
        );
        stale_message.is_turn_start = false;
        let stale_entry = CachedSourceEntry::new(
            stale,
            &source,
            fingerprint.clone(),
            vec![stale_message],
            Vec::new(),
            None,
        );
        let payload = bincode::options().serialize(&vec![stale_entry]).unwrap();
        let stale_key = CacheKey::new(current, &source).shard();
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let stale_envelope = CachedShardEnvelope {
            format_version: CACHE_FORMAT_VERSION,
            parser_namespace: stale.namespace.to_string(),
            parser_version: stale.parser_version,
            payload,
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &stale_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert_eq!(
            SourceFingerprint::from_path(&source).unwrap(),
            fingerprint,
            "the source is untouched, so only the identity can force a rebuild"
        );
        assert!(matches!(
            read_shard(&stale_path, current),
            ShardReadStatus::Stale
        ));
        let mut cache = SourceMessageCache::load();
        assert!(
            cache.get(current, &source).is_none(),
            "a version-5 entry must not be served to a version-6 reader"
        );

        let rebuilt = crate::sessions::codex::parse_codex_file(&source);
        assert_eq!(rebuilt.len(), 1);
        assert!(
            rebuilt[0].is_turn_start,
            "the cold rebuild is what carries the correction to an existing user"
        );
        cache.insert(CachedSourceEntry::new(
            current,
            &source,
            fingerprint,
            rebuilt.clone(),
            Vec::new(),
            None,
        ));
        cache.save_if_dirty();

        let loaded = SourceMessageCache::load();
        assert_eq!(loaded.get(current, &source).unwrap().messages, rebuilt);
        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_format_one_shard_is_stale_without_hiding_format_two_namespace() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let (format_one_path, valid_path) = write_sources_in_distinct_shards(&source_dir, identity);
        let codex = CacheIdentity::for_client(ClientId::Codex);

        let mut seed = SourceMessageCache::default();
        seed.insert(test_entry(identity, &valid_path, "format-two-session"));
        seed.save_if_dirty();

        let stale_key = CacheShardKey {
            namespace: codex.namespace.to_string(),
            index: CacheKey::new(codex, &format_one_path).shard().index,
        };
        let stale_path = shard_path(&cache_shard_dir().unwrap(), &stale_key);
        ensure_cache_dir(stale_path.parent().unwrap()).unwrap();
        let format_one_envelope = CachedShardEnvelope {
            format_version: 1,
            parser_namespace: codex.namespace.to_string(),
            parser_version: codex.parser_version,
            payload: b"deliberately invalid format-1 payload".to_vec(),
        };
        let mut writer = BufWriter::new(File::create(&stale_path).unwrap());
        bincode::options()
            .serialize_into(&mut writer, &format_one_envelope)
            .unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert!(matches!(
            read_shard(&stale_path, codex),
            ShardReadStatus::Stale
        ));
        let mut loaded = SourceMessageCache::load();
        assert!(loaded.get(identity, &valid_path).is_some());
        assert!(loaded.rewrite_shards.contains(&stale_key));

        loaded.save_if_dirty();
        assert!(matches!(
            read_shard(&stale_path, codex),
            ShardReadStatus::Loaded(entries) if entries.is_empty()
        ));
        assert!(SourceMessageCache::load()
            .get(identity, &valid_path)
            .is_some());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_explicit_invalidation_of_existing_path_persists() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source = write_temp_file(b"still exists\n");
        let identity = CacheIdentity::for_client(ClientId::Claude);

        let mut seed = SourceMessageCache::default();
        seed.insert(test_entry(identity, source.path(), "session-1"));
        seed.save_if_dirty();
        assert!(SourceMessageCache::load()
            .get(identity, source.path())
            .is_some());

        let mut cache = SourceMessageCache::load();
        cache.remove(identity, source.path());
        cache.save_if_dirty();

        assert!(
            source.path().is_file(),
            "invalidation must not remove the source"
        );
        assert!(SourceMessageCache::load()
            .get(identity, source.path())
            .is_none());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_stale_invalidation_preserves_concurrently_refreshed_entry() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let path = source_dir.path().join("session.jsonl");
        let identity = CacheIdentity::for_client(ClientId::Claude);
        std::fs::write(&path, b"old\n").unwrap();

        let mut seed = SourceMessageCache::default();
        seed.insert(test_entry(identity, &path, "old-session"));
        seed.save_if_dirty();

        let mut stale_invalidator = SourceMessageCache::load();
        stale_invalidator.remove(identity, &path);

        std::fs::write(&path, b"fresh-content\n").unwrap();
        let mut fresh_writer = SourceMessageCache::load();
        fresh_writer.insert(test_entry(identity, &path, "fresh-session"));
        fresh_writer.save_if_dirty();

        stale_invalidator.save_if_dirty();

        let loaded = SourceMessageCache::load();
        assert_eq!(
            loaded.get(identity, &path).unwrap().messages[0].session_id,
            "fresh-session"
        );

        restore_cache_env(prev_env);
    }

    #[test]
    fn test_prune_missing_files_removes_deleted_entries() {
        let file = write_temp_file(b"{}\n");
        let path = file.path().to_path_buf();
        let identity = CacheIdentity::for_client(ClientId::Claude);

        let mut cache = SourceMessageCache::default();
        cache.insert(test_entry(identity, &path, "session-1"));

        std::fs::remove_file(&path).unwrap();
        cache.set_scan_roots(vec![path.parent().unwrap().to_path_buf()]);
        cache.prune_missing_files();

        assert!(cache.entries.is_empty());
    }

    #[test]
    #[serial_test::serial]
    fn test_fallback_cache_dir_prefers_runtime_dir() {
        let runtime_dir = TempDir::new().unwrap();
        let original_xdg_runtime_dir = std::env::var("XDG_RUNTIME_DIR").ok();
        restore_env_var("XDG_RUNTIME_DIR", Some(runtime_dir.path()));

        {
            assert_eq!(
                fallback_cache_dir(),
                Some(runtime_dir.path().join("tokscale"))
            );
        }

        restore_env_var("XDG_RUNTIME_DIR", original_xdg_runtime_dir);
    }

    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_marks_cache_clean() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        let mut cache = SourceMessageCache::default();
        assert!(!cache.dirty);

        {
            let file = write_temp_file(b"{}\n");
            let identity = CacheIdentity::for_client(ClientId::Claude);
            cache.insert(test_entry(identity, file.path(), "session-1"));
            assert!(cache.dirty);

            cache.save_if_dirty();
            assert!(!cache.dirty);
        }

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_merges_concurrent_writers() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let (path_one, path_two) = write_sources_in_same_shard(&source_dir, identity);
            assert_eq!(
                CacheKey::new(identity, &path_one).shard(),
                CacheKey::new(identity, &path_two).shard()
            );

            let mut writer_one = SourceMessageCache::load();
            let mut writer_two = SourceMessageCache::load();

            writer_one.insert(test_entry(identity, &path_one, "session-1"));
            writer_two.insert(test_entry(identity, &path_two, "session-2"));

            writer_one.save_if_dirty();
            writer_two.save_if_dirty();

            let loaded = SourceMessageCache::load();
            assert!(loaded.get(identity, &path_one).is_some());
            assert!(loaded.get(identity, &path_two).is_some());
        }

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_preserves_recreated_path_from_concurrent_writer() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("session.jsonl");
            std::fs::write(&path, b"{\"id\":\"old\"}\n").unwrap();
            let identity = CacheIdentity::for_client(ClientId::Claude);

            let mut seed = SourceMessageCache::default();
            seed.insert(test_entry(identity, &path, "old-session"));
            seed.save_if_dirty();

            let mut stale_deleter = SourceMessageCache::load();
            std::fs::remove_file(&path).unwrap();
            stale_deleter.prune_missing_files();

            std::fs::write(&path, b"{\"id\":\"fresh\"}\n").unwrap();
            let mut fresh_writer = SourceMessageCache::load();
            fresh_writer.insert(test_entry(identity, &path, "fresh-session"));
            fresh_writer.save_if_dirty();

            stale_deleter.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded
                .get(identity, &path)
                .expect("recreated source cache entry should survive stale delete");
            assert_eq!(entry.messages[0].session_id, "fresh-session");
        }

        restore_cache_env(prev_env);
    }

    /// A Claude entry can hold assistant turns the live transcript no longer
    /// contains. Two writers therefore hold genuinely different histories for
    /// one path, and the last writer must union the stored history rather than
    /// retire it with a wholesale replace.
    ///
    /// The key this test rescues (`dropped`) is tagged retained in `first`, so
    /// the assertion actually exercises `absorb_retained_history` carrying
    /// provenance across — not just the message surviving under whichever
    /// label the union happens to attach. Without this, the test would still
    /// pass even if `absorb_retained_history` dropped `stored.retained_keys`
    /// entirely and always labeled an absorbed key live.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_unions_retained_history_for_the_same_path() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("conversation.jsonl");
            std::fs::write(&path, b"{\"id\":\"live\"}\n").unwrap();
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let shared = keyed_message(namespace, "session", "msg_shared:req_shared");
            let dropped = keyed_message(namespace, "session", "msg_dropped:req_dropped");

            let mut first = SourceMessageCache::load();
            first.insert(
                entry_with_messages(identity, &path, vec![shared.clone(), dropped])
                    .with_retained_keys(HashSet::from(["msg_dropped:req_dropped".to_string()])),
            );
            first.save_if_dirty();

            let mut second = SourceMessageCache::load();
            second.insert(entry_with_messages(identity, &path, vec![shared]));
            second.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            let keys: HashSet<&str> = entry
                .messages
                .iter()
                .filter_map(|message| message.dedup_key.as_deref())
                .collect();
            assert!(keys.contains("msg_dropped:req_dropped"));
            assert_eq!(
                entry.messages.len(),
                2,
                "the shared turn must not duplicate"
            );
            assert!(
                entry.retained_keys.contains("msg_dropped:req_dropped"),
                "the absorbed key's retained provenance must survive the union, not just the \
                 message content"
            );
        }

        restore_cache_env(prev_env);
    }

    /// Inverse of the union case above: the same key is live in one writer's
    /// entry and retained in the other's. Regardless of which side is
    /// `self` and which is `stored`, the merged label must be live — a
    /// concurrent writer that actually reparsed the key from live content is
    /// authoritative over a carried-forward retained copy of the same key.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_prefers_live_over_retained_for_a_key_both_writers_describe() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("conversation.jsonl");
            std::fs::write(&path, b"{\"id\":\"live\"}\n").unwrap();
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let shared = keyed_message(namespace, "session", "msg_shared:req_shared");

            // `first` retains the shared key (a carried-forward partial);
            // `second` — the last writer — saw it live.
            let mut first = SourceMessageCache::load();
            first.insert(
                entry_with_messages(identity, &path, vec![shared.clone()])
                    .with_retained_keys(HashSet::from(["msg_shared:req_shared".to_string()])),
            );
            first.save_if_dirty();

            let mut second = SourceMessageCache::load();
            second.insert(entry_with_messages(identity, &path, vec![shared]));
            second.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(
                entry.messages.len(),
                1,
                "the shared turn must not duplicate"
            );
            assert!(
                !entry.retained_keys.contains("msg_shared:req_shared"),
                "a key the last writer saw live must not be left labeled retained, even though \
                 an earlier writer's entry retained it"
            );
        }

        restore_cache_env(prev_env);

        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("conversation.jsonl");
            std::fs::write(&path, b"{\"id\":\"live\"}\n").unwrap();
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let shared = keyed_message(namespace, "session", "msg_shared:req_shared");

            // Same conflict, opposite arrival order: the last writer is the
            // one that retained the key, `stored` (the earlier, on-disk
            // entry) saw it live.
            let mut first = SourceMessageCache::load();
            first.insert(entry_with_messages(identity, &path, vec![shared.clone()]));
            first.save_if_dirty();

            let mut second = SourceMessageCache::load();
            second.insert(
                entry_with_messages(identity, &path, vec![shared])
                    .with_retained_keys(HashSet::from(["msg_shared:req_shared".to_string()])),
            );
            second.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(
                entry.messages.len(),
                1,
                "the shared turn must not duplicate"
            );
            assert!(
                !entry.retained_keys.contains("msg_shared:req_shared"),
                "a key an earlier writer saw live must not be left labeled retained just because \
                 the last writer's own entry retained it"
            );
        }

        restore_cache_env(prev_env);
    }

    /// Two writers can straddle both an in-place transcript rewrite and an
    /// unrelated `cc-mirror/variant.json` edit (a provider switch, say)
    /// landing in between. The absorbed message's client/provider/workspace
    /// must reflect the *current* on-disk variant, not whatever `stored` was
    /// first cached with — otherwise nothing ever refreshes it, since
    /// `refresh_retained_message_context` only runs at parse time and the
    /// save-merge path is the only place that ever sees `stored`'s content
    /// again.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_refreshes_absorbed_message_metadata_against_current_variant() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let variant_dir = temp_home.path().join(".cc-mirror").join("work-variant");
            let config_dir = variant_dir.join("config");
            let path = config_dir
                .join("projects")
                .join("-Users-example-work")
                .join("session.jsonl");
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"{\"id\":\"pre-rewrite\"}\n").unwrap();
            std::fs::write(
                variant_dir.join("variant.json"),
                serde_json::json!({
                    "name": "work-variant",
                    "provider": "openai",
                    "configDir": config_dir,
                })
                .to_string(),
            )
            .unwrap();

            let identity = CacheIdentity::for_client(ClientId::Claude);
            let absorbed_key = "msg_absorbed:req_absorbed";
            let stale_message = UnifiedMessage::new_with_dedup(
                "cc-mirror/work-variant",
                "claude-3-5-sonnet",
                "openai",
                "session-1",
                1,
                TokenBreakdown {
                    input: 1,
                    output: 2,
                    ..Default::default()
                },
                0.0,
                Some(absorbed_key.to_string()),
            );

            // Writer one caches the pre-rewrite generation, retaining the
            // turn the in-place rewrite is about to drop.
            let mut first = SourceMessageCache::load();
            first.insert(
                entry_with_messages(identity, &path, vec![stale_message])
                    .with_retained_keys(HashSet::from([absorbed_key.to_string()])),
            );
            first.save_if_dirty();

            // The rewrite lands (dropping the turn from the live file), and a
            // related-metadata edit — a variant provider switch — lands
            // alongside it.
            std::fs::write(&path, b"{\"id\":\"post-rewrite\"}\n").unwrap();
            std::fs::write(
                variant_dir.join("variant.json"),
                serde_json::json!({
                    "name": "work-variant",
                    "provider": "zai",
                    "configDir": config_dir,
                })
                .to_string(),
            )
            .unwrap();

            // Writer two's own parse of the new generation found nothing (the
            // fixture never runs the real parser); its cache entry gets
            // saved and absorbs the retained turn from `first` on merge.
            let mut second = SourceMessageCache::load();
            second.insert(entry_with_messages(identity, &path, Vec::new()));
            second.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(entry.messages.len(), 1, "the retained turn must survive");
            assert_eq!(
                entry.messages[0].provider_id, "zai",
                "an absorbed message must carry the current variant's provider, not the stale \
                 one it was first cached with"
            );

            // A following cache-hit scan serves the persisted entry as-is —
            // the refreshed metadata must already be what got saved, not
            // something a live re-parse would still need to fix up.
            let rehit = SourceMessageCache::load();
            let rehit_entry = rehit
                .get(identity, &path)
                .expect("cache hit should still see the entry");
            assert_eq!(rehit_entry.messages[0].provider_id, "zai");
        }

        restore_cache_env(prev_env);
    }

    /// Regression for the finding that clearing `retained_keys`' label
    /// without replacing `self.messages`' content left the completed
    /// replay's token counts unabsorbed: the merged entry kept the
    /// partial's own content under a live label, which a following
    /// cache-hit scan would then treat as authoritative.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_prefers_live_message_content_not_just_the_cleared_label() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("conversation.jsonl");
            std::fs::write(&path, b"{\"id\":\"live\"}\n").unwrap();
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let key = "msg_shared:req_shared";
            let retained_partial = UnifiedMessage::new_with_dedup(
                namespace,
                "claude-3-5-sonnet",
                "anthropic",
                "session",
                1,
                TokenBreakdown {
                    input: 1,
                    output: 50,
                    ..Default::default()
                },
                0.0,
                Some(key.to_string()),
            );
            let completed_live = UnifiedMessage::new_with_dedup(
                namespace,
                "claude-3-5-sonnet",
                "anthropic",
                "session",
                1,
                TokenBreakdown {
                    input: 1,
                    output: 999,
                    ..Default::default()
                },
                0.0,
                Some(key.to_string()),
            );

            // `first` — the earlier, on-disk writer — saw the completed
            // replay live; `second`, the last writer being saved (`self` in
            // the merge), only holds a carried-forward retained partial for
            // the same key.
            let mut first = SourceMessageCache::load();
            first.insert(entry_with_messages(identity, &path, vec![completed_live]));
            first.save_if_dirty();

            let mut second = SourceMessageCache::load();
            second.insert(
                entry_with_messages(identity, &path, vec![retained_partial])
                    .with_retained_keys(HashSet::from([key.to_string()])),
            );
            second.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(
                entry.messages.len(),
                1,
                "the shared turn must not duplicate"
            );
            assert_eq!(
                entry.messages[0].tokens.output, 999,
                "the merged entry must carry the completed replay's token counts, not just a \
                 cleared retained label over the partial's own content"
            );
            assert!(!entry.retained_keys.contains(key));

            // A following cache-hit scan (a second load with no further
            // writes) must keep preferring the completed copy.
            let rescan = SourceMessageCache::load();
            let entry = rescan.get(identity, &path).expect("entry should survive");
            assert_eq!(entry.messages.len(), 1);
            assert_eq!(entry.messages[0].tokens.output, 999);
            assert!(!entry.retained_keys.contains(key));
        }

        restore_cache_env(prev_env);
    }

    /// Two writers can straddle an in-place transcript rewrite: one loads
    /// and saves the full pre-rewrite file, the other loads the freshly
    /// compacted file (whose parse never observed the turn compaction
    /// dropped, since its own cache load predated the first writer's save)
    /// and saves last. The two entries' fingerprints therefore differ, and
    /// the merge must not let that fingerprint mismatch discard the first
    /// writer's history — the dropped turn must survive, labeled retained
    /// relative to this (the second writer's) generation.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_rescues_history_across_a_straddled_rewrite_fingerprint_mismatch() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("conversation.jsonl");
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let dropped = UnifiedMessage::new_with_dedup(
                namespace,
                "claude-3-5-sonnet",
                "anthropic",
                "session",
                1,
                TokenBreakdown {
                    input: 1,
                    output: 777,
                    ..Default::default()
                },
                0.0,
                Some("msg_dropped:req_dropped".to_string()),
            );
            let kept = keyed_message(namespace, "session", "msg_kept:req_kept");

            // Writer FULL parses the whole pre-rewrite file and saves first.
            std::fs::write(&path, b"{\"id\":\"pre-rewrite\"}\n").unwrap();
            let mut full_writer = SourceMessageCache::load();
            full_writer.insert(entry_with_messages(
                identity,
                &path,
                vec![dropped.clone(), kept.clone()],
            ));
            full_writer.save_if_dirty();

            // Compaction changes the fingerprint and drops `dropped`'s turn.
            // Writer COMPACTED's own parse never saw it and saves last.
            std::fs::write(&path, b"{\"id\":\"compacted\"}\n").unwrap();
            let mut compacted_writer = SourceMessageCache::load();
            compacted_writer.insert(entry_with_messages(identity, &path, vec![kept]));
            compacted_writer.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(
                entry.messages.len(),
                2,
                "the dropped turn must survive a rewrite straddled by two writers"
            );
            let rescued = entry
                .messages
                .iter()
                .find(|message| message.dedup_key.as_deref() == Some("msg_dropped:req_dropped"))
                .expect("the dropped turn's content must be absorbed, not just its key");
            assert_eq!(
                rescued.tokens.output, 777,
                "the rescued message must carry the pre-rewrite writer's own content"
            );
            assert!(
                entry.retained_keys.contains("msg_dropped:req_dropped"),
                "a key absent from this generation's own parse must be labeled retained, \
                 whatever the other generation's entry called it"
            );
        }

        restore_cache_env(prev_env);
    }

    /// Straddle case the previous test doesn't cover: `self` does not just
    /// lack the key, it already holds its *own* copy of it — a partial turn
    /// parsed before the file was rewritten out from under it — while
    /// `stored` (the earlier writer's save) holds a completed replay of the
    /// same key under a different fingerprint. Discarding either side loses
    /// data once compaction removes the turn from the live file entirely, so
    /// the merge must reconcile the two copies' token counts field-by-field,
    /// the same way the parser folds same-file streaming duplicates —
    /// neither copy alone carries every field's true maximum.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_reconciles_token_counts_across_a_fingerprint_mismatch() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("conversation.jsonl");
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let key = "msg_shared:req_shared";

            // `completed` leads on output and cache_read; `partial` leads on
            // input. Neither field-set alone is the true maximum, so a fix
            // that just picks one whole message over the other would still
            // fail this.
            // Fixture changed for the #1396 input rule: a cache-bearing copy with a
            // positive input now wins `input` outright, so this completed copy is
            // silent about input (0) and the max still decides, which is what
            // this test is about.
            let completed = UnifiedMessage::new_with_dedup(
                namespace,
                "claude-3-5-sonnet",
                "anthropic",
                "session",
                1,
                TokenBreakdown {
                    input: 0,
                    output: 999,
                    cache_read: 10,
                    cache_write: 5,
                    reasoning: 0,
                    cache_write_1h: 0,
                },
                0.0,
                Some(key.to_string()),
            );
            // The completed record carries the finished timing; the partial
            // was snapshotted mid-response and has a shorter one. Neither is
            // the maximum on every field, so picking one whole message loses
            // something either way.
            let completed = {
                let mut m = completed;
                m.duration_ms = Some(4_200);
                m
            };
            let partial = UnifiedMessage::new_with_dedup(
                namespace,
                "claude-3-5-sonnet",
                "anthropic",
                "session",
                1,
                TokenBreakdown {
                    input: 100,
                    output: 50,
                    cache_read: 0,
                    cache_write: 0,
                    reasoning: 0,
                    cache_write_1h: 0,
                },
                0.0,
                Some(key.to_string()),
            );
            let partial = {
                let mut m = partial;
                m.duration_ms = Some(900);
                m
            };

            // Writer B parses the completed form and saves first, under this
            // generation's fingerprint.
            std::fs::write(&path, b"{\"id\":\"generation-b\"}\n").unwrap();
            let mut writer_b = SourceMessageCache::load();
            writer_b.insert(entry_with_messages(identity, &path, vec![completed]));
            writer_b.save_if_dirty();

            // The file changes generation again (a straddled rewrite), and
            // writer A — which had already parsed a stalled partial of the
            // same turn under its own earlier generation — saves last.
            std::fs::write(&path, b"{\"id\":\"generation-a\"}\n").unwrap();
            let mut writer_a = SourceMessageCache::load();
            writer_a.insert(entry_with_messages(identity, &path, vec![partial]));
            writer_a.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(
                entry.messages.len(),
                1,
                "the shared turn must not duplicate"
            );
            let merged = &entry.messages[0];
            assert_eq!(
                merged.tokens.input, 100,
                "input: partial's field was the max"
            );
            assert_eq!(
                merged.tokens.output, 999,
                "output: completed's field was the max"
            );
            assert_eq!(
                merged.duration_ms,
                Some(4_200),
                "duration: the completed timing must not be lost to the partial's shorter one"
            );
            assert_eq!(
                merged.tokens.cache_read, 10,
                "cache_read: completed's field was the max"
            );
            assert_eq!(
                merged.tokens.cache_write, 5,
                "cache_write: completed's field was the max"
            );

            // A following cache-hit scan (no further writes) must keep
            // reporting the reconciled figures, not just hold them in memory.
            let rescan = SourceMessageCache::load();
            let entry = rescan.get(identity, &path).expect("entry should survive");
            assert_eq!(entry.messages.len(), 1);
            let merged = &entry.messages[0];
            assert_eq!(merged.tokens.input, 100);
            assert_eq!(merged.tokens.output, 999);
            assert_eq!(merged.tokens.cache_read, 10);
            assert_eq!(merged.duration_ms, Some(4_200));
            assert_eq!(merged.tokens.cache_write, 5);
        }

        restore_cache_env(prev_env);
    }

    /// #1396: a bare prompt snapshot (whole-prompt `input`, no cache) saved
    /// last must not beat the cache-bearing completed copy's uncached remainder.
    #[test]
    #[serial_test::serial]
    fn test_save_merge_input_prefers_the_cache_bearing_copy_over_a_bare_snapshot() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("transcript.jsonl");
            std::fs::write(&path, b"{\"id\":\"one-generation\"}\n").unwrap();
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let key = "msg_shared:req_shared";

            let mut completed = keyed_message(namespace, "session", key);
            completed.tokens.input = 265;
            completed.tokens.cache_read = 42_000;
            let mut snapshot = keyed_message(namespace, "session", key);
            snapshot.tokens.input = 42_494;

            for message in [completed, snapshot] {
                let mut writer = SourceMessageCache::load();
                writer.insert(entry_with_messages(identity, &path, vec![message]));
                writer.save_if_dirty();
            }

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(entry.messages.len(), 1);
            assert_eq!(entry.messages[0].tokens.input, 265);
            assert_eq!(entry.messages[0].tokens.cache_read, 42_000);
        }
        restore_cache_env(prev_env);
    }

    /// Matching retained labels do not imply matching content. Writers
    /// spanning more than one rewrite can land a partial and a completed form
    /// of the same turn into a single fingerprint, both labeled retained. This
    /// used to fall through untouched on the reasoning that neither side
    /// outranked the other, which discarded the completed usage exactly the
    /// way the cross-fingerprint case did.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_reconciles_two_retained_copies_under_one_fingerprint() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("transcript.jsonl");
            // Written once and never changed, so both writers save under the
            // same fingerprint.
            std::fs::write(&path, b"{\"id\":\"one-generation\"}\n").unwrap();

            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let key = "msg_shared:req_shared";
            let retained: HashSet<String> = [key.to_string()].into_iter().collect();

            // Fixture changed for the #1396 input rule: a cache-bearing copy with a
            // positive input now wins `input` outright, so this completed copy is
            // silent about input (0) and the max still decides, which is what
            // this test is about.
            let mut completed = keyed_message(namespace, "session", key);
            completed.tokens.input = 0;
            completed.tokens.output = 999;
            completed.tokens.cache_read = 10;
            completed.duration_ms = Some(4_200);

            let mut partial = keyed_message(namespace, "session", key);
            partial.tokens.input = 100;
            partial.tokens.output = 50;
            partial.duration_ms = Some(900);

            let mut writer_b = SourceMessageCache::load();
            writer_b.insert(
                entry_with_messages(identity, &path, vec![completed])
                    .with_retained_keys(retained.clone()),
            );
            writer_b.save_if_dirty();

            let mut writer_a = SourceMessageCache::load();
            writer_a.insert(
                entry_with_messages(identity, &path, vec![partial])
                    .with_retained_keys(retained.clone()),
            );
            writer_a.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(
                entry.messages.len(),
                1,
                "the shared turn must not duplicate"
            );
            let merged = &entry.messages[0];
            assert_eq!(merged.tokens.input, 100, "input: partial held the max");
            assert_eq!(merged.tokens.output, 999, "output: completed held the max");
            assert_eq!(
                merged.tokens.cache_read, 10,
                "cache_read: completed held the max"
            );
            assert_eq!(
                merged.duration_ms,
                Some(4_200),
                "duration: the completed timing must survive"
            );
            assert!(
                entry.retained_keys.contains(key),
                "both copies were retained, so the merged one stays retained"
            );
        }
        restore_cache_env(prev_env);
    }

    /// Two scanners can fingerprint the same partial file and have the
    /// response complete between their parses, so two *live* copies can
    /// disagree under one fingerprint too. Preferring the stored one because
    /// it is live discards the completed usage whenever the completed writer
    /// saved last.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_reconciles_two_live_copies_under_one_fingerprint() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("transcript.jsonl");
            std::fs::write(&path, b"{\"id\":\"one-generation\"}\n").unwrap();

            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let key = "msg_shared:req_shared";

            // Neither writer labels the key retained: both parsed it live.
            let mut partial = keyed_message(namespace, "session", key);
            partial.tokens.input = 100;
            partial.tokens.output = 50;
            partial.duration_ms = Some(900);

            // Fixture changed for the #1396 input rule: a cache-bearing copy with a
            // positive input now wins `input` outright, so this completed copy is
            // silent about input (0) and the max still decides, which is what
            // this test is about.
            let mut completed = keyed_message(namespace, "session", key);
            completed.tokens.input = 0;
            completed.tokens.output = 999;
            completed.tokens.cache_read = 10;
            completed.duration_ms = Some(4_200);
            completed.cost = 0.25;
            // The full generation still had the preceding user row, so it saw
            // this reply as a turn start; the compacted parse does not.
            completed.is_turn_start = true;

            // The completed writer saves first, so its copy is the one already
            // on disk; the partial writer saves last and its entry is the one
            // doing the merging. This is the losing direction: whatever the
            // merge fails to pull across from the stored copy is gone.
            let mut writer_completed = SourceMessageCache::load();
            writer_completed.insert(entry_with_messages(identity, &path, vec![completed]));
            writer_completed.save_if_dirty();

            let mut writer_partial = SourceMessageCache::load();
            writer_partial.insert(entry_with_messages(identity, &path, vec![partial]));
            writer_partial.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(
                entry.messages.len(),
                1,
                "the shared turn must not duplicate"
            );
            let merged = &entry.messages[0];
            assert_eq!(merged.tokens.input, 100, "input: partial held the max");
            assert_eq!(merged.tokens.output, 999, "output: completed held the max");
            assert_eq!(
                merged.tokens.cache_read, 10,
                "cache_read: completed held the max"
            );
            assert_eq!(
                merged.duration_ms,
                Some(4_200),
                "duration: the completed timing must survive"
            );
            assert!(
                merged.is_turn_start,
                "turn start: a marker either side asserted must survive, or turn_count silently drops it"
            );
            assert_eq!(
                merged.cost, 0.25,
                "cost must track the reconciled tokens, not the copy this entry started from"
            );
            assert!(
                !entry.retained_keys.contains(key),
                "neither copy was retained, so the merged one is not either"
            );
        }
        restore_cache_env(prev_env);
    }

    /// A Claude tool-result key embeds the transcript stem. It cannot collapse
    /// against a replay under a forked filename, so save-time retention must
    /// leave it behind even though assistant history is unioned.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_does_not_union_path_scoped_keys() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("conversation.jsonl");
            std::fs::write(&path, b"{\"id\":\"live\"}\n").unwrap();
            let identity = CacheIdentity::for_client(ClientId::Claude);
            let namespace = ClientId::Claude.as_str();
            let shared = keyed_message(namespace, "session", "msg_shared:req_shared");
            let tool_result = keyed_message(
                namespace,
                "session",
                "claude:tool_result:conversation:tool_result:toolu_1",
            );

            let mut first = SourceMessageCache::load();
            first.insert(entry_with_messages(
                identity,
                &path,
                vec![shared.clone(), tool_result],
            ));
            first.save_if_dirty();

            let mut second = SourceMessageCache::load();
            second.insert(entry_with_messages(identity, &path, vec![shared]));
            second.save_if_dirty();

            let loaded = SourceMessageCache::load();
            let entry = loaded.get(identity, &path).expect("entry should survive");
            assert_eq!(entry.messages.len(), 1);
        }

        restore_cache_env(prev_env);
    }

    /// Non-retaining clients still replace a changed entry wholesale. The
    /// direct cross-namespace assertion also pins the guard: even a retaining
    /// Claude receiver must not absorb a stored entry owned by another client.
    #[test]
    #[serial_test::serial]
    fn test_save_if_dirty_still_replaces_entries_for_non_retaining_clients() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());

        {
            let source_dir = TempDir::new().unwrap();
            let path = source_dir.path().join("rollout.jsonl");
            std::fs::write(&path, b"{\"id\":\"live\"}\n").unwrap();
            let identity = CacheIdentity::for_client(ClientId::Codex);
            let namespace = ClientId::Codex.as_str();

            let mut first = SourceMessageCache::load();
            first.insert(entry_with_messages(
                identity,
                &path,
                vec![
                    keyed_message(namespace, "session", "codex-key-a"),
                    keyed_message(namespace, "session", "codex-key-b"),
                ],
            ));
            first.save_if_dirty();

            let mut second = SourceMessageCache::load();
            second.insert(entry_with_messages(
                identity,
                &path,
                vec![keyed_message(namespace, "session", "codex-key-a")],
            ));
            second.save_if_dirty();

            let loaded = SourceMessageCache::load();
            assert_eq!(loaded.get(identity, &path).unwrap().messages.len(), 1);

            let claude = CacheIdentity::for_client(ClientId::Claude);
            let mut current = entry_with_messages(
                claude,
                &path,
                vec![keyed_message(claude.namespace, "session", "claude-current")],
            );
            let foreign = entry_with_messages(
                identity,
                &path,
                vec![keyed_message(namespace, "session", "codex-foreign")],
            );
            current.absorb_retained_history(&foreign);
            assert_eq!(current.messages.len(), 1);
        }

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_parser_versions_are_identity_scoped() {
        assert_eq!(parser_version(ClientId::Codex), 6);
        assert_eq!(parser_version(ClientId::Jcode), 4);
        assert_eq!(parser_version(ClientId::Copilot), 6);
        assert_eq!(parser_version(ClientId::Grok), 5);
        // 2 is the OpenCode 2.x `session_v2` join-table fallback: a database
        // fingerprint unchanged since the `session`-only parse must re-parse
        // instead of replaying the dropped-empty result.
        assert_eq!(parser_version(ClientId::OpenCode), 2);
        for client in [
            ClientId::Amp,
            ClientId::MiMoCode,
            ClientId::Mux,
        ] {
            assert_eq!(
                parser_version(client),
                2,
                "{} parser version",
                client.as_str()
            );
        }
        // 3 is the `.zst` archive decode plus checkpoint exclusion (#1285,
        // #1293): unchanged archives must re-parse instead of replaying empty.
        assert_eq!(parser_version(ClientId::OpenClaw), 3);
        // 4 retags `grok-bot*` events (3 read the cache-write column as its own
        // bucket, #1154; usage-events JSON, #1247, has no bump of its own).
        assert_eq!(parser_version(ClientId::Cursor), 4);
        // 3 drops Pi entries cached for OMP files once `omp` owns that root
        // (2 carried the cross-session Pi dedup key, #1323).
        assert_eq!(parser_version(ClientId::Pi), 3);
        for client in [ClientId::RooCode, ClientId::KiloCode, ClientId::Cline] {
            // 2: per-message `modelInfo` identity (#1340); 3: cost provenance,
            // cache-overlap input and model-id provider (#1406).
            assert_eq!(parser_version(client), 3, "{}", client.as_str());
        }
        assert_eq!(parser_version(ClientId::Crush), 1);
        assert_eq!(parser_version(ClientId::Hermes), 1);
        // 2 splits Qwen's cached prefix and reasoning out of the prompt and
        // candidates (upstream #1527 + #1531, one step in this fork's numbering).
        assert_eq!(parser_version(ClientId::Qwen), 2);
        assert_eq!(parser_version(ClientId::Trae), 1);
        // 2 was RET-CLAUDE-001 retention; 3 dropped the tool_result char
        // estimate, which keeping migratable entries makes non-lossy; 4 reads
        // the 1h/5m cache-write split. Each of those changed what a parse
        // produces from an unchanged transcript, which is the whole reason
        // this number exists -- without the bump `get` treats a stale entry
        // as a hit and the new parse never runs. 5 is the S1a parser
        // correctness set (1h clamp after assembly, bare-snapshot input,
        // advisor iterations).
        assert_eq!(parser_version(ClientId::Claude), 5);
        // 2 was the transcript-weighted per-reply attribution split
        // (vendor-local numbering; never upstream's 7 — see UPSTREAM.md); 3
        // puts each reply's count on its own record.
        assert_eq!(parser_version(ClientId::Droid), 3);
        // 2 carries Kiro credits as provider-reported cost and source request
        // counts (#1342, credits half).
        assert_eq!(parser_version(ClientId::Kiro), 2);
        assert_eq!(CacheIdentity::synthetic().parser_version, 1);
        for client in ClientId::iter() {
            if !matches!(
                client,
                ClientId::Codex
                    | ClientId::Jcode
                    | ClientId::Copilot
                    | ClientId::Grok
                    | ClientId::Claude
                    | ClientId::Amp
                    | ClientId::Cursor
                    | ClientId::OpenClaw
                    | ClientId::MiMoCode
                    | ClientId::Mux
                    | ClientId::OpenCode
                    | ClientId::RooCode
                    | ClientId::KiloCode
                    | ClientId::Cline
                    | ClientId::Pi
                    | ClientId::Droid
                    | ClientId::Kiro
                    | ClientId::Qwen
            ) {
                assert_eq!(
                    parser_version(client),
                    1,
                    "{} parser version",
                    client.as_str()
                );
            }
        }
        assert!(ClientId::from_str("pi").is_some());
        assert!(CacheIdentity::current_for_namespace("devin").is_none());
    }

    #[test]
    fn test_cache_key_namespace_prevents_path_collision() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("same-source.jsonl");
        std::fs::write(&path, b"same\n").unwrap();
        let claude = CacheKey::new(CacheIdentity::for_client(ClientId::Claude), &path);
        let codex = CacheKey::new(CacheIdentity::for_client(ClientId::Codex), &path);
        assert_ne!(claude, codex);
        assert_ne!(claude.namespace, codex.namespace);
    }

    #[test]
    #[serial_test::serial]
    fn test_legacy_monolith_is_inert_and_untouched() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let legacy = cache_dir().unwrap().join("source-message-cache.bin");
        ensure_cache_dir(legacy.parent().unwrap()).unwrap();
        std::fs::write(&legacy, b"legacy sentinel bytes\n").unwrap();
        let before = std::fs::metadata(&legacy).unwrap();
        let bytes = std::fs::read(&legacy).unwrap();

        let mut cache = SourceMessageCache::load();
        let source = write_temp_file(b"cold-build\n");
        cache.insert(test_entry(
            CacheIdentity::for_client(ClientId::Claude),
            source.path(),
            "cold",
        ));
        cache.save_if_dirty();

        assert_eq!(std::fs::read(&legacy).unwrap(), bytes);
        let after = std::fs::metadata(&legacy).unwrap();
        assert_eq!(before.len(), after.len());
        assert_eq!(before.modified().unwrap(), after.modified().unwrap());
        assert!(cache_shard_dir().unwrap().is_dir());
        assert!(cache_shard_dir().unwrap().join("claude").is_dir());
        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_oversized_shard_is_isolated_and_rewritten() {
        const TEST_LIMIT: u64 = 1024;
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let (oversized_path, valid_path) = write_sources_in_distinct_shards(&source_dir, identity);
        let mut seed = SourceMessageCache::default();
        seed.insert(test_entry(identity, &oversized_path, "oversized"));
        seed.insert(test_entry(identity, &valid_path, "valid"));
        seed.save_if_dirty_with_limit(1024 * 1024);
        let oversized_shard = cache_shard_path(identity, &oversized_path);
        let mut oversized_bytes = std::fs::read(&oversized_shard).unwrap();
        oversized_bytes.resize((TEST_LIMIT + 1) as usize, 0);
        std::fs::write(&oversized_shard, oversized_bytes).unwrap();
        assert!(
            std::fs::metadata(cache_shard_path(identity, &valid_path))
                .unwrap()
                .len()
                <= TEST_LIMIT
        );

        // Exercise the production decode path with an injected limit instead
        // of relying on the 256 MiB default merely because this fixture is
        // larger than an arbitrary test constant.
        let mut loaded = SourceMessageCache::load_with_limit(TEST_LIMIT);
        assert!(loaded.get(identity, &oversized_path).is_none());
        assert!(loaded.get(identity, &valid_path).is_some());
        assert!(loaded.dirty);
        loaded.save_if_dirty_with_limit(1024 * 1024);
        assert!(loaded.get(identity, &valid_path).is_some());
        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn test_dirty_shard_only_rewrites_affected_file() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let identity = CacheIdentity::for_client(ClientId::Claude);
        let (first, second) = write_sources_in_distinct_shards(&source_dir, identity);
        let mut cache = SourceMessageCache::default();
        cache.insert(test_entry(identity, &first, "first"));
        cache.insert(test_entry(identity, &second, "second"));
        cache.save_if_dirty();
        let first_shard = cache_shard_path(identity, &first);
        let second_shard = cache_shard_path(identity, &second);
        let first_bytes = std::fs::read(&first_shard).unwrap();
        let second_bytes = std::fs::read(&second_shard).unwrap();
        cache.insert(test_entry(identity, &first, "first-updated"));
        cache.save_if_dirty();
        assert_eq!(std::fs::read(&second_shard).unwrap(), second_bytes);
        assert_ne!(std::fs::read(&first_shard).unwrap(), first_bytes);
        restore_cache_env(prev_env);
    }

    #[cfg(unix)]
    #[test]
    fn test_cached_path_preserves_non_utf8_bytes() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let path = PathBuf::from(OsString::from_vec(vec![0x66, 0x6f, 0x80, 0x6f]));
        let cached_path = CachedPath::from_path(&path);

        assert_eq!(cached_path.to_path_buf(), path);
    }

    fn lazy_fixture(
        source_dir: &TempDir,
    ) -> (
        CacheIdentity,
        PathBuf,
        CacheIdentity,
        PathBuf,
        CacheIdentity,
        PathBuf,
    ) {
        let cursor = CacheIdentity::for_client(ClientId::Cursor);
        let codex = CacheIdentity::for_client(ClientId::Codex);
        let claude = CacheIdentity::for_client(ClientId::Claude);
        let cursor_path = source_dir.path().join("cursor.csv");
        let codex_path = source_dir.path().join("codex.jsonl");
        let claude_path = source_dir.path().join("claude.jsonl");
        for path in [&cursor_path, &codex_path, &claude_path] {
            std::fs::write(path, b"x\n").unwrap();
        }
        let mut seed = SourceMessageCache::default();
        seed.insert(test_entry(cursor, &cursor_path, "cursor-1"));
        seed.insert(test_entry(codex, &codex_path, "codex-1"));
        seed.insert(test_entry(claude, &claude_path, "claude-1"));
        seed.save_if_dirty();
        (cursor, cursor_path, codex, codex_path, claude, claude_path)
    }

    fn namespace_entry_count(cache: &SourceMessageCache, identity: CacheIdentity) -> usize {
        cache
            .entries
            .keys()
            .filter(|key| key.namespace == identity.namespace)
            .count()
    }

    #[test]
    #[serial_test::serial]
    fn lazy_cache_reads_only_the_namespaces_it_is_asked_for() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let (cursor, cursor_path, codex, _, claude, _) = lazy_fixture(&source_dir);
        take_namespace_reads();

        let mut lazy = SourceMessageCache::open();
        assert!(lazy.entries.is_empty(), "open must read no shard");
        lazy.ensure_namespace_loaded(cursor);
        lazy.ensure_namespace_loaded(cursor);
        assert!(lazy.get(cursor, &cursor_path).is_some());
        assert_eq!(namespace_entry_count(&lazy, codex), 0);
        assert_eq!(namespace_entry_count(&lazy, claude), 0);
        assert_eq!(take_namespace_reads(), vec!["cursor"]);

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn released_namespace_drops_clean_entries_and_is_not_read_again() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let (cursor, cursor_path, codex, codex_path, _, _) = lazy_fixture(&source_dir);

        let mut lazy = SourceMessageCache::open();
        lazy.ensure_namespace_loaded(cursor);
        lazy.ensure_namespace_loaded(codex);
        lazy.release_clean_namespace(cursor);
        assert_eq!(namespace_entry_count(&lazy, cursor), 0);
        // Control: releasing one namespace leaves another alone.
        assert!(lazy.get(codex, &codex_path).is_some());
        take_namespace_reads();
        lazy.ensure_namespace_loaded(cursor);
        assert!(take_namespace_reads().is_empty());
        assert!(lazy.get(cursor, &cursor_path).is_none());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn claude_clean_namespace_releases_clean_entries_and_preserves_same_shard_retained_history_on_save(
    ) {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let claude = CacheIdentity::for_client(ClientId::Claude);
        let (clean_path, dirty_path) = write_sources_in_same_shard(&source_dir, claude);
        assert_eq!(
            CacheKey::new(claude, &clean_path).shard(),
            CacheKey::new(claude, &dirty_path).shard()
        );

        // Seed both entries in the same Claude shard; the clean sibling holds a
        // retained compacted turn (not present in the live file) plus a
        // checkpoint when supported on this platform.
        std::fs::write(
            &clean_path,
            r#"{"type":"assistant","timestamp":"2026-10-01T10:00:01.000Z","requestId":"req_live","message":{"id":"msg_live","model":"claude-sonnet-4-5","usage":{"input_tokens":3,"output_tokens":1}}}
"#,
        )
        .unwrap();
        let clean_parsed =
            crate::sessions::claudecode::parse_claude_file_with_checkpoint(&clean_path, None);
        let retained_key = "msg_compacted:req_compacted".to_string();
        let mut clean_messages = clean_parsed.messages;
        clean_messages.push(keyed_message("claude", "clean-session", &retained_key));
        let clean_entry = CachedSourceEntry::new(
            claude,
            &clean_path,
            SourceFingerprint::from_path(&clean_path).unwrap(),
            clean_messages.clone(),
            Vec::new(),
            None,
        )
        .with_retained_keys(HashSet::from([retained_key.clone()]))
        .with_claude_checkpoint(clean_parsed.checkpoint.clone());
        let dirty_initial = test_entry(claude, &dirty_path, "dirty-initial");

        let mut seed = SourceMessageCache::load();
        seed.insert(clean_entry);
        seed.insert(dirty_initial);
        seed.save_if_dirty();

        let mut lazy = SourceMessageCache::open();
        lazy.ensure_namespace_loaded(claude);
        assert!(lazy.get(claude, &clean_path).is_some());
        assert!(lazy.get(claude, &dirty_path).is_some());

        // Update only the dirty sibling, then release clean Claude entries.
        std::fs::write(&dirty_path, b"dirty updated\n").unwrap();
        let dirty_updated = test_entry(claude, &dirty_path, "dirty-updated");
        lazy.insert(dirty_updated);
        lazy.release_clean_namespace(claude);

        assert!(
            lazy.get(claude, &clean_path).is_none(),
            "clean Claude entry must be dropped from RAM"
        );
        assert!(
            lazy.get(claude, &dirty_path).is_some(),
            "dirty Claude entry must remain in RAM until save_if_dirty"
        );
        take_namespace_reads();
        lazy.ensure_namespace_loaded(claude);
        assert!(take_namespace_reads().is_empty());

        // Saving the dirty sibling re-reads the shard from disk and must keep
        // 100% of the clean sibling's retained compacted turns and checkpoint.
        lazy.save_if_dirty();

        let reloaded = SourceMessageCache::load();
        let reloaded_dirty = reloaded
            .get(claude, &dirty_path)
            .expect("updated dirty sibling saved");
        assert_eq!(reloaded_dirty.messages[0].session_id, "dirty-updated");

        let reloaded_clean = reloaded
            .get(claude, &clean_path)
            .expect("clean sibling preserved on disk across same-shard save");
        assert_eq!(reloaded_clean.messages, clean_messages);
        assert!(reloaded_clean.retained_keys.contains(&retained_key));
        assert_eq!(
            reloaded_clean.decode_claude_checkpoint().as_deref(),
            clean_parsed.checkpoint.as_ref()
        );

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn release_keeps_dirty_entries_for_save() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let (cursor, cursor_path, _, _, _, _) = lazy_fixture(&source_dir);
        let new_path = source_dir.path().join("cursor-new.csv");
        std::fs::write(&new_path, b"y\n").unwrap();

        let mut lazy = SourceMessageCache::open();
        lazy.ensure_namespace_loaded(cursor);
        lazy.insert(test_entry(cursor, &new_path, "cursor-2"));
        lazy.release_clean_namespace(cursor);
        assert!(
            lazy.get(cursor, &new_path).is_some(),
            "dirty entry released"
        );
        assert!(lazy.get(cursor, &cursor_path).is_none());
        lazy.save_if_dirty();

        let reloaded = SourceMessageCache::load();
        assert!(reloaded.get(cursor, &new_path).is_some());
        assert!(reloaded.get(cursor, &cursor_path).is_some());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn lazy_load_prunes_missing_sources_of_that_namespace_only() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let (cursor, cursor_path, codex, codex_path, _, _) = lazy_fixture(&source_dir);
        std::fs::remove_file(&cursor_path).unwrap();
        std::fs::remove_file(&codex_path).unwrap();

        let mut lazy = SourceMessageCache::open();
        lazy.set_scan_roots(vec![source_dir.path().to_path_buf()]);
        lazy.ensure_namespace_loaded(cursor);
        lazy.save_if_dirty();

        let reloaded = SourceMessageCache::load();
        assert!(reloaded.get(cursor, &cursor_path).is_none());
        // Never loaded, so never pruned.
        assert!(reloaded.get(codex, &codex_path).is_some());

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn failed_namespace_read_is_attempted_once() {
        let temp_home = TempDir::new().unwrap();
        let blocker = temp_home.path().join("not-a-dir");
        std::fs::write(&blocker, b"").unwrap();
        take_namespace_reads();

        let identity = CacheIdentity::for_client(ClientId::Cursor);
        let mut lazy = SourceMessageCache::open_from_root(Some(&blocker));
        lazy.ensure_namespace_loaded(identity);
        lazy.ensure_namespace_loaded(identity);
        assert_eq!(take_namespace_reads(), vec!["cursor"]);
        assert!(lazy.entries.is_empty());
    }

    /// Loading for no sources reads nothing, yet an insert + save afterwards
    /// still keeps the shard's other entries: `save_if_dirty` merges onto the
    /// shard it re-reads from disk. The control is the same shard read back
    /// by a full `load()`, which holds all three entries.
    #[test]
    #[serial_test::serial]
    fn test_a_save_after_an_empty_source_load_keeps_the_shards_other_entries() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let gemini = CacheIdentity::for_client(ClientId::Gemini);

        let sources = TempDir::new().unwrap();
        let mut by_shard: HashMap<usize, Vec<PathBuf>> = HashMap::new();
        for i in 0..1500 {
            let path = sources.path().join(format!("s{i}.json"));
            fs::write(&path, format!("{i}")).unwrap();
            by_shard
                .entry(CacheKey::new(gemini, &path).shard().index)
                .or_default()
                .push(path);
        }
        let same_shard = by_shard
            .into_values()
            .find(|paths| paths.len() >= 3)
            .expect("three of 1500 paths share a shard");

        let mut seed = SourceMessageCache::load();
        seed.insert(test_entry(gemini, &same_shard[0], "a"));
        seed.insert(test_entry(gemini, &same_shard[1], "b"));
        seed.save_if_dirty();
        take_shard_reads();

        let mut bounded = SourceMessageCache::load_for_sources(&[]);
        assert!(
            take_shard_reads().is_empty(),
            "an empty key set reads no shard"
        );
        bounded.insert(test_entry(gemini, &same_shard[2], "c"));
        bounded.save_if_dirty();

        let reloaded = SourceMessageCache::load();
        for (path, name) in [
            (&same_shard[0], "a"),
            (&same_shard[1], "b"),
            (&same_shard[2], "c"),
        ] {
            let entry = reloaded
                .get(gemini, path)
                .unwrap_or_else(|| panic!("entry {name} is gone from the shard"));
            assert_eq!(entry.messages[0].session_id, name);
        }

        restore_cache_env(prev_env);
    }

    /// A bounded cache must not answer for a key whose shard it never read:
    /// debug builds assert, since the miss would otherwise be silent.
    #[cfg(debug_assertions)]
    #[test]
    #[serial_test::serial]
    fn test_a_lookup_outside_the_listed_sources_asserts_in_a_bounded_cache() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let gemini = CacheIdentity::for_client(ClientId::Gemini);
        let source = write_temp_file(b"x");
        let listed = write_temp_file(b"y");
        // Find a listed path on a different shard than `source`.
        let bounded = SourceMessageCache::load_for_sources(&[(gemini, listed.path())]);
        let same_shard = CacheKey::new(gemini, source.path()).shard()
            == CacheKey::new(gemini, listed.path()).shard();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            bounded.get(gemini, source.path()).is_none()
        }));
        let listed_lookup = bounded.get(gemini, listed.path()).is_none();
        restore_cache_env(prev_env);

        assert!(
            listed_lookup,
            "control: a listed key is looked up without a panic"
        );
        if same_shard {
            // 1 in 256: the two temp paths collided, so nothing to assert.
            return;
        }
        let payload = outcome.expect_err("an unlisted key must assert");
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(
            message.contains("not listed in load_for_sources"),
            "{message}"
        );
    }

    #[test]
    #[serial_test::serial]
    fn take_clean_removes_clean_entry_and_never_removes_dirty_entry() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let (cursor, cursor_path, _, _, _, _) = lazy_fixture(&source_dir);
        let dirty_path = source_dir.path().join("cursor-dirty.csv");
        std::fs::write(&dirty_path, b"dirty\n").unwrap();

        let mut lazy = SourceMessageCache::open();
        lazy.ensure_namespace_loaded(cursor);
        lazy.insert(test_entry(cursor, &dirty_path, "dirty-session"));

        // Clean entry is moved out without leaving a copy behind.
        let taken = lazy
            .take_clean(cursor, &cursor_path)
            .expect("clean entry must be taken");
        assert_eq!(taken.messages[0].session_id, "cursor-1");
        assert!(lazy.get(cursor, &cursor_path).is_none());

        // Dirty entry must never be removed by take_clean and must survive save_if_dirty.
        assert!(lazy.take_clean(cursor, &dirty_path).is_none());
        assert!(lazy.get(cursor, &dirty_path).is_some());

        lazy.save_if_dirty();
        let reloaded = SourceMessageCache::load();
        assert!(reloaded.get(cursor, &dirty_path).is_some());
        assert!(
            reloaded.get(cursor, &cursor_path).is_some(),
            "taking a clean entry from RAM must not delete it from disk"
        );

        restore_cache_env(prev_env);
    }

    #[test]
    #[serial_test::serial]
    fn lazy_claude_load_skips_checkpoint_bytes_and_loads_on_demand_for_resume() {
        let temp_home = TempDir::new().unwrap();
        let prev_env = sandbox_cache_env(temp_home.path());
        let source_dir = TempDir::new().unwrap();
        let claude = CacheIdentity::for_client(ClientId::Claude);
        let (path_a, path_b) = write_sources_in_same_shard(&source_dir, claude);
        std::fs::write(
            &path_a,
            r#"{"type":"assistant","timestamp":"2026-10-01T10:00:01.000Z","requestId":"req_a","message":{"id":"msg_a","model":"claude-sonnet-4-5","usage":{"input_tokens":5,"output_tokens":2}}}
"#,
        )
        .unwrap();
        let parsed_a = crate::sessions::claudecode::parse_claude_file_with_checkpoint(&path_a, None);
        let fp_a = SourceFingerprint::from_path(&path_a).unwrap();
        let entry_a = CachedSourceEntry::new(
            claude,
            &path_a,
            fp_a.clone(),
            parsed_a.messages.clone(),
            Vec::new(),
            None,
        )
        .with_claude_checkpoint(parsed_a.checkpoint.clone());
        let entry_b = test_entry(claude, &path_b, "sibling-no-cp");

        let mut seed = SourceMessageCache::load();
        seed.insert(entry_a);
        seed.insert(entry_b);
        seed.save_if_dirty();

        reset_claude_checkpoint_decode_call_count();
        let mut lazy = SourceMessageCache::open();
        lazy.ensure_namespace_loaded(claude);
        assert_eq!(
            claude_checkpoint_decode_call_count(),
            0,
            "lazy load must not decode checkpoints"
        );
        let loaded_a = lazy.get(claude, &path_a).expect("entry a loaded");
        assert!(
            loaded_a.claude_checkpoint.is_none(),
            "lazy Claude load must skip checkpoint bytes in RAM"
        );
        assert_eq!(loaded_a.messages, parsed_a.messages);
        let loaded_b = lazy.get(claude, &path_b).expect("sibling b loaded");
        assert_eq!(loaded_b.messages[0].session_id, "sibling-no-cp");

        // Mismatched fingerprint returns None without decoding.
        let mut wrong_fp = fp_a.clone();
        wrong_fp.size = wrong_fp.size.wrapping_add(1);
        assert!(lazy
            .load_claude_checkpoint_from_disk(&path_a, &wrong_fp)
            .is_none());
        assert_eq!(claude_checkpoint_decode_call_count(), 0);

        // Matching fingerprint loads and decodes on demand (when checkpoints are enabled).
        let on_demand = lazy.load_claude_checkpoint_from_disk(&path_a, &fp_a);
        assert_eq!(on_demand.as_deref(), parsed_a.checkpoint.as_ref());
        if parsed_a.checkpoint.is_some() {
            assert_eq!(claude_checkpoint_decode_call_count(), 1);
        }

        restore_cache_env(prev_env);
    }

    /// Results a tick holds in memory. Serial because
    /// `flush_pending_cache_writes` acts on every folder.
    mod deferred_writes {
        use super::*;
        use serial_test::serial;

        fn claude() -> CacheIdentity {
            CacheIdentity::for_client(ClientId::Claude)
        }

        /// A cache folder and one transcript whose first turn is on disk.
        struct Fixture {
            _dir: TempDir,
            root: PathBuf,
            source: PathBuf,
        }

        impl Fixture {
            fn new() -> Self {
                let dir = TempDir::new().unwrap();
                let root = dir.path().join("cache");
                let source = dir.path().join("session.jsonl");
                std::fs::write(&source, b"turn-1\n").unwrap();
                let fixture = Self {
                    root,
                    source,
                    _dir: dir,
                };
                let mut cache = fixture.full();
                cache.insert(fixture.entry(&["t1"], &[]));
                cache.save_if_dirty();
                assert_eq!(fixture.on_disk(), ["t1"]);
                fixture
            }

            fn entry(&self, turns: &[&str], retained: &[&str]) -> CachedSourceEntry {
                let messages = turns
                    .iter()
                    .map(|turn| {
                        UnifiedMessage::new_with_dedup(
                            "claude",
                            "claude-sonnet-4",
                            "anthropic",
                            "s",
                            1_700_000_000_000,
                            crate::TokenBreakdown {
                                input: 1,
                                ..Default::default()
                            },
                            0.0,
                            Some(turn.to_string()),
                        )
                    })
                    .collect();
                CachedSourceEntry::new(
                    claude(),
                    &self.source,
                    SourceFingerprint::from_path_samples_only(&self.source).unwrap(),
                    messages,
                    Vec::new(),
                    None,
                )
                .with_retained_keys(retained.iter().map(|key| key.to_string()).collect())
            }

            fn full(&self) -> SourceMessageCache {
                let mut cache = SourceMessageCache::open_from_root(Some(&self.root));
                cache.ensure_namespace_loaded(claude());
                cache
            }

            fn tick(&self) -> SourceMessageCache {
                SourceMessageCache::load_for_sources_from_root(
                    Some(&self.root),
                    &[(claude(), &self.source)],
                )
            }

            /// A tick that parsed these turns out of the current file.
            fn tick_saves(&self, turns: &[&str], retained: &[&str]) {
                let mut cache = self.tick();
                cache.insert(self.entry(turns, retained));
                cache.save_if_dirty();
            }

            fn append(&self, line: &str) {
                let mut file = OpenOptions::new().append(true).open(&self.source).unwrap();
                std::io::Write::write_all(&mut file, line.as_bytes()).unwrap();
            }

            fn on_disk(&self) -> Vec<String> {
                let shard = CacheKey::new(claude(), &self.source).shard();
                match read_shard_with_limit(
                    &shard_path(&self.root.join(CACHE_SHARD_DIRNAME), &shard),
                    claude(),
                    MAX_CACHE_SHARD_BYTES,
                ) {
                    ShardReadStatus::Loaded(entries) => entries.iter().flat_map(turns_of).collect(),
                    ShardReadStatus::Missing => Vec::new(),
                    _ => panic!("unreadable shard"),
                }
            }

            fn seen_by(&self, cache: &SourceMessageCache) -> Vec<String> {
                cache
                    .get(claude(), &self.source)
                    .map(turns_of)
                    .unwrap_or_default()
            }

            /// What another process's save does: this process's held entries
            /// are out of its sight.
            fn other_process(&self, write: impl FnOnce()) {
                let held = pending_writes().roots.remove(&self.root);
                write();
                if let Some(held) = held {
                    pending_writes().roots.insert(self.root.clone(), held);
                }
            }
        }

        fn turns_of(entry: &CachedSourceEntry) -> Vec<String> {
            let mut turns: Vec<String> = entry
                .messages
                .iter()
                .filter_map(|message| message.dedup_key.clone())
                .collect();
            turns.sort();
            turns
        }

        #[test]
        #[serial]
        fn test_tick_holds_an_append_that_every_reader_sees() {
            let fixture = Fixture::new();
            fixture.append("turn-2\n");
            fixture.tick_saves(&["t1", "t2"], &[]);

            assert_eq!(fixture.on_disk(), ["t1"], "the tick wrote the shard");
            assert_eq!(fixture.seen_by(&fixture.tick()), ["t1", "t2"]);
            assert_eq!(fixture.seen_by(&fixture.full()), ["t1", "t2"]);
            let eager = SourceMessageCache::load_from_root(Some(&fixture.root));
            assert_eq!(fixture.seen_by(&eager), ["t1", "t2"]);

            assert!(flush_pending_cache_writes());
            assert_eq!(fixture.on_disk(), ["t1", "t2"]);
            assert!(!pending_writes().roots.contains_key(&fixture.root));
        }

        #[test]
        #[serial]
        fn test_tick_holds_a_source_it_sees_for_the_first_time() {
            let fixture = Fixture::new();
            let other = fixture.source.with_file_name("new.jsonl");
            std::fs::write(&other, b"turn-9\n").unwrap();
            let fixture = Fixture {
                source: other,
                ..fixture
            };
            fixture.tick_saves(&["t9"], &[]);

            assert!(fixture.on_disk().iter().all(|turn| turn != "t9"));
            assert_eq!(fixture.seen_by(&fixture.tick()), ["t9"]);
            assert!(flush_pending_cache_writes());
            assert!(fixture.on_disk().iter().any(|turn| turn == "t9"));
        }

        /// Held, it would lose to the copy on disk, which has the later time.
        #[test]
        #[serial]
        fn test_tick_writes_an_append_with_an_older_file_time_at_once() {
            let fixture = Fixture::new();
            let earlier = std::fs::metadata(&fixture.source)
                .and_then(|meta| meta.modified())
                .unwrap()
                - Duration::from_secs(60);
            fixture.append("turn-2\n");
            File::options()
                .write(true)
                .open(&fixture.source)
                .and_then(|file| file.set_modified(earlier))
                .unwrap();
            fixture.tick_saves(&["t1", "t2"], &[]);

            assert_eq!(fixture.on_disk(), ["t1", "t2"]);
            let current = SourceFingerprint::from_path_samples_only(&fixture.source).unwrap();
            let tick = fixture.tick();
            let seen = tick.get(claude(), &fixture.source).unwrap();
            assert_eq!(seen.fingerprint, current, "the next tick parses again");
        }

        #[test]
        #[serial]
        fn test_tick_writes_a_rewritten_source_at_once() {
            // Shorter.
            let fixture = Fixture::new();
            std::fs::write(&fixture.source, b"t\n").unwrap();
            fixture.tick_saves(&["t1", "t2"], &[]);
            assert_eq!(fixture.on_disk(), ["t1", "t2"], "shorter file");

            // Longer, but what was there before changed.
            let fixture = Fixture::new();
            std::fs::write(&fixture.source, b"TURN-1\nturn-2\n").unwrap();
            fixture.tick_saves(&["t1", "t2"], &[]);
            assert_eq!(fixture.on_disk(), ["t1", "t2"], "rewritten file");

            // Only grown, but a turn is no longer in it.
            let fixture = Fixture::new();
            fixture.append("turn-2\n");
            fixture.tick_saves(&["t1", "t2"], &["t1"]);
            assert_eq!(fixture.on_disk(), ["t1", "t2"], "newly retained turn");
        }

        /// A turn the tick is holding, then a rewrite that drops it: the next
        /// tick keeps it and writes it.
        #[test]
        #[serial]
        fn test_rewrite_after_a_held_append_saves_the_held_turn() {
            let fixture = Fixture::new();
            fixture.append("turn-2\n");
            fixture.tick_saves(&["t1", "t2"], &[]);
            assert_eq!(fixture.on_disk(), ["t1"]);

            std::fs::write(&fixture.source, b"s\n").unwrap();
            let mut cache = fixture.tick();
            assert_eq!(fixture.seen_by(&cache), ["t1", "t2"]);
            cache.insert(fixture.entry(&["t1", "t2"], &["t1", "t2"]));
            cache.save_if_dirty();

            assert_eq!(fixture.on_disk(), ["t1", "t2"]);
            assert!(!pending_writes().roots.contains_key(&fixture.root));
        }

        #[test]
        #[serial]
        fn test_full_refresh_writes_held_turns_only_with_their_shard() {
            let fixture = Fixture::new();
            fixture.append("turn-2\n");
            fixture.tick_saves(&["t1", "t2"], &[]);
            fixture.full().save_if_dirty();
            assert_eq!(fixture.on_disk(), ["t1"], "nothing new in the shard");
            assert_eq!(fixture.seen_by(&fixture.full()), ["t1", "t2"]);

            // Another shard is written; this one stays held.
            let shard_of = |path: &Path| CacheKey::new(claude(), path).shard();
            let elsewhere = (0..)
                .map(|n| fixture.source.with_file_name(format!("other-{n}.jsonl")))
                .find(|path| shard_of(path) != shard_of(&fixture.source))
                .unwrap();
            std::fs::write(&elsewhere, b"turn-9\n").unwrap();
            let mut cache = fixture.full();
            cache.insert(CachedSourceEntry::new(
                claude(),
                &elsewhere,
                SourceFingerprint::from_path_samples_only(&elsewhere).unwrap(),
                Vec::new(),
                Vec::new(),
                None,
            ));
            cache.save_if_dirty();
            let root = fixture.root.join(CACHE_SHARD_DIRNAME);
            assert!(shard_path(&root, &shard_of(&elsewhere)).exists());
            assert_eq!(fixture.on_disk(), ["t1"], "another shard was written");

            // Its own shard is written, so the held turn goes with it.
            let mut cache = fixture.full();
            cache.rewrite_shards.insert(shard_of(&fixture.source));
            cache.dirty = true;
            cache.save_if_dirty();
            assert_eq!(fixture.on_disk(), ["t1", "t2"]);
            assert!(!pending_writes().roots.contains_key(&fixture.root));
        }

        #[test]
        #[serial]
        fn test_held_writes_keep_another_processes_turns() {
            // The other process wrote the same generation of the file.
            let fixture = Fixture::new();
            fixture.append("turn-2\n");
            fixture.tick_saves(&["t1", "t2"], &[]);
            fixture.other_process(|| {
                let mut cache = fixture.full();
                cache.insert(fixture.entry(&["t1", "t3"], &[]));
                cache.save_if_dirty();
            });
            assert_eq!(fixture.seen_by(&fixture.tick()), ["t1", "t2", "t3"]);
            assert!(flush_pending_cache_writes());
            assert_eq!(fixture.on_disk(), ["t1", "t2", "t3"]);

            // It wrote a newer one, after the file dropped the held turn.
            let fixture = Fixture::new();
            fixture.append("turn-2\n");
            fixture.tick_saves(&["t1", "t2"], &[]);
            std::thread::sleep(Duration::from_millis(20));
            std::fs::write(&fixture.source, b"compacted\n").unwrap();
            let newer = fixture.entry(&["t4"], &[]);
            let newer_fingerprint = newer.fingerprint.clone();
            fixture.other_process(|| {
                let mut cache = fixture.full();
                cache.insert(newer);
                cache.save_if_dirty();
            });
            assert!(flush_pending_cache_writes());
            assert_eq!(fixture.on_disk(), ["t1", "t2", "t4"]);
            let cache = fixture.full();
            let stored = cache.get(claude(), &fixture.source).unwrap();
            assert_eq!(
                stored.fingerprint, newer_fingerprint,
                "the newer generation is the one kept"
            );
        }

        #[test]
        #[serial]
        fn test_failed_save_keeps_only_a_ticks_results_for_the_next_try() {
            let fixture = Fixture::new();
            let lock = fixture.root.join(CACHE_LOCK_FILENAME);
            let block = || {
                std::fs::remove_file(&lock).unwrap();
                std::fs::create_dir(&lock).unwrap();
            };
            let unblock = || std::fs::remove_dir(&lock).unwrap();

            // A held append whose flush fails.
            fixture.append("turn-2\n");
            fixture.tick_saves(&["t1", "t2"], &[]);
            block();
            assert!(!flush_pending_cache_writes(), "reported as written");
            // The disk cannot be read either; what is held is still seen.
            assert_eq!(fixture.seen_by(&fixture.tick()), ["t1", "t2"]);
            assert_eq!(fixture.seen_by(&fixture.full()), ["t1", "t2"]);
            unblock();
            fixture.full().save_if_dirty();
            assert_eq!(fixture.on_disk(), ["t1", "t2"]);

            // A tick's immediate write that fails. Its source no longer has t1
            // and t2, so the next full refresh must not leave them in memory.
            std::fs::write(&fixture.source, b"t\n").unwrap();
            let mut cache = fixture.tick();
            cache.insert(fixture.entry(&["t1", "t2", "t3"], &["t1", "t2"]));
            block();
            cache.save_if_dirty();
            drop(cache);
            unblock();
            fixture.full().save_if_dirty();
            assert_eq!(fixture.on_disk(), ["t1", "t2", "t3"]);

            // A full refresh that fails holds nothing: it can be everything.
            let mut cache = fixture.full();
            cache.insert(fixture.entry(&["t1", "t2", "t3"], &["t1", "t2"]));
            block();
            cache.save_if_dirty();
            unblock();
            assert!(!pending_writes().roots.contains_key(&fixture.root));

            // One shard that cannot be written.
            fixture.append("turn-4\n");
            fixture.tick_saves(&["t1", "t2", "t3", "t4"], &[]);
            SourceMessageCache::open_to_write_held(&fixture.root).save_if_dirty_with_limit(1);
            assert!(pending_writes().roots.contains_key(&fixture.root));
        }

        #[test]
        #[serial]
        fn test_held_writes_are_written_within_the_time_bound() {
            let fixture = Fixture::new();
            fixture.append("turn-2\n");
            DEFER_WINDOW.set(Duration::from_millis(50));
            fixture.tick_saves(&["t1", "t2"], &[]);
            DEFER_WINDOW.set(MAX_DEFER);

            let give_up = Instant::now() + Duration::from_secs(10);
            while fixture.on_disk() != ["t1", "t2"] {
                assert!(Instant::now() < give_up, "nothing wrote the held turn");
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        #[test]
        #[serial]
        fn test_removing_a_source_cancels_its_held_write() {
            let fixture = Fixture::new();
            fixture.append("turn-2\n");
            fixture.tick_saves(&["t1", "t2"], &[]);
            std::fs::remove_file(&fixture.source).unwrap();

            // The full load prunes the missing source.
            let mut full = SourceMessageCache::open_from_root(Some(&fixture.root));
            full.set_scan_roots(vec![fixture.source.parent().unwrap().to_path_buf()]);
            full.ensure_namespace_loaded(claude());
            full.save_if_dirty();
            assert!(fixture.on_disk().is_empty());
            assert!(!pending_writes().roots.contains_key(&fixture.root));
        }
    }
}
