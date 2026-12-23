//! What `hot_store` holds and the parsed Antigravity databases, in one file in
//! the process's own cache folder, so that the first scan of the next process
//! also reads only the sources that changed.
//!
//! The file is a copy that can always be missing: every source in it is
//! checked against its files before use, as one held in memory is, and what it
//! lacks comes from the cache shards. It is replaced as a whole.

use crate::hot_store::{key_hash, HotSource, Lane};
use crate::message_cache::{cache_generation, file_stamp, SavedShardStamps};
use crate::sessions::antigravity_cli::{db_parser_digest, SavedDb};
use bincode::Options;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const FILE_NAME: &str = "held-sources.bin";
/// Raise it when `HotSource`, or what `hot_store::compact` puts in one, changes.
/// A Windows stamp has another layout, which the high bits tell apart: neither
/// build reads the other's file.
const FORMAT: u32 = 1 | if cfg!(windows) { 1 << 16 } else { 0 };
/// Of the decompressed file; about 80 MB for a history of 580,000 messages.
const MAX_BYTES: u64 = 2 << 30;

/// The file is used only if this is equal to what this build would write.
#[derive(Serialize, Deserialize, PartialEq)]
struct Header {
    format: u32,
    /// Format and parser versions of the cache the rows came from.
    cache: Vec<u32>,
    databases: [u8; 32],
    /// Rust does not promise that its hasher stays the same.
    key_check: (u64, u64),
}

impl Header {
    fn current() -> Self {
        let key = key_hash("held-sources");
        Self {
            format: FORMAT,
            cache: cache_generation(),
            databases: db_parser_digest(),
            key_check: ((key >> 64) as u64, key as u64),
        }
    }
}

/// What is held for one `Lane`.
pub(crate) struct SavedLane {
    pub shards: SavedShardStamps,
    pub known: Vec<PathBuf>,
    pub sources: Vec<(PathBuf, Arc<HotSource>)>,
}

#[derive(Serialize, Deserialize)]
struct LaneOnDisk<'a> {
    client: Cow<'a, str>,
    home: Cow<'a, Path>,
    shards: Cow<'a, SavedShardStamps>,
    known: Vec<Cow<'a, Path>>,
    sources: Vec<(Cow<'a, Path>, Cow<'a, HotSource>)>,
}

#[derive(Default)]
pub(crate) struct Saved {
    pub lanes: HashMap<Lane, SavedLane>,
    pub databases: Vec<SavedDb>,
}

/// Writes the file of one cache folder.
pub(crate) fn save(
    cache_root: &Path,
    lanes: &[(Lane, SavedLane)],
    databases: &[SavedDb],
) -> std::io::Result<()> {
    let lanes: Vec<LaneOnDisk> = lanes
        .iter()
        // serde cannot write a path that is not UTF-8.
        .filter(|(lane, _)| lane.home.to_str().is_some())
        .map(|(lane, saved)| LaneOnDisk {
            client: Cow::Borrowed(lane.client),
            home: Cow::Borrowed(&lane.home),
            shards: Cow::Borrowed(&saved.shards),
            known: saved
                .known
                .iter()
                .filter(|path| path.to_str().is_some())
                .map(|path| Cow::Borrowed(path.as_path()))
                .collect(),
            sources: saved
                .sources
                .iter()
                .filter(|(path, source)| path.to_str().is_some() && source.has_utf8_paths())
                .map(|(path, source)| (Cow::Borrowed(path.as_path()), Cow::Borrowed(&**source)))
                .collect(),
        })
        .collect();
    let path = cache_root.join(FILE_NAME);
    let temporary = cache_root.join(format!(".{FILE_NAME}.{}.tmp", std::process::id()));
    remove_leftovers(cache_root);
    let written = (|| {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = zstd::Encoder::new(options.open(&temporary)?, 1)?;
        file.include_checksum(true)?;
        let mut file = std::io::BufWriter::new(file);
        let device = file_stamp(cache_root).flatten().map(|stamp| stamp.device());
        bincode::serialize_into(&mut file, &(Header::current(), device, lanes, databases))
            .map_err(std::io::Error::other)?;
        file.flush()?;
        let file = file.into_inner().map_err(|error| error.into_error())?.finish()?;
        file.sync_all()?;
        crate::fs_atomic::replace_file(&temporary, &path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    written
}

/// Removes the temporary files of processes that ended in the middle of a save.
/// A save takes seconds, so one that is an hour old is nobody's.
fn remove_leftovers(cache_root: &Path) {
    const OLD: std::time::Duration = std::time::Duration::from_secs(60 * 60);
    let prefix = format!(".{FILE_NAME}.");
    let files = std::fs::read_dir(cache_root).into_iter().flatten().flatten();
    for file in files {
        let is_temporary = file
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(&prefix) && name.ends_with(".tmp"));
        let is_old = || {
            let modified = file.metadata().and_then(|metadata| metadata.modified());
            modified.is_ok_and(|at| at.elapsed().is_ok_and(|age| age > OLD))
        };
        if is_temporary && is_old() {
            let _ = std::fs::remove_file(file.path());
        }
    }
}

/// What `save` wrote for `cache_root`, or nothing if any of it is not as this
/// build would have written it.
pub(crate) fn load(cache_root: &Path) -> Saved {
    read(cache_root).unwrap_or_default()
}

fn read(cache_root: &Path) -> Option<Saved> {
    let file = std::fs::File::open(cache_root.join(FILE_NAME)).ok()?;
    let mut bytes = Vec::new();
    // To the end, where the checksum is verified, before anything is decoded:
    // a damaged length would be an allocation of that size.
    zstd::Decoder::new(file)
        .ok()?
        .take(MAX_BYTES)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 == MAX_BYTES {
        return None;
    }
    // The header first: what follows may have another shape.
    let mut rest = &bytes[..];
    let header: Header = bincode::options()
        .with_fixint_encoding()
        .with_limit(1024)
        .deserialize_from(&mut rest)
        .ok()?;
    if header != Header::current() {
        return None;
    }
    let (saved_device, lanes, databases): (Option<u64>, Vec<LaneOnDisk>, Vec<SavedDb>) =
        bincode::deserialize(rest).ok()?;
    // Without stamps, as on other platforms, there is nothing to check a held
    // source with. The databases have fingerprints.
    let device = file_stamp(cache_root).flatten().map(|stamp| stamp.device());
    let (Some(device), Some(saved_device)) = (device, saved_device) else {
        return Some(Saved {
            lanes: HashMap::new(),
            databases,
        });
    };
    // A volume can get another device number when the computer restarts (not on
    // Windows, see `FileStamp::move_device`).
    let mut loaded = HashMap::new();
    for lane in lanes {
        let client = ["claude", "codex"]
            .into_iter()
            .find(|client| *client == lane.client)?;
        let mut sources = Vec::with_capacity(lane.sources.len());
        for (path, source) in lane.sources {
            let mut source = source.into_owned();
            if !source.is_well_formed() {
                return None;
            }
            source.move_device(saved_device, device);
            sources.push((path.into_owned(), Arc::new(source)));
        }
        let mut shards = lane.shards.into_owned();
        for stamp in shards.iter_mut().flatten().flatten() {
            stamp.move_device(saved_device, device);
        }
        let saved = SavedLane {
            shards,
            known: lane.known.into_iter().map(Cow::into_owned).collect(),
            sources,
        };
        let lane = Lane {
            client,
            home: lane.home.into_owned(),
            cache_root: Some(cache_root.to_path_buf()),
        };
        loaded.insert(lane, saved);
    }
    Some(Saved {
        lanes: loaded,
        databases,
    })
}
