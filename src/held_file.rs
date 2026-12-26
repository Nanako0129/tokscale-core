//! What `hot_store` holds and the parsed Antigravity databases, in one file in
//! the process's own cache folder, so that the first scan of the next process
//! also reads only the sources that changed.
//!
//! The file is a copy that can always be missing: every source in it is
//! checked against its files before use, as one held in memory is, and what it
//! lacks comes from the cache shards. It is replaced as a whole.

use crate::hot_store::{key_hash, HotSource, Lane};
use crate::message_cache::{cache_generation, file_stamp, SavedShardStamps};
use crate::sessions::antigravity_cli::SavedDb;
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

/// Names what the saved messages of a database are. Give it any other value when
/// the same database now gives other messages, or `SavedDb` another layout.
///
/// Not for a change that leaves the messages as they are: the first scan after
/// the update then reads every database again, 17 GB and most of 17-19 s on one
/// computer, and a user waits for it. `the_database_parser_is_the_one_reviewed`
/// asks the question at every change.
///
/// The value is what Syrtis 3.1.1 wrote, so its files are still used.
const DATABASES: [u8; 32] = [
    0xe9, 0x8b, 0xed, 0x05, 0xe7, 0x1f, 0x49, 0x16, 0x9a, 0x1d, 0x66, 0xb0, 0xc0, 0x40, 0x21, 0xfb,
    0xbb, 0xc5, 0x45, 0xfb, 0xe5, 0x34, 0x3f, 0x4a, 0x6d, 0xb1, 0x45, 0x50, 0x72, 0x02, 0x56, 0xb1,
];

/// The file is used only if this is equal to what this build would write. If
/// `databases` alone is not, the rest of the file is used.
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
            databases: DATABASES,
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

/// What `save` wrote for `cache_root`: the parts that are as this build would
/// have written them.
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
    let current = Header::current();
    let has_databases = header.databases == current.databases;
    let expected = Header {
        databases: header.databases,
        ..current
    };
    if header != expected {
        return None;
    }
    let (saved_device, lanes): (Option<u64>, Vec<LaneOnDisk>) =
        bincode::deserialize_from(&mut rest).ok()?;
    let databases: Vec<SavedDb> = if has_databases {
        bincode::deserialize_from(&mut rest).ok()?
    } else {
        Vec::new()
    };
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

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    /// The code that turns a database into messages, without comments, blank
    /// lines and tests.
    fn database_parser_digest() -> String {
        let mut hasher = Sha256::new();
        for source in [
            include_str!("sessions/antigravity_cli.rs"),
            include_str!("sessions/mod.rs"),
            include_str!("sessions/utils.rs"),
            include_str!("pricing/aliases.rs"),
            include_str!("provider_identity.rs"),
        ] {
            let lines = source.lines().map(str::trim);
            for line in lines.take_while(|line| *line != "mod tests {") {
                if !line.is_empty() && !line.starts_with("//") {
                    hasher.update(line);
                    hasher.update("\n");
                }
            }
        }
        format!("{:x}", hasher.finalize())
    }

    #[test]
    fn the_database_parser_is_the_one_reviewed() {
        assert_eq!(
            database_parser_digest(),
            "3346aca71a9b9abbaa74d7ee607fcdcb75985be2ceecbc72fa8e9b9f1513478e",
            "code that can change what a database is parsed to has changed. If the same \
             database now gives other messages, give DATABASES another value, or users keep \
             the old ones. Then put the new digest here."
        );
    }

    /// An update that changes the database parser must not cost the Claude and
    /// Codex sources, and must not bring its old messages back.
    #[cfg(any(target_os = "macos", windows))]
    #[test]
    fn databases_of_another_parser_leave_the_rest_of_the_file_usable() {
        use super::*;
        let folder = tempfile::tempdir().unwrap();
        let database = folder.path().join("a.db");
        std::fs::write(&database, b"any file").unwrap();
        let saved = crate::sessions::antigravity_cli::saved_db_for_test(&database);
        let lane = Lane {
            client: "claude",
            home: folder.path().to_path_buf(),
            cache_root: Some(folder.path().to_path_buf()),
        };
        let held = SavedLane {
            shards: SavedShardStamps::default(),
            known: vec![folder.path().join("a.jsonl")],
            sources: Vec::new(),
        };
        save(folder.path(), &[(lane.clone(), held)], &[saved]).unwrap();
        let loaded = load(folder.path());
        assert_eq!(
            (loaded.lanes.len(), loaded.databases.len()),
            (1, 1),
            "control"
        );

        let file = folder.path().join(FILE_NAME);
        let good = zstd::decode_all(std::fs::File::open(&file).unwrap()).unwrap();
        let at = |field: &[u8]| {
            let found = good.windows(field.len()).position(|part| part == field);
            found.expect("the header has it")
        };
        let with = |position: usize| {
            let mut other = good.clone();
            other[position] ^= 1;
            std::fs::write(&file, zstd::encode_all(&other[..], 1).unwrap()).unwrap();
            let loaded = load(folder.path());
            (loaded.lanes, loaded.databases.len())
        };
        let (lanes, databases) = with(at(&DATABASES));
        assert_eq!(databases, 0);
        assert_eq!(lanes[&lane].known, [folder.path().join("a.jsonl")]);

        // The format, a cache version, and the check of the hasher.
        for position in [0, 12, at(&DATABASES) + DATABASES.len()] {
            let (lanes, databases) = with(position);
            assert_eq!((lanes.len(), databases), (0, 0), "byte {position}");
        }
    }
}
