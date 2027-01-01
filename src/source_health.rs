//! What a scan could not read (syrtis #636).
//!
//! A parser that cannot open or finish a source returns less than the source
//! holds. [`watch`] tells the lane that ran the parser that this happened, so it
//! can serve the cached entry instead, and [`ReadLog`] adds up one scan's
//! failures for its caller.
//!
//! The only thread-local state is a stack of per-source watches: a watch spans
//! one parser call on one thread, and each scan owns its own [`ReadLog`], so
//! parallel scans cannot see each other's failures.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Why a source could not be read, coarse enough to carry no detail about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ReadErrorClass {
    /// Access was refused. Likely to last until the user changes something.
    PermissionDenied,
    /// Another program holds the source locked.
    Busy,
    /// Any other I/O failure.
    Io,
}

/// Sources of one client that one scan could not read in full.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncompleteRead {
    /// A client id, or `cache` when a cache lock or directory shared by all of
    /// them could not be read.
    pub client: &'static str,
    pub error: ReadErrorClass,
    /// Files, databases, directories or cache shards; never their paths.
    pub sources: usize,
}

/// One scan's read failures. Empty when every source was read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScanHealth {
    pub incomplete: Vec<IncompleteRead>,
}

impl ScanHealth {
    /// False when the scan skipped, truncated or served from cache at least one
    /// source because reading it failed. Such a report must not be kept as the
    /// answer for the current source state.
    pub fn is_complete(&self) -> bool {
        self.incomplete.is_empty()
    }
}

/// The failures of one scan, one per source however often it was tried.
#[derive(Debug, Default)]
pub(crate) struct ReadLog(Mutex<HashMap<(&'static str, PathBuf), ReadErrorClass>>);

impl ReadLog {
    pub(crate) fn record(&self, client: &'static str, source: &Path, error: ReadErrorClass) {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry((client, source.to_path_buf()))
            .or_insert(error);
    }

    /// Adds what a cache used beside this one could not read.
    pub(crate) fn absorb(&self, other: ReadLog) {
        let other = other.0.into_inner().unwrap_or_else(|p| p.into_inner());
        for ((client, source), error) in other {
            self.record(client, &source, error);
        }
    }

    pub(crate) fn has(&self, client: &'static str, source: &Path) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(&(client, source.to_path_buf()))
    }

    /// Runs `parse` for one source and records a failed read against `client`.
    /// The flag says whether the result is incomplete.
    pub(crate) fn watch<T>(
        &self,
        client: &'static str,
        source: &Path,
        parse: impl FnOnce() -> T,
    ) -> (T, bool) {
        let (value, error) = watch(parse);
        if let Some(error) = error {
            self.record(client, source, error);
        }
        (value, error.is_some())
    }

    pub(crate) fn health(&self) -> ScanHealth {
        let mut counts: std::collections::BTreeMap<(&'static str, ReadErrorClass), usize> =
            Default::default();
        for ((client, _), error) in self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
        {
            *counts.entry((client, *error)).or_default() += 1;
        }
        ScanHealth {
            incomplete: counts
                .into_iter()
                .map(|((client, error), sources)| IncompleteRead {
                    client,
                    error,
                    sources,
                })
                .collect(),
        }
    }
}

thread_local! {
    static WATCHES: RefCell<Vec<Option<ReadErrorClass>>> = const { RefCell::new(Vec::new()) };
}

struct Watch;

impl Drop for Watch {
    fn drop(&mut self) {
        WATCHES.with(|watches| watches.borrow_mut().pop());
    }
}

/// Runs `parse` and returns the first read failure noted on this thread while
/// it ran. `parse` must not hand work to other threads.
pub(crate) fn watch<T>(parse: impl FnOnce() -> T) -> (T, Option<ReadErrorClass>) {
    WATCHES.with(|watches| watches.borrow_mut().push(None));
    let _watch = Watch;
    let value = parse();
    let error = WATCHES.with(|watches| watches.borrow().last().copied().flatten());
    (value, error)
}

fn note(error: ReadErrorClass) {
    WATCHES.with(|watches| {
        if let Some(current) = watches.borrow_mut().last_mut() {
            current.get_or_insert(error);
        }
    });
}

/// `None` for what says the source is gone or its content is bad, rather than
/// that reading it failed.
pub(crate) fn classify_io(error: &std::io::Error) -> Option<ReadErrorClass> {
    // ERROR_SHARING_VIOLATION and ERROR_LOCK_VIOLATION.
    #[cfg(windows)]
    if matches!(error.raw_os_error(), Some(32 | 33)) {
        return Some(ReadErrorClass::Busy);
    }
    match error.kind() {
        ErrorKind::NotFound
        | ErrorKind::NotADirectory
        | ErrorKind::IsADirectory
        | ErrorKind::InvalidData
        | ErrorKind::InvalidInput
        | ErrorKind::UnexpectedEof
        | ErrorKind::Interrupted => None,
        ErrorKind::PermissionDenied => Some(ReadErrorClass::PermissionDenied),
        ErrorKind::WouldBlock | ErrorKind::ResourceBusy => Some(ReadErrorClass::Busy),
        _ => Some(ReadErrorClass::Io),
    }
}

pub(crate) fn note_io(error: &std::io::Error) {
    if let Some(class) = classify_io(error) {
        note(class);
    }
}

fn classify_sqlite(error: &rusqlite::Error) -> Option<ReadErrorClass> {
    use rusqlite::ErrorCode;
    match error.sqlite_error_code()? {
        ErrorCode::DatabaseBusy
        | ErrorCode::DatabaseLocked
        | ErrorCode::FileLockingProtocolFailed => Some(ReadErrorClass::Busy),
        ErrorCode::PermissionDenied => Some(ReadErrorClass::PermissionDenied),
        // ReadOnly: a read-only connection refused a database that needs
        // recovery (a hot journal).
        ErrorCode::SystemIoFailure
        | ErrorCode::CannotOpen
        | ErrorCode::ReadOnly
        | ErrorCode::OutOfMemory => Some(ReadErrorClass::Io),
        // A missing table, a non-database file and the like are what the file
        // holds, not a failure to read it.
        _ => None,
    }
}

/// Notes a failed SQLite call and hands the result on unchanged.
pub(crate) trait NoteSqlite {
    fn noted(self) -> Self;
}

impl<T> NoteSqlite for rusqlite::Result<T> {
    fn noted(self) -> Self {
        if let Some(class) = self.as_ref().err().and_then(classify_sqlite) {
            note(class);
        }
        self
    }
}

/// Opens a database, noting why it could not be.
pub(crate) fn open_sqlite(
    path: &Path,
    flags: rusqlite::OpenFlags,
) -> rusqlite::Result<rusqlite::Connection> {
    let connection = rusqlite::Connection::open_with_flags(path, flags);
    if connection.is_err() {
        // SQLite reports a refused or vanished file alike, as "cannot open";
        // ask the file system, which knows the reason.
        match open(path) {
            Err(error) if error.kind() == ErrorKind::NotFound => return connection,
            _ => return connection.noted(),
        }
    }
    connection
}

/// Reads the schema once, so a database that is locked or unreadable is noticed
/// before a parser's queries quietly find no tables. False when it is.
pub(crate) fn sqlite_is_readable(connection: &rusqlite::Connection) -> bool {
    match connection
        .query_row("PRAGMA schema_version", [], |_| Ok(()))
        .noted()
    {
        Ok(()) => true,
        Err(error) => classify_sqlite(&error).is_none(),
    }
}

/// A source opened for a parser: every failed read is noted.
pub(crate) struct SourceFile(File);

/// `File::open` for a source that carries usage.
pub(crate) fn open(path: &Path) -> std::io::Result<SourceFile> {
    File::open(path).inspect_err(note_io).map(SourceFile)
}

/// `fs::read` for a source that carries usage.
pub(crate) fn read(path: &Path) -> std::io::Result<Vec<u8>> {
    std::fs::read(path).inspect_err(note_io)
}

/// `fs::read_to_string` for a source that carries usage.
pub(crate) fn read_to_string(path: &Path) -> std::io::Result<String> {
    std::fs::read_to_string(path).inspect_err(note_io)
}

impl std::ops::Deref for SourceFile {
    type Target = File;
    fn deref(&self) -> &File {
        &self.0
    }
}

impl Read for SourceFile {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(buffer).inspect_err(note_io)
    }
    fn read_to_end(&mut self, buffer: &mut Vec<u8>) -> std::io::Result<usize> {
        self.0.read_to_end(buffer).inspect_err(note_io)
    }
    fn read_to_string(&mut self, buffer: &mut String) -> std::io::Result<usize> {
        self.0.read_to_string(buffer).inspect_err(note_io)
    }
}

impl Seek for SourceFile {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(position).inspect_err(note_io)
    }
}
