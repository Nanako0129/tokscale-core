//! [`FileStamp`] on Windows, and the volumes it can be trusted on.
//!
//! The stamp is what NTFS keeps for the file itself. A directory listing has the
//! same fields, but they are a copy that stays old while a writer holds the file
//! open, so no stamp comes from one.

use super::FileStamp;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

const FILE_READ_ATTRIBUTES: u32 = 0x80;
const FILE_SHARE_READ_WRITE_DELETE: u32 = 0x7;
/// Needed to open a folder.
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
const FILE_BASIC_INFO_CLASS: i32 = 0;
const FILE_STANDARD_INFO_CLASS: i32 = 1;
const FILE_ID_INFO_CLASS: i32 = 18;
const FILE_STAT_BASIC_BY_NAME_INFO: i32 = 3;
const ERROR_FILE_NOT_FOUND: i32 = 2;
const ERROR_PATH_NOT_FOUND: i32 = 3;
const MAX_PATH: usize = 260;
const VOLUME_NAME_GUID: u32 = 0x1;
const DRIVE_REMOVABLE: u32 = 2;
const DRIVE_FIXED: u32 = 3;
/// 100 ns units from 1601-01-01 to 1970-01-01.
const UNIX_EPOCH_AS_FILETIME: i64 = 116_444_736_000_000_000;
/// Long enough for one scan, short enough that a drive letter or a link that
/// now leads elsewhere is noticed by a later one.
const VOLUME_ANSWER_LIFETIME: Duration = Duration::from_secs(30);

#[repr(C)]
#[derive(Default)]
struct StatBasicInformation {
    file_id: i64,
    creation_time: i64,
    last_access_time: i64,
    last_write_time: i64,
    change_time: i64,
    allocation_size: i64,
    end_of_file: i64,
    file_attributes: u32,
    reparse_tag: u32,
    number_of_links: u32,
    device_type: u32,
    device_characteristics: u32,
    reserved: u32,
    volume_serial_number: u64,
    file_id_128: [u8; 16],
}

#[repr(C)]
#[derive(Default)]
struct BasicInfo {
    creation_time: i64,
    last_access_time: i64,
    last_write_time: i64,
    change_time: i64,
    file_attributes: u32,
}

#[repr(C)]
#[derive(Default)]
struct StandardInfo {
    allocation_size: i64,
    end_of_file: i64,
    number_of_links: u32,
    delete_pending: u8,
    directory: u8,
}

#[repr(C)]
#[derive(Default)]
struct IdInfo {
    volume_serial_number: u64,
    file_id: [u8; 16],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandleEx(
        file: *mut c_void,
        class: i32,
        information: *mut c_void,
        size: u32,
    ) -> i32;
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> Option<unsafe extern "system" fn()>;
    fn GetFinalPathNameByHandleW(file: *mut c_void, path: *mut u16, length: u32, flags: u32)
        -> u32;
    fn GetDriveTypeW(root: *const u16) -> u32;
    fn GetVolumeInformationByHandleW(
        file: *mut c_void,
        volume_name: *mut u16,
        volume_name_length: u32,
        serial_number: *mut u32,
        maximum_component_length: *mut u32,
        file_system_flags: *mut u32,
        file_system_name: *mut u16,
        file_system_name_length: u32,
    ) -> i32;
}

type GetFileInformationByName = unsafe extern "system" fn(*const u16, i32, *mut c_void, u32) -> i32;

/// Windows 11 24H2 and later.
static BY_NAME: LazyLock<Option<GetFileInformationByName>> = LazyLock::new(|| {
    let module = wide(Path::new("kernelbase.dll"));
    // SAFETY: both names are NUL-terminated, and the function found under this
    // name has this signature.
    unsafe {
        let found = GetProcAddress(
            GetModuleHandleW(module.as_ptr()),
            c"GetFileInformationByName".as_ptr().cast(),
        )?;
        Some(std::mem::transmute::<
            unsafe extern "system" fn(),
            GetFileInformationByName,
        >(found))
    }
});

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

fn unix_time(filetime: i64) -> (i64, i64) {
    let since = filetime.saturating_sub(UNIX_EPOCH_AS_FILETIME);
    (
        since.div_euclid(10_000_000),
        since.rem_euclid(10_000_000) * 100,
    )
}

fn stamp(serial: u64, id: [u8; 16], size: i64, written: i64, changed: i64) -> FileStamp {
    let id = u128::from_le_bytes(id);
    FileStamp {
        dev: serial,
        ino: [id as u64, (id >> 64) as u64],
        size: size as u64,
        modified: unix_time(written),
        changed: unix_time(changed),
    }
}

/// `Some(None)` for a path that does not exist, `None` when that or the stamp
/// cannot be told.
pub(crate) fn file_stamp(path: &Path) -> Option<Option<FileStamp>> {
    if let Some(answer) = by_name(path) {
        return Some(answer);
    }
    match by_handle(path) {
        Ok(stamp) => Some(Some(stamp)),
        Err(error)
            if matches!(
                error.raw_os_error(),
                Some(ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND)
            ) =>
        {
            Some(None)
        }
        Err(_) => None,
    }
}

/// Without opening the file. `None` leaves the question to [`by_handle`].
fn by_name(path: &Path) -> Option<Option<FileStamp>> {
    let query = (*BY_NAME)?;
    let name = wide(path);
    if name[..name.len() - 1].contains(&0) {
        return None;
    }
    let mut info = StatBasicInformation::default();
    // SAFETY: `name` is NUL-terminated and `info` is writable and of the size
    // passed.
    let found = unsafe {
        query(
            name.as_ptr(),
            FILE_STAT_BASIC_BY_NAME_INFO,
            (&raw mut info).cast(),
            size_of::<StatBasicInformation>() as u32,
        )
    };
    if found == 0 {
        // A longer path is not looked up without the prefix `std` adds to it.
        let absent = name.len() <= MAX_PATH
            && matches!(
                io::Error::last_os_error().raw_os_error(),
                Some(ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND)
            );
        return absent.then_some(None);
    }
    // A link is followed by opening it, as the parser's read does.
    if info.file_attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return None;
    }
    Some(Some(stamp(
        info.volume_serial_number,
        info.file_id_128,
        info.end_of_file,
        info.last_write_time,
        info.change_time,
    )))
}

/// Reading attributes is refused by no other handle's share mode.
fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ_WRITE_DELETE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

fn information<T: Default>(file: &File, class: i32) -> io::Result<T> {
    let mut info = T::default();
    // SAFETY: the handle is open and `info` is writable and of the size passed.
    let read = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            class,
            (&raw mut info).cast(),
            size_of::<T>() as u32,
        )
    };
    if read == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info)
}

fn by_handle(path: &Path) -> io::Result<FileStamp> {
    let file = open(path)?;
    let basic: BasicInfo = information(&file, FILE_BASIC_INFO_CLASS)?;
    let standard: StandardInfo = information(&file, FILE_STANDARD_INFO_CLASS)?;
    let id: IdInfo = information(&file, FILE_ID_INFO_CLASS)?;
    Ok(stamp(
        id.volume_serial_number,
        id.file_id,
        standard.end_of_file,
        basic.last_write_time,
        basic.change_time,
    ))
}

#[derive(Clone, Copy)]
struct Volume {
    serial: u64,
    local_ntfs: bool,
}

/// The volume `path` leads to. `local_ntfs` is false for whatever cannot be
/// shown to be a fixed or removable drive with NTFS on it: a network share has
/// no volume GUID path, whichever letter or link leads to it.
fn volume_of(path: &Path) -> Option<Volume> {
    let file = open(path).ok()?;
    let serial = information::<IdInfo>(&file, FILE_ID_INFO_CLASS)
        .ok()?
        .volume_serial_number;
    let mut name = vec![0u16; 32 * 1024];
    // SAFETY: `name` is writable for the length passed.
    let length = unsafe {
        GetFinalPathNameByHandleW(
            file.as_raw_handle(),
            name.as_mut_ptr(),
            name.len() as u32,
            VOLUME_NAME_GUID,
        )
    } as usize;
    // `\\?\Volume{...}\`, up to and with the backslash after the brace.
    let root_length = (length < name.len())
        .then(|| {
            let brace = name[..length].iter().position(|&c| c == u16::from(b'}'))?;
            (brace + 1 < length).then_some(brace + 2)
        })
        .flatten();
    let local_ntfs = root_length.is_some_and(|root_length| {
        name.truncate(root_length);
        name.push(0);
        // SAFETY: `name` is NUL-terminated.
        let drive = unsafe { GetDriveTypeW(name.as_ptr()) };
        let mut system = [0u16; 16];
        // SAFETY: the handle is open, `system` is writable for the length
        // passed, and the other outputs are not asked for.
        let read = unsafe {
            GetVolumeInformationByHandleW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                system.as_mut_ptr(),
                system.len() as u32,
            )
        };
        matches!(drive, DRIVE_FIXED | DRIVE_REMOVABLE)
            && read != 0
            && system.starts_with(&[b'N', b'T', b'F', b'S', 0].map(u16::from))
    });
    Some(Volume { serial, local_ntfs })
}

/// Volume answers by folder. Those that have expired are dropped when another
/// is added, at most once per lifetime, so only folders of the last two stay.
struct Answers {
    swept: Instant,
    by_folder: HashMap<PathBuf, (Instant, Option<Volume>)>,
}

impl Answers {
    fn get(&self, folder: &Path) -> Option<Option<Volume>> {
        self.by_folder
            .get(folder)
            .filter(|(at, _)| at.elapsed() < VOLUME_ANSWER_LIFETIME)
            .map(|(_, volume)| *volume)
    }

    fn insert(&mut self, folder: &Path, volume: Option<Volume>, now: Instant) {
        if now.duration_since(self.swept) >= VOLUME_ANSWER_LIFETIME {
            self.by_folder
                .retain(|_, (at, _)| now.duration_since(*at) < VOLUME_ANSWER_LIFETIME);
            self.swept = now;
        }
        self.by_folder.insert(folder.to_path_buf(), (now, volume));
    }
}

static VOLUMES: LazyLock<Mutex<Answers>> = LazyLock::new(|| {
    Mutex::new(Answers {
        swept: Instant::now(),
        by_folder: HashMap::new(),
    })
});

fn volume_of_folder(folder: &Path) -> Option<Volume> {
    let answers = || VOLUMES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(volume) = answers().get(folder) {
        return volume;
    }
    let volume = volume_of(folder);
    answers().insert(folder, volume, Instant::now());
    volume
}

/// Whether `path` is on a local NTFS volume. `serial` is that of the file's
/// stamp: a file on the same volume as its folder, which is nearly every one,
/// shares the folder's answer. A link to another volume is asked itself.
pub(super) fn on_local_ntfs(path: &Path, serial: Option<u64>) -> bool {
    if let Some(serial) = serial {
        let folder = path.parent().and_then(volume_of_folder);
        if let Some(volume) = folder.filter(|volume| volume.serial == serial) {
            return volume.local_ntfs;
        }
    }
    volume_of(path).is_some_and(|volume| {
        volume.local_ntfs && serial.is_none_or(|serial| serial == volume.serial)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filetime_becomes_unix_time() {
        assert_eq!(unix_time(UNIX_EPOCH_AS_FILETIME), (0, 0));
        assert_eq!(unix_time(UNIX_EPOCH_AS_FILETIME + 10_000_001), (1, 100));
        assert_eq!(unix_time(UNIX_EPOCH_AS_FILETIME - 1), (-1, 999_999_900));
    }

    /// Where the call by name is missing, the stamps have to be the same ones.
    #[test]
    fn both_ways_give_the_same_stamp() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("a");
        std::fs::write(&path, b"abc").unwrap();
        let handle = by_handle(&path).unwrap();
        assert_eq!(handle.size, 3);
        if let Some(named) = by_name(&path) {
            assert_eq!(named, Some(handle));
        }
        assert_eq!(file_stamp(&path), Some(Some(handle)));
    }

    #[test]
    fn only_a_missing_path_is_absent() {
        let dir = tempfile::TempDir::new().unwrap();
        assert_eq!(file_stamp(&dir.path().join("none")), Some(None));
        assert_eq!(file_stamp(&dir.path().join("none/none")), Some(None));
        // Not a name a file can have, so whether it exists is not known.
        assert_eq!(file_stamp(&dir.path().join("a|b")), None);
        let long = dir.path().join("d".repeat(200)).join("e".repeat(200));
        assert_eq!(file_stamp(&long), Some(None));
        std::fs::create_dir_all(long.parent().unwrap()).unwrap();
        std::fs::write(&long, b"x").unwrap();
        assert_eq!(file_stamp(&long).flatten().map(|stamp| stamp.size), Some(1));
    }

    /// Creating a link needs a right that not every account has.
    #[test]
    fn a_link_has_the_stamp_of_its_target() {
        let dir = tempfile::TempDir::new().unwrap();
        let (target, link) = (dir.path().join("target"), dir.path().join("link"));
        std::fs::write(&target, b"abcd").unwrap();
        if std::os::windows::fs::symlink_file(&target, &link).is_err() {
            return;
        }
        assert_eq!(file_stamp(&link), file_stamp(&target));
        std::fs::remove_file(&target).unwrap();
        assert_eq!(file_stamp(&link), Some(None));
    }

    #[test]
    fn an_expired_volume_answer_is_dropped() {
        let start = Instant::now();
        let mut answers = Answers {
            swept: start,
            by_folder: HashMap::new(),
        };
        answers.insert(Path::new("a"), None, start);
        answers.insert(Path::new("b"), None, start + VOLUME_ANSWER_LIFETIME);
        assert_eq!(answers.by_folder.len(), 1);
        assert!(answers.by_folder.contains_key(Path::new("b")));
    }

    #[test]
    fn a_folder_of_the_test_drive_is_on_local_ntfs() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("a");
        std::fs::write(&path, b"x").unwrap();
        let serial = file_stamp(&path).flatten().unwrap().dev;
        assert!(on_local_ntfs(dir.path(), None));
        assert!(on_local_ntfs(&path, Some(serial)));
        assert!(!on_local_ntfs(&path, Some(serial ^ 1)));
        assert!(!on_local_ntfs(
            Path::new(r"\\localhost\no-such-share\a"),
            None
        ));
    }
}
