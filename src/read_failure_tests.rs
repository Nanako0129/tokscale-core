//! syrtis #636: a source that cannot be read for one scan must not drop its
//! usage, lose cache-only history, or go unreported.

use super::*;
use serial_test::serial;
use std::fs;
use std::os::unix::fs::PermissionsExt;

/// A cache home of its own, and the environment pointing at it.
struct Sandbox {
    home: tempfile::TempDir,
    cache: tempfile::TempDir,
    previous: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl Sandbox {
    fn new() -> Self {
        let home = tempfile::TempDir::new().unwrap();
        let cache = tempfile::TempDir::new().unwrap();
        let previous = ["HOME", "TOKSCALE_CONFIG_DIR"]
            .into_iter()
            .map(|key| {
                let value = std::env::var_os(key);
                unsafe { std::env::set_var(key, cache.path()) };
                (key, value)
            })
            .collect();
        Self {
            home,
            cache,
            previous,
        }
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.home.path().join(relative)
    }

    fn write(&self, relative: &str, content: &str) -> PathBuf {
        let path = self.path(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, content).unwrap();
        path
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            hold_unchanged_sources(false);
            hot_store::TEST_SETTLED_FOR.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        for (key, value) in &self.previous {
            match value {
                Some(value) => unsafe { std::env::set_var(key, value) },
                None => unsafe { std::env::remove_var(key) },
            }
        }
    }
}

/// Permissions taken away until dropped.
struct Locked(PathBuf, u32);

impl Locked {
    fn new(path: &Path) -> Self {
        let mode = fs::metadata(path).unwrap().permissions().mode();
        fs::set_permissions(path, fs::Permissions::from_mode(0o0)).unwrap();
        Self(path.to_path_buf(), mode)
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(self.1));
    }
}

#[derive(Clone, Copy, Debug)]
enum Lane {
    Materialized,
    Streaming,
    /// Streaming, with unchanged sources held in memory.
    #[cfg(target_os = "macos")]
    Held,
}

const LANES: &[Lane] = &[
    Lane::Materialized,
    Lane::Streaming,
    #[cfg(target_os = "macos")]
    Lane::Held,
];

type Incomplete = Vec<(&'static str, ReadErrorClass, usize)>;

/// Output tokens a scan of `home` reports for `client`, and what it could not
/// read.
fn scan(lane: Lane, home: &Path, client: &str) -> (i64, Incomplete) {
    let clients = [client.to_string()];
    let home = home.to_str().unwrap();
    let settings = scanner::ScannerSettings::default();
    let (output, health) = match lane {
        Lane::Materialized => {
            let (messages, health) =
                parse_all_messages_with_health(home, &clients, None, false, &settings, None);
            (messages.iter().map(|m| m.tokens.output).sum(), health)
        }
        _ => {
            #[cfg(target_os = "macos")]
            if matches!(lane, Lane::Held) {
                hot_store::TEST_SETTLED_FOR.store(10, std::sync::atomic::Ordering::Relaxed);
                hold_unchanged_sources(true);
            }
            let mut output = 0;
            let health = scan_messages_streaming(
                home,
                &clients,
                None,
                false,
                &settings,
                &|_| true,
                &mut |m: &UnifiedMessage| output += m.tokens.output,
            );
            (output, health)
        }
    };
    assert_eq!(health.is_complete(), health.incomplete.is_empty());
    let incomplete = health
        .incomplete
        .iter()
        .map(|read| (read.client, read.error, read.sources))
        .collect();
    (output, incomplete)
}

fn denied(client: &'static str) -> Incomplete {
    vec![(client, ReadErrorClass::PermissionDenied, 1)]
}

/// A directory that cannot be listed and the one cached file under it.
fn denied_directory(client: &'static str) -> Incomplete {
    vec![(client, ReadErrorClass::PermissionDenied, 2)]
}

fn claude_turn(n: u32, output: u32) -> String {
    format!(
        concat!(
            r#"{{"type":"user","timestamp":"2026-10-01T10:{n:02}:00.000Z","message":{{"role":"user","content":"turn {n}"}}}}"#,
            "\n",
            r#"{{"type":"assistant","timestamp":"2026-10-01T10:{n:02}:05.000Z","requestId":"req_{n}","message":{{"id":"msg_{n}","model":"claude-sonnet-4-5","usage":{{"input_tokens":10,"output_tokens":{output}}}}}}}"#,
            "\n",
        ),
        n = n,
        output = output
    )
}

fn pi_session() -> String {
    let mut lines = concat!(
        r#"{"type":"session","id":"s","timestamp":"2026-10-01T10:00:00.000Z","cwd":"/tmp/demo"}"#,
        "\n"
    )
    .to_string();
    for (n, output) in [(1, 5), (2, 1)] {
        lines.push_str(&format!(
            r#"{{"type":"message","id":"m{n}","timestamp":"2026-10-01T10:0{n}:00.000Z","message":{{"role":"assistant","provider":"anthropic","model":"claude-opus-5","usage":{{"input":10,"output":{output}}}}}}}"#
        ));
        lines.push('\n');
    }
    lines
}

fn codex_session() -> String {
    let count = |n: u32, total: u32, last: u32| {
        format!(
            r#"{{"timestamp":"2026-10-01T10:0{n}:00Z","type":"event_msg","payload":{{"type":"token_count","info":{{"total_token_usage":{{"input_tokens":{n}0,"output_tokens":{total},"total_tokens":{total}}},"last_token_usage":{{"input_tokens":10,"output_tokens":{last},"total_tokens":{last}}}}}}}}}"#
        ) + "\n"
    };
    r#"{"timestamp":"2026-10-01T10:00:00Z","type":"turn_context","payload":{"model":"gpt-5.5"}}"#
        .to_string()
        + "\n"
        + &count(1, 5, 5)
        + &count(2, 6, 1)
}

fn gemini_session() -> String {
    let message = |n: u32, output: u32| {
        format!(
            r#"{{"id":"{n}","type":"gemini","timestamp":"2026-10-01T10:0{n}:00.000Z","model":"gemini-2.5-pro","tokens":{{"input":10,"output":{output},"cached":0,"thoughts":0,"tool":0,"total":20}}}}"#
        )
    };
    format!(
        r#"{{"sessionId":"s","projectHash":"h","startTime":"2026-10-01T10:00:00.000Z","lastUpdated":"2026-10-01T10:02:00.000Z","messages":[{},{}]}}"#,
        message(1, 5),
        message(2, 1)
    )
}

/// One file of 6 output tokens per file-backed lane shape: the Claude and Codex
/// batches, the Gemini block and the simple lane.
fn file_sources() -> [(&'static str, &'static str, String); 4] {
    [
        (
            "claude",
            ".claude/projects/p/s.jsonl",
            claude_turn(1, 5) + &claude_turn(2, 1),
        ),
        ("codex", ".codex/sessions/rollout-s.jsonl", codex_session()),
        (
            "gemini",
            ".gemini/tmp/h/chats/session-s.json",
            gemini_session(),
        ),
        ("pi", ".pi/agent/sessions/p/s.jsonl", pi_session()),
    ]
}

#[test]
#[serial]
fn unreadable_file_is_served_from_the_cache_and_reported() {
    for (client, relative, content) in file_sources() {
        for &lane in LANES {
            let sandbox = Sandbox::new();
            let path = sandbox.write(relative, &content);
            let home = sandbox.home.path();
            assert_eq!(scan(lane, home, client), (6, vec![]), "{client} {lane:?}");
            {
                let _locked = Locked::new(&path);
                // Twice: what stood in for the file must not pass for a read.
                for _ in 0..2 {
                    assert_eq!(
                        scan(lane, home, client),
                        (6, denied(client)),
                        "{client} {lane:?}: unreadable"
                    );
                }
            }
            assert_eq!(
                scan(lane, home, client),
                (6, vec![]),
                "{client} {lane:?}: back"
            );
            // Grown, then unreadable: the file time and size no longer match.
            fs::write(&path, content.clone() + "\n").unwrap();
            {
                let _locked = Locked::new(&path);
                assert_eq!(
                    scan(lane, home, client),
                    (6, denied(client)),
                    "{client} {lane:?}: grown and unreadable"
                );
            }
            fs::remove_file(&path).unwrap();
            assert_eq!(
                scan(lane, home, client),
                (0, vec![]),
                "{client} {lane:?}: control, a deleted file is gone"
            );
        }
    }
}

#[test]
#[serial]
fn partial_read_does_not_replace_the_entry() {
    use sessions::claudecode::{set_read_fault_for_test, ReadFault};
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let first = claude_turn(1, 5);
        let content = first.clone() + &claude_turn(2, 1);
        let path = sandbox.write(".claude/projects/p/s.jsonl", &content);
        let home = sandbox.home.path();
        assert_eq!(scan(lane, home, "claude"), (6, vec![]));
        // Rewritten longer, so the whole file is read again and fails halfway.
        fs::write(&path, format!("{content}{}", claude_turn(3, 7))).unwrap();
        set_read_fault_for_test(&path, Some(ReadFault::ReadsAfter(first.len() as u64)));
        let failed = scan(lane, home, "claude");
        set_read_fault_for_test(&path, None);
        assert_eq!(
            failed,
            (6, vec![("claude", ReadErrorClass::Io, 1)]),
            "{lane:?}"
        );
        assert_eq!(scan(lane, home, "claude"), (13, vec![]), "{lane:?}");
    }
}

#[test]
#[serial]
fn unreadable_directory_is_served_from_the_cache_and_reported() {
    for (client, relative, content) in file_sources() {
        for &lane in LANES {
            let sandbox = Sandbox::new();
            let path = sandbox.write(relative, &content);
            let directory = path.parent().unwrap();
            let home = sandbox.home.path();
            assert_eq!(scan(lane, home, client), (6, vec![]), "{client} {lane:?}");
            {
                let _locked = Locked::new(directory);
                assert_eq!(
                    scan(lane, home, client),
                    (6, denied_directory(client)),
                    "{client} {lane:?}"
                );
            }
            fs::remove_dir_all(directory).unwrap();
            assert_eq!(scan(lane, home, client), (0, vec![]), "{client} {lane:?}");
        }
    }
}

fn opencode_db(path: &Path) -> rusqlite::Connection {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let connection = rusqlite::Connection::open(path).unwrap();
    connection
        .execute_batch(
            r#"CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT);
               CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT);
               INSERT INTO message VALUES ('m', 's', 1750000000000,
                 '{"role":"assistant","modelID":"gpt-5","providerID":"openai","tokens":{"input":10,"output":6,"reasoning":0,"cache":{"read":0,"write":0}},"time":{"created":1750000000000}}');"#,
        )
        .unwrap();
    connection
}

#[test]
#[serial]
fn locked_database_is_reported() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let writer = opencode_db(&sandbox.path(".local/share/opencode/opencode.db"));
        let home = sandbox.home.path();
        assert_eq!(scan(lane, home, "opencode"), (6, vec![]), "{lane:?}");
        // Changed, so the materialized path has to open it again.
        writer
            .execute_batch("CREATE TABLE touched (x); BEGIN EXCLUSIVE")
            .unwrap();
        // Only the materialized path caches OpenCode databases.
        let expected = match lane {
            Lane::Materialized => 6,
            _ => 0,
        };
        assert_eq!(
            scan(lane, home, "opencode"),
            (expected, vec![("opencode", ReadErrorClass::Busy, 1)]),
            "{lane:?}"
        );
        writer.execute_batch("COMMIT").unwrap();
        assert_eq!(scan(lane, home, "opencode"), (6, vec![]), "{lane:?}");
    }
}

#[test]
#[serial]
fn unreadable_cached_database_is_served_from_the_cache() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let db = sandbox.path(".local/share/zed/threads/threads.db");
        fs::create_dir_all(db.parent().unwrap()).unwrap();
        let connection = rusqlite::Connection::open(&db).unwrap();
        connection
            .execute_batch(
                r#"CREATE TABLE threads (id TEXT PRIMARY KEY, summary TEXT, updated_at TEXT, data_type TEXT, data BLOB);
                   INSERT INTO threads VALUES ('t', 'x', '2026-05-01T12:30:00Z', 'json', CAST(
                     '{"model":{"provider":"zed.dev","model":"gpt-5.2"},"request_token_usage":{"u":{"input_tokens":12,"output_tokens":6}}}' AS BLOB));"#,
            )
            .unwrap();
        drop(connection);
        let home = sandbox.home.path();
        assert_eq!(scan(lane, home, "zed"), (6, vec![]), "{lane:?}");
        {
            let _locked = Locked::new(&db);
            assert_eq!(
                scan(lane, home, "zed"),
                (6, denied("zed")),
                "{lane:?}: file"
            );
        }
        {
            let _locked = Locked::new(db.parent().unwrap());
            assert_eq!(
                scan(lane, home, "zed"),
                (6, denied("zed")),
                "{lane:?}: directory"
            );
        }
        fs::remove_file(&db).unwrap();
        assert_eq!(scan(lane, home, "zed"), (0, vec![]), "{lane:?}: deleted");
    }
}

/// A transcript whose first two turns only the cache still holds: 5 + 1 kept,
/// 7 in the file.
fn compacted(sandbox: &Sandbox, lane: Lane) -> PathBuf {
    let path = sandbox.write(
        ".claude/projects/p/s.jsonl",
        &(claude_turn(1, 5) + &claude_turn(2, 1)),
    );
    let home = sandbox.home.path();
    assert_eq!(scan(lane, home, "claude"), (6, vec![]));
    fs::write(&path, claude_turn(3, 7)).unwrap();
    assert_eq!(scan(lane, home, "claude"), (13, vec![]));
    path
}

#[test]
#[serial]
fn a_root_out_of_reach_keeps_the_history() {
    for &lane in LANES {
        // An unmounted disk: the root itself is not there.
        let sandbox = Sandbox::new();
        compacted(&sandbox, lane);
        sandbox.write(".claude/transcripts/other.jsonl", &claude_turn(9, 100));
        let home = sandbox.home.path();
        let (root, away) = (sandbox.path(".claude/projects"), sandbox.path("away"));
        fs::rename(&root, &away).unwrap();
        assert_eq!(scan(lane, home, "claude"), (100, vec![]), "{lane:?}");
        fs::rename(&away, &root).unwrap();
        assert_eq!(
            scan(lane, home, "claude"),
            (113, vec![]),
            "{lane:?}: absent root"
        );

        // A revoked permission on the root: still counted, and reported.
        {
            let _locked = Locked::new(&root);
            assert_eq!(
                scan(lane, home, "claude"),
                (113, denied_directory("claude")),
                "{lane:?}: unreadable root"
            );
        }
        assert_eq!(scan(lane, home, "claude"), (113, vec![]), "{lane:?}");

        // A linked project directory whose volume is away.
        let volume = sandbox.path("volume");
        fs::rename(root.join("p"), &volume).unwrap();
        std::os::unix::fs::symlink(&volume, root.join("p")).unwrap();
        fs::rename(&volume, &away).unwrap();
        assert_eq!(scan(lane, home, "claude"), (100, vec![]), "{lane:?}");
        fs::rename(&away, &volume).unwrap();
        fs::remove_file(root.join("p")).unwrap();
        fs::rename(&volume, root.join("p")).unwrap();
        assert_eq!(
            scan(lane, home, "claude"),
            (113, vec![]),
            "{lane:?}: dangling link"
        );
    }
}

#[test]
#[serial]
fn deleting_one_file_still_prunes_it() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let path = compacted(&sandbox, lane);
        // A lane with no file at all loads, and so prunes, nothing.
        sandbox.write(".claude/projects/q/other.jsonl", &claude_turn(9, 100));
        let home = sandbox.home.path();
        fs::remove_file(&path).unwrap();
        assert_eq!(scan(lane, home, "claude"), (100, vec![]), "{lane:?}");
        fs::write(&path, claude_turn(3, 7)).unwrap();
        assert_eq!(scan(lane, home, "claude"), (107, vec![]), "{lane:?}");
    }
}

fn claude_shards(sandbox: &Sandbox) -> Vec<PathBuf> {
    walkdir::WalkDir::new(sandbox.cache.path())
        .into_iter()
        .filter_map(Result::ok)
        .map(walkdir::DirEntry::into_path)
        .filter(|path| {
            path.parent().is_some_and(|dir| dir.ends_with("claude"))
                && path.extension().is_some_and(|ext| ext == "bin")
        })
        .collect()
}

#[test]
#[serial]
fn unreadable_shard_is_not_rewritten_by_a_full_refresh() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        compacted(&sandbox, lane);
        let home = sandbox.home.path();
        let shards = claude_shards(&sandbox);
        assert_eq!(shards.len(), 1);
        let before = fs::read(&shards[0]).unwrap();
        let during = {
            let _locked = Locked::new(&shards[0]);
            scan(lane, home, "claude")
        };
        assert_eq!(fs::read(&shards[0]).unwrap(), before, "{lane:?}: untouched");
        assert_eq!(scan(lane, home, "claude"), (13, vec![]), "{lane:?}");
        assert_eq!(during, (7, denied("claude")), "{lane:?}");
    }
}

#[test]
#[serial]
fn unreadable_shard_is_not_rewritten_by_a_tick() {
    let sandbox = Sandbox::new();
    let path = compacted(&sandbox, Lane::Materialized);
    let home = sandbox.home.path();
    let tick = || {
        let (messages, health) = parse_all_messages_with_health(
            home.to_str().unwrap(),
            &["claude".to_string()],
            None,
            false,
            &scanner::ScannerSettings::default(),
            Some(0),
        );
        (
            messages.iter().map(|m| m.tokens.output).sum::<i64>(),
            health.is_complete(),
        )
    };
    let shard = claude_shards(&sandbox).remove(0);
    let before = fs::read(&shard).unwrap();
    fs::write(&path, claude_turn(3, 7) + &claude_turn(4, 2)).unwrap();
    let during = {
        let _locked = Locked::new(&shard);
        let during = tick();
        assert_eq!(fs::read_dir(shard.parent().unwrap()).unwrap().count(), 1);
        during
    };
    assert_eq!(fs::read(&shard).unwrap(), before, "untouched");
    // What the tick held is written with the history the shard kept.
    assert!(flush_pending_cache_writes());
    assert_eq!(scan(Lane::Materialized, home, "claude"), (15, vec![]));
    assert_eq!(during, (9, false));
}

#[test]
#[serial]
fn parallel_scans_report_only_their_own_failures() {
    let sandbox = Sandbox::new();
    let other = tempfile::TempDir::new().unwrap();
    let mut homes = Vec::new();
    for home in [sandbox.home.path(), other.path()] {
        let dir = home.join(".claude/projects/p");
        fs::create_dir_all(&dir).unwrap();
        for n in 0..40 {
            fs::write(dir.join(format!("{n}.jsonl")), claude_turn(n, 1)).unwrap();
        }
        homes.push(home.to_path_buf());
    }
    for home in &homes {
        assert_eq!(scan(Lane::Streaming, home, "claude"), (40, vec![]));
    }
    let _locked = Locked::new(&homes[1].join(".claude/projects/p/7.jsonl"));
    std::thread::scope(|scope| {
        for (home, expected) in [(&homes[0], vec![]), (&homes[1], denied("claude"))] {
            for &lane in LANES {
                let expected = expected.clone();
                scope.spawn(move || {
                    for _ in 0..15 {
                        assert_eq!(scan(lane, home, "claude"), (40, expected.clone()));
                    }
                });
            }
        }
    });
}

#[test]
#[serial]
fn graph_entry_point_carries_the_health() {
    let sandbox = Sandbox::new();
    let path = sandbox.write(".claude/projects/p/s.jsonl", &claude_turn(1, 5));
    let graph = || {
        let options = ReportOptions {
            home_dir: Some(sandbox.home.path().to_str().unwrap().to_string()),
            use_env_roots: false,
            clients: Some(vec!["claude".to_string()]),
            ..Default::default()
        };
        let (report, health) = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(generate_graph_with_loaded_pricing_inner(
                None,
                options,
                None,
                GraphPricingMode::LocalOnly,
            ))
            .unwrap();
        (report.into_graph().summary.total_tokens, health)
    };
    let (total, health) = graph();
    assert_eq!((total, health.is_complete()), (15, true));
    let _locked = Locked::new(&path);
    let (total, health) = graph();
    assert_eq!((total, health.is_complete()), (15, false));
}
