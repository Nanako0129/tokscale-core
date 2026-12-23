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

/// A link that leads to itself in place of a file until dropped: an open
/// error that is neither "refused" nor "not there".
struct Looped(PathBuf, PathBuf);

impl Looped {
    fn new(path: &Path) -> Self {
        let aside = path.with_extension("aside");
        fs::rename(path, &aside).unwrap();
        std::os::unix::fs::symlink(path, path).unwrap();
        Self(path.to_path_buf(), aside)
    }

    /// Whether nothing replaced the link.
    fn untouched(&self) -> bool {
        fs::symlink_metadata(&self.0).is_ok_and(|metadata| metadata.is_symlink())
    }
}

impl Drop for Looped {
    fn drop(&mut self) {
        let _ = fs::rename(&self.1, &self.0);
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
fn unreadable_directory_is_reported_and_its_history_kept() {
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
                    (0, denied(client)),
                    "{client} {lane:?}"
                );
            }
            assert_eq!(
                scan(lane, home, client),
                (6, vec![]),
                "{client} {lane:?}: back"
            );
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
                (0, denied("zed")),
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

        // A revoked permission on the root: reported, and nothing pruned.
        {
            let _locked = Locked::new(&root);
            assert_eq!(
                scan(lane, home, "claude"),
                (100, denied("claude")),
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
        let during = {
            let looped = Looped::new(&shards[0]);
            let during = scan(lane, home, "claude");
            assert!(looped.untouched(), "{lane:?}: untouched");
            during
        };
        assert_eq!(scan(lane, home, "claude"), (13, vec![]), "{lane:?}");
        assert_eq!(
            during,
            (7, vec![("claude", ReadErrorClass::Io, 1)]),
            "{lane:?}"
        );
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
    fs::write(&path, claude_turn(3, 7) + &claude_turn(4, 2)).unwrap();
    let during = {
        let looped = Looped::new(&shard);
        let during = tick();
        assert!(looped.untouched());
        during
    };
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
    // The same through the public entry point with a source context.
    let context = ResolvedLocalSourceContext::capture(
        Some(sandbox.home.path().to_path_buf()),
        false,
        scanner::ScannerSettings::default(),
    )
    .unwrap();
    let options = ReportOptions {
        clients: Some(vec!["claude".to_string()]),
        ..Default::default()
    };
    let (report, health) = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(
            generate_local_graph_report_local_only_with_source_context_and_health(
                &context, options,
            ),
        )
        .unwrap();
    assert_eq!(report.into_graph().summary.total_tokens, 15);
    assert!(!health.is_complete());
}

#[test]
#[serial]
fn an_excluded_directory_is_not_reported() {
    let sandbox = Sandbox::new();
    sandbox.write(".claude/projects/p/s.jsonl", &claude_turn(1, 5));
    let mirror = sandbox.path(".cc-mirror");
    fs::create_dir_all(&mirror).unwrap();
    let _locked = Locked::new(&mirror);
    let mut settings = scanner::ScannerSettings::default();
    let complete = |settings: &scanner::ScannerSettings| {
        scan_messages_streaming(
            sandbox.home.path().to_str().unwrap(),
            &["claude".to_string()],
            None,
            false,
            settings,
            &|_| true,
            &mut |_| {},
        )
        .is_complete()
    };
    assert!(!complete(&settings), "control");
    settings
        .excluded_scan_paths
        .insert("claude".to_string(), vec![mirror.clone()]);
    assert!(complete(&settings));
}

#[test]
#[serial]
fn an_unreadable_event_log_does_not_hold_back_database_rows() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let db = sandbox.path(".copilot/data.db");
        let events = sandbox.write(".copilot/session-state/one/events.jsonl", "{}\n");
        let connection = rusqlite::Connection::open(&db).unwrap();
        connection
            .execute_batch("CREATE TABLE sessions (id TEXT, model TEXT, total_input_tokens INTEGER, total_output_tokens INTEGER, total_cached_tokens INTEGER, total_reasoning_tokens INTEGER, total_nano_aiu INTEGER, created_at TEXT, agent TEXT)")
            .unwrap();
        let insert = |id: &str, output: u32| {
            connection
                .execute_batch(&format!(
                    "INSERT INTO sessions VALUES ('{id}', 'gpt-5.4-mini', 10, {output}, 0, 0, 0, '2026-07-01T12:00:00Z', NULL)"
                ))
                .unwrap()
        };
        insert("one", 5);
        let home = sandbox.home.path();
        assert_eq!(scan(lane, home, "copilot"), (5, vec![]), "{lane:?}");
        insert("two", 1);
        // The log is also a source of its own, and reported as one.
        let _locked = Locked::new(&events);
        assert_eq!(
            scan(lane, home, "copilot"),
            (6, denied("copilot")),
            "{lane:?}"
        );
    }
}

/// The cache files named by `wanted`.
fn cache_files(sandbox: &Sandbox, wanted: impl Fn(&Path) -> bool) -> Vec<PathBuf> {
    walkdir::WalkDir::new(sandbox.cache.path())
        .into_iter()
        .filter_map(Result::ok)
        .map(walkdir::DirEntry::into_path)
        .filter(|path| wanted(path))
        .collect()
}

#[test]
#[serial]
fn an_unreadable_cache_folder_or_lock_is_reported() {
    for &lane in LANES {
        for wanted in [
            (|path: &Path| path.is_dir() && path.ends_with("claude")) as fn(&Path) -> bool,
            |path: &Path| path.extension().is_some_and(|ext| ext == "lock"),
        ] {
            let sandbox = Sandbox::new();
            compacted(&sandbox, lane);
            let home = sandbox.home.path();
            let found = cache_files(&sandbox, wanted);
            assert_eq!(found.len(), 1);
            {
                let _locked = Locked::new(&found[0]);
                let (output, incomplete) = scan(lane, home, "claude");
                assert_eq!((output, incomplete.len()), (7, 1), "{lane:?} {found:?}");
            }
        }
    }
}

#[test]
#[serial]
fn a_refused_shard_is_rebuilt() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        compacted(&sandbox, lane);
        let home = sandbox.home.path();
        let shard = claude_shards(&sandbox).remove(0);
        // Never restored: the save replaces the file.
        std::mem::forget(Locked::new(&shard));
        scan(lane, home, "claude");
        assert!(fs::read(&shard).is_ok(), "{lane:?}: replaced");
        assert_eq!(scan(lane, home, "claude"), (7, vec![]), "{lane:?}");
    }
}

#[test]
#[serial]
fn a_shard_that_failed_to_load_is_not_saved() {
    let sandbox = Sandbox::new();
    let path = compacted(&sandbox, Lane::Materialized);
    let identity = message_cache::CacheIdentity::for_client(ClientId::Claude);
    let mut entry = message_cache::SourceMessageCache::load()
        .get(identity, &path)
        .unwrap()
        .clone();
    entry.messages[0].tokens.output += 1;
    let shard = claude_shards(&sandbox).remove(0);
    let before = fs::read(&shard).unwrap();
    let mut cache = {
        let _looped = Looped::new(&shard);
        message_cache::SourceMessageCache::load()
    };
    assert!(cache.lacks(identity, &path), "nor held as empty");
    // Readable again by the time of the save.
    cache.insert(entry);
    cache.save_if_dirty();
    assert_eq!(fs::read(&shard).unwrap(), before);
}

#[test]
#[serial]
fn an_unreadable_sidecar_keeps_the_retained_turns() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let meta = sandbox.write(".claude/projects/p/s.meta.json", "{}");
        compacted(&sandbox, lane);
        let home = sandbox.home.path();
        {
            let _locked = Locked::new(&meta);
            assert_eq!(
                scan(lane, home, "claude"),
                (13, vec![("claude", ReadErrorClass::Io, 1)]),
                "{lane:?}"
            );
        }
        assert_eq!(scan(lane, home, "claude"), (13, vec![]), "{lane:?}");
    }
}

#[test]
#[serial]
fn a_database_waiting_for_recovery_is_served_from_the_cache() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let db = sandbox.path(".local/share/zed/threads/threads.db");
        fs::create_dir_all(db.parent().unwrap()).unwrap();
        let elsewhere = sandbox.path("elsewhere.db");
        let writer = rusqlite::Connection::open(&elsewhere).unwrap();
        writer
            .execute_batch(
                r#"CREATE TABLE threads (id TEXT PRIMARY KEY, summary TEXT, updated_at TEXT, data_type TEXT, data BLOB);
                   INSERT INTO threads VALUES ('t', 'x', '2026-05-01T12:30:00Z', 'json', CAST(
                     '{"model":{"provider":"zed.dev","model":"gpt-5.2"},"request_token_usage":{"u":{"input_tokens":12,"output_tokens":6}}}' AS BLOB));
                   CREATE TABLE filler (x BLOB);"#,
            )
            .unwrap();
        fs::copy(&elsewhere, &db).unwrap();
        let home = sandbox.home.path();
        assert_eq!(scan(lane, home, "zed"), (6, vec![]), "{lane:?}");
        // A transaction cut off after it spilled: the copy has a hot journal.
        writer
            .execute_batch(
                "PRAGMA cache_size = 1; BEGIN;
                 WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 200)
                 INSERT INTO filler SELECT randomblob(2000) FROM n;",
            )
            .unwrap();
        fs::copy(&elsewhere, &db).unwrap();
        fs::copy(
            sandbox.path("elsewhere.db-journal"),
            sandbox.path(".local/share/zed/threads/threads.db-journal"),
        )
        .unwrap();
        assert_eq!(
            scan(lane, home, "zed"),
            (6, vec![("zed", ReadErrorClass::Io, 1)]),
            "{lane:?}"
        );
    }
}

#[test]
fn a_database_that_vanished_is_not_a_read_failure() {
    let directory = tempfile::TempDir::new().unwrap();
    let (opened, error) = source_health::watch(|| {
        source_health::open_sqlite(
            &directory.path().join("gone.db"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .is_ok()
    });
    assert_eq!((opened, error), (false, None));
}

#[test]
#[serial]
fn a_link_to_an_unreadable_file_is_reported() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let target = sandbox.write("volume/s.jsonl", &pi_session());
        let link = sandbox.path(".pi/agent/sessions/p/s.jsonl");
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let home = sandbox.home.path();
        assert_eq!(scan(lane, home, "pi"), (6, vec![]), "{lane:?}");
        let _locked = Locked::new(target.parent().unwrap());
        assert_eq!(scan(lane, home, "pi"), (0, denied("pi")), "{lane:?}");
    }
}

#[test]
#[serial]
fn a_kiro_session_whose_messages_cannot_be_looked_at_is_kept() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        sandbox.write(
            ".kiro/sessions/w/sess_a/session.json",
            r#"{"schemaVersion":"1.0.0","id":"sess_a","modelId":"claude-opus-4.6","workspacePaths":["/tmp/demo"]}"#,
        );
        let target = sandbox.write(
            "volume/messages.jsonl",
            concat!(
                "{\"timestamp\":\"2026-06-20T10:00:00Z\",\"payload\":{\"type\":\"user\",\"content\":\"hello\"}}\n",
                "{\"payload\":{\"type\":\"assistant\",\"content\":\"an answer long enough to count\"}}\n",
                "{\"payload\":{\"type\":\"usage_summary\",\"elapsedTime\":2500}}\n",
            ),
        );
        std::os::unix::fs::symlink(
            &target,
            sandbox.path(".kiro/sessions/w/sess_a/messages.jsonl"),
        )
        .unwrap();
        let home = sandbox.home.path();
        let (output, incomplete) = scan(lane, home, "kiro");
        assert!(output > 0 && incomplete.is_empty(), "{lane:?}: control");
        let _locked = Locked::new(target.parent().unwrap());
        assert_eq!(
            scan(lane, home, "kiro"),
            (output, denied("kiro")),
            "{lane:?}"
        );
    }
}

#[test]
#[serial]
fn an_unreadable_droid_transcript_leaves_the_fresh_total() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let settings = |output: u32| {
            sandbox.write(
                ".factory/sessions/s.settings.json",
                &format!(
                    r#"{{"model":"claude-opus-4-5","tokenUsage":{{"inputTokens":900,"outputTokens":{output}}}}}"#
                ),
            )
        };
        settings(100);
        let reply = |day: u32| {
            format!(
                r#"{{"type":"message","timestamp":"2026-08-0{day}T12:00:00Z","message":{{"role":"assistant","content":"a reply"}}}}"#
            ) + "\n"
        };
        let transcript = sandbox.write(".factory/sessions/s.jsonl", &(reply(5) + &reply(7)));
        let home = sandbox.home.path();
        assert_eq!(scan(lane, home, "droid"), (100, vec![]), "{lane:?}");
        settings(150);
        let _locked = Locked::new(&transcript);
        assert_eq!(
            scan(lane, home, "droid"),
            (150, denied("droid")),
            "{lane:?}"
        );
    }
}

#[test]
fn a_lasting_read_error_ends_the_parse() {
    // Reading a directory fails the same way on every call.
    let directory = tempfile::TempDir::new().unwrap();
    let path = directory.path().to_path_buf();
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || done.send(sessions::pi::parse_pi_file(&path).len()));
    assert_eq!(
        finished.recv_timeout(std::time::Duration::from_secs(20)),
        Ok(0)
    );
}

#[test]
#[serial]
fn an_unreadable_sidecar_does_not_hold_back_a_grown_transcript() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        let meta = sandbox.write(".claude/projects/p/s.meta.json", "{}");
        let path = sandbox.write(
            ".claude/projects/p/s.jsonl",
            &(claude_turn(1, 5) + &claude_turn(2, 1)),
        );
        let home = sandbox.home.path();
        assert_eq!(scan(lane, home, "claude"), (6, vec![]), "{lane:?}");
        // Turn 1 is compacted away, turns 3 and 4 are new.
        fs::write(
            &path,
            claude_turn(2, 1) + &claude_turn(3, 7) + &claude_turn(4, 2),
        )
        .unwrap();
        {
            let _locked = Locked::new(&meta);
            assert_eq!(
                scan(lane, home, "claude"),
                (15, vec![("claude", ReadErrorClass::Io, 1)]),
                "{lane:?}"
            );
        }
        assert_eq!(scan(lane, home, "claude"), (15, vec![]), "{lane:?}");
    }
}

#[cfg(target_os = "macos")]
#[test]
#[serial]
fn a_source_whose_cache_failed_to_load_is_not_held_as_empty() {
    let sandbox = Sandbox::new();
    let path = compacted(&sandbox, Lane::Streaming);
    let home = sandbox.home.path();
    // Compacted to nothing: only the cache has its usage.
    fs::write(
        &path,
        concat!(
            r#"{"type":"user","timestamp":"2026-10-01T10:30:00.000Z","message":{"role":"user","content":"summary"}}"#,
            "\n"
        ),
    )
    .unwrap();
    assert_eq!(scan(Lane::Streaming, home, "claude"), (13, vec![]));
    // The lock, not the shard: a shard that cannot be looked at has no stamp,
    // and nothing is held without one.
    let lock = cache_files(&sandbox, |path| {
        path.extension().is_some_and(|ext| ext == "lock")
    })
    .remove(0);
    {
        let _locked = Locked::new(&lock);
        assert_eq!(scan(Lane::Held, home, "claude"), (0, denied("claude")));
    }
    assert_eq!(scan(Lane::Held, home, "claude"), (13, vec![]));
}

#[test]
#[serial]
fn an_excluded_unreadable_profile_database_is_not_reported() {
    let sandbox = Sandbox::new();
    let db = sandbox.write(".hermes/profiles/work/state.db", "");
    let profile = db.parent().unwrap();
    let _locked = Locked::new(profile);
    let mut settings = scanner::ScannerSettings::default();
    let complete = |settings: &scanner::ScannerSettings| {
        scan_messages_streaming(
            sandbox.home.path().to_str().unwrap(),
            &["hermes".to_string()],
            None,
            false,
            settings,
            &|_| true,
            &mut |_| {},
        )
        .is_complete()
    };
    assert!(!complete(&settings), "control");
    settings
        .excluded_scan_paths
        .insert("hermes".to_string(), vec![profile.to_path_buf()]);
    assert!(complete(&settings));
}

/// The deletion has to be noticed although the file first left the scan for
/// another reason: its folder could not be read.
#[test]
#[serial]
fn a_file_deleted_after_its_folder_was_unreadable_leaves_no_history() {
    for &lane in LANES {
        let sandbox = Sandbox::new();
        for n in 0..20 {
            sandbox.write(
                &format!(".claude/projects/other/{n}.jsonl"),
                &claude_turn(n, 1),
            );
        }
        let path = sandbox.write(".claude/projects/p/s.jsonl", &claude_turn(30, 1000));
        let home = sandbox.home.path();
        for _ in 0..3 {
            assert_eq!(scan(lane, home, "claude").0, 1020, "{lane:?}");
        }
        {
            let _locked = Locked::new(path.parent().unwrap());
            assert!(!scan(lane, home, "claude").1.is_empty(), "{lane:?}: control");
        }
        fs::remove_file(&path).unwrap();
        assert_eq!(scan(lane, home, "claude").0, 20, "{lane:?}: deleted");
        fs::write(&path, claude_turn(31, 1)).unwrap();
        assert_eq!(scan(lane, home, "claude").0, 21, "{lane:?}: a new file");
    }
}
