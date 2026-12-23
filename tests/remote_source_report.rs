use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serial_test::serial;
use tempfile::TempDir;
use tokscale_core::{
    aggregate_remote_usage_from_source_v1, aggregate_remote_usage_v1, pricing::ModelPricing,
    LocalParseOptions, RemotePricingDiagnostic, RemotePricingSnapshot, RemoteSourceContextError,
    RemoteSourceContextV1, RemoteSourceScopeTokenV1, RemoteSourceUsageError, RemoteUsageQueryV1,
    ScannerSettings,
};

fn query_for_clients(clients: Vec<String>) -> RemoteUsageQueryV1 {
    RemoteUsageQueryV1 {
        clients,
        start_date: "2040-01-01".to_owned(),
        end_date_exclusive: "2040-01-02".to_owned(),
        timezone: "UTC".to_owned(),
        tzdb_revision: "2026c".to_owned(),
    }
}

fn query() -> RemoteUsageQueryV1 {
    query_for_clients(vec!["codex".to_owned()])
}

fn context(
    home: &Path,
    config: &Path,
    data: &Path,
    cache: &Path,
    settings: ScannerSettings,
) -> (RemoteSourceContextV1, RemoteSourceScopeTokenV1) {
    let fingerprint =
        RemoteSourceContextV1::preview_fingerprint(home, config, data, cache, &settings).unwrap();
    let token = RemoteSourceScopeTokenV1::new(fingerprint, 7);
    let context = RemoteSourceContextV1::new(home, config, data, cache, settings, token).unwrap();
    (context, token)
}

fn write_codex_fixture(home: &Path) {
    let path = home.join(".codex/sessions/remote.jsonl");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, include_str!("fixtures/codex_duration_timing.jsonl")).unwrap();
}

fn write_cc_mirror_fixture(home: &Path) {
    let variant = home.join(".cc-mirror/kimi-code");
    let config = variant.join("config");
    let project = config.join("projects/proj");
    fs::create_dir_all(&project).unwrap();
    fs::write(
        variant.join("variant.json"),
        serde_json::json!({
            "name": "kimi-code",
            "provider": "kimi",
            "configDir": config,
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        project.join("session.jsonl"),
        r#"{"type":"assistant","timestamp":"2040-01-01T11:00:00.000Z","requestId":"req_variant","message":{"id":"msg_variant","model":"claude-3-5-sonnet","usage":{"input_tokens":300,"output_tokens":70}}}"#,
    )
    .unwrap();
}

/// A cc-mirror variant whose `configDir` points wherever `escape_to` says.
/// The value is file content, so it is chosen by whatever can write this file
/// — not by the caller who approved the roots.
fn write_cc_mirror_fixture_at(home: &Path, variant: &str, config: &Path, request_id: &str) {
    let variant_dir = home.join(".cc-mirror").join(variant);
    let project = config.join("projects/proj");
    fs::create_dir_all(&project).unwrap();
    fs::create_dir_all(&variant_dir).unwrap();
    fs::write(
        variant_dir.join("variant.json"),
        serde_json::json!({
            "name": variant,
            "provider": "kimi",
            "configDir": config,
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        project.join("session.jsonl"),
        format!(
            r#"{{"type":"assistant","timestamp":"2040-01-01T11:00:00.000Z","requestId":"{request_id}","message":{{"id":"msg_{request_id}","model":"claude-3-5-sonnet","usage":{{"input_tokens":300,"output_tokens":70}}}}}}"#
        ),
    )
    .unwrap();
}

fn write_synthetic_opencode_fixture(xdg_data: &Path) {
    let message_dir = xdg_data.join("opencode/storage/message/project-1");
    fs::create_dir_all(&message_dir).unwrap();
    fs::write(
        message_dir.join("msg_synthetic.json"),
        r#"{"id":"msg-synthetic","sessionID":"session-synthetic","role":"assistant","modelID":"hf:deepseek-ai/DeepSeek-V3-0324","providerID":"unknown","cost":0,"tokens":{"input":10,"output":5,"reasoning":0,"cache":{"read":0,"write":0}},"time":{"created":2208988800000}}"#,
    )
    .unwrap();
}

fn write_unrelated_claude_fixture(home: &Path) {
    let project = home.join(".claude/projects/unrelated");
    fs::create_dir_all(&project).unwrap();
    let mut content = String::new();
    for index in 0..=262_144 {
        writeln!(
            content,
            r#"{{"type":"assistant","timestamp":"2040-01-01T11:01:00.000Z","requestId":"req_unrelated_{index}","message":{{"id":"msg_unrelated_{index}","model":"claude-3-5-sonnet","usage":{{"input_tokens":1,"output_tokens":1}}}}}}"#
        )
        .unwrap();
    }
    fs::write(project.join("conversation.jsonl"), content).unwrap();
}

/// `MAX_MESSAGES + 1` distinct in-range rows for one selected client, all on a
/// single key. Their label bytes (client + model + agent, plus any provider,
/// per row) also exceed the bounded fold's 8 MiB `MAX_LABEL_BYTES`.
fn write_large_in_range_claude_history(home: &Path) {
    let project = home.join(".claude/projects/large");
    fs::create_dir_all(&project).unwrap();
    let mut content = String::new();
    for index in 0..=262_144 {
        writeln!(
            content,
            r#"{{"type":"assistant","timestamp":"2040-01-01T11:02:00.000Z","requestId":"req_large_{index}","message":{{"id":"msg_large_{index}","model":"claude-3-5-sonnet","usage":{{"input_tokens":2,"output_tokens":1}}}}}}"#
        )
        .unwrap();
    }
    fs::write(project.join("conversation.jsonl"), content).unwrap();
}

/// A selected client whose lifetime history dwarfs the requested interval:
/// `MAX_MESSAGES + 1` rows a day *before* the window, one ancient row the fold
/// rejects outright, and a single row actually inside the window.
fn write_out_of_range_claude_history(home: &Path) {
    let project = home.join(".claude/projects/history");
    fs::create_dir_all(&project).unwrap();
    let mut content = String::new();
    for index in 0..=262_144 {
        writeln!(
            content,
            r#"{{"type":"assistant","timestamp":"2039-12-31T11:01:00.000Z","requestId":"req_old_{index}","message":{{"id":"msg_old_{index}","model":"claude-3-5-sonnet","usage":{{"input_tokens":1,"output_tokens":1}}}}}}"#
        )
        .unwrap();
    }
    // Epoch zero is outside the fold's accepted timestamp range, so before the
    // producer gate existed this single ancient row was enough to fail a query
    // whose result could never have contained it.
    writeln!(
        content,
        r#"{{"type":"assistant","timestamp":"1970-01-01T00:00:00.000Z","requestId":"req_ancient","message":{{"id":"msg_ancient","model":"claude-3-5-sonnet","usage":{{"input_tokens":1,"output_tokens":1}}}}}}"#
    )
    .unwrap();
    writeln!(
        content,
        r#"{{"type":"assistant","timestamp":"2040-01-01T11:00:00.000Z","requestId":"req_in_range","message":{{"id":"msg_in_range","model":"claude-3-5-sonnet","usage":{{"input_tokens":300,"output_tokens":70}}}}}}"#
    )
    .unwrap();
    fs::write(project.join("conversation.jsonl"), content).unwrap();
}

/// Both halves, so the snapshot has no outstanding diagnostic. Writing only
/// the litellm file leaves `Missing` from the openrouter half, which silently
/// made "loaded" and "changed" snapshots below indistinguishable from absent
/// ones.
fn write_pricing(path: &Path, input: f64, age_seconds: u64) {
    fs::create_dir_all(path).unwrap();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        - age_seconds;
    let mut data = std::collections::HashMap::new();
    data.insert(
        "claude-3-5-sonnet".to_owned(),
        ModelPricing {
            input_cost_per_token: Some(input),
            output_cost_per_token: Some(input),
            ..Default::default()
        },
    );
    for filename in ["pricing-litellm.json", "pricing-openrouter.json"] {
        fs::write(
            path.join(filename),
            serde_json::to_vec(&serde_json::json!({"timestamp": stamp, "data": data})).unwrap(),
        )
        .unwrap();
    }
}

#[test]
#[serial]
fn remote_context_ignores_environment_and_cwd() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let config = roots.path().join("config");
    let data = roots.path().join("data");
    let cache = roots.path().join("cache");
    let settings = ScannerSettings::default();
    let first =
        RemoteSourceContextV1::preview_fingerprint(&home, &config, &data, &cache, &settings)
            .unwrap();
    let old_cwd = env::current_dir().unwrap();
    let old_home = env::var_os("HOME");
    unsafe {
        env::set_var("HOME", roots.path().join("attacker-home"));
        env::set_current_dir(roots.path()).unwrap();
    }
    let second =
        RemoteSourceContextV1::preview_fingerprint(&home, &config, &data, &cache, &settings)
            .unwrap();
    unsafe {
        env::set_current_dir(old_cwd).unwrap();
        match old_home {
            Some(value) => env::set_var("HOME", value),
            None => env::remove_var("HOME"),
        }
    }
    assert_eq!(first, second);
}

/// Pins the approved-scope fingerprint for one fixed set of inputs, so a
/// change that silently moves every remote fingerprint (and so revokes every
/// approved token) fails here. Comparing two API spellings against each other
/// cannot catch that once one delegates to the other. The roots need not
/// exist: the fingerprint is a pure function of the paths and settings.
#[test]
fn remote_fingerprint_golden() {
    #[cfg(windows)]
    let (home, config, data, cache) = (r"C:\h", r"C:\c", r"C:\d", r"C:\cache");
    #[cfg(not(windows))]
    let (home, config, data, cache) = ("/h", "/c", "/d", "/cache");
    let fingerprint = RemoteSourceContextV1::preview_fingerprint(
        Path::new(home),
        Path::new(config),
        Path::new(data),
        Path::new(cache),
        &ScannerSettings::default(),
    )
    .unwrap();
    let actual: String = fingerprint
        .as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    // `RESOLVER_CONTRACT_VERSION` 6 -> 7 (Orca Antigravity CLI sessions,
    // syrtis #627) moved all three. macOS measured on Apple hardware; Linux
    // confirmed by CI's ubuntu-latest leg; Windows measured on CI's
    // windows-latest leg (run 49279423060, job 151618055680).
    #[cfg(target_os = "macos")]
    let expected = "58675b74fa7e222820d7c9174227c521aaef896642b38a43c085931442643e88";
    #[cfg(target_os = "linux")]
    let expected = "a31c4f411e3c9af0ee90c8d59e955d6eb8d21331af514090bc6764d5d1741b14";
    #[cfg(target_os = "windows")]
    let expected = "84411fc85eb75c6861e165df1948195d3463f718ddc59758c08ef0327b7531c6";
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let expected = actual.as_str();
    assert_eq!(
        actual, expected,
        "remote fingerprint golden moved; actual = {actual}"
    );
}

/// `None` is the existing API: same fingerprint, and a token approved through
/// `preview_fingerprint` opens the `_with_xdg_data_home` constructor.
#[test]
fn remote_xdg_data_home_none_matches_existing_api() {
    let roots = TempDir::new().unwrap();
    let (home, config, data, cache) = (
        roots.path().join("home"),
        roots.path().join("config"),
        roots.path().join("data"),
        roots.path().join("cache"),
    );
    let settings = ScannerSettings::default();
    let existing =
        RemoteSourceContextV1::preview_fingerprint(&home, &config, &data, &cache, &settings)
            .unwrap();
    let with_none = RemoteSourceContextV1::preview_fingerprint_with_xdg_data_home(
        &home, &config, &data, None, &cache, &settings,
    )
    .unwrap();
    assert_eq!(existing, with_none);
    let token = RemoteSourceScopeTokenV1::new(existing, 3);
    let context = RemoteSourceContextV1::new_with_xdg_data_home(
        &home, &config, &data, None, &cache, settings, token,
    )
    .unwrap();
    assert_eq!(context.fingerprint(), existing);
}

#[test]
fn remote_xdg_data_home_must_be_absolute_and_non_empty() {
    let roots = TempDir::new().unwrap();
    let (home, config, data, cache) = (
        roots.path().join("home"),
        roots.path().join("config"),
        roots.path().join("data"),
        roots.path().join("cache"),
    );
    for xdg in [Path::new(""), Path::new("relative-xdg")] {
        assert_eq!(
            RemoteSourceContextV1::preview_fingerprint_with_xdg_data_home(
                &home,
                &config,
                &data,
                Some(xdg),
                &cache,
                &ScannerSettings::default(),
            ),
            Err(RemoteSourceContextError::InvalidRoots)
        );
    }
}

/// An OpenCode JSON message under a separate XDG data root that sits outside
/// home, config, data and cache. That lane goes through the scanner's root
/// admission (`push`), so this is what fails if the XDG root is fingerprinted
/// but not admitted. Without the separate root the same tree is a sibling of
/// the platform data root and is not reported.
#[test]
#[serial]
fn source_fold_reports_opencode_under_a_separate_xdg_data_home() {
    let roots = TempDir::new().unwrap();
    let (home, config, data, cache) = (
        roots.path().join("home"),
        roots.path().join("config"),
        roots.path().join("data"),
        roots.path().join("source-cache"),
    );
    let xdg = roots.path().join("xdg");
    let message_dir = xdg.join("opencode/storage/message/project-1");
    fs::create_dir_all(&message_dir).unwrap();
    fs::write(
        message_dir.join("msg_xdg.json"),
        r#"{"id":"msg-xdg","sessionID":"session-xdg","role":"assistant","modelID":"claude-3-5-sonnet","providerID":"anthropic","cost":0,"tokens":{"input":40,"output":9,"reasoning":0,"cache":{"read":0,"write":0}},"time":{"created":2208988800000}}"#,
    )
    .unwrap();
    let query = query_for_clients(vec!["opencode".to_owned()]);
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("pricing"));

    let settings = ScannerSettings::default();
    let fingerprint = RemoteSourceContextV1::preview_fingerprint_with_xdg_data_home(
        &home,
        &config,
        &data,
        Some(&xdg),
        &cache,
        &settings,
    )
    .unwrap();
    let separate = RemoteSourceContextV1::new_with_xdg_data_home(
        &home,
        &config,
        &data,
        Some(&xdg),
        &cache,
        settings,
        RemoteSourceScopeTokenV1::new(fingerprint, 1),
    )
    .unwrap();
    let bundle = aggregate_remote_usage_from_source_v1(&separate, &query, &pricing).unwrap();
    assert_eq!(bundle.graph.len(), 1);
    assert_eq!(bundle.graph[0].client, "opencode");
    assert_eq!(bundle.graph[0].input_tokens, 40);

    let (without, _) = context(&home, &config, &data, &cache, ScannerSettings::default());
    let bundle = aggregate_remote_usage_from_source_v1(&without, &query, &pricing).unwrap();
    assert!(bundle.graph.is_empty());
}

#[test]
#[serial]
fn remote_scope_token_rejects_every_effective_input_change() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let config = roots.path().join("config");
    let data = roots.path().join("data");
    let cache = roots.path().join("cache");
    let (context, token) = context(&home, &config, &data, &cache, ScannerSettings::default());
    assert_eq!(context.source_scope_generation(), 7);
    for (new_home, new_config, new_data, new_cache, settings) in [
        (
            roots.path().join("home-2"),
            config.clone(),
            data.clone(),
            cache.clone(),
            ScannerSettings::default(),
        ),
        (
            home.clone(),
            roots.path().join("config-2"),
            data.clone(),
            cache.clone(),
            ScannerSettings::default(),
        ),
        (
            home.clone(),
            config.clone(),
            roots.path().join("data-2"),
            cache.clone(),
            ScannerSettings::default(),
        ),
        (
            home.clone(),
            config.clone(),
            data.clone(),
            roots.path().join("cache-2"),
            ScannerSettings::default(),
        ),
    ] {
        assert!(matches!(
            RemoteSourceContextV1::new(new_home, new_config, new_data, new_cache, settings, token),
            Err(RemoteSourceContextError::ScopeNotApproved)
        ));
    }
    // Both `ScannerSettings` fields, so the claim in the name holds for the
    // whole struct rather than for the one field that was varied.
    for settings in [
        ScannerSettings {
            opencode_db_paths: vec![roots.path().join("opencode.db")],
            ..Default::default()
        },
        ScannerSettings {
            extra_scan_paths: std::collections::BTreeMap::from([(
                "codex".to_owned(),
                vec![roots.path().join("extra")],
            )]),
            ..Default::default()
        },
    ] {
        assert!(matches!(
            RemoteSourceContextV1::new(&home, &config, &data, &cache, settings, token),
            Err(RemoteSourceContextError::ScopeNotApproved)
        ));
    }
}

#[test]
#[serial]
fn remote_context_rejects_relative_roots_and_settings() {
    // Absolute roots, so that the scanner-settings rejection below is the one
    // being observed. A literal `/home` is *not* absolute on Windows — it has
    // no drive prefix — so the roots must come from a real temp directory.
    let roots = TempDir::new().unwrap();
    let (home, config, data, cache) = (
        roots.path().join("home"),
        roots.path().join("config"),
        roots.path().join("data"),
        roots.path().join("cache"),
    );

    let relative_settings = ScannerSettings {
        opencode_db_paths: vec![PathBuf::from("relative.db")],
        ..Default::default()
    };
    assert_eq!(
        RemoteSourceContextV1::preview_fingerprint(
            &home,
            &config,
            &data,
            &cache,
            &relative_settings,
        ),
        Err(RemoteSourceContextError::InvalidScannerSettings)
    );

    let (home, config, data, cache) = (
        home.as_path(),
        config.as_path(),
        data.as_path(),
        cache.as_path(),
    );
    for (home, config, data, cache) in [
        (Path::new("relative-home"), config, data, cache),
        (home, Path::new("relative-config"), data, cache),
        (home, config, Path::new("relative-data"), cache),
        (home, config, data, Path::new("relative-cache")),
    ] {
        assert_eq!(
            RemoteSourceContextV1::preview_fingerprint(
                home,
                config,
                data,
                cache,
                &ScannerSettings::default(),
            ),
            Err(RemoteSourceContextError::InvalidRoots)
        );
    }
}

#[test]
#[serial]
fn pricing_snapshot_is_injected_deterministic_and_fail_soft() {
    let roots = TempDir::new().unwrap();
    let missing = RemotePricingSnapshot::from_cache_root(roots.path().join("missing"));
    assert_eq!(missing.diagnostic(), Some(RemotePricingDiagnostic::Missing));
    let first = missing.content_digest();

    let loaded_root = roots.path().join("loaded");
    write_pricing(&loaded_root, 0.000001, 0);
    let loaded = RemotePricingSnapshot::from_cache_root(&loaded_root);
    assert_eq!(loaded.diagnostic(), None);
    assert_ne!(first, loaded.content_digest());
    write_pricing(&loaded_root, 0.000002, 0);
    let changed = RemotePricingSnapshot::from_cache_root(&loaded_root);
    assert_eq!(changed.diagnostic(), None);
    assert_ne!(loaded.content_digest(), changed.content_digest());

    // The degraded shapes the name has always claimed to cover.
    let stale_root = roots.path().join("stale");
    write_pricing(&stale_root, 0.000001, 60 * 60 * 24 * 30);
    assert_eq!(
        RemotePricingSnapshot::from_cache_root(&stale_root).diagnostic(),
        Some(RemotePricingDiagnostic::Stale)
    );

    let corrupt_root = roots.path().join("corrupt");
    fs::create_dir_all(&corrupt_root).unwrap();
    fs::write(corrupt_root.join("pricing-litellm.json"), b"not json").unwrap();
    fs::write(corrupt_root.join("pricing-openrouter.json"), b"not json").unwrap();
    assert_eq!(
        RemotePricingSnapshot::from_cache_root(&corrupt_root).diagnostic(),
        Some(RemotePricingDiagnostic::Corrupt)
    );
}

/// Fail-soft, observed on the bundle rather than on a diagnostic: a usable
/// snapshot prices the fold, and taking it away leaves the cost at zero while
/// every other number stays exactly where it was.
#[test]
#[serial]
fn pricing_snapshot_absence_zeroes_cost_and_changes_nothing_else() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    write_cc_mirror_fixture(&home);
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );
    let query = query_for_clients(vec!["cc-mirror/kimi-code".to_owned()]);

    let priced_root = roots.path().join("priced");
    write_pricing(&priced_root, 0.000_01, 0);
    let priced = aggregate_remote_usage_from_source_v1(
        &context,
        &query,
        &RemotePricingSnapshot::from_cache_root(&priced_root),
    )
    .unwrap();
    assert_eq!(priced.graph.len(), 1);
    assert!(
        priced.graph[0].cost_nano_usd > 0,
        "the snapshot must actually reach the fold"
    );

    let unpriced = aggregate_remote_usage_from_source_v1(
        &context,
        &query,
        &RemotePricingSnapshot::from_cache_root(roots.path().join("absent")),
    )
    .unwrap();
    assert_eq!(unpriced.graph.len(), 1);
    assert_eq!(unpriced.graph[0].cost_nano_usd, 0);
    assert_eq!(
        (
            unpriced.graph[0].input_tokens,
            unpriced.graph[0].output_tokens,
            unpriced.graph[0].total_tokens,
            unpriced.graph[0].message_count
        ),
        (
            priced.graph[0].input_tokens,
            priced.graph[0].output_tokens,
            priced.graph[0].total_tokens,
            priced.graph[0].message_count
        )
    );
}

/// One pricing file whose `timestamp` is `offset_seconds` from now (negative
/// is the past). `input: None` writes a parseable table with no models, so
/// that half loads without diagnostic yet cannot price anything on its own.
fn write_pricing_file(root: &Path, filename: &str, input: Option<f64>, offset_seconds: i64) {
    fs::create_dir_all(root).unwrap();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let mut data = std::collections::HashMap::new();
    if let Some(input) = input {
        data.insert(
            "claude-3-5-sonnet".to_owned(),
            ModelPricing {
                input_cost_per_token: Some(input),
                output_cost_per_token: Some(input),
                ..Default::default()
            },
        );
    }
    fs::write(
        root.join(filename),
        serde_json::to_vec(&serde_json::json!({"timestamp": now + offset_seconds, "data": data}))
            .unwrap(),
    )
    .unwrap();
}

/// Folds the cc-mirror fixture under the snapshot read from `pricing_root`,
/// returning its diagnostic and the single graph row's cost.
fn fold_cost(roots: &Path, pricing_root: &Path) -> (Option<RemotePricingDiagnostic>, u64) {
    let home = roots.join("home");
    if !home.exists() {
        write_cc_mirror_fixture(&home);
    }
    let (context, _) = context(
        &home,
        &roots.join("config"),
        &roots.join("data"),
        &roots.join("source-cache"),
        ScannerSettings::default(),
    );
    let query = query_for_clients(vec!["cc-mirror/kimi-code".to_owned()]);
    let snapshot = RemotePricingSnapshot::from_cache_root(pricing_root);
    let bundle = aggregate_remote_usage_from_source_v1(&context, &query, &snapshot).unwrap();
    assert_eq!(bundle.graph.len(), 1);
    (snapshot.diagnostic(), bundle.graph[0].cost_nano_usd)
}

const THIRTY_DAYS: i64 = 60 * 60 * 24 * 30;

/// A half that prices nothing is reported in preference to a stale half,
/// whichever file it is, and the stale half still prices.
#[test]
#[serial]
fn an_unpriced_half_outranks_a_stale_half() {
    let roots = TempDir::new().unwrap();
    for (stale_file, other_file) in [
        ("pricing-litellm.json", "pricing-openrouter.json"),
        ("pricing-openrouter.json", "pricing-litellm.json"),
    ] {
        let missing_root = roots.path().join(format!("missing-beside-{stale_file}"));
        write_pricing_file(&missing_root, stale_file, Some(0.000_01), -THIRTY_DAYS);
        let (diagnostic, cost) = fold_cost(roots.path(), &missing_root);
        assert_eq!(
            diagnostic,
            Some(RemotePricingDiagnostic::Missing),
            "{stale_file}"
        );
        assert!(cost > 0, "the stale {stale_file} must still price");

        let corrupt_root = roots.path().join(format!("corrupt-beside-{stale_file}"));
        write_pricing_file(&corrupt_root, stale_file, Some(0.000_01), -THIRTY_DAYS);
        fs::write(corrupt_root.join(other_file), b"not json").unwrap();
        let (diagnostic, cost) = fold_cost(roots.path(), &corrupt_root);
        assert_eq!(
            diagnostic,
            Some(RemotePricingDiagnostic::Corrupt),
            "{stale_file}"
        );
        assert!(cost > 0, "the stale {stale_file} must still price");
    }
}

/// DR-1d: a table older than an hour still prices the fold, and still says
/// it is old. Before, the agent's copy aged past 3600 s every hour and every
/// shared report carried cost 0 until the next copy.
#[test]
#[serial]
fn stale_pricing_table_still_prices_the_fold() {
    let roots = TempDir::new().unwrap();

    let fresh_root = roots.path().join("fresh");
    write_pricing(&fresh_root, 0.000_01, 0);
    let (fresh_diagnostic, fresh_cost) = fold_cost(roots.path(), &fresh_root);
    assert_eq!(fresh_diagnostic, None);
    assert!(fresh_cost > 0, "the fresh table must price the fold");

    let stale_root = roots.path().join("stale");
    write_pricing(&stale_root, 0.000_01, THIRTY_DAYS as u64);
    assert_eq!(
        fold_cost(roots.path(), &stale_root),
        (Some(RemotePricingDiagnostic::Stale), fresh_cost),
        "a 30-day-old table prices exactly like the same table stamped now"
    );

    // One half stale, the other fresh: both load, and the stale half is the
    // only one that knows the model, so a positive cost proves it was used.
    for (stale_file, fresh_file) in [
        ("pricing-litellm.json", "pricing-openrouter.json"),
        ("pricing-openrouter.json", "pricing-litellm.json"),
    ] {
        let mixed_root = roots.path().join(format!("mixed-{stale_file}"));
        write_pricing_file(&mixed_root, stale_file, Some(0.000_01), -THIRTY_DAYS);
        write_pricing_file(&mixed_root, fresh_file, None, 0);
        let (diagnostic, cost) = fold_cost(roots.path(), &mixed_root);
        assert_eq!(
            diagnostic,
            Some(RemotePricingDiagnostic::Stale),
            "{stale_file}"
        );
        assert!(
            cost > 0,
            "stale {stale_file} beside a fresh half must price"
        );
    }
}

/// DR-1d keeps these unpriced: no table, a table that does not parse, and a
/// table claiming to come from the future.
#[test]
#[serial]
fn missing_corrupt_and_future_pricing_stay_unpriced() {
    let roots = TempDir::new().unwrap();

    assert_eq!(
        fold_cost(roots.path(), &roots.path().join("missing")),
        (Some(RemotePricingDiagnostic::Missing), 0)
    );

    let corrupt_root = roots.path().join("corrupt");
    fs::create_dir_all(&corrupt_root).unwrap();
    fs::write(corrupt_root.join("pricing-litellm.json"), b"not json").unwrap();
    fs::write(corrupt_root.join("pricing-openrouter.json"), b"not json").unwrap();
    assert_eq!(
        fold_cost(roots.path(), &corrupt_root),
        (Some(RemotePricingDiagnostic::Corrupt), 0)
    );

    let future_root = roots.path().join("future");
    for filename in ["pricing-litellm.json", "pricing-openrouter.json"] {
        write_pricing_file(&future_root, filename, Some(0.000_01), 3600);
    }
    assert_eq!(
        fold_cost(roots.path(), &future_root),
        (Some(RemotePricingDiagnostic::Corrupt), 0),
        "a future timestamp is corrupt and prices nothing"
    );
}

#[test]
#[serial]
fn source_fold_uses_production_fixture_and_matches_pure_fold() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let config = roots.path().join("config");
    let data = roots.path().join("data");
    let cache = roots.path().join("source-cache");
    write_codex_fixture(&home);
    let (context, _) = context(&home, &config, &data, &cache, ScannerSettings::default());
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("pricing"));
    let streamed = aggregate_remote_usage_from_source_v1(&context, &query(), &pricing).unwrap();
    assert!(!streamed.graph.is_empty());
    assert!(streamed.graph.iter().all(|row| row.client == "codex"));
    // Pinning the fixture filename would miss every other path fragment; the
    // temp root covers the home, config, data, and cache roots at once.
    let encoded = serde_json::to_string(&streamed).unwrap();
    assert!(!encoded.contains(&*roots.path().to_string_lossy()));
    assert!(!encoded.contains("remote.jsonl"));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rows = runtime
        .block_on(tokscale_core::parse_local_unified_messages_with_pricing(
            tokscale_core::LocalParseOptions {
                home_dir: Some(home.to_string_lossy().into_owned()),
                use_env_roots: false,
                clients: Some(vec!["codex".to_owned()]),
                ..Default::default()
            },
            None,
        ))
        .unwrap();
    let pure = aggregate_remote_usage_v1(&rows, &query()).unwrap();
    assert_eq!(
        serde_json::to_vec(&streamed).unwrap(),
        serde_json::to_vec(&pure).unwrap()
    );

    let mut all_query = query();
    all_query.clients.clear();
    let all_clients =
        aggregate_remote_usage_from_source_v1(&context, &all_query, &pricing).unwrap();
    assert_eq!(
        serde_json::to_vec(&streamed).unwrap(),
        serde_json::to_vec(&all_clients).unwrap()
    );
}

#[test]
#[serial]
fn source_fold_expands_dynamic_cc_mirror_client_for_scanner() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let config = roots.path().join("config");
    let data = roots.path().join("data");
    let cache = roots.path().join("source-cache");
    write_cc_mirror_fixture(&home);
    let (context, _) = context(&home, &config, &data, &cache, ScannerSettings::default());
    let query = query_for_clients(vec!["cc-mirror/kimi-code".to_owned()]);
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("pricing"));
    let streamed = aggregate_remote_usage_from_source_v1(&context, &query, &pricing).unwrap();
    assert_eq!(streamed.graph.len(), 1);
    assert_eq!(streamed.graph[0].client, "cc-mirror/kimi-code");
    assert_eq!(streamed.graph[0].input_tokens, 300);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rows = runtime
        .block_on(tokscale_core::parse_local_unified_messages_with_pricing(
            LocalParseOptions {
                home_dir: Some(home.to_string_lossy().into_owned()),
                use_env_roots: false,
                clients: Some(vec!["claude".to_owned()]),
                ..Default::default()
            },
            None,
        ))
        .unwrap();
    let pure_rows: Vec<_> = rows
        .into_iter()
        .filter(|message| message.client == "cc-mirror/kimi-code")
        .collect();
    assert_eq!(pure_rows.len(), 1);
    let pure = aggregate_remote_usage_v1(&pure_rows, &query).unwrap();
    assert_eq!(pure.graph.len(), 1);
    assert_eq!(pure.graph[0].input_tokens, 300);
    assert_eq!(
        serde_json::to_vec(&streamed).unwrap(),
        serde_json::to_vec(&pure).unwrap()
    );
}

#[test]
#[serial]
fn source_fold_synthetic_selector_matches_pure_fold() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let config = roots.path().join("config");
    let data = roots.path().join("data");
    let cache = roots.path().join("source-cache");
    write_synthetic_opencode_fixture(&data);
    let (context, _) = context(&home, &config, &data, &cache, ScannerSettings::default());
    let query = query_for_clients(vec!["synthetic".to_owned()]);
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("pricing"));
    let streamed = aggregate_remote_usage_from_source_v1(&context, &query, &pricing).unwrap();
    assert_eq!(streamed.graph.len(), 1);
    assert_eq!(streamed.graph[0].client, "opencode");
    assert_eq!(streamed.graph[0].input_tokens, 10);

    let pure_roots = TempDir::new().unwrap();
    let pure_home = pure_roots.path().join("home");
    write_synthetic_opencode_fixture(&pure_home.join(".local/share"));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rows = runtime
        .block_on(tokscale_core::parse_local_unified_messages_with_pricing(
            LocalParseOptions {
                home_dir: Some(pure_home.to_string_lossy().into_owned()),
                use_env_roots: false,
                clients: Some(vec!["synthetic".to_owned()]),
                ..Default::default()
            },
            None,
        ))
        .unwrap();
    assert_eq!(rows.len(), 1);
    let pure = aggregate_remote_usage_v1(&rows, &query).unwrap();
    assert_eq!(pure.graph.len(), 1);
    assert_eq!(streamed.graph[0].client, pure.graph[0].client);
    assert_eq!(streamed.graph[0].input_tokens, pure.graph[0].input_tokens);
    assert_eq!(streamed.graph[0].output_tokens, pure.graph[0].output_tokens);
    assert_eq!(streamed.graph[0].message_count, pure.graph[0].message_count);
}

#[test]
#[serial]
fn source_fold_filters_unrelated_expanded_lane_before_remote_validation() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let config = roots.path().join("config");
    let data = roots.path().join("data");
    let cache = roots.path().join("source-cache");
    write_cc_mirror_fixture(&home);
    write_unrelated_claude_fixture(&home);
    let (context, _) = context(&home, &config, &data, &cache, ScannerSettings::default());
    let query = query_for_clients(vec!["cc-mirror/kimi-code".to_owned()]);
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("pricing"));

    let streamed = aggregate_remote_usage_from_source_v1(&context, &query, &pricing)
        .expect("an unrelated Claude sibling must not reach the remote fold");
    assert_eq!(streamed.graph.len(), 1);
    assert_eq!(streamed.graph[0].client, "cc-mirror/kimi-code");
    assert_eq!(streamed.graph[0].input_tokens, 300);

    let pure_roots = TempDir::new().unwrap();
    let pure_home = pure_roots.path().join("home");
    write_cc_mirror_fixture(&pure_home);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rows = runtime
        .block_on(tokscale_core::parse_local_unified_messages_with_pricing(
            LocalParseOptions {
                home_dir: Some(pure_home.to_string_lossy().into_owned()),
                use_env_roots: false,
                clients: Some(vec!["claude".to_owned()]),
                ..Default::default()
            },
            None,
        ))
        .unwrap();
    let pure_rows: Vec<_> = rows
        .into_iter()
        .filter(|message| message.client == "cc-mirror/kimi-code")
        .collect();
    let pure = aggregate_remote_usage_v1(&pure_rows, &query).unwrap();
    assert_eq!(
        serde_json::to_vec(&streamed).unwrap(),
        serde_json::to_vec(&pure).unwrap()
    );
}

#[test]
#[serial]
fn source_fold_excludes_out_of_range_history_before_remote_validation() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    write_out_of_range_claude_history(&home);
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );
    let query = query_for_clients(vec!["claude".to_owned()]);
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("pricing"));

    let streamed = aggregate_remote_usage_from_source_v1(&context, &query, &pricing)
        .expect("history outside the query range must not reach the remote fold");
    assert_eq!(streamed.graph.len(), 1);
    assert_eq!(streamed.graph[0].client, "claude");
    assert_eq!(streamed.graph[0].input_tokens, 300);
    assert_eq!(streamed.graph[0].output_tokens, 70);
    assert_eq!(streamed.graph[0].message_count, 1);
}

/// The owner's own in-range history is not capped by count or label bytes in
/// the streaming lane: `MAX_MESSAGES + 1` rows on one key fold to one row per
/// page with exact totals.
#[test]
#[serial]
fn source_fold_accepts_in_range_history_beyond_the_bounded_input_caps() {
    const ROWS: u64 = 262_145;
    const MAX_LABEL_BYTES: u64 = 8 * 1024 * 1024;
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    write_large_in_range_claude_history(&home);
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );
    let query = query_for_clients(vec!["claude".to_owned()]);
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("pricing"));

    let result = aggregate_remote_usage_from_source_v1(&context, &query, &pricing);
    assert!(
        result.is_ok(),
        "the owner's own history must not exceed a streaming input cap: {result:?}"
    );
    let streamed = result.unwrap();
    assert_eq!(streamed.graph.len(), 1);
    assert_eq!(streamed.models.len(), 1);
    assert_eq!(streamed.hourly.len(), 1);
    assert_eq!(streamed.agents.len(), 1);
    let row = &streamed.graph[0];
    assert_eq!(row.client, "claude");
    assert_eq!(row.input_tokens, 2 * ROWS);
    assert_eq!(row.output_tokens, ROWS);
    assert_eq!(row.message_count, ROWS);
    assert_eq!(streamed.models[0].message_count, ROWS);
    assert_eq!(streamed.hourly[0].input_tokens, 2 * ROWS);
    let agent = &streamed.agents[0];
    assert_eq!(agent.message_count, ROWS);
    // Label bytes the bounded fold would have charged, from the emitted key.
    let per_row = agent.client.len()
        + agent.model.as_ref().map_or(0, String::len)
        + agent.provider.as_ref().map_or(0, String::len)
        + agent.agent.len();
    assert!(
        per_row as u64 * ROWS > MAX_LABEL_BYTES,
        "fixture must also exceed the bounded label cap ({per_row} bytes per row)"
    );
}

/// The other half of the same defect, isolated: without the message flood the
/// cap is never reached, and a single ancient row that the fold cannot accept
/// is enough on its own to fail a query whose result could never contain it.
#[test]
#[serial]
fn source_fold_ignores_ancient_invalid_rows_outside_the_query_range() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let project = home.join(".claude/projects/ancient");
    fs::create_dir_all(&project).unwrap();
    fs::write(
        project.join("conversation.jsonl"),
        concat!(
            r#"{"type":"assistant","timestamp":"1970-01-01T00:00:00.000Z","requestId":"req_ancient","message":{"id":"msg_ancient","model":"claude-3-5-sonnet","usage":{"input_tokens":1,"output_tokens":1}}}"#,
            "\n",
            r#"{"type":"assistant","timestamp":"2040-01-01T11:00:00.000Z","requestId":"req_in_range","message":{"id":"msg_in_range","model":"claude-3-5-sonnet","usage":{"input_tokens":300,"output_tokens":70}}}"#,
            "\n",
        ),
    )
    .unwrap();
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );

    let streamed = aggregate_remote_usage_from_source_v1(
        &context,
        &query_for_clients(vec!["claude".to_owned()]),
        &RemotePricingSnapshot::from_cache_root(roots.path().join("pricing")),
    )
    .expect("an ancient row outside the query range must not fail the query");
    assert_eq!(streamed.graph.len(), 1);
    assert_eq!(streamed.graph[0].input_tokens, 300);
    assert_eq!(streamed.graph[0].message_count, 1);
}

#[test]
#[serial]
fn source_fold_still_rejects_invalid_rows_inside_the_query_range() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let project = home.join(".claude/projects/invalid");
    fs::create_dir_all(&project).unwrap();
    // In range, and its model id exceeds the fold's 255-byte label bound. The
    // producer gate must not swallow this: only messages that could never be
    // emitted may be dropped ahead of validation.
    let oversized_model = "m".repeat(300);
    fs::write(
        project.join("conversation.jsonl"),
        format!(
            r#"{{"type":"assistant","timestamp":"2040-01-01T11:00:00.000Z","requestId":"req_invalid","message":{{"id":"msg_invalid","model":"{oversized_model}","usage":{{"input_tokens":1,"output_tokens":1}}}}}}"#
        ),
    )
    .unwrap();
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );

    assert_eq!(
        aggregate_remote_usage_from_source_v1(
            &context,
            &query_for_clients(vec!["claude".to_owned()]),
            &RemotePricingSnapshot::from_cache_root(roots.path().join("pricing")),
        ),
        Err(RemoteSourceUsageError::InvalidText)
    );
}

/// A legacy Antigravity IDE-cache row whose reasoning exceeds its output used
/// to come out with a negative output count, which fails the whole report
/// with `InvalidNumerator`.
#[test]
#[serial]
fn source_fold_accepts_an_antigravity_row_with_reasoning_above_output() {
    let roots = TempDir::new().unwrap();
    let config = roots.path().join("config");
    let sessions = config.join("tokscale/antigravity-cache/sessions");
    fs::create_dir_all(&sessions).unwrap();
    // 2040-01-01T11:00:00Z, inside the query window.
    fs::write(
        sessions.join("legacy.jsonl"),
        r#"{"type":"usage","sessionId":"s","modelId":"claude-sonnet-4.6","timestamp":2209028400000,"input":12,"output":1,"reasoning":5,"responseId":"resp-1"}"#,
    )
    .unwrap();
    let (context, _) = context(
        &roots.path().join("home"),
        &config,
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );

    let bundle = aggregate_remote_usage_from_source_v1(
        &context,
        &query_for_clients(vec!["antigravity".to_owned()]),
        &RemotePricingSnapshot::from_cache_root(roots.path().join("pricing")),
    )
    .expect("a clamped output must not fail the report");
    assert_eq!(bundle.graph.len(), 1);
    assert_eq!(bundle.graph[0].input_tokens, 12);
    assert_eq!(bundle.graph[0].output_tokens, 0);
    assert_eq!(bundle.graph[0].reasoning_tokens, 5);
}

/// A Copilot CLI session-state usage record with a negative `duration` used
/// to carry it into the message, which fails the whole report with
/// `InvalidNumerator`.
#[test]
#[serial]
fn source_fold_accepts_a_copilot_usage_record_with_negative_duration() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let session = home.join(".copilot/session-state/sess-1");
    fs::create_dir_all(&session).unwrap();
    fs::write(
        session.join("events.jsonl"),
        r#"{"type":"session.usage_record","data":{"usage":{"model":"gpt-6.1-sol","inputTokens":300,"outputTokens":70,"duration":-1}},"id":"ev-1","timestamp":"2040-01-01T11:00:00.000Z"}"#,
    )
    .unwrap();
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );

    let bundle = aggregate_remote_usage_from_source_v1(
        &context,
        &query_for_clients(vec!["copilot".to_owned()]),
        &RemotePricingSnapshot::from_cache_root(roots.path().join("pricing")),
    )
    .expect("a dropped duration must not fail the report");
    assert_eq!(bundle.graph.len(), 1);
    assert_eq!(bundle.graph[0].input_tokens, 300);
    assert_eq!(bundle.graph[0].output_tokens, 70);
}

/// A scan root named by *file content* rather than by the caller must not be
/// reachable from an injected context. Both known vectors put an absolute path
/// in a file under home: a cc-mirror variant's `configDir` and a Crush
/// registry entry's `data_dir`. Neither is visible to the caller, and neither
/// can be fingerprinted, because it does not exist until the scan reads it.
#[test]
#[serial]
fn source_scan_ignores_roots_named_by_file_contents() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    let outside = roots.path().join("outside-every-approved-root");

    // Same shape twice: one variant inside the approved home, one escaping.
    write_cc_mirror_fixture_at(
        &home,
        "inside",
        &home.join(".cc-mirror/inside/config"),
        "req_inside",
    );
    write_cc_mirror_fixture_at(&home, "escaped", &outside.join("config"), "req_escaped");
    // Spelled to look contained: component-wise this starts with the approved
    // home, but the filesystem resolves it to a sibling of it.
    write_cc_mirror_fixture_at(
        &home,
        "traversed",
        &home.join("../outside-every-approved-root/traversed"),
        "req_traversed",
    );

    // A Crush registry whose data_dir is likewise absolute and outside.
    let crush_dir = home.join(".local/share/crush");
    fs::create_dir_all(&crush_dir).unwrap();
    fs::write(
        crush_dir.join("projects.json"),
        serde_json::json!({
            "escaped": { "path": "/", "data_dir": outside.join("crush") }
        })
        .to_string(),
    )
    .unwrap();

    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );
    let bundle = aggregate_remote_usage_from_source_v1(
        &context,
        // The query contract requires a strictly increasing client list.
        &query_for_clients(vec![
            "cc-mirror/escaped".to_owned(),
            "cc-mirror/inside".to_owned(),
            "cc-mirror/traversed".to_owned(),
        ]),
        &RemotePricingSnapshot::from_cache_root(roots.path().join("pricing")),
    )
    .unwrap();

    // The approved variant proves the guard is not simply blocking everything;
    // the escaped one proves it holds.
    let clients: BTreeSet<&str> = bundle.graph.iter().map(|row| row.client.as_str()).collect();
    assert_eq!(clients, BTreeSet::from(["cc-mirror/inside"]));
    assert!(!serde_json::to_string(&bundle)
        .unwrap()
        .contains("outside-every-approved-root"));
}

#[test]
#[serial]
fn source_errors_are_stable_and_payload_free() {
    let roots = TempDir::new().unwrap();
    let (context, _) = context(
        &roots.path().join("home"),
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("cache"),
        ScannerSettings::default(),
    );
    let mut invalid = query();
    invalid.timezone = "not-a-zone-private-path".to_owned();
    let error = aggregate_remote_usage_from_source_v1(
        &context,
        &invalid,
        &RemotePricingSnapshot::from_cache_root(roots.path().join("pricing")),
    )
    .unwrap_err();
    assert_eq!(error, RemoteSourceUsageError::InvalidTimeZone);

    // Every variant, against the real root this context was built from. The
    // enum is field-less today, so this holds by construction — which is
    // exactly why it is worth pinning: adding a `String` payload to any
    // variant, the one change that would leak, breaks this test.
    let root = roots.path().to_string_lossy().into_owned();
    for error in [
        RemoteSourceUsageError::SourceUnavailable,
        RemoteSourceUsageError::InvalidQuery,
        RemoteSourceUsageError::IncompatibleTzdb,
        RemoteSourceUsageError::InvalidTimeZone,
        RemoteSourceUsageError::InvalidTimestamp,
        RemoteSourceUsageError::InvalidText,
        RemoteSourceUsageError::InvalidNumerator,
        RemoteSourceUsageError::LimitExceeded,
    ] {
        for rendered in [error.to_string(), format!("{error:?}")] {
            assert!(!rendered.contains("private-path"), "{rendered}");
            assert!(!rendered.contains(&root), "{rendered}");
            assert!(!rendered.contains(std::path::MAIN_SEPARATOR), "{rendered}");
        }
    }
}

#[test]
#[serial]
fn public_bundle_schema_remains_allowlisted() {
    // Built from a real message rather than an empty slice: with empty arrays
    // the four record types serialize to nothing, so adding a field to any of
    // them — the change this guard exists to catch — left it green.
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    write_cc_mirror_fixture(&home);
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );
    let bundle = aggregate_remote_usage_from_source_v1(
        &context,
        &query_for_clients(vec!["cc-mirror/kimi-code".to_owned()]),
        &RemotePricingSnapshot::from_cache_root(roots.path().join("pricing")),
    )
    .unwrap();
    let encoded = serde_json::to_value(&bundle).unwrap();

    let keys = |value: &serde_json::Value| -> BTreeSet<String> {
        value
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(
        keys(&encoded),
        BTreeSet::from(
            [
                "tzdbRevision",
                "graph",
                "models",
                "hourly",
                "agents",
                "saturated"
            ]
            .map(str::to_owned)
        )
    );

    let common = [
        "client",
        "model",
        "provider",
        "inputTokens",
        "outputTokens",
        "cacheReadTokens",
        "cacheWriteTokens",
        "reasoningTokens",
        "totalTokens",
        "messageCount",
        "turnCount",
        "costNanoUsd",
    ];
    let expected_records = [
        (
            "graph",
            BTreeSet::from_iter(common.iter().copied().chain(["date"]).map(str::to_owned)),
        ),
        (
            "models",
            BTreeSet::from_iter(
                common
                    .iter()
                    .copied()
                    .chain(["durationMillis", "timedTokens", "sampleCount"])
                    .map(str::to_owned),
            ),
        ),
        (
            "hourly",
            BTreeSet::from_iter(
                common
                    .iter()
                    .copied()
                    .chain(["bucketStartUnixMs", "utcOffsetSeconds"])
                    .map(str::to_owned),
            ),
        ),
        (
            "agents",
            BTreeSet::from_iter(common.iter().copied().chain(["agent"]).map(str::to_owned)),
        ),
    ];
    for (page, expected) in expected_records {
        let records = encoded[page].as_array().unwrap();
        assert!(!records.is_empty(), "{page} must carry a record to check");
        for record in records {
            assert_eq!(keys(record), expected, "{page}");
        }
    }
}

#[cfg(unix)]
#[test]
#[serial]
fn an_unreadable_source_does_not_stop_the_report_or_shorten_it() {
    use std::os::unix::fs::PermissionsExt;

    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    write_codex_fixture(&home);
    let path = home.join(".codex/sessions/remote.jsonl");
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &roots.path().join("source-cache"),
        ScannerSettings::default(),
    );
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("missing"));
    let report = || aggregate_remote_usage_from_source_v1(&context, &query(), &pricing);
    let before = report().unwrap();
    let set_mode = |mode| {
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
    };
    set_mode(0o0);
    let during = report();
    set_mode(0o644);
    assert_eq!(format!("{:?}", during.unwrap()), format!("{before:?}"));
}

/// The owner of a source context can clear its cache folder (an agent that is
/// uninstalled inside an app). The app's save at exit must not write usage
/// there again.
#[test]
#[serial]
fn held_sources_are_not_saved_in_the_cache_folder_of_a_source_context() {
    let roots = TempDir::new().unwrap();
    let home = roots.path().join("home");
    write_codex_fixture(&home);
    let cache = roots.path().join("source-cache");
    let (context, _) = context(
        &home,
        &roots.path().join("config"),
        &roots.path().join("data"),
        &cache,
        ScannerSettings::default(),
    );
    let pricing = RemotePricingSnapshot::from_cache_root(roots.path().join("missing"));
    tokscale_core::hold_unchanged_sources(true);
    for _ in 0..2 {
        aggregate_remote_usage_from_source_v1(&context, &query(), &pricing).unwrap();
    }
    let before = fs::read_dir(&cache).unwrap().count();
    assert!(before > 0, "control: the scan used this folder");
    tokscale_core::save_held_sources();
    let after = fs::read_dir(&cache).unwrap().count();
    tokscale_core::hold_unchanged_sources(false);
    assert_eq!(after, before);
}
