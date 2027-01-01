//! Usage per project folder on this computer.
//!
//! Clients record the folder a session ran in. That is a worktree, a folder
//! inside a repository or a temporary folder as often as the project itself: on
//! one computer 598 recorded folders are 252 projects. [`Folders`] says which
//! project a recorded folder belongs to, after the messages are added up, so a
//! scan costs the same as for any other report and a folder is looked at once.
//!
//! Worktrees are deleted after use, and then nothing on disk tells whose they
//! were. What was found while a folder existed is kept in
//! `project-folders.json` in the configuration folder: recorded folder and
//! project folder, nothing else. It is not part of any remote report.

use crate::sessions::normalize_workspace_key;
use crate::{
    get_home_dir_string, load_pricing_for_local_parse_with_context, normalize_model_for_grouping,
    report_message_client_passes, scan_messages_streaming_with_context_and_policy,
    scan_messages_streaming_with_policy, split_report_client_filter, ClientId, ReportOptions,
    ResolvedLocalSourceContext, StreamingScanPolicy, UnifiedMessage,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ProjectKind {
    Project,
    /// Folders the system clears by itself.
    Temporary,
    /// The client records no folder, or this message had none.
    None,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ProjectTokens {
    pub input: i64,
    pub output: i64,
    pub cache_read: i64,
    pub cache_write: i64,
    pub reasoning: i64,
    pub cost: f64,
    pub messages: i32,
}

impl ProjectTokens {
    // The same arithmetic as the other reports: saturating, because a damaged
    // source can carry `i64::MAX`.
    fn add(&mut self, other: &Self) {
        self.input = self.input.saturating_add(other.input);
        self.output = self.output.saturating_add(other.output);
        self.cache_read = self.cache_read.saturating_add(other.cache_read);
        self.cache_write = self.cache_write.saturating_add(other.cache_write);
        self.reasoning = self.reasoning.saturating_add(other.reasoning);
        self.cost += other.cost;
        self.messages = self.messages.saturating_add(other.messages);
    }

    pub fn total(&self) -> i64 {
        self.input
            .saturating_add(self.output)
            .saturating_add(self.cache_read)
            .saturating_add(self.cache_write)
            .saturating_add(self.reasoning)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ProjectModelUsage {
    pub model: String,
    /// The provider with the most tokens of this model here.
    pub provider: String,
    pub usage: ProjectTokens,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProjectReportEntry {
    /// Tells the rows apart: the project folder, or what stands for a project
    /// that has none. A worktree's row has both folders, because one folder can
    /// have held worktrees of two projects.
    pub key: String,
    pub kind: ProjectKind,
    pub name: String,
    pub path: Option<String>,
    /// Worktrees counted into this project that were used in the range.
    pub worktrees: u32,
    /// The project's name, where the row is one worktree of it.
    pub worktree_of: Option<String>,
    /// Most tokens first.
    pub clients: Vec<String>,
    pub usage: ProjectTokens,
    /// Highest cost first.
    pub models: Vec<ProjectModelUsage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProjectReport {
    /// Highest cost first. Together they are every message of the range.
    pub entries: Vec<ProjectReportEntry>,
    pub processing_time_ms: u32,
}

/// By provider and raw model id.
type ByModel = HashMap<(String, String), ProjectTokens>;

/// What the messages of the range say.
#[derive(Default)]
#[cfg_attr(test, derive(Clone))]
struct Recorded {
    /// The usage of each folder per client.
    folders: HashMap<String, HashMap<String, ByModel>>,
    /// The folder of each Antigravity CLI conversation (`antigravity_parent`).
    conversations: HashMap<String, String>,
}

/// Usage per project, from the same deduplicated and priced messages as every
/// other report. A worktree counts into its repository, or is a row of its own
/// with `split_worktrees`.
pub async fn get_projects_report(
    options: ReportOptions,
    split_worktrees: bool,
) -> Result<ProjectReport, String> {
    get_projects_report_inner(None, options, split_worktrees).await
}

pub async fn get_projects_report_with_source_context(
    context: &ResolvedLocalSourceContext,
    options: ReportOptions,
    split_worktrees: bool,
) -> Result<ProjectReport, String> {
    get_projects_report_inner(Some(context), options, split_worktrees).await
}

async fn get_projects_report_inner(
    context: Option<&ResolvedLocalSourceContext>,
    options: ReportOptions,
    split_worktrees: bool,
) -> Result<ProjectReport, String> {
    let start = Instant::now();
    let (clients, exact) = split_report_client_filter(&options);
    let pricing = load_pricing_for_local_parse_with_context(context).await;
    let year = options.year.as_ref().map(|year| format!("{year}-"));
    let (since, until) = (options.since.as_deref(), options.until.as_deref());
    let in_range = |message: &UnifiedMessage| {
        let date = message.date.as_str();
        report_message_client_passes(&exact, message)
            && year.as_deref().is_none_or(|year| date.starts_with(year))
            && since.is_none_or(|since| date >= since)
            && until.is_none_or(|until| date <= until)
    };
    let policy = StreamingScanPolicy::for_date_filter(year.as_deref(), since, until);

    let mut recorded = Recorded::default();
    let mut add = |message: &UnifiedMessage| add_message(&mut recorded, message);
    let mut folders = if let Some(context) = context {
        scan_messages_streaming_with_context_and_policy(
            context,
            &clients,
            pricing.as_deref(),
            None,
            policy,
            &in_range,
            &mut add,
        )
        .map_err(|error| error.to_string())?;
        Folders::new(context)
    } else {
        scan_messages_streaming_with_policy(
            &get_home_dir_string(&options.home_dir)?,
            &clients,
            pricing.as_deref(),
            options.use_env_roots,
            &options.scanner_settings,
            policy,
            &in_range,
            &mut add,
        );
        let context = ResolvedLocalSourceContext::capture(
            options.home_dir.as_ref().map(PathBuf::from),
            options.use_env_roots,
            options.scanner_settings.clone(),
        )
        .map_err(|error| error.to_string())?;
        Folders::new(&context)
    };

    let entries = group(recorded, &mut folders, split_worktrees);
    folders.remember();
    Ok(ProjectReport {
        entries,
        processing_time_ms: start.elapsed().as_millis() as u32,
    })
}

fn add_message(recorded: &mut Recorded, message: &UnifiedMessage) {
    fn slot<'a, V: Default>(map: &'a mut HashMap<String, V>, key: &str) -> &'a mut V {
        if !map.contains_key(key) {
            map.insert(key.to_string(), V::default());
        }
        map.get_mut(key).expect("just inserted")
    }
    let folder = message.workspace_key.as_deref().unwrap_or_default();
    if message.client == "antigravity-cli" && !folder.is_empty() {
        slot::<String>(&mut recorded.conversations, &message.session_id).replace_range(.., folder);
    }
    slot(slot(&mut recorded.folders, folder), &message.client)
        .entry((message.provider_id.clone(), message.model_id.clone()))
        .or_default()
        .add(&ProjectTokens {
            input: message.tokens.input,
            output: message.tokens.output,
            cache_read: message.tokens.cache_read,
            cache_write: message.tokens.cache_write,
            reasoning: message.tokens.reasoning,
            cost: message.cost,
            messages: message.message_count.max(0),
        });
}

#[derive(Default)]
struct Collected {
    worktrees: HashSet<String>,
    clients: HashMap<String, i64>,
    usage: ProjectTokens,
    models: HashMap<String, (ProjectTokens, HashMap<String, i64>)>,
}

fn group(
    recorded: Recorded,
    folders: &mut Folders,
    split_worktrees: bool,
) -> Vec<ProjectReportEntry> {
    folders.conversations = recorded.conversations;
    let recorded = recorded.folders;
    let places = folders.places(
        recorded
            .iter()
            .flat_map(|(folder, clients)| clients.keys().map(move |client| (folder, client))),
    );
    let mut projects: HashMap<Place, Collected> = HashMap::new();
    for (folder, clients) in recorded {
        for (client, models) in clients {
            let (mut place, mut worktree) = places[&(folder.clone(), is_claude(&client))].clone();
            if let (true, Place::Project(of)) = (split_worktrees, &place) {
                if let Some(path) = worktree.take() {
                    place = Place::Worktree {
                        path,
                        of: of.clone(),
                    };
                }
            }
            let project = projects.entry(place).or_default();
            project.worktrees.extend(worktree);
            for ((provider, model), usage) in models {
                let tokens = usage.total();
                let client_tokens = project.clients.entry(client.clone()).or_default();
                *client_tokens = client_tokens.saturating_add(tokens);
                project.usage.add(&usage);
                let (of_model, providers) = project
                    .models
                    .entry(normalize_model_for_grouping(&model))
                    .or_default();
                of_model.add(&usage);
                let of_provider = providers.entry(provider).or_default();
                *of_provider = of_provider.saturating_add(tokens);
            }
        }
    }
    let mut entries: Vec<_> = projects
        .into_iter()
        .map(|(place, project)| {
            let mut models: Vec<_> = project
                .models
                .into_iter()
                .map(|(model, (usage, providers))| ProjectModelUsage {
                    model,
                    provider: most_first(providers).into_iter().next().unwrap_or_default(),
                    usage,
                })
                .collect();
            models.sort_by(|a, b| highest_first(&a.usage, &b.usage).then(a.model.cmp(&b.model)));
            let worktree_of = match &place {
                Place::Worktree { of, .. } => Some(folder_name(of, &folders.home)),
                _ => None,
            };
            let (kind, key, name, path) = place.describe(&folders.home);
            ProjectReportEntry {
                key,
                kind,
                name,
                path,
                worktrees: project.worktrees.len() as u32,
                worktree_of,
                clients: most_first(project.clients),
                usage: project.usage,
                models,
            }
        })
        .collect();
    entries.sort_by(|a, b| highest_first(&a.usage, &b.usage).then(a.key.cmp(&b.key)));
    entries
}

fn highest_first(a: &ProjectTokens, b: &ProjectTokens) -> std::cmp::Ordering {
    b.cost.total_cmp(&a.cost).then(b.total().cmp(&a.total()))
}

fn most_first(tokens: HashMap<String, i64>) -> Vec<String> {
    let mut names: Vec<_> = tokens.into_iter().collect();
    names.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    names.into_iter().map(|(name, _)| name).collect()
}

// ── Which project a folder belongs to ────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Place {
    /// A folder.
    Project(String),
    /// A worktree with its own row, and the folder of its project.
    Worktree {
        path: String,
        of: String,
    },
    /// A name a client gives its workspace instead of a folder.
    Named(String),
    Temporary,
    None,
}

impl Place {
    fn describe(self, home: &str) -> (ProjectKind, String, String, Option<String>) {
        match self {
            Self::Project(path) => {
                let name = folder_name(&path, home);
                (ProjectKind::Project, path.clone(), name, Some(path))
            }
            Self::Worktree { path, of } => {
                let name = folder_name(&path, home);
                (
                    ProjectKind::Project,
                    format!("{of}\n{path}"),
                    name,
                    Some(path),
                )
            }
            Self::Named(name) => (ProjectKind::Project, name.clone(), name, None),
            Self::Temporary => (
                ProjectKind::Temporary,
                ":temporary".to_string(),
                String::new(),
                None,
            ),
            Self::None => (ProjectKind::None, ":none".to_string(), String::new(), None),
        }
    }
}

fn folder_name(path: &str, home: &str) -> String {
    if path == home {
        return "~".to_string();
    }
    let last = path.rsplit('/').find(|part| !part.is_empty());
    last.unwrap_or(path).to_string()
}

/// The project of a folder. A project folder belongs to itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Belongs {
    project: String,
    /// The top folder of the worktree that the folder is in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    worktree: Option<String>,
}

/// How `Folders::resolve` knows.
enum Found {
    /// From the disk, or from a conversation that may be missing in the next
    /// range: worth remembering.
    Sure(Belongs),
    /// From memory, from the name alone, or from the folders around it.
    Likely(Belongs),
    /// A deleted Orca workspace, and all that is known: the repository's name.
    Orca {
        repository: String,
        workspace: String,
    },
    Temporary,
}

const MEMORY_FILE: &str = "project-folders.json";
const MEMORY_VERSION: u32 = 1;

#[derive(Debug, Default, Serialize, Deserialize)]
struct Memory {
    version: u32,
    folders: BTreeMap<String, Belongs>,
}

impl Memory {
    /// `None`: a newer version wrote the file, or it cannot be read, so it must
    /// stay as it is. A damaged one is empty, since nothing in it can be used.
    fn read(path: &Path) -> Option<Self> {
        match std::fs::read(path) {
            Ok(bytes) => {
                // The version on its own: the rest can have another shape.
                let any: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
                let version = any["version"].as_u64().unwrap_or_default();
                (version <= MEMORY_VERSION.into())
                    .then(|| serde_json::from_value(any).unwrap_or_default())
            }
            Err(error) => (error.kind() == std::io::ErrorKind::NotFound).then(Self::default),
        }
    }

    fn write(&self, path: &Path) -> std::io::Result<()> {
        let folder = path.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(folder)?;
        let temporary = folder.join(format!(".{MEMORY_FILE}.{}.tmp", std::process::id()));
        let written = (|| {
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create(true).truncate(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
            serde_json::to_writer(options.open(&temporary)?, self)?;
            crate::fs_atomic::replace_file(&temporary, path)
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        written
    }
}

struct Folders {
    home: String,
    /// The folders that hold one folder per project, named after its path.
    claude_projects: Vec<PathBuf>,
    /// See `Recorded`.
    conversations: HashMap<String, String>,
    memory_path: PathBuf,
    memory: Memory,
    /// What `memory` has and the file has not.
    learned: BTreeMap<String, Belongs>,
}

impl Folders {
    fn new(context: &ResolvedLocalSourceContext) -> Self {
        let claude = HashSet::from([ClientId::Claude]);
        let home = context.home_dir();
        let claude_projects = context
            .resolve_client_path(ClientId::Claude)
            .into_iter()
            .chain(
                crate::scanner::extra_scan_paths_for(context.scanner_settings(), &claude)
                    .into_iter()
                    .chain(crate::scanner::built_in_extra_scan_paths_for(
                        &home.to_string_lossy(),
                        &claude,
                    ))
                    .chain(context.extra_scan_paths().iter().cloned())
                    .filter(|(client, _)| *client == ClientId::Claude)
                    .map(|(_, path)| path),
            )
            .collect();
        Self::at(
            home,
            claude_projects,
            context.pricing_config_dir().join(MEMORY_FILE),
        )
    }

    fn at(home: &Path, claude_projects: Vec<PathBuf>, memory_path: PathBuf) -> Self {
        Self {
            home: real_path(&home.to_string_lossy()),
            claude_projects,
            conversations: HashMap::new(),
            memory: Memory::read(&memory_path).unwrap_or_default(),
            memory_path,
            learned: BTreeMap::new(),
        }
    }

    /// The place of each recorded folder, and the worktree it is in. Keyed with whether Claude recorded it, because Claude's name
    /// for a folder means nothing to another client.
    fn places<'a>(
        &mut self,
        recorded: impl Iterator<Item = (&'a String, &'a String)>,
    ) -> HashMap<(String, bool), (Place, Option<String>)> {
        let mut places = HashMap::new();
        let mut waiting = Vec::new();
        for (folder, client) in recorded {
            let key = (folder.clone(), is_claude(client));
            if places.contains_key(&key) {
                continue;
            }
            match self.place(folder, key.1) {
                Ok(place) => {
                    places.insert(key, place);
                }
                Err(orca) => waiting.push((key, orca)),
            }
        }
        // One project of that name is the repository. Those of earlier reports
        // count too, so the answer does not change with the range.
        let known = self.memory.folders.values().map(|known| &known.project);
        let in_range = places.values().filter_map(|(place, _)| match place {
            Place::Project(path) => Some(path),
            _ => None,
        });
        let mut by_name: HashMap<&str, BTreeSet<&str>> = HashMap::new();
        for path in known.chain(in_range) {
            let name = path.rsplit('/').next().unwrap_or_default();
            by_name.entry(name).or_default().insert(path);
        }
        let found: Vec<_> = waiting
            .into_iter()
            .map(|(key, (folder, repository, workspace))| {
                let project = by_name
                    .get(repository.as_str())
                    .filter(|paths| paths.len() == 1)
                    .and_then(|paths| paths.first());
                let place = match project {
                    Some(project) => (Place::Project(project.to_string()), Some(workspace)),
                    None => (Place::Project(folder), None),
                };
                (key, place)
            })
            .collect();
        places.extend(found);
        places
    }

    /// `Err` is a folder of a deleted Orca workspace: the folder, the name of the
    /// repository and the workspace.
    #[allow(clippy::type_complexity)]
    fn place(
        &mut self,
        recorded: &str,
        is_claude: bool,
    ) -> Result<(Place, Option<String>), (String, String, String)> {
        if recorded.is_empty() {
            return Ok((Place::None, None));
        }
        let folder = if is_absolute(recorded) {
            recorded.to_string()
        } else if is_claude {
            match self.claude_folder(recorded) {
                Some(folder) => folder,
                None => {
                    return Ok(match self.memory.folders.get(recorded) {
                        Some(known) => belongs(known),
                        None => (Place::Named(self.short_name(recorded)), None),
                    })
                }
            }
        } else {
            return Ok((Place::Named(recorded.to_string()), None));
        };
        let found = match self.resolve(&folder, 0) {
            Found::Temporary => return Ok((Place::Temporary, None)),
            Found::Orca {
                repository,
                workspace,
            } => return Err((folder, repository, workspace)),
            Found::Likely(found) => found,
            Found::Sure(found) => {
                let itself = Belongs {
                    project: found.project.clone(),
                    worktree: None,
                };
                self.learn(&folder, &found);
                self.learn(&found.project, &itself);
                // The disk is right about the top folder too. A conversation is
                // not always, so it only fills a gap.
                if let Some(worktree) = &found.worktree {
                    if Path::new(&folder).is_dir() || !self.memory.folders.contains_key(worktree) {
                        self.learn(worktree, &found);
                    }
                }
                found
            }
        };
        // Claude's name cannot be read back once the transcripts are gone.
        if folder != recorded {
            self.learn(recorded, &found);
        }
        Ok(belongs(&found))
    }

    fn learn(&mut self, name: &str, found: &Belongs) {
        if self.memory.folders.get(name) != Some(found) {
            self.memory.folders.insert(name.to_string(), found.clone());
            self.learned.insert(name.to_string(), found.clone());
        }
    }

    /// The project of `folder`. What the disk says comes before what was
    /// remembered, and that before every rule: a repository further up is the
    /// last one, since a deleted worktree can have been of another.
    fn resolve(&self, folder: &str, depth: u8) -> Found {
        let own = |project: &str, worktree: Option<&str>| Belongs {
            project: project.to_string(),
            worktree: worktree.map(str::to_string),
        };
        let allowed = !self.must_not_touch(folder);
        if allowed && Path::new(folder).is_dir() {
            let real = self.real_path(folder);
            if self.is_temporary(&real) {
                return Found::Temporary;
            }
            // A link into a folder that must not be looked at.
            if self.must_not_touch(&real) {
                return Found::Sure(own(&real, None));
            }
            let repository = self.repository(&real);
            // A deleted worktree can leave files behind. Without its `.git` the
            // disk speaks of what is around it, if anything.
            let top = repository
                .as_ref()
                .map(|(repository, linked)| linked.as_ref().unwrap_or(repository));
            let known = self.memory.folders.get(folder).filter(|known| {
                known.worktree.as_deref().is_some_and(|known| {
                    is_within(&real, known) && !top.is_some_and(|top| is_within(top, known))
                })
            });
            return match (known, &repository) {
                (Some(known), _) => Found::Likely(known.clone()),
                (None, Some((repository, linked))) => {
                    Found::Sure(own(repository, linked.as_deref()))
                }
                (None, None) => Found::Sure(own(&real, None)),
            };
        }
        if self.is_temporary(folder) {
            return Found::Temporary;
        }
        if let Some(known) = self.memory.folders.get(folder) {
            return Found::Likely(known.clone());
        }
        // What is left of its path, which can still be inside a repository.
        let around = || {
            Path::new(folder)
                .ancestors()
                .skip(1)
                .filter(|_| allowed)
                .find(|parent| parent.is_dir())
                .map(|parent| self.real_path(&parent.to_string_lossy()))
                .filter(|parent| !self.must_not_touch(parent))
                .and_then(|parent| self.repository(&parent))
        };
        // A worktree that is still there says itself what it is. Else its project
        // is that of the folder it was made in, which can be a worktree as well,
        // and `named` is where it began by its name.
        let of = |parent: &str, named: &str, start: usize| {
            if let Some((repository, Some(there))) = around() {
                if there.starts_with(&folder[..start]) {
                    return Found::Likely(own(&repository, Some(&there)));
                }
            }
            match self.resolve(parent, depth + 1) {
                Found::Sure(found) | Found::Likely(found) => {
                    Found::Likely(own(&found.project, Some(named)))
                }
                Found::Orca { repository, .. } => Found::Orca {
                    repository,
                    workspace: named.to_string(),
                },
                Found::Temporary => Found::Temporary,
            }
        };
        const DEEPEST: u8 = 4;
        if depth < DEEPEST {
            // Claude Code makes its worktrees inside the repository.
            if let Some((repository, below)) = folder.rsplit_once("/.claude/worktrees/") {
                if repository != self.home {
                    let start = folder.len() - below.len();
                    return of(repository, one_below(folder, start), start);
                }
            }
            // `<repository>-worktrees/<name>` beside the repository. The name can
            // have a `/`, like a branch, so the recorded folder stands for it.
            if let Some((repository, below)) = folder.split_once("-worktrees/") {
                if allowed && Path::new(repository).join(".git").exists() {
                    return of(repository, folder, folder.len() - below.len());
                }
            }
            // The worktree of a subagent belongs to where its conversation ran.
            let subagent = antigravity_parent(folder)
                .and_then(|(id, start)| Some((self.conversations.get(id)?, start)));
            if let Some((parent, start)) = subagent {
                match of(parent, one_below(folder, start), start) {
                    Found::Likely(found) if antigravity_parent(&found.project).is_some() => {}
                    Found::Likely(found) => return Found::Sure(found),
                    other => return other,
                }
            }
        }
        if let Some((repository, start)) = orca_repository(folder) {
            return Found::Orca {
                repository: repository.to_string(),
                workspace: one_below(folder, start).to_string(),
            };
        }
        Found::Likely(match around() {
            Some((repository, linked)) => own(&repository, linked.as_deref()),
            None => own(folder, None),
        })
    }

    /// The repository that holds `folder`, and the linked worktree of it that
    /// `folder` is in. The home folder is none: a repository of dotfiles there
    /// does not hold every project below.
    fn repository(&self, folder: &str) -> Option<(String, Option<String>)> {
        for folder in Path::new(folder).ancestors() {
            let name = normalize_workspace_key(&folder.to_string_lossy())?;
            if name == self.home {
                return None;
            }
            let git = folder.join(".git");
            match std::fs::metadata(&git) {
                Ok(data) if data.is_dir() => return Some((name, None)),
                Ok(_) => {
                    let text = std::fs::read_to_string(&git).ok()?;
                    let target = text.trim().strip_prefix("gitdir:")?.trim();
                    let target = without_parents(&folder.join(target));
                    // `<repository>/.git/worktrees/<name>`, or without `.git` for
                    // a bare one. A submodule points elsewhere and is a project.
                    let linked = target
                        .parent()
                        .filter(|parent| parent.ends_with("worktrees"))
                        .and_then(Path::parent)
                        .map(|git| match git.ends_with(".git") {
                            true => git.parent().unwrap_or(git),
                            false => git,
                        })
                        .and_then(|main| normalize_workspace_key(&main.to_string_lossy()));
                    return Some(match linked {
                        Some(main) => (self.real_path(&main), Some(name)),
                        None => (name, None),
                    });
                }
                Err(_) => {}
            }
        }
        None
    }

    /// The folder as the disk spells it, so that one reached through a link or
    /// in other letter case is the same project.
    fn real_path(&self, folder: &str) -> String {
        if self.must_not_touch(folder) {
            return folder.to_string();
        }
        real_path(folder)
    }

    /// A folder that the system clears by itself. On Windows that is one below
    /// the home folder, elsewhere never.
    fn is_temporary(&self, folder: &str) -> bool {
        let in_home = folder
            .strip_prefix(&self.home)
            .filter(|below| below.is_empty() || below.starts_with('/'));
        if let Some(below) = in_home {
            return format!("{below}/")
                .to_lowercase()
                .starts_with("/appdata/local/temp/");
        }
        let folder = format!("{}/", folder.strip_prefix("/private").unwrap_or(folder));
        ["/tmp/", "/var/tmp/", "/var/folders/"]
            .iter()
            .any(|start| folder.starts_with(start))
    }

    /// macOS asks the user before an app may look into these. A report is no
    /// reason for such a question, so a project there is its recorded folder.
    fn must_not_touch(&self, folder: &str) -> bool {
        const ASKS: [&str; 5] = [
            "desktop",
            "documents",
            "downloads",
            "library/mobile documents",
            "library/cloudstorage",
        ];
        // The disk there does not tell letter case apart.
        let folder = folder.to_lowercase();
        cfg!(target_os = "macos")
            && (folder.starts_with("/volumes/")
                || folder
                    .strip_prefix(&self.home.to_lowercase())
                    .and_then(|below| below.strip_prefix('/'))
                    .is_some_and(|below| {
                        ASKS.iter().any(|asks| {
                            below
                                .strip_prefix(asks)
                                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
                        })
                    }))
    }

    /// Claude names the folder of a project after its path with every other
    /// character than a letter or digit as `-`, which cannot be read back. Each
    /// line of a transcript has the path itself.
    fn claude_folder(&self, name: &str) -> Option<String> {
        let mut other = None;
        for folder in &self.claude_projects {
            let transcripts = std::fs::read_dir(folder.join(name)).into_iter().flatten();
            let transcripts = transcripts
                .flatten()
                .map(|file| file.path())
                .filter(|path| {
                    path.extension()
                        .is_some_and(|extension| extension == "jsonl")
                });
            for path in transcripts.take(20) {
                for cwd in folders_in_transcript(&path) {
                    if claude_name(&cwd) == name {
                        return normalize_workspace_key(&cwd);
                    }
                    other.get_or_insert(cwd);
                }
            }
        }
        // A long path is cut and gets a hash, so its name never matches.
        other
            .filter(|_| name.len() >= 200)
            .and_then(|cwd| normalize_workspace_key(&cwd))
    }

    /// Claude's name without the part for the home folder.
    fn short_name(&self, name: &str) -> String {
        name.strip_prefix(&claude_name(&self.home))
            .unwrap_or(name)
            .trim_start_matches('-')
            .to_string()
    }

    fn remember(&mut self) {
        // Reports for two ranges can run at once. Each adds to the file what it
        // found, so the later one does not take away what the earlier one wrote.
        static FILE: Mutex<()> = Mutex::new(());
        if self.learned.is_empty() {
            return;
        }
        let _file = FILE.lock().unwrap_or_else(|error| error.into_inner());
        let Some(mut memory) = Memory::read(&self.memory_path) else {
            return;
        };
        memory.version = MEMORY_VERSION;
        memory.folders.append(&mut self.learned);
        // Losing it costs the names of deleted worktrees, never a number.
        let _ = memory.write(&self.memory_path);
    }
}

/// Without `..`, by the names alone.
fn without_parents(path: &Path) -> PathBuf {
    let mut plain = PathBuf::new();
    for part in path.components() {
        match part {
            std::path::Component::ParentDir => drop(plain.pop()),
            part => plain.push(part),
        }
    }
    plain
}

fn belongs(found: &Belongs) -> (Place, Option<String>) {
    (
        Place::Project(found.project.clone()),
        found.worktree.clone(),
    )
}

fn is_claude(client: &str) -> bool {
    client == "claude" || client.starts_with("cc-mirror/")
}

fn is_absolute(folder: &str) -> bool {
    let bytes = folder.as_bytes();
    folder.starts_with('/') || (bytes.len() > 2 && bytes[1] == b':' && bytes[2] == b'/')
}

/// `<conversation>` of `…/antigravity-cli/worktrees/<conversation>/<name>`, where
/// the Antigravity CLI lets a subagent work, and where the name starts. They are
/// deleted soon after.
fn antigravity_parent(folder: &str) -> Option<(&str, usize)> {
    named_below(folder, "/antigravity-cli/worktrees/")
}

/// `<repository>` of `…/orca/workspaces/<repository>/<name>`, and where the name
/// starts.
fn orca_repository(folder: &str) -> Option<(&str, usize)> {
    named_below(folder, "/orca/workspaces/")
}

fn named_below<'a>(folder: &'a str, place: &str) -> Option<(&'a str, usize)> {
    let (_, below) = folder.split_once(place)?;
    let (of, name) = below.split_once('/')?;
    (!of.is_empty() && !name.is_empty()).then(|| (of, folder.len() - name.len()))
}

/// The folder whose name begins at `start`.
fn one_below(folder: &str, start: usize) -> &str {
    let name = folder[start..].split('/').next().unwrap_or_default();
    &folder[..start + name.len()]
}

fn is_within(folder: &str, parent: &str) -> bool {
    folder
        .strip_prefix(parent)
        .is_some_and(|below| below.is_empty() || below.starts_with('/'))
}

fn real_path(folder: &str) -> String {
    std::fs::canonicalize(folder)
        .ok()
        .and_then(|path| normalize_workspace_key(&path.to_string_lossy()))
        .map(|path| match path.strip_prefix("//?/UNC/") {
            Some(share) => format!("//{share}"),
            None => path.strip_prefix("//?/").unwrap_or(&path).to_string(),
        })
        .unwrap_or_else(|| folder.to_string())
}

fn claude_name(folder: &str) -> String {
    folder
        .encode_utf16()
        .map(|unit| match char::from_u32(unit.into()) {
            Some(letter) if letter.is_ascii_alphanumeric() => letter,
            _ => '-',
        })
        .collect()
}

/// The folders named in the first lines of a transcript.
fn folders_in_transcript(path: &Path) -> Vec<String> {
    #[derive(Deserialize)]
    struct Line {
        cwd: Option<String>,
    }
    const BYTES: u64 = 512 * 1024;
    let Ok(file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let mut found: Vec<String> = Vec::new();
    for line in BufReader::new(file.take(BYTES))
        .split(b'\n')
        .map_while(Result::ok)
    {
        let Ok(Line { cwd: Some(cwd) }) = serde_json::from_slice(&line) else {
            continue;
        };
        if !found.contains(&cwd) {
            found.push(cwd);
        }
        if found.len() == 3 {
            break;
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A home folder with repositories, and a `Folders` that knows nothing yet.
    struct Disk {
        _root: tempfile::TempDir,
        home: PathBuf,
    }

    impl Disk {
        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            // As the disk spells it: macOS and Windows give a linked or short one.
            let home = PathBuf::from(real_path(&root.path().to_string_lossy())).join("home");
            fs::create_dir(&home).unwrap();
            Self { _root: root, home }
        }

        fn path(&self, below: &str) -> String {
            format!("{}/{below}", self.home.to_string_lossy().replace('\\', "/"))
        }

        fn folder(&self, below: &str) -> String {
            fs::create_dir_all(self.home.join(below)).unwrap();
            self.path(below)
        }

        fn repository(&self, below: &str) -> String {
            self.folder(&format!("{below}/.git"));
            self.path(below)
        }

        /// A linked worktree, as `git worktree add` leaves it.
        fn worktree(&self, repository: &str, below: &str) -> String {
            let name = below.rsplit('/').next().unwrap();
            let folder = self.folder(below);
            let git = self.folder(&format!("{repository}/.git/worktrees/{name}"));
            fs::write(
                self.home.join(below).join(".git"),
                format!("gitdir: {git}\n"),
            )
            .unwrap();
            folder
        }

        fn transcript(&self, cwds: &[&str], name: &str, file: &str) {
            let lines: String = cwds
                .iter()
                .map(|cwd| serde_json::json!({"type": "user", "cwd": cwd}).to_string() + "\n")
                .collect();
            let folder = format!(".claude/projects/{name}");
            self.folder(&folder);
            fs::write(
                self.home.join(folder).join(file),
                format!("{{\"type\":\"summary\"}}\nnot json\n{lines}"),
            )
            .unwrap();
        }

        fn folders(&self) -> Folders {
            Folders::at(
                &self.home,
                vec![self.home.join(".claude/projects")],
                self.home.join(".config/tokscale").join(MEMORY_FILE),
            )
        }
    }

    fn place(folders: &mut Folders, folder: &str, client: &str) -> (Place, Option<String>) {
        let (folder, client) = (folder.to_string(), client.to_string());
        folders
            .places([(&folder, &client)].into_iter())
            .into_values()
            .next()
            .unwrap()
    }

    fn project(path: &str) -> (Place, Option<String>) {
        (Place::Project(path.to_string()), None)
    }

    fn worktree(path: &str, folder: &str) -> (Place, Option<String>) {
        (Place::Project(path.to_string()), Some(folder.to_string()))
    }

    #[test]
    fn a_folder_inside_a_repository_is_the_repository() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let inside = disk.folder("code/app/crates/core");
        let loose = disk.folder("code/notes");
        let folders = &mut disk.folders();
        for folder in [&app, &inside, &format!("{app}/crates/deleted/deep")] {
            assert_eq!(place(folders, folder, "codex"), project(&app), "{folder}");
        }
        // No repository: the folder itself, and not one above it.
        assert_eq!(place(folders, &loose, "codex"), project(&loose));
        let gone = disk.path("code/gone");
        assert_eq!(place(folders, &gone, "codex"), project(&gone));
    }

    #[test]
    fn a_worktree_counts_into_its_repository() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let linked = disk.worktree("code/app", "elsewhere/fix-1");
        let inside = disk.folder("elsewhere/fix-1/src");
        let beside = disk.path("code/app-worktrees/deleted/src");
        let claude = disk.path("code/app/.claude/worktrees/deleted");
        let folders = &mut disk.folders();
        for folder in [&linked, &beside, &claude] {
            assert_eq!(place(folders, folder, "codex"), worktree(&app, folder));
        }
        assert_eq!(place(folders, &inside, "codex"), worktree(&app, &linked));
        // The same ending without a repository of that name is a plain folder.
        let other = disk.path("code/other-worktrees/x");
        assert_eq!(place(folders, &other, "codex"), project(&other));
    }

    /// Sessions in several folders of a worktree are one row, also where some of
    /// the folders, or all of it, are gone.
    #[test]
    fn a_folder_in_a_worktree_is_in_the_top_folder_of_it() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let in_it = |place: &str| (Place::Project(app.clone()), Some(disk.path(place)));
        let mut folders = disk.folders();
        folders.conversations = HashMap::from([("main".to_string(), app.clone())]);
        for there in ["code/app/.claude/worktrees/x", "code/app-worktrees/fix/x"] {
            disk.worktree("code/app", there);
            for below in ["", "/gone", "/gone/deep"] {
                let folder = disk.path(&format!("{there}{below}"));
                assert_eq!(
                    place(&mut folders, &folder, "codex"),
                    in_it(there),
                    "{below}"
                );
            }
        }
        for gone in [
            "code/app/.claude/worktrees/gone",
            "code/app/.claude/worktrees/x/.claude/worktrees/gone",
            ".gemini/antigravity-cli/worktrees/main/gone",
            "orca/workspaces/app/gone",
        ] {
            for below in ["", "/src"] {
                let folder = disk.path(&format!("{gone}{below}"));
                assert_eq!(
                    place(&mut folders, &folder, "codex"),
                    in_it(gone),
                    "{folder}"
                );
            }
        }
        // A worktree made in a deleted workspace is none of its folders.
        let workspace = "orca/workspaces/app/gone";
        let made_there = format!("{workspace}/.claude/worktrees/x");
        for below in ["", "/src"] {
            let folder = disk.path(&format!("{made_there}{below}"));
            assert_eq!(place(&mut folders, &folder, "codex"), in_it(&made_there));
        }
        // One that is still there tells its project as well.
        let other = disk.repository("code/other");
        let there = disk.worktree("code/other", "code/app-worktrees/other");
        assert_eq!(
            place(&mut folders, &format!("{there}/gone"), "codex"),
            worktree(&other, &there)
        );
        // The name of a worktree beside the repository can have a `/`.
        for gone in ["code/app-worktrees/feat/a", "code/app-worktrees/feat/b"] {
            assert_eq!(place(&mut folders, &disk.path(gone), "codex"), in_it(gone));
        }
    }

    /// What was remembered of a folder is about what it was. A link that leads
    /// elsewhere now is that place.
    #[cfg(unix)]
    #[test]
    fn a_link_that_moved_on_is_where_it_leads_now() {
        let disk = Disk::new();
        let (app, other) = (disk.repository("code/app"), disk.repository("code/other"));
        let first = disk.worktree("code/app", "wt/a");
        let second = disk.worktree("code/other", "wt/b");
        let link = disk.path("current");
        for (to, project) in [(&first, &app), (&second, &other)] {
            let _ = fs::remove_file(&link);
            std::os::unix::fs::symlink(to, &link).unwrap();
            let mut folders = disk.folders();
            assert_eq!(place(&mut folders, &link, "codex"), worktree(project, to));
            folders.remember();
        }
    }

    /// The conversation of a subagent can have run in another repository than
    /// the one its worktree is of.
    #[test]
    fn a_conversation_does_not_overwrite_what_the_disk_said() {
        let disk = Disk::new();
        let (app, other) = (disk.repository("code/app"), disk.repository("code/other"));
        let below = ".gemini/antigravity-cli/worktrees/main/fix";
        let linked = disk.worktree("code/app", below);
        let mut folders = disk.folders();
        assert_eq!(
            place(&mut folders, &linked, "codex"),
            worktree(&app, &linked)
        );
        folders.remember();
        fs::remove_dir_all(disk.home.join(below)).unwrap();
        for folder in [format!("{linked}/src"), linked.clone()] {
            let mut folders = disk.folders();
            folders.conversations = HashMap::from([("main".to_string(), other.clone())]);
            place(&mut folders, &folder, "codex");
            assert_eq!(
                place(&mut folders, &linked, "codex"),
                worktree(&app, &linked)
            );
            folders.remember();
        }
    }

    /// A worktree in a worktree stays one of its own when its files outlive its
    /// `.git`, and a folder of it is enough to remember it.
    #[test]
    fn what_is_left_of_a_worktree_is_not_the_worktree_around_it() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let outer = disk.worktree("code/app", "wt/outer");
        let inner = disk.worktree("code/app", "wt/outer/inner");
        let inside = disk.folder("wt/outer/inner/src");
        let mut folders = disk.folders();
        assert_eq!(
            place(&mut folders, &inside, "codex"),
            (Place::Project(app.clone()), Some(inner.clone()))
        );
        folders.remember();
        fs::remove_file(disk.home.join("wt/outer/inner/.git")).unwrap();
        for files_left in [true, true, false] {
            if !files_left {
                fs::remove_dir_all(disk.home.join("wt/outer/inner")).unwrap();
            }
            let mut folders = disk.folders();
            for folder in [&inner, &inside] {
                let found = place(&mut folders, folder, "codex");
                assert_eq!(
                    found,
                    (Place::Project(app.clone()), Some(inner.clone())),
                    "{folder}"
                );
            }
            assert_eq!(place(&mut folders, &outer, "codex"), worktree(&app, &outer));
            folders.remember();
        }
    }

    #[test]
    fn a_bare_repository_has_worktrees_and_a_submodule_is_a_project() {
        let disk = Disk::new();
        let bare = disk.folder("code/app.git");
        let git = disk.folder("code/app.git/worktrees/main");
        let main = disk.folder("code/main");
        fs::write(disk.home.join("code/main/.git"), format!("gitdir: {git}")).unwrap();
        disk.repository("code/big");
        let part = disk.folder("code/big/part");
        fs::write(
            disk.home.join("code/big/part/.git"),
            "gitdir: ../.git/modules/part",
        )
        .unwrap();
        let folders = &mut disk.folders();
        assert_eq!(place(folders, &main, "codex"), worktree(&bare, &main));
        assert_eq!(place(folders, &part, "codex"), project(&part));
    }

    #[test]
    fn a_repository_of_dotfiles_does_not_hold_the_projects_below() {
        let disk = Disk::new();
        disk.folder(".git");
        let home = disk.home.to_string_lossy().replace('\\', "/");
        let notes = disk.folder("notes");
        let folders = &mut disk.folders();
        assert_eq!(place(folders, &notes, "codex"), project(&notes));
        for gone in ["gone", ".claude/worktrees/gone"].map(|below| disk.path(below)) {
            assert_eq!(place(folders, &gone, "codex"), project(&gone));
        }
        assert_eq!(place(folders, &home, "codex"), project(&home));
        assert_eq!(Place::Project(home.clone()).describe(&home).2, "~");
    }

    /// A repository further up must not take in what belongs to another one.
    #[test]
    fn what_is_known_of_a_deleted_folder_comes_before_the_repository_around_it() {
        let disk = Disk::new();
        let around = disk.repository("work");
        let app = disk.repository("work/app");
        let linked = disk.worktree("work/app", "work/wt/fix");
        let of_subagent = disk.path("work/antigravity-cli/worktrees/main/fix");
        let of_orca = disk.path("work/orca/workspaces/app/fix");
        let mut folders = disk.folders();
        place(&mut folders, &linked, "codex");
        folders.remember();
        fs::remove_dir_all(disk.home.join("work/wt")).unwrap();
        for _ in 0..2 {
            let mut folders = disk.folders();
            folders.conversations = HashMap::from([("main".to_string(), app.clone())]);
            for folder in [&linked, &of_subagent, &of_orca] {
                assert_eq!(place(&mut folders, folder, "codex"), worktree(&app, folder));
            }
            folders.remember();
        }
        // Files that are left of a worktree, or made there again, say nothing.
        disk.folder("work/wt/fix/target");
        for _ in 0..2 {
            let mut folders = disk.folders();
            let found = place(&mut folders, &linked, "codex");
            assert_eq!(found, worktree(&app, &linked));
            folders.remember();
        }
        // A worktree of another repository in its place does, also further down.
        let other = disk.repository("work/other");
        let inside = format!("{linked}/target");
        let mut folders = disk.folders();
        folders.learn(
            &inside,
            &Belongs {
                project: app.clone(),
                worktree: Some(linked.clone()),
            },
        );
        disk.worktree("work/other", "work/wt/fix");
        let found = place(&mut folders, &inside, "codex");
        assert_eq!(found, worktree(&other, &linked));
        // So does a new repository.
        fs::remove_file(disk.home.join("work/wt/fix/.git")).unwrap();
        disk.repository("work/wt/fix");
        assert_eq!(
            place(&mut disk.folders(), &linked, "codex"),
            project(&linked)
        );
        // Control: of this one nothing else is known.
        let gone = disk.path("work/wt/gone");
        assert_eq!(place(&mut disk.folders(), &gone, "codex"), project(&around));
    }

    #[test]
    fn a_worktree_made_in_a_worktree_goes_to_the_same_repository() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let linked = disk.worktree("code/app", "elsewhere/fix-1");
        let inner = format!("{linked}/.claude/worktrees/x");
        let mut folders = disk.folders();
        assert_eq!(place(&mut folders, &inner, "codex"), worktree(&app, &inner));
        place(&mut folders, &linked, "codex");
        fs::remove_dir_all(disk.home.join("elsewhere")).unwrap();
        assert_eq!(place(&mut folders, &inner, "codex"), worktree(&app, &inner));
        // Claude Code can work in the home folder. The worktree says whose it is.
        let in_home = disk.worktree("code/app", ".claude/worktrees/fix-2");
        assert_eq!(
            place(&mut folders, &in_home, "codex"),
            worktree(&app, &in_home)
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_link_and_the_folder_it_leads_to_are_one_project() {
        let disk = Disk::new();
        disk.folder(".git");
        let app = disk.repository("code/app");
        let notes = disk.folder("notes");
        std::os::unix::fs::symlink(&app, disk.home.join("link")).unwrap();
        let linked_home = disk.home.with_file_name("home-link");
        std::os::unix::fs::symlink(&disk.home, &linked_home).unwrap();
        let mut folders = Folders::at(&linked_home, Vec::new(), linked_home.join("memory.json"));
        let found = place(&mut folders, &disk.path("link"), "codex");
        assert_eq!(found, project(&app));
        // The repository of dotfiles is known by either name of the home folder.
        for folder in [&notes, &format!("{}/notes", linked_home.display())] {
            assert_eq!(place(&mut folders, folder, "codex"), project(&notes));
        }
    }

    #[test]
    fn a_deleted_worktree_is_remembered_by_the_next_process() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let linked = disk.worktree("code/app", "elsewhere/fix-1");
        let mut first = disk.folders();
        assert_eq!(place(&mut first, &linked, "codex"), worktree(&app, &linked));
        first.remember();
        fs::remove_dir_all(disk.home.join("elsewhere")).unwrap();
        assert_eq!(
            place(&mut disk.folders(), &linked, "codex"),
            worktree(&app, &linked)
        );
        // Control: without the file it is its own folder.
        fs::remove_file(disk.home.join(".config/tokscale").join(MEMORY_FILE)).unwrap();
        assert_eq!(
            place(&mut disk.folders(), &linked, "codex"),
            project(&linked)
        );
    }

    #[test]
    fn the_file_holds_only_what_is_needed_and_is_written_only_when_that_changes() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let linked = disk.worktree("code/app", "fix-1");
        let gone = disk.path("code/app/gone");
        let path = disk.home.join(".config/tokscale").join(MEMORY_FILE);
        let mut folders = disk.folders();
        place(&mut folders, &gone, "codex");
        folders.remember();
        assert!(!path.exists(), "a guess is made again each time");
        place(&mut folders, &linked, "codex");
        folders.remember();
        let written: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            written,
            serde_json::json!({"version": 1,
                "folders": {&linked: {"project": &app, "worktree": &linked},
                    &app: {"project": &app}}})
        );
        // The same answer again writes nothing.
        fs::remove_file(&path).unwrap();
        place(&mut folders, &linked, "codex");
        folders.remember();
        assert!(!path.exists());
    }

    #[test]
    fn two_reports_at_once_both_keep_what_they_found() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let one = disk.worktree("code/app", "fix-1");
        let two = disk.worktree("code/app", "fix-2");
        let (mut first, mut second) = (disk.folders(), disk.folders());
        place(&mut first, &one, "codex");
        place(&mut second, &two, "codex");
        first.remember();
        second.remember();
        let known = disk.folders().memory.folders;
        assert_eq!(known.keys().collect::<Vec<_>>(), [&app, &one, &two]);
        assert!(known.values().all(|known| known.project == app));
    }

    #[test]
    fn a_file_of_a_newer_version_is_left_alone_and_a_damaged_one_is_replaced() {
        let disk = Disk::new();
        disk.repository("code/app");
        let linked = disk.worktree("code/app", "fix-1");
        let path = disk
            .home
            .join(disk.folder(".config/tokscale"))
            .join(MEMORY_FILE);
        for (before, kept) in [
            (r#"{"version": 2, "folders": {}, "more": 1}"#, true),
            (r#"{"version": 2, "folders": [1]}"#, true),
            (r#"{"version": 2}"#, true),
            (r#"{"version": 1, "folders": [1]}"#, false),
            ("{\"version\": 1, \"fol", false),
        ] {
            fs::write(&path, before).unwrap();
            let mut folders = disk.folders();
            place(&mut folders, &linked, "codex");
            folders.remember();
            assert_eq!(
                fs::read_to_string(&path).unwrap() == before,
                kept,
                "{before}"
            );
        }
    }

    #[test]
    fn claudes_name_for_a_folder_is_looked_up_in_its_transcripts() {
        let disk = Disk::new();
        let app = disk.repository("code/my-app.v2");
        let name = claude_name(&app);
        // A session can move on to another folder, whose name is not this one.
        disk.transcript(&["/somewhere/else", &app], &name, "a.jsonl");
        let mut folders = disk.folders();
        assert_eq!(place(&mut folders, &name, "claude"), project(&app));
        assert_eq!(place(&mut folders, &name, "cc-mirror/x"), project(&app));
        folders.remember();
        // To another client the same text is only a name.
        let named = (Place::Named(name.clone()), None);
        assert_eq!(place(&mut folders, &name, "qwen"), named);
        // The transcripts are deleted after some weeks; the usage stays.
        fs::remove_dir_all(disk.home.join(".claude")).unwrap();
        assert_eq!(place(&mut disk.folders(), &name, "claude"), project(&app));
    }

    #[test]
    fn claudes_name_that_nothing_explains_loses_only_the_home_folder() {
        let disk = Disk::new();
        let name = claude_name(&disk.path("code/gone"));
        disk.transcript(&["/somewhere/else"], &name, "a.jsonl");
        assert_eq!(
            place(&mut disk.folders(), &name, "claude"),
            (Place::Named("code-gone".to_string()), None)
        );
        assert_eq!(claude_name("/Users/a/\u{5c08}\u{6848}_1"), "-Users-a----1");
    }

    #[test]
    fn a_deleted_orca_workspace_goes_to_the_one_project_of_that_name() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let gone = disk.path("orca/workspaces/app/fix-1");
        let client = "codex".to_string();
        let places = |known: &[&String]| {
            let all: Vec<_> = known.iter().copied().chain([&gone]).collect();
            disk.folders()
                .places(all.into_iter().map(|folder| (folder, &client)))
                .remove(&(gone.clone(), false))
                .unwrap()
        };
        assert_eq!(places(&[&app]), worktree(&app, &gone));
        assert_eq!(places(&[]), project(&gone));
        // Two of that name: neither, also in a range that has only one of them.
        let other = disk.repository("old/app");
        assert_eq!(places(&[&app, &other]), project(&gone));
        let mut earlier = disk.folders();
        place(&mut earlier, &other, "codex");
        earlier.remember();
        assert_eq!(places(&[&app]), project(&gone));
    }

    #[test]
    fn a_deleted_subagent_worktree_goes_to_the_project_of_its_conversation() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let inside = disk.folder("code/app/src");
        let of = |id: &str| disk.path(&format!(".gemini/antigravity-cli/worktrees/{id}/fix"));
        let mut folders = disk.folders();
        folders.conversations = HashMap::from([
            ("main".to_string(), inside),
            ("sub".to_string(), of("main")),
            ("scratch".to_string(), "/tmp/x".to_string()),
            ("loop".to_string(), of("loop")),
            ("orphan".to_string(), of("unknown")),
        ]);
        for id in ["sub", "main"] {
            assert_eq!(place(&mut folders, &of(id), "x"), worktree(&app, &of(id)));
        }
        assert_eq!(place(&mut folders, &of("scratch"), "x").0, Place::Temporary);
        for id in ["loop", "unknown", "orphan"] {
            assert_eq!(place(&mut folders, &of(id), "x"), project(&of(id)));
        }
        folders.remember();
        // In a later range the conversation itself can be missing.
        let found = place(&mut disk.folders(), &of("main"), "x");
        assert_eq!(found, worktree(&app, &of("main")));
    }

    #[test]
    fn temporary_folders_and_missing_ones_are_no_projects() {
        let disk = Disk::new();
        let folders = &mut disk.folders();
        for folder in [
            "/tmp/x",
            "/private/tmp/claude-501/scratchpad",
            "/private/var/folders/pr/T/x",
            &disk.path("AppData/Local/Temp/x"),
        ] {
            assert_eq!(
                place(folders, folder, "codex"),
                (Place::Temporary, None),
                "{folder}"
            );
        }
        assert_eq!(place(folders, "", "cursor"), (Place::None, None));
        assert_ne!(place(folders, "/tmpfs/x", "codex").0, Place::Temporary);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_folder_that_macos_asks_about_is_not_looked_at() {
        let disk = Disk::new();
        let app = disk.repository("Documents/app");
        let inside = disk.folder("Documents/app/src");
        let folders = &mut disk.folders();
        assert_eq!(place(folders, &inside, "codex"), project(&inside));
        // Its name alone is enough for Claude's worktrees.
        let claude = format!("{app}/.claude/worktrees/x");
        assert_eq!(place(folders, &claude, "codex"), worktree(&app, &claude));
        // Nor is one that a worktree elsewhere or a link leads to: the real name
        // of `link` is known only to who looks.
        std::os::unix::fs::symlink(&app, disk.home.join("Documents/link")).unwrap();
        disk.repository("Documents/link");
        let linked = disk.worktree("Documents/link", "elsewhere/fix");
        let found = place(folders, &linked, "codex");
        assert_eq!(found, worktree(&disk.path("Documents/link"), &linked));
        std::os::unix::fs::symlink(&inside, disk.home.join("src")).unwrap();
        let found = place(folders, &disk.path("src"), "codex");
        assert_eq!(found, project(&inside));
        assert!(folders.must_not_touch("/Volumes/disk/app"));
        assert!(folders.must_not_touch(&disk.path("documents/app")));
        assert!(!folders.must_not_touch(&disk.path("Documentation/app")));
    }

    fn usage(tokens: i64, cost: f64) -> ProjectTokens {
        ProjectTokens {
            input: tokens,
            cost,
            messages: 1,
            ..Default::default()
        }
    }

    /// The example of issue Nanako0129/syrtis#615: $3 on the main checkout, $2 on
    /// a linked worktree and $1 without a folder are $5 and $1, or $3, $2 and $1
    /// with the worktrees on their own.
    #[test]
    fn the_rows_add_up_to_everything_that_was_used() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let linked = disk.worktree("code/app", "elsewhere/fix-1");
        let name = claude_name(&app);
        disk.transcript(&[&app], &name, "a.jsonl");
        let mut recorded = Recorded::default();
        for (folder, client, provider, model, tokens, cost) in [
            (
                name.as_str(),
                "claude",
                "anthropic",
                "claude-opus-5-6",
                10,
                3.0,
            ),
            (linked.as_str(), "codex", "openai", "gpt-6.2", 30, 1.5),
            (linked.as_str(), "codex", "azure", "gpt-6.2", 20, 0.5),
            ("", "cursor", "cursor", "auto", 5, 1.0),
        ] {
            recorded
                .folders
                .entry(folder.to_string())
                .or_default()
                .entry(client.to_string())
                .or_default()
                .insert(
                    (provider.to_string(), model.to_string()),
                    usage(tokens, cost),
                );
        }
        let split = group(recorded.clone(), &mut disk.folders(), true);
        let rows: Vec<_> = split
            .iter()
            .map(|row| {
                let of = row.worktree_of.as_deref();
                (row.usage.cost, row.name.as_str(), of, row.path.as_deref())
            })
            .collect();
        assert_eq!(
            rows,
            [
                (3.0, "app", None, Some(app.as_str())),
                (2.0, "fix-1", Some("app"), Some(linked.as_str())),
                (1.0, "", None, None)
            ]
        );
        assert!(split.iter().all(|row| row.worktrees == 0));
        let named = [Place::Named("none".into()), Place::None, Place::Temporary];
        let keys: HashSet<_> = named.map(|place| place.describe("").1).into();
        assert_eq!(keys.len(), 3);
        assert_eq!(split[1].key, format!("{app}\n{linked}"));

        let entries = group(recorded, &mut disk.folders(), false);
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|row| row.worktree_of.is_none()));
        let [project, rest] = &entries[..] else {
            unreachable!()
        };
        assert_eq!(project.path.as_deref(), Some(app.as_str()));
        assert_eq!(
            (project.kind, project.name.as_str()),
            (ProjectKind::Project, "app")
        );
        assert_eq!((project.usage.cost, project.usage.messages), (5.0, 3));
        assert_eq!(project.worktrees, 1);
        assert_eq!(project.clients, ["codex", "claude"]);
        let models: Vec<_> = project
            .models
            .iter()
            .map(|model| {
                (
                    model.provider.as_str(),
                    model.usage.total(),
                    model.usage.cost,
                )
            })
            .collect();
        assert_eq!(models, [("anthropic", 10, 3.0), ("openai", 50, 2.0)]);
        assert_eq!((rest.kind, rest.usage.cost), (ProjectKind::None, 1.0));
        assert_eq!(rest.path, None);
    }

    /// Through the scan: Claude's transcripts and a Codex rollout of the same
    /// repository are one row, by both entries, and the range applies.
    #[tokio::test]
    #[serial_test::serial]
    async fn claude_and_codex_sessions_of_one_repository_are_one_row() {
        let disk = Disk::new();
        let app = disk.repository("code/app");
        let linked = disk.worktree("code/app", "elsewhere/fix-1");
        let folder = disk.folder(&format!(".claude/projects/{}", claude_name(&app)));
        let claude = |id: &str, day: &str| {
            serde_json::json!({
                "type": "assistant", "cwd": &app, "timestamp": format!("2026-12-{day}T12:00:00Z"),
                "requestId": id, "message": {"id": id, "model": "claude-opus-5-6",
                    "usage": {"input_tokens": 100, "output_tokens": 10}}
            })
            .to_string()
        };
        fs::write(
            format!("{folder}/a.jsonl"),
            [claude("1", "10"), claude("2", "20")].join("\n") + "\n",
        )
        .unwrap();
        let codex = disk.folder(".codex/sessions/2026/12/20");
        let lines = [
            serde_json::json!({"timestamp": "2026-12-20T12:00:00Z", "type": "session_meta",
                "payload": {"id": "s1", "cwd": &linked}}),
            serde_json::json!({"timestamp": "2026-12-20T12:00:01Z", "type": "turn_context",
                "payload": {"model": "gpt-6.2"}}),
            serde_json::json!({"timestamp": "2026-12-20T12:00:02Z", "type": "event_msg",
                "payload": {"type": "token_count", "info": {
                    "total_token_usage": {"input_tokens": 1000, "output_tokens": 50},
                    "last_token_usage": {"input_tokens": 1000, "output_tokens": 50}}}}),
        ];
        fs::write(
            format!("{codex}/rollout-s1.jsonl"),
            lines.map(|line| line.to_string() + "\n").concat(),
        )
        .unwrap();
        let options = |since: Option<&str>| ReportOptions {
            home_dir: Some(disk.home.to_string_lossy().into_owned()),
            clients: Some(vec!["claude".to_string(), "codex".to_string()]),
            since: since.map(str::to_string),
            ..Default::default()
        };
        let context = ResolvedLocalSourceContext::capture(
            Some(disk.home.clone()),
            false,
            crate::scanner::ScannerSettings::default(),
        )
        .unwrap();
        for (since, input, messages) in [(None, 1200, 3), (Some("2026-12-15"), 1100, 2)] {
            let by_options = get_projects_report(options(since), false).await.unwrap();
            let by_context =
                get_projects_report_with_source_context(&context, options(since), false)
                    .await
                    .unwrap();
            for report in [by_options, by_context] {
                let [entry] = &report.entries[..] else {
                    panic!("{:?}", report.entries)
                };
                assert_eq!(entry.path.as_deref(), Some(app.as_str()));
                assert_eq!((entry.usage.input, entry.usage.messages), (input, messages));
                assert_eq!(entry.worktrees, 1);
                assert_eq!(entry.clients, ["codex", "claude"]);
            }
        }
        for report in [
            get_projects_report(options(None), true).await.unwrap(),
            get_projects_report_with_source_context(&context, options(None), true)
                .await
                .unwrap(),
        ] {
            let paths: BTreeSet<_> = report.entries.iter().map(|row| row.path.clone()).collect();
            assert_eq!(
                paths,
                BTreeSet::from([Some(app.clone()), Some(linked.clone())])
            );
        }
    }
}
