//! Job folders, the single-slot queue and the stage runner.
//!
//! One job is one photo going through the stages. Only one stage process runs
//! at a time on the whole machine, because each needs most of the GPU.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{Notify, broadcast};

use crate::console::runs_in;
use crate::downloads::Downloads;
use crate::manifest::{self, Manifest};
use crate::models::{self, Model, Shelf, UsedModel};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Pending,
    Queued,
    Running,
    Done,
    /// Stopped on purpose so the user can look at a result before going on.
    Review,
    Failed,
    Cancelled,
}

impl Status {
    pub fn is_active(self) -> bool {
        matches!(self, Status::Queued | Status::Running)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageState {
    pub status: Status,
    #[serde(default)]
    pub fraction: Option<f64>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub started: Option<u64>,
    #[serde(default)]
    pub seconds: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub outputs: BTreeMap<String, String>,
    /// The stage was switched off and did nothing.
    #[serde(default)]
    pub skipped: bool,
    /// What the user should know about the result: a doubt, or why a stage that was switched on did nothing.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// The models that made the result, with what their licences allow.
    #[serde(default)]
    pub models: Vec<UsedModel>,
    /// Kept from the version before, because nothing it depends on had changed.
    #[serde(default)]
    pub reused: bool,
}

impl StageState {
    fn new(status: Status) -> Self {
        StageState { status, fraction: None, message: None, started: None, seconds: None, error: None, outputs: BTreeMap::new(), skipped: false, warnings: Vec::new(), models: Vec::new(), reused: false }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub name: String,
    pub created: u64,
    pub status: Status,
    /// Stop after the rough shape and wait for the user's go-ahead.
    #[serde(default)]
    pub review: bool,
    /// Settings per stage, as supplied by the user (defaults are not stored).
    #[serde(default)]
    pub params: Map<String, Value>,
    #[serde(default)]
    pub stages: BTreeMap<String, StageState>,
    /// Set while the job waits in the queue, so that a restart can put it back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting: Option<Waiting>,
    /// What the job had made before its stages were last run again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous: Option<Previous>,
}

/// A job's place in the queue, and how to undo the request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Waiting {
    /// First stage to run; none means all of them.
    from: Option<String>,
    resume: bool,
    /// Milliseconds since 1970: the order of the queue.
    at: u64,
    was: Status,
    /// The settings from before the request, if it changed them.
    params: Option<Map<String, Value>>,
}

/// The version of a job from before a rerun. The folders of its stages, from `from` on, lie in `<job>/previous`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Previous {
    pub from: String,
    pub status: Status,
    pub params: Map<String, Value>,
    pub stages: BTreeMap<String, StageState>,
}

/// Folder inside a job that holds the version from before the last rerun.
const PREVIOUS: &str = "previous";
/// Extras made from the finished model. They do not count when two versions are compared for how far they got.
const EXTRAS: [&str; 2] = ["parts", EXPORT];
/// Takes seconds and changes no model, so running it again keeps no earlier version.
const EXPORT: &str = "export";

/// Why a stage that failed is run once more, and how long after: a fault of the moment, not one that would come again.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Again {
    /// The stage or a program it started died, or the graphics card failed it.
    Crashed,
    /// Another program had the graphics card. The one that ran just before may still be letting go of it.
    GpuBusy,
}

impl Again {
    /// What a stage says of its own failure: an `error` event with a reason (stages/stagelib.py).
    fn from_event(event: &Map<String, Value>) -> Option<Again> {
        match (event.get("event")?.as_str()?, event.get("reason")?.as_str()?) {
            ("error", "crashed") => Some(Again::Crashed),
            ("error", "gpu_busy") => Some(Again::GpuBusy),
            _ => None,
        }
    }

    /// Ended by a signal that means a crash or too much memory, seen as such or in the way a shell passes it on.
    /// Being asked to stop (SIGTERM, SIGINT, SIGHUP) is not a crash.
    fn from_exit(exit: &std::process::ExitStatus) -> Option<Again> {
        use std::os::unix::process::ExitStatusExt;
        let signal = exit.signal().or_else(|| exit.code().filter(|c| *c > 128).map(|c| c - 128))?;
        // SIGILL, SIGTRAP, SIGABRT, SIGBUS, SIGFPE, SIGKILL and SIGSEGV on Linux.
        [4, 5, 6, 7, 8, 9, 11].contains(&signal).then_some(Again::Crashed)
    }

    fn after(self) -> Duration {
        match self {
            _ if cfg!(test) => Duration::from_millis(300),
            Again::Crashed => Duration::from_secs(5),
            Again::GpuBusy => Duration::from_secs(20),
        }
    }

    fn message(self) -> &'static str {
        match self {
            Again::Crashed => "This step crashed, so it is run once more",
            Again::GpuBusy => "Another program is using the graphics card; one more try in a moment",
        }
    }
}

/// One turn of a job in the queue.
#[derive(Debug, Clone)]
struct Turn {
    id: String,
    steps: Vec<Step>,
    /// First stage that is run again: an index into the manifests.
    start: usize,
    /// A stage that was waiting for review and stays as it is.
    kept: Option<String>,
    resume: bool,
}

/// One stage run. `force` overrides a setting for this run only; `pause`
/// means the job stops for review after it.
#[derive(Debug, Clone)]
struct Step {
    stage: String,
    force: Option<(String, Value)>,
    pause: bool,
}

struct Cancel {
    flag: AtomicBool,
    notify: Notify,
}

struct Inner {
    jobs: BTreeMap<String, Job>,
    queue: VecDeque<Turn>,
    running: Option<(String, Arc<Cancel>)>,
}

pub struct Hub {
    pub root: PathBuf,
    pub manifests: Vec<Manifest>,
    pub models: Vec<Model>,
    pub presets: Vec<manifest::Preset>,
    /// Job folders whose job.json could not be read; they are left alone and not shown.
    pub unreadable: Vec<String>,
    /// Held for as long as this process lives, so two never run jobs at once.
    _lock: std::fs::File,
    inner: Mutex<Inner>,
    wake: Notify,
    events: broadcast::Sender<String>,
    /// Models being fetched for the page.
    pub downloads: Downloads,
    /// Held while a job runs, and while a setup script changes the programs that jobs use.
    pub programs: tokio::sync::Mutex<()>,
    /// Answers clicks on a finished model.
    pub picker: crate::pick::Picker,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn random_hex(bytes: usize) -> std::io::Result<String> {
    use std::io::Read;
    let mut buf = vec![0u8; bytes];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut buf)?;
    Ok(buf.iter().map(|b| format!("{b:02x}")).collect())
}

/// A fresh secret for the browser session.
pub fn new_token() -> std::io::Result<String> {
    random_hex(32)
}

/// Image type from the first bytes of a file. Only these are accepted as photos.
pub fn sniff_image(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if head.starts_with(b"\xff\xd8\xff") {
        Some("jpg")
    } else if head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        Some("webp")
    } else {
        None
    }
}

/// Mesh type from the file name, cross-checked with the content where possible.
pub fn sniff_mesh(file_name: &str, head: &[u8]) -> Option<&'static str> {
    let lower = file_name.to_ascii_lowercase();
    if lower.ends_with(".glb") {
        head.starts_with(b"glTF").then_some("glb")
    } else if lower.ends_with(".ply") {
        head.starts_with(b"ply").then_some("ply")
    } else if lower.ends_with(".obj") {
        (!head.contains(&0)).then_some("obj")
    } else {
        None
    }
}

/// Extra photos of the object's other sides, used by the texture stage.
pub const VIEWS: [&str; 5] = ["view_right", "view_back", "view_left", "view_top", "view_bottom"];

/// Stage settings that name the picture a job is built from.
const IMAGE_WIRING: [(&str, &str); 5] = [("pose", "image"), ("cutout", "image"), ("enhance", "image"), ("geometry", "image"), ("texture", "image")];

/// Where the concept stage writes the picture it draws from a description.
pub const CONCEPT_IMAGE: &str = "concept/image.png";

/// Longest description accepted, in characters.
pub const PROMPT_MAX_CHARS: usize = 2000;

/// A description for the concept stage: trimmed, spaces evened out, line breaks
/// kept, other control characters dropped. Refused when empty or too long.
pub fn clean_prompt(text: &str) -> Result<String, String> {
    let kept: String = text.chars().map(|c| if c == '\t' || c == '\r' { ' ' } else { c }).filter(|c| *c == '\n' || !c.is_control()).collect();
    let lines: Vec<String> = kept.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect();
    let text = lines.join("\n").trim().to_string();
    if text.is_empty() {
        return Err("The description is empty.".into());
    }
    if text.chars().count() > PROMPT_MAX_CHARS {
        return Err(format!("The description is longer than {PROMPT_MAX_CHARS} characters."));
    }
    Ok(text)
}

/// A job name from a description: its first line, at most 80 characters.
pub fn name_from_prompt(prompt: &str) -> String {
    let first = prompt.lines().next().unwrap_or("").trim();
    let name: String = first.chars().take(80).collect();
    if name.is_empty() { "Untitled".into() } else { name }
}

/// The kinds of file a job can be given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upload {
    Image,
    ClayImage,
    CoarseMesh,
    /// One of `VIEWS`.
    View(&'static str),
}

impl Upload {
    pub fn from_field(name: &str) -> Option<Upload> {
        match name {
            "image" => Some(Upload::Image),
            "clay_image" => Some(Upload::ClayImage),
            "coarse_mesh" => Some(Upload::CoarseMesh),
            other => VIEWS.iter().find(|v| **v == other).map(|v| Upload::View(v)),
        }
    }

    pub fn max_bytes(self) -> u64 {
        match self {
            Upload::CoarseMesh => 512 * 1024 * 1024,
            _ => 64 * 1024 * 1024,
        }
    }

    /// Path inside the job folder for this upload, or None when the content is not accepted.
    pub fn target(self, file_name: &str, head: &[u8]) -> Option<String> {
        match self {
            Upload::Image => sniff_image(head).map(|e| format!("input/image.{e}")),
            Upload::ClayImage => sniff_image(head).map(|e| format!("input/clay.{e}")),
            Upload::CoarseMesh => sniff_mesh(file_name, head).map(|e| format!("input/coarse.{e}")),
            Upload::View(view) => sniff_image(head).map(|e| format!("input/{view}.{e}")),
        }
    }

    /// Stage settings that must point at this upload.
    fn wiring(self) -> Vec<(&'static str, &'static str)> {
        match self {
            Upload::Image => IMAGE_WIRING.to_vec(),
            Upload::ClayImage => vec![("geometry", "clay_image")],
            Upload::CoarseMesh => vec![("geometry", "coarse_mesh")],
            Upload::View(view) => vec![("texture", view)],
        }
    }
}

impl Hub {
    pub fn open(root: PathBuf) -> Result<Arc<Hub>, String> {
        let manifests = manifest::load_all(&root)?;
        let models = models::load(&root)?;
        let presets = manifest::load_presets(&root, &manifests)?;
        let jobs_dir = root.join("jobs");
        std::fs::create_dir_all(&jobs_dir).map_err(|e| format!("{}: {e}", jobs_dir.display()))?;
        // One Anazurie at a time: a second one would run its own queue and
        // fight the first for the graphics card.
        let lock_path = jobs_dir.join(".lock");
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(|e| format!("{}: {e}", lock_path.display()))?;
        if lock.try_lock().is_err() {
            return Err("Anazurie is already running here (the page's server, or another command). \
                        Use the page, or stop the other one first."
                .into());
        }
        let (mut jobs, mut unreadable, mut interrupted) = (BTreeMap::new(), Vec::new(), Vec::new());
        for entry in std::fs::read_dir(&jobs_dir).map_err(|e| e.to_string())?.flatten() {
            let file = entry.path().join("job.json");
            let Ok(text) = std::fs::read_to_string(&file) else { continue };
            let Ok(mut job) = serde_json::from_str::<Job>(&text) else {
                unreadable.push(entry.file_name().to_string_lossy().into_owned());
                continue;
            };
            if entry.file_name().to_str() != Some(job.id.as_str()) || !manifest::is_safe_name(&job.id) {
                continue;
            }
            // Nothing survives a restart of the server: whatever was running is gone.
            // A job that was only waiting keeps its place (see `requeue_waiting`).
            if job.status == Status::Running || (job.status == Status::Queued && job.waiting.is_none()) {
                job.status = Status::Failed;
                interrupted.push(format!("studio-{}-*.scope", job.id));
                for state in job.stages.values_mut() {
                    if state.status == Status::Running {
                        state.status = Status::Failed;
                        state.error = Some("Interrupted: the server was stopped while this was running.".into());
                    } else if state.status == Status::Queued {
                        state.status = Status::Cancelled;
                    }
                }
            }
            // Jobs from before 2026-12-20 did not note their models.
            for m in &manifests {
                let Some(state) = job.stages.get_mut(&m.name).filter(|s| s.status == Status::Done && !s.skipped && s.models.is_empty()) else { continue };
                let read = |name: &str| std::fs::read(entry.path().join(&m.name).join(name)).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
                if let (Some(params), Some(result)) = (read("params.json"), read("result.json")) {
                    state.models = models::used(&models, m, &params, &result);
                }
            }
            jobs.insert(job.id.clone(), job);
        }
        let (events, _) = broadcast::channel(256);
        let hub = Hub {
            root,
            manifests,
            models,
            presets,
            unreadable,
            _lock: lock,
            inner: Mutex::new(Inner { jobs, queue: VecDeque::new(), running: None }),
            wake: Notify::new(),
            events,
            downloads: Downloads::default(),
            programs: tokio::sync::Mutex::new(()),
            picker: Default::default(),
        };
        // The programs of a step outlive a server that was killed, and would keep the graphics card.
        if !interrupted.is_empty() {
            let _ = std::process::Command::new("systemctl")
                .args(["--user", "kill", "--signal", "SIGKILL"])
                .args(interrupted)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        let ids: Vec<String> = hub.lock().jobs.keys().cloned().collect();
        for id in ids {
            hub.update(&id, |_| {});
        }
        Ok(Arc::new(hub))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn manifest(&self, name: &str) -> Option<&Manifest> {
        self.manifests.iter().find(|m| m.name == name)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<String> {
        self.events.subscribe()
    }

    pub fn list(&self) -> Vec<Job> {
        let mut jobs: Vec<Job> = self.lock().jobs.values().cloned().collect();
        jobs.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        jobs
    }

    pub fn get(&self, id: &str) -> Option<Job> {
        self.lock().jobs.get(id).cloned()
    }

    /// Folder of a known job. Unknown ids get nothing, so an id can never be used as a path.
    pub fn job_dir(&self, id: &str) -> Option<PathBuf> {
        self.lock().jobs.contains_key(id).then(|| self.root.join("jobs").join(id))
    }

    /// Change a job, save it to `job.json` and tell every listener.
    fn update(&self, id: &str, change: impl FnOnce(&mut Job)) {
        // Saved while the lock is held, so an older state can never be written over a newer one.
        let mut inner = self.lock();
        let Some(job) = inner.jobs.get_mut(id) else { return };
        change(job);
        let snapshot = &*job;
        let Ok(text) = serde_json::to_string_pretty(snapshot) else { return };
        let dir = self.root.join("jobs").join(id);
        let tmp = dir.join("job.json.tmp");
        if std::fs::write(&tmp, &text).is_ok() {
            let _ = std::fs::rename(&tmp, dir.join("job.json"));
        }
        if let Ok(line) = serde_json::to_string(snapshot) {
            let _ = self.events.send(line);
        }
    }

    /// Validate settings for all stages: `{"geometry": {...}, "texture": {...}}`.
    pub fn validate_params(&self, given: &Value) -> Result<Map<String, Value>, String> {
        let mut out = Map::new();
        let Some(by_stage) = given.as_object() else {
            return if given.is_null() { Ok(out) } else { Err("settings must be an object keyed by stage".into()) };
        };
        for (stage, settings) in by_stage {
            let m = self.manifest(stage).ok_or_else(|| format!("unknown stage {stage:?}"))?;
            let settings = settings.as_object().ok_or_else(|| format!("{stage}: settings must be an object"))?;
            out.insert(stage.clone(), Value::Object(m.validate(settings)?));
        }
        Ok(out)
    }

    /// Make an empty job folder and return its id and path.
    pub fn new_job_dir(&self) -> Result<(String, PathBuf), String> {
        let id = format!("{:08x}-{}", now(), random_hex(3).map_err(|e| e.to_string())?);
        let dir = self.root.join("jobs").join(&id);
        std::fs::create_dir_all(dir.join("input")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(dir.join("logs")).map_err(|e| e.to_string())?;
        Ok((id, dir))
    }

    /// Copy a local file into a new job's input folder (command-line use).
    pub fn import_file(&self, dir: &Path, kind: Upload, source: &Path) -> Result<String, String> {
        use std::io::Read;
        let meta = std::fs::metadata(source).map_err(|e| format!("{}: {e}", source.display()))?;
        if !meta.is_file() || meta.len() > kind.max_bytes() {
            return Err(format!("{}: not a file, or larger than allowed", source.display()));
        }
        let mut head = [0u8; 16];
        let n = std::fs::File::open(source).and_then(|mut f| f.read(&mut head)).map_err(|e| e.to_string())?;
        let name = source.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let rel = kind
            .target(name, &head[..n])
            .ok_or_else(|| format!("{}: not an accepted file type", source.display()))?;
        std::fs::copy(source, dir.join(&rel)).map_err(|e| e.to_string())?;
        Ok(rel)
    }

    /// True when jobs can be started from a description (the concept stage is installed).
    pub fn takes_prompts(&self) -> bool {
        self.manifest("concept").is_some_and(|m| m.setting("prompt").is_some() && m.setting("enabled").is_some())
    }

    /// Record a job whose folder and input files are in place. With `prompt`
    /// (already passed through [`clean_prompt`]) the concept stage draws the
    /// picture and every stage that reads the photo reads that picture instead.
    pub fn register(&self, id: &str, name: &str, mut params: Map<String, Value>, uploads: &[(Upload, String)], prompt: Option<&str>, review: bool) -> Job {
        let mut set = |stage: &str, key: &str, value: Value| {
            if self.manifest(stage).is_some_and(|m| m.setting(key).is_some()) {
                let entry = params.entry(stage.to_string()).or_insert_with(|| Value::Object(Map::new()));
                if let Some(obj) = entry.as_object_mut() {
                    obj.insert(key.to_string(), value);
                }
            }
        };
        for (kind, rel) in uploads {
            for (stage, key) in kind.wiring() {
                set(stage, key, Value::String(rel.clone()));
            }
        }
        if let Some(prompt) = prompt {
            set("concept", "enabled", Value::Bool(true));
            set("concept", "prompt", Value::String(prompt.to_string()));
            for (stage, key) in IMAGE_WIRING {
                set(stage, key, Value::String(CONCEPT_IMAGE.into()));
            }
        }
        let job = Job {
            id: id.to_string(),
            name: name.to_string(),
            created: now(),
            status: Status::Pending,
            review,
            params,
            stages: self.manifests.iter().map(|m| (m.name.clone(), StageState::new(Status::Pending))).collect(),
            waiting: None,
            previous: None,
        };
        self.lock().jobs.insert(id.to_string(), job.clone());
        self.update(id, |_| {});
        job
    }

    /// Replace the settings of one stage of an existing job.
    pub fn set_params(&self, id: &str, stage: &str, settings: &Map<String, Value>) -> Result<(), String> {
        let m = self.manifest(stage).ok_or_else(|| format!("unknown stage {stage:?}"))?;
        let mut checked = m.validate(settings)?;
        let job = self.get(id).ok_or("no such job")?;
        if job.status.is_active() {
            return Err("the job is running; cancel it first".into());
        }
        // Keep the wiring to uploaded files, and the description a job was
        // started from, unless the caller replaces them.
        if let Some(old) = job.params.get(stage).and_then(Value::as_object) {
            let from_creation = |key: &str| stage == "concept" && (key == "prompt" || key == "enabled");
            for spec in m.settings.iter().filter(|s| s.kind == "path" || from_creation(&s.key)) {
                if let (Some(v), false) = (old.get(&spec.key), checked.contains_key(&spec.key)) {
                    checked.insert(spec.key.clone(), v.clone());
                }
            }
        }
        self.update(id, |j| {
            j.params.insert(stage.to_string(), Value::Object(checked));
        });
        Ok(())
    }

    /// The weapon files that a job, its kept version or the version it goes back to on Cancel names.
    pub fn weapons(&self, id: &str) -> Vec<String> {
        let Some(job) = self.get(id) else { return Vec::new() };
        let all = [Some(&job.params), job.previous.as_ref().map(|p| &p.params), job.waiting.as_ref().and_then(|w| w.params.as_ref())];
        all.into_iter().flatten().filter_map(|p| Some(p.get("rig")?.get("weapon")?.as_str()?.to_string())).collect()
    }

    /// Queue a job: all stages, or the stages from `from` onward. With `resume`,
    /// the job goes on from the pause it is waiting at instead of pausing there again.
    pub fn enqueue(&self, id: &str, from: Option<&str>, resume: bool) -> Result<(), String> {
        self.enqueue_at(id, from, resume, false, None)
    }

    /// Run a job again from a stage on, with new settings for the stages in `changes`.
    pub fn rerun(&self, id: &str, from: &str, changes: &Map<String, Value>) -> Result<(), String> {
        let before = self.get(id).ok_or("no such job")?.params;
        let queued = changes
            .iter()
            .try_for_each(|(stage, settings)| {
                self.set_params(id, stage, settings.as_object().ok_or_else(|| format!("{stage}: settings must be an object"))?)
            })
            .and_then(|()| self.enqueue_at(id, Some(from), false, false, Some(before.clone())));
        if queued.is_err() && self.get(id).is_some_and(|j| !j.status.is_active()) {
            self.update(id, |j| j.params = before);
        }
        queued
    }

    /// Put the jobs that were waiting when the server stopped back in the queue, in their old order.
    pub fn requeue_waiting(&self) {
        let mut waiting: Vec<(String, Waiting)> =
            self.lock().jobs.values().filter(|j| j.status == Status::Queued).filter_map(|j| Some((j.id.clone(), j.waiting.clone()?))).collect();
        waiting.sort_by_key(|(_, w)| w.at);
        for (id, w) in waiting {
            if let Some(job) = self.lock().jobs.get_mut(&id) {
                job.status = w.was;
            }
            if let Err(why) = self.enqueue_at(&id, w.from.as_deref(), w.resume, false, w.params.clone()) {
                self.update(&id, |j| {
                    if !j.stages.values().any(|s| s.status == Status::Queued) {
                        // Its results are all there: it is as it was, and says why it did not run again.
                        j.waiting = None;
                        j.params = w.params.unwrap_or_else(|| std::mem::take(&mut j.params));
                        let first = w.from.as_ref().and_then(|name| j.stages.get_mut(name));
                        if let Some(s) = first {
                            s.warnings.push(format!("It could not run again after the restart: {why}"));
                        }
                        return;
                    }
                    j.status = Status::Failed;
                    j.waiting = None;
                    if let Some(s) = j.stages.values_mut().find(|s| s.status == Status::Queued) {
                        s.status = Status::Failed;
                        s.error = Some(why);
                    }
                    for s in j.stages.values_mut().filter(|s| s.status == Status::Queued) {
                        s.status = Status::Cancelled;
                    }
                });
            }
        }
    }

    fn enqueue_at(&self, id: &str, from: Option<&str>, resume: bool, front: bool, before: Option<Map<String, Value>>) -> Result<(), String> {
        let asked_to_resume = resume;
        let mut start = match from {
            None => 0,
            Some(name) => self.manifests.iter().position(|m| m.name == name).ok_or_else(|| format!("unknown stage {name:?}"))?,
        };
        // Said now rather than minutes into the job.
        if let Some(job) = self.get(id) {
            let shelf = Shelf::open(&self.root, &self.models);
            for m in self.manifests[start..].iter().filter(|m| runs_in(&job, m)) {
                let given = job.params.get(&m.name).and_then(Value::as_object).cloned().unwrap_or_default();
                shelf.resolve(m, &given)?;
                self.has_inputs(&job, m, start)?;
            }
        }
        let mut resume = resume;
        // A pause that comes after a finished stage: that stage stays as it is.
        let mut kept: Option<String> = None;
        if resume && self.manifests[start].pause.as_ref().is_some_and(|p| p.setting.is_none()) {
            kept = Some(self.manifests[start].name.clone());
            start += 1;
            resume = false;
        }
        {
            // Checked and queued under one lock, so two requests at once cannot queue a job twice.
            let mut guard = self.lock();
            let inner = &mut *guard;
            let job = inner.jobs.get_mut(id).ok_or("no such job")?;
            if job.status.is_active() {
                return Err("the job is already queued or running".into());
            }
            let mut steps = Vec::new();
            for (i, m) in self.manifests[start..].iter().enumerate() {
                let step = |force: Option<(String, Value)>, pause: bool| Step { stage: m.name.clone(), force, pause };
                match &m.pause {
                    Some(p) if job.review && !(resume && i == 0) => {
                        steps.push(step(p.force(true), true));
                        break;
                    }
                    Some(p) if job.review => steps.push(step(p.force(false), false)),
                    _ => steps.push(step(None, false)),
                }
            }
            job.waiting = Some(Waiting { from: from.map(String::from), resume: asked_to_resume, at: now_ms(), was: job.status, params: before });
            job.status = Status::Queued;
            // Results there already stay as they are until the job's turn comes.
            for step in &steps {
                let state = job.stages.entry(step.stage.clone()).or_insert_with(|| StageState::new(Status::Pending));
                if matches!(state.status, Status::Pending | Status::Cancelled) {
                    *state = StageState::new(Status::Queued);
                }
            }
            let turn = Turn { id: id.to_string(), steps, start, kept, resume: asked_to_resume };
            if front {
                inner.queue.push_front(turn);
            } else {
                inner.queue.push_back(turn);
            }
        }
        self.update(id, |_| {});
        self.wake.notify_one();
        Ok(())
    }

    /// Whether the files a stage reads from stages before the rerun's start are still there; Free space deletes the large ones.
    fn has_inputs(&self, job: &Job, m: &Manifest, start: usize) -> Result<(), String> {
        let dir = self.root.join("jobs").join(&job.id);
        for input in &m.inputs {
            let (Some(from), Some(output)) = (&input.from, &input.output) else { continue };
            let Some(source) = self.manifests[..start].iter().find(|s| s.name == *from) else { continue };
            let Some(state) = job.stages.get(from).filter(|s| s.status == Status::Done && !s.skipped) else { continue };
            let gone = match state.outputs.get(output) {
                Some(rel) => !dir.join(rel).is_file(),
                None => source.is_bulky(output),
            };
            if gone {
                let maker = self.manifests.iter().find(|s| state.outputs.get(output).is_some_and(|rel| Path::new(rel).starts_with(&s.name))).unwrap_or(source);
                return Err(format!("{} needs a file that Free space deleted. Run the job again from {} to make it anew", m.title, maker.title));
            }
        }
        Ok(())
    }

    /// Go on with a job that is waiting for review.
    pub fn resume(&self, id: &str) -> Result<(), String> {
        self.resume_at(id, false)
    }

    fn resume_at(&self, id: &str, front: bool) -> Result<(), String> {
        let job = self.get(id).ok_or("no such job")?;
        let stage = self
            .manifests
            .iter()
            .find(|m| job.stages.get(&m.name).is_some_and(|s| s.status == Status::Review))
            .ok_or("the job is not waiting for review")?;
        self.enqueue_at(id, Some(&stage.name), true, front, None)
    }

    /// Give a job a new name.
    pub fn rename(&self, id: &str, name: &str) -> Result<(), String> {
        let name: String = name.trim().chars().filter(|c| !c.is_control()).take(80).collect();
        if name.is_empty() {
            return Err("a name cannot be empty".into());
        }
        if self.get(id).is_none() {
            return Err("no such job".into());
        }
        self.update(id, |j| j.name = name);
        Ok(())
    }

    /// Free space: delete a finished job's bulky outputs (the ones a stage
    /// rebuilds when run again). Returns the bytes freed.
    pub fn slim(&self, id: &str) -> Result<u64, String> {
        let job = self.get(id).ok_or("no such job")?;
        if job.status.is_active() || job.status == Status::Review {
            return Err("the job is still in progress".into());
        }
        let dir = self.root.join("jobs").join(id);
        let mut freed = 0;
        let mut gone: Vec<(String, String)> = Vec::new();
        for m in &self.manifests {
            let Some(state) = job.stages.get(&m.name) else { continue };
            for (key, rel) in &state.outputs {
                // Only files the stage itself wrote; never an uploaded input.
                let own = Path::new(rel).starts_with(&m.name) && manifest::is_safe_relative(Path::new(rel));
                if !own || !m.is_bulky(key) {
                    continue;
                }
                let path = dir.join(rel);
                if let Ok(meta) = std::fs::symlink_metadata(&path)
                    && meta.is_file()
                    && std::fs::remove_file(&path).is_ok()
                {
                    freed += meta.len();
                }
                gone.push((m.name.clone(), key.clone()));
            }
        }
        if job.previous.is_some() {
            let old = dir.join(PREVIOUS);
            let bytes = folder_size(&old);
            if std::fs::remove_dir_all(&old).is_ok() {
                freed += bytes;
            }
        }
        if !gone.is_empty() || job.previous.is_some() {
            self.update(id, |j| {
                j.previous = None;
                for (stage, key) in &gone {
                    if let Some(s) = j.stages.get_mut(stage) {
                        s.outputs.remove(key);
                    }
                }
            });
        }
        Ok(freed)
    }

    /// Bytes used by each job folder, and bytes free on the disk they are on.
    pub fn disk(&self) -> (BTreeMap<String, u64>, Option<u64>) {
        let jobs_dir = self.root.join("jobs");
        let ids: Vec<String> = self.lock().jobs.keys().cloned().collect();
        let used = ids.into_iter().map(|id| { let bytes = folder_size(&jobs_dir.join(&id)); (id, bytes) }).collect();
        (used, crate::sysinfo::free_space(&jobs_dir))
    }

    pub fn cancel(&self, id: &str) -> Result<(), String> {
        let was_queued = {
            let mut inner = self.lock();
            if !inner.jobs.contains_key(id) {
                return Err("no such job".into());
            }
            let before = inner.queue.len();
            inner.queue.retain(|turn| turn.id != id);
            if let Some((running, cancel)) = &inner.running
                && running == id {
                    cancel.flag.store(true, Ordering::SeqCst);
                    cancel.notify.notify_one();
                    return Ok(());
                }
            inner.queue.len() != before || inner.jobs.get(id).is_some_and(|j| j.status == Status::Queued)
        };
        if !was_queued {
            return Err("the job is not queued or running".into());
        }
        self.update(id, |j| {
            j.status = Status::Cancelled;
            // Nothing was touched yet: a job that had results is as it was before it was asked to run again.
            if let Some(w) = j.waiting.take() {
                if w.was != Status::Pending {
                    j.status = w.was;
                }
                if let Some(params) = w.params {
                    j.params = params;
                }
            }
            for s in j.stages.values_mut().filter(|s| s.status == Status::Queued) {
                s.status = Status::Cancelled;
            }
        });
        Ok(())
    }

    /// Clear the way for a rerun. The results from the first stage on move to the job's `previous` folder, unless the
    /// version kept there got further than this one. Returns whether they were kept.
    fn set_aside(&self, turn: &Turn) -> Result<bool, String> {
        let job = self.get(&turn.id).ok_or("no such job")?;
        let dir = self.root.join("jobs").join(&turn.id);
        let names: Vec<&String> = self.manifests[turn.start..].iter().map(|m| &m.name).collect();
        let made = names.iter().any(|n| job.stages.get(*n).is_some_and(|s| !s.outputs.is_empty()));
        let only_export = names.first().is_none_or(|n| *n == EXPORT);
        let further = job.previous.as_ref().is_some_and(|old| {
            let unchanged = job.stages.iter().filter(|(n, _)| !old.stages.contains_key(*n));
            progress_of(unchanged.chain(old.stages.iter())) > progress_of(job.stages.iter())
        });
        if turn.resume || only_export || !made || further {
            // A stage trusts any result.json it finds, so none from an earlier run may stay.
            for name in names {
                let _ = std::fs::remove_file(dir.join(name).join("result.json"));
            }
            return Ok(false);
        }
        let old = dir.join(PREVIOUS);
        let failed = |e: std::io::Error| format!("could not set the earlier results aside: {e}");
        match std::fs::remove_dir_all(&old) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(failed(e)),
            _ => std::fs::create_dir_all(&old).map_err(failed)?,
        }
        let mut moved: Vec<&String> = Vec::new();
        for name in names {
            match std::fs::rename(dir.join(name), old.join(name)) {
                Ok(()) => moved.push(name),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    for name in moved {
                        let _ = std::fs::rename(old.join(name), dir.join(name));
                    }
                    self.update(&turn.id, |j| j.previous = None);
                    return Err(failed(e));
                }
            }
        }
        let names: Vec<String> = self.manifests[turn.start..].iter().map(|m| m.name.clone()).collect();
        self.update(&turn.id, |j| {
            let (status, params) = match &j.waiting {
                Some(w) => (w.was, w.params.clone().unwrap_or_else(|| j.params.clone())),
                None => (Status::Done, j.params.clone()),
            };
            let stages = names.iter().filter_map(|n| Some((n.clone(), j.stages.get(n)?.clone()))).collect();
            j.previous = Some(Previous { from: names[0].clone(), status, params, stages });
        });
        Ok(true)
    }

    /// Take a stage's result over from the version just set aside, when its settings and the files it reads are the same.
    /// Returns false when it has to run.
    fn keep_unchanged(&self, id: &str, m: &Manifest) -> bool {
        let Some(job) = self.get(id) else { return false };
        let Some(old) = job.previous.as_ref().and_then(|p| p.stages.get(&m.name)) else { return false };
        if old.status != Status::Done || old.skipped || old.outputs.is_empty() {
            return false;
        }
        let dir = self.root.join("jobs").join(id);
        let before = dir.join(PREVIOUS);
        if !old.outputs.values().all(|rel| before.join(rel).is_file()) {
            return false;
        }
        let given = job.params.get(&m.name).and_then(Value::as_object).cloned().unwrap_or_default();
        let Ok(params) = Shelf::open(&self.root, &self.models).resolve(m, &given) else { return false };
        let then = std::fs::read(before.join(&m.name).join("params.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
        if then != Some(Value::Object(params)) {
            return false;
        }
        for input in &m.inputs {
            let (Some(from), Some(output)) = (&input.from, &input.output) else { return false };
            // A stage from before the rerun's start is not among those set aside, so its files are the same.
            let Some(was) = job.previous.as_ref().and_then(|p| p.stages.get(from)) else { continue };
            let is = job.stages.get(from).filter(|s| s.status == Status::Done);
            let (Some(was), Some(is)) = (was.outputs.get(output), is.and_then(|s| s.outputs.get(output))) else { return false };
            if !same_file(&before.join(was), &dir.join(is)) {
                return false;
            }
        }
        let target = dir.join(&m.name);
        if copy_folder(&before.join(&m.name), &target).is_err() {
            let _ = std::fs::remove_dir_all(&target);
            return false;
        }
        let state = StageState { reused: true, seconds: Some(0.0), ..old.clone() };
        self.update(id, |j| {
            j.stages.insert(m.name.clone(), state);
        });
        true
    }

    /// Exchange the job's results with the version from before its last rerun. Doing it twice changes nothing.
    pub fn swap_previous(&self, id: &str) -> Result<(), String> {
        if self.get(id).ok_or("no such job")?.status.is_active() {
            return Err("the job is running; cancel it first".into());
        }
        self.exchange(id)
    }

    fn exchange(&self, id: &str) -> Result<(), String> {
        let job = self.get(id).ok_or("no such job")?;
        let previous = job.previous.ok_or("this job has no earlier version")?;
        let start = self.manifests.iter().position(|m| m.name == previous.from).ok_or("the stage it began with no longer exists")?;
        let names: Vec<&String> = self.manifests[start..].iter().map(|m| &m.name).collect();
        let dir = self.root.join("jobs").join(id);
        let (old, between) = (dir.join(PREVIOUS), dir.join("previous.tmp"));
        let _ = std::fs::remove_dir_all(&between);
        let go = || -> std::io::Result<()> {
            let shift = |from: &Path, to: &Path| {
                std::fs::create_dir_all(to)?;
                names.iter().try_for_each(|n| match std::fs::rename(from.join(n), to.join(n)) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                    _ => Ok(()),
                })
            };
            shift(&dir, &between)?;
            shift(&old, &dir)?;
            shift(&between, &old)?;
            std::fs::remove_dir(&between)
        };
        go().map_err(|e| format!("could not bring the earlier results back: {e}"))?;
        self.update(id, |j| {
            let Some(old) = j.previous.take() else { return };
            let mut now = BTreeMap::new();
            for name in &names {
                let back = old.stages.get(*name).cloned().unwrap_or_else(|| StageState::new(Status::Pending));
                if let Some(state) = j.stages.insert((*name).clone(), back) {
                    now.insert((*name).clone(), state);
                }
            }
            let params = std::mem::replace(&mut j.params, old.params);
            let status = std::mem::replace(&mut j.status, old.status);
            j.previous = Some(Previous { from: old.from, status, params, stages: now });
        });
        Ok(())
    }

    /// Remove a finished job and its folder.
    pub fn delete(&self, id: &str) -> Result<(), String> {
        {
            let mut inner = self.lock();
            let job = inner.jobs.get(id).ok_or("no such job")?;
            if job.status.is_active() {
                return Err("the job is running; cancel it first".into());
            }
            inner.jobs.remove(id);
        }
        let dir = self.root.join("jobs").join(id);
        std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let _ = self.events.send(serde_json::json!({"deleted": id}).to_string());
        Ok(())
    }

    /// Start the worker that runs queued jobs one at a time.
    pub fn spawn_worker(self: &Arc<Self>) {
        let hub = self.clone();
        tokio::spawn(async move {
            loop {
                if hub.queue_len() == 0 {
                    hub.wake.notified().await;
                    continue;
                }
                // The job stays in the queue, and can be cancelled, while a setup script is busy.
                let _programs = hub.programs.lock().await;
                let next = {
                    let mut inner = hub.lock();
                    let next = inner.queue.pop_front();
                    if let Some(Turn { id, .. }) = &next {
                        let cancel = Arc::new(Cancel { flag: AtomicBool::new(false), notify: Notify::new() });
                        inner.running = Some((id.clone(), cancel));
                    }
                    next
                };
                if let Some(turn) = next {
                    hub.picker.close().await; // the job may need the whole graphics card
                    hub.run_job(&turn).await;
                    hub.lock().running = None;
                }
            }
        });
    }

    /// Stop whatever is running (used when the server shuts down).
    pub fn cancel_all(&self) {
        let mut inner = self.lock();
        inner.queue.clear();
        if let Some((_, cancel)) = &inner.running {
            cancel.flag.store(true, Ordering::SeqCst);
            cancel.notify.notify_one();
        }
    }

    /// Jobs waiting behind the one that is running.
    pub fn queue_len(&self) -> usize {
        self.lock().queue.len()
    }

    pub fn is_idle(&self) -> bool {
        let inner = self.lock();
        inner.running.is_none() && inner.queue.is_empty()
    }

    async fn run_job(&self, turn: &Turn) {
        let Some(cancel) = self.lock().running.as_ref().map(|(_, c)| c.clone()) else { return };
        let (id, steps) = (turn.id.as_str(), &turn.steps);
        let mut before = self.get(id).and_then(|mut j| {
            let w = j.waiting.take().filter(|w| w.was != Status::Pending)?;
            // Not a pause at a step that was switched off: the job went on from there by itself, and there is nothing to look at.
            if w.was == Status::Review && j.stages.values().any(|s| s.status == Status::Review && s.skipped) {
                return None;
            }
            Some((w.was, w.params.unwrap_or(j.params), j.stages))
        });
        let began = SystemTime::now();
        // The stages' notes of what they made: they go before the steps run, and come back with the results on Cancel.
        let dir = self.root.join("jobs").join(id);
        let mut notes: BTreeMap<&str, Vec<(PathBuf, Vec<u8>)>> = BTreeMap::new();
        for m in self.manifests[turn.start..].iter().filter(|_| before.is_some()) {
            let files = ["params.json", "result.json"].map(|f| dir.join(&m.name).join(f));
            notes.insert(&m.name, files.into_iter().filter_map(|f| std::fs::read(&f).ok().map(|text| (f, text))).collect());
        }
        let aside = match self.set_aside(turn) {
            Ok(aside) => aside,
            Err(why) => {
                self.update(id, |j| {
                    j.status = Status::Failed;
                    j.waiting = None;
                    if let Some(s) = j.stages.get_mut(&self.manifests[turn.start].name) {
                        s.error = Some(why);
                    }
                });
                return;
            }
        };
        self.update(id, |j| {
            j.status = Status::Running;
            j.waiting = None;
            if let Some(s) = turn.kept.as_ref().and_then(|name| j.stages.get_mut(name)) {
                s.status = Status::Done;
            }
            for m in &self.manifests[turn.start..] {
                let queued = steps.iter().any(|s| s.stage == m.name);
                j.stages.insert(m.name.clone(), StageState::new(if queued { Status::Queued } else { Status::Pending }));
            }
        });
        let mut outcome = Status::Done;
        let mut made_something = false;
        for step in steps {
            if outcome == Status::Done && cancel.flag.load(Ordering::SeqCst) {
                outcome = Status::Cancelled;
            }
            if outcome != Status::Done {
                let skipped = if outcome == Status::Cancelled { Status::Cancelled } else { Status::Pending };
                self.update(id, |j| {
                    j.stages.insert(step.stage.clone(), StageState::new(skipped));
                });
                continue;
            }
            outcome = match self.manifest(&step.stage) {
                // Never the stage the rerun began with: that one was asked for.
                Some(m) if aside && m.reuse && self.manifests[turn.start].name != m.name && self.keep_unchanged(id, m) => Status::Done,
                Some(m) => self.run_stage(id, m, &cancel, step).await,
                None => Status::Failed,
            };
            made_something |= outcome == Status::Done && self.get(id).is_some_and(|j| j.stages.get(&step.stage).is_some_and(|s| !s.outputs.is_empty()));
        }
        // Cancelled before anything new was made: put everything back as it was.
        if outcome == Status::Cancelled && aside && !made_something && self.exchange(id).is_ok() {
            let _ = std::fs::remove_dir_all(self.root.join("jobs").join(id).join(PREVIOUS));
            self.update(id, |j| j.previous = None);
            return;
        }
        // The same where nothing had to be set aside: after a pause, for an export, or for steps that had made nothing.
        if outcome == Status::Cancelled
            && !aside
            && !made_something
            && let Some((was, params, mut stages)) = before.take()
        {
            // Written over by the step that was stopped, a file may be cut short.
            let whole = |rel: &String| std::fs::metadata(dir.join(rel)).and_then(|m| m.modified()).is_ok_and(|at| at < began);
            for m in &self.manifests[turn.start..] {
                let Some(s) = stages.get_mut(&m.name) else { continue };
                let had = s.outputs.len();
                s.outputs.retain(|_, rel| whole(rel));
                // Exports stand each for itself; the results of any other step are of use only together.
                if s.outputs.len() < had && (m.name != EXPORT || s.outputs.is_empty()) {
                    s.outputs.clear();
                    s.status = Status::Cancelled;
                }
                if s.status == Status::Queued {
                    s.status = Status::Cancelled;
                }
                if matches!(s.status, Status::Done | Status::Review) {
                    for (file, text) in notes.remove(m.name.as_str()).unwrap_or_default() {
                        let _ = std::fs::create_dir_all(dir.join(&m.name)).and_then(|_| std::fs::write(file, text));
                    }
                }
            }
            self.update(id, |j| (j.status, j.params, j.stages) = (was, params, stages));
            return;
        }
        // An export that worked does not make up for an earlier stage that failed.
        if outcome == Status::Done
            && let Some(job) = self.get(id)
            && self.manifests[..turn.start].iter().any(|m| job.stages.get(&m.name).is_some_and(|s| s.status == Status::Failed))
        {
            outcome = Status::Failed;
        }
        if outcome == Status::Done && steps.last().is_some_and(|s| s.pause) {
            outcome = Status::Review;
        }
        self.update(id, |j| j.status = outcome);
        // Nothing to look at (the stage was switched off): go straight on.
        if outcome == Status::Review
            && let Some(last) = steps.last()
            && last.force.is_none()
            && self.get(id).is_some_and(|j| j.stages.get(&last.stage).is_some_and(|s| s.skipped))
        {
            let _ = self.resume_at(id, true);
        }
    }

    async fn run_stage(&self, id: &str, m: &Manifest, cancel: &Cancel, step: &Step) -> Status {
        let started = Instant::now();
        let stage = m.name.clone();
        let fail = |hub: &Hub, why: String| {
            hub.update(id, |j| {
                if let Some(s) = j.stages.get_mut(&stage) {
                    s.status = Status::Failed;
                    s.error = Some(why);
                    s.seconds = Some(started.elapsed().as_secs_f64());
                }
            });
            Status::Failed
        };

        let job_dir = self.root.join("jobs").join(id);
        let out_dir = job_dir.join(&m.name);
        let mut params = self.get(id).and_then(|j| j.params.get(&m.name).cloned()).unwrap_or_else(|| Value::Object(Map::new()));
        if let (Some((key, value)), Some(obj)) = (&step.force, params.as_object_mut()) {
            obj.insert(key.clone(), value.clone());
        }
        // "auto" becomes the model that will be used, so the stage's params.json says which one it was.
        if self.get(id).is_some_and(|j| runs_in(&j, m))
            && let Some(given) = params.as_object() {
                match Shelf::open(&self.root, &self.models).resolve(m, given) {
                    Ok(resolved) => params = Value::Object(resolved),
                    Err(why) => return fail(self, why),
                }
            }
        let finished = if step.pause { Status::Review } else { Status::Done };
        let prepared = async {
            tokio::fs::create_dir_all(&out_dir).await?;
            tokio::fs::create_dir_all(job_dir.join("logs")).await?;
            tokio::fs::write(out_dir.join("params.json"), serde_json::to_vec_pretty(&params).unwrap_or_default()).await?;
            match tokio::fs::remove_file(out_dir.join("result.json")).await {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            }?;
            tokio::fs::File::create(job_dir.join("logs").join(format!("{}.log", m.name))).await
        };
        let mut log = match prepared.await {
            Ok(file) => file,
            Err(e) => return fail(self, format!("could not prepare the job folder: {e}")),
        };

        let program = m.dir.join(&m.command[0]);
        // A step that is off needs no program, and there is none when no model for it was chosen. It leaves what its program would.
        if !program.exists() && self.get(id).is_some_and(|j| !runs_in(&j, m)) {
            let result = serde_json::json!({ "stage": m.name, "params": params, "outputs": {}, "metrics": { "skipped": true }, "seconds": 0.0 });
            if let Err(e) = tokio::fs::write(out_dir.join("result.json"), serde_json::to_vec_pretty(&result).unwrap_or_default()).await {
                return fail(self, format!("could not write its result: {e}"));
            }
            self.update(id, |j| {
                let mut s = StageState::new(finished);
                s.skipped = true;
                s.fraction = Some(1.0);
                s.seconds = Some(0.0);
                j.stages.insert(stage.clone(), s);
            });
            return Status::Done;
        }
        let capped = self.root.join("scripts").join("capped.sh");
        let began = now();
        let scoped = capped.is_file() && has_systemd_run().await;
        let mut attempt = 1;
        let (exit, last_error_line, seconds) = loop {
            let unit = format!("studio-{id}-{}-{}-{attempt}", m.name, now());
            let mut cmd = if scoped {
                let mut c = Command::new(&capped);
                c.arg(&program).env("STUDIO_UNIT", &unit);
                c
            } else {
                Command::new(&program)
            };
            cmd.args(&m.command[1..])
                .arg("--job")
                .arg(&job_dir)
                .current_dir(&m.dir)
                // The unwrap stage asks this program for its UV work (`studio uv`).
                .envs(std::env::current_exe().ok().map(|exe| ("STUDIO_PROGRAM", exe)))
                .env("STUDIO_TRY", attempt.to_string())
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                // Ctrl-C or a closed terminal reaches the server alone, which then stops the step in good order.
                .process_group(0)
                .kill_on_drop(true);
            let mut child = match cmd.spawn() {
                Ok(child) => child,
                Err(e) => {
                    let script = self.root.join("scripts").join(format!("setup-{}.sh", m.name));
                    let hint = if script.is_file() { format!("run scripts/setup-{}.sh first", m.name) } else { "has this stage been set up?".into() };
                    return fail(self, format!("could not start {}: {e}; {hint}", program.display()));
                }
            };
            self.update(id, |j| {
                let mut s = StageState::new(Status::Running);
                s.started = Some(began);
                if attempt > 1 {
                    s.message = j.stages.get(&stage).and_then(|before| before.message.clone());
                }
                j.stages.insert(stage.clone(), s);
            });

            let mut out = BufReader::new(child.stdout.take().expect("stdout is piped"));
            let mut err = BufReader::new(child.stderr.take().expect("stderr is piped"));
            let (mut out_buf, mut err_buf) = (Vec::new(), Vec::new());
            let (mut out_open, mut err_open, mut stopping) = (true, true, false);
            let mut last_error_line: Option<String> = None;
            let mut again = None;
            let mut later: Option<tokio::task::JoinHandle<()>> = None;
            while out_open || err_open {
                tokio::select! {
                    line = read_line(&mut out, &mut out_buf), if out_open => match line {
                        Some(line) => {
                            let _ = log.write_all(format!("{line}\n").as_bytes()).await;
                            if let Ok(Value::Object(event)) = serde_json::from_str::<Value>(&line) {
                                again = Again::from_event(&event).or(again);
                                if event.get("event").and_then(Value::as_str) == Some("progress") {
                                    let fraction = event.get("fraction").and_then(Value::as_f64).map(|f| f.clamp(0.0, 1.0));
                                    let message = event.get("message").and_then(Value::as_str).map(|s| s.chars().take(200).collect::<String>());
                                    self.update(id, |j| if let Some(s) = j.stages.get_mut(&stage) {
                                        s.fraction = fraction.or(s.fraction);
                                        s.message = message;
                                    });
                                }
                            }
                        }
                        None => out_open = false,
                    },
                    line = read_line(&mut err, &mut err_buf), if err_open => match line {
                        Some(line) => {
                            // Progress bars redraw with carriage returns; keep only the final state.
                            let line = line.rsplit('\r').find(|s| !s.trim().is_empty()).unwrap_or("").to_string();
                            if !line.trim().is_empty() {
                                let _ = log.write_all(format!("{line}\n").as_bytes()).await;
                                last_error_line = Some(line.trim().chars().take(400).collect());
                            }
                        }
                        None => err_open = false,
                    },
                    _ = cancel.notify.notified(), if !stopping => {
                        stopping = true;
                        if scoped {
                            stop_unit(&unit, "SIGTERM").await;
                            let unit = unit.clone();
                            tokio::spawn(async move {
                                tokio::time::sleep(Duration::from_secs(10)).await;
                                stop_unit(&unit, "SIGKILL").await;
                            });
                        } else if let Some(group) = child.id() {
                            stop_group(group, "TERM").await;
                            later = Some(tokio::spawn(async move {
                                tokio::time::sleep(Duration::from_secs(10)).await;
                                stop_group(group, "KILL").await;
                            }));
                        }
                    },
                    else => break,
                }
            }
            let group = child.id();
            let exit = child.wait().await;
            if let Some(later) = later {
                later.abort();
            }
            if !scoped
                && !exit.as_ref().is_ok_and(|code| code.success())
                && let Some(group) = group
            {
                stop_group(group, "KILL").await;
            }
            if scoped && !exit.as_ref().is_ok_and(|code| code.success()) {
                // A program the stage had started outlives it when it crashes, and would keep the graphics card.
                stop_unit(&unit, "SIGKILL").await;
            }
            let again = match &exit {
                Ok(code) if !code.success() && attempt == 1 && !stopping => again.or_else(|| Again::from_exit(code)),
                _ => None,
            };
            if let Some(why) = again {
                let _ = log.write_all(format!("\n--- {} ---\n\n", why.message()).as_bytes()).await;
                self.update(id, |j| if let Some(s) = j.stages.get_mut(&stage) {
                    s.fraction = None;
                    s.message = Some(why.message().into());
                });
                tokio::select! {
                    _ = tokio::time::sleep(why.after()) => {}
                    _ = cancel.notify.notified() => stopping = true,
                }
            }
            let _ = log.flush().await;
            let seconds = started.elapsed().as_secs_f64();

            if stopping || cancel.flag.load(Ordering::SeqCst) {
                self.update(id, |j| if let Some(s) = j.stages.get_mut(&stage) {
                    s.status = Status::Cancelled;
                    s.seconds = Some(seconds);
                });
                return Status::Cancelled;
            }
            if again.is_none() {
                break (exit, last_error_line, seconds);
            }
            // Written just before a crash, it would pass for the second try's.
            let _ = tokio::fs::remove_file(out_dir.join("result.json")).await;
            attempt += 1;
        };
        let result = tokio::fs::read(out_dir.join("result.json")).await.ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
        match (exit, result) {
            (Ok(code), Some(result)) if code.success() => {
                let outputs: BTreeMap<String, String> = result
                    .get("outputs")
                    .and_then(Value::as_object)
                    .map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect())
                    .unwrap_or_default();
                let skipped = result.pointer("/metrics/skipped").and_then(Value::as_bool) == Some(true);
                let warnings = warnings_of(&result);
                let models = if skipped { Vec::new() } else { models::used(&self.models, m, &params, &result) };
                self.update(id, |j| if let Some(s) = j.stages.get_mut(&stage) {
                    s.skipped = skipped;
                    s.warnings = warnings;
                    s.models = models;
                    s.status = finished;
                    s.fraction = Some(1.0);
                    s.message = None;
                    s.seconds = Some(seconds);
                    s.outputs = outputs;
                });
                Status::Done
            }
            (Ok(code), _) => {
                let detail = last_error_line.unwrap_or_else(|| "no error message was printed".into());
                let how = match code.code() {
                    Some(n) => format!("exit code {n}"),
                    None => "stopped by the system, most likely for using too much memory".into(),
                };
                let tries = if attempt > 1 { "; tried twice" } else { "" };
                fail(self, format!("{detail} ({how}{tries})"))
            }
            (Err(e), _) => fail(self, format!("lost track of the stage process: {e}")),
        }
    }
}

/// One line from a pipe, tolerating bytes that are not UTF-8. None at end of stream.
fn same_file(a: &Path, b: &Path) -> bool {
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
    size(a).is_some() && size(a) == size(b) && matches!((std::fs::read(a), std::fs::read(b)), (Ok(a), Ok(b)) if a == b)
}

fn copy_folder(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_folder(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

async fn read_line<R: AsyncBufRead + Unpin>(reader: &mut R, buf: &mut Vec<u8>) -> Option<String> {
    // Bytes read before a cancelled call stay in `buf`, so nothing is lost.
    match reader.read_until(b'\n', buf).await {
        Ok(0) | Err(_) if buf.is_empty() => None,
        _ => {
            let line = String::from_utf8_lossy(buf).trim_end_matches(['\n', '\r']).to_string();
            buf.clear();
            Some(line)
        }
    }
}

pub async fn has_systemd_run() -> bool {
    Command::new("systemd-run")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .is_ok_and(|s| s.success())
}

/// The same without systemd: a step and the programs it started, which are one process group.
async fn stop_group(group: u32, signal: &str) {
    let _ = Command::new("sh")
        .args(["-c", &format!("kill -s {signal} -- -{group}")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
}

async fn stop_unit(unit: &str, signal: &str) {
    let _ = Command::new("systemctl")
        .args(["--user", "kill", "--signal", signal, &format!("{unit}.scope")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
}

fn folder_size(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else { return 0 };
    entries
        .flatten()
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => folder_size(&e.path()),
            Ok(m) if m.is_file() => m.len(),
            _ => 0,
        })
        .sum()
}

/// How many stages made something, leaving out the extras.
fn progress_of<'a>(stages: impl Iterator<Item = (&'a String, &'a StageState)>) -> usize {
    stages.filter(|(name, s)| !s.outputs.is_empty() && !EXTRAS.contains(&name.as_str())).count()
}

/// The sentences in a stage's result.json that are meant for the user: `warnings` (a list), `warning`, and
/// the `reason` a stage that was switched on gives for doing nothing.
fn warnings_of(result: &Value) -> Vec<String> {
    let list = result.pointer("/metrics/warnings").and_then(Value::as_array).into_iter().flatten();
    let single = ["/metrics/warning", "/metrics/reason"].into_iter().filter_map(|key| result.pointer(key));
    list.chain(single).filter_map(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hub in a folder of its own with three stages that run in an instant: `one` and `two`, which copies what
    /// `one` made, and `export`. A file called `slow-<stage>` or `broken-<stage>` makes that stage wait or fail.
    fn hub(name: &str) -> Arc<Hub> {
        let root = std::env::temp_dir().join(format!("anazurie-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (order, stage) in ["one", "two", "export"].iter().enumerate() {
            let dir = root.join("stages").join(stage);
            std::fs::create_dir_all(&dir).unwrap();
            let manifest = format!("name = {stage:?}\norder = {order}\ncommand = [\"run.sh\"]\n[[settings]]\nkey = \"seed\"\ntype = \"int\"\ndefault = 1\n");
            std::fs::write(dir.join("stage.toml"), manifest).unwrap();
            let script = format!(
                "#!/bin/sh\ncd \"$2\"\n[ -e ../../broken-{stage} ] && exit 1\nwhile [ -e ../../slow-{stage} ]; do sleep 0.02; done\n\
                 tr -d ' \\n' < {stage}/params.json > {stage}/made.txt\n[ {stage} = two ] && cat one/made.txt >> two/made.txt\n\
                 [ {stage} = export ] && [ -e two/result.json ] && cat two/made.txt >> export/made.txt\n\
                 echo '{{\"outputs\":{{\"mesh\":\"{stage}/made.txt\"}},\"metrics\":{{}}}}' > {stage}/result.json\n"
            );
            let run = dir.join("run.sh");
            std::fs::write(&run, script).unwrap();
            std::fs::set_permissions(&run, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        }
        std::fs::write(root.join("stages/models.toml"), "model = []").unwrap();
        Hub::open(root).unwrap()
    }

    /// A program that another test is just starting holds a copy of the lock for a moment.
    fn open_again(root: &Path) -> Arc<Hub> {
        for _ in 0..100 {
            if let Ok(hub) = Hub::open(root.to_path_buf()) {
                return hub;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Hub::open(root.to_path_buf()).unwrap()
    }

    fn job(hub: &Hub) -> String {
        let (id, _) = hub.new_job_dir().unwrap();
        hub.register(&id, "test", Map::new(), &[], None, false);
        id
    }

    async fn until(hub: &Hub, id: &str, what: impl Fn(&Job) -> bool) -> Job {
        for _ in 0..500 {
            let job = hub.get(id).unwrap();
            if what(&job) && (job.status.is_active() || hub.is_idle()) {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("waited too long: {:?}", hub.get(id));
    }

    fn made(hub: &Hub, id: &str, stage: &str) -> String {
        std::fs::read_to_string(hub.root.join("jobs").join(id).join(stage).join("made.txt")).unwrap_or_default()
    }

    fn seed(stage: &str, seed: u64) -> Map<String, Value> {
        serde_json::json!({ stage: { "seed": seed } }).as_object().unwrap().clone()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_waits_while_a_setup_script_changes_programs() {
        let hub = hub("programs");
        hub.spawn_worker();
        let busy = hub.programs.lock().await;
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(hub.get(&id).unwrap().status, Status::Queued);
        drop(busy);
        until(&hub, &id, |j| j.status == Status::Done).await;
        let _ = std::fs::remove_dir_all(&hub.root);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_step_that_is_off_needs_no_program() {
        let first = hub("off");
        let root = first.root.clone();
        drop(first);
        let two = root.join("stages/two/stage.toml");
        let text = std::fs::read_to_string(&two).unwrap() + "[[settings]]\nkey = \"enabled\"\ntype = \"bool\"\ndefault = false\n";
        std::fs::write(&two, text).unwrap();
        std::fs::remove_file(root.join("stages/two/run.sh")).unwrap();
        let hub = open_again(&root);
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        let done = until(&hub, &id, |j| !j.status.is_active()).await;
        assert_eq!(done.status, Status::Done, "{done:?}");
        assert!(done.stages["two"].skipped && root.join("jobs").join(&id).join("two/result.json").is_file());
        // Switched on, it still says that its program is missing.
        hub.rerun(&id, "two", serde_json::json!({ "two": { "enabled": true } }).as_object().unwrap()).unwrap();
        let failed = until(&hub, &id, |j| !j.status.is_active()).await;
        assert!(failed.stages["two"].error.as_ref().is_some_and(|e| e.contains("could not start")), "{failed:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_rerun_keeps_the_version_before_it() {
        let hub = hub("keeps");
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(hub.get(&id).unwrap().previous.is_none());

        hub.rerun(&id, "one", &seed("one", 7)).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(made(&hub, &id, "two"), "{}{\"seed\":7}");
        assert_eq!(made(&hub, &id, "previous/two"), "{}{}");
        assert!(job.previous.is_some());

        // Back and forth, files and settings together.
        hub.swap_previous(&id).unwrap();
        assert_eq!(made(&hub, &id, "two"), "{}{}");
        assert!(hub.get(&id).unwrap().params.get("one").is_none());
        hub.swap_previous(&id).unwrap();
        assert_eq!(made(&hub, &id, "two"), "{}{\"seed\":7}");

        // An export changes no model and leaves the kept version alone.
        hub.enqueue(&id, Some("export"), false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(made(&hub, &id, "previous/two"), "{}{}");
        assert!(hub.slim(&id).unwrap() > 0);
        assert!(hub.get(&id).unwrap().previous.is_none() && !hub.root.join("jobs").join(&id).join(PREVIOUS).exists());
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_stage_with_unchanged_input_is_kept() {
        let first = hub("reuse");
        let root = first.root.clone();
        drop(first);
        let two = root.join("stages/two/stage.toml");
        let text = std::fs::read_to_string(&two).unwrap().replace("[[settings]]", "reuse = true\n[[inputs]]\nkey = \"mesh\"\nfrom = \"one\"\noutput = \"mesh\"\n[[settings]]");
        std::fs::write(&two, text).unwrap();
        std::fs::create_dir_all(root.join("jobs/broken")).unwrap();
        std::fs::write(root.join("jobs/broken/job.json"), "{").unwrap();
        let hub = open_again(&root);
        assert_eq!(hub.unreadable, ["broken"]);
        hub.spawn_worker();
        let id = job(&hub);
        let mut runs = Vec::new();
        for (from, params) in [("one", Map::new()), ("one", Map::new()), ("one", seed("one", 7)), ("two", Map::new()), ("one", seed("two", 5))] {
            hub.rerun(&id, from, &params).unwrap();
            let job = until(&hub, &id, |j| j.status == Status::Done).await;
            runs.push((job.stages["two"].reused, made(&hub, &id, "two")));
        }
        let same = "{}{}".to_string();
        let new = "{}{\"seed\":7}".to_string();
        assert_eq!(runs[..4], [(false, same.clone()), (true, same), (false, new.clone()), (false, new)]);
        assert!(!runs[4].0); // its own settings changed
        std::fs::remove_file(hub.root.join("jobs").join(&id).join("one/made.txt")).unwrap();
        assert!(hub.enqueue(&id, Some("two"), false).unwrap_err().contains("Free space"));
        hub.enqueue(&id, Some("one"), false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn cancelling_brings_results_back() {
        let hub = hub("cancel");
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;

        // While it runs, before anything new was made.
        std::fs::write(hub.root.join("slow-one"), "").unwrap();
        hub.rerun(&id, "one", &seed("one", 7)).unwrap();
        until(&hub, &id, |j| j.stages["one"].status == Status::Running).await;
        // A second request is refused and changes no settings; another job waits and is cancelled in the queue.
        assert!(hub.rerun(&id, "one", &seed("one", 8)).is_err());
        assert_eq!(hub.get(&id).unwrap().params["one"]["seed"], 7);
        hub.cancel(&id).unwrap();
        let back = until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(back.previous.is_none() && back.params.get("one").is_none());
        assert_eq!(made(&hub, &id, "export"), "{}{}{}");
        assert!(back.stages.values().all(|s| s.status == Status::Done && !s.outputs.is_empty()));

        // After a new first stage: the new one stays, the old version is kept, and no export can use it by mistake.
        std::fs::remove_file(hub.root.join("slow-one")).unwrap();
        std::fs::write(hub.root.join("slow-two"), "").unwrap();
        hub.rerun(&id, "one", &seed("one", 9)).unwrap();
        until(&hub, &id, |j| j.stages["two"].status == Status::Running).await;
        hub.cancel(&id).unwrap();
        until(&hub, &id, |j| j.status == Status::Cancelled).await;
        assert_eq!(made(&hub, &id, "one"), "{\"seed\":9}");
        hub.enqueue(&id, Some("export"), false).unwrap();
        until(&hub, &id, |j| j.stages["export"].status == Status::Done).await;
        assert_eq!(made(&hub, &id, "export"), "{}");
        assert_eq!(made(&hub, &id, "previous/two"), "{}{}");
        // Trying again from there does not replace the complete version with the half one.
        std::fs::remove_file(hub.root.join("slow-two")).unwrap();
        hub.enqueue(&id, Some("two"), false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(made(&hub, &id, "previous/two"), "{}{}");
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn cancelling_an_export_leaves_the_job_finished() {
        let hub = hub("cancelexport");
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        std::fs::write(hub.root.join("slow-export"), "").unwrap();
        hub.rerun(&id, "export", &seed("export", 7)).unwrap();
        until(&hub, &id, |j| j.stages["export"].status == Status::Running).await;
        hub.cancel(&id).unwrap();
        let back = until(&hub, &id, |j| !j.status.is_active()).await;
        assert_eq!(back.status, Status::Done, "{back:?}");
        assert!(back.params.get("export").is_none() && back.stages["export"].outputs.contains_key("mesh"));

        // A job that never got anywhere is just cancelled, the first time and the second; none of its steps waits.
        std::fs::write(hub.root.join("slow-one"), "").unwrap();
        let new = job(&hub);
        for _ in 0..2 {
            hub.enqueue(&new, None, false).unwrap();
            until(&hub, &new, |j| j.stages.get("one").is_some_and(|s| s.status == Status::Running)).await;
            hub.cancel(&new).unwrap();
            let back = until(&hub, &new, |j| !j.status.is_active()).await;
            assert_eq!(back.status, Status::Cancelled);
            assert!(back.stages.values().all(|s| s.status == Status::Cancelled), "{back:?}");
        }
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn cancelling_ends_the_programs_a_step_started() {
        let hub = hub("cancelgroup");
        std::fs::write(hub.root.join("stages/one/run.sh"), "#!/bin/sh\nsleep 60\ntrue\n").unwrap();
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.stages["one"].status == Status::Running).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        hub.cancel(&id).unwrap();
        // The program it waits for holds its output open: as long as that runs, the job would not end.
        assert_eq!(until(&hub, &id, |j| !j.status.is_active()).await.status, Status::Cancelled);
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_result_that_comes_back_can_be_used() {
        let hub = hub("cancelnotes");
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        // Stopped in `two` with a new `one`: the version set aside has more in it, so the next run sets nothing aside.
        for (slow, step, new) in [("slow-two", "two", 7), ("slow-one", "one", 8)] {
            std::fs::write(hub.root.join(slow), "").unwrap();
            hub.rerun(&id, "one", &seed("one", new)).unwrap();
            until(&hub, &id, |j| j.stages[step].status == Status::Running).await;
            hub.cancel(&id).unwrap();
            until(&hub, &id, |j| !j.status.is_active()).await;
            std::fs::remove_file(hub.root.join(slow)).unwrap();
        }
        let back = hub.get(&id).unwrap();
        let dir = hub.root.join("jobs").join(&id).join("one");
        assert_eq!((back.status, back.stages["one"].status, back.stages["two"].status), (Status::Cancelled, Status::Done, Status::Cancelled), "{back:?}");
        assert!(dir.join("result.json").is_file());
        assert!(std::fs::read_to_string(dir.join("params.json")).unwrap().contains('7'));
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn cancelling_after_a_pause_that_was_switched_off_asks_nothing() {
        let first = hub("cancelpause");
        let root = first.root.clone();
        drop(first);
        let one = root.join("stages/one/stage.toml");
        let text = std::fs::read_to_string(&one).unwrap() + "[[settings]]\nkey = \"enabled\"\ntype = \"bool\"\ndefault = false\n[pause]\nlabel = \"l\"\nmessage = \"m\"\naccept = \"a\"\n";
        std::fs::write(&one, text).unwrap();
        std::fs::remove_file(root.join("stages/one/run.sh")).unwrap();
        std::fs::write(root.join("slow-two"), "").unwrap();
        let hub = open_again(&root);
        hub.spawn_worker();
        let (id, _) = hub.new_job_dir().unwrap();
        hub.register(&id, "test", Map::new(), &[], None, true);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.stages.get("two").is_some_and(|s| s.status == Status::Running)).await;
        hub.cancel(&id).unwrap();
        let back = until(&hub, &id, |j| !j.status.is_active()).await;
        assert_eq!(back.status, Status::Cancelled, "{back:?}");
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_waiting_rerun_that_cannot_go_on_says_so() {
        let first = hub("requeue");
        first.spawn_worker();
        let id = job(&first);
        first.enqueue(&id, None, false).unwrap();
        until(&first, &id, |j| j.status == Status::Done).await;
        // A copy: the worker of the first one keeps its folder locked.
        let root = first.root.with_extension("copy");
        let _ = std::fs::remove_dir_all(&root);
        copy_folder(&first.root, &root).unwrap();
        std::fs::remove_dir_all(&first.root).unwrap();
        // As a server leaves it that was stopped while the rerun waited; meanwhile its input is gone.
        let two = root.join("stages/two/stage.toml");
        let text = std::fs::read_to_string(&two).unwrap().replace("[[settings]]", "[[inputs]]\nkey = \"mesh\"\nfrom = \"one\"\noutput = \"mesh\"\n[[settings]]");
        std::fs::write(&two, text).unwrap();
        let hub = open_again(&root);
        hub.rerun(&id, "two", &seed("two", 7)).unwrap();
        drop(hub);
        std::fs::remove_file(root.join("jobs").join(&id).join("one/made.txt")).unwrap();
        let hub = open_again(&root);
        hub.requeue_waiting();
        let back = hub.get(&id).unwrap();
        assert_eq!((back.status, hub.queue_len()), (Status::Done, 0));
        assert!(back.params.get("two").is_none() && back.waiting.is_none());
        assert!(back.stages["two"].warnings.iter().any(|w| w.contains("could not run again")), "{back:?}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn waiting_jobs_survive_a_restart() {
        let first = hub("restart");
        let (a, b) = (job(&first), job(&first));
        first.enqueue(&a, None, false).unwrap();
        first.enqueue(&b, None, false).unwrap();
        assert!(first.enqueue(&a, None, false).is_err());
        let root = first.root.clone();
        drop(first);
        let hub = open_again(&root);
        hub.requeue_waiting();
        assert_eq!(hub.queue_len(), 2);
        hub.cancel(&b).unwrap();
        assert_eq!(hub.get(&b).unwrap().status, Status::Cancelled);
        hub.spawn_worker();
        until(&hub, &a, |j| j.status == Status::Done).await;
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_stage_is_not_hidden_by_a_later_export() {
        let hub = hub("failed");
        hub.spawn_worker();
        let id = job(&hub);
        std::fs::write(hub.root.join("broken-two"), "").unwrap();
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Failed).await;
        hub.enqueue(&id, Some("export"), false).unwrap();
        let job = until(&hub, &id, |j| j.stages["export"].status == Status::Done).await;
        assert_eq!(job.status, Status::Failed);
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    /// Makes stage `two` fail in the given way as long as `trouble` lies in the root, which a first try takes away if `once`.
    fn trouble(hub: &Hub, how: &str, once: bool) {
        let run = hub.root.join("stages/two/run.sh");
        let script = std::fs::read_to_string(&run).unwrap();
        let away = if once { "rm ../../trouble; " } else { "" };
        std::fs::write(&run, script.replacen("cd \"$2\"\n", &format!("cd \"$2\"\n[ -e ../../trouble ] && {{ {away}echo x >> ../../tries; {how}; }}\n"), 1)).unwrap();
        std::fs::write(hub.root.join("trouble"), "").unwrap();
    }

    fn tries(hub: &Hub) -> usize {
        std::fs::read_to_string(hub.root.join("tries")).unwrap_or_default().lines().count()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_step_that_crashed_is_run_once_more() {
        let said = |reason: &str| format!("echo '{{\"event\":\"error\",\"reason\":\"{reason}\"}}'; echo oh no >&2; exit 1");
        for (k, how) in ["kill -SEGV $$".to_string(), "exit 137".into(), said("crashed"), said("gpu_busy"), "echo '{\"outputs\":{}}' > two/result.json; kill -ABRT $$".into()].iter().enumerate() {
            let hub = hub(&format!("crash{k}"));
            hub.spawn_worker();
            trouble(&hub, how, true);
            let id = job(&hub);
            hub.enqueue(&id, None, false).unwrap();
            let done = until(&hub, &id, |j| !j.status.is_active()).await;
            assert_eq!((done.status, tries(&hub)), (Status::Done, 1), "{how}: {done:?}");
            assert_eq!(made(&hub, &id, "two"), "{}{}");
            let log = std::fs::read_to_string(hub.root.join("jobs").join(&id).join("logs/two.log")).unwrap();
            assert!(log.contains("once more") || log.contains("one more try"), "{log}");
            std::fs::remove_dir_all(&hub.root).unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn only_a_crash_is_tried_again_and_only_once() {
        for (k, (how, times)) in [("kill -SEGV $$", 2), ("echo no picture >&2; exit 1", 1), ("kill -TERM $$", 1)].iter().enumerate() {
            let hub = hub(&format!("again{k}"));
            hub.spawn_worker();
            trouble(&hub, how, false);
            let id = job(&hub);
            hub.enqueue(&id, None, false).unwrap();
            let failed = until(&hub, &id, |j| !j.status.is_active()).await;
            assert_eq!((failed.status, tries(&hub)), (Status::Failed, *times), "{how}: {failed:?}");
            assert_eq!(failed.stages["two"].error.as_ref().unwrap().contains("tried twice"), *times == 2);
            std::fs::remove_dir_all(&hub.root).unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_can_be_cancelled_before_the_second_try() {
        let hub = hub("cancelcrash");
        hub.spawn_worker();
        trouble(&hub, "kill -SEGV $$", false);
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.stages.get("two").is_some_and(|s| s.message.as_deref() == Some(Again::Crashed.message()))).await;
        hub.cancel(&id).unwrap();
        let job = until(&hub, &id, |j| !j.status.is_active()).await;
        assert_eq!((job.status, job.stages["two"].status, tries(&hub)), (Status::Cancelled, Status::Cancelled, 1));
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[test]
    fn warnings_reach_the_job() {
        let of = |metrics: Value| warnings_of(&serde_json::json!({ "metrics": metrics }));
        assert_eq!(of(serde_json::json!({ "warnings": ["No usable skeleton", 3, " "], "bones": 19 })), ["No usable skeleton"]);
        assert_eq!(of(serde_json::json!({ "warning": "Almost the whole photo was kept." })), ["Almost the whole photo was kept."]);
        assert_eq!(of(serde_json::json!({ "skipped": true, "reason": "no rigged model to animate" })), ["no rigged model to animate"]);
        assert!(of(serde_json::json!({ "skipped": true })).is_empty());
        assert!(of(serde_json::json!({ "warning": null })).is_empty());
        // A job saved before stages could warn still loads.
        assert!(serde_json::from_str::<StageState>(r#"{"status":"done"}"#).unwrap().warnings.is_empty());
    }

    #[test]
    fn prompts_are_cleaned() {
        assert_eq!(clean_prompt("  a  bronze\tfrog \r\n\n on a rock\u{7}  ").unwrap(), "a bronze frog\n\non a rock");
        assert!(clean_prompt(" \n\t ").is_err());
        assert!(clean_prompt(&"x".repeat(PROMPT_MAX_CHARS + 1)).is_err());
        assert!(clean_prompt(&"é".repeat(PROMPT_MAX_CHARS)).is_ok());
        assert_eq!(name_from_prompt("a knight\nwith a shield"), "a knight");
        assert_eq!(name_from_prompt(&"y".repeat(100)).chars().count(), 80);
    }

    #[test]
    fn image_types() {
        assert_eq!(sniff_image(b"\x89PNG\r\n\x1a\n...."), Some("png"));
        assert_eq!(sniff_image(b"\xff\xd8\xff\xe0...."), Some("jpg"));
        assert_eq!(sniff_image(b"RIFF\0\0\0\0WEBPVP8 "), Some("webp"));
        assert_eq!(sniff_image(b"<svg xmlns="), None);
        assert_eq!(sniff_image(b"<html>"), None);
        assert_eq!(sniff_image(b""), None);
    }

    #[test]
    fn mesh_types() {
        assert_eq!(sniff_mesh("A.GLB", b"glTF\x02\0\0\0"), Some("glb"));
        assert_eq!(sniff_mesh("a.glb", b"not a glb"), None);
        assert_eq!(sniff_mesh("a.obj", b"# comment\nv 0 0 0"), Some("obj"));
        assert_eq!(sniff_mesh("a.obj", b"\x7fELF\0\0"), None);
        assert_eq!(sniff_mesh("a.ply", b"ply\nformat"), Some("ply"));
        assert_eq!(sniff_mesh("a.exe", b"glTF"), None);
    }

    #[test]
    fn upload_targets_ignore_the_given_name() {
        assert_eq!(Upload::Image.target("../../x.sh", b"\x89PNG\r\n\x1a\n"), Some("input/image.png".into()));
        assert_eq!(Upload::ClayImage.target("c.png", b"\xff\xd8\xff"), Some("input/clay.jpg".into()));
        assert_eq!(Upload::CoarseMesh.target("../m.glb", b"glTF"), Some("input/coarse.glb".into()));
        assert_eq!(Upload::Image.target("a.png", b"plain text"), None);
        let back = Upload::from_field("view_back").unwrap();
        assert_eq!(back.target("../../b.JPG", b"\xff\xd8\xff"), Some("input/view_back.jpg".into()));
        assert_eq!(back.wiring(), vec![("texture", "view_back")]);
        assert_eq!(Upload::from_field("view_front"), None);
        assert_eq!(Upload::from_field("view_back/../x"), None);
    }
}
