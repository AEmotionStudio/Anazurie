//! `studio`: runs the Anazurie pipeline from the command line or serves the local UI.

mod console;
mod downloads;
mod fbx;
mod http;
mod jobs;
mod logo;
mod manifest;
mod models;
mod pick;
mod sysinfo;
mod term;
mod uv;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use serde_json::{Map, Value};

use jobs::{Hub, Status, Upload};

#[derive(Parser)]
#[command(name = "studio", version, about = "Anazurie: photo to textured 3D model, on this machine")]
struct Cli {
    /// Project folder (the one containing stages/). Found automatically when omitted.
    #[arg(long, env = "STUDIO_ROOT", global = true)]
    root: Option<PathBuf>,
    /// Colour in the terminal: auto (when it is a terminal and NO_COLOR is unset), always or never.
    #[arg(long, value_enum, default_value_t = term::ColorChoice::Auto, global = true)]
    color: term::ColorChoice,
    #[command(subcommand)]
    command: Cmd,
}

// Parsed once at start-up, so the size of the Run variant does not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Cmd {
    /// List the stages and their settings.
    Stages,
    /// UV work for the unwrap stage: JSON on stdin, JSON on stdout.
    #[command(hide = true)]
    Uv,
    /// List the presets and what each one changes.
    Presets,
    /// Choose which models to use and download them (also under Models in the page).
    Models {
        #[command(subcommand)]
        action: Option<ModelsCmd>,
    },
    /// Turn one photo, or a description, into a textured model and wait for it.
    #[command(group(clap::ArgGroup::new("source").required(true).args(["image", "prompt"])))]
    Run {
        /// PNG, JPEG or WebP photo.
        image: Option<PathBuf>,
        /// Describe the object instead of giving a photo; a picture is drawn from it first.
        #[arg(long, conflicts_with_all = ["clay_image", "coarse_mesh", "view_right", "view_back", "view_left", "view_top", "view_bottom"])]
        prompt: Option<String>,
        /// Name shown for the job.
        #[arg(long)]
        name: Option<String>,
        /// Optional clay render or normal map of the same view.
        #[arg(long)]
        clay_image: Option<PathBuf>,
        /// Optional rough mesh of your own (GLB, OBJ or PLY); skips the rough-shape model.
        #[arg(long)]
        coarse_mesh: Option<PathBuf>,
        /// Photo of the object's own right side (on your left when it faces you), for the texture.
        #[arg(long)]
        view_right: Option<PathBuf>,
        /// Photo of the back, for the texture.
        #[arg(long)]
        view_back: Option<PathBuf>,
        /// Photo of the object's own left side (on your right when it faces you), for the texture.
        #[arg(long)]
        view_left: Option<PathBuf>,
        /// Photo from above, for the texture.
        #[arg(long)]
        view_top: Option<PathBuf>,
        /// Photo from below, for the texture.
        #[arg(long)]
        view_bottom: Option<PathBuf>,
        /// Start from a named preset (see `studio presets`); --set still wins.
        #[arg(long)]
        preset: Option<String>,
        /// Change a setting, for example --set geometry.max_tokens=75000
        #[arg(long = "set", value_name = "STAGE.KEY=VALUE")]
        set: Vec<String>,
        /// Stop to check the picture (from a description), the cut-out and the rough shape; go on with `studio continue <job>`.
        #[arg(long)]
        review: bool,
    },
    /// Go on with a job that stopped for you to check its cut-out or rough shape.
    Continue {
        /// Job id (folder name under jobs/).
        job: String,
        /// A choice made while checking, for example --set geometry.pick=2
        #[arg(long = "set", value_name = "STAGE.KEY=VALUE")]
        set: Vec<String>,
    },
    /// Free disk space: delete the bulky intermediate files of finished jobs.
    Slim {
        /// Job id; leave out to do every finished job.
        job: Option<String>,
    },
    /// Run an existing job again from one stage onward.
    Rerun {
        /// Job id (folder name under jobs/).
        job: String,
        /// First stage to run again.
        #[arg(long)]
        from: String,
        #[arg(long = "set", value_name = "STAGE.KEY=VALUE")]
        set: Vec<String>,
    },
    /// Add animation files (FBX or GLB) or videos of your own to a job; set animate.own to their names to use them.
    Clip {
        /// Job id (folder name under jobs/).
        job: String,
        files: Vec<PathBuf>,
    },
    /// Serve the browser UI on this machine only.
    Serve {
        #[arg(long, default_value_t = 7860)]
        port: u16,
        /// Open the page in the browser. When Anazurie runs already, only that.
        #[arg(long)]
        open: bool,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// List every model with its licence and size.
    List,
    /// Add models by id, for example `studio models add hi3d`.
    Add {
        #[arg(required = true)]
        ids: Vec<String>,
    },
}

fn find_root(given: Option<PathBuf>) -> Result<PathBuf, String> {
    let is_root = |p: &Path| p.join("stages").join("stagelib.py").is_file();
    if let Some(root) = given {
        // The stages are started in folders of their own, where a relative path would lead nowhere.
        return if is_root(&root) { std::path::absolute(&root).map_err(|e| format!("{}: {e}", root.display())) } else { Err(format!("{} is not an Anazurie folder", root.display())) };
    }
    let starts = [std::env::current_dir().ok(), std::env::current_exe().ok()];
    for start in starts.into_iter().flatten() {
        if let Some(found) = start.ancestors().find(|p| is_root(p)) {
            return Ok(found.to_path_buf());
        }
    }
    Err("could not find the Anazurie folder; run from inside it or pass --root".into())
}

/// Parse `stage.key=value` pairs into `{stage: {key: value}}`.
fn parse_sets(sets: &[String]) -> Result<Value, String> {
    let mut out = Map::new();
    for item in sets {
        let (path, raw) = item.split_once('=').ok_or_else(|| format!("--set {item}: expected STAGE.KEY=VALUE"))?;
        let (stage, key) = path.split_once('.').ok_or_else(|| format!("--set {item}: expected STAGE.KEY=VALUE"))?;
        // No setting holds a list or a table; text that looks like one, such as placed joints, stays text.
        let value = match serde_json::from_str(raw) {
            Ok(Value::Array(_) | Value::Object(_)) | Err(_) => Value::String(raw.to_string()),
            Ok(value) => value,
        };
        let entry = out.entry(stage.to_string()).or_insert_with(|| Value::Object(Map::new()));
        if let Some(obj) = entry.as_object_mut() {
            obj.insert(key.to_string(), value);
        }
    }
    Ok(Value::Object(out))
}

/// Lay `over` on top of `base`; both are `{stage: {key: value}}`.
fn overlay(base: &Map<String, Value>, over: &Value) -> Value {
    let mut out = base.clone();
    for (stage, settings) in over.as_object().into_iter().flatten() {
        let entry = out.entry(stage.clone()).or_insert_with(|| Value::Object(Map::new()));
        match (entry.as_object_mut(), settings.as_object()) {
            (Some(target), Some(given)) => target.extend(given.clone()),
            // Not a table: keep it so validation reports the mistake.
            _ => *entry = settings.clone(),
        }
    }
    Value::Object(out)
}

/// Waits until this program is asked to stop: by Ctrl-C, by `kill`, or because its terminal was closed. Dying of one of
/// these would leave the programs of a running step behind, with the graphics card.
async fn asked_to_stop() {
    use tokio::signal::unix::{signal, SignalKind};
    // Started with `nohup`, it is meant to outlive the terminal.
    let ignored = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| u64::from_str_radix(s.lines().find_map(|l| l.strip_prefix("SigIgn:"))?.trim(), 16).ok())
        .is_some_and(|mask| mask & 1 != 0);
    let wait = |kind: Option<SignalKind>| async move {
        match kind.and_then(|k| signal(k).ok()) {
            Some(mut signals) => _ = signals.recv().await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = wait(Some(SignalKind::terminate())) => {}
        _ = wait((!ignored).then(SignalKind::hangup)) => {}
    }
}

/// Start the job with `start`, then report its progress until it stops;
/// Ctrl-C cancels it.
async fn follow(hub: &Arc<Hub>, id: &str, start: impl FnOnce() -> Result<(), String>) -> Result<ExitCode, String> {
    // Listen before starting, so the first events are not missed.
    let mut events = hub.subscribe();
    let mut watcher = console::Watcher::new(hub.list());
    hub.spawn_worker();
    start()?;
    let mut tick = tokio::time::interval(std::time::Duration::from_secs(1));
    let mut interrupted = false;
    let mut stop = std::pin::pin!(asked_to_stop());
    loop {
        tokio::select! {
            message = events.recv() => match message {
                Ok(text) => {
                    watcher.message(&text, hub).iter().for_each(|l| term::log(l));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    watcher.resync(hub).iter().for_each(|l| term::log(l));
                }
                Err(_) => return Ok(ExitCode::FAILURE),
            },
            // Looks at the job as well: its last event comes just before the queue is idle, with none after it.
            _ = tick.tick() => {
                watcher.sample(&hub.root).await;
                term::status(watcher.status(hub, None));
            }
            _ = &mut stop, if !interrupted => {
                interrupted = true;
                term::log(&term::yellow("Stopping…"));
                let _ = hub.cancel(id);
            }
        }
        let Some(job) = hub.get(id) else { continue };
        if job.status.is_active() || !hub.is_idle() {
            continue;
        }
        term::clear_status();
        let dir = hub.root.join("jobs").join(id);
        term::print(&format!("\n{}", term::accent(&format!("━━ {} ", job.name))));
        let mut next = Vec::new();
        for m in &hub.manifests {
            let Some(s) = job.stages.get(&m.name) else { continue };
            if matches!(s.status, Status::Pending | Status::Queued) {
                if console::runs_in(&job, m) {
                    next.push(m.name.clone());
                }
                continue;
            }
            let took = term::dim(&term::duration(s.seconds.unwrap_or(0.0)));
            let name = term::pad(&m.name, 9);
            term::print(&match (s.status, &s.error) {
                (Status::Done, _) if s.skipped => format!("  {} {name} {}", term::dim("–"), term::dim("off")),
                (Status::Done, _) if s.reused => format!("  {} {name} {}", term::green("✓"), term::dim("unchanged, kept")),
                (Status::Done, _) => format!("  {} {name} {took}", term::green("✓")),
                (Status::Review, _) => format!("  {} {name} {took} {}", term::cyan("◆"), term::cyan("ready to check")),
                (Status::Failed, Some(e)) => format!("  {} {name} {}", term::red("✗"), term::red(&format!("FAILED: {e}"))),
                (Status::Cancelled, _) => format!("  {} {name} {took} {}", term::yellow("■"), term::yellow("cancelled")),
                (status, _) => format!("  {} {name} {}", term::dim("·"), term::dim(&format!("{status:?}").to_lowercase())),
            });
            for warning in &s.warnings {
                term::print(&format!("    {}", term::yellow(warning)));
            }
        }
        if !next.is_empty() {
            term::print(&format!("  {} {}", term::dim("…"), term::dim(&format!("next: {}", next.join(", ")))));
        }
        if job.status == Status::Review {
            term::print(&format!(
                "\nLook at the result, then: {}   {}",
                term::bold(&format!("studio continue {id}")),
                term::dim(&format!("(or: studio rerun {id} --from <stage> for another try)"))
            ));
        }
        return if matches!(job.status, Status::Done | Status::Review) {
            if let Some(note) = models::commercial_note(job.stages.values().filter(|s| s.status == Status::Done).flat_map(|s| &s.models)) {
                term::print(&format!("\n{}", term::yellow(&note)));
            }
            term::print(&format!("\n{}", term::accent("Files")));
            for m in &hub.manifests {
                if let Some(s) = job.stages.get(&m.name) {
                    for (key, rel) in &s.outputs {
                        term::print(&format!("  {} {}", term::pad(&term::cyan(&format!("{}.{key}", m.name)), 24), dir.join(rel).display()));
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        } else {
            term::print(&format!("\n{} {}", term::dim("Logs:"), dir.join("logs").display()));
            Ok(ExitCode::FAILURE)
        };
    }
}

/// Where the running server leaves the link to its page, for a second start with `--open`. The link lets its reader in.
fn link_file(port: u16) -> Option<PathBuf> {
    http::private_file(port, "link")
}

fn leave(file: &Path, secret: &str) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let _ = std::fs::remove_file(file);
    std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(file)?.write_all(secret.as_bytes())
}

/// The link to the page of a server that runs at this port. A server that was killed leaves its link behind; nobody answers then.
fn running(port: u16) -> Option<String> {
    let url = std::fs::read_to_string(link_file(port)?).ok()?;
    let at = std::net::SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, port));
    std::net::TcpStream::connect_timeout(&at, std::time::Duration::from_secs(1)).ok().map(|_| url)
}

/// Show the page in the user's browser. The link is printed as well, so nothing is lost when this does not work. Everyone on
/// this computer can read what a program is started with, so the browser gets a key of its own, which works only once.
fn open_page(port: u16) {
    use std::process::{Command, Stdio};
    let Some((file, key)) = http::private_file(port, "open").zip(jobs::new_token().ok()) else { return };
    if leave(&file, &key).is_err() {
        return;
    }
    let url = format!("http://127.0.0.1:{port}/?open={key}");
    if let Ok(mut child) = Command::new("xdg-open").arg(url).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
        std::thread::spawn(move || child.wait());
    }
}

async fn serve(hub: Arc<Hub>, port: u16, open: bool) -> Result<(), String> {
    let token = jobs::new_token().map_err(|e| e.to_string())?;
    let app = Arc::new(http::App { hub: hub.clone(), token: token.clone(), port });
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port))
        .await
        .map_err(|e| format!("could not listen on 127.0.0.1:{port}: {e}"))?;
    let url = format!("http://127.0.0.1:{port}/?token={token}");
    console::banner(&hub, port, &url).await;
    let link = link_file(port).filter(|file| leave(file, &url).is_ok());
    if open {
        open_page(port);
    }
    hub.requeue_waiting();
    hub.spawn_worker();
    let watcher = tokio::spawn(console::watch(hub.clone(), url));
    let stop = {
        let hub = hub.clone();
        async move {
            asked_to_stop().await;
            term::log(&term::yellow("Stopping…"));
            hub.cancel_all();
            hub.downloads.stop();
            hub.picker.close().await;
            // Give a running stage a moment to shut its processes down.
            for _ in 0..150 {
                if hub.is_idle() && !hub.downloads.running() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
        }
    };
    let result = tokio::select! {
        result = axum::serve(listener, http::router(app)) => result.map_err(|e| e.to_string()),
        _ = stop => Ok(()),
    };
    // Let the last events (a stage cancelled by the stop) reach the screen.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    watcher.abort();
    for file in link.into_iter().chain(http::private_file(port, "open")) {
        let _ = std::fs::remove_file(file);
    }
    term::clear_status();
    term::print(&term::dim("Anazurie stopped."));
    result
}

async fn run(cli: Cli) -> Result<ExitCode, String> {
    if matches!(cli.command, Cmd::Uv) {
        let request = std::io::read_to_string(std::io::stdin()).map_err(|e| format!("uv: {e}"))?;
        println!("{}", uv::answer(&request)?);
        return Ok(ExitCode::SUCCESS);
    }
    let root = find_root(cli.root)?;
    // Listing needs no job queue, so it works while the server is running.
    if matches!(cli.command, Cmd::Stages | Cmd::Presets) {
        let manifests = manifest::load_all(&root)?;
        if matches!(cli.command, Cmd::Stages) {
            let list = models::load(&root)?;
            let shelf = models::Shelf::open(&root, &list);
            for m in &manifests {
                let found = m.check_installed(&shelf);
                let ready = m.program().exists() && found.iter().all(|f| f.ok() || !f.by_default);
                let mark = if ready { term::green("✓") } else { term::red("✗ not set up") };
                println!("{} {} {}\n  {}", term::accent(&m.name), term::bold(&format!("— {}", m.title)), mark, term::dim(&m.description));
                for f in &found {
                    let when = f.when.as_deref().map(|w| term::dim(&format!(" (when {w})"))).unwrap_or_default();
                    let state = if f.ok() { term::green("installed") } else { term::yellow(&format!("{} → {}", f.problem.as_deref().unwrap_or("missing"), f.setup.as_deref().unwrap_or("?"))) };
                    println!("    {} {}{when}: {state}", term::magenta("model"), f.name);
                }
                for s in &m.settings {
                    let default = s.default.as_ref().map_or(String::new(), |d| format!(" (default {d})"));
                    println!(
                        "    {} {}{}  {}",
                        term::cyan(&format!("{}.{}", m.name, s.key)),
                        term::dim(&format!("[{}]", s.kind)),
                        term::dim(&default),
                        s.label.as_deref().unwrap_or("")
                    );
                }
            }
        } else {
            for p in manifest::load_presets(&root, &manifests)? {
                println!("{} {}\n  {}", term::accent(&p.name), term::bold(&format!("— {}", p.title)), term::dim(&p.description));
                for (stage, settings) in &p.settings {
                    for (key, value) in settings.as_object().into_iter().flatten() {
                        println!("    {} = {value}", term::cyan(&format!("{stage}.{key}")));
                    }
                }
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    if let Cmd::Models { action } = &cli.command {
        let list = models::load(&root)?;
        match action {
            Some(ModelsCmd::List) => models::print_list(&root, &list)?,
            _ if !models::can_ask() => return Err("this asks questions that a person has to answer; run it in a terminal, or use Models in the page".into()),
            Some(ModelsCmd::Add { ids }) => models::add(&root, &list, ids)?,
            None => models::choose(&root, &list)?,
        }
        return Ok(ExitCode::SUCCESS);
    }
    if let Cmd::Serve { port, open: true } = cli.command
        && let Some(url) = running(port)
    {
        term::print(&format!("Anazurie is running already; its page opens in the browser: {url}"));
        open_page(port);
        return Ok(ExitCode::SUCCESS);
    }
    let hub = Hub::open(root)?;
    match cli.command {
        Cmd::Uv | Cmd::Stages | Cmd::Presets | Cmd::Models { .. } => Ok(ExitCode::SUCCESS),
        Cmd::Slim { job } => {
            let ids = match job {
                Some(id) => vec![id],
                None => hub.list().into_iter().map(|j| j.id).collect(),
            };
            let mut total = 0;
            for id in &ids {
                match hub.slim(id) {
                    Ok(freed) => total += freed,
                    Err(e) if ids.len() == 1 => return Err(e),
                    Err(_) => {}
                }
            }
            println!("{} {}", term::green("Freed"), term::bytes(total));
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Run { image, prompt, name, clay_image, coarse_mesh, view_right, view_back, view_left, view_top, view_bottom, preset, set, review } => {
            let base = match &preset {
                None => Map::new(),
                Some(name) => {
                    let found = hub.presets.iter().find(|p| &p.name == name);
                    found.ok_or_else(|| format!("no preset {name:?}; see `studio presets`"))?.settings.clone()
                }
            };
            let params = hub.validate_params(&overlay(&base, &parse_sets(&set)?))?;
            let prompt = match prompt {
                Some(_) if !hub.takes_prompts() => {
                    return Err("jobs cannot be started from a description: the concept stage is missing".into());
                }
                Some(text) => Some(jobs::clean_prompt(&text)?),
                None => None,
            };
            let (id, dir) = hub.new_job_dir()?;
            let given = [
                (Upload::Image, image.clone()),
                (Upload::ClayImage, clay_image),
                (Upload::CoarseMesh, coarse_mesh),
                (Upload::View("view_right"), view_right),
                (Upload::View("view_back"), view_back),
                (Upload::View("view_left"), view_left),
                (Upload::View("view_top"), view_top),
                (Upload::View("view_bottom"), view_bottom),
            ];
            let mut uploads = Vec::new();
            for (kind, path) in given {
                if let Some(path) = path {
                    match hub.import_file(&dir, kind, &path) {
                        Ok(rel) => uploads.push((kind, rel)),
                        Err(e) => {
                            let _ = std::fs::remove_dir_all(&dir);
                            return Err(e);
                        }
                    }
                }
            }
            let name = name.unwrap_or_else(|| match (&prompt, &image) {
                (Some(text), _) => jobs::name_from_prompt(text),
                (None, Some(image)) => image.file_stem().and_then(|s| s.to_str()).unwrap_or("Untitled").to_string(),
                (None, None) => "Untitled".to_string(),
            });
            hub.register(&id, &name, params, &uploads, prompt.as_deref(), review);
            term::print(&format!("{} {} {}", term::accent("Job"), term::bold(&name), term::dim(&format!("({id})"))));
            follow(&hub, &id, || hub.enqueue(&id, None, false)).await
        }
        Cmd::Rerun { job, from, set } => {
            let current = hub.get(&job).ok_or_else(|| format!("no job {job:?} (only jobs created by Anazurie can be run again)"))?;
            let changes = with_changes(&current.params, &parse_sets(&set)?);
            follow(&hub, &job, || hub.rerun(&job, &from, &changes)).await
        }
        Cmd::Continue { job, set } => {
            let current = hub.get(&job).ok_or_else(|| format!("no job {job:?}"))?;
            if let Value::Object(by_stage) = parse_sets(&set)? {
                for (stage, changes) in &by_stage {
                    let mut settings = current.params.get(stage).and_then(Value::as_object).cloned().unwrap_or_default();
                    settings.extend(changes.as_object().ok_or("bad --set")?.clone());
                    hub.set_params(&job, stage, &settings)?;
                }
            }
            follow(&hub, &job, || hub.resume(&job)).await
        }
        Cmd::Clip { job, files } => {
            let dir = hub.job_dir(&job).ok_or_else(|| format!("no job {job:?}"))?;
            for file in &files {
                let data = std::fs::read(file).map_err(|e| format!("{}: {e}", file.display()))?;
                let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let (kept, animations) = fbx::add_clip(&dir, name, &data).map_err(|e| format!("{}: {e}", file.display()))?;
                term::print(&format!("{} {kept}: {}", term::accent("Kept"), animations.join(", ")));
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Serve { port, open } => serve(hub, port, open).await.map(|_| ExitCode::SUCCESS),
    }
}

/// The whole settings of each stage that `--set` touches: the job's own, with the changes in them. A stage's settings are
/// replaced as a whole, so sending only the changes would put all its others back to their defaults.
fn with_changes(params: &Map<String, Value>, sets: &Value) -> Map<String, Value> {
    let mut whole = Map::new();
    for (stage, changes) in sets.as_object().into_iter().flatten() {
        let mut settings = params.get(stage).and_then(Value::as_object).cloned().unwrap_or_default();
        settings.extend(changes.as_object().cloned().unwrap_or_default());
        whole.insert(stage.clone(), Value::Object(settings));
    }
    whole
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    term::init(cli.color);
    match run(cli).await {
        Ok(code) => code,
        Err(e) => {
            term::clear_status();
            term::error(&e);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_link_to_the_page_is_for_its_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let file = std::env::temp_dir().join(format!("anazurie-link-{}", std::process::id()));
        std::fs::write(&file, "an old one, open to all").unwrap();
        leave(&file, "http://127.0.0.1:1/?token=a").unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "http://127.0.0.1:1/?token=a");
        assert_eq!(std::fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn a_rerun_keeps_the_other_settings() {
        let params = Map::from_iter([("retopo".to_string(), serde_json::json!({"enabled": true, "seed": 3})), ("rig".to_string(), serde_json::json!({"enabled": true}))]);
        let whole = with_changes(&params, &parse_sets(&["retopo.seed=4".into(), "bake.size=1024".into()]).unwrap());
        assert_eq!(Value::Object(whole), serde_json::json!({"retopo": {"enabled": true, "seed": 4}, "bake": {"size": 1024}}));
    }

    #[test]
    fn set_pairs() {
        let v = parse_sets(&["geometry.max_tokens=75000".into(), "geometry.enhance=true".into(), "texture.image=input/a.png".into()]).unwrap();
        assert_eq!(v["geometry"]["max_tokens"], 75000);
        assert_eq!(v["geometry"]["enhance"], true);
        assert_eq!(v["texture"]["image"], "input/a.png");
        let placed = r#"{"skeleton":"ab","at":{"3":[0,1,2]}}"#;
        assert_eq!(parse_sets(&[format!("rig.joints={placed}")]).unwrap()["rig"]["joints"], placed);
        assert!(parse_sets(&["nodot=1".into()]).is_err());
        assert!(parse_sets(&["a.b".into()]).is_err());
    }

    #[test]
    fn set_wins_over_preset() {
        let base = serde_json::json!({"bridge": {"target_faces": 20000}, "texture": {"texture_size": 2048}});
        let over = parse_sets(&["bridge.target_faces=50000".into(), "bake.size=1024".into()]).unwrap();
        let v = overlay(base.as_object().unwrap(), &over);
        assert_eq!(v["bridge"]["target_faces"], 50000);
        assert_eq!(v["texture"]["texture_size"], 2048);
        assert_eq!(v["bake"]["size"], 1024);
    }
}
