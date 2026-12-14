//! `studio`: runs the 3DStudio pipeline from the command line or serves the local UI.

mod http;
mod jobs;
mod manifest;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use serde_json::{Map, Value};

use jobs::{Hub, Job, Status, Upload};

#[derive(Parser)]
#[command(name = "studio", version, about = "3DStudio: photo to textured 3D model, on this machine")]
struct Cli {
    /// Project folder (the one containing stages/). Found automatically when omitted.
    #[arg(long, env = "STUDIO_ROOT", global = true)]
    root: Option<PathBuf>,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List the stages and their settings.
    Stages,
    /// List the presets and what each one changes.
    Presets,
    /// Turn one photo into a textured model and wait for it.
    Run {
        /// PNG, JPEG or WebP photo.
        image: PathBuf,
        /// Name shown for the job.
        #[arg(long)]
        name: Option<String>,
        /// Optional clay render or normal map of the same view.
        #[arg(long)]
        clay_image: Option<PathBuf>,
        /// Optional rough mesh of your own (GLB, OBJ or PLY); skips the rough-shape model.
        #[arg(long)]
        coarse_mesh: Option<PathBuf>,
        /// Photo of the object's right side, for the texture.
        #[arg(long)]
        view_right: Option<PathBuf>,
        /// Photo of the back, for the texture.
        #[arg(long)]
        view_back: Option<PathBuf>,
        /// Photo of the object's left side, for the texture.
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
        /// Stop to check the cut-out and the rough shape; go on with `studio continue <job>`.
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
    /// Serve the browser UI on this machine only.
    Serve {
        #[arg(long, default_value_t = 7860)]
        port: u16,
    },
}

fn find_root(given: Option<PathBuf>) -> Result<PathBuf, String> {
    let is_root = |p: &Path| p.join("stages").join("stagelib.py").is_file();
    if let Some(root) = given {
        return if is_root(&root) { Ok(root) } else { Err(format!("{} is not a 3DStudio folder", root.display())) };
    }
    let starts = [std::env::current_dir().ok(), std::env::current_exe().ok()];
    for start in starts.into_iter().flatten() {
        if let Some(found) = start.ancestors().find(|p| is_root(p)) {
            return Ok(found.to_path_buf());
        }
    }
    Err("could not find the 3DStudio folder; run from inside it or pass --root".into())
}

/// Parse `stage.key=value` pairs into `{stage: {key: value}}`.
fn parse_sets(sets: &[String]) -> Result<Value, String> {
    let mut out = Map::new();
    for item in sets {
        let (path, raw) = item.split_once('=').ok_or_else(|| format!("--set {item}: expected STAGE.KEY=VALUE"))?;
        let (stage, key) = path.split_once('.').ok_or_else(|| format!("--set {item}: expected STAGE.KEY=VALUE"))?;
        let value = serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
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

/// Print progress until the job stops; Ctrl-C cancels it.
async fn follow(hub: &Arc<Hub>, id: &str) -> ExitCode {
    let mut events = hub.subscribe();
    let mut last = String::new();
    let mut interrupted = false;
    loop {
        let job: Option<Job> = tokio::select! {
            message = events.recv() => match message {
                Ok(text) => serde_json::from_str::<Job>(&text).ok().filter(|j| j.id == id),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => hub.get(id),
                Err(_) => return ExitCode::FAILURE,
            },
            _ = tokio::signal::ctrl_c(), if !interrupted => {
                interrupted = true;
                eprintln!("Stopping…");
                let _ = hub.cancel(id);
                None
            }
        };
        let Some(job) = job.or_else(|| interrupted.then(|| hub.get(id)).flatten()) else { continue };
        for m in &hub.manifests {
            let Some(s) = job.stages.get(&m.name) else { continue };
            if s.status == Status::Running {
                let line = format!(
                    "{:<9} {:>3.0}%  {}",
                    m.name,
                    s.fraction.unwrap_or(0.0) * 100.0,
                    s.message.as_deref().unwrap_or("")
                );
                if line != last {
                    println!("{line}");
                    last = line;
                }
            }
        }
        if !job.status.is_active() && hub.is_idle() {
            for m in &hub.manifests {
                let Some(s) = job.stages.get(&m.name) else { continue };
                match (s.status, &s.error) {
                    (Status::Done, _) => println!("{:<9} done in {:.0} s", m.name, s.seconds.unwrap_or(0.0)),
                    (Status::Review, _) => println!("{:<9} ready to check in {:.0} s", m.name, s.seconds.unwrap_or(0.0)),
                    (Status::Failed, Some(e)) => println!("{:<9} FAILED: {e}", m.name),
                    (status, _) => println!("{:<9} {status:?}", m.name),
                }
            }
            let dir = hub.root.join("jobs").join(id);
            if job.status == Status::Review {
                println!("Look at the result, then: studio continue {id}   (or: studio rerun {id} --from <stage> for another try)");
            }
            return if matches!(job.status, Status::Done | Status::Review) {
                for m in &hub.manifests {
                    if let Some(s) = job.stages.get(&m.name) {
                        for (key, rel) in &s.outputs {
                            println!("  {}.{key}: {}", m.name, dir.join(rel).display());
                        }
                    }
                }
                ExitCode::SUCCESS
            } else {
                println!("Logs: {}", dir.join("logs").display());
                ExitCode::FAILURE
            };
        }
    }
}

async fn serve(hub: Arc<Hub>, port: u16) -> Result<(), String> {
    let token = jobs::new_token().map_err(|e| e.to_string())?;
    let app = Arc::new(http::App { hub: hub.clone(), token: token.clone(), port });
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port))
        .await
        .map_err(|e| format!("could not listen on 127.0.0.1:{port}: {e}"))?;
    hub.spawn_worker();
    println!("3DStudio is running. Open this link in your browser:\n\n  http://127.0.0.1:{port}/?token={token}\n\nPress Ctrl-C to stop.");
    let stop = {
        let hub = hub.clone();
        async move {
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("Stopping…");
            hub.cancel_all();
            // Give a running stage a moment to shut its processes down.
            for _ in 0..150 {
                if hub.is_idle() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
        }
    };
    tokio::select! {
        result = axum::serve(listener, http::router(app)) => result.map_err(|e| e.to_string()),
        _ = stop => Ok(()),
    }
}

async fn run(cli: Cli) -> Result<ExitCode, String> {
    let root = find_root(cli.root)?;
    // Listing needs no job queue, so it works while the server is running.
    if matches!(cli.command, Cmd::Stages | Cmd::Presets) {
        let manifests = manifest::load_all(&root)?;
        if matches!(cli.command, Cmd::Stages) {
            for m in &manifests {
                println!("{} — {}\n  {}", m.name, m.title, m.description);
                for s in &m.settings {
                    let default = s.default.as_ref().map_or(String::new(), |d| format!(" (default {d})"));
                    println!("    {}.{} [{}]{default}  {}", m.name, s.key, s.kind, s.label.as_deref().unwrap_or(""));
                }
            }
        } else {
            for p in manifest::load_presets(&root, &manifests)? {
                println!("{} — {}\n  {}", p.name, p.title, p.description);
                for (stage, settings) in &p.settings {
                    for (key, value) in settings.as_object().into_iter().flatten() {
                        println!("    {stage}.{key} = {value}");
                    }
                }
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    let hub = Hub::open(root)?;
    match cli.command {
        Cmd::Stages | Cmd::Presets => Ok(ExitCode::SUCCESS),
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
            println!("Freed {:.1} MB", total as f64 / 1e6);
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Run { image, name, clay_image, coarse_mesh, view_right, view_back, view_left, view_top, view_bottom, preset, set, review } => {
            let base = match &preset {
                None => Map::new(),
                Some(name) => {
                    let found = hub.presets.iter().find(|p| &p.name == name);
                    found.ok_or_else(|| format!("no preset {name:?}; see `studio presets`"))?.settings.clone()
                }
            };
            let params = hub.validate_params(&overlay(&base, &parse_sets(&set)?))?;
            let (id, dir) = hub.new_job_dir()?;
            let given = [
                (Upload::Image, Some(image.clone())),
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
            let name = name.unwrap_or_else(|| image.file_stem().and_then(|s| s.to_str()).unwrap_or("Untitled").to_string());
            hub.register(&id, &name, params, &uploads, review);
            println!("Job {id}");
            hub.spawn_worker();
            hub.enqueue(&id, None, false)?;
            Ok(follow(&hub, &id).await)
        }
        Cmd::Rerun { job, from, set } => {
            if hub.get(&job).is_none() {
                return Err(format!("no job {job:?} (only jobs created by studio can be run again)"));
            }
            if let Value::Object(by_stage) = parse_sets(&set)? {
                for (stage, settings) in &by_stage {
                    hub.set_params(&job, stage, settings.as_object().ok_or("bad --set")?)?;
                }
            }
            hub.spawn_worker();
            hub.enqueue(&job, Some(&from), false)?;
            Ok(follow(&hub, &job).await)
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
            hub.spawn_worker();
            hub.resume(&job)?;
            Ok(follow(&hub, &job).await)
        }
        Cmd::Serve { port } => serve(hub, port).await.map(|_| ExitCode::SUCCESS),
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    match run(Cli::parse()).await {
        Ok(code) => code,
        Err(e) => {
            eprintln!("studio: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_pairs() {
        let v = parse_sets(&["geometry.max_tokens=75000".into(), "geometry.enhance=true".into(), "texture.image=input/a.png".into()]).unwrap();
        assert_eq!(v["geometry"]["max_tokens"], 75000);
        assert_eq!(v["geometry"]["enhance"], true);
        assert_eq!(v["texture"]["image"], "input/a.png");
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
