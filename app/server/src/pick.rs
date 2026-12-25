//! Picking parts by clicking on a finished model (stages/parts/pick.py). The program that answers clicks holds a network
//! on the graphics card, so there is one at a time, for one model, and only while someone is clicking: it ends when the
//! tool is closed, after a while without clicks, and before a job or a setup script starts.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::jobs::{self, Hub};
use crate::models::Shelf;

/// Reading the network and drawing a large model takes about ten seconds.
const PATIENCE: Duration = Duration::from_secs(120);
const IDLE: Duration = Duration::from_secs(300);
/// Where a job keeps the answers to its clicks; the parts stage reads them.
const KEPT: &str = "picks";
const MOST_PIECES: usize = 200;

struct Helper {
    model: PathBuf,
    child: Child,
    ask: ChildStdin,
    answers: Lines<BufReader<ChildStdout>>,
    used: Instant,
}

#[derive(Default)]
pub struct Picker(Mutex<Option<Helper>>);

impl Picker {
    /// End the program and wait until it has let go of the graphics card.
    pub async fn close(&self) {
        if let Some(helper) = self.0.lock().await.take() {
            end(helper).await;
        }
    }
}

async fn end(mut helper: Helper) {
    let _ = helper.child.start_kill();
    let _ = helper.child.wait().await;
}

/// The finished model of a job, the one the parts stage splits.
fn model_of(hub: &Hub, id: &str) -> Option<PathBuf> {
    let job = hub.get(id)?;
    let file = ["bake", "texture"].iter().find_map(|stage| job.stages.get(*stage)?.outputs.get("mesh"))?;
    let path = hub.job_dir(id)?.join(file);
    path.is_file().then_some(path)
}

fn last_line(log: &Path) -> String {
    let text = std::fs::read(log).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    text.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("no error message was printed").chars().take(400).collect()
}

/// The triangles of the part that these pieces make, as pick.py writes them. Without pieces it only gets ready.
pub async fn answer(hub: &Arc<Hub>, id: &str, pieces: &Value) -> Result<Value, String> {
    if pieces.as_array().is_none_or(|p| p.len() > MOST_PIECES) {
        return Err(format!("a part is a list of at most {MOST_PIECES} pieces"));
    }
    let model = model_of(hub, id).ok_or("this job has no finished model to pick parts of")?;
    let needs = hub.manifest("parts").and_then(|m| m.requires.iter().find(|r| r.model.as_deref() == Some("geosam2")));
    if let Some(why) = needs.and_then(|r| Shelf::open(&hub.root, &hub.models).problem(r)) {
        return Err(format!("{why}. Choose it under Models; it takes 0.3 GB."));
    }
    let mut slot = hub.picker.0.lock().await; // one click after the other
    // Held by a running job and by a setup script, so neither can begin in the middle of a click.
    let Ok(_programs) = hub.programs.try_lock() else {
        return Err("Picking parts needs the graphics card, which is at work. Go on when the running job or setup is done; your clicks are kept.".into());
    };
    if slot.as_ref().is_some_and(|h| h.model != model)
        && let Some(other) = slot.take()
    {
        end(other).await;
    }
    let dir = hub.job_dir(id).ok_or("no such job")?;
    let log = dir.join("logs").join("pick.log");
    if slot.is_none() {
        let mut helper = start(hub, &dir, model, &log).map_err(|e| format!("could not start the part picker: {e}"))?;
        next(&mut helper, &log).await?; // it says when it is ready
        *slot = Some(helper);
        tokio::spawn(end_when_idle(hub.clone()));
    }
    let Some(helper) = slot.as_mut() else { return Err("the part picker stopped".into()) };
    helper.used = Instant::now();
    let line = format!("{}\n", json!({ "pieces": pieces }));
    let sent = helper.ask.write_all(line.as_bytes()).await;
    let got = match sent {
        Ok(()) => next(helper, &log).await,
        Err(_) => Err(format!("the part picker stopped: {}", last_line(&log))),
    };
    match got {
        Err(why) => {
            if let Some(broken) = slot.take() {
                end(broken).await;
            }
            Err(why)
        }
        Ok(said) => match said.get("problem").and_then(Value::as_str) {
            Some(why) => Err(why.to_string()),
            None => Ok(said),
        },
    }
}

fn start(hub: &Hub, dir: &Path, model: PathBuf, log: &Path) -> std::io::Result<Helper> {
    std::fs::create_dir_all(dir.join("logs"))?;
    let stages = hub.root.join("stages");
    let mut child = Command::new(hub.root.join("scripts").join("capped.sh"))
        .arg(stages.join("geometry/.venv/bin/python"))
        .arg("-u")
        .arg(stages.join("parts/pick.py"))
        .arg("serve")
        .arg(&model)
        .arg(dir.join(KEPT))
        .env("STUDIO_MEM_MAX", "10G")
        .env("STUDIO_UNIT", format!("studio-pick-{}", jobs::new_token()?.chars().take(12).collect::<String>()))
        .current_dir(stages.join("parts"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(std::fs::File::create(log)?)
        .kill_on_drop(true)
        .spawn()?;
    let gone = || std::io::Error::other("its pipes are missing");
    let ask = child.stdin.take().ok_or_else(gone)?;
    let answers = BufReader::new(child.stdout.take().ok_or_else(gone)?).lines();
    Ok(Helper { model, child, ask, answers, used: Instant::now() })
}

async fn next(helper: &mut Helper, log: &Path) -> Result<Value, String> {
    match tokio::time::timeout(PATIENCE, helper.answers.next_line()).await {
        Err(_) => Err("the part picker did not answer in time".into()),
        Ok(Ok(Some(line))) => serde_json::from_str(&line).map_err(|_| "the part picker gave an answer that cannot be read".into()),
        Ok(_) => Err(format!("the part picker stopped: {}", last_line(log))),
    }
}

async fn end_when_idle(hub: Arc<Hub>) {
    loop {
        tokio::time::sleep(Duration::from_secs(20)).await;
        let mut slot = hub.picker.0.lock().await;
        match slot.as_ref() {
            None => return,
            Some(helper) if helper.used.elapsed() > IDLE => {
                if let Some(helper) = slot.take() {
                    end(helper).await;
                }
                return;
            }
            Some(_) => {}
        }
    }
}
