//! The models Anazurie can use (`stages/models.toml`), which of them the user
//! accepted the licence of (`models/accepted.json`), and the questions that
//! ask for it. Nothing is downloaded before its licence has been accepted.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::manifest::{present, Manifest, Requirement};
use crate::{sysinfo, term};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Terms {
    /// May be used commercially.
    Open,
    /// May be used commercially within limits.
    Conditions,
    /// Not for commercial use.
    NonCommercial,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub title: String,
    #[serde(rename = "use")]
    pub purpose: String,
    /// A job needs at least one model of each group.
    #[serde(default)]
    pub group: Option<String>,
    pub size_gb: f64,
    pub licence: String,
    pub url: String,
    pub terms: Terms,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub sets: Vec<String>,
    #[serde(default)]
    pub needs: Vec<String>,
    #[serde(default)]
    pub files: Vec<String>,
    /// Setup scripts that fetch or install it.
    #[serde(default, skip_serializing)]
    pub run: Vec<String>,
}

impl Model {
    pub fn installed(&self, root: &Path) -> bool {
        self.files.iter().all(|f| present(root, f)) && self.run.iter().all(|c| setup(root, c) != Setup::Unfinished)
    }

    /// It works, but the script that installed it has changed since.
    fn outdated(&self, root: &Path) -> bool {
        self.installed(root) && self.run.iter().any(|c| setup(root, c) == Setup::Outdated)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Setup {
    /// Never run, or it broke off.
    Unfinished,
    /// Finished, but the script or its list of versions is another one now.
    Outdated,
    Done,
}

/// How far a setup script got on this computer, from the note that scripts/setup-done.sh writes as its last step.
fn setup(root: &Path, command: &str) -> Setup {
    let mut words = command.split_whitespace();
    let script = words.next().unwrap_or_default();
    let name = Path::new(script).file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    if !name.starts_with("setup-") {
        return Setup::Done; // a helper that makes a file; the list of files covers it
    }
    let Ok(note) = std::fs::read(root.join("stages/.setup").join(format!("{name}{}", words.collect::<String>()))) else {
        return Setup::Unfinished;
    };
    let mut now = std::fs::read(root.join(script)).unwrap_or_default();
    now.extend(std::fs::read(root.join(format!("scripts/versions/{}.txt", name.trim_start_matches("setup-")))).unwrap_or_default());
    if now == note { Setup::Done } else { Setup::Outdated }
}

#[derive(Deserialize)]
struct ModelFile {
    model: Vec<Model>,
}

pub fn parse(text: &str) -> Result<Vec<Model>, String> {
    let models = toml::from_str::<ModelFile>(text).map_err(|e| e.to_string())?.model;
    for (i, m) in models.iter().enumerate() {
        if models[..i].iter().any(|o| o.id == m.id) {
            return Err(format!("model {:?} is listed twice", m.id));
        }
        if let Some(unknown) = m.needs.iter().find(|n| !models.iter().any(|o| &o.id == *n)) {
            return Err(format!("model {:?} needs {unknown:?}, which is not listed", m.id));
        }
    }
    Ok(models)
}

pub fn load(root: &Path) -> Result<Vec<Model>, String> {
    let path = root.join("stages/models.toml");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

// -- what was accepted -------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Acceptance {
    pub licence: String,
    pub url: String,
    /// Seconds since 1970.
    pub at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Accepted {
    /// The models chosen last. Only these are used; an accepted licence alone is not enough.
    #[serde(default)]
    pub using: BTreeSet<String>,
    #[serde(default)]
    pub accepted: BTreeMap<String, Acceptance>,
}

impl Accepted {
    /// `None` when the question has not been answered on this computer yet.
    pub fn read(root: &Path) -> Result<Option<Accepted>, String> {
        let path = root.join("models/accepted.json");
        match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    fn write(&self, root: &Path) -> Result<(), String> {
        let dir = root.join("models");
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&dir)
            .and_then(|_| std::fs::write(dir.join("accepted.json.tmp"), text + "\n"))
            .and_then(|_| std::fs::rename(dir.join("accepted.json.tmp"), dir.join("accepted.json")))
            .map_err(|e| format!("could not save your answers in {}: {e}", dir.display()))
    }

    /// True when this model's licence, as it is listed now, was accepted.
    /// A model whose licence changed in the list has to be accepted again.
    pub fn has(&self, model: &Model) -> bool {
        self.accepted.get(&model.id).is_some_and(|a| a.licence == model.licence)
    }

    fn add(&mut self, model: &Model) {
        let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.accepted.insert(model.id.clone(), Acceptance { licence: model.licence.clone(), url: model.url.clone(), at });
    }
}

// -- what a job may use ------------------------------------------------------

/// The model list with what is accepted and on disk right now.
pub struct Shelf<'a> {
    pub root: &'a Path,
    pub models: &'a [Model],
    pub accepted: Accepted,
}

impl<'a> Shelf<'a> {
    pub fn open(root: &'a Path, models: &'a [Model]) -> Shelf<'a> {
        // An unreadable record counts as nothing accepted.
        Shelf { root, models, accepted: Accepted::read(root).ok().flatten().unwrap_or_default() }
    }

    /// Why a stage cannot use what `r` asks for, or `None` when it can.
    pub fn problem(&self, r: &Requirement) -> Option<String> {
        if let Some(model) = r.model.as_ref().and_then(|id| self.models.iter().find(|m| &m.id == id)) {
            let family = std::iter::once(model).chain(model.needs.iter().filter_map(|n| self.models.iter().find(|m| &m.id == n)));
            for m in family {
                if !self.accepted.has(m) {
                    return Some(format!("the licence of {} has not been accepted", m.title));
                }
                if !self.accepted.using.contains(&m.id) {
                    return Some(format!("{} is not among the models you chose", m.title));
                }
                if !m.installed(self.root) {
                    return Some(format!("{} has not been downloaded", m.title));
                }
            }
        }
        r.files.iter().any(|f| !present(self.root, f)).then(|| format!("{} is not set up", r.name))
    }

    /// The first choice of `key` (in the order of the stage's `requires`) that can be used.
    fn automatic(&self, m: &Manifest, key: &str) -> Result<String, String> {
        let mut tried: Vec<(String, Option<String>)> = Vec::new();
        for r in &m.requires {
            let Some(value) = r.when_value(key) else { continue };
            let problem = self.problem(r);
            match tried.iter_mut().find(|(v, _)| v == value) {
                Some((_, p)) => *p = p.take().or(problem),
                None => tried.push((value.to_string(), problem)),
            }
        }
        match tried.iter().find(|(_, p)| p.is_none()) {
            Some((value, _)) => Ok(value.clone()),
            None => Err(format!(
                "no model is set up for it ({})",
                tried.into_iter().filter_map(|(_, p)| p).collect::<Vec<_>>().join("; ")
            )),
        }
    }

    /// The stage's settings with every "auto" replaced by the model it stands
    /// for, or a message when the stage needs a model it may not use.
    pub fn resolve(&self, m: &Manifest, given: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let mut params = given.clone();
        for s in &m.settings {
            let value = params.get(&s.key).or(s.default.as_ref()).and_then(Value::as_str);
            if value == Some("auto") && m.requires.iter().any(|r| r.when_value(&s.key).is_some()) {
                let picked = self.automatic(m, &s.key).map_err(|e| format!("{}: {e}. Run `scripts/studio.sh models` to choose one", m.title))?;
                params.insert(s.key.clone(), Value::String(picked));
            }
        }
        for r in m.requires.iter().filter(|r| r.applies(m, &params)) {
            if let Some(problem) = self.problem(r) {
                let how = if r.model.is_some() { "Run `scripts/studio.sh models`".to_string() } else { format!("Run {}", r.setup.as_deref().unwrap_or("its setup script")) };
                return Err(format!("{}: {problem}. {how}", m.title));
            }
        }
        Ok(params)
    }

    /// The stage's default settings with each "auto" replaced where a model for it can be used.
    pub fn resolve_auto(&self, m: &Manifest) -> Map<String, Value> {
        let autos = m.settings.iter().filter(|s| s.default.as_ref().and_then(Value::as_str) == Some("auto"));
        autos
            .filter_map(|s| {
                let first = m.requires.iter().find_map(|r| r.when_value(&s.key))?;
                let value = self.automatic(m, &s.key).unwrap_or_else(|_| first.to_string());
                Some((s.key.clone(), Value::String(value)))
            })
            .collect()
    }

    /// For the page: `setting=value` choices that cannot be used, and why.
    pub fn unavailable(&self, m: &Manifest) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for r in &m.requires {
            let Some(problem) = self.problem(r) else { continue };
            match &r.when {
                Some(when) if !when.contains(" + ") => out.entry(when.clone()).or_insert(problem),
                Some(_) => continue,
                None => out.entry("enabled=true".into()).or_insert(problem),
            };
        }
        for s in m.settings.iter().filter(|s| s.default.as_ref().and_then(Value::as_str) == Some("auto")) {
            if m.requires.iter().any(|r| r.when_value(&s.key).is_some())
                && let Err(problem) = self.automatic(m, &s.key) {
                    out.entry("enabled=true".into()).or_insert(problem);
                }
        }
        out
    }
}

// -- choosing ----------------------------------------------------------------

/// `ids` and everything they need, in the order of the list.
pub fn with_needs(models: &[Model], ids: &BTreeSet<String>) -> Vec<Model> {
    let mut all = ids.clone();
    loop {
        let more: Vec<String> = models.iter().filter(|m| all.contains(&m.id)).flat_map(|m| m.needs.clone()).filter(|n| !all.contains(n)).collect();
        if more.is_empty() {
            return models.iter().filter(|m| all.contains(&m.id)).cloned().collect();
        }
        all.extend(more);
    }
}

/// A model that made a stage's result, as a job notes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsedModel {
    pub id: String,
    pub title: String,
    pub terms: Terms,
    pub licence: String,
    pub url: String,
    #[serde(default)]
    pub note: Option<String>,
}

/// The models a finished stage used: those its result names (`used_models`, or the one `model`), otherwise all its settings ask for.
pub fn used(models: &[Model], m: &Manifest, params: &Value, result: &Value) -> Vec<UsedModel> {
    let known = |id: &str| models.iter().any(|x| x.id == id);
    let named = result.pointer("/metrics/used_models").and_then(Value::as_array);
    let one = result.pointer("/metrics/model").and_then(Value::as_str).filter(|id| known(id));
    let ids: BTreeSet<String> = match (named, one) {
        (Some(list), _) => list.iter().filter_map(Value::as_str).map(String::from).collect(),
        (None, Some(id)) => BTreeSet::from([id.to_string()]),
        (None, None) => {
            let params = params.as_object().cloned().unwrap_or_default();
            m.requires.iter().filter(|r| r.applies(m, &params)).filter_map(|r| r.model.clone()).collect()
        }
    };
    with_needs(models, &ids)
        .into_iter()
        .map(|x| UsedModel { id: x.id, title: x.title, terms: x.terms, licence: x.licence, url: x.url, note: x.note })
        .collect()
}

/// Whether what these models made may be used commercially, in one line; `None` when every licence allows it.
pub fn commercial_note<'a>(used: impl Iterator<Item = &'a UsedModel> + Clone) -> Option<String> {
    let titles = |t: Terms| used.clone().filter(|m| m.terms == t).map(|m| m.title.as_str()).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>().join(", ");
    let (not, conditions) = (titles(Terms::NonCommercial), titles(Terms::Conditions));
    if !not.is_empty() {
        Some(format!("Made with models for non-commercial use only: {not}"))
    } else if !conditions.is_empty() {
        Some(format!("Made with models that allow commercial use with conditions: {conditions}"))
    } else {
        None
    }
}

/// Groups a job cannot do without that none of `picked` belongs to.
pub fn missing_groups(models: &[Model], picked: &[Model]) -> Vec<String> {
    let groups: Vec<&String> = models.iter().filter_map(|m| m.group.as_ref()).collect();
    let mut out: Vec<String> = Vec::new();
    for g in groups {
        if !picked.iter().any(|m| m.group.as_ref() == Some(g)) && !out.contains(g) {
            out.push(g.clone());
        }
    }
    out
}

fn to_download(root: &Path, picked: &[Model]) -> f64 {
    picked.iter().filter(|m| !m.installed(root)).map(|m| m.size_gb).sum()
}

fn terms_label(t: Terms) -> String {
    match t {
        Terms::Open => term::green("commercial use allowed"),
        Terms::Conditions => term::yellow("commercial use with conditions"),
        Terms::NonCommercial => term::red("NON-COMMERCIAL ONLY"),
    }
}

fn model_lines(root: &Path, accepted: &Accepted, m: &Model, lead: &str) -> Vec<String> {
    let state = match (m.files.is_empty(), m.installed(root)) {
        (true, _) => term::dim("part of other downloads"),
        (_, true) => term::green("on this computer"),
        _ => format!("{:.1} GB", m.size_gb),
    };
    let tick = match (accepted.has(m), accepted.using.contains(&m.id)) {
        (true, true) => term::green(" · in use"),
        (true, false) => term::dim(" · accepted before"),
        _ => String::new(),
    };
    let pad = " ".repeat(term::visible_len(lead));
    let mut out = vec![
        format!("{lead}{} {}  {state}{tick}", term::bold(&m.title), term::dim(&format!("({})", m.id))),
        format!("{pad}{}", m.purpose),
        format!("{pad}{} · {}", m.licence, terms_label(m.terms)),
    ];
    if let Some(note) = &m.note {
        out.push(format!("{pad}{}", term::yellow(note)));
    }
    out.push(format!("{pad}{}", term::dim(&m.url)));
    out
}

pub fn print_list(root: &Path, models: &[Model]) -> Result<(), String> {
    let accepted = Accepted::read(root)?.unwrap_or_default();
    for m in models {
        println!("{}\n", model_lines(root, &accepted, m, "  ").join("\n"));
    }
    Ok(())
}

/// Ask a question and read one line; `None` at the end of the input.
fn ask(question: &str) -> Option<String> {
    print!("{question} ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    match std::io::stdin().lock().read_line(&mut line) {
        Ok(n) if n > 0 => Some(line.trim().to_string()),
        _ => None,
    }
}

fn yes(question: &str) -> bool {
    loop {
        match ask(&format!("{question} {}", term::dim("[yes/no]"))).map(|a| a.to_lowercase()).as_deref() {
            Some("yes" | "y") => return true,
            Some("no" | "n") | None => return false,
            _ => println!("  Please type yes or no."),
        }
    }
}

/// Show the licences that still need an answer and record each one accepted.
/// Returns the models that may be used; declining one leaves out what needs it.
/// They become the models in use, next to the earlier ones when `adding`.
fn accept(root: &Path, picked: Vec<Model>, adding: bool) -> Result<Vec<Model>, String> {
    let mut accepted = Accepted::read(root)?.unwrap_or_default();
    let open: Vec<&Model> = picked.iter().filter(|m| m.terms == Terms::Open && !accepted.has(m)).collect();
    let special: Vec<&Model> = picked.iter().filter(|m| m.terms != Terms::Open && !accepted.has(m)).collect();
    if !open.is_empty() || !special.is_empty() {
        println!("\n{}", term::accent("Licences"));
        println!("  These models are made by others and are not part of Anazurie. They are downloaded from");
        println!("  our mirror, or from their publishers when the mirror cannot be reached. Either way the publishers'");
        println!("  terms apply, and you are the one who has to keep to them.");
        println!("  The lines below are short summaries, not legal advice: read the licences at the links.");
    }
    let mut declined: BTreeSet<String> = BTreeSet::new();
    if !open.is_empty() {
        println!("\n  Open licences, which allow commercial use:");
        for m in &open {
            println!("    {} {} {}", term::pad(&term::bold(&m.title), 34), term::pad(&m.licence, 24), term::dim(&m.url));
        }
        if yes(&format!("\n  Do you accept {}?", if open.len() == 1 { "this licence" } else { "these licences" })) {
            open.iter().for_each(|m| accepted.add(m));
        } else {
            declined.extend(open.iter().map(|m| m.id.clone()));
        }
    }
    for m in special {
        println!("\n{}", model_lines(root, &accepted, m, "  ").join("\n"));
        if yes(&format!("\n  Do you accept the {} for {}?", m.licence, m.title)) {
            accepted.add(m);
        } else {
            declined.insert(m.id.clone());
        }
    }
    let allowed = |m: &Model| !declined.contains(&m.id) && with_needs(&picked, &BTreeSet::from([m.id.clone()])).iter().all(|n| !declined.contains(&n.id));
    let (keep, left_out): (Vec<Model>, Vec<Model>) = picked.iter().cloned().partition(allowed);
    if !adding {
        accepted.using.clear();
    }
    accepted.using.extend(keep.iter().map(|m| m.id.clone()));
    // Saved even when nothing was accepted, so the question is not asked at every start.
    accepted.write(root)?;
    if !left_out.is_empty() {
        println!("\n  Left out: {}.", left_out.iter().map(|m| m.title.as_str()).collect::<Vec<_>>().join(", "));
    }
    Ok(keep)
}

/// Programs that have to be there before models can be fetched and used.
/// Each with the space it takes in GB.
const ENVIRONMENTS: [(&str, &str, f64); 3] = [
    ("stages/geometry/.venv/bin/python", "scripts/setup-geometry.sh", 6.0),
    ("stages/bridge/.venv/bin/python", "scripts/setup-bridge.sh", 0.3),
    ("stages/texture/ComfyUI/main.py", "scripts/setup-texture.sh", 7.0),
];

/// Space for the Python environments that are still to be made, in GB.
fn programs_gb(root: &Path, wanted: &[&Model], scripts: &[&str]) -> f64 {
    let basic: f64 = ENVIRONMENTS.iter().filter(|(_, script, _)| scripts.contains(script)).map(|(_, _, gb)| gb).sum();
    // The three motion models share one.
    let own = [("stages/retopo/.venv", vec!["setup-retopo"], 7.0), ("stages/animate/.venv", vec!["setup-animate", "setup-kimodo", "setup-unimate"], 7.0),
        ("stages/parts/vendor/.venv", vec!["setup-parts"], 7.0)];
    let needed = |names: &[&str]| wanted.iter().any(|m| m.run.iter().any(|c| names.iter().any(|n| c.contains(n))));
    basic + own.iter().filter(|(folder, names, _)| !root.join(folder).exists() && needed(names)).map(|(_, _, gb)| gb).sum::<f64>()
}

/// What this computer is too small for, said before anything is downloaded.
fn too_small(gpus: &[sysinfo::Gpu], memory: Option<u64>) -> Vec<String> {
    let mut out = Vec::new();
    match gpus.first() {
        None => out.push("No NVIDIA graphics card was found (nvidia-smi did not answer). Every model needs one.".into()),
        Some(g) if g.total_mib < 11_000 => out.push(format!(
            "The {} has {:.0} GB of graphics memory. Anazurie was made for 12 GB; on this card most jobs will stop.",
            g.name, g.total_mib as f64 / 1024.0
        )),
        _ => {}
    }
    if let Some(bytes) = memory.filter(|b| *b < 24_000_000_000) {
        out.push(format!("This computer has {:.0} GB of memory. Painting a texture needs about 16 GB for itself, so 32 GB is advised.", bytes as f64 / 1e9));
    }
    out
}

fn unfinished(root: &Path) -> Vec<&'static str> {
    ENVIRONMENTS.iter().filter(|(file, script, _)| !root.join(file).exists() || setup(root, script) != Setup::Done).map(|(_, script, _)| *script).collect()
}

/// What to tell the user at the start when a setup broke off, or when an update brought newer programs.
pub fn setup_notice(root: &Path, models: &[Model]) -> Option<String> {
    let using = Accepted::read(root).ok().flatten()?.using;
    let old = models.iter().filter(|m| using.contains(&m.id) && m.outdated(root)).count();
    if old == 0 && unfinished(root).is_empty() {
        return None;
    }
    Some("some programs are not fully set up, or there are newer ones; run `scripts/studio.sh models` and keep your choice".into())
}

fn run_script(root: &Path, program: &str, args: &[&str]) -> Result<(), String> {
    let status = Command::new(root.join(program)).args(args).current_dir(root).status().map_err(|e| format!("could not start {program}: {e}"))?;
    if status.success() { Ok(()) } else { Err(format!("{program} {} did not finish", args.join(" "))) }
}

fn download(root: &Path, picked: &[Model]) -> Result<(), String> {
    let wanted: Vec<&Model> = picked.iter().filter(|m| !m.installed(root)).collect();
    let scripts = unfinished(root);
    let updates: Vec<&Model> = picked.iter().filter(|m| m.outdated(root)).collect();
    if wanted.is_empty() && scripts.is_empty() && updates.is_empty() {
        println!("\n  {} Everything you chose is on this computer.", term::green("✓"));
        return Ok(());
    }
    let total = to_download(root, picked);
    let programs = programs_gb(root, &wanted, &scripts);
    println!("\n{}", term::accent("Download"));
    for m in &wanted {
        println!("  {} {:>6.1} GB", term::pad(&term::bold(&m.title), 34), m.size_gb);
    }
    if !updates.is_empty() {
        println!("  {}", term::dim(&format!("and newer programs for {}", updates.iter().map(|m| m.title.as_str()).collect::<Vec<_>>().join(", "))));
    }
    if !scripts.is_empty() {
        println!("  {}", term::dim(&format!("and the programs that run them: up to {programs:.0} GB of Python environments")));
    }
    let free = sysinfo::free_space(root).map(|b| b as f64 / 1e9);
    println!("  {} {total:>6.1} GB{}", term::pad("Together", 34), free.map(|f| term::dim(&format!("   ({f:.0} GB free on this disk)"))).unwrap_or_default());
    if free.is_some_and(|f| f < total + programs + 5.0) {
        println!("  {}", term::red("That does not fit on this disk with room to work. Free some space, or choose fewer models."));
    }
    if !yes("\n  Download now?") {
        println!("  Nothing downloaded. Run `scripts/studio.sh models` when you are ready.");
        return Ok(());
    }
    for script in scripts {
        println!("\n{}", term::accent(&format!("━━ {script}")));
        run_script(root, script, &[])?;
    }
    for m in wanted.iter().chain(&updates) {
        println!("\n{}", term::accent(&format!("━━ {}", m.title)));
        run_script(root, "stages/texture/.venv/bin/python", &["scripts/get-model.py", &m.id])?;
        if !m.installed(root) {
            return Err(format!("{} was downloaded, but not every file is where it should be", m.title));
        }
    }
    println!("\n  {} All done.", term::green("✓"));
    Ok(())
}

fn pick_own(root: &Path, models: &[Model]) -> Option<BTreeSet<String>> {
    let accepted = Accepted::read(root).ok().flatten().unwrap_or_default();
    // Models that only come along with others are not offered by themselves.
    let offered: Vec<&Model> = models.iter().filter(|m| !m.files.is_empty()).collect();
    println!();
    for (i, m) in offered.iter().enumerate() {
        println!("{}\n", model_lines(root, &accepted, m, &format!("  {:>2}  ", i + 1)).join("\n"));
    }
    println!("  A job needs at least one model each for the cut-out, the rough shape, the detail and the texture.");
    println!("  Models that a choice depends on are added for you.");
    loop {
        let answer = ask("\n  Numbers of the models you want, for example 1 2 5:")?;
        let numbers: Option<Vec<usize>> =
            answer.split([' ', ',']).filter(|s| !s.is_empty()).map(|s| s.parse().ok().filter(|n| (1..=offered.len()).contains(n))).collect();
        match numbers {
            Some(n) if !n.is_empty() => {
                let ids: BTreeSet<String> = n.iter().map(|i| offered[i - 1].id.clone()).collect();
                let missing = missing_groups(models, &with_needs(models, &ids));
                if missing.is_empty() || yes(&format!("  No model for: {}. Jobs will not run without one. Go on anyway?", missing.join(", "))) {
                    return Some(ids);
                }
            }
            _ => println!("  Please type numbers between 1 and {}.", offered.len()),
        }
    }
}

/// Ask which models to use, have their licences accepted and download them.
/// Leaves everything as it is when the user decides later.
pub fn choose(root: &Path, models: &[Model]) -> Result<(), String> {
    let set = |name: &str| with_needs(models, &models.iter().filter(|m| m.sets.iter().any(|s| s == name)).map(|m| m.id.clone()).collect());
    let (commercial, best) = (set("commercial"), set("best"));
    let size = |picked: &[Model]| {
        let (all, left) = (picked.iter().map(|m| m.size_gb).sum::<f64>(), to_download(root, picked));
        if left < 0.05 { format!("{all:.0} GB, all on this computer") } else if all - left < 0.05 { format!("{all:.0} GB to download") } else { format!("{all:.0} GB, {left:.0} GB still to download") }
    };
    for why in too_small(&sysinfo::gpus(), sysinfo::memory().map(|m| m.total)) {
        println!("\n  {}", term::yellow(&why));
    }
    println!("\n{}", term::accent("Which models should Anazurie use?"));
    println!("  Anazurie comes without models. Choose the ones you want; nothing is downloaded until you have");
    println!("  accepted the licences, and you can change your mind later with `scripts/studio.sh models`.");
    println!("  Jobs use only what you choose here. Models left out later stay on the disk, unused.");
    println!("\n  {}  {} {}", term::bold("1"), term::bold("Commercial-friendly"), term::dim(&format!("· {}", size(&commercial))));
    println!("     Only models whose licences allow commercial use. The texture is clearly softer, and sometimes wrong in places.");
    println!("\n  {}  {} {}", term::bold("2"), term::bold("Best quality"), term::dim(&format!("· {}", size(&best))));
    println!("     {}", term::yellow("Some of these models may not be used commercially, or not in every country."));
    println!("\n  {}  {}", term::bold("3"), term::bold("Pick your own"));
    println!("\n  {}  {}", term::bold("4"), term::bold("Decide later"));
    println!("     Anazurie starts, but cannot run jobs yet.");
    let picked = loop {
        match ask("\n  Your choice [1-4]:").as_deref() {
            Some("1") => break commercial,
            Some("2") => break best,
            Some("3") => match pick_own(root, models) {
                Some(ids) => break with_needs(models, &ids),
                None => return Ok(()),
            },
            Some("4") | None => return Ok(()),
            _ => println!("  Please type 1, 2, 3 or 4."),
        }
    };
    let keep = accept(root, picked, false)?;
    let missing = missing_groups(models, &keep);
    if !missing.is_empty() {
        println!("\n  {}", term::yellow(&format!("Jobs cannot run yet: there is no model for {}.", missing.join(", "))));
    }
    download(root, &keep)
}

/// `studio models add <id>…`
pub fn add(root: &Path, models: &[Model], ids: &[String]) -> Result<(), String> {
    if let Some(unknown) = ids.iter().find(|id| !models.iter().any(|m| &m.id == *id)) {
        return Err(format!("no model {unknown:?}; see `studio models list`"));
    }
    let keep = accept(root, with_needs(models, &ids.iter().cloned().collect()), true)?;
    download(root, &keep)
}

/// True when someone is there to answer.
pub fn can_ask() -> bool {
    std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_computer_is_told_before_the_download() {
        let card = |total_mib| sysinfo::Gpu { name: "Card".into(), total_mib, used_mib: 0, driver: String::new(), utilization: None, temperature: None };
        assert!(too_small(&[card(12_282)], Some(33_000_000_000)).is_empty());
        assert_eq!(too_small(&[card(8_188)], Some(16_000_000_000)).len(), 2);
        assert_eq!(too_small(&[], None).len(), 1);
    }

    #[test]
    fn a_setup_that_broke_off_or_changed_is_noticed() {
        let root = folder("setup", &[]);
        std::fs::create_dir_all(root.join("scripts/versions")).unwrap();
        std::fs::create_dir_all(root.join("stages/.setup")).unwrap();
        std::fs::write(root.join("scripts/setup-a.sh"), "one").unwrap();
        std::fs::write(root.join("scripts/versions/a.txt"), "two").unwrap();
        assert_eq!(setup(&root, "scripts/setup-a.sh"), Setup::Unfinished);
        std::fs::write(root.join("stages/.setup/setup-a"), "onetwo").unwrap();
        assert_eq!(setup(&root, "scripts/setup-a.sh"), Setup::Done);
        assert_eq!(setup(&root, "scripts/setup-a.sh --more"), Setup::Unfinished);
        assert_eq!(setup(&root, "some/python scripts/convert.py"), Setup::Done);
        std::fs::write(root.join("scripts/versions/a.txt"), "three").unwrap();
        assert_eq!(setup(&root, "scripts/setup-a.sh"), Setup::Outdated);
        let _ = std::fs::remove_dir_all(root);
    }

    const LIST: &str = r#"
        [[model]]
        id = "open"
        title = "Open"
        use = "u"
        group = "texture"
        size_gb = 1
        licence = "MIT"
        url = "https://example.org"
        terms = "open"
        files = ["here/open"]
        [[model]]
        id = "base"
        title = "Base"
        use = "u"
        group = "shape"
        size_gb = 2
        licence = "L"
        url = "https://example.org"
        terms = "conditions"
        files = ["here/base"]
        [[model]]
        id = "sharp"
        title = "Sharp"
        use = "u"
        group = "texture"
        size_gb = 3
        licence = "NC"
        url = "https://example.org"
        terms = "noncommercial"
        needs = ["base"]
        files = ["here/sharp"]
    "#;
    #[test]
    fn a_result_names_the_models_that_made_it() {
        let models = parse(LIST).unwrap();
        let m: Manifest = toml::from_str(STAGE).unwrap();
        let ids = |params: Value, metrics: Value| {
            used(&models, &m, &params, &serde_json::json!({ "metrics": metrics })).into_iter().map(|u| u.id).collect::<Vec<_>>()
        };
        let sharp = serde_json::json!({ "painter": "sharp" });
        assert_eq!(ids(sharp.clone(), serde_json::json!({})), ["base", "sharp"]);
        assert_eq!(ids(sharp.clone(), serde_json::json!({ "model": "open" })), ["open"]);
        assert_eq!(ids(sharp.clone(), serde_json::json!({ "used_models": [] })), [""; 0]);
        let all = used(&models, &m, &sharp, &Value::Null);
        assert_eq!(commercial_note(all.iter()).unwrap(), "Made with models for non-commercial use only: Sharp");
        assert_eq!(commercial_note(all[..1].iter()).unwrap(), "Made with models that allow commercial use with conditions: Base");
        assert_eq!(commercial_note([].iter()), None);
    }

    const STAGE: &str = r#"
        name = "texture"
        title = "Texture"
        command = ["run"]
        [[settings]]
        key = "painter"
        type = "string"
        default = "auto"
        choices = ["auto", "sharp", "open"]
        [[requires]]
        model = "sharp"
        when = "painter=sharp"
        [[requires]]
        model = "open"
        when = "painter=open"
    "#;

    fn folder(name: &str, files: &[&str]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("anazurie-models-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("here")).unwrap();
        for f in files {
            std::fs::write(root.join("here").join(f), "x").unwrap();
        }
        root
    }

    #[test]
    fn auto_takes_the_first_model_that_is_accepted_and_there() {
        let models = parse(LIST).unwrap();
        let stage = Manifest::parse(STAGE, Path::new("/x/texture")).unwrap();
        let root = folder("auto", &["open", "base", "sharp"]);
        let painter = |root: &Path| Shelf::open(root, &models).resolve(&stage, &Map::new()).map(|p| p["painter"].as_str().unwrap().to_string());
        // On disk is not enough.
        assert!(painter(&root).unwrap_err().contains("has not been accepted"));
        let mut accepted = Accepted::default();
        accepted.add(&models[0]);
        accepted.add(&models[2]);
        accepted.using = models.iter().map(|m| m.id.clone()).collect();
        accepted.write(&root).unwrap();
        // "sharp" needs "base", which was not accepted.
        assert_eq!(painter(&root).unwrap(), "open");
        accepted.add(&models[1]);
        accepted.write(&root).unwrap();
        assert_eq!(painter(&root).unwrap(), "sharp");
        // Accepted once, but left out of the latest choice.
        accepted.using.remove("sharp");
        accepted.write(&root).unwrap();
        assert_eq!(painter(&root).unwrap(), "open");
        accepted.using.insert("sharp".into());
        accepted.write(&root).unwrap();
        std::fs::remove_file(root.join("here/sharp")).unwrap();
        assert_eq!(painter(&root).unwrap(), "open");
        let asked = serde_json::json!({"painter": "sharp"});
        let error = Shelf::open(&root, &models).resolve(&stage, asked.as_object().unwrap()).unwrap_err();
        assert!(error.contains("has not been downloaded"), "{error}");
        assert!(Shelf::open(&root, &models).unavailable(&stage).contains_key("painter=sharp"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_changed_licence_is_asked_again() {
        let mut models = parse(LIST).unwrap();
        let mut accepted = Accepted::default();
        accepted.add(&models[0]);
        assert!(accepted.has(&models[0]));
        models[0].licence = "Another".into();
        assert!(!accepted.has(&models[0]));
    }

    #[test]
    fn needs_come_along_and_gaps_are_found() {
        let models = parse(LIST).unwrap();
        let picked = with_needs(&models, &BTreeSet::from(["sharp".to_string()]));
        assert_eq!(picked.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), ["base", "sharp"]);
        assert!(missing_groups(&models, &picked).is_empty());
        assert_eq!(missing_groups(&models, &models[..1]), ["shape"]);
    }

    #[test]
    fn the_real_list_holds_together() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let models = load(&root).unwrap();
        for m in crate::manifest::load_all(&root).unwrap() {
            for r in &m.requires {
                assert!(r.model.as_ref().is_none_or(|id| models.iter().any(|m| &m.id == id)), "{}: unknown model {:?}", m.name, r.model);
            }
        }
        for set in ["commercial", "best"] {
            let picked = with_needs(&models, &models.iter().filter(|m| m.sets.iter().any(|s| s == set)).map(|m| m.id.clone()).collect());
            assert!(missing_groups(&models, &picked).is_empty(), "{set} cannot run a job");
            assert!(set != "commercial" || picked.iter().all(|m| m.terms != Terms::NonCommercial));
        }
    }
}
