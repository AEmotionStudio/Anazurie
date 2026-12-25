//! An FBX file's skeleton and animations, as a GLB that holds nothing else, for the animate stage to read like any
//! other GLB animation. ufbx reads the file and works out each bone's place at every frame, in metres with Y up as
//! glTF has it; the meshes and pictures are left out.

use serde_json::{Value, json};

const FPS: f64 = 30.0;
/// Longer animations are cut here: the stage fits every frame.
const MOST_SECONDS: f64 = 120.0;

type M4 = [f64; 16]; // column-major, as glTF stores matrices

fn matrix(m: &ufbx::Matrix) -> M4 {
    [m.m00, m.m10, m.m20, 0.0, m.m01, m.m11, m.m21, 0.0, m.m02, m.m12, m.m22, 0.0, m.m03, m.m13, m.m23, 1.0]
}

fn multiply(a: &M4, b: &M4) -> M4 {
    let mut out = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
        }
    }
    out
}

/// The inverse of a transform without projection.
fn inverse(m: &M4) -> M4 {
    let (a, b, c, d, e, f, g, h, i) = (m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]);
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    let s = if det.abs() < 1e-12 { 0.0 } else { 1.0 / det };
    // Rows of the inverse 3x3.
    let r = [
        [(e * i - f * h) * s, (c * h - b * i) * s, (b * f - c * e) * s],
        [(f * g - d * i) * s, (a * i - c * g) * s, (c * d - a * f) * s],
        [(d * h - e * g) * s, (b * g - a * h) * s, (a * e - b * d) * s],
    ];
    let t = [m[12], m[13], m[14]];
    let mut out = [0.0; 16];
    for col in 0..3 {
        for row in 0..3 {
            out[col * 4 + row] = r[row][col];
        }
    }
    for row in 0..3 {
        out[12 + row] = -(r[row][0] * t[0] + r[row][1] * t[1] + r[row][2] * t[2]);
    }
    out[15] = 1.0;
    out
}

/// Translation, rotation (x, y, z, w) and scale of a transform.
fn parts(m: &M4) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let column = |c: usize| [m[c * 4], m[c * 4 + 1], m[c * 4 + 2]];
    let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    let (x, y, z) = (column(0), column(1), column(2));
    let det = x[0] * (y[1] * z[2] - y[2] * z[1]) - y[0] * (x[1] * z[2] - x[2] * z[1]) + z[0] * (x[1] * y[2] - x[2] * y[1]);
    let mut scale = [length(x), length(y), length(z)];
    if det < 0.0 {
        scale[0] = -scale[0];
    }
    let r = |row: usize, col: usize| m[col * 4 + row] / scale[col];
    let trace = r(0, 0) + r(1, 1) + r(2, 2);
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(r(2, 1) - r(1, 2)) / s, (r(0, 2) - r(2, 0)) / s, (r(1, 0) - r(0, 1)) / s, 0.25 * s]
    } else if r(0, 0) > r(1, 1) && r(0, 0) > r(2, 2) {
        let s = (1.0 + r(0, 0) - r(1, 1) - r(2, 2)).sqrt() * 2.0;
        [0.25 * s, (r(0, 1) + r(1, 0)) / s, (r(0, 2) + r(2, 0)) / s, (r(2, 1) - r(1, 2)) / s]
    } else if r(1, 1) > r(2, 2) {
        let s = (1.0 + r(1, 1) - r(0, 0) - r(2, 2)).sqrt() * 2.0;
        [(r(0, 1) + r(1, 0)) / s, 0.25 * s, (r(1, 2) + r(2, 1)) / s, (r(0, 2) - r(2, 0)) / s]
    } else {
        let s = (1.0 + r(2, 2) - r(0, 0) - r(1, 1)).sqrt() * 2.0;
        [(r(0, 2) + r(2, 0)) / s, (r(1, 2) + r(2, 1)) / s, 0.25 * s, (r(1, 0) - r(0, 1)) / s]
    };
    let n = (q.iter().map(|v| v * v).sum::<f64>()).sqrt().max(1e-12);
    ([m[12], m[13], m[14]], q.map(|v| v / n), scale)
}

/// Builds the binary part of the GLB and its accessors.
#[derive(Default)]
struct Buffer {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Buffer {
    fn add(&mut self, rows: &[f32], width: usize, bounds: bool) -> usize {
        let start = self.bytes.len();
        for v in rows {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.views.push(json!({ "buffer": 0, "byteOffset": start, "byteLength": rows.len() * 4 }));
        let kind = match width {
            1 => "SCALAR",
            3 => "VEC3",
            _ => "VEC4",
        };
        let mut accessor = json!({ "bufferView": self.views.len() - 1, "componentType": 5126, "count": rows.len() / width, "type": kind });
        if bounds {
            let (lo, hi) = rows.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
            accessor["min"] = json!([lo]);
            accessor["max"] = json!([hi]);
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }
}

/// The GLB, or why the file cannot be used.
pub fn to_glb(data: &[u8]) -> Result<Vec<u8>, String> {
    let opts = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes::right_handed_y_up(),
        target_unit_meters: 1.0,
        ignore_geometry: true,
        ignore_embedded: true,
        ..Default::default()
    };
    let scene = ufbx::load_memory(data, opts).map_err(|e| format!("not a readable FBX file ({})", e.description.as_ref() as &str))?;
    // Bones and the empty nodes that hold them; not meshes, lights or cameras. A node's parent is the nearest kept one above it.
    let keep = |n: &ufbx::Node| !n.is_root && n.mesh.is_none() && n.light.is_none() && n.camera.is_none();
    let kept: Vec<usize> = scene.nodes.iter().enumerate().filter(|(_, n)| keep(n)).map(|(i, _)| i).collect();
    let place: std::collections::HashMap<usize, usize> = kept.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let parent_of = |i: usize| {
        let mut p = scene.nodes[i].parent.as_ref().map(|p| p.element.typed_id as usize);
        while let Some(j) = p {
            if let Some(&k) = place.get(&j) {
                return Some(k);
            }
            p = scene.nodes[j].parent.as_ref().map(|p| p.element.typed_id as usize);
        }
        None
    };
    let parents: Vec<Option<usize>> = kept.iter().map(|&i| parent_of(i)).collect();
    if kept.is_empty() {
        return Err("the FBX file has no skeleton".into());
    }
    let local = |worlds: &[M4], k: usize| match parents[k] {
        Some(p) => multiply(&inverse(&worlds[p]), &worlds[k]),
        None => worlds[k],
    };

    let rest: Vec<M4> = kept.iter().map(|&i| matrix(&scene.nodes[i].node_to_world)).collect();
    let mut nodes: Vec<Value> = (0..kept.len())
        .map(|k| {
            let (t, r, s) = parts(&local(&rest, k));
            json!({ "name": scene.nodes[kept[k]].element.name.as_ref() as &str, "translation": t, "rotation": r, "scale": s })
        })
        .collect();
    for (k, p) in parents.iter().enumerate() {
        if let Some(p) = p {
            let children = nodes[*p].as_object_mut().unwrap().entry("children").or_insert_with(|| json!([]));
            children.as_array_mut().unwrap().push(json!(k));
        }
    }
    let roots: Vec<usize> = (0..kept.len()).filter(|&k| parents[k].is_none()).collect();

    let mut buffer = Buffer::default();
    let mut animations = Vec::new();
    for stack in scene.anim_stacks.iter() {
        let seconds = (stack.time_end - stack.time_begin).min(MOST_SECONDS);
        if seconds <= 0.5 / FPS {
            continue;
        }
        let frames = (seconds * FPS).round() as usize + 1;
        let mut tracks = vec![(Vec::new(), Vec::new(), Vec::new()); kept.len()];
        for f in 0..frames {
            let at = stack.time_begin + f as f64 / FPS;
            let posed = ufbx::evaluate_scene(&scene, &stack.anim, at, ufbx::EvaluateOpts::default())
                .map_err(|e| format!("its animation could not be played ({})", e.description.as_ref() as &str))?;
            let worlds: Vec<M4> = kept.iter().map(|&i| matrix(&posed.nodes[i].node_to_world)).collect();
            for (k, (ts, rs, ss)) in tracks.iter_mut().enumerate() {
                let (t, r, s) = parts(&local(&worlds, k));
                ts.extend(t.map(|v| v as f32));
                // Keep each rotation on the same side as the one before, so that blending between frames takes the short way.
                let r = match rs.len() {
                    0 => r,
                    n => {
                        let before: &[f32] = &rs[n - 4..];
                        let dot: f64 = (0..4).map(|j| before[j] as f64 * r[j]).sum();
                        if dot < 0.0 { r.map(|v| -v) } else { r }
                    }
                };
                rs.extend(r.map(|v| v as f32));
                ss.extend(s.map(|v| v as f32));
            }
        }
        let times: Vec<f32> = (0..frames).map(|f| (f as f64 / FPS) as f32).collect();
        let input = buffer.add(&times, 1, true);
        let (mut samplers, mut channels) = (Vec::new(), Vec::new());
        for (k, (ts, rs, ss)) in tracks.iter().enumerate() {
            for (path, rows, width) in [("translation", ts, 3), ("rotation", rs, 4), ("scale", ss, 3)] {
                // A part that never changes needs no track.
                if rows.chunks(width).all(|row| row.iter().zip(&rows[..width]).all(|(a, b)| (a - b).abs() < 1e-6)) {
                    continue;
                }
                let output = buffer.add(rows, width, false);
                samplers.push(json!({ "input": input, "output": output, "interpolation": "LINEAR" }));
                channels.push(json!({ "sampler": samplers.len() - 1, "target": { "node": k, "path": path } }));
            }
        }
        if !channels.is_empty() {
            animations.push(json!({ "name": stack.element.name.as_ref() as &str, "samplers": samplers, "channels": channels }));
        }
    }
    if animations.is_empty() {
        return Err("the FBX file has no animation".into());
    }
    let doc = json!({
        "asset": { "version": "2.0", "generator": "Anazurie, from an FBX file read by ufbx" },
        "scene": 0,
        "scenes": [{ "nodes": roots }],
        "nodes": nodes,
        "animations": animations,
        "buffers": [{ "byteLength": buffer.bytes.len() }],
        "bufferViews": buffer.views,
        "accessors": buffer.accessors,
    });
    Ok(glb(&doc, &buffer.bytes))
}

/// A GLB file from its JSON and binary parts.
pub fn glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut text = serde_json::to_vec(doc).unwrap_or_default();
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let mut bin = bin.to_vec();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&text);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

/// The names of the animations in a GLB, or why it cannot be used.
pub fn animations_in(data: &[u8]) -> Result<Vec<String>, String> {
    if data.len() < 20 || &data[..4] != b"glTF" || &data[16..20] != b"JSON" {
        return Err("not a GLB file".into());
    }
    let length = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
    let doc: Value = data.get(20..20 + length).and_then(|t| serde_json::from_slice(t).ok()).ok_or("not a readable GLB file")?;
    let names: Vec<String> = doc["animations"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(i, a)| a["name"].as_str().map(str::to_string).unwrap_or_else(|| format!("Animation {}", i + 1)))
        .collect();
    if names.is_empty() {
        return Err("the file has no animation".into());
    }
    Ok(names)
}

/// Where a job keeps the animation files of the user's own.
pub fn clips_dir(job: &std::path::Path) -> std::path::PathBuf {
    job.join("input").join("clips")
}

/// Videos the animate stage reads a motion from, as in stages/animate/video.py.
const VIDEOS: [&str; 6] = ["mp4", "mov", "webm", "mkv", "avi", "m4v"];

fn video_ending(file: &str) -> Option<&'static str> {
    let ending = std::path::Path::new(file).extension()?.to_str()?.to_lowercase();
    VIDEOS.into_iter().find(|v| *v == ending)
}

/// Whether these are the first bytes of a video: MP4 and MOV, WebM and Matroska, or AVI.
fn is_video(data: &[u8]) -> bool {
    let box_name = data.get(4..8).unwrap_or(&[]);
    [&b"ftyp"[..], b"moov", b"mdat", b"wide", b"free", b"skip"].contains(&box_name)
        || data.starts_with(&[0x1a, 0x45, 0xdf, 0xa3])
        || (data.starts_with(b"RIFF") && data.get(8..11) == Some(b"AVI"))
}

/// Whether a file in the clips folder is one that `add_clip` keeps.
pub fn is_kept(name: &str) -> bool {
    name.ends_with(".glb") || video_ending(name).is_some_and(|ending| name.ends_with(ending))
}

/// The name a file is kept under: its name without the ending, in plain letters, and ".glb", or a video's own ending.
fn kept_name(file: &str) -> String {
    let stem = std::path::Path::new(file).file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let plain: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { ' ' }).collect();
    let plain = plain.split_whitespace().collect::<Vec<_>>().join("_");
    let plain: String = plain.chars().take(48).collect();
    format!("{}.{}", if plain.is_empty() { "clip" } else { &plain }, video_ending(file).unwrap_or("glb"))
}

/// Keep an animation file or a video of the user's own in the job, an FBX file turned into GLB first. Returns the name it is kept
/// under and the names of its animations.
pub fn add_clip(job: &std::path::Path, file: &str, data: &[u8]) -> Result<(String, Vec<String>), String> {
    if video_ending(file).is_some() {
        if !is_video(data) {
            return Err("this is not a video that can be read".into());
        }
        let name = kept_name(file);
        std::fs::create_dir_all(clips_dir(job)).map_err(|e| e.to_string())?;
        std::fs::write(clips_dir(job).join(&name), data).map_err(|e| e.to_string())?;
        return Ok((name, vec!["video".into()]));
    }
    let glb = if file.to_lowercase().ends_with(".fbx") {
        to_glb(data)?
    } else if file.to_lowercase().ends_with(".glb") {
        data.to_vec()
    } else {
        return Err("only FBX and GLB files and videos (MP4, MOV, WebM, MKV, AVI) can be used; a .gltf file can be saved as .glb in Blender".into());
    };
    let names = animations_in(&glb)?;
    let name = kept_name(file);
    let dir = clips_dir(job);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(&name), &glb).map_err(|e| e.to_string())?;
    Ok((name, names))
}

/// The animation files and videos kept in the job, each with the names of its animations; a video has one, "video".
pub fn list_clips(job: &std::path::Path) -> Vec<(String, Vec<String>)> {
    let mut out: Vec<(String, Vec<String>)> = std::fs::read_dir(clips_dir(job))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_str()?.to_string();
            if video_ending(&name).is_some() {
                return Some((name, vec!["video".into()]));
            }
            let names = name.ends_with(".glb").then(|| std::fs::read(entry.path()).ok()).flatten().and_then(|d| animations_in(&d).ok())?;
            Some((name, names))
        })
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_come_apart_and_back() {
        // Turned 90 degrees about y, scaled by 2, moved.
        let m: M4 = [0.0, 0.0, -2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 1.0];
        let (t, r, s) = parts(&m);
        assert_eq!(t, [1.0, 2.0, 3.0]);
        assert!(s.iter().all(|v| (v - 2.0).abs() < 1e-9));
        let half = std::f64::consts::FRAC_1_SQRT_2;
        assert!((r[1].abs() - half).abs() < 1e-9 && (r[3].abs() - half).abs() < 1e-9);
        let back = multiply(&inverse(&m), &m);
        assert!(back.iter().zip([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]).all(|(a, b)| (a - b).abs() < 1e-9));
        assert!(to_glb(b"not an fbx").is_err());
        assert_eq!(animations_in(&glb(&json!({ "animations": [{ "name": "Walk" }, {}] }), &[])).unwrap(), ["Walk", "Animation 2"]);
        assert_eq!(kept_name("My Walk (2).FBX"), "My_Walk_2.glb");
        assert_eq!(kept_name("../../x.fbx"), "x.glb");
        assert_eq!(kept_name("ÜÏ.glb"), "clip.glb");
    }

    #[test]
    fn videos_are_kept_as_they_are() {
        let job = std::env::temp_dir().join(format!("anazurie-video-{}", std::process::id()));
        let mp4 = b"\0\0\0\x20ftypisom and so on";
        assert_eq!(add_clip(&job, "My dog (1).MP4", mp4).unwrap(), ("My_dog_1.mp4".to_string(), vec!["video".to_string()]));
        assert!(add_clip(&job, "notes.mp4", b"only some text").is_err());
        assert!(add_clip(&job, "notes.txt", mp4).is_err());
        assert_eq!(std::fs::read(clips_dir(&job).join("My_dog_1.mp4")).unwrap(), mp4);
        assert_eq!(list_clips(&job), [("My_dog_1.mp4".to_string(), vec!["video".to_string()])]);
        assert!(is_kept("My_dog_1.mp4") && is_kept("walk.glb") && !is_kept("notes.txt") && !is_kept("mp4"));
        std::fs::remove_dir_all(&job).unwrap();
    }
}
