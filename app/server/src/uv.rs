//! `studio uv`: the parts of foil (<https://github.com/codepawl/foil>, MIT) that
//! the unwrap stage uses. The stage starts this program and talks JSON over
//! stdin and stdout, so foil needs no setup step and no Python package.
//!
//! In:  `{"margin": 4, "pack": [{"uv": [[u, v]…], "faces": [[a, b, c]…], "area": 1.0}…]}`
//!      `{"margin": 4, "unwrap": {"positions": [[x, y, z]…], "faces": [[a, b, c]…]}}`
//! Out: `{"uv": [[u, v]…], "faces": [[a, b, c]…]}`, faces indexing `uv`, in the order given.

use foil_core::{MeshInput, UnwrapConfig, mesh::PreparedMesh, pack::pack_charts, parameterize::ParameterizedChart, segment::ChartDisk, unwrap_and_pack};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Request {
    /// Gap between islands in pixels of a 1024 texture; foil allows at most 16.
    margin: usize,
    #[serde(flatten)]
    work: Work,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Work {
    Pack(Vec<Island>),
    Unwrap(MeshInput),
}

/// One island, already flat. `area` is its area in the units of `uv`.
#[derive(Deserialize)]
struct Island {
    uv: Vec<[f64; 2]>,
    faces: Vec<[usize; 3]>,
    area: f64,
}

fn pack(islands: Vec<Island>, config: &UnwrapConfig) -> Result<foil_core::UvOutput, String> {
    let mut count = 0;
    let mut charts = Vec::with_capacity(islands.len());
    for island in islands {
        if island.faces.iter().flatten().any(|&v| v >= island.uv.len()) {
            return Err("an island's faces point outside its UVs".into());
        }
        let faces = count..count + island.faces.len();
        count = faces.end;
        charts.push(ParameterizedChart {
            disk: ChartDisk {
                global_faces: faces.collect(),
                local_positions: Vec::new(),
                local_faces: island.faces,
                local_to_global_vert: Vec::new(),
                boundary_loop: Vec::new(),
                local_edge_cut_costs: Default::default(),
            },
            uvs: island.uv,
            sym_dirichlet_mean: 4.0,
            sym_dirichlet_p95: 4.0,
            area_3d: island.area,
            has_defects: false,
        });
    }
    // The packer only asks the mesh how many faces there are, so any triangle will do.
    let triangle = MeshInput { positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], faces: vec![[0, 1, 2]], forced_seams: Vec::new(), face_groups: Vec::new() };
    let mut mesh = PreparedMesh::from_input(&triangle);
    mesh.original_faces = vec![[0, 1, 2]; count];
    Ok(pack_charts(&mesh, charts, config).0)
}

pub fn answer(request: &str) -> Result<String, String> {
    let request: Request = serde_json::from_str(request).map_err(|e| format!("uv: the request does not read: {e}"))?;
    let config = UnwrapConfig { margin_px: request.margin, resolution: 1024, ..UnwrapConfig::default() };
    let out = match request.work {
        Work::Pack(islands) => pack(islands, &config)?,
        Work::Unwrap(mesh) => unwrap_and_pack(&mesh, &config)?.0,
    };
    Ok(json!({ "uv": out.uvs, "faces": out.face_uvs }).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn run(request: Value) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
        let out: Value = serde_json::from_str(&answer(&request.to_string()).unwrap()).unwrap();
        (serde_json::from_value(out["uv"].clone()).unwrap(), serde_json::from_value(out["faces"].clone()).unwrap())
    }

    fn area(uv: &[[f64; 2]], f: [usize; 3]) -> f64 {
        let [a, b, c] = f.map(|i| uv[i]);
        ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2.0
    }

    #[test]
    fn packing_keeps_size_side_and_order() {
        let square = |size: f64| json!({ "uv": [[0.0, 0.0], [size, 0.0], [size, size], [0.0, size]], "faces": [[0, 1, 2], [0, 2, 3]], "area": size * size });
        let (uv, faces) = run(json!({ "margin": 4, "pack": [square(1.0), square(2.0)] }));
        assert_eq!((uv.len(), faces.len()), (8, 4));
        assert!(uv.iter().flatten().all(|x| (0.0..=1.0).contains(x)));
        // Not mirrored, and the second island is still four times the first.
        assert!(area(&uv, faces[0]) > 0.0);
        assert!((area(&uv, faces[2]) / area(&uv, faces[0]) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn unwraps_a_tetrahedron_and_refuses_nonsense() {
        let mesh = json!({ "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "faces": [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]] });
        let (uv, faces) = run(json!({ "margin": 4, "unwrap": mesh }));
        assert_eq!(faces.len(), 4);
        assert!(faces.iter().all(|&f| area(&uv, f) > 0.0));
        assert!(answer("{}").is_err());
        assert!(answer(r#"{"margin": 4, "pack": [{"uv": [], "faces": [[0, 1, 2]], "area": 1}]}"#).is_err());
    }
}
