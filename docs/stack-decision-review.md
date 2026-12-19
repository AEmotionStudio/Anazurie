# Anazurie — Architecture & Stack Decision Brief (for independent review)

> **Superseded on 2026-12-13 by [build-plan.md](build-plan.md).** Kept for the record. Corrections found when the sources were re-checked:
>
> - Direct3D-V3's README does not say the output lacks UVs; this is checked at Gate 1.
> - `--max-tokens` is not the only memory control: `--resolution`, `--target-faces` and `--no-enhance` also apply.
> - VecShape is installed unpinned by the README; we pin a commit ourselves.
> - The 13.16 GB UltraTex figure is all seven model files; the INT8 diffusion model is 9.44 GB.
> - The ComfyUI UltraTex workflow also takes one reference image, placed on the front view.
> - The community Direct3D-V3 ComfyUI nodes are Windows-only, and multi-view input is their addition, not part of the official code.
> - The official weights are full precision: Direct3D-V3 18 GB, VecShape 17.4 GB. DINOv3 (3.4 GB) is gated.
> - The WebKitGTK and WebGPU sources are narrower than stated in D6; the decision stands.
> - D2–D4 are replaced by the per-stage folder layout in the build plan.

**Status:** Superseded. Prepared 2026-12-13.
**Purpose of this document:** Get a second opinion on the decisions below before implementation starts. Please challenge anything that looks wrong, under-justified, or risky. Sources for factual claims are listed at the end. Where a claim is unverified, it is marked **(unverified)**.

---

## 1. Goal

A local, single-user "3D studio" that generates textured 3D models from photos with open-source AI models:

- **Geometry:** Direct3D-V3 (DreamTech)
- **Texture:** UltraTex (SIGGRAPH Asia 2026)

**UI requirements:** drag-and-drop upload of one or more photos, a prompt field (only where a model accepts one), generation settings, output-file settings, and a 3D preview.

**Non-functional priorities, in the owner's order:**
1. Lightweight, optimized, simple.
2. Must not modify or destabilize the owner's existing ComfyUI install, its venv, or its 40+ custom node packs.
3. Security and maintainability. The owner prefers Rust where it is the best choice, but not dogmatically.
4. Minimal extra disk use.

## 2. Target machine (measured)

| Item | Value |
|---|---|
| OS | CachyOS Linux, kernel 7.3.8 |
| CPU / RAM | Intel i7-7700K / 32 GB |
| GPU | NVIDIA RTX 4070, **12 GB VRAM** (Ada, sm_89), driver 620.85 |
| System CUDA toolkit | 13.5 (`/opt/cuda`) |
| Disk | 121 GB free of 932 GB (88% used) |
| Existing ComfyUI | core v0.44 (latest v0.48.2); Python 3.13.12; torch 2.10.0+cu130; uv-built venv (17 GB); `models/` 190 GB; `custom_nodes/` 12 GB |

## 3. Verified facts about the models

### Direct3D-V3 (from its README and requirements.txt)
- **It goes from image to mesh in one run.** By default `infer.py` uses VecShape to make a rough mesh from the reference image, then passes it through the Direct3D-V3 refinement stages (512 → 1024, with an optional 1536 stage).
- **Optional inputs:**
  - `--coarse-mesh` supplies your own aligned rough mesh.
  - `--no-enhance` skips the default Qwen-Image-2.1-Turbo step, which makes a normal map from the input image.
- **Output:** GLB, about 4M faces by default. **No UVs and no texture.** The project's own texture model is unreleased.
- **Official stack:** Python 3.12, torch 2.14.1 + cu130, the CUDA 13.0 toolkit, and a C++20 compiler. FlashAttention 2 is built from a pinned git commit. Two custom CUDA extensions (`voxelization`, `fill_holes`) are built locally. VecShape is installed from git.
- **requirements.txt** has no pinned versions. Notable entries: `diffusers>=0.41.0`, `transformers>=4.57`, `trimesh>=4`, `pyfqmr`.
- **VRAM:** the README gives no figure. The only memory control is `--max-tokens`, default 180,000. A community ComfyUI port reports about 7.5 GB at 1024 resolution in INT8; that is a different code path.
- **License:** the code is MIT. The default Qwen step falls under the Qwen license, and commercial use needs separate permission.

### UltraTex
- **The official repo (`yiboz2001/UltraTex`) is the diffusion model alone:**
  - Its input is pre-rendered G-buffer images: six canonical views of position and world-space normal maps, plus a rendered image, listed in a JSON file. It does not read a mesh.
  - Its output is a 3×2 grid of six predicted albedo (or metallic/roughness) views at 2048 px.
  - It has **no mesh renderer, no UV baking and no GLB export**.
  - Stack: Python 3.12, torch 2.5.1 + cu124, `diffusers==0.30.1`, `triton==3.1.0`, `deepspeed==0.9.5`, all pinned.
  - The full bf16 FLUX.2 Klein 9B, plus a Qwen3-8B text encoder, is loaded onto the GPU with no offload or quantization. It was tested on an H100 80 GB.
  - The code is MIT. The README does not state the weights license.
- **ComfyUI's built-in integration** (core ≥ 0.46, templates ≥ 0.11.115) fills in what the repo leaves out:
  - It renders the six views from the mesh and bakes albedo and metallic/roughness maps into a PBR GLB.
  - It uses an INT8 Klein 9B (13.16 GB of model files on disk) and a pre-encoded empty prompt, so no text encoder is loaded.
  - It uses BiRefNet for background removal.
  - Its docs say the input mesh **must already have UVs** (there is no unwrap step).
  - Its docs say the weights are under the **FLUX Non-Commercial License**.
- The **G-buffer TexVerse dataset** is the training data: 351k assets rendered in Blender Cycles, about 25 TB, CC0. Inference doesn't need it. It is useful only as the reference for the G-buffer conventions.

### Dependency conflict (determined from the projects' own requirement files)

| | Direct3D-V3 | UltraTex (official repo) | Owner's ComfyUI |
|---|---|---|---|
| Python | 3.12 | 3.12 | 3.13 |
| torch | 2.14.1 + cu130 | 2.5.1 + cu124 | 2.10.0 + cu130 |
| diffusers | ≥ 0.41.0 | == 0.30.1 | n/a |

**Conclusion: Direct3D-V3 and UltraTex cannot share one Python environment, and neither can be installed into the owner's existing ComfyUI venv without risk.**

## 4. Decisions

### D1. Pipeline
`photo(s) → Direct3D-V3 (built-in VecShape coarse stage) → mesh prep → UltraTex → export`

- **Mesh prep** is needed because Direct3D-V3 outputs about 4M faces with no UVs, and the ComfyUI UltraTex integration needs a UV-mapped mesh. The steps are: reduce the polygon count to a target (pyfqmr), unwrap UVs (xatlas), then normalize scale and axes (trimesh).
- **Prompt field:** neither model takes a text prompt. The UI will not show one unless a text-to-image step is added later.
- **Considered and rejected:** Hi3D v1.0 (Sparc3D) as the geometry model. It covers the same image-to-mesh job as Direct3D-V3, but its stack is Python 3.10 + torch 2.5 + cu124 + spconv. It has been tested only on a 96 GB GPU, and how much VRAM it needs on smaller cards is not established. The owner chose Direct3D-V3.

### D2. One isolated environment per model; the existing ComfyUI is never touched
Each model runs as a separate worker process with its own environment. They exchange files (GLB and PNG) through a job directory.

### D3. UltraTex runs in a second, minimal, headless ComfyUI
- **Contents:** latest core (≥ 0.46) and the UltraTex template only. No custom node packs.
- **Isolation:** its own uv venv. It reads the existing `models/` folder through `extra_model_paths.yaml`, so no model is stored twice.
- **Expected extra disk:** about 0.1 GB of code, plus 0–8 GB of venv (uv hardlinks from its cache if torch 2.10 + cu130 matches the existing venv; **unverified** until installed), plus about 13 GB of UltraTex weights that are needed whichever way UltraTex runs.
- **Rejected alternatives:**
  - *The official repo:* there's no renderer or baker, and the bf16 9B model plus the 8B text encoder won't fit in 12 GB.
  - *Updating the owner's main ComfyUI to 0.46+:* this violates priority 2.
  - *A self-built renderer and baker around the official repo:* it is weeks of work. The renderer would have to exactly match the training-data cameras and coordinate conventions, and a mismatch degrades output without any error. Deferred.

### D4. Direct3D-V3 runs in its own uv venv
- Python 3.12 with torch 2.14.1 + cu130, following the README.
- Mesh prep runs in this same worker, since it already has trimesh and pyfqmr. xatlas will be added.
- `--no-enhance` is exposed in the UI. It saves VRAM and download size and avoids Qwen's license terms.

### D5. Orchestrator / backend: Rust (axum + tokio)
- **Responsibilities:** serve the static UI, take uploads, run a job queue, supervise worker processes, and manage the output files.
- **Why Rust:** this is the long-running process that handles untrusted input and the filesystem, so memory safety and strong typing pay off most here. It also compiles to a single binary.
- **Replaces** an earlier plan for Python FastAPI.

### D6. UI: TypeScript (strict) + Svelte + Vite + Three.js (WebGLRenderer), run in a normal browser
- **Why not Tauri:**
  - On Linux, Tauri uses WebKitGTK. Its WebGL is documented as slower than Chromium's: see the WebKit bug reports, and Tauri's own docs advise a non-WebGL fallback on Linux.
  - The owner's own testing found the same thing.
- **Why WebGL and not WebGPU:** 2026 three.js forum reports show the WebGPU renderer still slower than WebGL in many scenes.
- **Why not an all-Rust UI** (Bevy + egui is the most realistic option; it has PBR and a glTF loader built in):
  - Bevy makes frequent breaking releases, which hurts maintainability.
  - Compile times are long.
  - Building a polished settings UI in egui takes more work.
  - Rust-to-WASM web frameworks (Leptos, Dioxus) would still have to call Three.js through JavaScript.
- **Why Svelte:** a small runtime and little boilerplate for a form-heavy UI. React + react-three-fiber was judged equally viable.
- **Large meshes:** the viewer shows the reduced, textured mesh by default. The raw high-poly mesh loads only on request.

### D7. Security measures
- **Rust server:** listens only on `127.0.0.1`, validates the `Host` and `Origin` headers, and requires a per-session token. This defends against CSRF and DNS rebinding from websites open in the same browser.
- **Pickle weights:** `.pt` files (for example UltraTex's `decoder.pt`) are loaded with `weights_only=True` or converted to safetensors.
- **Git installs:** flash-attn and VecShape are pinned to exact commits.
- **Uploads:** checked for type and size, decoded in the worker, and never served back unsanitized.

### D8. VRAM strategy
- Stages run one at a time, and each worker releases VRAM before the next starts. For ComfyUI this uses the `/free` endpoint, or the process is stopped.

## 5. Open risks and unknowns

1. **Direct3D-V3 peak VRAM on 12 GB** with the official code is unknown. The mitigations are `--max-tokens`, `--no-enhance` and skipping the 1536 stage.
2. **UltraTex in ComfyUI peak VRAM on 12 GB** is unknown. It's expected to be the tightest stage.
3. **Building flash-attn and the CUDA extensions** with the system CUDA 13.5 toolkit against torch built for cu130 is **unverified**. The README specifies the 13.0 toolkit. flash-attn can need a lot of RAM to build on 32 GB, so `MAX_JOBS` may need limiting.
4. **Mesh orientation:** UltraTex renders six fixed canonical views. Whether Direct3D-V3's output orientation matches the up and front axes UltraTex expects is **unverified**. Mesh prep may need an axis-alignment step.
5. **Worker lifecycle:** this is undecided. One option is a persistent worker per model (fast repeat runs, but VRAM is held). The other is a fresh process per job (clean VRAM, but model load time on every run).
6. **Licensing:** UltraTex weights are non-commercial according to the ComfyUI docs, so output is fine for personal use only until that is cleared. The Direct3D-V3 code is MIT.
7. **Disk:** 121 GB is free. The full footprint is estimated at 35–50 GB, depending on uv hardlinking and the Direct3D-V3 weight sizes (**unverified**).

## 6. Questions for the reviewer

1. Is running UltraTex through a second, minimal ComfyUI the best trade-off, compared with writing our own G-buffer renderer and baker around the official repo?
2. Is a Rust (axum) orchestrator justified here, given that both workers are Python anyway? Or is it complexity with little benefit compared with a small Python server?
3. Is Svelte + Three.js (WebGL) in a browser the right choice for a local 3D tool on Linux? Are there better options for previewing multi-million-triangle PBR meshes?
4. Is the mesh-prep step (pyfqmr reduction followed by an xatlas unwrap) sound as input to UltraTex? Is there a better polygon-reduction or remeshing approach that keeps the detail Direct3D-V3 adds?
5. Are there VRAM risks on a 12 GB card, or dependency risks, that this plan misses?
6. Is there a lighter way to isolate the two Python stacks than separate uv venvs, such as containers?

## 7. Sources

- Direct3D-V3 README — https://github.com/DreamTechAI/Direct3D-V3
- Direct3D-V3 requirements — https://raw.githubusercontent.com/DreamTechAI/Direct3D-V3/main/requirements.txt
- UltraTex repo — https://github.com/yiboz2001/UltraTex
- UltraTex requirements — https://raw.githubusercontent.com/yiboz2001/UltraTex/main/requirements.txt
- UltraTex inference script — https://raw.githubusercontent.com/yiboz2001/UltraTex/main/inference_flux2.py
- UltraTex in ComfyUI — https://docs.comfy.org/tutorials/3d/ultratex
- G-buffer TexVerse dataset — https://huggingface.co/datasets/YiboZhang2001/G-buffer-TexVerse
- Hi3D v1.0 — https://github.com/hi3d-official/Hi3Dv1.0
- Tauri Linux graphics issues — https://v2.tauri.app/develop/debug/linux-graphics/
- WebKitGTK WebGL slowness — https://bugs.webkit.org/show_bug.cgi?id=278695
- three.js WebGPU vs WebGL performance — https://discourse.threejs.org/t/webgpurenderer-2x-slower-cpu-and-5-10x-slower-first-frame-than-webglrenderer-on-many-mesh-scenes-r183-same-on-both-backends/91904
- Rust GUI comparison (2026) — https://www.pistack.xyz/posts/2026-12-10-rust-gui-frameworks-egui-iced-slint-comparison/
