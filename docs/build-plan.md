# Anazurie build plan

The project was called 3DStudio until 2026-12-19; the local folder and some paths below keep that name.

Until 2026-12-28 many steps ran on a private ComfyUI in `stages/texture/ComfyUI`, and everything below that was written before then says so. They now run the models themselves: see [Without ComfyUI](#without-comfyui-2026-12-28) at the end.

## Context

Anazurie is a local, single-user tool that turns a photo into a textured 3D model using Direct3D-V3 (geometry) and UltraTex (texture) on an RTX 4070 with 12 GB VRAM and 32 GB RAM. The project folder holds only `docs/stack-decision-review.md`; nothing is built.

Review of that doc, its sources, a walkthrough video and the community node repos changed the route:

- The community Direct3D-V3 ComfyUI nodes are Windows-only, so the official code is the only geometry route on Linux.
- The official weights are full precision (Direct3D-V3 18 GB, VecShape 17.4 GB). Whether they fit in 12 GB VRAM / 32 GB RAM is unmeasured and is the main risk.
- Multi-view geometry is a community addition, not in the official code.
- The owner chose a modular layout: one self-contained part per model, bridged by a mesh file.

Outcome wanted: a working photo → textured GLB pipeline first, proven on the command line, then a Rust server and browser UI on top.

## Route (decisions now fixed)

- **Layout:** one folder per stage, each with its own uv venv, run one at a time as a separate process. No Docker/podman at runtime.
- **Stages:** `geometry` (Direct3D-V3 + VecShape, official code) → `bridge` (cleanup, reduce, UV unwrap; no torch) → `texture` (UltraTex; until 2026-12-28 on a second, minimal headless ComfyUI with its core template).
- **Contract:** each stage is `run.py --job <dir>`; it reads inputs from the job folder, writes outputs plus `result.json`, and prints JSON progress lines. Each stage has a `stage.toml` describing command, inputs, outputs and settings; the UI builds its forms from it.
- **Mesh handoff:** GLB, Y-up, centred, normalised to a unit box. Front axis to be fixed in Phase 3 against what UltraTex expects.
- **Same torch pin in both torch venvs** (Python 3.12, torch 2.14.1 + cu130) so uv stores it once on btrfs.
- **Existing `~/ComfyUI` is never modified.** The texture stage only reads its `models/` folder (it already has `birefnet.safetensors`); new weights go in `Anazurie/models/`.
- **App:** Rust (axum + tokio) server; TypeScript + Svelte + Vite + Three.js (WebGL) UI in a normal browser.
- **First version scope:** one photo per model, batch of photos, optional user-supplied clay/normal image, optional own coarse mesh. No multi-view geometry.

## Folder layout

```
Anazurie/
  docs/build-plan.md            # this plan, kept current
  docs/stack-decision-review.md # marked superseded, corrections noted
  stages/geometry/              # stage.toml, run.py, pyproject.toml, vendor/Direct3D-V3 (pinned), wheels/
  stages/bridge/                # stage.toml, run.py, pyproject.toml
  stages/texture/               # stage.toml, run.py
  stages/native/                # networks and mesh tools shared by the stages (since 2026-12-28)
  models/                       # shared weights: hf/ (HF_HOME), comfy/ (UltraTex files)
  jobs/<id>/                    # job.json, input/, geometry/, bridge/, texture/, logs/
  app/server/                   # Rust crate: `studio run` and `studio serve`
  app/ui/                       # Svelte + Vite + Three.js
  scripts/                      # setup-geometry.sh, setup-bridge.sh, setup-texture.sh, measure.sh
```

## Phases

Each phase ends at a gate. Phases 1–3 are the proof; no server or UI work starts before Gate 3 passes.

### Phase 0 — Scaffold and docs
- `git init`, `.gitignore` (venvs, `models/`, `jobs/`, vendored checkouts).
- Write `docs/build-plan.md`; add a "superseded" header and the verified corrections to `docs/stack-decision-review.md`.
- Create the folder layout and `scripts/measure.sh` (polls `nvidia-smi` and process RSS, writes peak VRAM/RAM and wall time).

### Phase 1 — Geometry stage
- `scripts/setup-geometry.sh`: uv venv (Python 3.12, uv downloads it); torch 2.14.1 / torchvision 0.29.1 from the cu130 index; clone Direct3D-V3 at a recorded commit; `requirements.txt`; build flash-attn at commit `edb5c76e…` with `CXXFLAGS=-std=c++20`, `MAX_JOBS=2`; build `third_party/voxelization` and `fill_holes`; install VecShape pinned to a recorded commit. Save built wheels to `stages/geometry/wheels/`.
- Build fallback order if nvcc 13.5 rejects GCC 16.2: (1) older GCC via `CC`/`CXX`/`CUDAHOSTCXX` — needs a system package, ask first; (2) build wheels in a CUDA 13.0 container — needs podman, ask first.
- `HF_HOME=Anazurie/models/hf`. An HF token file already exists; DINOv3 is gated, so access must be approved on the owner's account before the first run.
- `run.py` wraps the official `infer.py`: `--image`, `--resolution`, `--max-tokens`, `--steps`, `--cfg`, `--seed`, `--no-enhance`, `--coarse-mesh`, `--target-faces`.
- First run: resolution 1024 (cascade 512 → 1024), `--max-tokens 120000`, `--no-enhance`. Then repeat with enhance on, and with a hand-supplied clay image, to compare.
- Record: peak VRAM and RAM per sub-step, time, face count, whether the GLB has UVs, mesh axes and scale.
- **Gate 1:** a mesh is produced within 12 GB VRAM without swapping the machine to a halt. If not: lower tokens (75k), then `--resolution 512`, then replace the coarse step with the INT8 VecShape nodes inside the texture stage's ComfyUI and pass `--coarse-mesh`.

### Phase 2 — Bridge stage
- Small venv: trimesh, pyfqmr, xatlas, numpy.
- `run.py`: load raw mesh → drop small disconnected parts → reduce to target faces (default 300k; test 500k–1M) → xatlas unwrap → normalise scale/axes → write `prepared.glb`; keep the raw mesh path in `result.json`.
- **Gate 2:** prepared mesh has one non-overlapping UV set, loads in a viewer, and unwrap time is tolerable at the default target.
- Later addition (after Gate 3): bake a normal map from the raw mesh onto the reduced one.

### Phase 3 — Texture stage
- `scripts/setup-texture.sh`: clone ComfyUI at the latest tag (≥ 0.46), uv venv with the same torch pin, core requirements only, no custom nodes. `extra_model_paths.yaml` points at `Anazurie/models/comfy` and, read-only, `~/ComfyUI/models`.
- Download the six missing UltraTex files (about 12.7 GB) from `Comfy-Org/UltraTex` into `models/comfy`.
- Export the core UltraTex template to API-format JSON in `stages/texture/workflow/`; find how the Load 3D node stores the front camera so it can be set without the UI.
- `run.py`: start ComfyUI on `127.0.0.1:8189`, wait for ready, submit the workflow with mesh, reference image and texture size, poll to completion, copy the GLB and PNG maps into the job folder, stop the process.
- **Gate 3:** photo → textured PBR GLB end to end from the command line on this machine, with the reference landing on the correct face. If 12 GB is too tight: fall back to the UltraTex Modular nodes (GGUF Q4, built-in unwrap) with the EGL context workaround.

### Phase 4 — Rust server (`app/server`)
- One crate, two commands: `studio run <image>` (runs the three stages in order; replaces the manual steps) and `studio serve`.
- Reads every `stages/*/stage.toml`; owns job folders, a single-slot queue, child-process supervision, cancel, and log capture.
- HTTP: list stages and settings, create job (multipart upload), job status, progress stream (SSE), cancel, re-run one stage, serve job files.
- Security: bind `127.0.0.1`, check `Host` and `Origin`, per-session token, upload type/size limits, path checks on served files.

### Phase 5 — UI (`app/ui`)
- Drag-and-drop photos (batch), optional clay image and coarse mesh, settings forms generated from the stage manifests, presets (default, max detail, low-poly).
- Job list with per-stage progress, elapsed time, cancel, and re-run of a single stage with a new seed.
- Three.js viewer: reduced textured mesh by default, raw mesh on request, clay / normal / textured / wireframe modes, download links.
- Hints for flat lighting and a front-facing photo.

### Phase 6 — Follow-ups (not in the first version)
- Coarse-mesh preview and approval before refining (split the geometry stage into VecShape and refine steps via the Python API).
- Normal-map bake, low-poly export preset, metallic/roughness toggle.

## What is needed from the owner
- DINOv3 access approved on the Hugging Face account whose token is on this machine.
- About 52 GB of downloads before Qwen-Image, against 121 GB free.
- A decision only if the native build fails: installing an older GCC or podman.

## Verification
- **Per gate:** `scripts/measure.sh` output saved under `jobs/<id>/logs/`, with peak VRAM, peak RAM and time per stage recorded in `docs/build-plan.md`.
- **Gate 1:** `stages/geometry/run.py --job jobs/test1` produces a GLB; open it with trimesh to report faces, UV presence and bounds.
- **Gate 2:** bridge output checked with trimesh for UV coverage and overlap; viewed in a browser glTF viewer.
- **Gate 3:** `run.py` for all three stages in sequence on two test photos (one character, one hard-surface object); inspect the textured GLB and the PNG maps.
- **Server:** `cargo test` for manifest parsing, job state and path checks; `studio run` reproduces Gate 3; curl checks that a wrong `Host`, `Origin` or token is rejected.
- **UI:** run `studio serve`, drive a full job in the browser, and confirm progress, cancel, viewer modes and downloads work; `~/ComfyUI` is unchanged (`git status` and venv untouched) after everything.

## Progress log

### 2026-12-13

**Done**
- Phase 0 scaffold; `stages/stagelib.py` implements the stage contract.
- Bridge stage (Gate 2 passed on test meshes). Synthetic 1.3M faces → 100k: 43 s, under 1 GB RAM. Welds seam-split vertices before cleanup.
- Texture stage (Gate 3 passed for the texture half, on ComfyUI's sample frog mesh and photo):

| Run | Time | GPU peak (total on card) | RAM peak |
|---|---|---|---|
| Sample mesh with its own UVs, 1024 views, 4096 maps, both passes | 105 s | 11.7 GB of 12.3 GB | 13.2 GB |
| Same mesh re-unwrapped by the bridge stage (xatlas) | 139 s | 11.5 GB | 12.7 GB |

- Geometry stage: environment, requirements and entry point in place; flash-attn / CUDA extension build and first run still open (Gate 1).

**Changes from the plan**
- Geometry runs VecShape, the optional Qwen step and the Direct3D-V3 refine as separate processes, and keeps one refine stage on the GPU at a time. Upstream `infer.py` loads everything onto the GPU together.
- DINOv3 no longer needs gated access: `scripts/convert-dinov3.py` turns the ungated ComfyUI repackage into a local model folder (`models/dinov3-vith16plus`). All 615 tensors match by name and shape. The architecture settings are taken from ComfyUI's configuration, not from Meta's gated original.
- The texture workflow is ComfyUI's core UltraTex template rebuilt for headless use: a Create Camera Info node replaces the browser-driven Load 3D camera. Front is the +Z face, Y up; camera distance is in bounding-sphere diameters.
- Optional extra texture references (right, back, left, top, bottom) are wired in; the core UltraTex node supports them.
- The Direct3D-V3 checkout is sparse (pinned commit, no example assets): the full repository is several GB.

**Noted for later**
- ComfyUI core 0.48 has its own Direct3D-V3 nodes and Comfy-Org publishes repackaged weights (3 GB per stage bf16, 1.6 GB INT8). No workflow template is published yet and the official sampler is non-standard, so this is a fallback, not the route.
- ComfyUI core also has Decimate, Unwrap UVs, Fill Holes and Bake Normal Map from Mesh nodes; the normal-map bake in Phase 6 can use them.
- UltraTex at default settings leaves about 0.6 GB of the card free. Close GPU-heavy programs before texturing; 2048 views will need the low-memory fallback.
- Texture placement on the model has been checked only through the baked maps, not yet in a 3D viewer.

### 2026-12-13, later: crash and its fix

**What happened.** At 07:17 the kernel ran out of memory and killed a process inside the editor's process group, which took the editor session down. The largest memory users at that moment were one `python` process (12.2 GB including swap; not identified) and four CUDA compiler processes from the flash-attn build (12.5 GB together). The build had finished 18 of 96 CUDA files in about 80 minutes, so it would have needed roughly seven hours in total.

**Changes**
- flash-attn is no longer built. `stages/geometry/shims/flash-attn` is a PyTorch-native stand-in for the four functions Direct3D-V3 and VecShape call (plain attention, inference only). It matches a float64 reference to 3.4e-6, refuses unsupported options, and takes 25 ms for a 120k-token call. `USE_REAL_FLASH_ATTN=1 scripts/setup-geometry.sh` builds the real library instead.
- `scripts/capped.sh` runs a command in its own systemd scope with a memory limit, so an overrun stops that job only. Builds and geometry runs go through it.
- The two Direct3D-V3 CUDA extensions (`cudavoxelize`, `fillhole_cpp`) built in minutes with GCC 16.2 and nvcc 13.5. The toolchain risk from the plan did not materialise.
- VecShape is installed. It moves each of its models to the GPU only while that model runs.

**Not verified.** The stand-in has not been compared against the real flash-attn on a full generation, only against a reference calculation of the same maths.

## Progress log — first full run (2026-12-13)

Photo → textured GLB worked end to end from the command line on `sir_frog.png` (job `jobs/geo1`). Gates 1–3 pass for one photo; the second (hard-surface) test photo is still to do.

| Stage / step | Time | GPU added | RAM peak | Result |
|---|---|---|---|---|
| geometry: VecShape coarse | 135 s | 8.8 GB | 18.4 GB (at the 18 GB cap) | 1.12M faces |
| geometry: Direct3D-V3 refine, 512 → 1024, 120k tokens, no enhance | 171 s | 7.2 GB | 10.9 GB | 4.0M faces, no UVs |
| bridge: reduce to 300k, unwrap | 502 s (unwrap 492 s) | none | 2.3 GB | 299,590 faces, 119 loose parts removed, not watertight |
| texture: UltraTex, 4096 atlas | 72 s | 10.6 GB | 16.2 GB | PBR GLB, 28 MB |

Checked by rendering five views of the result (`docs/img/gate3-frog-views.png`): the model matches the photo, Y is up, the front faces +Z, and the texture lands on the right surfaces, so `front_yaw` 0 is correct for geometry-stage output.

Fixes made on the way:
- The geometry stage now refuses to start a step when less than about 9.5 GB of GPU memory is free (`STUDIO_MIN_FREE_GPU_MIB`). The first attempt failed because another project's benchmark held 9 GB of the card.
- transformers 5.27 renamed the DINOv3 position module (`rope_embeddings` → `rotary_emb`); `stages/geometry/run.py` adds the old name as an alias instead of patching the vendored code.

Open:
- xatlas unwrap took 492 s at 300k faces on this mesh (55 s on the 166k-face sample). Another program was using the GPU, and probably the CPU, during that run, so the figure needs repeating on an idle machine before deciding whether to change the unwrap settings.
- VecShape's RAM peak sits at the cap; measure it uncapped to learn its true need.
- Enhance and clay-image variants, and the second test photo, are not yet run.

## Progress log — second photo, server and UI (2026-12-13)

Gate 3 is passed on both test photos (frog character, `viking_wolf_rune_axe.png` hard-surface). Axe run: geometry 234 s (8.9 GB GPU, 18.1 GB RAM, 2.36M faces), bridge 256 s, texture 71 s.

Changes:
- **Unwrap moved to the GPU.** xatlas took 492 s and 486 s on the 300k-face frog mesh in two runs, so it is the mesh, not interference. The texture stage now inserts ComfyUI's `UnwrapMesh` (pec) when the mesh has no UVs (`texture.unwrap` = auto / always / never); the whole texture stage then takes about 90 s. `bridge.unwrap` now defaults to off, and the bridge takes about 10 s. Renders of both variants look the same.
- **Server (`app/server`, Rust, axum + tokio, no unsafe).** `studio stages | run | rerun | serve`. One job at a time; each stage runs in its own named systemd scope with the memory cap, and cancel stops the whole scope. 11 unit tests. Live checks against stand-in stages: missing/wrong token 401, wrong Host or Origin 403, non-image upload 415, bad settings 400, path escapes 404, queue, cancel (no stray processes), re-run, delete.
- **UI (`app/ui`, Svelte 5 + Vite + Three.js).** Type-checks and builds; served by the server. Not yet seen rendered in a browser.
- **`scripts/studio.sh`** builds what is missing and starts the server.
- Full run through `studio run` on the frog: geometry 309 s, bridge 8 s, texture 76 s — about 6.5 minutes per model.

Open: look at the UI in a browser; enhance and clay-image variants; texture progress is still time-based; VecShape RAM peak sits at the cap.

## Progress log — live progress, rough-shape approval, browser test (2026-12-13)

- **Texture progress is real.** The texture stage follows ComfyUI's websocket and reports the node that is running and sampler steps ("Painting colour: step 2/4").
- **Rough-shape approval.** `stage.toml` can declare a `[pause]` (geometry does: `steps_to_run` coarse, then refine). A job created with review on stops after the first part with status `review`; `POST /api/jobs/<id>/continue` or `studio continue <id>` goes on, and a re-run of that stage makes another rough shape. UI: a checkbox, then "Looks right, add detail" / "Try another shape".
- **Both GPU stages check for a free card** before starting (shared `Stage.require_free_gpu`).
- **Browser test** with headless Chromium driven by a script, against the real pipeline: page load, settings forms, refusal of a non-image, full job with approval pause, live progress messages, viewer modes, orbit, download, rough shape shown during review, "Try another shape", cancel of a running geometry stage (GPU back to idle within seconds, no stray processes), delete. One bug found and fixed: a new job was not selected, so the viewer kept the previous model. Screenshots: `docs/img/ui-review.png`, `docs/img/ui-running.png`.
- Third photo (stylised lion, three-quarter view) worked but with a weaker texture; a texture reseed improved the mane. Loose fragments in the mesh need a geometry reseed.
- Enhance needs `Qwen/Qwen-Image-2.1-Turbo`, 32.5 GB, non-commercial licence. Not downloaded.

Open: enhance, clay-image and own-rough-mesh inputs never run; presets; normal-map bake; VecShape RAM peak at the cap; nothing committed.

## Progress log — enhance stage (2026-12-13)

- New optional stage `stages/enhance` (order 0, off by default): photo → normal map (or clay render) with Qwen-Image 2.1 on the project's ComfyUI, using the INT8 files already in `~/ComfyUI/models` (base model + Turbo LoRA, 8-step Turbo schedule, cfg 1, official Direct3D-V3 prompts copied into `stages/enhance/prompts/`). No download. It shares the texture stage's ComfyUI and venv (`stages/enhance/.venv` is a link); the ComfyUI helper code moved to `stages/comfylib.py`.
- The geometry stage uses, in order: the user's clay image, the enhance stage's reference, its own official-Qwen output, the photo.
- Measured on the frog: 53–83 s, 10.5 GB GPU added, 14.4 GB RAM.
- Comparison from the same rough mesh (`docs/img/enhance-compare.png`): sharper eyelids, rivet rings, lotus and folds, and a smooth cape where the photo-guided mesh had facets. Cost: the eyes follow the normal map's half-closed lids instead of the photo's round eyes.
- Full job through `studio run --set enhance.enabled=true`: enhance 53 s, geometry 304 s, bridge 8 s, texture 74 s.
- Not compared against the official full-precision Qwen-Image-2.1-Turbo (32.5 GB).

## Detail reference in the page (2026-12-13)

- The viewer row now lists images as well as models: "Detail reference" (the enhance stage's normal map) and "Photo" sit beside Textured / Prepared / Full detail / Rough. Images are drawn in the viewer area; the Display buttons are dimmed for them. A tip under the reference says to rerun with Enhance off or a new Enhance seed if it changed something that matters.
- Browser check (headless Chromium, real server): enhanced job shows all six buttons, default stays the 3D model, reference shown at 1280×1280, photo at 1024×1024, switching back to 3D works, a job without enhance has no "Detail reference" button, no console errors. Screenshot: `docs/img/ui-detail-reference.png`.
- Not checked: the reference showing by default while a job is still in geometry.

## Open items (2026-12-13)

- Not checked: the "Optional extras" upload fields in the page (own clay image / rough mesh were run from the command line only); a rough mesh from another tool (different scale or orientation).
- Known limits: VecShape RAM peak sits at the 18 GB cap (true need unmeasured); a program taking the GPU mid-run still fails the job; some meshes have loose fragments (fix: new geometry seed); enhance can change likeness (frog's eyes); INT8 Qwen not compared with the official full-precision model.
- Housekeeping: nothing committed to git; test jobs under `jobs/` use disk; `/home` is 94% full.

## Own inputs and clay style (2026-12-13)

Both run on the frog through `studio run`; five-view renders checked by eye.

- `--clay-image` (the earlier normal map) plus `--coarse-mesh` (an earlier VecShape mesh), job `6b1eea1f-24e10d`: PASS. VecShape was skipped, the log shows `detail reference: input/clay.png`, uploads were stored as `input/clay.png` and `input/coarse.glb`. Enhance skipped, geometry 166 s, bridge 8 s, texture 73 s.
- `enhance.style=clay`, job `6b1eeb16-61ba60`: PASS. The reference is a clean grey clay render on white. Enhance 44 s, geometry 297 s, bridge 8 s, texture 73 s. Result looks much the same as the normal-map style; eyes are again half-lidded.
- README.md written.

## Normal-map bake and presets (2026-12-13)

**Bake stage** (`stages/bake`, order 4, on by default, uses the bridge stage's environment through a symlink; CPU only).
- For each texel of the textured model's UV layout: position on the model, then the four nearest vertices of the raw mesh (KD-tree), weighted by closeness and by facing the same way; the result is stored in tangent space. Normals and tangents are written into `bake/final.glb` so viewers use the basis the map was baked against. `texture/textured.glb` is left as it was.
- Check on a 20k-face stand-in, decoding `final.glb` independently by the glTF rules: mean angle to the raw mesh's normals 11.3° without the map, 1.6° with it (13.9° with the bitangent flipped, so the convention is right).
- Times: 8 s at 2048 on 300k or 20k faces; 21 s at 4096 on 1M faces. No GPU memory.
- Page: new "Final" button (shown by default); Clay mode keeps the normal map. Browser check passed with no console errors. Comparison: `docs/img/bake-low-poly.png` (left without, right with the map, 19,716 triangles).
- Known limit: thin parts (the sword blade) show dents and dark specks at 20k faces. They are in the reduced mesh itself, not the map.

**Presets** (`stages/presets.toml`, `GET /api/presets`, `studio presets`, `studio run --preset`). Values are checked against the manifests at start-up; `--set` wins over a preset. 13 server tests pass.
- `low-poly`: 20,000 faces, 2K texture. Run through `--preset low-poly`: geometry 212 s (own rough mesh), bridge 8 s, texture 59 s, bake 8 s; final GLB 9.4 MB.
- `max-detail`: Enhance on, 1,000,000 faces, 4K normal map. The 1M-face and 4K-bake part ran in one job (texture 79 s, bake 21 s, final GLB 65 MB); Enhance was tested in earlier jobs; the preset as a whole has not been run by name.

**Detail resolution 1536** (not in any preset).
- Needed a further 6 GB download (`shape_transformers_1536`); `models/hf` is now 35 GB.
- With the default 120k token budget: out of GPU memory at the 1536 pass (81k tokens). With 60k: PASS, 9.1 GB GPU peak, geometry 467 s against 212 s.
- Close-up against 1024 (`docs/img/detail-1024-vs-1536.png`, left 1024, right 1536): slightly crisper emblem edges, slightly rougher flat areas; no clear gain.


## Feature round (2026-12-13)

Asked for: side/back photos for texture, cut-out preview, several rough shapes, export formats, job housekeeping, one-process lock, lighting choice, picture/turntable export, renaming jobs. Not asked for: waiting for a busy graphics card.

**New stages.** `cutout` (order -1, geometry environment) and `export` (order 5, bridge environment). `stages/glblib.py` holds the GLB reader shared by bake and export.
- Cut-out: BiRefNet once, first (8 s). VecShape, the Direct3D-V3 detail pass (when the photo is the reference) and the texture stage all use it. A photo that already has transparency is passed through without the model.
- VecShape quirk: its own background removal hands on red and blue swapped; an image that arrives with transparency is not swapped. The geometry stage swaps the cut-out's channels so the result matches. Checked: rough shape 1 through the cut-out is identical, vertex for vertex, to the earlier shape from the same seed.
- Export: `obj` (zip of OBJ, MTL, albedo/normal/roughness/metallic PNGs), `stl` and `3mf` (raw mesh reduced to 1M faces, loose parts dropped, Z up, millimetres; 3MF written by hand, no extra dependency). Checked by reading the files back (face counts, bounds, UVs, 3MF XML). Not opened in Blender, a game engine or a slicer.
- FBX: not built. There is no dependable FBX writer without Blender, which is not installed, and no way here to check the result.

**Geometry.** `candidates` (1–4) makes that many rough shapes from consecutive seeds; `pick` chooses the one to refine. Two shapes: 224 s against 135 s for one.

**Server.**
- Pauses are generic: a `[pause]` with `setting/first/rest` stops a stage halfway (geometry); without, the job stops after the stage (cut-out). `message`, `accept`, `retry` give the page its wording. A pause on a skipped stage is passed straight through.
- `StageState.skipped` comes from `metrics.skipped` in the stage's result.
- Uploads `view_right/back/left/top/bottom` are stored as `input/<view>.<ext>` and wired to the texture stage; CLI flags `--view-*`.
- `PATCH /api/jobs/{id}` (rename), `POST /api/jobs/{id}/slim`, `POST /api/slim`, `GET /api/disk`, `POST /api/jobs/{id}/continue` with optional `params`. CLI: `continue --set`, `slim [job]`.
- Free space deletes outputs marked `bulky = true` in the stage manifest, only when the file lies in that stage's own folder (an uploaded rough mesh is never deleted).
- One process at a time: an exclusive lock on `jobs/.lock`. `studio stages` and `studio presets` do not take it.
- 14 tests pass; clippy clean.

**Page.** Side-photo inputs under Optional extras; Cut-out picture (checkerboard behind it); Rough 1–4 buttons and "…with shape N" on the accept button; Other formats row; disk use and free space above the job list; size, Rename and Free space on each card; Soft/Side/Front light, Picture, Turntable above the viewer. Pictures now fit their frame (they overflowed slightly before).

**Runs.**
- `studio run --review --set geometry.candidates=2 --view-back …`: stopped at the cut-out (8 s), then at two rough shapes (224 s); `continue --set geometry.pick=2` refined `coarse_2.glb`, texture used the cut-out on white and the back photo, bake ran. PASS. The back photo was a render of an earlier model's back, not a real photograph.
- `rerun --from export --set export.formats=obj,3mf`: 14 s. `slim`: 220 MB to 110 MB; bake afterwards fails with the "full-detail mesh is gone" message, as intended.
- Second `studio` while the server runs: refused.
- Browser (headless Chromium, real server): every item above exercised, including a new job taken through both checks with shape 2 picked (server stored `pick: 2` and `view_back`), then cancelled and deleted. No console errors.

**Not checked.** Left, right, top and bottom photos (same code path as back). The "Free space" button for all jobs (the single-job one and the CLI were). Turntable smoothness on a real graphics card: under software rendering it recorded 37 frames in 5.5 s. STL/3MF in a slicer; OBJ in Blender or an engine.

## Loose ends closed (2026-12-13)

- **FBX**: built. Blender 5.3 is installed as a Flatpak (`org.blender.Blender`), which a `which blender` check misses. `stages/export/blender_fbx.py` runs inside Blender (GLB in, FBX out, textures embedded, tangents written). The export stage finds Blender on the PATH, as the Flatpak, or from `STUDIO_BLENDER`. The Flatpak cannot see `/tmp`; job folders under the home folder are fine. 2–5 s.
- **Exports opened**: FBX, OBJ and STL imported into Blender. All three stand upright with the right triangle counts; OBJ brings albedo, metallic, roughness and normal; FBX brings albedo and normal only (metallic/roughness do not survive Blender's FBX export); STL is 100 mm on its longest side. A Blender render of the imported FBX shows the texture in place. 3MF read back with trimesh's own 3MF loader: millimetres, same size. No slicer is installed, so none was tried.
- **All five side photos**: `studio run --view-right … --view-back … --view-left … --view-top … --view-bottom …` stored and used all five (`extra_views: back, bottom, left, right, top`). The stand-in pictures were renders of an earlier model, and the "bottom" was a flipped copy of the top; the sword came out with red and teal streaks, which fits those contradictory pictures. Real photographs have not been tried.
- **Free space for all jobs**: clicked in the page against a copy of three jobs in a separate root: asks first, "Keep" does nothing, then 535 MB to 318 MB; finished models still open; an uploaded rough mesh was kept. The real jobs were not touched.
- **Turntable on the graphics card**: headless Chromium on the RTX 4070 (ANGLE Vulkan and GL): 177 frames in 5.9 s, 30 per second.

## Hi3D as a second detail model (2026-12-13)

Hi3D v1.0 (`hi3d-official/Hi3Dv1.0`, code name Sparc3D) is a mesh refiner: photo plus rough mesh in, detailed untextured mesh out. It does not make a shape from a photo and does not texture, so it sits beside Direct3D-V3's detail pass and nowhere else. Chosen with `geometry.detail_model = hi3d`; Direct3D-V3 stays the default.

**How it was first wired** (replaced the same day by the INT8 port; see the end of this file). Hi3D needs Python 3.10, torch 2.5 (CUDA 12.4), spconv and the real flash-attn, so `scripts/setup-hi3d.sh` makes a second environment, `stages/geometry/hi3d/.venv` (6.1 GB). flash-attn comes as the prebuilt wheel; nothing is compiled. The geometry stage already ran each step as its own process, so the Hi3D step (`refine_hi3d`) is the same `run.py` started with that environment's Python. The server and the page are unchanged.

**Three things that did not work as published, and what was done.**

- Triton runs its bundled `ptxas` through a shell without quoting the path, which breaks on the space in "Antigravity Projects". `run.py` points `TRITON_PTXAS_PATH` at a link under `~/.cache/3dstudio`.
- `Sparc3DPipeline.from_pretrained` refuses its own download folder on the second run, once the 1024 weights are in it (the check allows only the first-run files). The pipeline is built from the loader's parts instead, which also means a 512 run does not download or load the 1024 model.
- Upstream's low-memory mode (`enable_sequential_cpu_offload`) loads both transformers and moves every layer on every call. `run.py` moves one whole model to the card at a time instead (image encoders, then the transformer of the pass, then the VAE), as the Direct3D-V3 step does.

**Settings.** Detail resolution and seed mean the same. Sampling steps default to 25. The token budget caps Hi3D's own per-pass budgets (80,000 / 90,000 / 110,000), so only lower values change anything. Output triangles replaces upstream's 1 to 2 million target. Guidance scale is ignored: Hi3D's guidance is fixed. The result comes back centred with unit radius and is moved back onto the rough shape's bounding box.

**Measured** on the frog knight (`jobs/hi3d-test`, own rough mesh of 1.1M triangles, photo with cut-out as reference), desktop using about 1.4 GB of the card:

| Run | Time | Card, added | RAM | Triangles |
|---|---|---|---|---|
| Hi3D 512 | 86 s | 5.8 GB | 9.1 GB | 1.0M (all it made) |
| Hi3D 1024 | 286 s | 10.4 GB | 12.8 GB | 4.0M (4.57M before reduction) |
| Direct3D-V3 1024, same inputs | 173 s | 7.3 GB | 11.6 GB | 4.0M |

Sampled once a second, the 1024 run holds 4.1 GB during the 512 pass and 5.4 GB during the 1024 pass; the 10.4 GB is a spike of a few seconds while the last pass is decoded and turned into a mesh, with the transformer already off the card. So 1024 fits a 12 GB card with about 0.4 GB to spare, and only when nothing else is using it. With another program holding 5 GB it ran out of memory in the 1024 pass. The stage asks for 10.3 GB free before a Hi3D run at 1024 or above and turns an out-of-memory error into advice (close other programs, token budget 60000, or 512).

**INT8.** Looked at because smaller weights were asked for. The weights are not what fills the card: the peak comes with no transformer loaded, so INT8 would save disk (3.7 GB to about 2.1 GB per transformer) and perhaps time, not fit. Of the quantised copies on the Hub, four are Apple-only (MLX), one repository is empty, and one works on NVIDIA: `Aero-Ex/ComfyUI-Hi3D`, a ComfyUI node pack with its own port of the model and a 4.3 GB INT8 file, whose author reports the whole 512 to 1536 chain on a 6 GB card (326 s INT8, 517 s fp16, decode peak near 5 GB). Tried next; see below.

**Placement.** The Hi3D mesh lies on the rough shape as placed (mean distance 0.3% of the object's size; 5 to 7% under any mirror or half turn), so Y is up and the front faces +Z, like the Direct3D-V3 result.

![Hi3D at 512 and 1024, and Direct3D-V3 at 1024, all from the same photo and rough shape](img/hi3d-512-1024-direct3d.png)

All three followed the photo, with no Enhance or clay reference. On this one object Hi3D at 1024 keeps more surface detail (folds in the scarf and trousers, the sheath, the shield emblem) and Direct3D-V3 comes out smoother, with flat facets on the trousers and cape. Direct3D-V3 does better from a clay or normal-map reference, which is how the earlier jobs were made; that comparison has not been run.

**Whole job.** `studio run … --set geometry.detail_model=hi3d` (job `6b1f16c9-e544ac`): Hi3D geometry 254 s, then mesh preparation, texture and bake ran on its mesh unchanged. Front and back renders of `bake/final.glb` show the texture on the right surfaces. A first try was refused by the free-memory check while another program held 5 GB of the card, as intended. Afterwards the default Direct3D-V3 path was run on the same inputs to confirm it still works.

**Not checked.** 1536 with the official code. A clay or normal-map reference with Hi3D (it was trained on photos; the stage passes whatever reference the job has).

## Hi3D through the ComfyUI INT8 port: trial (2026-12-13)

`Aero-Ex/ComfyUI-Hi3D` at commit `d1ad696`, checked out in `stages/geometry/vendor/comfy_nodes/` and handed to the project's private ComfyUI (v0.48.2) through a `custom_nodes` entry in a model-paths file, so the ComfyUI install itself was not touched. The pack's code was read first: it imports only PyTorch and ComfyUI modules, loads weights with safe loading, and makes no network or subprocess calls. Nothing extra was installed.

The INT8 checkpoint was made here from the official weights with the pack's own `convert_hi3d.py --int8` (44 s, 4.32 GB, `models/comfy/checkpoints/hi3d_v1_int8.safetensors`); the author's upload was not downloaded. The two image encoders are links to the copies the official code had already fetched.

Same photo, cut-out, rough shape and seed as the runs above, desktop using 1.2 to 1.5 GB of the card:

| Run | Time, whole chain | Card, added | Triangles |
|---|---|---|---|
| Official fp16, 512 then 1024 | 286 s | 10.4 GB | 4.0M after reduction |
| Port INT8, 512 then 1024 | 99 s | 7.8 GB | 4.6M, not reduced |
| Port INT8, 512, 1024, 1536 | 280 s | 9.0 GB | 11.0M, not reduced |

ComfyUI's memory manager uses what the card has, so the port's figures are what it took, not what it needs. The meshes sit on the rough shape like the official ones (mean distance 0.3% of the object's size).

![Official fp16 at 1024, the port's INT8 at 1024 and at 1536](img/hi3d-int8-port.png)

At 1024 the two are of the same standard and not identical: the eyelids and the belt buckle differ. The port draws its noise differently, so the same seed is not the same sample, and nothing here separates the effect of INT8 from that. The port's fp16 file was not built, so its speed is not split between the port and INT8 either. One object.

## Hi3D switched to the INT8 port (2026-12-13)

`detail_model = hi3d` now runs the port. The official code path, its Python 3.10 environment (6.1 GB) and the three workarounds it needed are gone from the repository.

- **Step.** `refine_hi3d` in `stages/geometry/run.py` runs in the geometry environment and starts the private ComfyUI with the texture stage's Python, as the texture and enhance stages do. `stages/comfylib.py` takes that interpreter and a model-paths file as arguments. The step writes its own paths file: the project's, plus `checkpoints`, `clip_vision` and a `custom_nodes` entry for `stages/geometry/vendor/comfy_nodes`. The ComfyUI folder and its environment are not changed.
- **Around the graph.** The photo is framed the way Hi3D was trained (square on the subject, white, 1.2x margin). The rough mesh is rewritten as a plain GLB, so OBJ and PLY still work. The port returns every triangle it extracts, so the step reduces to the output-triangles setting with pyfqmr, with upstream's settings. The port already places its result on the rough shape.
- **Settings.** Resolution, seed, steps and output triangles apply. Token budget, guidance and "one stage on the GPU" are Direct3D-V3 only; the help texts say so.
- **Set-up.** `scripts/setup-hi3d.sh` pins the pack, adds `aiohttp` to the geometry environment (live progress), links the two image encoders and makes the INT8 file from the official weights. `--drop-source` deletes the official download afterwards.

Through the stage, same inputs: 142 s at 1024 on its own (18 s of that is ComfyUI starting, 15 s loading the result back and reducing 4.64M triangles to 4.0M), 7.8 GB added on the card, 8.8 GB of RAM. As part of a whole job through the server (`6b1f16c9-e544ac`, run again from Geometry): geometry 107 s, mesh preparation 9 s, texture 77 s, bake 8 s; front and back renders of `bake/final.glb` show the texture in place.

**1536 through the stage** (checked afterwards, same inputs): 317 s, 9.1 GB added on the card, 9.5 GB of RAM; 11.0M triangles extracted and reduced to 4.0M in about 15 s. In a close-up it is a little crisper than 1024 at the same 4M triangles (eyelid creases, belt), and the reduction keeps most of what the 11M mesh has. A modest gain for about three more minutes.

**Not checked.** A clay or normal-map reference. An OBJ or PLY rough mesh. The setting in the browser page. A fresh machine: the set-up script was run here with everything already downloaded, so its download and conversion steps ran as separate commands, not from the script.

## Hi3D on a Hunyuan3D-2mini base: trial (2026-12-13)

Asked: can Hi3D work without a base mesh, and would that be better? It cannot. Upstream's docs say "Coarse generation is external to the library"; the base mesh decides which voxels exist and the photo only steers the detail on them. Upstream's image-only demo makes the base with Tencent's Hunyuan3D-2mini (turbo) first, so that was tried as the base in place of VecShape.

The private ComfyUI runs Hunyuan3D-2mini with its own nodes; nothing was installed. Checkpoint: `tencent/Hunyuan3D-2mini`, `hunyuan3d-dit-v2-mini-turbo/model.fp16.safetensors` (3.6 GB, one file with the shape model, decoder and image encoder). Settings: 3072 tokens, Euler, 30 steps, CFG 1, octree 256, "surface net" meshing; about 35 s. ComfyUI's "lcm" sampler gave broken meshes at 5 and at 30 steps. Upstream uses its own consistency scheduler, which ComfyUI does not have, so this is not exactly upstream's sampling.

Same photo and seed, Hi3D INT8 at 1024 on each base (`jobs/hi3d-base-vecshape`, `jobs/hi3d-base-hunyuan`):

![VecShape base, Hi3D on it, Hunyuan3D-2mini base, Hi3D on it](img/hi3d-base-vecshape-vs-hunyuan.png)

- The Hunyuan base is smoother and cleaner than VecShape's, which has tears and holes, and it is made in about 35 s against 126 s.
- It is less like the photo: the shield is turned edge-on so its emblem is lost, the cape is several times too large, and the sword sits at another angle. VecShape has all three right.
- Hi3D keeps whatever the base gives it. On the Hunyuan base the result has the same wrong shield and cape, and the eyes came out half closed and uneven; on the VecShape base the tears are healed and the result matches the photo.

On this one photo the VecShape base gives the better result. Not tried: the larger Hunyuan3D-2 and 2.1 models (upstream's own example bases were made with 2.1), other photos, other seeds. Nothing is wired into the stage; a Hunyuan base can already be used by hand as "Your own rough mesh".

The fresh VecShape base came out identical (1,122,228 triangles) to the rough mesh used in every earlier Hi3D test here, so those were VecShape-based runs.

## Hi3D on Hunyuan3D-2.1 and TRELLIS.2 bases: trial (2026-12-13)

Follow-up to the 2mini trial: the larger Hunyuan3D-2.1 as the base, and TRELLIS.2 both as a base and as a model in its own right. Both run on the private ComfyUI with its own nodes; nothing was installed. Same photo, seed 2026, Hi3D INT8 at 1024 on each base.

- **Hunyuan3D-2.1.** `Comfy-Org/hunyuan3D_2.1_repackaged`, `hunyuan_3d_v2.1.safetensors` (7.4 GB). ComfyUI's own "Image to Model (Hunyuan3d 2.1)" graph: 4096 tokens, Euler, 30 steps, CFG 5, octree 256, "surface net". 60 s, 8.1 GB added on the card, 385k triangles.
- **TRELLIS.2.** `Comfy-Org/TRELLIS.2`: `trellis_2_int8_convrot.safetensors` (5.3 GB), shape VAE (1.1 GB), DINOv3 ViT-L (1.2 GB). The TRELLIS.2 path of ComfyUI's "pixal3d / trellis2 image to model" template, shape only: structure 12 steps, shape at 512 20 steps, upsample to 1024 12 steps. The photo framed its way (tight square, on black). 40 s, 9.1 GB added on the card, 7.7M triangles. Reduced to 1M before Hi3D.

| Base | Base made in | Hi3D on it | Triangles extracted |
|---|---|---|---|
| VecShape | 126 s | 105 s | 4.64M |
| Hunyuan3D-2mini | 35 s | 131 s | 6.29M |
| Hunyuan3D-2.1 | 60 s | 136 s | 6.03M |
| TRELLIS.2 at 1024 | 40 s | 138 s | 7.24M |

![Top: VecShape, Hunyuan3D-2mini, Hunyuan3D-2.1 and TRELLIS.2 meshes. Bottom: Hi3D on each](img/hi3d-bases-four.png)

- **Hunyuan3D-2.1** has the same faults as 2mini on this photo: body turned square to the camera, shield edge-on with no emblem, cape far too large, and the sword shortened. Hi3D keeps all of it. No better than 2mini as a base here.
- **TRELLIS.2** is the closest of the four to the photo: the pose, the three-quarter turn, the shield face, the sword length and the cape size are all right, and it has the lotus on the shield and fine detail without Hi3D. Its raw mesh is not a closed surface, though. It is a thin double-walled shell (not watertight; from behind the renderer sees through it), and ComfyUI's template runs a remesh step after it for that reason, which was not run here.
- **Hi3D on the TRELLIS.2 mesh** gives a closed, clean surface with the right pose, and sharper eyelids, studs and belt than TRELLIS.2 alone. Two faults: a torn patch at the front of the trousers, and the shield emblem turns into Hi3D's own vague pattern.
- **Hi3D on VecShape** still stands up: right pose, no torn patch, emblem present. Its base takes three times as long to make and the head is a little flatter.

On this one photo the order is TRELLIS.2 base, then VecShape, then the two Hunyuan models. TRELLIS.2 alone at 40 s is a serious candidate for the whole rough-plus-detail job, if its mesh is closed up afterwards. Not tried: TRELLIS.2 with the template's remesh step, TRELLIS.2 at 1536, its texture stage, other photos, other seeds. One seed each, so the torn patch may be chance. Nothing is wired into the stage. Jobs: `jobs/hi3d-base-hunyuan21`, `jobs/hi3d-base-trellis2`; base meshes and renders in `jobs/hi3d-test/bases`.

Licences: TRELLIS.2 is MIT. Hunyuan3D-2.1 is under the Tencent Hunyuan community licence, which does not cover use in the EU, the UK or South Korea.

## TRELLIS.2 with its remesh step, and as the base for Direct3D-V3: trial (2026-12-13)

Same photo and seed as above.

- **Remesh.** The template's `RemeshMesh` values (768, "solid", fill 20, 20 smoothing passes) added to the TRELLIS.2 graph: 48 s for the whole graph against 40 s without, 10.8 GB added on the card at the peak. The 7.7M-triangle open shell becomes one watertight mesh of 3.45M triangles. It is closed and clean from every side, but the smoothing softens it: the shield's lotus is faint, and there are stray bumps on the back of the head and cape.
- **Direct3D-V3 at 1024 on that mesh** (reduced to 1M triangles, `jobs/d3d-base-trellis2`): 222 s. On the VecShape base (`jobs/d3d-base-vecshape`): 177 s.

![TRELLIS.2 with remesh, Direct3D-V3 on TRELLIS.2, Direct3D-V3 on VecShape, Hi3D on TRELLIS.2](img/trellis2-base-direct3d.png)

- Direct3D-V3 on the TRELLIS.2 base is the best result so far on this photo. It keeps TRELLIS.2's pose and proportions, sharpens eyes, studs, belt and scarf, cuts the lotus into the shield, and clears most of the bumps from the back of the cape. No torn patch, unlike Hi3D on the same base.
- Its fault is Direct3D-V3's usual one: flat facets on the trousers. The VecShape-based run has the same facets, and more of them on the cape.
- Against Direct3D-V3 on VecShape, the difference is mostly in the base: rounder head, fuller cape with a clean back, and the base takes 48 s to make against 126 s. Detail level is about the same.

So TRELLIS.2 plus remesh is a faster and, on this photo, better rough mesh than VecShape for either detail model, and Direct3D-V3 suits it better than Hi3D did. One photo, one seed. Not tried: lighter remesh smoothing, TRELLIS.2 at 1536, other photos. Nothing is wired into the stage.

## TRELLIS.2 as a rough-shape model (2026-12-13)

Two more photos, then wired in. Each ran the whole pipeline (Direct3D-V3 at 1024, texture, bake) on a TRELLIS.2 rough mesh, remeshed and reduced to 1M triangles, against the earlier VecShape jobs for the same photos.

![Axe and lion, front and back: VecShape-based job on the left, TRELLIS.2-based on the right](img/trellis2-rough-axe-lion.png)

- **Axe** (`jobs/6b1f71a3-b31a57`): both are good. TRELLIS.2 has deeper relief on the wolf head and carves runes on both faces. It put the photo's side at the back, turned half a circle from the photo; the detail pass and the texture followed without trouble. Rough mesh 32 s, geometry 112 s in all.
- **Lion** (`jobs/6b1f7279-1c9c62`): clearly better. The mane is a full mass with strands where VecShape's was a smooth cap with loose fragments, the face is right, and the texture keeps the mane's colours. Its raw mesh was 30M triangles, so the rough mesh took 80 s; geometry 265 s.
- **Frog**: as above.

Neither model lines the object up with the photo's view: VecShape's lion faces sideways, TRELLIS.2's faces forward. Later stages do not depend on it.

**What was added.** `rough_model` in the Geometry settings (`vecshape` default, `trellis2`). The step `coarse_trellis` in `stages/geometry/run.py` starts the private ComfyUI as the Hi3D step does, frames the cut-out TRELLIS.2's way (tight square, on black), runs the shape half of ComfyUI's template (structure, shape at 512, upsample to 1024) with the template's remesh step, and reduces the result to 1M triangles with pyfqmr. Several candidate shapes run in one ComfyUI session, one seed each. It needs a cut-out: without one, and with no transparency in the photo, the stage stops and says so. `scripts/setup-trellis.sh` fetches the three weight files (7.6 GB) at a pinned revision.

**Checked through the stage.** Two candidates, rough shape only: 136 s, both written, live progress per shape. A whole frog job through the server with `--set geometry.rough_model=trellis2` (`jobs/6b1f7543-fb3b91`): rough shape 59 s (18 s of it ComfyUI starting, about 10 s loading and reducing the mesh), geometry 288 s, bridge 8 s, texture 73 s, bake 8 s; front and back renders of `bake/final.glb` are right. A missing weight file and a photo with no cut-out each stop the stage at once with a plain message. The VecShape path gives the same 1,122,228 triangles as before. Server tests pass.

**Not checked.** The setting in the browser page. TRELLIS.2 with Hi3D through the stage (run by hand earlier). The set-up script's downloads on a fresh machine: here the files were already present. Lighter remesh smoothing. After the reduction to 1M triangles the rough mesh is no longer strictly watertight; Direct3D-V3 and Hi3D both took it.

**Made the default (2026-12-13).** `rough_model` now defaults to `trellis2`, with VecShape as the other choice, and `scripts/setup-trellis.sh` is in the main set-up list. A whole job with no settings changed (`jobs/6b1f78af-d98702`, the axe) used TRELLIS.2 and finished: geometry 198 s. Two things follow from the default: a machine that has not run the set-up script stops at Geometry with a message naming it, and a job with the cut-out stage off and no transparency in the photo stops too, where VecShape would have run.

## Character pipeline, phase 1: low-poly mesh with LATO.2 (2026-12-14)

First stage of the image → animated character work. The research behind the choices, and the phases to come (UVs, bake to the low-poly mesh, rig, animation, export), are in `docs/model-catalogue.md`.

**What was added.** A `retopo` stage after bake, off by default. It gives the bridge stage's prepared mesh (about 300k triangles) to LATO.2 and writes `retopo/lowpoly.glb`, in the same place and size as the prepared mesh. LATO.2 is started through the runner of `sakalond/ComfyUI-LATO2` (GPL-3.0), as its own process: that runner removes hidden inner walls, replaces LATO.2's compiled extensions with plain Python, draws the picture LATO.2 is shown with a CPU renderer, and rebuilds LATO.2's faces into one closed surface. Our part is the stage contract, removal of loose parts, and measurements written to `result.json`. `scripts/setup-retopo.sh` builds the environment (PyTorch 2.8, CUDA 12.8, nothing compiled; 6.9 GB), fetches the two code checkouts at pinned commits and the weights (4.5 GB with DINOv2). Preset `game-character` turns the stage on; the page lists the mesh as "Low-poly". Export moved from order 5 to 10 to leave room for the next stages.

**Weights.** The runner's installer pins LATO.2's first weights. The later "v1.0+rl" weights (`c6d7893`) load and run with the same code, and were better on the frog at 4,000 vertices, same seed:

| Weights | Vertices / triangles | Folded edges | Separate parts | Holes the rebuild had to fill | Mean distance to the prepared mesh |
|---|---|---|---|---|---|
| first (`a91090e`) | 3,607 / 7,296 | 388 | 43 | 211 | 0.0042 |
| v1.0+rl (`c6d7893`) | 4,139 / 8,254 | 113 | 9 | 148 | 0.0029 |

The stage uses v1.0+rl. One mesh, one seed. (Distances in this table are from the first version of the measurement, 100k reference points; the table below uses a million.)

**Measured through the stage** (RTX 4070, 1 GB already in use on the card):

| Model | Asked for | Vertices / triangles | Folded edges | Parts | Mean / 99th-percentile distance | Time | Graphics memory added | RAM |
|---|---|---|---|---|---|---|---|---|
| Lion | 2,000 | 2,203 / 4,404 | 44 | 1 | 0.0019 / 0.0075 | 44 s | 5.9 GB | 3.4 GB |
| Lion | 4,000 | 3,781 / 7,578 | 65 | 1 | 0.0019 / 0.0074 | 53 s | 6.3 GB | 3.4 GB |
| Lion | 5,000 | 4,452 / 8,898 | 107 | 7 | 0.0019 / 0.0076 | 58 s | 6.4 GB | 3.4 GB |
| Frog | 2,000 | 2,274 / 4,516 | 68 | 8 | 0.0020 / 0.0078 | 51 s | 5.9 GB | 3.3 GB |
| Frog | 4,000 | 4,135 / 8,248 | 113 | 8 | 0.0020 / 0.0078 | 62 s | 6.3 GB | 3.3 GB |
| Frog | 5,000 | 4,744 / 9,450 | 119 | 12 | 0.0020 / 0.0076 | 67 s | 6.4 GB | 3.4 GB |

All six are watertight with no open and no non-manifold edges. Distances are a share of the model's longest side, measured from the low-poly mesh to the prepared one.

![Lion and frog at 4,000 vertices: front, three-quarter, side, back](img/retopo-lato2.png)

- The layout is even and follows the shape; sword, shield, cape and boots on the frog, and the lion's mane, are all there.
- The vertex count is a request, not a promise: 2,000 gave about 2,200 and 5,000 gave 4,450 to 4,750.
- "Folded edges" are pairs of neighbouring triangles facing nearly opposite ways, about 1 % of edges here. They sit on thin parts. Not yet looked at one by one.
- The frog comes out as 8 to 12 separate closed pieces rather than one. Which pieces (buttons, sword, shield?) has not been checked; it matters for rigging.
- The distance barely moves between 2,000 and 5,000 vertices, so it does not tell these apart. It is measured to the nearest of a million sampled points, not to the surface.

**Checked.** The stage through the server on the frog job (`rerun --from retopo --set retopo.enabled=true`): 63 s. The stage off: reports skipped. Export after the renumber: OBJ zip written. `stages` and `presets` list the new entries. The set-up script run a second time changes nothing. Server tests (14) and the UI type-check pass.

**Not checked.** The page in a browser (the "Low-poly" view, its tip, the settings form). A whole new job with the `game-character` preset from a photo. The set-up script on another machine. Other seeds. Meshes over 300k triangles. Bending: no skeleton yet, so the video's bend test waits for the rig stage. LATO.2 against QuadriFlow, AutoRemesher or QuadWild on our own models (AutoRemesher: see "AutoRemesher as a third way" below).

## Character pipeline, phase 2: UVs for the low-poly mesh (2026-12-14)

**What was added.** An `unwrap` stage after `retopo` (order 6). It runs whenever a low-poly mesh was made and reports skipped otherwise. It writes `unwrap/unwrapped.glb`, the low-poly mesh with UVs and a checker texture, and `unwrap/uv_layout.png`. CPU only, in the bridge stage's environment, nothing new to install. The page lists "Low-poly UVs" and "UV layout".

**Method "charts"** (the default, all our own code in `stages/unwrap/run.py`):

1. Patches of faces that point within 40 degrees of the same way.
2. Neighbouring patches are joined, longest shared border first, while the joined island still flattens with no folded face, no overlap and stretch within the limit (1.5 for 95 % of its area). Two patches may be joined along one stretch of their border only, which is how a limb unrolls into one island. No island may cover more than a quarter of the surface.
3. Each island is flattened: least-squares conformal start, then 20 as-rigid-as-possible steps.
4. Our own packer places the islands tallest first on a grid, each at the lowest free place, upright or turned a quarter, never mirrored, all at one scale.

Method "xatlas" gives the whole job to xatlas. It is also what the stage falls back to if the charts method raises an error.

**Measured** (same six low-poly meshes as phase 1; stretch 1 is none; seam length is in multiples of the model's longest side):

| Model | Triangles | Islands | Seam length | Stretch, mean / 95 % of area | Square used | Time | RAM |
|---|---|---|---|---|---|---|---|
| Lion 2,000 | 4,404 | 55 | 13.5 | 1.13 / 1.38 | 60 % | 12 s | 0.24 GB |
| Lion 4,000 | 7,578 | 66 | 14.0 | 1.09 / 1.31 | 55 % | 23 s | 0.26 GB |
| Lion 5,000 | 8,898 | 157 | 18.8 | 1.08 / 1.22 | 55 % | 95 s | 0.26 GB |
| Frog 2,000 | 4,516 | 92 | 20.7 | 1.12 / 1.37 | 65 % | 11 s | 0.26 GB |
| Frog 4,000 | 8,248 | 178 | 35.1 | 1.09 / 1.28 | 60 % | 27 s | 0.26 GB |
| Frog 5,000 | 9,450 | 117 | 24.5 | 1.12 / 1.35 | 60 % | 22 s | 0.29 GB |

All six: no folded faces, no texel covered twice at 1024, nothing outside the square, no mirrored island, and the same texel density on every island.

**Against xatlas** on the two 4,000-vertex meshes:

| | Lion, charts | Lion, xatlas | Frog, charts | Frog, xatlas |
|---|---|---|---|---|
| Islands | 66 | 209 | 178 | 260 |
| Mirrored islands | 0 | 84 | 0 | 134 |
| Seam length | 14.0 | 25.7 | 35.1 | 43.6 |
| Stretch, mean / 95 % | 1.09 / 1.31 | 1.05 / 1.12 | 1.09 / 1.28 | 1.05 / 1.15 |
| Texel density, lowest to highest island | 1 to 1 | 0 to 4.4 | 1 to 1 | 1 to 2.1 |
| Square used | 55 % | 51 % | 60 % | 47 % |
| Folded faces / texels covered twice | 0 / 0 | 7 / 137 | 0 / 0 | 0 / 25 |
| Time | 23 s | 1 s | 27 s | 1 s |

Ours has fewer islands, shorter seams, even density and a fuller square. xatlas has less stretch and is much faster.

![UV layouts of the lion and the frog, and both models with the checker texture](img/unwrap-charts.png)

- The checker squares are square and the same size across islands on both models.
- Many of the islands are small: single triangles and slivers along the thin parts. The frog has more of them than the lion.
- A few single faces are stretched far more than the rest (the worst is 132 on the frog at 4,000). They are under 1 % of the area.
- The time varies a lot with the mesh: the lion at 5,000 took 95 s where the others took 11 to 27 s. Joining stops after 5 minutes whatever happens.

**Found on the way: the low-poly meshes are not wound consistently.** Each has some edges whose two faces are wound against each other (lion 28 / 77 / 179 and frog 99 / 137 / 193 at 2,000 / 4,000 / 5,000 vertices), where the surface doubles back on thin parts. The runner orients such faces outward on purpose. Phase 1 reported the meshes as closed, which is true, but did not count these. The unwrap stage treats those edges as seams that are never joined, so no island is mirrored inside. The retopo stage now reports the count as `edges_wound_against`. A few of these faces show their back in a render with back faces hidden. (Phase 3 added a repair for the ones that are simply the wrong way round; see below.)

**xatlas for packing only was tried and dropped.** Given ready-made islands it returned a 1535 x 2079 layout that the binding scales to a square one axis at a time, and it mirrored islands.

**Checked.** The stage through the server on the frog job (`rerun --from unwrap`): 27 s, same result as the direct run, export still runs after it. A job whose retopo stage was skipped, and one with no retopo folder: both report skipped. `stages` lists the stage and its settings. Server tests (14) and the UI type-check pass. The checker render above was made with a small renderer written for the check, not in the page.

**Not checked.** The page in a browser. Baking a texture onto these UVs, which is the real test and is phase 3. Normal maps across the seams. Other models, other stretch limits and angles beyond the two "largest island" values tried (0.25 and 0.15). Meshes that are not LATO.2's. The new `edges_wound_against` number through a retopo run in the server (the function was run on two saved meshes and gave 137 and 77).

**Not built.** Seams placed along the symmetry plane or around limbs, which the catalogue lists: limb rings need the skeleton from the rig stage. Straightening of seams. Joining the many tiny islands into neighbours at a higher local stretch.

## Character pipeline, phase 3: textures for the low-poly mesh (2026-12-14)

**What was added.** A `lowbake` stage after `unwrap` (order 7), titled "Low-poly textures". It runs whenever there is a low-poly mesh with UVs and reports skipped otherwise. It writes `lowbake/game_model.glb` (the low-poly mesh with normals, tangents and three embedded maps), `albedo.png`, `normal.png`, `orm.png` (red ambient occlusion, green roughness, blue metallic) and `comparison.png`. CPU only, in the bridge stage's environment, nothing new to install, no Blender. The page lists "Game model" and "Detailed vs game model".

**Method** (all our own code, `stages/lowbake/run.py`; the helpers it shares with the detail bake moved to `stages/bakelib.py`, and the detail bake's output is byte-for-byte what it was):

1. The textured model (the detail bake's `final.glb`, or the texture stage's model when the detail bake was skipped) becomes a cloud of surface points, one for every texel of its own texture: about 8.5 million at 4096. Each point has its place, the colour, roughness and metallic of its texel, and a surface direction that includes the model's normal map.
2. The low-poly UV layout is sampled more finely than the output, about as finely as the cloud (4 places per texel at 2048, 16 at 1024, 1 at 4096). Each place takes the nearest cloud point that faces the same way, looked up with a KD-tree. Where none within reach faces the same way, it takes the nearest of any.
3. The places inside a texel are averaged: colour in linear light, directions as vectors. The direction is stored in the frame a renderer builds from the blended vertex normal and tangent (bitangent = normal x tangent x sign).
4. Ambient occlusion: the cloud is drawn as a depth picture from 128 directions; a point is covered for a direction when the surface drawn at its place is nearer by more than a tolerance and within the occlusion reach (a quarter of the model's size by default).
5. Island edges are spread outwards by 32 texels at 2048 so filtering does not pull in the background.
6. Both models are drawn as point pictures from three sides under one light, with the game model's maps read back as a renderer would, and the difference is written to `result.json`.

**Matching is by nearest point, not by casting rays.** The catalogue planned a ray caster (Embree). It was not added: installing it into the bridge environment was not permitted in this session, and the result without it is close. The low-poly surface lies 0.002 of the model's size from the detailed one on average, about two texels at 2048, so the two methods differ by less than that. If rays turn out to be needed (a low-poly mesh that sits far from the detailed one), Embree through `embreex` is the one thing to add.

| At 2048, 4,000 vertices | Lion | Frog |
|---|---|---|
| Texels filled | 2.32 M (55 %) | 2.54 M (61 %) |
| Places with nothing in reach | 0 | 0 |
| Places with no surface facing the same way | 1.2 % | 3.4 % |
| Distance to the matched point, mean / 99 % | 0.0017 / 0.0074 | 0.0019 / 0.0078 |
| Pictures differ by (mean, of full scale) | 2.9 % | 2.0 % |
| Outlines differ by | 3.2 % | 2.5 % |
| Occlusion, mean | 0.86 | 0.78 |
| File | 8.1 MB | 9.7 MB |
| Time | 62 s | 67 s |

Peak memory was 2.7 GB at 2048 (lion). On the frog: 1024 took 55 s and 2.4 GB, 4096 took 83 s and 5.3 GB (28.8 MB file); without occlusion 47 s.

![The detailed model above the game model, frog and lion, three sides each](img/lowbake-comparison.png)

- Seen like this the game models match the detailed ones in colour and shading. The differences are in shape: the lion's mane and the frog's belt and sword edge are simpler.
- The normal maps have strongly tilted patches on the many small islands that sit on folded parts of the low-poly mesh, where the mesh's own blended normals are poor.
- The occlusion maps darken the creases, the undersides and the insides of the legs. Some small islands are fully dark; they lie on low-poly faces buried inside the model.

**The winding repair, and a mistake on the way.** Phase 2 found edges whose two faces are wound against each other. The retopo stage now repairs what can be repaired: those edges split the mesh into regions, and a region is turned over when it faces against the nearest parts of the prepared mesh. The first version spread agreement from face to face and made each closed part enclose a positive volume. That made five of the six test meshes fully consistent and inverted the frog's shield and cloak, because LATO.2's rebuilt surface passes through itself there: the baker then put the back of the shield on its front, and 36 % of places had no surface facing the same way. Comparing with the prepared mesh fixes that, and leaves the edges where the surface really changes sides:

| Edges wound against each other | Lion 2,000 | Lion 4,000 | Lion 5,000 | Frog 2,000 | Frog 4,000 | Frog 5,000 |
|---|---|---|---|---|---|---|
| Before | 28 | 77 | 179 | 99 | 137 | 193 |
| After (faces turned) | 18 (6) | 61 (8) | 154 (19) | 43 (92) | 122 (9) | 123 (114) |

So most of these edges stay, and the unwrap stage keeps treating them as fixed seams. With the repaired meshes it made 59 islands on the lion (66 before) and 170 on the frog (178).

**Checked.** Direct runs on the lion and frog test jobs. The frog job through the server (`rerun --from retopo`): retopo 65 s with 9 faces turned, unwrap 26 s, lowbake 65 s, export still runs; that job has no detail bake, so it also covers taking the look from the texture stage's model (no normal map there, so the game model's normal map then carries only the 300k mesh's shape). Sizes 1024 and 4096, occlusion off, no unwrapped mesh, and the stage turned off: all as expected. `game_model.glb` opens in trimesh with all four texture slots. `stages` lists the stage. Server tests and the UI type-check pass.

**Not checked.** The game model in the page or in any real renderer: the comparison pictures are drawn by the stage's own point renderer, which reads the normal map with the same frame it was written in, so a renderer that builds its frame differently could shade seams differently. Game engines. Models other than these two. Low-poly meshes at 2,000 and 5,000 vertices. Larger search distances. Whether the occlusion's depth pictures miss thin gaps.

**Not built.** Ray casting (above). Curvature and thickness maps. Taking detail straight from the raw mesh when the detail bake was skipped. Export of the game model in other formats: the export stage still writes the detailed model, and is phase 6.

## Character pipeline, phase 4: skeleton and skin weights (2026-12-14)

A new `rig` stage (order 8, after `lowbake`) gives the game model a skeleton and skin weights. It is off by default and on in the **Game character** preset.

![Skeleton and pose test, frog and lion](img/rig-skeleton.png)

Rows: the frog's skeleton (each colour is the area one bone moves), the frog in the test pose, then the same for the lion. Red faces tore in the test pose.

**Model.** SkinTokens (VAST-AI, MIT), through the Aero-Ex/ComfyUI-SkinTokens node pack (MIT) on the private ComfyUI, the same way Hi3D runs. `scripts/setup-rig.sh` fetches the pack at a pinned commit into `stages/rig/vendor/comfy_nodes` and the converted weights (1.0 GB; 0.66 GB INT8 with `--int8`). Nothing is compiled and no environment is added: the stage uses the texture stage's. The pack's code was read at the pinned commit; it imports only numpy, scipy, PyTorch and ComfyUI.

**Why several tries.** The skeleton depends on the seed. On the frog, four seeds gave 25, 27, 35 and 36 bones: the same body skeleton, with or without extra chains for the cloak and a few finger bones on one hand. A try takes 2 to 4 seconds, so the stage makes four (setting `tries`) and measures each:

| Measure | What it is | Weight in the score |
|---|---|---|
| Bend tear | Every joint is bent 45 degrees, two ways. Of the edges that bend deforms, the share by length that ends up under 0.4 or over 2 times as long; mean over joints | 4 |
| Disagreement | Mean distance from its joints to the nearest joints of the other tries, as a share of the model's size | 8 |
| Bone distance | Mean distance from each vertex to the bones that move it, weighted, as a share of the model's size | 2 |
| Joints inside | Share of weighted joints that are inside the surface (six axis lines per joint, majority of odd crossings) | 0.5 on the share outside |
| Upright two-legged | With named bones: hips, spine, head, both arms and legs present, head above hips, feet below | 0.5 if not |

The lowest score wins. These measures and weights were chosen on two models and are not checked against anyone's judgement of which rig is better; they are a first version. Left-right symmetry of the skeleton was tried as a measure and dropped: finding the mirror plane from the mesh picked the wrong axis on the frog, whose sword, shield and cloak are not symmetric.

**Tidying the chosen rig** (own code):

- Vertices that share a position get the same weights. The game model's vertices are split along UV seams, and SkinTokens weighted the two sides of a seam differently by up to 0.33 (frog) and 0.16 (lion), which would open the seam when the joint bends. After tidying the difference is 0.
- Two passes of smoothing over the mesh (setting `smoothing`). Measured bend tear by passes, frog: 0.023, 0.013, 0.010, 0.010, 0.008 for 0 to 4; lion: 0.019, 0.014, 0.011, 0.011, 0.010.
- Loose parts with under 8 % of the vertices follow one bone (six small parts on the frog).
- Influences under 0.02 dropped, four bones per vertex at most.

**Measured (RTX 4070, four tries, full-precision weights)**

| | Frog | Lion |
|---|---|---|
| Bones (with weight) | 27 (23) | 39 (34) |
| Recognised as upright two-legged | yes | no |
| Seed kept of 0 to 3 | 0 | 1 |
| Bend tear before and after tidying | 0.023 → 0.010 | 0.019 → 0.011 |
| Worst joint after | Neck, 0.07 | Hips, 0.06 |
| Torn faces in the test pose | 48 | 122 |
| Bones per vertex | 2.45 | 2.71 |
| Time | 23.5 s | 25.7 s |

Of the time, 22 to 25 s is ComfyUI starting, loading the weights and the four tries; judging, tidying and the pictures take just over a second. Graphics memory rose by about 2.2 GB at the peak (frog, through the server).

**INT8 weights.** They run, in the same time. On these two models the chosen rigs scored slightly worse (bend tear after tidying 0.013 and 0.014 against 0.010 and 0.011), on different seeds, which is within what one seed to the next changes. Full precision is the default because 1.0 GB against 0.66 GB is not worth choosing on.

**The detailed model is not rigged.** Tried on the lion's 177,000-vertex model: seeds gave 42 to 92 bones, and the stage took 116 s. The stage therefore rigs only the game model and is skipped when there is none.

**Checked**

- Both models directly, and the frog job through the server (`rerun --from rig`): 23.7 s.
- The rigged file in three.js 0.187 (the page's library) under Node: 27 bones found, rest pose equal to the file to 2e-8, and after turning the left forearm 45 degrees the 1,225 moved vertices land where the stage's own posing puts them, to 2e-8.
- Rest pose: every joint matrix times its inverse bind matrix is the identity to 1e-8. Weights sum to 1. Positions, UVs, normals, tangents and the three textures are those of the game model.
- Skipped when off and when there is no game model.

**Not checked**

- The rigged model in the page's viewer, in a game engine or in Blender (Blender is not installed here).
- Any character other than these two. Whether the score picks the rig a person would pick.
- The `ue5`, `vroid` and `articulated` names and the `vroid` and `rignet` skeleton styles: only `mixamo` with `articulation` was run.
- Whether Mixamo animations play correctly on the result. The node pack says its `mixamo` option follows Mixamo's rest pose; that is its claim.

**Known shortcomings**

- The frog got no finger bones on the left hand and only a thumb on the right: SkinTokens does not see fingers on a 4,000-vertex mitten hand.
- The shield is weighted across the upper arm and forearm, so it bends at the elbow; the cloak follows the spine, and its corner tears in the test pose. Stiff props are only made rigid when they are loose parts, and LATO.2 welds the sword and shield into the body.
- The lion's bones carry Mixamo names (its forelegs are "Arm"), which mean nothing on a four-legged animal. The stage reports `humanoid: false`; the animation phase must not treat it as a person.
- The test pose for anything not two-legged bends every joint 25 degrees in alternating directions. It shows tearing but is not a pose an animal takes.

**Not built**

- A skeleton view in the page (the pictures stand in for it), seams along limb rings from the skeleton, mirrored weights, a fallback to UniRig, fingers and face.

## Character pipeline, phase 5: animation (2026-12-14)

A new stage, `animate` (order 9, after `rig`), writes motion clips from text and puts them on the rigged model. Off by default; the **Animated character** preset turns it on with the game mesh and the rig. Outputs: `animated.glb` (the rigged model with one glTF animation per clip, 30 frames a second) and `clips.png`.

![Five clips on the frog](img/animate-clips.png)

Idle, walk and run are the default clips; jump and attack were asked for by text. Six moments of each, left to right.

**The model.** HY-Motion 1.0, the full 1.0B model, through the Aero-Ex/ComfyUI-HyMotion node pack (commit `898dd8b`) on the private ComfyUI. It gives each clip as joint rotations of the SMPL-H body (22 body joints used) and a root path, saved as NPZ.

- The pack needs packages the ComfyUI environment lacks, so the stage has its own environment (`stages/animate/.venv`, same PyTorch as the texture stage) and starts the same ComfyUI checkout with it. Nothing is added to the ComfyUI folder: the pack is handed over as an extra node folder and the weights through `--models-directory`.
- The pack was read before use. It runs nothing and downloads nothing at start-up. It registers three HTTP routes on the local server with weak path checks; the server listens on 127.0.0.1 for the length of one job. Its FBX parts need the Autodesk FBX SDK, which is not installed; the stage does not use them.
- Three things had to be worked around, all recorded in `scripts/setup-animate.sh` or the stage:
  - `transformers` is held below 5: with 5 the CLIP half of the text model gets no weights.
  - One line of the pack is changed by the setup script: it asked the text model for next-word scores from a layer the weight file leaves out.
  - ComfyUI runs with `--disable-dynamic-vram`: its lazy weight loading leaves the layers the pack fills by hand empty.
- The motion checkpoint is fetched from Tencent's own repository (it is byte-identical to the pack author's copy, by hash). The FP8 Qwen3-8B text model and CLIP come from the pack author's repository.
- The text model runs on the processor: with the motion model it does not fit in 12 GB together, and the pack cannot unload one before the other.

**Our own steps** (numpy and scipy, `stages/animate/run.py`):

| Step | What it does |
|---|---|
| Loop | Compares every pair of moments by joint positions around the pelvis, joint speeds and pelvis height, seen from the body's own heading. Takes the pair furthest apart among those within 1.3 times the best match, at least 0.7 s apart. A loop may not leave out a pose that has nothing like it inside the loop (limit 0.12 m), so a jump next to a stretch of standing is kept whole. The difference left at the loop point is spread over the last half second. A loop that travels under 0.15 m/s is treated as standing and its drift is closed too. A clip with no pair under 0.09 m plays once. |
| Retarget | Each bone takes the world rotation of the body joint with the same role, after a fixed rotation that takes our rest pose to the body's (limbs by bone direction; hips and chest by two directions; hands follow the forearm; head, feet and toes are left as modelled). Left and right are told by where the legs are, not by name. Travel and heights are scaled by hip height above the floor. |
| Feet | Each ankle is put where the scaled source ankle is, with the model's own stance width kept, by a two-bone leg solve. While the source foot is low (within 5 cm of standing) and slow (under 0.3 m/s) it is held at one place on the floor, eased in and out over four frames; a contact that runs through the loop point is held as one. A foot that points down is lifted until its lowest point is on the floor. |
| In place | A looping clip that travels has the travel taken out at a steady rate, so it stays on the spot (setting `in_place`). |

**Measured (RTX 4070, frog, 27 bones, 5 s asked for per clip, seed 0)**

| Clip | Kept | Loop match | Foot slide before → after | Torn edges, worst frame | Below floor |
|---|---|---|---|---|---|
| Idle | 3.2 s loop | 0.020 m | 0.026 → 0.003 | 0.2 % | 0.1 % |
| Walk | 1.1 s loop (one cycle) | 0.024 m | 0.070 → 0.009 | 0.4 % | 0.0 % |
| Run | 1.7 s loop | 0.031 m | 0.040 → 0.000 | 1.7 % | 0.3 % |
| Jump | 3.4 s loop, jump included | 0.042 m | 0.039 → 0.001 | 0.3 % | 1.3 % |
| Wave | 4.6 s loop (whole clip) | 0.011 m | 0.007 → 0.001 | 0.2 % | 0.1 % |
| Attack | 4.6 s loop (whole clip) | 0.031 m | 0.104 → 0.015 | 2.9 % | 0.7 % |
| Turn | 4.6 s loop (whole clip) | 0.034 m | 0.053 → 0.011 | 0.5 % | 0.1 % |

Foot slide is the mean speed of the ankles over the ground while the source foot is in contact, in model heights a second; "before" is the retargeted motion without the foot work. Below floor is how far the lowest vertex goes under the floor, as a share of the model's height. After closing, the first and last frame of every loop are the same to five decimals of the model's height.

Time: 139 s for the three default clips through the server, 186 s for four. Per clip about 40 s, of which the text model takes 20 to 35 s and the motion model 3 to 20 s; fitting, checks and writing take 4 s in all. Peak graphics memory 5.5 GB in total; peak system memory of the ComfyUI process 17 GB.

**Checked**

- Seven clips on the frog, by the measures above and by eye in `clips.png`: each shows the motion asked for.
- The joint positions worked out by the stage from the model's rotations match the ones the model saved to within 0.00001 m on all seven clips (the stage stops if they differ by more than 2 cm).
- The animated file in three.js 0.187 under Node: three clips found, and at four frames of each the skinned vertices are where the stage computed them, to 9e-7.
- The page in headless Chromium on the real frog job: the **Animated** and **Clips** views appear, the clip buttons are there, the first clip starts by itself, successive screenshots differ, **Rest pose** and **Bones** work, and no page errors were logged.
- Through the server (`rerun --from animate`): same results as the direct run.
- Skipped when off, when there is no rig, and for the lion (not a two-legged skeleton).
- A made-up motion (T-pose, then one arm down, one up, a leg lifted) lands on the right limbs of the frog.
- The rig stage gives the same result as before after its shared code moved to `stages/riglib.py`.

**Not checked**

- Any character but the frog, and any rig with missing spine or toe bones, or with left and right named the wrong way round (both are handled in code and untested).
- The `ue5` and `vroid` bone names: the tables are written, never run.
- The animated file in a game engine or Blender.
- Clips longer than 5 s, other seeds, and whether the loop finder's limits hold for other kinds of motion: they were set on these seven clips.
- A person watching the clips play at speed and judging them. I looked at still frames and numbers.

**Known shortcomings**

- **Slow, and memory-hungry, because of the text model.** Qwen3-8B on the processor takes most of each clip's time and 17 GB of system memory. Running a quantised text model on the graphics card beside the motion model (Q4 GGUF is 5 GB) or our own INT8 would fix both; not done.
- **The motion is a person's.** The frog's sword keeps the angle to the forearm it was modelled with, so in the idle it points forward across the body; arms can pass through the shield, cloak or belly, because nothing checks for the body's own shape.
- **Feet still slide a little in the walk, attack and turn** (0.009 to 0.015 heights a second). The frog's legs are short for its stride, so they are fully stretched for half the walk and cannot reach the held place.
- **Walk loops are one cycle** when one cycle matches best; two or three would look less mechanical.
- **Props bend** (carried over from the rig): the shield at the elbow, the cloak with the spine. The attack tears 2.9 % of edges at its worst frame.
- **No hands, face, or secondary motion** (cloak, ears). Fingers keep their rest pose.
- **Only two-legged characters.** The lion is skipped.
- A looping clip that turns (the "turn" clip) is closed as if standing, since it ends near where it began; a clip that ends facing another way would be bent back over its last half second.

**Not built**

- A second motion model (Kimodo), motion from video, creature motion, cloth and spring bones, root-motion clips with a separate root bone, blending between clips, FBX export (phase 6).

---

## Character pipeline, phase 6: export (2026-12-14)

The export stage now writes the game character, not only the detailed model, and no longer needs Blender.

**What was built**

| Piece | Where | What it does |
|---|---|---|
| FBX writer | `stages/fbxlib.py` | Binary FBX 7.4 with numpy and zlib only: mesh (normals, tangents, UVs), material, pictures embedded or beside the file, skeleton, skin clusters, bind pose, one animation stack per clip. Y up, centimetres. Rotations are written as XYZ angles, kept continuous from frame to frame |
| Model reader | `stages/export/character.py` | Reads any of the pipeline's GLBs (detailed, game, rigged, animated) into one form; resizes it, renames bones, adds a root bone; rewrites a GLB at a new size without a scaled node |
| Stage | `stages/export/run.py` | Formats `obj, fbx, glb, godot, unity, unreal, stl, 3mf`. New settings: `model` (auto, game, detailed) and `height_m` (default 1.7) |
| Page | `app/ui/src/App.svelte` | Tick boxes for the new formats, a **Model** choice and a **Height** field in the export row |

`stages/export/blender_fbx.py` is removed.

**The engine packages** (each a zip with a README.txt of import steps)

| | Model file | Pictures | Engine-specific |
|---|---|---|---|
| Godot | `character.glb`, metres | inside the GLB | Clips that repeat are named `Name-loop`, which Godot's importer turns into looping animations |
| Unity | `character.fbx`, centimetres | `albedo`, `normal`, `metallic_smoothness` (metallic in red, smoothness in alpha), `occlusion` | — |
| Unreal | `character.fbx`, centimetres | `albedo`, `normal_directx` (green flipped), `orm` | Bones renamed to the mannequin's names (24 of the frog's 27), under an added `root` bone |

**Measured (frog job, animated model, 8,248 triangles, 27 bones, 3 clips)**

| | Result |
|---|---|
| Time, six formats (obj, fbx, glb, godot, unity, unreal), through the server | 2.7 s |
| Time, detailed model (299,446 triangles), same six | 6.9 s |
| FBX size, pictures embedded | 7.2 MB (0.9 MB without pictures) |
| Package sizes | 9.6 to 10.3 MB |

**Checked**

- **Blender 5.3 reads the FBX and GLB files as we wrote them.** For `model.fbx`, both engine FBX files, `model.glb` and the Godot GLB of the animated frog: vertex positions at the rest pose and at four frames of each of the three clips (13 poses) are within 0.0000007 m of our own skinning; UVs match exactly; vertices and faces are in our order; pictures load; bones, clip names and lengths are right. Normals differ by up to 0.34 degrees in the FBX and the GLB alike.
- **three.js 0.187 FBXLoader** reads the animated FBX: same 13 poses within 0.0000025 m, 27 bones, 3 clips, colour and normal pictures attached.
- **A stress clip** (every one of the lion's 39 bones turning by more than a full turn, the root travelling): Blender within 0.0000007 m, three.js within 0.00001 m, at four frames.
- **Other models:** the detailed model (180,037 vertices, no normals), the game model without a rig, the rigged frog without clips, and the rigged lion (39 bones) all read back in Blender with positions within 0.0000002 m and UVs exact.
- **By eye:** Blender renders of the Unity FBX and the Godot GLB at a frame of the run show the same textured frog.
- **Through the server and on the page** (headless Chromium, real frog job): the new boxes, the Model choice and the Height field are there; ticking Godot with Game model and 0.6 m ran the stage with those settings; no page errors.
- Asking for the game model on a job without one stops with a message that says what to do.
- The packages come out byte for byte the same on a second run.
- Server tests and the page's type-check pass.

**Not checked**

- **Unity, Unreal and Godot themselves.** No import was run in any of the three. Unity is installed here but has no licence for running without its window; Godot and Unreal are not installed. Blender and three.js are lenient readers, and Unity and Unreal use Autodesk's own FBX reader, which may object to something they let through. The import steps in each README come from how those engines are documented to behave, not from trying them.
- Whether Unity's Humanoid mapping accepts this skeleton, and whether Unreal's retargeting tools pick up the renamed bones.
- Animation between the stored frames. Each frame is a key; a program that plays between keys blends the XYZ angles, which for a fast turn is not quite the turn in the GLB.
- STL and 3MF were not changed and not re-checked beyond running.

**Known shortcomings**

- FBX carries colour and normal pictures only; metallic, roughness and occlusion come as separate files in the engine packages and have to be connected by hand, as the READMEs say.
- The Unreal bones have the mannequin's names but not its bone directions, so mannequin animations need Unreal's retargeting.
- The detailed model is written with 180,037 separate vertices as it stands in the GLB; nothing is welded.
- One mesh and one material per file.

**Not built**

- Root-motion clips, a ready-made Unity or Unreal material, VRM export, USD, level-of-detail meshes, a collision shape.

## Models from a description (2026-12-15)

**Why not TRELLIS's own text mode.** The text-to-3D models are the original TRELLIS (v1, `TRELLIS-text-large` and `-xlarge`); TRELLIS.2, which this project runs, takes only an image. Microsoft's own notes rate the v1 text models below its image models, and bringing them in would mean a second, older TRELLIS code base beside the ComfyUI route. Drawing a picture first and handing it to the existing pipeline uses files already on disk and keeps every later stage the same.

**What was added.** A `concept` stage (order -2, before cut-out), off unless the job was started from a description. It runs Qwen-Image 2.1 on the private ComfyUI with the Enhance stage's graph minus the photo: `TextEncodeQwenImage21` with no reference image gives an empty latent of the size asked for (1024 square by default), the Turbo 8-step schedule at CFG 1, the same INT8 files. With `framing` on, the words get a fixed sentence asking for one whole object, centred, from the front, on plain white, in soft even light. The server takes a `prompt` form field (or `studio run --prompt`), refuses a photo and a description together, turns the stage on, and points the image settings of cut-out, enhance, geometry and texture at `concept/image.png`. The stage has a check without a setting, so **Try another picture** reruns it with a new seed; a photo job skips it and goes straight on. `find_model` and `need_model` moved from the Enhance stage to `stages/comfylib.py`.

**Measured (RTX 4070, scratch jobs folder, the new release build)**

| | Result |
|---|---|
| Picture, first run (ComfyUI starting included) | 32–33 s |
| Picture, again with a new seed | 28–29 s |
| Graphics memory during the picture | ComfyUI took 10.5 GB of the 11.1 GB free; it uses what the card has, as with Hi3D |
| Cut-out of the picture | 11 s |
| TRELLIS.2 rough shape from it | 1 min 56 s (115 s in the step), 5.36M triangles reduced to 1M |

**Checked**

- "a small bronze frog statue sitting on a round stone base" and "a carved wooden owl with large round eyes": both pictures show one whole object, centred, on white, with no cast shadow. The cut-out of the frog is clean, and a quick render of its TRELLIS.2 rough shape from the front and side shows the frog, its toes and the stone base.
- `studio rerun <job> --from concept --set concept.seed=4242` draws a new picture and keeps the description. Before the fix in `set_params`, `--set` replaced the stage's settings whole, the stage was skipped, and the job went on to the cut-out.
- A photo job with `--review` still stops at the cut-out first; the picture stage shows as off.
- `/api/jobs` refuses a photo with a description, neither, a blank description, and a description with a side view; no job folder is left behind.
- **On the page** (headless Chromium): one photo shows a large preview with "1024 × 1024 · 1 MB"; three show as a grid, and ✕ removes one. **From a description** changes the check-box label, hides the extras, and shows only framing, size, seed and time limit under Picture from text settings (none of them in photo mode). Starting the owl job stopped at the picture, with its thumbnail on the card and **Drawn picture** above the viewer; **Try another picture** drew a different owl. A photo job's card leaves out the picture row. No page errors.

**Not checked:** a whole description job to the end (stages after the rough shape are the photo pipeline unchanged); `framing` off; picture sizes other than 1024.

## Turnaround and Pixal3D multi-view (2026-12-15)

**Question.** Does TRELLIS.2 get better from several views of the object instead of one photo? TRELLIS.2 itself has no multi-view input; that was the original TRELLIS. The multi-view route for it is **Pixal3D**, a TRELLIS.2 fine-tune whose multi-view model takes front, left, back and right views 90° apart. ComfyUI v0.48.2, which the project already runs, ships its node (`Pixal3DMultiViewConditioning`). So the work was a way to get the views, and the rough-shape step wired to that node.

**Getting the views: Qwen-Image 2.1, not Edit-2511.** The catalogue's pick is Qwen-Image-Edit-2511 with the fal Multiple-Angles LoRA. It would need about 20 GB more disk (the 20B model in fp8 plus its own text encoder), and `/home` had 30 GB free. Qwen-Image 2.1, which Enhance already uses, edits from reference images, so it was tried first. Four ways, on the frog and the axe:

| Way | Frog | Axe |
|---|---|---|
| One edit per view ("turn the camera 90°") | Back right; "sides" were three-quarter fronts | All three views were copies of the photo |
| Photo in panel 1 of a wide sheet, "fill the sheet" | Real left, back and right, but laid out as 3 figures | Real edge-on and mirrored views, 3 figures |
| Blank 4:1 sheet as image 1 (it sets the output size), photo as image 2 | 4 clean figures on 3 of 3 seeds, consistent views | 4 figures, but the side views were mirrored faces, not edges |
| The same, with a prompt that spells out what a side view of a thin object looks like | Unchanged, good | Edge-on side views appear, but no seed gave a consistent orbit (a front drawn edge-on, a back that repeats the front) |

![Turnaround sheets for the frog and the axe, seed 2026](img/turnaround-sheets.png)

The last way is the stage. Qwen-Image 2.1 does characters well and thin hard-surface objects badly; Edit-2511 with the angles LoRA may do better there and is untried.

**What was added.**
- `stages/turnaround` (order 0, off by default, texture stage's environment). It draws the sheet at 3072×768 (Turbo, 8 steps) and splits it at empty columns. A loose part such as a sword tip is joined to its nearest neighbour. When the split does not give four figures it draws again with the next seed, up to `tries`. Each figure is cut out with ComfyUI's BiRefNet node and all four are framed at one scale on a common ground line. That is the rig Pixal3D's node expects: the widest extent of any view spans 1/1.1 of the frame, field of view 20°. `front = drawn` (default) keeps the drawn front; `front = photo` puts the cut-out there, scaled to the drawn front's height. It has a pause with **Draw another turnaround**.
- `geometry.rough_model = pixal3d`: the `coarse_trellis` step with `Pixal3DMultiViewConditioning` and `pixal3d_multiview_int8_convrot` in place of TRELLIS.2's conditioning and weights. It uses the same steps, guidance and remesh as ComfyUI's "Pixal3D: Multi Views to 3D" template, except that it upsamples to 1024 (the template uses 1536), as our TRELLIS.2 path does. The views go on black. Without a turnaround the stage stops and says so.
- `scripts/setup-pixal3d.sh`: two files from `Comfy-Org/Pixal3D` at a pinned revision (6.8 GB). The shape decoder is TRELLIS.2's. MIT licence on both model cards.
- **Turnaround** above the viewer in the page.

**Measured (RTX 4070), whole stage runs.** Turnaround 84–86 s for one sheet; 114 s through the server. Pixal3D rough shape 44–60 s, TRELLIS.2 on the same cut-outs 41–55 s, 2.1M triangles extracted on the frog, reduced to 1M. Direct3D-V3 at 1024 on the frog: 217 s on the Pixal3D base against 224 s on TRELLIS.2's, both with a 7.4 GB peak.

**Compared.** Frog and axe, seed 2026, rough shape only, all from the same cut-out. Jobs `jobs/mv-{frog,axe}-{trellis,pix-photo,pix-drawn}`. Each row shows the shape from 0°, 90°, 180° and 270°, then the four views Pixal3D was given.

![Rough shapes: TRELLIS.2 from the photo, Pixal3D with the photo as front, Pixal3D with the drawn front; frog above, axe below](img/pixal3d-turnaround-frog-axe.png)

- **Frog, Pixal3D with the photo as front:** the front matches the photo best, but side-on the head and body are flattened into a crest. The photo is a three-quarter view, and the rig treats it as square-on, so it disagrees with the drawn sides.
- **Frog, Pixal3D with the drawn front:** right volume side-on, and the cape's back follows the drawn back. Against TRELLIS.2 it is about level. It is a little smoother, with less of the shield emblem, and after Direct3D-V3 a little thinner in profile. Not clearly better or worse.
- **Axe, TRELLIS.2:** clean and right.
- **Axe, Pixal3D:** wrong both ways. With the photo front the blade becomes slabs. With the drawn front, drawn edge-on, the axe becomes double-bladed. The shape is only as good as the views.

So TRELLIS.2 from the photo stays the default, and the turnaround's front defaults to `drawn`. The page's check before going on is how to use it: look at the four views, redraw until they agree, then build.

**Checked.** The comparison jobs ran stage by stage. One whole job ran through the server in a scratch project folder: the frog photo with `--review --set turnaround.enabled=true --set geometry.rough_model=pixal3d`. It stopped at the cut-out, at the turnaround (sheet and four views listed), and at the rough shape. Then it finished: geometry 3 min 40 s, texture 1 min 20 s, bake 8 s. A coloured render of `bake/final.glb` has the texture on the right faces from all four sides. The stage list shows the new stage and models. Server tests (24) and the UI type-check pass.

**Not checked.** The page itself (the new viewer button, the pause buttons) in a browser. **Draw another turnaround** from the page. A sheet that never splits into four. `front = photo` on a photo taken square-on. Edit-2511 for the views. Other photos and seeds: one seed per object.

**Next.** Pass the turnaround's back and side views to the texture stage when the user gives none. The Pixal3D frog's texture has an invented eye on the back of the head, which the drawn back view would fix. Before that, check whether drawn views streak the texture, as the stand-in views did on the sword.

## Model chooser and commercial models (2026-12-19)

Anazurie ships no models, so the person who runs it chooses them, accepts each licence and downloads them. `stages/models.toml` lists the models; `[[requires]]` in `stage.toml` points at it; `models/accepted.json` records what was accepted and what is in use. A model is used only when it is accepted, in use and on disk. `auto` in a setting means the first such model in the order of `requires`.

**Models compared on our own test characters (RTX 4070 12 GB)**

| Model | Use | Result | Time |
|---|---|---|---|
| MOSS-Image int8 | Picture from text | Very good; on one prompt richer than Qwen-Image 2.1 | 20–32 s |
| MOSS-Image with its editing add-on | Turnaround, normal map | Not usable: two-faced side views, changed poses, invented ornaments | |
| FLUX.2 klein 4B fp8 | Turnaround, one view at a time | Good; the right view starts from the mirrored front | about 6 s a view |
| FLUX.2 klein 4B fp8 | Four views on one sheet | Mixes up the order of the views | |
| FLUX.2 klein 4B fp8 | Clay reference | Good | |
| FLUX.2 klein 4B fp8 | Normal map | Wrong: colours whole parts | |
| TRELLIS.2 texture | Texture | Lines up with the mesh (median distance about 0.003 to 0.004), but clearly softer than UltraTex, with mistakes: a smeared mouth and an eye on the back of the head on the wooden robot | 70–95 s |

**Whole jobs**

| Stage | Commercial-friendly, rat samurai | Best quality, wooden robot |
|---|---|---|
| Picture from text | 38 s (MOSS-Image) | 27 s (Qwen-Image) |
| Cut-out | 12 s | 11 s |
| Enhance | 23 s (klein 4B) | 41 s (Qwen-Image) |
| Turnaround | 43 s (klein 4B) | 1 min 49 s (Qwen-Image) |
| Geometry | 4 min 31 s (Pixal3D, detail at 1024) | 1 min 26 s (TRELLIS.2, detail at 512) |
| Bridge | 8 s | 3 s |
| Texture | 1 min 36 s (TRELLIS.2) | 1 min 15 s (UltraTex) |
| Bake | 8 s | 6 s |

The two geometry times use different settings and are not a comparison.

**Checked:** the commercial set, the best set with some licences declined, "Pick your own", a real download (BiRefNet), refusal without a terminal, and refusal to download a model that was not accepted. In the page (headless Chromium), unusable models are greyed out and the warning names what is missing. Repainting the robot with TRELLIS.2 through `studio rerun`.

**Known fault:** FLUX.2 klein 4B drew a second tail on the rat's side views, and the model has it too. Check the turnaround before going on.

**Not checked:** a new computer from an empty folder to a finished job; downloading the larger models through the chooser; Krea 2 and Ideogram 4.6-dev.

## foil for the low-poly UVs (2026-12-19)

[foil](https://github.com/codepawl/foil) (MIT, Rust, commit `805c2c9`) was compared with our charts method and xatlas on five low-poly characters of about 8,200 to 9,500 triangles, all measured by the unwrap stage's own `quality()`.

| Model | | Islands | Seam length | Stretch, mean / 95 % | Square used | Time |
|---|---|---|---|---|---|---|
| Rat | charts / foil / xatlas | 163 / 574 / 522 | 36.9 / 83.8 / 78.6 | 1.06, 1.25 / 1.04, 1.14 / 1.03, 1.09 | 70 / 64 / 53 % | 20 / 0.5 / 0.3 s |
| Slug | charts / foil / xatlas | 204 / 396 / 380 | 46.2 / 63.5 / 60.8 | 1.03, 1.11 / 1.08, 1.31 / 1.02, 1.06 | 65 / 69 / 59 % | 36 / 1.0 / 0.4 s |
| Mech | charts / foil / xatlas | 148 / 338 / 401 | 31.2 / 54.8 / 56.4 | 1.06, 1.28 / 1.05, 1.19 / 1.03, 1.10 | 28 / 70 / 59 % | 29 / 0.6 / 0.5 s |
| Rat samurai | charts / foil / xatlas | 331 / 626 / 524 | 54.0 / 81.9 / 73.4 | 1.08, 1.29 / 1.06, 1.19 / 1.04, 1.10 | 60 / 58 / 47 % | 43 / 0.6 / 0.5 s |
| Wooden robot | charts / foil / xatlas | 219 / 315 / 388 | 31.3 / 48.4 / 52.4 | 1.13, 1.41 / 1.09, 1.30 / 1.04, 1.12 | 65 / 54 / 49 % | 18 / 0.6 / 0.2 s |

xatlas mirrors about half of its islands and gives them uneven texel density; foil and charts mirror none and keep the density even. foil folded one face on two of the models and covered up to 15 texels twice; charts did neither.

**What was done**

- Islands stay ours, because they have far fewer pieces and shorter seams. **foil packs them**: the square used went from 70, 65, 71, 60 and 65 % to 75, 75, 73, 66 and 70 %, in about half a second instead of 2 to 5.
- The mech's 28 % was our own fault: one strip longer than the square forced everything to a smaller scale. An island longer than the square root of the total surface is now cut across the middle (71 % with our packer, 73 % with foil's).
- `foil` is a method of its own, and the first fallback when charts fails; xatlas is the last. Our own packer stays for gaps above 16 pixels, which foil cannot keep, and for when foil cannot be used.
- foil is part of the `studio` program (`studio uv`, JSON in and out), pinned to the commit above.

**Not for dense meshes.** On the 294,000-triangle mesh the texture stage unwraps, foil took 22 s and gave a mean stretch of 2.6, against 1.07 for ComfyUI's unwrap, and used 37 % of the square against 46 %. The texture stage is unchanged.

**Checked:** charts and foil through `studio rerun --from unwrap` on three characters, including the bake after it; both fallbacks (an older `studio` without `uv`); a render of two baked models, without visible seams. **Not checked:** rigging and animation on the new layouts.

**Seen on the way:** the rat, the slug and the mech stand on a flat ground plate, which takes about half of the mech's texture. It comes from the cut-out fault fixed the same day: these three were made before the fix, their cut-outs kept the whole background, and TRELLIS.2 built it as a floor. The models with a proper cut-out have no plate. The rat samurai and the wooden robot above are two of those, so the comparison does not rest on the plates.

## Model mirror (2026-12-19)

[AEmotionStudio/anazurie-models](https://huggingface.co/AEmotionStudio/anazurie-models) holds every model file Anazurie uses except HY-Motion's own weights. Those are in [anazurie-hy-motion](https://huggingface.co/AEmotionStudio/anazurie-hy-motion), because their licence applies, and allows distribution, only outside the EU, the UK and South Korea; its page says so, and nothing enforces it. The licences of the others were read for this: FLUX.2 klein 9B, Qwen-Image 2.1, Hi3D and DINOv3 allow passing copies on with the licence and a notice, FLUX and Qwen for non-commercial purposes only. Each folder carries its licence, and a `NOTICE` where one is required.

The files were copied inside Hugging Face by `scripts/make-mirror.py`; only the INT8 Hi3D, the converted DINOv3 and Meta's DINOv2 file were uploaded. `scripts/fetch.py` does all model downloads.

**Checked:** every copied file has the same SHA-256 as its original (60 files; 77 since Kimodo was added). Downloading with the original in place, with the original missing (BiRefNet, found offline afterwards under its own name), and with the original changed. The setup scripts for TRELLIS.2, Pixal3D, Hi3D, the rig and retopo still run on a computer that has everything. **Not checked:** the ready-made Hi3D and the larger models downloaded from the mirror.

**Mirror first** (later the same day): `fetch.py` used to try the original first and now takes the mirror first. The nine body files HY-Motion needs were missing from the mirror and were added to its repository; Meta's DINOv2 weights come from the mirror first as well. Checked with empty download folders: BiRefNet, 46 small files and DINOv2 (1.2 GB) came only from our repositories; with the mirror blocked, the original is used; a file already downloaded from the original is not fetched again; wrong contents are refused. All 99 files (100 since BEN3) are in the mirror with the right size and checksum, readable without signing in. Not from the mirror: the official Hi3D weights, needed only to convert them again or when the ready-made file cannot be fetched.

**Not mirrored:** the program code the setup scripts take from GitHub (ComfyUI, the node packs, LATO.2 and others, all at fixed commits).

## Kimodo, and a try of UniMate (2026-12-19)

HY-Motion's licence leaves out the EU, the UK and South Korea, so two other motion models were tried. RTX 4070, on the rat samurai (63 bones), eight clips of 5 s, the same descriptions, one take each.

| | HY-Motion 1.0 | Kimodo-SOMA-RP v1.2 | UniMate (uniml3d v3) |
|---|---|---|---|
| Licence of the weights | Tencent; not EU, UK, South Korea | NVIDIA Open Model License, commercial use allowed | CC BY-NC 4.0 |
| Download | 15.5 GB | 2.5 GB | 2.2 GB |
| Eight clips, model only | 377 s | 42 s | not timed |
| Graphics memory | about 5.5 GB | 2.4 GB | not measured |
| Longest clip | 12 s | 10 s | 2 s |
| Moves | people | people | any skeleton |

**Kimodo is in the stage** (`animate.model`). It was trained with a Llama 3 8B text model (17 GB of graphics memory, gated). A Qwen3-Embedding-0.6B with an adapter taught to give the same numbers replaces it; its makers measured almost the same match between text and motion. We did not compare it with the Llama model ourselves. `kimodo_motion.py` loads the two without the adapter's own code and gives identical numbers. Kimodo measures rotations from a T-pose facing the viewer, as our retargeting does, so its skeleton simply takes the place of the standard body. Its own C++ foot correction is not used; ours holds the feet on the character's own legs.

Seen on one take each: idle, walk, run, wave and sit about as good as HY-Motion's; punch and dance tamer. HY-Motion therefore stays first for `auto`.

**Two faults of our own, found by this and fixed for both models**

- The rat's rig has a bone above the hips that holds 11.5 % of the surface. It never moved. In a run it left part of the skirt and a leg behind (23 % of the edges torn in the worst frame, now 0.3 %), and the walk's loop jumped by half the character's height (now 0).
- Kimodo starts a run from standing and often stops at the end. Such a clip did not loop, or looped with the stop in it. The loop is now looked for in the steady part only. Of 12 running clips of 5 s, 12 loop (2 before); of 12 clips of 8 s, 8 do so cleanly, 3 still include the stop and 1 does not loop.

**UniMate** ran on our rigs from the skeleton alone, and was built in afterwards; see the next section.

**Checked:** `setup-kimodo.sh`; Kimodo in a new Python environment without HY-Motion; both models through `studio rerun`; exported GLB poses equal to the stage's. **Not checked:** Kimodo on other characters; the new setting in a browser; the FBX in an engine with the bone above the hips moving.

## Creatures: UniMate, and a skeleton for snakes (2026-12-19)

UniMate (code MIT, weights CC BY-NC 4.0) moves any skeleton from its rest pose, its joint names and a description. `unimate_motion.py` uses only its network; a helper library without a licence (inbar-2344/Motion), Blender and the rest are not needed. Against UniMate's own code on its own example: all inputs the same, output within 0.0009. `creature.py` prepares the skeleton and carries the motion back to the rig.

**What mattered**

- **Names.** The model learnt from bones called "Left Wing" or "Tail". Each joint gets such a label, from the rig's names when they fit where the bones are, otherwise from the place of the joints.
- **A snake's skeleton.** SkinTokens put no bone in the front third of a snake, so that part was stiff. `stages/rig/limbless.py` finds the middle line of the body and lays up to 29 bones on it. It decides by itself: the body must be slender, one ring in nearly every slice, and change thickness gradually (0.04 and 0.05 on three snakes, 0.25 and more on an eagle, a rat and a robot; limit 0.12). Nine game models tried: two well-formed snakes accepted, six others left to SkinTokens, and one snake whose 3D shape had come out in pieces also left to it.
- **The pose shown to the model.** Shown a snake curled as it was drawn, the model hardly moved it (joints range over 0.2 to 2.5 % of its length). Shown the same snake stretched out, up to 24 %. The rig follows through an exact turn for each bone.
- **Which weights.** The general model only sways a snake. The one trained on animals alone winds it, so that one is used for bodies without limbs.
- **Longer clips and loops.** The model writes 2 s at a time. Further windows continue the last 10 frames, and the last one is made to end where the clip began, so loops close exactly. A motion that ends far from where it began (more than 0.6 of its reach: a strike, a fall) stays 2 s long and plays once.

**Seen, one take each.** Eagle: flying and taking off are convincing wing beats, gliding is partly flapping, and "walks forward" flaps as well. Python and cobra: both slither, with bends that travel along the body; the strike is a lunge of the whole snake. Worst torn edges 0.9 %. A snake that was drawn curled or raised starts its clips stretched out on the ground. Three clips of 5 s take about 35 s (60 s with the extra takes below), with at most 1.8 GB of graphics memory.

**Checked:** `setup-unimate.sh`; eagle, python and cobra through `studio rerun`; Kimodo on the rat again; the python's GLB opened in Blender, equal to the stage's shapes within 5e-7 in four frames; 30 Rust tests; `pnpm check`. **Not checked:** the exported FBX of a creature; the new settings in a browser; UniMate on people beyond the first try.

**Four-legged animals** (the same day): a German shepherd and a horse, made from a description with everything else automatic. Five clips each, about two minutes. The dog walks, runs, leaps and sits well, the last with a small tear above its eyes; the horse idles and rears up well, walks in small steps, gallops with a hop in between, and lowers its head only halfway to graze. Worst torn edges 2.0 %. This showed four faults of ours, now fixed:

- SkinTokens called the dog's right front leg "Head" and its neck "RightArm". The rig's names are now used only when left and right joints mirror each other; otherwise UniMate's own rules name the joints by their place, which got both animals right. Ears get their own label.
- A hanging tail dipped below the floor and lifted the whole animal (a third of its height when the dog sat). The tail is now raised instead, as little as needed.
- A calm idle did not loop, because its end was judged against how little it moved.
- The dog's walk began by standing, and the horse's run slowed to a stop. Movements that repeat now get four takes of the first two seconds; of those that come back to their beginning the steadiest is kept. Every walk, run, flight and slither of the five animals then looped.

UniMate and its text reader are in the mirror (13 files, 2.9 GB); the old entries are unchanged, and two files fetched with the original blocked came from the mirror with the same SHA-256 as ours.

## BEN3 for the cut-out (2026-12-19)

BEN3 (a DINOv3 ViT-B/16 with a segmentation head, three masks and a score for each) is `cutout.model`, first for `auto`. Only the open model is meant here; the makers' best published scores belong to a paid one. `setup-ben3.sh` fetches its code at a fixed commit and the weights from our mirror.

Both models on the same pictures, RTX 4070. The second half of the table has known answers: ten of our own 3D models, three views each, on white, and on busy photographs.

| | BiRefNet | BEN3 |
|---|---|---|
| Time per picture | 0.45 to 0.58 s | 0.14 to 0.23 s |
| Peak graphics memory | 3.8 GB | 1.8 GB |
| Overlap with the right answer, on white | 99.4 % | 98.3 % |
| Edge error, on white | 0.3 px | 0.8 px, mostly inside |
| Overlap, busy background | 92.9 % | 95.2 % |
| Background kept by mistake, busy background | 33 % | 6 % |
| Clear failures, busy background (of 30) | 3 | 2 |

On 18 drawn pictures BiRefNet left a white fringe around a horse's mane and tail and around a dog; BEN3 left none, but trims the thinnest strands, has slightly stepped edges, and kept some vines in one picture and flames in another. The horse built from both cut-outs: white ear tips with BiRefNet, right ones and a fuller mane with BEN3, but also a jagged seam across the neck and a ragged bit under the jaw. One animal, one take each.

BEN3's code expects `rope_embeddings`, which transformers 5 renamed to `rotary_emb`; `stages/cutout/run.py` bridges that. Masks and scores are identical with transformers 4.57.6 and 5.27.1.

The turnaround, texture and Direct3D-V3 steps keep BiRefNet, which they start themselves.

**Checked:** `setup-ben3.sh`, with the weights from the mirror; jobs through `studio run`: `auto` takes BEN3 when it is accepted and BiRefNet when it is not, BEN3 by name is refused without its licence, BiRefNet by name works; 30 Rust tests. **Not checked:** the new setting in a browser; the two 3D results on anything but one horse.

## Splitting a model into parts (2026-12-19)

The wish was ComfyUI-MeshSegmenter, which runs PartField. PartLLM (SIGGRAPH Asia 2026) scores higher in its own paper, so both were tried on four of our models (a mech, a slug, a pig with wings, a character in a bin) at 5, 10 and 20 parts. RTX 4070. PartField grouped the same 81,920 surface points with its own clustering settings; its demo groups triangles instead.

| | PartLLM, 8 bits | PartField |
|---|---|---|
| Borders | follow the shape: eyes, ears, a banana, engines, shoes | good on the mech; ragged on the three rounded models |
| One request | 12 to 95 s, about 5 s a part, after about 12 s of loading | about 7 to 10 s |
| Graphics memory added | 7.4 GB | 2.3 GB |
| Number of parts | about right, with misses: 20 gave 10 on the slug | exact |

- **8 bits.** Only the language model is in 8 bits. Against full precision on the mech, 98.1 % (automatic) and 99.7 % (10 parts) of the points got the same part, and the names were as poor. At full precision the last step does not fit in 12 GB. 8 bits is slower: 80 ms a word instead of 33.
- **Names are unreliable**: arms called "Leg", pig ears "Tail Fin". Grey input, the model turned round, and PartLLM's other instruction (parts without names) were no better. So parts are numbered and the name is kept as a guess.
- **Fewer than ten.** Asked for 5, it gave 1 part on the pig and 2 on the bin character and left out more than 90 % of the surface. It is never asked for fewer than 10; the smallest parts are joined to the neighbour they share most border with.
- **Skipped surface.** A patch of 2 % or more becomes a part, the rest joins a neighbour.
- The same seed does not give exactly the same split twice.

**Cutting** (`stages/parts/partslib.py`). Opinions are passed between neighbouring triangles, badly over inward creases, so borders settle there. Each stretch of border between two parts is filled once and both get that filling, one copy turned over. Where three or more parts meet, the stretches between the meeting points are filled towards one shared point. Pieces therefore close by construction. An edge counts as open when an odd number of a part's triangles use it, whichever way they face: LATO.2's meshes have edges whose triangles face opposite ways (356 on the model tried), and an earlier version that went by direction left hundreds of edges open.

**Checked**
- Cube, cylinder and ring with hand-made labels, with crossings, T-junctions, random labels, a hole and triangles turned over: pieces close and their volumes add up to the whole.
- Five of our models: every triangle keeps its place, UV, normal and tangent (compared on one, detailed and game model); cutting adds no open edge. Pieces of a model that had holes keep those holes.
- Pieces can touch themselves at a few edges (up to about 20 more than before cutting), which strict checkers report.
- Through the server: off, on, another number (rig and animation were not run again), a job from before this stage, export alone, 1 part refused, PartLLM missing refused before starting.
- Blender reads the objects, names and textures. In the page (headless Chromium): colours, pointing at a name, game parts, STL parts.
- `setup-parts.sh` from scratch: the same file, byte for byte, as the first conversion.

**Not checked**: a real print; importing the pieces into an engine; more than one game model.

## Better characters (2026-12-20)

**Built.** `stages/pose` (order -2, off by default) and, in `stagelib.py`, the rule that later stages read its picture. In `stages/animate/run.py`: arms held out by the smallest of 0 to 50 degrees that keeps hand and forearm clear, legs of a squat character raised to 95 % of their length, feet under the hips, long feet tipped less. In `stages/riglib.py`: `two_legged` and `name_by_place`. In `stages/animate/unimate_motion.py`: `eased`. In `stages/retopo/run.py`: `onto_surface`. In `scripts/setup-texture.sh`: a one-line change to ComfyUI's projection.

| What | Before | After | Tried on |
|---|---|---|---|
| Hands inside the body, Idle / Walk / Run | 99 / 14 / 84 % | 1 / 1 / 3 % | second beaver, saved HY-Motion clips. "Before" is the review's figure, from a finer sampling |
| Skin movement at window joins, median frame 0.14 % | 0.96, 0.68, 0.67 % | 0.11, 0.22, 0.13 % | lion, Idle |
| Low-poly mesh to detailed mesh, mean distance | 0.00217, 0.00180 | 0.00163, 0.00146 | two beavers |
| Face pixels with a wrong colour | 6.3, 6.1 % | 4.7, 4.3 % | two beavers, front |
| Best rig penalty | 1.85 (refused) | 0.34 | first beaver, from its picture against redrawn with Qwen-Image 2.1 (FLUX.2 klein was only compared as a drawing) |

**Checked.** The first beaver through the server with Neutral pose, rig and animation: about 13 minutes; it now idles, walks and runs. Its skeleton had a spare joint between hips and thighs that put every leg name one joint off; `humanoid` now notices and the names are repaired. Names by place against SkinTokens' own names: the same for 105 of 107 bones on five characters; pig, lion and slug are refused. Clips fitted to a rat, a mech, a frog and a woman in a dress, with quickly reduced meshes. Eyes: cat and dolphin clean, mech unchanged. Five pictures redrawn with both models.

**Not checked.** Neutral pose on photographs of real people or with a busy background. The new step in the browser. Clips were judged by figures and still frames. Kimodo after these changes.

**Known faults.** The frog's sword arm still sinks in while it runs (14 %; the job warns). Thin parts such as glasses still chip. Fitting takes 20 to 45 seconds for three clips, where it took one.

## Benchmark (2026-12-20)

**Built.** `scripts/benchmark.py` and `benchmark/characters.toml`: 16 characters drawn from words with fixed seeds; three are drawn in an awkward pose so that Neutral pose has work to do. `benchmark/baseline.json` holds the first figures (Qwen-Image 2.1, Direct3D-V3 1.1, HY-Motion, UniMate).

**First run.** All 16 finished without a warning, in 10 to 15 minutes each. Repeating rig and animation for two of them gave the same figures exactly, so a difference in those steps comes from a change. The steps before them were not repeated.

**What it found.** 15 of 16 were rightly taken for a person or an animal. The dragon was drawn upright, taken for a person, and sinks 31 % of its height into the floor. The businessman's face and scalp, and parts of the dragon, get far too little texture. The snake keeps a lump of its coil. The robot's glass dome turns solid white. None of these gave a warning.

**Not checked.** Clips were judged by still frames. The set holds no photographs.

## Faults the benchmark found, and the smaller gains (2026-12-20)

**Built and measured.**

| What | Before | After | Tried on |
|---|---|---|---|
| Surface with under half the usual texture sharpness | 4.7 % | 0.0 % | businessman; same number of islands and the same seams |
| Sinks below the floor, share of its height | 31 % | 0 | dragon, now animated by UniMate |
| Feet above the floor while walking, median | 28 % of its height | 3 % | dragon; horse 3.7 to 0.6 % |
| Surface lost in mesh preparation, 300,000 triangles | 0.21, 4.7, 0.36 % | 0.003, 2.0, 0.06 % | beaver, moss figure, lion |
| The same at 20,000 triangles | 0.45, 22, 2.6 % | 0.002, 10, 0.46 % | the same |

- **Unwrap:** an island cut for being too long was laid out again without a stretch limit. It now keeps its part of the good layout, and an island with more than 2 % of its area squeezed is cut up.
- **Mesh preparation** (`stages/meshlib.py`): pyfqmr with aggressiveness 3, then 7 only when still over budget; loose parts told apart by shared vertices.
- **Token budget:** graphics memory at 1024 is 3,100 MiB plus 0.0948 MiB a token, within 110 MiB on 31 jobs. The budget is cut to what is free.
- **Drawn views for the texture:** tried on three models with UltraTex. Cat (picture taken squarely): the badges go on round the back, with slight ghosts where views overlap. Axe: grip and charm change colour on the back. Frog (picture at an angle): a mouth on the back of the head, the cape changes colour. So it is a switch, off by default.

**Not checked.** An object that really needs the lowered token budget. Clips were judged by still frames and figures; the dragon's wings hardly move when it is asked to flap them.

## Ready for a release: setup, licences, and the reduced low-poly mesh (2026-12-20)

**A second way to the low-poly mesh.** `method = "reduce"` in `stages/retopo` uses the same gentle reduction as mesh preparation, down to twice as many triangles as the vertices asked for. Three benchmark characters from `retopo` on, LATO.2 against reduce:

| | businessman | beaver | skeleton |
|---|---|---|---|
| distance to the detailed surface | 0.0026 → 0.0005 | 0.0020 → 0.0009 | 0.0021 → 0.0008 |
| colour difference | 0.009 → 0.004 | 0.017 → 0.008 | 0.025 → 0.017 |
| outline difference | 0.039 → 0.005 | 0.011 → 0.003 | 0.061 → 0.027 |
| skeleton penalty (lower is better) | about the same | about the same | 0.30 → 0.68, no longer recognised as a person |
| torn edges when bent | about the same | 0.012 → 0.006 | about the same |
| open edges | 0 | 0 | 0 → 450 |

The skeleton's open edges come from the prepared mesh, which LATO.2 closes and the reduction does not. LATO.2 stays the default (the owner, 2026-12-20).

**Snakes.** The benchmark's snake was drawn coiled; the coil grew together, so the walk along the body took the short way and left a loop (15 to 18 % of the surface) hanging on one bone. Small loops straighten out by themselves in `body_of`, large ones do not. The drawing is now asked for stretched out and seen from the side (asking for it "from the front" gave the same coil). A pose in the description, such as "raised up", is then not followed; **Pose: as described** does that. The benchmark's snake again, start to end: torn edges 0.0124 → 0.0003, no lump, no warning. LATO.2 leaves the thin end of the tail ragged. More than 5 % of the surface away from the line gives a warning.

**Ready-made extensions.** `scripts/build-wheels.sh` builds them for RTX 20 to 50 (compute capability 7.5 to 12.0). On a benchmark mesh, voxels at 512 and 1024 and the filled holes were identical to the ones compiled here. They need glibc 2.34.

**Setup notes.** `scripts/setup-done.sh`, the last line of every setup script, copies the script and its list of versions to `stages/.setup`. No copy: it broke off. Another text: it has changed. `setup` in `app/server/src/models.rs` compares.

**Rehearsal of a clean installation.** A copy of exactly what git holds, in a new folder with a space in its name and without the CUDA toolkit set: `setup-geometry.sh`, `setup-bridge.sh`, `setup-texture.sh` and the program part of `setup-retopo.sh` all finished, nothing was compiled, and the packages were the same versions as here. It used uv's cache and this computer's own system libraries, and downloaded no models, so it does not replace the test on another computer.

**Licences.** A finished stage notes its models in `job.json`: those its result names, otherwise those its settings ask for.

## Everyday use (2026-12-20)

**Built.** The list is group 6 in `TODO.md`. `reuse = true` in a `stage.toml` says that a stage reads nothing but its settings and its `inputs`; a rerun from an earlier stage then copies its result from `previous/` when both are the same as before (`keep_unchanged` in `app/server/src/jobs.rs`). Only `retopo` and `unwrap` have it.

**Checked.** In headless Chromium at 1920x1080 on a copy of a benchmark job: the start button in sight, the licence line, a refused rerun shown on the card, a new texture with the low-poly mesh and UVs kept, the tab title, and the notices after stopping and restarting the server. Server and stage tests.

**Not checked.** The chooser's warnings on a computer that really is too small. A slow answer from ComfyUI (not provoked). Hi3D and Enhance after the old reference step was taken out of Geometry.

## Better results (2026-12-20)

Group 7 of `TODO.md`. Run `turned` of the benchmark, from the low-poly textures on: skeleton, swordsman, robot, dog. The texture step was run by itself on the beaver and the businessman.

**Triangles that face inwards.** Measured by looking at the game model from 40 directions: the share of what is seen that shows the back of a triangle. `turn_outwards` in `stages/lowbake/run.py` turns a triangle that is seen more from behind than from the front, and gives the two sides of the surface normals of their own where they meet. A sheet that is seen from both sides alike stays as it is. Over all 16 characters this takes the share from 0.2-3.6 % to 0.2-1.1 %; the worst was the skeleton. Some of what remains is the measurement itself: the detailed meshes show 0.03 to 0.5 %.

**Places no view shows.** ComfyUI's bake also gives out how well each place was seen. Below 0.04 the colour is replaced by one that runs smoothly along the surface between the places around (`stages/texture/unseen.py`). With a limit of 0.25 or 0.08, hems and teeth that can be seen became blurred. 10 to 15 seconds more. TRELLIS.2's texture does not need it.

**Facing forward.** `stages/rig/facing.py` finds the upright plane whose two sides are mirror images. On all 16 characters, also when turned by 40 and by 90 degrees on purpose, it gave the right direction. The dog was the only one that did not face forward. Its walk went 0.11 of its length before and 1.8 after.

**Kept work.** `_tries` and `_motion` carry a note of what they were made from (`made_from.json`); a rerun takes them over from `previous/` when it is the same. Rig and Animate on the swordsman after a new texture: 26 seconds, about 3 minutes 20 before.

**Not checked.** Grazing animals seen from the side, whose head is not the highest end. A full run from a picture to the export with all of this together.

## The Unity package in Unity (2026-12-20)

Unity 6000.6.9f1 with URP, run without its window by a script that did the steps of the note. Swordsman, pirate skeleton (1.8 m) and dog (0.7 m), animated.

**Bones.** Left to match the bones itself, Unity was wrong on 5 of the benchmark's 13 people, although the names are Mixamo's: right foot = toe (skeleton), hands = a finger (swordsman), head = neck, thumb = little finger. Leaving out the end bones changed nothing. `stages/export/unity.py` now writes `character.fbx.meta` with the match. Unity drops the match when the bones' places at rest are not in the file too. With them all 13 are right. On the skeleton this also removed a warning about the foot's rotation, and standing still it sinks 9 mm into the floor, no longer 34 mm.

**Checked.** No errors about the file. Size, feet on the floor, facing +Z, material with colour and normal map, Extract Materials, metallic and occlusion pictures, Humanoid valid, Enforce T-Pose (12 of 13; the figure with 72 bones has to be posed by hand), clips play and repeat without a jump, the swordsman's clips on the skeleton.

**Not checked.** An animation from Mixamo or the Asset Store. The windows themselves: names of tabs and buttons come from Unity's documentation, those of the material also from URP's source. HDRP and the built-in pipeline. Older versions of Unity.

## Glass (2026-12-20)

The cut-out leaves glass half transparent over an area. Laid on white for the painting model, it became white, and the model painted it solid white. `stages/cutout/glass.py` looks for half-transparent pixels more than 0.5 % of the picture away from an outline, goes on from there to pale pixels that are not quite solid, and gives them a tint. On the 16 benchmark characters it found the robot's dome and nothing else; the other 15 pictures stay the same to the pixel. The robot was painted again (without the detail step): tinted dome from the front, the side and the back.

**Not solved.** The glass cannot be seen through. The geometry has an empty shell there, with the things inside painted on it, so a transparent material would show an empty robot from the side. That needs the things inside as a model of their own, and a second material in every step after the texture.

**Not checked.** Other kinds of glass: spectacles (too thin for the 0.5 %), visors, bottles, a picture whose background is already transparent. TRELLIS.2 as the painting model lays the cut-out on black and does not use the tint.


## Placing the bones by hand (2026-12-20)

**Built.** `stages/rig/placed.py` and the setting `rig.joints` (hidden in the settings form): `{"skeleton": mark, "at": {bone number: [x, y, z]}}`, places in the rigged model, bone numbers in the order of its skin. The mark is the start of the shape key of the skeleton the numbers count in; the Rig step writes it into `asset.extras.skeleton` of `rigged.glb`, and places for another mark are not used, with a warning. The moved joints are set in the chosen try, the joints below stay where they are, and the inverse bind matrices follow. SkinTokens then runs with `use_skeleton` on. It keeps only bones that have weights, so the copy it gets marks the bones to keep: those with weights and a person's 22 main bones. Its weights are carried back onto the whole skeleton by name, and the result is kept in `rig/_placed` with a note, so the same places are not fitted twice. Body = person writes a skeleton of 22 bones from the middle places of 12 benchmark characters, scaled to the model's height and arm span. In the page, `app/ui/src/lib/boneEditor.ts` draws the dots, finds the limb under the pointer (from where the ray goes in until it has come out of everything it went into, the span nearest the dot's depth), mirrors by name for a person and by place for an animal, and sends the places with Apply. `limbless.write_skinned` now writes both skeletons that are not made by SkinTokens.

**Checked.** Swordsman: both elbows moved by hand came back exactly where they were put, 12 seconds; fitted again with the same places, 0 seconds; with a wrong mark, not used and a warning. Its bend tear 0.0048 before, 0.0050 after (the move was a test, not a correction). The person's skeleton on the swordsman: 22 bones, bend tear 0.0074, and the idle, walk and run clips play; its hands got no weight, because the wrist sits at the end of the arm mesh. The dog, made unusable on purpose: shown as Skeleton to correct, one leg joint dragged in the browser, then usable, animated, warnings gone; with Both sides both front legs moved. In Chromium: dots, names on hover, drag, undo with Ctrl+Z, Start over, and what Apply sends. 67 Python tests (7 new), 40 Rust tests.

**Not checked.** Placing bones on the robot, the dragon, the horse or a VRoid-named skeleton; touch screens; a skeleton whose bones are in a different order after the animation step (the page then offers Place bones only where the mark is in the file).


## Clip library (2026-12-20)

**Built.** `scripts/setup-library.sh` fetches Mesh2Motion's list of clips, its 250 clips for people and a short video of each, at a fixed commit, and unpacks each clip once with `stages/animate/library.py` into the .npz the stage reads (the meshoptimizer package, 0.2.30a0, runs in a throwaway environment; its raw decoding makes too little room unless given a record the size of one element). The people's skeleton has the 22 main bones under Unreal's names in the stage's own order, rests in a T-pose facing +Z, in metres, so the clips go through the same fitting as HY-Motion's and Kimodo's: feet held, arms kept clear of the body. The library marks which clips loop; most lead from their last frame back to the first, a few end on the first, and `round_trip` tells them apart. The Animate setting `library` names the clips; Motion model = library leaves out the clips written in words. The stage names both sources in `used_models`, so the licence list of an export names Mesh2Motion. In the page, `ClipLibrary.svelte` lists the clips from `/api/library` and plays their videos from `/api/library/videos/`.

**Checked.** All 249 clips read back to within 0.15 mm of their own joint places. The swordsman with Walk_Relaxed, Jog, Sword_Attack and Dance_Simple added to its three clips: 54 seconds, the three kept, no warning; with only Idle_Sword, Sword_Attack and Jog and no motion model, 23 seconds. The dog with a ready clip: left out, with a warning, in 3 seconds. In Chromium: search, kinds, video, ticks, and what Apply sends. 70 Python tests (3 new), 40 Rust tests. The licence acceptance was tried in a copy of the accepted list, not the real one.

**Not checked.** Clips that travel (the _RM ones) and their feet; clips that lie on the floor (Zombie_Rise, Hit_Knockback reach 0.46 to 0.63 m below the toes' rest height, as a lying body does); the videos are 100 pixels wide.

## Ready clips for four-legged animals (2026-12-20)

**Built.** `setup-library.sh` also fetches the fox's 20 clips and the horse's 13 with their videos, and `library.py --animal` unpacks each with every bone from the hips down. Both face +Z. The library marks few animal clips as looping, so walk, trot, run, gallop, idle, sneak and swim are taken as loops. `stages/animate/beasts.py` takes both skeletons apart by where the joints are: feet are ends below a quarter of the height, two ends whose paths part below half the height are one leg, the head is the highest other end, the tail is an end behind the hips. That gives the back, neck, tail and four legs. Each bone of the model follows the clip's bone at the same share of its line and turns as far from its rest as that one does. The first try matched the clip's bone directions instead: it bent the dog into the fox's crouch and turned it 60 degrees aside, with 5 % torn edges. The hips move in proportion to the legs' height. The result goes through the same settling as UniMate's clips (`creature.settled`: feet on the floor, loops closed). A person's clips are left out for an animal, and the other way round, with a warning. The Mesh2Motion licence is now required whenever `library` is filled in (`with` in `[[requires]]`, new), not only for Motion model = library: before, the clips could be used without it.

**Checked.** The dog (turned job) with fox Walk, Trot and Sit and horse Walk beside its two UniMate clips: the four play facing forward in the dog's own stance, worst torn edges 0.1 to 1.5 %, in 2 seconds. The swordsman with two people's clips and fox/Walk: the fox clip is left out with a warning. In Chromium: the library shows the animals' clips for the dog, plays the fox's video, and Apply sends the right settings. 73 Python tests (3 new), 40 Rust tests.

**Not checked.** The horse, lion and other four-legged models made earlier; clips that lie down (Sleep, Death) or rear up, on the floor.

## Animations of your own (2026-12-20)

**Built.** The server reads FBX with [ufbx](https://github.com/ufbx/ufbx-rust) (the official Rust bindings, MIT or Unlicense; it compiles ufbx's single C file), in metres with Y up, without meshes or pictures. `app/server/src/fbx.rs` evaluates the scene at 30 frames a second, takes every node that is not a mesh, light or camera, and writes their local transforms as a GLB with one animation per FBX take; parts that never change get no track. A file is kept in the job's `input/clips` as GLB, by `POST /api/jobs/{id}/clips` or `studio clip`. In the stage, `own.py` reads each animation with the library's reader (`library.posed`, split out of `motion` and checked to give the same clips to within float rounding). The skeleton is everything below the node where the body branches: up from the lowest node above all turning nodes to just under the outermost node, then down through single children. Bone names of a known convention, after any `prefix:`, and a head well above the hips make a person, turned so the left thigh lies on +x. Anything else goes to `beasts.lines` as a four-legged animal, turned towards its highest end that is not a foot. The clips enter the same paths as the library's: a person's clip whose ends match is a loop as made, otherwise `find_loop` looks for one. The Mesh2Motion licence is now asked for only when `library` names clips. Before, Motion model = library asked for it even with no ready clip.

**Checked.** The swordsman's own exported FBX (65 bones, Mixamo names, four takes), converted in 26 ms, back onto the swordsman: Idle, Walk, Run and Jog loop with foot slide under 0.4 mm, worst torn edges 0.05 to 0.9 %, 27 seconds with no motion model. The dog's animated GLB with six clips back onto the dog: its legs, back, neck and tail found, all six fitted in 1.4 seconds. In Chromium: adding an FBX, a broken file refused with ufbx's reason, removing a file, Apply off while nothing changed. 76 Python tests (3 new: a person facing away with `mixamorig:` names, a four-legged animal facing away, a lion with a person's names), 41 Rust tests.

**Not checked.** A file from Mixamo itself, or from Blender, Unreal or Unity; FBX takes that move the whole character through the world; GLBs compressed with meshopt are refused, not read.

## Weight brush (2026-12-20)

**Built.** `app/ui/src/lib/weightBrush.ts`, opened by **Paint weights** on a model the Rig step marked. It colours the model by the chosen bone's share and paints into the model's own skin attributes, so a clip played in between shows the change at once. Each dab moves the bone's share towards 1 (Add), towards 0 (Take away) or towards the mean under the brush (Even out), by strength times a smooth falloff. The other bones of the vertex make room in proportion, and what is taken from a vertex's only bone goes to the bone above it. Four bones to a vertex are kept, as a game engine has them. Both sides: bones paired by name, the point mirrored about the middle of the model. Undo by stroke. The rest positions come from three's `getVertexPosition` in the world, as the model is drawn. The page sends the whole weights of every painted vertex as the hidden Rig setting `painted`, with the skeleton's mark. The Rig step puts them over its own weights as its last step (`placed.paint`), and drops them with a warning when the mark differs. The tries and the skin fitted to placed joints are cached by settings that `painted` is not among, so a new paint reruns the step in seconds.

**Checked.** In Chromium on the swordsman: the heat map, a stroke on the left shoulder of 368 vertices on both sides, undo, Apply. The Rig step ran in 4 seconds. Every painted vertex came back in rigged.glb as sent (within 3e-8), and the four own clips were fitted again without a warning. 77 Python tests (1 new), 41 Rust tests.

**Not checked.** Painting a body without limbs (the button showed only on models with a mark, which those lacked until the next part); painting on a draft skeleton; how painted weights hold after Place bones changes the skin around them (they are kept as painted).

## Weapon in the hand (2026-12-20)

**Built.** `stages/rig/weapon.py`, run by the Rig step as its last step when the hidden setting `weapon` names a GLB in the job folder. Every mesh of the file is read with its world placement, its main material's colour, ORM and normal pictures kept (the other materials take its colour at one corner). The handle is found as the narrower end along the longest axis; the grip sits 12 % of the length up from it. The weapon's vertices are added to the character's mesh, all weighted to a new bone `weapon_r` or `weapon_l` under the hand, and its UVs moved into a strip beside the character's: each texture grows to one and a half times its width, the weapon's at half size in the new strip. The hidden setting `weapon_grip` (`{"at", "turn", "size"}`, from the hand's joint) says where it sits; empty, the handle goes into the palm (the middle of the skin the hand moves) and the blade points forward, 45 % of the character's height long. The server keeps the weapon as `input/weapon/weapon.glb` (`POST`/`DELETE /api/jobs/{id}/weapon`, a GLB upload or another job's `lowbake/game_model.glb`). In the viewer, **Place weapon** hangs three's TransformControls on the weapon bone in the hand's own directions, with a size slider; Apply sends the bone's change put onto the grip it was made with. Place bones and Paint weights leave the weapon bone and its vertices alone.

**Checked.** A box sword (handle 0.2 m, blade 0.8 m) in the swordsman's right hand: 16 vertices added, the Rig step and its clips rerun in 35 seconds, the sword following the hand through Idle, Walk, Run and Jog in the clips picture, the bone in the Unity FBX. In Chromium: the panel, Place weapon, the Turn handles at the hand, size 150 %, Apply; the grip came back with size 0.45 → 0.675 and the same place and turn. The endpoint refuses an FBX, a file that is not GLB and an unknown job, and copies another job's game model. The dog's textured game model in the swordsman's left hand: 5,460 vertices, its colours in the right third of a 3072 × 2048 texture. 79 Python tests (2 new), 41 Rust tests.

**Not checked.** Turning with the handles in the browser (only size was changed there; the turn is put together by the same rule as size and place); a weapon with several textured materials; the left hand in a played clip; a four-legged animal: the panel shows only for a two-legged character, and the Rig step refuses the setting on any other.

**Exports checked (2026-12-20).** A copy of the swordsman with the box sword at 150 % was exported in a scratch folder as GLB, FBX, Godot, Unreal and Unity, and each file opened in Blender (the Godot and Unreal engines are not installed here, so only their files were read). In every file: 66 bones (67 in Unreal), `weapon_r` under the right hand (`hand_r` in Unreal), the four clips, and the sword's 16 vertices all wholly on `weapon_r`. Through every frame of every clip the grip's place in the hand changed by 0.0000, the sword's own shape by at most 0.003 % of the character's size, while it travelled up to 0.51 of the size with the hand. A mid-Run frame rendered from the Unreal FBX and the Godot GLB shows the same pose with the sword in the right hand. Nothing needed fixing.

## Whole piece: a modelled weapon kept stiff (2026-12-20)

**Built.** A fourth mode of the weight brush. One click finds the piece of the mesh under the pointer (vertices joined by faces, those at the same place counted as one so that UV seams do not cut it) and gives every vertex in it wholly to the chosen bone; it goes to the Rig step as painted weights, like a stroke. A piece of more than 40 % of the vertices is refused with a note, since the weapon is then fused with the body. While testing it, two faults of the brush were found and fixed: its rest shape was read from the skeleton's matrices of the last frame drawn, which after a clip are those of the clip, so strokes missed the model; `mesh.skeleton.update()` now comes first. And the bone and clip lists of its toolbar took the whole width of the view.

**Checked.** In Chromium on the swordsman, after a clip had played: a click on a tassel at the belt gave its 135 vertices to the Hips bone; clicks on the body, legs and arm were refused with the note; Apply became available.

**Not checked.** A real character with a separate modelled weapon: none of the test characters has one. LATO.2 makes the mesh in one piece where the model is, so a weapon held against the hand is likely fused with it and needs the brush; the **reduce** way of making the low-poly mesh takes triangles away from the detailed mesh and should keep pieces that were separate there apart (not tried).

## Ready clips for more animals (2026-12-20)

**Built.** `scripts/setup-library.sh` fetches the clips of all eight of Mesh2Motion's animal skeletons; `library.py` unpacks an animal from its hips, or its pelvis, or the top of its skin (the snake's root is at its head). `beasts.py` takes any skeleton apart the same way, by place: the main line from the tip of the head to the tip of the tail (for a standing body the end furthest forward near the middle, and the one furthest back; for a body less high than a tenth of its length, the longest way through the skeleton, from the end named or placed as a head), legs (an end near the floor and off the middle; ends that part near the foot are toes of one leg), and other limbs long enough and not pointing up (ears, horns), wings if they reach far to the side. The model's bones follow the clip's at the same share along each line, separately in front of the hips and behind them; limbs are paired by kind, side and nearest place along the body, and any left over follow a limb of another kind nearby. The body is carried by the clip's joint at the model's root's place, scaled by the hips' height (or the length, lying). Animal clips are now allowed on a skeleton taken for a person's too; clips for people still only on a person.

**Checked.** The body found for all eight Mesh2Motion skeletons and for our dog, horse, dragon and snake (printed and read through). Our snake, lying along x: all seven snake clips in 37 seconds, worst torn edges 0 to 0.3 %. Our dragon, rigged as a person sitting up, with wings from its shoulder and head: five dragon clips and the bird's Flap, torn edges at most 0.8 %. The dog's fox clips again: torn edges as before within 0.3 points, Sit 2.1 % (1.5 % before). 82 Python tests (3 new: a spider's eight legs from one anchor bone a side, a snake along x, front legs held up taking the clip's front legs).

**Not checked.** A bird, spider, shark or kaiju made in Anazurie: none of the test characters is one. Flying clips are put on the ground like the others (wrong, measured later: see "Flying clips"). Our dragon's curled tail is taken for a leg. In the browser: the body list was built and type-checked, not clicked through.

## Bending while placing bones (2026-12-20)

**Built.** `BoneEditor.bend` in `app/ui/src/lib/boneEditor.ts`. Playing a clip in Place bones saves the bones' places, their inverse bind matrices and the skin weights, moves the bones to the dots (parents first, in each parent's frame) and binds the skeleton there again. A bone counts as changed when the way to one of its children is longer, shorter or turned. The skin of a vertex is redone only where changed bones hold at least 1 % of it: the share held by those bones and their parents and children goes to the nearest three of them by distance to each bone (from its joint to the middle of its children), weighted by 1/(d² + (2 % of the height)²)²; four bones a vertex, as before. Rest pose puts everything back, and dragging waits while a clip plays.

**Checked.** In Chromium on the swordsman: Place bones, Run played before and after dragging the left elbow toward the wrist; the arm bends lower, the model does not tear, Rest pose brings the dots back and Undo stays available. Type check and build clean.

**Not checked.** The same moment of a clip before and after a move (the page's own clock could not be held still from the test), so how closely the rough weights foretell SkinTokens' after Apply is not measured; an animal's skeleton.

## Placing bones on bodies without limbs (2026-12-20)

**Built.** The limbless branch of `stages/rig/run.py` now marks `rigged.glb` the way the other branch does, with the mark of the skeleton as laid, so the page offers Place bones and Paint weights. Placed joints go to `limbless.moved`: the middle line of the body is bent along with the joints (each piece moves as the joints at its ends did, so it keeps its curve; the tips go with the last joints), and only vertices of the two stretches beside a moved joint are measured against it again with `on_line`, kept within those two stretches. Their weights come from the same sharing as before (`limbless.shared`). The root goes on standing between the two lines unless it was moved itself. Painted weights are put over the result as on any rig.

**Checked.** A test: the same place gives the same weights, and a joint moved half a stretch along a tube hands about half a stretch of skin from one bone to the next, while the middle of the body keeps its weights. On the benchmark snake (in a scratch copy): moving the Neck joint halfway back gave the Neck 544 vertices' worth of weight instead of 421 and the bone behind it 262 instead of 392, kept the mark, and the bend test tore 0.6 % of the faces. In Chromium the dots showed along the snake, a dot was dragged, Crawl played on the moved bones, and Apply ran the Rig step with both joints in two seconds.

**Not checked.** A joint dragged sideways off the body, or past its neighbour (the skin stays within the two stretches); painting on a snake in the page.

## See-through glass (2026-12-20)

**Built.** The cut-out (setting `cutout.glass`, default `clear`) takes the glass that `glass.py` finds out of `cutout.png` and `flat.png`, so that every later step builds and paints what is inside it, and keeps the glass by itself as `cutout/glass.png`. Only glass that `glasslib.round_enough` accepts is taken out: at least 0.4 % of the object after thin bands are opened away, and at least 0.15 times as wide as it is tall; other glass is tinted as before. `stages/glasslib.py` turns the outline about its upright middle into a shell of at most 20 rings of 40 points, open at the foot. Its place: the model's height matches the object's in the cut-out without the glass, and its depth is the middle of what lies in a thin slab at its foot. Low-poly textures adds it to `game_model.glb` as a second primitive with a material called glass (BLEND, two-sided, roughness 0.05, alpha 0.35, the picture's colour mixed with a cool tint). The Rig step takes it off first (it would confuse SkinTokens and the limbless test), turns it with the model when the model is turned to face forward, and puts it back at the end with all its weight on the bone that carries most of the skin around it. `Rig` skips it. The GLB export resizes every primitive; `Character` reads it, and the FBX gets it as a second material on the same mesh (ByPolygon), with Opacity and TransparencyFactor; the Unity and Unreal notes say how to make it transparent. OBJ leaves it out.

**Checked.** Of the 16 benchmark cut-outs only the robot has glass (9 % of it), and it is round. The robot built again from the cut-out: VecShape made the eye mechanism as a shape of its own; Low-poly textures put a shell over it, at first too far back (the depth came from the middle of the body below; now from the collar it stands on). The Rig step put the shell on Head and bent as before. In the page: clear dome, mechanism inside, from the front and the side, and it moves along in a clip. Blender read the FBX and the GLB: one mesh, two materials (8,870 and 17,424 faces before the shell was thinned to 20 rings; 8,409 and 1,560 after, on a model built again), the glass at alpha 0.35, three clips. Tests: taking out and putting back, the shell's size and roundness, the FBX's second material and the engine notes.

**Not checked.** The Unity and Godot packages in the engines; a jar or bubble that does not stand on anything; glass seen from above (the shell is open at the foot); a picture drawn from the side, where the outline is the side view.

## Flying clips (2026-12-20)

**Measured first.** The note that flying clips were put on the ground had not been measured. A new measure, `off_the_floor` (how far the lowest point of the model stays off the floor all through a clip, as a share of its size), on the benchmark dragon: the library's dragon Fly Flap 0.27 and Fly Glide 0.29, the bird's Flap 0.26 and Glide 0.39, Take Off and Land start or end on the floor, Walk 0. Mesh2Motion's flying clips carry their height, `beasts.Target.moved` keeps it, and `creature.let_down` already left clips with wings alone. What stayed low was the clip written in words, "Fly: it flaps its wings": UniMate flaps the wings where the dragon stands, 0.035 off the floor.

**Built.** `creature.settled` lifts a clip whose name or words say that it flies, soars, glides or hovers (`AIRBORNE`; flapping alone is not enough, a bird may flap on the ground) until its lowest point is 0.2 of the model's size off the floor, the whole clip by the same height; `lifted_into_the_air` notes by how much. The clip's name now goes with its words to `fitted`, so "Fly: it flaps its wings" counts. The library clips are above that already and stay as they are.

**Checked.** On the dragon: written Fly lifted by 0.165 to 0.2 off the floor, the library's Fly Flap and Take Off unchanged, Walk on the floor. A test on the test figure.

**Not checked.** A person's clip written in words ("flies like a superhero") goes another way and is not lifted; a written clip that takes off or lands is lifted all through.

## Your own clips for any animal (2026-12-20)

**Built.** `own.clips_in` checked an animal's file with the old four-legged reader (`beasts.lines`), which turned away anything without four feet. It now uses `beasts.body`, as the library's animal clips do, and calls the kind "animal", or "snake" for a body lying down. Which way the file faces is `own.heading`: towards the first bone named head, neck, skull, jaw, beak, snout or muzzle, seen from the root; without such a name, standing, towards the highest end that is not a foot and has no twin (wings, ears and horns come in pairs), preferring the end whose way from the root passes the most branchings (front legs and wings branch off on the way to the head, not to the tail); lying, from one end of the longest way through the skeleton to the other (`beasts.body`).

**Checked.** Mesh2Motion's eight animal skeletons, each turned five random ways: with their names all eight face within half a degree of the right way; without names the bird, dragon, fox, horse and kaiju do, the shark and spider face backwards and the snake depends on how it lay. The benchmark snake's animated file put back in as a clip of its own: refused before ("1 feet, not four"), now it plays, moving 0.547 of its size where the original moved 0.55, with 0.05 % of edges torn. Tests: a named snake both ways, an unnamed bird whose wings are higher than its head.

**Not checked.** A real downloaded file of a bird, dragon or spider (Mesh2Motion's own files are compressed with meshopt, which clip files may not be).

## Mixamo files (2026-12-20)

**Tried.** Mixamo needs an Adobe sign-in, so its own exports as three.js publishes them among its examples were used: `Samba Dancing.fbx` (FBX 7.4, centimetres, `mixamorig:` names, one take called mixamo.com) and `Xbot.glb` and `Soldier.glb` (Mixamo skeletons with seven and four clips). All went in with `studio clip` and onto the swordsman (in a scratch copy) with no motion model.

**Found and fixed.** Xbot's sneak_pose moves joints 3.7 cm off the lengths of its own bones (it has translation keys on every bone), and the check meant for the motion models' files stopped the whole step. A clip from a file, the library's or the user's, is now kept and the stretch logged: only its turns are used, on the character's own bones. The check still stops a motion model's file.

**Checked.** All 12 clips fitted: the samba 18 s and Xbot's and Soldier's walk, run and idle looped, foot slide 0, at most 0.5 % of the height below the floor, worst torn edges 0.9 to 6 % (the swordsman's own clips tear 2 to 5 % on this job, which holds the test sword at 150 %). In the clip picture they face forward and move as the names say; the FBX take named mixamo.com is named after its file.

**Not checked.** A file downloaded from Mixamo itself, with or without skin ("Without Skin" makes a skeleton-only FBX); Mixamo's "In Place" option. Xbot's agree, headShake, sad_pose and sneak_pose are additive clips, meant to be layered over another; alone they show only a small change, and are not layered here.

## AutoRemesher as a third way to make the low-poly mesh (2026-12-20)

**Built.** Method `autoremesher` in `stages/retopo`. `scripts/setup-autoremesher.sh` fetches AutoRemesher 1.2.0's AppImage (MIT), checks it against our SHA-256 and unpacks it into `stages/retopo/vendor/autoremesher`. The stage writes the prepared mesh as OBJ, asks for twice `vertex_count` quads at adaptivity 1, drops repeated polygons, saves the quads as `lowpoly_quads.obj`, cuts each quad along its shorter diagonal for the GLB, and then runs the usual cleaning, winding check and measurements. Its Qt has only the X plug-in, so it runs with `QT_QPA_PLATFORM=xcb`, inside `xvfb-run` when there is no display.

**Measured** on the beaver in a Hawaiian shirt (job 6b273046, 299k triangles), against LATO.2 on the same prepared mesh:

| | LATO.2 (4,000) | AutoRemesher, adaptivity 0 | AutoRemesher, adaptivity 1 (built) |
|---|---|---|---|
| Vertices / triangles | 4,680 / 9,341 | 4,916 / 9,820 | 5,083 / 10,092 (4,870 quads) |
| Time | 76 s on the graphics card | 4 s, processor | 11 s, processor |
| Open / non-manifold edges | 3 / 0 | 12 / 6 | 84 / 8 |
| Folded edges, parts | 132, 7 | 102, 7 | 235, 8 |
| Low-poly to detailed: mean, worst 1 % | 0.0022, 0.0099 | 0.0015, 0.0077 | 0.0016, 0.0061 |
| Detailed to low-poly: mean, worst 1 %, max | 0.0021, 0.0094, 0.014 | 0.0063, 0.108, 0.176 | 0.0029, 0.024, 0.045 |

The last row is the one that matters: how much of the detailed model the low-poly one leaves out. With even quads (adaptivity 0) AutoRemesher lost both hands, the collar, the lapels and the sleeve edges; with adaptivity 1 it still lost the fingers, the shirt's hem and edges and the sunglasses' arms. LATO.2 left nothing out at 0.015. At adaptivity 1 AutoRemesher made 4,880 quads when 9,400 were asked for (2,092 of 4,500 at the default), hence the doubled target.

**Found and fixed.** AutoRemesher remeshes each island alone and joins them; where they meet, 7 to 14 quads come out twice. Cut into triangles from different corners, the copies passed `unique_faces` and showed as 50 to 80 non-manifold edges and dozens of "parts". They are now dropped as polygons, before cutting.

**Checked.** 91 stage tests, including a run of the real program on a sphere (closed, no faces turned), and the server's 41 tests.

**Not checked.** Other characters; the bend test (rig and animate on the quad mesh); UVs, texture and bake on it; the page in a browser; a machine without a display.


## LATO.2 part by part (2026-12-20)

LATO.2's paper describes part-wise generation and topology-adaptive editing; its code (ours and the latest, 19 Nov 2026) has neither. We already run its newest weights (v1.0+rl, 18 Nov 2026), and our runner rebuilds faces itself, so upstream's new hole filling does not matter here. Upstream's new image-to-mesh script starts from TRELLIS 1, so it adds nothing to TRELLIS.2.

**Built:** `method = lato2_parts` in the low-poly stage (`stages/retopo/lato2_parts.py`). PartLLM splits the prepared mesh, with the parts stage's own code (about 10 parts, **Parts** setting). Parts under 0.3 % of the surface join their nearest neighbour. Each part, with 3 % of the model's size of surface around it, is placed alone by LATO.2's vertex flow, enlarged to fill its grid. Each part then keeps only the vertices on its own surface. The topology flow joins the union at once (it takes up to 10,000), conditioned on the whole model, and the runner's surface rebuild makes the faces, filling holes up to 400 edges (the cuts leave cracks a little over the runner's 200). Vertices are shared out by surface, at least 150 per part, allowing for LATO.2 placing more than asked (1.6 times on small parts, 1.08 on large). Up to 8,000 vertices.

**Measured on the beaver (job 6b273046-ab9296), 4,700 asked, the stage's own measurements:**

| | LATO.2 | LATO.2 part by part (2 runs) |
|---|---|---|
| Vertices, time | 5,150, 80 s | 4,787 and 4,572, about 4 min (PartLLM 70 s) |
| Open edges, folds, pieces | 3, 103, 6 | 0 and 0, 87 and 79, 8 and 7 |
| Detailed → low: mean, worst 1 %, max | 0.0016, 0.0113, 0.016 | 0.0011–0.0012, 0.0052 both, 0.022–0.034 |
| Low → detailed: mean, worst 1 % | 0.0017, 0.0131 | 0.0012–0.0013, 0.0056–0.0105 |

Before the stage's clean-up, outside it, with two seeds each: mean detailed → low 0.0021 for LATO.2 against 0.0013 part by part, worst 1 % 0.009–0.011 against 0.0044–0.0047. Less of the detailed surface was more than 0.01 away: 0.29 % against 1.5 %. In the pictures, part by part keeps the whole sunglasses frame with its arms, the ears and the teeth, which LATO.2 tears or rounds off, and follows the fingers more closely with fewer triangles. Worse: the shirt front is more ragged, and the largest gap (one patch of the shirt front) is larger.

**Tried and dropped:** cutting parts larger than 20 % of the surface into pieces (k-means). The detailed surface came out closer, but faces stood off it along the new cuts (low → detailed worst 1 % 0.05). A split with the head and shirt merged into one 72 % part did as well as a split with them apart, so the gain comes from the small parts getting their own grid, not from cutting the large ones. Asking for 7,000 vertices was no closer than 4,700.

**Found and fixed:** LATO.2 sometimes wraps a flat patch (the sealed underside of a foot or the tail) in a closed shell of its own, two layers lying on each other. Part by part made up to 8 of them. Closed pieces that are on average thinner than 0.0001 of the model's size are now removed for both LATO.2 methods (measured: such shells under 0.000025, sunglasses arms from 0.0004). An earlier cut-off of 0.002 would have taken sunglasses arms. Also fixed: the 5,000-vertex limit for LATO.2 had stopped being applied (since the AutoRemesher change earlier today).

**Checked:** 95 stage tests (new: part budgets, joining tiny parts, flat pieces, the stage's requirements), 41 server tests; the stage run end to end three times on a copy of the job, and whole-model LATO.2 once.

**Not checked:** other characters; whether the split differs from run to run in ways that matter (PartLLM gave three different splits of the beaver with the same seed, all three fine); UVs, texture, bake and the bend test on the result; the setting in the browser.

## LATO.2's editing as a repair: tried, not built (2026-12-20)

The paper's topology-adaptive editing runs only the topology flow again on vertices that are already placed. Tried as a repair of the beaver's two low-poly meshes from the section above (the stage's output, LATO.2 and part by part): the topology flow scored every vertex pair of the finished mesh; faces on folded edges or more than 0.006 from the detailed surface, grown by one ring of neighbours, were removed and refilled from those scores by the runner's surface rebuild, with every other face kept. Also tried: rebuilding the whole mesh from the scores. Scripts: `tools/tflow_logits.py` and `tools/repair.py` in the session's scratch folder, not kept.

| | Folds before | Repaired | Whole mesh rebuilt |
|---|---|---|---|
| LATO.2 | 103 | 114 | 124 |
| Part by part | 79 | 74 | 100 |

Distances barely moved, except that the repaired part-by-part mesh stood farther off the surface (low → detailed worst 1 % 0.0105 → 0.019). The model agrees with 57–72 % of the folded edges, nearly as often as with the rest (84–86 %), so it does not see them as wrong. The reason: most counted folds are real. Where the detailed surface nearby also has faces turned both ways (a thin edge, such as the shirt's hem or a lens rim), the fold belongs there: 70 of LATO.2's 103 and 63 of part by part's 79. The real faults are 27 and 13. Not built.

**Fold count fixed (2026-12-20):** the stage's `folded_edges` now counts only folds that the detailed mesh does not have within 0.01 of the model's size; the others are reported as `thin_edges`. On the beaver: LATO.2 32 folds and 71 thin edges, part by part 15 and 64. Fold counts written earlier in this file count both.

## LATO.2 part by part on a second character: the rat samurai (2026-12-20)

Job 6b25fdd5-9282b9 ("a giant rat samurai warrior in a t-pose"; a million triangles before the bridge stage), 4,700 vertices asked, the stage run on a copy of the job. LATO.2: 118 s, 4,555 vertices. Part by part: 419 s (PartLLM 73 s), 4,602 vertices, 3 open edges.

TRELLIS.2 gave this model a flat square ground plate under the feet: 63 % of the prepared surface, within 0.01 of the bottom. PartLLM made it a part ("Platform") and part by part kept it, spending 2,020 of its 9,195 triangles on it; LATO.2 mostly dropped it (397 triangles). The stage's distances are dominated by that plate, so they were measured again on the character alone (everything above 0.012 from the bottom):

| Character only | LATO.2 | Part by part |
|---|---|---|
| Triangles on the character | 8,699 | 7,175 |
| Detailed → low: mean, worst 1 %, max | 0.0021, 0.0086, 0.021 | 0.0019, 0.0082, 0.022 |
| Low → detailed: mean, worst 1 %, max | 0.0038, 0.061, 0.110 | 0.0024, 0.020, 0.053 |
| Detailed surface more than 0.01 away | 0.46 % | 0.33 % |
| Folds (not in the detailed mesh), thin edges | 50, 147 | 32, 111 |

In the pictures, part by part's hand has four separate clean fingers where LATO.2's is torn and spiky, and the helmet's horns are clean where LATO.2's have spikes; the helmet's side flaps are ragged in both, more so part by part. So the gain held on a second character, smaller than on the beaver, with a fifth fewer triangles on the character. Open: the ground plate, which part by part keeps and should not.

## Ground plates removed in the bridge stage (2026-12-20)

TRELLIS.2 sometimes puts a flat slab under a character's feet, as wide as the model: 3 of 9 prepared meshes looked at had one (the rat samurai, the bipedal mech, the slug), up to 63 % of the surface and 47 % of the raw triangles (1.87 million of the rat's 4 million). It cost a fifth of part-by-part LATO.2's triangles and half of the detailed mesh's budget.

**Built:** `stages/bridge/ground.py`, run before the reduction (setting **Remove a ground plate**, on by default; skipped when the input's UVs are kept). A plate is upward-facing area in the lowest 3 % of the height of at least 0.3 times the model's footprint (measured: 0.91–1.95 with a plate, 0.000 on the six without). The mesh is cut 0.004 of the height above the layer's top (where 95 % of its area lies), triangles are clipped at the cut, and the openings the feet leave are filled flat, facing down, with the parts stage's ear clipping. No new library.

**Measured:** on the three with a plate, no new open edges, one filled opening per foot or tail (2–6), 4,475 of 4,498 fill triangles facing straight down; 0.4–1.4 s on 300k–1M triangles, 4.9 s on the rat's 4 million. The beaver and the frog are left alone. Rat, after the bridge stage without its plate, 4,700 vertices asked: LATO.2 1 min 40 s, detailed → low mean 0.0020, worst 1 % 0.0078, low → detailed worst 1 % 0.062, 30 folds; part by part 4 min 45 s, 0.0019, 0.0080, 0.015, 24 folds.

**Found and fixed on the way:** part by part ran the machine out of memory on the plate-free rat (22 GB, killed by the kernel, and the session with it). With the plate gone, all of its million triangles were on the character, and listing every face's neighbours within the margin for each part grew past a billion entries. Now one distance per face is taken instead; the same run peaks at 6.4 GB.

**Checked:** 98 stage tests (new: a figure on a slab is cut, closed and faces down at the sole; a figure without one is left alone), 41 server tests; the bridge stage on the rat's raw mesh, both low-poly methods after it. **Not checked:** texture and bake on a cut model (the bake reads the raw mesh, which still has the plate, so the soles may pick up its colour); characters that should stand on a base, such as a statue (turn the setting off).

## Hullyeah tried for collision shapes and levels of detail (2026-12-20)

[Hullyeah](https://github.com/wrong-nebula/hullyeah) 0.4.0 (Rust, MIT or Apache-2.0, by Sculta's author), built from source and run on the part-by-part game meshes of the beaver and the rat samurai: `decompose(max_hulls=8) | lod(0.5, 0.25)`, about 0.3 s each. It adds `UCX_<mesh>_NN` hulls and `<mesh>_LOD1`, `_LOD2` and leaves the mesh itself alone.

| | Beaver | Rat samurai (T-pose) |
|---|---|---|
| Hulls (at most 32 vertices each) | 8 | 8 (16 asked: 15; 24 asked: 23) |
| Surface inside a hull | 91 % | 99 % |
| Hulls' space that is empty | 25 % | 54 % (51 % with 16 or 24) |
| LOD1, half: triangles; mean, worst 1 % distance | 4,564; 0.0008, 0.0018 | 4,880; 0.0009, 0.0023 |
| LOD2, quarter | 2,282; 0.0012, 0.0032 | 2,440; 0.0016, 0.0051 |
| Open edges in the levels of detail | 0 | 0 |

On the rat, one hull holds both outstretched arms and the chest, and one the hips and both legs; asking for more hulls only splits off claws and tail pieces. For characters, decompose each PartLLM part on its own (or use a capsule per bone, as engines usually do for rigged characters). Its "winding conflicts" (148 on the beaver) match our own count of places where the surface passes through itself. Not built into the export yet.


## Props written as code by a local model: sand3d and Sculta (2026-12-20)

Could a local language model, through Ollama, write sand3d or Sculta programs for game props? Two models that fit the 12 GB card: Qwen2.5-Coder 14B (Q4, 9 GB) and Gemma 4 12B (an abliterated copy already installed). Eight props: barrel, treasure chest, longsword, lantern, chair, stone well, street lamp, pine tree. Each tool's own guidance for language models was the system prompt: sand3d's `docs/api.md` and `docs/guidelines.md` (about 16k tokens), Sculta's `SKILL.md` and `sculta spec` (about 5k tokens). Temperature 0.2, one answer, and if it failed, one fix with the error shown. sand3d ran in a sandbox (bubblewrap, no network, read-only system); Sculta with `--strict --scene`, as its guide says.

| Model, tool | Ran first time | Ran after one fix | Looks like the prop | Time per answer |
|---|---|---|---|---|
| Qwen2.5-Coder, sand3d | 3 of 8 | 4 of 8 | 1 (a chest as a box) | 2.5–5 min (28 % of the model on the CPU at 24k context) |
| Qwen2.5-Coder, Sculta | 2 of 8 | 3 of 8 | 3 (barrel, chest as a box, lamp without its arm) | 30–60 s |
| Gemma 4 12B, sand3d | 0 of 8 | 1 of 8 | 0 (two boxes) | 10–90 s, often running to the 4,096-token limit |
| Gemma 4 12B, Sculta | 1 of 8 | 3 of 8 | 1 (a well as a stone drum) | 10–60 s |

The errors are the language itself, not modelling: sand3d — material presets that don't exist (`wood`, `stone`), arguments that don't exist, a profile revolved across its axis (twice, after being told), the tree built in millimetres (1 cm tall); Sculta — invented syntax (`{ }` blocks, `:`, Python list comprehensions), missing arguments, a scene of parts flung apart. Nothing that ran was close to a usable game prop: no chair had a seat, no lantern had panes, the sword and the tree failed in all four runs.

**Verdict:** a 12–14B local model cannot write either language yet; the props it makes are worse than what TRELLIS.2 makes from a picture in a minute. The pieces work (sandbox, Sculta's checks, rendering, about 1 s to build a program), so try again with a larger local model (a 30B mixture-of-experts coder with part of it in system memory), with Sculta's GBNF grammar forcing valid syntax (needs llama.cpp's server; Ollama takes only JSON schemas), and with more fix rounds. Not built.

## Levels of detail and collision shapes in the export (2026-12-21)

**Built.** Two export settings, also on the page beside Model and Height.

- **Levels of detail** (0–3, default 0): lighter copies, each with half the triangles of the one before. Hullyeah's `lod` was tried first and dropped: its copies have new vertices, every UV at (0, 0) and no skin, so neither the textures nor the skeleton could be used. `stages/export/levels.py` calls meshoptimizer's `simplifyWithAttributes` (MIT; 1.3 built from source by `setup-bridge.sh`, needs a C++ compiler) with normals and UVs weighted 0.5 each. It only removes triangles, so a level's vertices are the model's own and their UVs, normals, tangents and skin weights are copied; texture seams stay. The glass goes unchanged into every level. Where they go: FBX and Unreal in an FBX LOD group (`model_LOD0`, `_LOD1`…), Unity side by side named `_LOD0`, `_LOD1`… (Unity makes the LOD Group itself), GLB with `MSFT_lod` (the copies are outside the scene, so a viewer that does not know the extension shows the model alone). Godot gets none: it makes its own.
- **Collision** (none, hulls, hull; **Most hulls** 8): `stages/export/collision.py` runs Hullyeah 0.4.0 (`decompose`, at most 32 corners a hull) from its checked release binary (`setup-hullyeah.sh`, listed among the models). When the parts stage has run, each triangle of the exported model takes the part whose surface is next to it and every part gets its own hulls (at least one each, so asking for fewer hulls than there are parts gives one a part). Names: `UCX_<mesh>_01…` in FBX and Unreal, `collision_01-convcolonly` nodes in the Godot GLB, and `collision.fbx` beside the model in the Unity package, with a note on making convex Mesh Colliders. A model with a skeleton gets none, and the log says why.
- `fbxlib.write_fbx` now writes more than one mesh: each lighter copy has its own skin on the same skeleton and is in the bind pose; collision meshes have no material.

**Measured.**

| | Triangles | Shape moved (share of size) | Time |
|---|---|---|---|
| Animated beaver, 9,341 → LOD1, LOD2, LOD3 | 4,669, 2,335, 1,167 | 0.6 %, 1.4 %, 3.7 % | well under 1 s |
| Detailed rat, 998,156 → LOD1, LOD2, LOD3 | 499,078, 249,538, 124,768 | | the whole export 40 s |

| Hulls on a detailed model | Hulls | Hull space empty | Inside covered |
|---|---|---|---|
| Beaver, whole, 8 asked | 8 | 23 % | 97 % |
| Beaver, by 10 parts, 8 asked | 10 | 17 % | 96 % |
| Beaver, by 10 parts, 16 asked | 16 | 9 % | 90 % |
| Rat (with its ground plate), whole, 8 asked | 8 | 49 % | 98 % |
| Rat, by 10 parts, 16 asked | 16 | 34 % | 97 % |

Hullyeah took 0.3 s on 10k triangles in the earlier trial; a Godot export of the million-triangle rat with its hulls took 7 s in all. PartLLM split the beaver and the rat into 10 parts each in about 70 s.

**Checked.**

- **Blender:** the beaver's FBX has three skinned meshes. Posed mid-clip, all three line up to within 3 mm. The rat's FBX has its LOD group, three meshes, and 16 `UCX_model_LOD0_` meshes of at most 60 triangles.
- **three.js:** both GLBs show the model alone, and the Godot GLB has its `-convcolonly` nodes.
- **Unity 6000.6.9f1:** it made a LOD Group from the beaver's FBX by itself, with three skinned levels on all 68 bones. The humanoid avatar stayed valid and the three clips came in. The rat's `collision.fbx` gave 16 meshes, each accepted as a convex Mesh Collider. A warning about missing normals went away once the collision meshes got normals.
- **Tests:** 105 stage tests (7 new) and 41 server tests.

**Not checked.**

- Unreal reading the LOD group and the `UCX_` meshes.
- Godot turning the `-convcolonly` nodes into bodies.
- How far away Unity switches between levels; its default heights of 25 %, 12.5 % and 1 % were kept.
- The Unity package of a model without a skeleton opened in Unity; only its `collision.fbx` was.

## Secondary motion in the animate stage (2026-12-21)

**Built.** `stages/animate/springs.py`, run after the clips are fitted and before they are written. Settings **Swing loose parts** (on by default) and **Looseness** (0–1, default 0.5).

- **Which bones.** Those that no clip turns and that hold no bone a clip turns, that carry some skin and have a length: to the child carrying the most skin, or for an end bone, to the middle of its own skin (so the beaver's ears, which are end bones, count). Left out: bones hanging from the end of a moving line (fingers, toes) unless that end is the head; any bone named hand, foot, toe, finger or weapon or under one; and every bone of a body without limbs, whose whole length the clips move.
- **How.** Each bone's far end is a weight pulled towards where the clip puts it (Verlet, 4 steps a frame, a spring of 5 swings a second at looseness 0 down to 1.2 at 1, damping 0.35 of critical). The bone keeps its length. Its end stays above the floor, but is never held higher than the clip itself holds it (the first version held every end 2 % of the size above the floor, which folded the dragon's low tail upward). The turns go into the clip as ordinary rotation tracks, so every export and engine plays them. A loop is run three times and the last kept; a still pose stays exactly still.
- Clothes and hair on people have no bones of their own, so nothing swings on the benchmark's people; that is the next step (TODO section 8).

**Measured** (looseness 0.5; "swung" is the largest distance between a bone's end and its pose in the clip, "seam" the jump where a loop meets its start, both as shares of the model's size).

| Character | Bones that swing | Clip | Swung | Seam | Time |
|---|---|---|---|---|---|
| Beaver | ears (bone_7, bone_8 and their root bone_6), tail bone_55–58 | Idle / Walk / Run | 1.1 % / 3.6 % / 11.6 % | 0 | 0.3–0.5 s |
| Dragon (benchmark) | tail bone_60–68, the wing and membrane chains bone_20–31, 38–39, 41–47, the neck bone_4–6 | Walk / Fly | 15.4 % / 18.8 % | 0.12 % / 0 | 1.3 s / 4.4 s |
| Horse | none: its clips already move its tail and head | | | | |
| Dog | none found | | | | |
| Dancer, wizard, child | none: no loose bones | | | | |
| Snake | none: no limbs | | | | |

A whole animate run on a copy of the beaver job: the swing step took 1.8 s.

**Checked in Blender**, rendered before and after: the beaver's tail trails and swings in Run and stays on the floor, with no torn skin. The dragon's tail trails in Fly, and its wing membrane turns as the body bobs instead of staying rigid. The dragon's skeleton was read oddly by the rigger (its "Head" bone leads into a wing, and its real neck is bone_4–6), so its neck swings too; it lags behind the body rather than staying stiff.

Tests: `stages/tests/test_springs.py` (a block figure with a three-bone tail): the tail is picked and nothing else; a still pose adds no tracks; a swaying loop swings and closes; a dropping body keeps the tail above the floor; hands, feet, toes and limbless bodies are left alone.


## Finding the face on our characters (2026-12-21)

First step towards a face that moves (plan in `docs/model-catalogue.md`, "Face shapes"): does MediaPipe's Face Landmarker (Apache-2.0, 3.7 MB model, on the processor) find the face on a front render of our game models? 17 characters: the 16 of the benchmark and the beaver job. Each was rendered from the front with its texture (Blender, flat light, 1024 px) three ways: the whole model, the skin the Head bone moves, and the front-most quarter of the model (for an animal facing the viewer, its head). Confidence thresholds 0.3. The 478 points were drawn as eye, lip and face outlines and checked by eye.

| Character | Found on | Placed right |
|---|---|---|
| Bouncer, dancer, wizard, man in a suit | head close-up | yes |
| Cartoon girl | all three views, in the same place | yes |
| Goblin | all three views | yes |
| Troll | whole model only (the Head close-up holds only the top of the head) | yes; the mouth between the tusks |
| Beaver (benchmark) | whole model | roughly: eyes under the sunglasses, mouth above the teeth |
| Beaver (own job) | front quarter | **no**: eyes on the nose, mouth on a cheek |
| Dog, horse, dragon, snake | none | |
| Knight (closed helmet), robot, skeleton, samurai (face mask) | none | no face to move |

**So:** people and humanoid faces, realistic or cartoon, are found and placed well (7 of 7 that have a face). Animals are not: none of the four, and one of two beavers wrongly. As OmniFaceRig found, animals need another way to find the eyes, nose and mouth: a segmentation model on the render, or the eyes and mouth found in the texture. A blendshape fit for people can be built on MediaPipe alone.

**Seen on the way:** on the game models of the bouncer, the dancer and the man in the suit, the texture around the eyes is broken: patches smeared or shifted (the man's whole eye band). Found faces still fell in the right place, but a blink would squash those patches. Their detailed models were not checked.

## Broken eyes on the game models: LATO.2 loses small faces (2026-12-21)

**Seen:** on the game models of the benchmark's bouncer, dancer and man in a suit, the texture around the eyes and nose is broken into smeared and shifted patches; the detailed models are clean.

**Traced, step by step (dancer, then the other two):**

- The face is clean after the texture stage and after the detail bake, broken only on the game model: the fault is after the detailed model.
- Not the UV layout: on the bouncer and the dancer no texel is covered twice and texel density on the face is even (p5–p95 0.58–1.66 of the average). The man in a suit also has 42 % of the triangles on the front of his head with almost no texture space, a second problem.
- Not the colour matching: the lowbake stage run again without its outermost-layer rule, and again with every lookup shifted by each vertex's own offset to the detailed surface, gave the same patches in the same places.
- **The mesh itself.** Rendered bare, the game model's face is a set of axis-aligned steps and terraces; LATO.2's raw output (`retopo/lato_raw.glb`) has already lost the eyes, nose and mouth. Its roughly 9,000 triangles are spread over the whole body, and a realistic face is a small part of it: its features (an eye about 0.9 % of the height) are smaller than the gap LATO.2 leaves (99 % of the face within 0.5 %). A cartoon face with large features (the girl, the goblin) survives the same gap.

**Tried on copies of the three jobs** (retopology, unwrap and lowbake run again; the rest kept):

| Character | Way | Faces | Folds | Mean distance (low to detailed, of the size) | Retopology time | Face |
|---|---|---|---|---|---|---|
| Dancer | lato2 (as made) | 9,376 | 109 | 0.00158 | 65 s | broken |
| Dancer | lato2_parts | 6,550 | 2 | 0.00108 | 170 s | **clean**, like the detailed model |
| Dancer | reduce | 7,890 | 1 | 0.00059 | 4 s | clean, but 109 loose pieces, 153 open and 137 non-manifold edges |
| Bouncer | lato2 → lato2_parts | 9,226 → 8,050 | 103 → 0 | 0.00095 → 0.00072 | 62 → 191 s | broken → **clean** (small marks at the nostrils) |
| Man in a suit | lato2 → lato2_parts | 9,072 → 6,692 | 129 → 9 | 0.00263 → 0.00087 | 63 → 205 s | broken → **clean**, glasses with whole frames |

PartLLM's split takes about 65 s of the part-by-part time. Rendered in Blender, flat light, from the front.

**So:** LATO.2 part by part (built 2026-12-20) fixes realistic faces as well as the hands and horns seen before, on all five characters tried so far. Its cost: about two more minutes, PartLLM among the models and about 8 GB of graphics memory. With it as the default, a missing PartLLM should fall back to plain LATO.2 with a warning rather than stop.

**Made the default (2026-12-21).** The retopo setting **Way of making it** is now `auto`: the server takes LATO.2 part by part when LATO.2 and PartLLM are both set up and accepted, otherwise plain LATO.2 (the order of the stage's `[[requires]]`). A job made with plain LATO.2 while PartLLM is missing gets a warning saying why its faces may come out rough. Started by hand, the stage makes the same choice itself.

## Face shapes on a game model: first prototype (2026-12-21)

ICT-FaceKit's Light model is MIT with its 53 expression shapes (read from the repository's LICENSE and README), so it is the template. A prototype in the scratch folder, about 9 s a character on the processor:

1. The skin the Head bone moves is drawn from the front with its texture by a small orthographic renderer in numpy (the stage needs one; Blender is not used), keeping for each pixel the triangle and the place in it.
2. MediaPipe's Face Landmarker finds 478 points; 68 of them, in the common 68-point layout, are taken back through their pixels to places on the mesh.
3. The ICT head is scaled, turned and moved onto the 51 inner points (brows, nose, eyes, mouth; the jaw line is left out, unreliable on stylised faces), then a thin-plate warp lands those points exactly on ours. Mean gap after the first step: 8–9 % of the eye-to-eye width.
4. Each vertex of our head takes the nearest place on the warped template's face area and that place's expression offsets, stretched by the warp's local stretch, and fading out where the template is not near our surface.
5. A blink is scaled so that the middle of the upper lid meets the lower lid: by 2.2 on the cartoon girl's large eyes, 1.36 on the goblin's.

| On the game model of | Blink | Smile | Brows up | Jaw open |
|---|---|---|---|---|
| Cartoon girl | closes most of the way; a sliver of the painted eye stays, the mesh having few vertices across the eye | good | slight | chin drops, lips stretch but stay shut |
| Goblin | closes nearly fully | good | slight | as for the girl |

**Next:** see below.

## More vertices around the eyes, and a blink that closes (2026-12-21)

**Local subdivision.** The face triangles near the eyes and mouth are split 1 to 4. A neighbour with one split edge is cut in two, and one with two or more is split whole, so the surface stays closed with no T-junctions. Edges are matched by position, so a split on one side of a UV seam splits the other side too. Each side gets its own new vertex at the same place, with its own UV. New vertices take the average position, UV and skin weights of their edge's two ends. On both test characters the open and over-shared edge counts stay at 0, and surface area, UV area and weight sums are unchanged. The texture looks the same at rest.

Only triangles with an edge longer than 4 % of the eye-to-eye width are split. That leaves already-fine faces alone: without this rule the goblin grew by 3,000 vertices. Two levels go around the eyes and one around the mouth.

| | Vertices before | After |
|---|---|---|
| Cartoon girl | 5,829 | 6,784 (+16 %) |
| Goblin | 5,693 | 7,760 (+36 %) |

The comparison of 0, 1 and 2 levels: one level closes the goblin's eye where none left a dark hole. On the girl, two levels give a straight lash line where one gives a bent one with white showing.

**More vertices were not enough for painted eyes.** The template has an opening at the eye, with an eyeball behind it. Our eye is painted skin, so everything below the middle of the opening followed the nearly still lower lid, and the girl's iris stayed half visible. MediaPipe also places its lid outline well inside a large cartoon eye: its lower lid runs across the middle of the iris.

**What works.** The opening is MediaPipe's outline joined with the white of the eye around it. The white is near-white, low-colour pixels touching the outline, filled out to their convex hull, and used only when there is enough of it, so realistic eyes keep MediaPipe's outline. The blink is built directly on that opening rather than taken from the template:
- everything inside the opening folds onto a line three quarters of the way down;
- the skin above stretches down to it, fading over 0.6 of the eye's height (with 1.0 the brows sank);
- the skin below rises, fading over half the eye's height;
- the fold fades out past the corners;
- each vertex is put back onto the head's own surface at its new place.

Both characters now close their eyes fully: the girl's to a lash line with a thin trace of white, the goblin's to a thin line. Other expressions still come from the template, and the whole run still takes about 9 s.

**Next:** see below.

## Cut lips and a mouth inside (2026-12-21)

**The cut.** It follows the line midway between MediaPipe's upper and lower inner-lip lines, from mouth corner to mouth corner, on the front picture.
- Each edge crossing the line gets a new vertex there, and the triangles are split along it.
- Each new vertex between the corners gets a second copy, one for the upper lip and one for the lower, so the lips come apart. The corners stay joined.
- As with the subdivision, a cut on one side of a UV seam cuts the other side too.
- At rest the mouth looks exactly as before. On the girl there are 22 vertices along the cut; on the goblin 33 (+46 and +68 vertices).

**The inside.** Behind the cut is a dark pocket: for each place along the cut, a point pushed back into the head by 35 % of the eye-to-eye width, shallower towards the corners, joined to both lips (88 and 128 triangles). Teeth and a tongue can come later.

**Making it open took four fixes:**
1. **Which side of the mouth.** Lips on our side take the motion of the template's lips on the same side. The template's own sides are told apart by how far each point drops when its jaw opens, because its lips curl inward and their place in the front picture misleads.
2. **No fading between the corners.** The template's lips are a little apart at rest while ours touch, so our lip line was "far" from the template and its motion faded out.
3. **A limit on the warp's stretch.** Squeezing the template's lip gap shut brought the warp's stretch near 0 across it, which flattened the motion there. Each direction's stretch is now kept between half and double.
4. **Smoothing.** The motion around the mouth is smoothed over the mesh (6 rounds, never across the cut), and along the cut each lip takes the median of its neighbours. The opening narrows to nothing at the corners, as a real mouth's does.

Before fixes 1, 2 and 4 the lips tore into strands; before the side split was limited to between the corners, the girl had skin flaps at each corner.

| | Jaw open | Talking (jaw 0.4, lips apart) | Smile |
|---|---|---|---|
| Cartoon girl | clean round opening with a dark inside | clean | good (slightly softer after smoothing) |
| Goblin | clean slot; a small notch in the middle of the lower lip | clean | good |

The whole run still takes about 9–10 s a character.

## Other face finders (research, 2026-12-21)

- **[yakhyo/mediapipe-face-mesh-onnx](https://github.com/yakhyo/mediapipe-face-mesh-onnx)** (Apache-2.0, weights from Google): the same 478-point Face Landmarker (4.9 MB) and BlazeFace detector, in ONNX. It can replace the `mediapipe` package with onnxruntime and numpy, with the same results. It doesn't export blendshapes, which we don't need. Check it against MediaPipe on our renders before switching.
- **[Heliosoph/mediapipe-face-onnx](https://huggingface.co/Heliosoph/mediapipe-face-onnx)** (Apache-2.0, via Qualcomm AI Hub): the older 468-point mesh, with no iris points, and a README that contradicts its own metadata. It is weaker than the one above.
- **[MDFLD](https://github.com/zenonLEE/MDFLD):** 68 points plus 60-point eyelid curves, trained partly on Pixar-style and 3D-animation faces, and tested on caricature, anime and 3D-animated faces. It is the best fit for cartoon eyes. Licence: research use only (v3 also under the DINOv3 licence). It needs torch, and its eyelid curves need SAM 3.1 on the graphics card.
- **[yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)** (MIT; ONNX, SegFormer-B0 16 MB to B2 111 MB): masks for eyes, brows, the upper and lower lips and the mouth between them. These would give the lip line and the eye opening directly. Not yet tested on stylised faces; to measure on our renders.
- **Animals:** no maintained open model gives eye and lip outlines on cartoon animals. The likely route is SAM 3 masks prompted with "eye" and "mouth" (SAM licence, gated, about 6.9 GB), then our own outline fitting. SuperAnimal-Quadruped (non-commercial) gives only eye and mouth-corner points on real-looking mammals.

## Other face finders, measured (2026-12-21)

The test set was 15 front renders from the benchmark: 7 people, 4 with no face to find (knight, robot, skeleton, swordsman) and 4 animals. The troll's render showed the top of its head, so it was left out; the bouncer and the man in the suit still have the broken eyes of their old plain LATO.2 models.

| | MediaPipe (package) | MediaPipe 478 in ONNX (yakhyo) | Face parsing SegFormer-B2 (yakhyo) | MDFLD v3 / v2 |
|---|---|---|---|---|
| Licence | Apache-2.0 | Apache-2.0 | MIT (trained on CelebAMask-HQ) | research use only; v3 also DINOv3 licence |
| Needs | `mediapipe` | onnxruntime, numpy, OpenCV; 5.3 MB | onnxruntime; 111 MB (B0: 16 MB) | torch, SAM 3.1 (3.5 GB), graphics card; model 400 / 69 MB |
| Time per picture | 0.25 s, processor | 0.03 s, processor | 0.6 s, processor (B0: 0.15 s) | about 4 s, graphics card |
| People found | 6 of 6 | 6 of 6, same points (mean gap 0.01–0.24 % of the eye distance) | eyes on 5 of 6 (missed one of the wizard's) | 6 of 6 |
| Rejects non-faces | yes | yes, with its presence score (1.0 on faces, 0.06 or less otherwise) | no score; finds nothing on the knight, robot or swordsman | no: invents a face on the knight, swordsman and skeleton |
| Animals | none | none | dog: eyes, nose, lips, open mouth; horse: one eye; dragon: eyes | dog and horse: eyes and mouth placed plausibly; beaver, dragon: none |
| Cartoon girl's eyes | outline well inside the painted eye | whole painted eye | whole painted eye | eyelid curves trace the whole painted eye almost exactly |
| Realistic eyes (goblin, dancer) | clean | clean | close, a little small | SAM's curves turn jagged, following texture and seams |
| Lip line | inner lip lines | inner lip lines | upper and lower lip masks meet on it | 8 inner lip points |

**Decisions:**
- **Use yakhyo's ONNX port instead of the `mediapipe` package.** It gives the same points, about 8 times faster, and needs only onnxruntime.
- **Add face parsing (SegFormer-B2) as the eye and lip helper.** Its eye masks give the true opening of painted eyes without the white-of-the-eye rule, and its lip masks confirm the cut line. It is the only light tool here that sees eyes and mouths on some animals.
- **MDFLD stays optional, not a default.** It has the best eyelids on cartoon eyes but jagged ones on realistic eyes. It also needs torch and SAM 3.1, can't reject a non-face, and is licensed for research use only, which is the user's call.

**Next:** the stage. Shapes go into the GLB as morph targets and into FBX as blend shapes, with a blink and some mouth movement in the idle clip, checked in Blender, three.js and Unity. People only at first.

## The face stage (2026-12-21)

`stages/face`, order 10 (11 since the hair stage came in before Animate): after Animate, before Parts and Export. It is off by default (**Face shapes**). It takes the animated model, or the rigged one when there is no animation. It follows the prototype above, with the finders measured above. Set up with `scripts/setup-face.sh` (and `parsing` for face parsing); everything is kept in `stages/face/vendor`:

- **The template** is the ICT-FaceKit Light model's face area: 7,813 vertices, 15,166 triangles and 53 expressions, packed by `pack_ict.py` into a 2 MB file. The 143 MB of OBJ files it is packed from are fetched at a pinned commit and deleted afterwards.
- **MediaPipe**, from yakhyo's ONNX files (5 MB, checksums pinned), needs onnxruntime only. A presence score under 0.5 skips the step, with the reason in the metrics.
- **Face parsing** (SegFormer-B2, 106 MB) is a model of its own in `models.toml`. It is not in the commercial set because of CelebAMask-HQ's terms. **Finding the eyes: auto** uses it when it is set up, and the white of the eye otherwise.

What the stage writes:

- **faced.glb:** the shapes as glTF morph targets under ARKit's names, with sparse accessors.
  - Each target stores only the vertices it moves, plus their normal changes when the turn is over about a degree.
  - Moves under 0.01 % of the model's height are dropped.
  - A second primitive (glass) gets the same number of empty targets, as glTF requires.
  - The clips get a `weights` channel on the mesh node.
- **faces.png:** a sheet of six faces (rest, blink, jaw open, talk, smile, brows up).

Blinks:

- A blink comes every 2.5 to 5 seconds.
- A looping clip never blinks across its seam.
- A loop shorter than 2.5 s has no blink at all. It would blink every time round: the 1.67 s run would make 36 blinks a minute, against 15–20 for real eyes.

| | Girl | Goblin |
|---|---|---|
| Vertices | 5,829 → 6,893 | 5,693 → 7,943 |
| Lip line from | face parsing | landmarks |
| Time | 10 s | 10 s |
| Model size | 10.5 → 11.3 MB | 10.2 → 11.8 MB |
| Shapes alone | 0.8 MB (dense would be 4.4 MB) | 1.6 MB |

The size took three fixes:

- The first version stored the three pictures twice, the old ones and the ones with the mouth patch, which made 25 MB.
- Sparse targets brought it to 12.2 MB.
- Dropping invisible moves and normal turns brought it to 11.3 MB.

`glblib.accessor` reads sparse accessors now.

**Export** prefers the face stage's model. It takes "animated" or "rigged" from the face stage's metrics.

- `Character` reads the shapes (`morphs`, `morph_normals`) and each clip's shape weights.
- Resizing scales the moves, not the normal changes.
- The lighter copies get their own sparse targets, and their nodes get the same `weights` channels.
- `fbxlib` writes a BlendShape deformer with one BlendShapeChannel and one Shape geometry (indexes, moves, normals) per shape, and a `DeformPercent` curve (0–100) per animated shape per clip, on each mesh that has the shape.
- The Unity `.meta` asks for blend shapes, their normals as in the file, and DeformPercent curves.
- Each engine's note says what the shapes are; Unreal's note says to tick Import Morph Targets.

Checked on the girl (FBX, GLB, the three packages, two lighter copies at 1.7 m):

- **three.js:** 53 targets on the model; Idle's blink reaches 1.0 while it plays; the Godot GLB's `Idle-loop` keeps the track.
- **Blender 5.3, FBX:** 53 shape keys on the model and both lighter copies; Idle carries 7 shape curves (blinks to 1.0, jaw to 0.07); the jaw's largest move is 6.7 cm.
- **Blender 5.3, GLB:** the same shapes; Idle has 159 shape curves (53 on each of the three meshes).
- **Unity 6.6, the package's FBX and `.meta` as shipped:**
  - Blend shapes, their normals and DeformPercent are all on.
  - 53 blend shapes on LOD0–2.
  - jawOpen moves at most 8.2 cm and turns 1,027 normals.
  - Idle has 21 `blendShape.*` curves (7 on each level), the blink at 100.
  - Sampling Idle closes the left eye fully at 1.13 s; baking that frame moves 813 vertices.
- Not checked in Unreal or Godot itself.

**Left:**

- Animals and creature faces MediaPipe does not see. Face parsing finds some animal eyes and mouths, so the blink could be built without the template.
- Teeth and a tongue.
- Lip sync from speech: the shapes are ready for it.

## Hair cards on spring bones (2026-12-21)

Hair is fused into the body and moves only with the head. [HairDeck](https://github.com/hyz317/HairDeck) (Apache-2.0, released 2026-10-30) draws stylised hair cards and chains of spring bones for them. It has two ways in: a picture of the person, or points on a hair surface.

**The trial: picture or model.** On four characters (the girl with pigtails, the dancer, the wizard, the man in a suit):

- **From the picture** the style came out wrong: the girl lost her pigtails, and the cards sat off the head, placed by HairDeck's own guess of it.
- **From the model's own hair** each style was matched: the pigtails and short bangs, the dancer's long straight hair, the wizard's white hair under his hat brim, the man's short hair. The cards land in place, because they come back through the same change of frame the points went in by.

So the stage takes the point-cloud route. It also leaves out SAM 3 and DINOv3, which the picture route needs.

**Finding the hair on the model** (`stages/hair/hairfind.py`):

- MediaPipe (from the face stage) finds the face on a front picture. The chin, the top of the head above it and the tip of the nose give the head's size and its place in HairDeck's frame; the face width is (top − chin)/1.254 in HairDeck's units.
- Face parsing (SegFormer-B2, from the face stage) labels 8 close pictures round the head and 4 long ones for hair that hangs below the chin. Each triangle takes a vote weighted by how squarely it faces the camera.
- The rules that took the work:
  - The parser calls slicked hair a hat. A hat vote counts as hair only in the hair's own colour, which keeps the wizard's hat out.
  - The hair's colour is taken only where the vote is strong (70 %) and above the chin, which keeps the wizard's robe out.
  - Growing the hair by its colour stops where other parts got 30 % of the votes, which keeps the man's face out.
  - Skin-coloured hair is dropped, and hair must connect to the head (the dancer's dress).
  - Two rounds of neighbours' majority fill gaps such as the back of the girl's head, where the parser, seeing no face, sees no hair.

**Cards and chains** (`stages/hair/cards.py`):

- 10,000 points with normals on the hair, encoded by Dora-VAE 1.1 (fp32, kept in half), condition HairDeck's point-cloud model: 8 takes in about 2 s, 1.2 GB of graphics memory.
- Each card is cut where it leaves the hair: two rows in a row whose nearest surface is not hair end it, and so does a row with any corner of its mesh in front of the face below the eyes. Testing only the middle line let the dancer keep a lock over one eye; the corners fixed it.
- The take closest to the hair both ways is kept, its longest-and-widest cards first, at most 80 and 10 rows each.
- HairDeck's chain model draws chains for those cards: 2 to 8 joints each.

**Bones and binding** (`stages/hair/run.py`):

- Each chain becomes a line of bones under the head bone, named `hair_CC_JJ`, keeping the head's turn. The last at the tip holds no skin. Each chain's stiffness is kept in its first bone's extras (`spring_stiffness`).
- A card follows the chain nearest its lower part (within 0.4 face widths), else the head. As HairDeck binds them, a point on a segment follows that bone, blended across joints, and the binding grows from nothing at the root over 0.05 face widths.
- The model's own hair is drawn in by 0.03 face widths along its normals, so the cards lie over it without the two showing through each other, and bound to the nearest chain within 1.5 face widths. Both grow over three rings of vertices in from where the hair ends, so the scalp's edge does not tear. At 0.4 face widths, as for the cards, only 273 of the dancer's hair vertices followed and the rest stayed behind when the bones turned; at 1.5, 949.
- The cards are part of the one mesh, as the rig requires. Their colours, sampled from the hair under them, are painted into a free square of the colour picture (`meshlib.free_patch`, moved there from the face stage). Their normals point 70 % away from the middle of the skull, so they shade as one mass; their own normals made them dark and faceted.
- Animate takes the hair stage's model when there is one, and the face and export stages take Animate's. Nothing in springs.py had to change.

| | Girl | Dancer | Wizard | Man in a suit |
|---|---|---|---|---|
| Hair triangles found | 2,074 | 1,564 | 487 | 473 |
| Cards (cut / dropped) | 26 (10 / 0) | 27 (22 / 0) | 46 (27 / 15) | 34 (27 / 3) |
| Card vertices / triangles | 1,036 / 2,382 | 1,080 / 2,484 | 1,696 / 3,872 | 1,296 / 2,968 |
| Chains × joints | 8 × 2 | 3 × 5 | 4 × 2 | 2 × 3 |
| Own-hair vertices bound | 1,400 | 949 | 480 | 396 |
| Time: finding / drawing / binding | 18.5 / 7.9 / 6.3 s | 16.2 / 7.9 / 5.8 s | 16.3 / 8.7 / 6.2 s | 15.9 / 8.4 / 5.2 s |

**Checked:**

- In Blender at rest and with the hair bones turned: no patches where the cards and the own hair show through each other, and both follow the bones.
- **A bug in Animate on the way.** With the girl's two library clips (Walk_Relaxed and Jog) nothing swung: every bone had a track, the ends of the skeleton too. A bone whose turn is exactly its parent's still came out 1.75e-5 off its rest inside it, because a blended turn is not quite a rotation, and a bone with a track is never swung. A bone whose turn equals its parent's now gets no track. After that, the 8 hair bones swung: 0.2 % of the model's size walking, 3.8 % jogging, no jump at the loop's seam.
- The face stage on the animated, haired girl: 53 shapes, as before.
- Export of the same girl to GLB, FBX and the Unity package, read back in Blender 5.3: 16 hair bones, 8 swinging tracks in each clip, 1,158 vertices on hair bones and the 54 shape keys (53 and the base). Not opened in Unity, Godot or Unreal.

**Left:**

- The girl's pigtail cards come out darker than her hair from the front.
- The wizard's chains are short ones by his moustache, so his hair hardly swings.
- Each chain's stiffness could go out as VRM spring bones.
- Loose clothes (the dancer's dress, the wizard's robe) still have no bones of their own.
- HairDeck's files are in our model mirror since 2026-12-26.


## Loose cloth on spring bones (2026-12-21)

A person's skirt, dress, robe or coat tails is skinned to the legs, so it moves only as the legs move: a long dress stretches between the ankles and never sways. Hair got bones of its own the same day; this does the same for cloth below the hips, in a new optional stage between Rig and Hair (`stages/clothes`). It runs in about 3 seconds with no models and no graphics card.

**Finding the cloth** (`stages/clothes/clothfind.py`). The legs from the hips' joints to the ankles' are cut into 40 horizontal slices. In each slice the mesh falls into rings (its connected pieces there, vertices welded across UV seams), and each ring is one of:

- **a skirt**: at least two of its crossing points lie on the middle line between the legs (within 0.15 of the hips' width), facing outwards. A crotch crosses the middle line too, but faces down; testing for any crossing at all marked the crotch band on every character as a skirt.
- **a flap**: it covers less than half of 12 directions round either leg (coat tails, a loincloth).
- **a leg**: anything else.

A run of skirt slices from the top is the pelvis, not cloth, when, in its last three slices, the body goes in from its outline at the front or back of the middle line by more than 0.12 of the hips' width (trousers, a body suit, the samurai's armour skirt), or when the legs hold less than half of it (the beaver's round body). Comparing the slices' areas above and below the run, tried first, also dropped the troll's loincloth. Then vertices between slices take their neighbours' kind, the hem below the ankles is grown from the cloth above where it is further from the shins and feet than their own skin, and pieces of fewer than 40 vertices, shorter than 15 % of the leg, or starting more than 30 % of the leg below the hips are dropped (specks on knees and feet).

| | Cloth found | Rings: skirt / flap / leg |
|---|---|---|
| Dancer (dress to the floor) | 1,476 vertices, to the ankles all round | 39 / 0 / 2 |
| Wizard (robe to the floor) | 1,865, to the ankles all round | 44 / 19 / 36 |
| Pirate (open coat) | 755 | 30 / 19 / 74 |
| Troll (loincloth) | 1,077 | 52 / 34 / 66 |
| Girl (raincoat) | 239 | 16 / 0 / 82 |
| Samurai, man in a suit, knight, beaver, bouncer | none: pelvis runs of 13, 9, 6, 14 and 6 slices | |

**Bones and binding** (`stages/clothes/run.py`, with the binding code shared with the hair stage in `stages/skinlib.py`):

- One chain hangs from the hips in each of 8 directions where at least 15 cloth vertices span 15 % of the leg, at 0.9 of the cloth's distance from the middle between the legs, with one bone per 20 % of the leg (2 to 5). They are named `cloth_CC_JJ`. With 12 directions, the jog tore the cloth between neighbouring chains.
- Each cloth vertex is bound to the two chains either side of it, blended by angle, the binding growing from the hips over 10 % of the leg; the rest of its weight stays with the bones that held it.
- Where cloth meets the legs below the knees, the cloth's triangles get their own copies of the shared vertices (40 on the dancer, 48 on the wizard), so the hem comes away from the ankles instead of stretching a sheet to them. Below the knees, whatever both legs hold more than 15 % of is the cloth's underside and goes with the cloth.
- **Cloth to the ankles all round** (a run of skirt slices to the bottom): everything under it above the feet goes with it. The wizard's boot shafts are fused to his robe; with them left on the legs, the cut opened holes and the shafts floated.

**What the springs are told**, in the nodes' glTF extras, read by `stages/animate/springs.py`:

- `colliders` on each chain's first bone: the thighs, shins and feet as capsules, no wider than 0.9 times the cloth's nearest approach (its 10th percentile), than 1.1 times the leg's own skin where it holds at least 20 vertices of its own, or than half the hips' width. Under a long dress the legs hold almost no skin of their own, so the last bound is what stops a foot's capsule from taking the size of the whole hem. Leaving such legs without capsules instead dropped the thighs and shins of the dancer and the wizard and, unevenly, of the pirate and the troll. The swung ends are pushed out of the capsules after every other rule.
- `max_angle` on each chain's first bone: 45° from where the bone would be carried, 15° for cloth to the ankles all round. Without it, the dancer's dress tented forward in the jog.
- `carried` on each bone: where the old weights would carry its end, as the old weights of the 12 cloth vertices nearest it (80 % of them, the rest the hips; all of them for cloth to the ankles). The swing starts from there, so the cloth follows the legs as before and the springs add the sway. Following the outermost leg instead crumpled the dress.

**Three bugs found on the way, fixed:**

- In the trial version of the springs, the walk up a chain to its first bone stopped one bone early, so bones below the second never got the capsules or the angle limit.
- The swung turn was measured from the carried goal but applied to the pose the hips would give, so once the cloth settled it hung where the hips held it, not where the legs carried it: the dress stayed a straight column and the dancer's back shoe showed behind it at full stride, and the capsules did not hold. A test where a thigh lifts and its cloth must follow failed before the fix.
- Animate measured the floor before the loose parts swung, so the dancer's jog got a warning that she sank 7 % into the floor (her hem bones hanging straight from the hips). The floor and the Clips picture now come from the clip as written.

**Measured**, with the library's Walk_Relaxed and Jog (the swing is how far the ends of the cloth bones moved from where they would be carried, as a share of the model's size; no loop has a seam over 0.06 %):

| | Chains × joints | Swing: walk / jog | Below the floor |
|---|---|---|---|
| Dancer | 8 × 6 | 3.6 % / 4.6 % | none |
| Wizard | 8 × 6 | 2.9 % / 3.2 % | none |
| Pirate | 7 × 4 | 7.9 % / 10.1 % | none |
| Troll | 8 × 3–4 | 7.1 % / 9.1 % | 0.06 % (a toe, as before) |
| Girl | 8 × 3 | 6.4 % / 8.0 % | 0.08 % (a toe, as before) |

**Checked:**

- Rendered in Blender from the side and the front through both clips: the dress and the robe follow the legs and sway, with no feet showing through or floating behind; the coat tails, the loincloth and the raincoat swing.
- The dancer exported as GLB and FBX and read back in Blender 5.3: 48 cloth bones, 1,421 vertices on them, and 40 swinging tracks in each clip (the 8 tips hold no skin).
- 11 new tests: skirts, trousers, a round body and a dress to the floor told apart on block figures; chains, names, binding and extras; the hem cut; and in the springs the angle limit down the whole chain, the capsules and the carried goal. 132 stage tests and 41 server tests pass.

**Left:**

- In the jog, the long dress spreads between the legs like a sail, as the old weights stretched it, with an occasional fold at the hem.
- The wizard's sleeves and beard hang from the arms and the chin, which no chain reaches yet.
- VRM spring bones for engines that swing cloth themselves.

## NeDO tried on the dancer's dress (2026-12-21)

[NeDO](https://github.com/zhojyu/nedo) is a learned cloth solver (catalogue, Cloth). It was run outside the repository on the dancer's floor-length dress, with the same two library clips as the springs, to see whether it could replace or improve them. Setup: Python 3.14, torch 2.14.1+cu126 and Warp 1.18.0 in a venv of its own, and the 2026-12-08 checkpoint that ships in the repository. NeDO's cloth-on-sphere example ran cleanly there, with edges within 1.06 times their rest length.

**The scene.** The garment is the dress clothfind finds (1,057 vertices, welded across UV seams), scaled to 1.7 m. The body is the rest of the model, skinned for each frame with the old weights, plus closed tubes round the thighs and shins: under the dress the legs were never modelled whole. The tubes use the stage's capsule sizes, kept inside the dress at rest. A still floor is added too. The dress's top edge is held to the body where the mesh joins it, through NeDO's attachments. The body stands still for 0.33 s, moves into the clip's first pose over 0.67 s, then plays three loops.

**What it took to run:**

- **Starting from the clip's first pose** with the old weights failed: the dress is already stretched up to 12 times between the legs there. Starting at rest fixed it.
- **The dress as made:** its edges run from 2.7 mm to 76 mm (median 51 mm), 5 % of its triangles have an angle under 10°, and 7 triangles face the wrong way. The edges stretched tenfold in the first 0.1 s, with the body standing still. After turning the 7 triangles and remeshing evenly at 2 cm (gpytoolbox, MIT: 3,384 vertices), the edges stayed within 1.1 to 1.4 times their rest length in the walk and mostly within 2.4 times in the jog. The model's own vertices are carried on the new mesh by where each sat on it at rest (off by at most 16 mm).
- **The open body mesh as a collider** blew up at once, 210 mm deep, whether the dress was remeshed or not. NeDO expects a closed body like SMPL's. With only the closed leg tubes and the floor, it ran. The arms can therefore pass through the dress.
- Without the floor, the hem sank up to 58 mm below it in a tenth of the walk's frames. With it, none sank more than 5 mm.

**Results.** Each clip took about 7 s with three loops on an RTX 4070, faster than real time.

- **The walk:** the dress hangs from the waist, takes the shape of each stepping leg and falls in natural folds. The springs' version bunches at the back in some frames.
- **The jog:** the dress stays slimmer and hangs from the waist instead of ballooning. It still stretches thin between the legs at full stride.

**Back onto the bones.** For each frame, each of the Clothes stage's 48 cloth bones was given the rigid turn and place that bring the skinned dress closest to NeDO's: four sweeps of weighted Procrustes, as in Dem Bones, with the stage's weights unchanged. Fitted vertices land 21 mm from NeDO's on average in the walk (95 %: 51 mm), and 26 mm in the jog (95 %: 69 mm). The springs' version differs from NeDO's by 114 and 149 mm. In pictures, the fitted dress is hard to tell from NeDO's, with the folds slightly smoothed. So NeDO's motion can go out as ordinary bone tracks in every export, with translation tracks on the cloth bones.

**Not solved:**

- **Loops do not close.** In the third loop the dress's end is still 27 to 29 mm on average from its start (95 %: 69 mm), against a near-zero seam for the springs. A looping clip would need its seam blended over a fraction of a second.
- **The open body.** NeDO needs a closed collider; ours is open where the dress joins it. Closed tubes for the arms and torso would also keep the hands out of the dress.
- **Licences.** The checkpoint has no terms beyond the repository's Apache-2.0. A third-party copy calls it research-only, which is unconfirmed upstream. It was trained on HOOD, ContourCraft and VTO-Dataset garments with SMPL bodies.
- Tried on one character only, the floor-length dress, which the springs handle least well.

## NeDO as the Clothes stage's Motion (2026-12-21)

The trial above became a setting. With **Motion** set to NeDO, the Clothes stage also writes `drape.npz`: which vertices are the garment's own surface (clothfind's cloth, without the shins a floor-length dress takes or the copies cut from the hem), the knees' height, and the weights as they were before the cloth bones. After the springs, Animate hands the model and the posed clips to `stages/clothes/drape.py`, which runs in NeDO's own environment (`scripts/setup-nedo.sh`: Python 3.12, torch 2.14.1+cu130, Warp 1.18.0, PyMeshLab 2025.7, NeDO at commit 7fdfb8c with its checksummed 2026-12-08 checkpoint). The cloth bones get its motion back as turn and place tracks. A clip that fails (edges stretched over 3 times at the 99th percentile, or an error) keeps the springs' swing, and the job gets a warning. So do all clips when NeDO is not set up or the card is busy. The scene is the trial's: the garment scaled to 1.7 m and held to the body where its mesh joins the rest above the knees, closed tubes for the thighs and shins, a floor, 10 still frames, 20 into the first pose, then three rounds of a loop (once for a clip that does not loop), 10 solver steps a frame.

**What the stage needed beyond the trial:**

- **The rest of the cloth holds on.** At first only the garment's vertices were fitted, and on the dancer's jog the shoes floated out ahead of the hem: the shins and the cut copies are on the cloth bones too, with nothing to hold them. Now every vertex on the cloth bones is fitted, the garment's to NeDO's cloth and the rest to where the old weights put them. Their fit error is not counted in the figures below.
- **The remesh.** gpytoolbox's remesher (in the trial) keeps boundary vertices where they are. On the wizard's robe, whose hem is a thick shell with a flat, holed underside and whose boundary had edges up to 282 mm long, it left 135 slivers and edges down to 0.45 mm. NeDO blew up within the first still frames, with or without the leg tubes and with or without the robe's loose flap. Remeshed with PyMeshLab's isotropic remeshing instead (2 cm edges, kept within 5 mm of the surface), and with edges under 7 mm collapsed afterwards wherever that turns no triangle over and keeps the surface whole, the robe has 16 slivers and one edge under 5 mm, and NeDO held on it. The remesh is also closer to the model: its vertices sit at most 6 to 8 mm from it, against 16 to 44 mm before. PyMeshLab is GPL-3.0, as Anazurie is.
- **Pieces held by nothing** (the wizard's 16-vertex scrap) are left out of the simulation; they follow the old weights.

**Results** with the two library clips, on an RTX 4070. Stretch is the 99th percentile of the edges' length over their rest length. The fit is how far the fitted cloth lands from NeDO's, on average and at the 95th percentile. Drift is how far the last round ends from where it began, on average and at most; it is spread over the round.

| Character | Clip | Stretch | Fit (mm) | Drift (mm) | Seconds |
|---|---|---|---|---|---|
| dancer | Walk_Relaxed | 1.36 | 21.8 / 51.4 | 35 / 146 | 13.7 |
| dancer | Jog | 2.59 | 28.6 / 76.8 | 35 / 171 | 6.8 |
| wizard | Walk_Relaxed | 1.30 | 27.8 / 63.7 | 21 / 137 | 11.5 |
| wizard | Jog | 2.25 | 42.1 / 101.7 | 36 / 222 | 7.8 |
| pirate | Walk_Relaxed | 1.70 | 14.0 / 31.1 | 49 / 224 | 10.7 |
| pirate | Jog | 2.61 | 21.9 / 47.0 | 187 / 532 | 5.4 |

Animate took 44 to 54 s, against about 31 to 33 s with the springs alone. NeDO itself took 18 to 22 s for the two clips, the start of its environment included. The cloth sank no more than 9 mm into the leg tubes. Nothing went below the floor beyond Animate's warning limit (the dancer's jog: 1.4 %). NeDO is not quite deterministic: the dancer's walk gave a stretch of 1.36 in one run and 1.41 in the next.

**Seen in pictures** (Blender, six moments of each clip, side and front): the wizard's robe hangs and swings round the legs without passing through them. The dancer's shoes now stay at the hem. On the pirate, thin pieces of the bony shins and feet come away from the legs in both clips, with the springs as much as with NeDO, so this is the rig's doing (TODO).

**The exports.** The dancer's GLB and FBX, read back in Blender, have rotation and location tracks on all 48 cloth bones in both clips. Each cloth bone is fitted on its own, so it moves apart from its parent: 0.3 m in the middle, at most 0.5 m, on a model 1.65 m tall. The skin is right, since only the bones' places in the world count for it; the chain just does not stay joined.

**Tests:** `stages/tests/test_nedo.py` (11) covers what the stage hands over, welding and the joins, the short-edge collapse, unheld pieces, the attachment frame, the nearest place on a mesh, the timeline, closing a loop, the fit finding known motions, Kabsch, and the tracks putting the bones back where the fit put them. NeDO itself is not run in the tests.

**Not solved:** the loops' drift (the pirate's jog is the worst, 19 cm on average); the arms, which are not colliders; the cloth bones' chains coming apart. Only these three characters and two clips were tried. A rerun of Animate on the same job was checked, after the fix for a name the clean-up of the old clip folders reused.

### Closing NeDO's loops (2026-12-21)

The drift above came from keeping the last of three times round and spreading the gap between its end and its start over the whole loop: on the pirate's jog the cloth slid 19 cm on average, steadily, all the way round. Six times round, measured on the same three characters (mean gap in mm between a frame and the frame one clip's length later):

| | Each time round, no damping | Best start in rounds 2 to 6 |
|---|---|---|
| dancer walk | 82, 69, 43, 32, 22, 23 | 16 |
| dancer jog | 130, 48, 76, 70, 101, 46 | 32 |
| wizard walk | 67, 58, 51, 30, 39, 25 | 18 |
| wizard jog | 106, 85, 46, 40, 30, 43 | 29 |
| pirate walk | 49, 66, 30, 65, 61, 20 | 16 |
| pirate jog | 149, 101, 229, 145, 133, 188 | 61 |

The walks settle slowly; the jogs do not. NeDO's only damping (`damping_rate`, which slows the cloth's own speed like air) did not settle them at 2 or 5 per second. At 5 per second the wizard's jog tore, and at 2 the dancer's did. So the loop is now chosen and blended instead. The cloth goes round four times. The start kept is the frame after the first time round whose cloth is nearest the same frame one clip's length later; the seam can therefore fall anywhere in the clip. Then the 10 frames before the seam (at most a third of the loop) are blended, with a smooth step, towards the frames one clip's length earlier, which run on into the start as simulated. Starting from rounds 2 to 4 gives seams within 2 to 7 mm of starting from rounds 2 to 6, for a third less simulation. Matching speed as well as place picked the same starts.

**Measured** in the stage, with Clothes, Animate and the renders run again. The seam is the mean and largest gap before blending.

| | Seam (mm) | Before: drift spread over the loop (mm) |
|---|---|---|
| dancer walk / jog | 26 / 32 (largest 121 / 120) | 35 / 35 |
| wizard walk / jog | 21 / 54 (85 / 322) | 21 / 36 |
| pirate walk / jog | 14 / 95 (75 / 247) | 49 / 187 |

Smoothness, as the mean change of each vertex's speed from frame to frame (mm): the new loops never exceed what the simulation itself does somewhere in its later rounds (dancer walk 20 against 22, jog 83 against 83; wizard 18 and 63 against 19 and 72; pirate 8 and 44 against 8 and 52). The old loops jumped at the wrap on the walks: the pirate's walk reached 13.6 there, against at most 8.1 in the simulation. In Blender, the pirate's jog across its blend and seam (clip frames 17 to 28) swings without a jump. The fit is unchanged (12 to 41 mm on average). NeDO now takes 19 to 26 s for the two clips, against 18 to 22.

**Seen:** in the dancer's jog the hem is thrown up to 40 cm off the floor, as before. In the frames kept this time, one of them shows a lump of red round a shoe: very likely the stubs of leg under the dress, which are textured as the dress. The frame is plain simulation, not part of the blend, and fits as well as the rest (21 mm). Which time round is kept decides where such frames fall (TODO).

### The dancer's hem (2026-12-21)

The red lump at the dancer's shoes in her NeDO jog was taken for stubs of leg under the dress. It was not: she has no legs below the knees, only the shoes (411 vertices on the toe bones). The cloth bones held 85 vertices NeDO did not simulate: the 40 copies cut from the hem, and 45 of the dress's rim between 2.5 and 6.8 % of her height. They stayed on the legs' weights at the shoes while the simulated hem flew up, and showed as a lump.

**Riding.** The Clothes step now hands Animate what both thighs held below the knees, other than the cloth found (the rim), with the cut copies, as `riding` (dancer 51 vertices, wizard 48, pirate none). Each is placed at rest at the nearest point of the remeshed garment, with its offset in that triangle's frame, and is carried by the simulated cloth; the fit then aims it there, in the share the cloth bones hold it, instead of at the legs. Making everything not simulated ride instead floated the wizard's boots, which the cloth bones hold a little.

**With nothing under the dress.** Two attempts to keep her jogging hem down both failed: ties of 35 hem vertices to the shoes, 5 cm slack, tore the jog (stretch 11), and tubes round the shoes changed nothing to see. So where no legs are modelled under the cloth (the legs' own bones hold nothing below the knees that reaches above half their height, besides the cloth), the shoes are measured against the fitted dress, and a clip in which they come more than 15 cm out keeps the springs, with a warning. Measured against NeDO's own cloth, the jog passed (115 mm); against the fitted cloth it is 282 mm. Her walk is 111 mm and keeps NeDO.

**A clip on springs after one on NeDO.** With the jog back on springs, it was torn to shards in Blender. NeDO's clips key the cloth bones' places as well as their turns; the springs' clips keyed no places, and 8 cloth bones no turns, and Blender leaves such bones where the last clip put them. Before, both clips always went through NeDO, so it never showed. Now every clip keys every bone any clip keys, at the bone's rest where it has no motion (`keyed_alike` in `stages/animate/run.py`); the dancer's two clips have 119 channels each.

**Measured** in the stage, with Clothes, Animate and the renders run again:

| | Fit (mm) | Riding fit (mm) | Shoes out (mm) | Seam (mm) |
|---|---|---|---|---|
| dancer walk | 19 | 92 | 111 | 30 |
| dancer jog | springs: shoes 282 mm out | | | |
| wizard walk / jog | 27 / 37 | 77 / 98 | (legs under) | 27 / 56 |
| pirate walk / jog | 13 / 20 | (none) | (legs under) | 24 / 81 |

**Seen** in Blender: the dancer's walk is whole, with no lump at the shoes, and her jog swings on springs as it does with springs alone; the wizard and the pirate are as before (the pirate's shins still come apart, TODO).

### The arms as colliders (2026-12-21)

Only the legs and the floor were colliders. In the walk and the jog that did not matter: measured on the exported clips, the cloth never comes within 4 cm of the arms. So the arms were measured in four library clips where the hands come down to the cloth (Dance Reach Hip, Pick Up, Kneel, Sitting_Idle). The measure: in each frame of the exported clip, how deep the skinned cloth comes into capsules round the upper arm, forearm and hand (as wide as the middle of the arm's own skin's distances from its bone), counting only cloth beside a bone, not past its ends. Largest depth in mm, and the frames deeper than 1 cm:

| | Springs before / after | NeDO before / after |
|---|---|---|
| dancer, Dance Reach Hip | 28 (12) / 28 (13) | 28 (2) / 27 (2) |
| dancer, Pick Up | 44 (23) / 44 (23) | 52 (22) / 25 (7) |
| dancer, Kneel | 10 (0) / 10 (0) | 0 / 0 |
| dancer, Sitting_Idle | 24 (all 62) / 24 (all 62) | 0 / 0 |
| wizard, Dance Reach Hip | 18 (6) / 23 (4) | 0 / 0 |
| wizard, Pick Up | 73 (21) / 69 (20) | 63 (18) / 63 (17) |
| wizard, Kneel | 43 (45) / 43 (45) | 0 / 0 |
| wizard, Sitting_Idle | 43 (all 62) / 43 (all 62) | 0 / 0 |

**What was built.** The Clothes step writes capsules for the upper arms, forearms and hands, to the middle (or index) finger's tip, beside the legs' (`arm_capsules`). NeDO gets closed tubes round them like the legs' (`body_tubes`).

**What was tried on the way.**
- *Hands to the finger's first joint:* NeDO's cloth sat against the tube's flat end and the fingers went through it; in the dancer's Pick Up the cloth was 27 mm into the arms in 23 frames. To the fingertips, 25 mm in 7.
- *Pinching:* the wizard's Pick Up tore (stretch 6.7) where he squats with his hand between his knees and his forearm on his shin: the tubes came within 6 mm of each other on the dancer and overlapped by 19 mm on the wizard, and cloth caught between has nowhere to go. In each frame each ring of an arm's tube now narrows (to a tenth of its width at most) to stay 2 cm clear of the legs' tubes and the floor (`narrowed`). Without it the wizard's Pick Up stretched 2.72, just under the 3.0 at which a clip counts as torn, and fitted to 29.6 mm; with it, 1.95 and 24.4. A clip that tears all the same is simulated once more without the arms (their tubes moved far below the floor), so it is never worse than before; none of the runs needed it.
- *Wider capsules for the springs:* the springs keep the chains' joints out of the capsules, and the cloth hangs a little outside the joints. 3 cm wider arm capsules changed nothing worth having (dancer's Pick Up 44 to 51 mm, wizard's Kneel 43 to 34): a long dress's bones swing at most 15° from where the legs carry them and cannot get out of the hands' way. The springs keep the true-width capsules, which change nothing measurable (TODO).

**What is left with NeDO.** In NeDO's own cloth, nothing comes into the dancer's arm tubes beside them, apart from 7 mm at a fingertip in Pick Up; the 25 mm in the export is the fit of the cloth bones, which cannot follow a dent the hand makes. On the wizard the robe goes 5 cm through his forearm's tube in Pick Up: the tube is as wide as his sleeve (44 mm against the dancer's 31), and squatting it presses on his knee (TODO).

**Measured** on the walk and the jog, NeDO, with Clothes, Animate and the renders run again: fits within run-to-run differences of before (dancer walk 20 mm; wizard 26 / 40; pirate 12 / 22), no cloth in the arms, the same seconds a clip (7 to 13). The dancer's jog keeps the springs as before (shoes 34 cm out). **Seen** in Blender: all three as before.

### The cloth kept off the arms, after the springs (2026-12-21)

With springs the hands still went into a long dress (see above): its bones swing at most 15° from where the legs carry them, and the cloth hangs 45 to 93 mm outside them, so a hand reaching down comes in between the bones and the cloth. The cloth deepest in the arms is held by three or more bones at once, where the chains blend (no bone holds it by more than 0.3 to 0.4), so no single bone can be kept out of the hands in its place.

**What was built.** A pass in Animate after the swing, and after NeDO (`stages/animate/clearance.py`). In each frame where skinned cloth is inside an arm's capsule, or within 3 mm of it (0.3 % of the height), that cloth is pushed straight out from the bone to 3 mm outside the capsule. The cloth bones holding it are then fitted to that, one bone at a time, as NeDO's cloth is fitted back (`fit_bones` in `drape.py`, which now takes a weight for each vertex). In the fit, the rest of the cloth is held where the clip had it, and a pushed vertex counts up to 300 times as much, the more the deeper it was. There are up to 8 rounds of pushing and fitting a frame. The corrections are then smoothed over about a sixth of a second (σ 2 frames, round the seam on a loop), and any frame still in the arms is fitted once more, starting from its smoothed correction. The bones get turns and places, like NeDO's, and every clip keys them all (`keyed_alike`).

**Measured** on the exported clips, with Clothes and Animate run again, all six clips each. The table gives the deepest cloth in the arms in mm at a height of 1.7 m, with the frames deeper than 1 cm in brackets. The measure is the one from the arms section above, which counts only cloth beside a bone. The pirate's before is the pass's own measure.

| | Dance Reach Hip | Pick Up | Kneel | Sitting_Idle | Walk / Jog |
|---|---|---|---|---|---|
| dancer, springs | 28 (13) → 2 | 44 (23) → 2 | 10 → 0 | 24 (all 62) → 0 | 0 / 0 |
| wizard, springs | 23 (4) → 0 | 69 (20) → 3 | 43 (45) → 8 | 43 (all 62) → 6 | 7 → 0 / 0 |
| pirate, springs | 32 → 1 | 20 → 0 | 34 → 1 | 0 | 0 / 0 |
| dancer, NeDO | 28 → 5 | 20 → 0 | 0 | 0 | 0 / springs |
| wizard, NeDO | 0 | 61 → 0 | 0 | 0 | 0 / 0 |

How much the cloth's motion changed, springs. "Jerk" is the largest second difference of any cloth vertex from frame to frame, in mm, before → after, given as its maximum and 90th percentile. "Rest moved" is the 90th percentile of every cloth vertex's distance from where it was, in its worst frame.

| | Jerk max | Jerk p90 | Rest moved (mm) |
|---|---|---|---|
| dancer: Reach Hip / Pick Up / Kneel / Sitting | 67→96 / 209→209 / 45→45 / 0→0 | 24→42 / 66→80 / 17→17 / 0→0 | 7 / 28 / 1 / 13 |
| wizard: Reach Hip / Pick Up / Kneel / Sitting | 101→101 / 160→160 / 154→177 / 0→5 | 23→23 / 66→78 / 24→63 / 0→1 | 2 / 25 / 17 / 31 |
| walks and jogs, all | unchanged | unchanged | 0 to 1 |

The pass takes 0.4 to 12 seconds a clip where the arms reach the cloth: the most for a sitting clip, whose every frame is corrected. A clip where they never come near costs nothing.

**What was tried on the way.** The measures are the dancer's and the wizard's, before → after:
- *Single cloth bones kept out inside the springs*, sampled where the cloth hangs: no change, as the deepest cloth is blended.
- *A linear least-squares correction of all the cloth bones at once* was unstable: jerk up to 1,460.
- *Fitting without holding the rest of the cloth in place* let it drift: the cloth away from the hands moved 118 mm (99th percentile). It is now held where it was.
- *Starting each frame from the last frame's correction*, to keep a still pose still, carried corrections into frames where the hand had moved on. On the dancer's Reach Hip, a frame went from 14 to 28 mm; on Pick Up, jerk rose from 209 to 907. Each frame now starts from no correction, and smoothing does the rest.
- *Pushing along the cloth's own way out from its bones*, outward or inward, instead of straight out from the arm bone, was worse everywhere: the wizard's Pick Up had jerk 160 → 1,171, and outward only left 74 mm in.
- *Smoothing alone* thinned the corrections where the hand went deepest (wizard's Pick Up 42 mm, Kneel 31). Hence the second fit after smoothing. More rounds of smoothing and fitting, or a light smoothing after the second fit, traded the depth back for jerk (dancer's Pick Up: 724 to 1,274). Widening each correction over nearby frames before smoothing was no better.
- *How much a pushed vertex counts:*
  - 1000 times turned cloth bones by up to 166° and flung the rest of the cloth: it moved up to 73 mm, and jerk reached 724.
  - 100 times left the wizard 12 to 15 mm in while sitting and kneeling, in every frame of the sitting clip.
  - 300 times is used.

**Seen** in Blender: close-ups of the deepest frame of each clip, before and after, from three sides.
- Before: the dancer's fingers sank into her dress at the hip and in her lap, and the wizard's into his robe on his knee and in his lap.
- After: the hands rest on the cloth.
- In the dancer's Pick Up, dark streaks on her chest are the same before and after.

**Tests:** five new ones (`test_nedo.py`):
- cloth goes straight out of an arm's capsule, the room beyond it included, and cloth past its ends is left alone;
- smoothing keeps a steady correction and reaches round a loop's seam;
- a vertex that counts more is fitted closer;
- on the block figure, leaning with its arm lowered into its skirt, the cloth is out of the arm afterwards, still while the arm is held, and the skirt's far side stays where it hung;
- with no arm capsules, nothing changes.

### The wizard's wide sleeves, in NeDO (2026-12-21)

In NeDO's own cloth the wizard's robe went through his forearm's tube in Pick Up, and the earlier guess was that, squatting, the forearm pressed on his knee. It does not: where the robe goes in, the forearm is 7 to 11 cm from the legs' tubes. The tube is the trouble. An arm's capsule is as wide as the median distance of its own skin from the bone, and the wizard's bell sleeves hang 10 cm below his forearms, so his forearms were 68 and 75 mm thick, against 37 for an ordinary forearm at 1.7 m. The skin's distance from the bone, median by side (mm at 1.7 m):

| | above | below | to the sides |
|---|---|---|---|
| wizard, forearms | 59 / 65 | 106 / 103 | 39 to 69 |
| dancer, forearms | 47 / 48 | 75 / 73 | 45 to 53 |
| pirate, forearms | 55 / 59 | 60 / 57 | 57 to 65 |

Reaching down, he swings that 75 mm tube through the robe at 5 to 6 cm a frame. The cloth comes in over two frames as the tube arrives (20, then 31 mm, at the wrist end) and is out again three frames later.

**What was built.** NeDO's arm tubes are no wider than an arm, as a share of the model's height: upper arm 0.03, forearm 0.022, hand 0.02 (51, 37 and 34 mm at 1.7 m; `ARM_WIDEST` in `drape.py`). The capsules themselves stay as wide as the skin, sleeve and all. So after NeDO, the pass that keeps the cloth off the arms still pushes the robe outside the sleeve in the export.

**Measured** on the wizard's Pick Up alone, NeDO run three times for each setting with the arms kept even when torn, as NeDO does not give the same result twice. The table gives the deepest the cloth goes into an arm's tube, in NeDO's own cloth.

| | Stretch | Fit (mm) | Right forearm (mm) |
|---|---|---|---|
| as wide as the skin (five runs) | 1.86, 1.94, 2.31, 3.78, 8.32 | 25 to 42 | 24 to 42 |
| forearm 0.026 of the height | 1.92, 1.92, 1.95 | 24 to 25 | 14, 14, 15 |
| forearm 0.022 (used) | 1.91, 1.95, 1.95 | 24 to 25 | 8, 9, 9, at the wrist |

In the stage, all six clips: the wizard's Pick Up kept its arms (stretch 1.91, fit 25.1 mm), and in his Kneel and Dance Reach Hip no cloth went into an arm tube. The dancer's fits are within 0.6 mm of before (17 to 20 mm), with 7 mm at a fingertip as before. Two clips went back to the springs in this run, neither because of this change:
- *The wizard's jog* tore on the run without arms (5.3). Rerun three times with the arms: 2.28, 2.44 and 2.97 with the cap; 2.8, 2.22 and 127 without it.
- *The pirate's Pick Up*, not tried with NeDO before, tears either way: 3.9, 4.4 and 7.0 with the cap; 2.1, 4.8 and 5.7 without; and 5.3, 7.0 and 3.7 with no arm tubes at all (TODO).

**Seen** in Blender: close-ups of the wizard's Pick Up and Kneel, with NeDO, before and after: the robe is outside the sleeves in both, and the folds differ little.

**Test:** an arm's tube is no wider than an arm for the model's height, the legs and a narrow upper arm keep their width, and with no height given nothing is capped.

### The pirate's coat in Pick Up (2026-12-21)

The pirate's Pick Up kept the springs, because NeDO tore his coat, and it tore with or without the arm tubes:

| Setting | Stretch over runs (tears at 3.0) |
|---|---|
| with the arm tubes | 2.1, 3.9, 4.4, 4.8, 5.7, 7.0 |
| without arm tubes | 3.7, 5.3, 7.0 |

The tear came as he stood up out of the squat, about frames 41 to 56, on the coat's left side. Torn strands were thrown up to his head.

**What it was not.**
- *The knees:* at most about 20 cloth vertices ever lay against both a thigh tube and a shin tube.
- *The shins' width:* his right shin bone holds skin up to 74 cm away (the rig weights of the TODO about his shins), so its capsule fell back to half his hips, 106 mm. With the shin tubes capped at 0.03 of the height, 3 of 8 runs held.
- *The solver:* a time step of 1/600 s tore in 4 of 4 runs, and 60 iterations a step instead of 30 tore in 3 of 4.

**What it was.** In NeDO's own metrics, the attachment energy rose from 0.6 to 57 as he stood, while the cloth's contact with the tubes stayed at zero. NeDO pins the cloth's top edge to triangles of the body where the mesh joins it, posed each frame. On the pirate and the wizard, the Clothes step had bound some of those body vertices to the cloth bones (up to fully; on the dancer, 4 % at most). NeDO runs after the springs, so those pins swung with the springs' cloth bones while their neighbours went with the thigh. Neighbouring pins came apart up to 7.6 times their distance at rest, and pulled the coat's top apart. NeDO's body is now posed with the weights from before the Clothes step, which Animate already passes on. The pins then stretch at most 1.7 times, as skin does in a squat.

**Measured.**
- *The pirate's Pick Up alone,* five runs: stretch 1.16, 1.21, 1.26, 1.67 and 1.73, fit 13 to 14 mm (17 to 27 before).
- *In the stage, all six clips on each character:*
  - The pirate keeps NeDO in every clip, for the first time in Pick Up (stretch 1.64). His fits are closer (walk 12.7 to 10.0 mm, jog 20.5 to 16.0, the rest 13 to 14).
  - The wizard's fits are within 1.4 mm of before.
  - The dancer's fits are within 0.9 mm of before.
- *The wizard's jog with the arm tubes,* still borderline as before (TODO): 2.44, 3.63 and 2.62 in three reruns, against 2.28 to 2.97 before this change. When it tears, it runs again without them (2.48).

**Seen** in Blender: the pirate's Pick Up, Kneel, Jog and Walk with NeDO. The coat is whole through the squat and as he stands. The loose bits of shin and foot bone are the rig's (TODO), as with the springs.

## Direct3D-V3 in INT8, with less memory: tried, passed, not built (2026-12-25)

*Corrected the same day, when it was built (next section): the test below missed that INT8 marks smooth surfaces. It judged by
mean distances and by renders too small to show it.*

The idea comes from spellcast3d (Igor Aherne), who runs Direct3D-V3 with INT8 kernels and a forward pass that keeps
less on the card. Tried outside the project, in `3DStudio-trials/direct3d-fast`, on two saved jobs with their own rough
shapes, seed 2026, 512 then 1024, on the RTX 4070.

| | Frog, ours (3 runs) | Frog, fast (2 runs) | Beaver, ours (2 runs) | Beaver, fast (1 run) |
|---|---|---|---|---|
| Sampling | 179-195 s | 128-129 s | 236 s | 166 s |
| Peak memory, allocated | 7,501 MiB | 3,880 MiB | 9,078 MiB | 4,611 MiB |
| Mean distance to our mesh, % of height | 0 | 0.045 | 0 | 0.027 |
| The same for our version with seed 7 | 0.132 | | 0.099 | |

- "Fast" is our pipeline and mesh code with his model code (`models/`), both INT8 halves, and no second pass in the 3 of
  15 steps where guidance is off. Our own runs gave the original jobs' meshes byte for byte, so the comparison is fair.
- **Sampling is about 30 % shorter**, and the mesh moves about a third as far as another seed moves it. In the front,
  back and face renders nothing is lost. Whole-process times were noisy (the machine was swapping): frog 167-187 s
  against 221-242 s, beaver 240 s against 281-338 s.
- Each part alone, seconds a step at 1024 on the frog (10.25 now): INT8 attention 8.55, INT8 linears 9.0, both 8.1, both
  with his forward 7.3-7.7. His forward alone is no faster; it is what saves the memory.

Three things had to change before it worked with the 1.1 weights:
- **The 1.1 release needs bf16.** In fp16, which his code uses, our version overflows and finds no surface. The kernels
  were fed bf16 instead.
- **His forward took the wrong skip connections.** `skips[depth - 1 - layer]` is right only for an odd number of layers;
  1.1 has 22. Every mesh came out covered in noise. `skips[2 * half - layer]` is right for both. With it his forward is
  within 0.16 % of the plain one a pass, and the whole INT8 version within 0.4-0.5 %.
- **His tile setting for the matrix kernel is about 6 times too slow here** (RTX 4070, Triton 3.8.0). 8 warps instead of
  4 gave the same bits in fp16.

Before it goes into `stages/geometry`:
- More characters, with hands, hair and thin parts, and the later stages run on the results.
- A visible fallback to the present path when a kernel fails its check, does not compile or runs out of memory. The
  check has to test bf16 and the tiles really used. Kernels compile on first use (a few seconds a stage).
- `tokens_that_fit` fitted again. Its present figures stay safe but are far too cautious. The skips wait in page-locked
  RAM: about 2 GB for the beaver.
- The attention kernel's licence. It sits in his fork of Hi3D with no clear grant of its own, so we write our own or
  leave it out. The forward and the matrix kernel are in MIT repositories. Without INT8 attention the gain is smaller;
  that mix was not timed.

Not tried: the 1536 level, which the lower memory may make practical on 12 GB.

## Direct3D-V3 with less memory: built; INT8 only as an option (2026-12-25)

`stages/geometry/lean_forward.py` (adapted from spellcast3d, MIT) and `int8_kernels.py` (our own). The setting is
**Detail speed**: `full` (default, bf16), `int8`, `released` (the code as it was). RTX 4070, seed 2026, each job's own rough
shape and reference; 512 then 1024, the woman also 1536. "Before" is the original job.

| | Sampling: before | full | int8 | Mean distance to before, % of height: full | int8 | another seed |
|---|---|---|---|---|---|---|
| Frog | 178-187 s | 152 s | 125 s | 0.039 | 0.049 | 0.132 |
| Beaver with sunglasses | 225 s | 199 s | 153 s | 0.022 | 0.029 | 0.099 |
| T-pose beaver | 158 s | 133 s | 107 s | 0.026 | 0.037 | 0.123 |
| Rat samurai | 266 s | 232 s | 176 s | 0.052 | 0.062 | 0.151 |
| Mech | 149 s | 131 s | 129 s | 0.070 | 0.084 | 0.224 |
| Woman in a dress, 1536 | 416 s | 350 s | 254 s | 0.059 | 0.060 | 0.239 |

The rat and the mech are measured without the thin floor plate under them, whose two sides swap at the smallest shift. On the
mech, INT8 also turned 42,000 tokens at 1024 into 55,000, which is why it gained little.

**Why INT8 is not the default.** Mean distances hide what it does to smooth surfaces:
- *Grain.* Fine roughness (median angle between a triangle and its 150 neighbours' mean) on the T-pose beaver: 0.51° before,
  0.52° in full, 0.65° in INT8, 0.51° with another seed. Frog: 0.66, 0.68, 0.87, 0.72. Woman: 1.09, 1.12, 1.26, 1.20. The grain
  comes from the matrix products (0.64° with only those in INT8), hardly from the attention (0.54°).
- *Terraces* on the T-pose beaver's thigh and the frog's cape, with either half in INT8, more with the attention.
- *An eye.* At 1536 INT8 half closed one of the woman's eyes. It was open before, in full, in the mix below and with another seed.
  One run each.
- *INT8 first, full precision for the last 5 of 15 steps* takes the grain away (0.52°, 0.67°). But over four seeds of the T-pose
  beaver, the thigh came out creased in three (one faintly), against one in full precision. So the early steps matter too. Not built.
- Keeping the blocks' modulation out of INT8 made no difference to the grain (0.67°). It stays out: it gains nothing there.

**Memory.** With the lean forward, the peak was no longer the sampling but making the mesh with the 3 GB model still on the card.
Capped at what the first formula gave, the woman ran out of memory there. The model now leaves the card after the last sampling
step; the meshes are the same byte for byte. Reserved memory, sampling and then mesh, MiB:

| Tokens | full | int8 |
|---|---|---|
| 44,000-46,000 at 1024 | 4,908, 2,512-2,668 | 4,150, 2,704 |
| 69,000 at 1024 | 4,950, 4,302 | 4,172, 4,676 |
| 107,000 at 1536 | 6,910, 6,072 | 6,172, 6,234 |

(INT8 before the modulation was kept out; that adds about 310 MiB to its sampling.) `tokens_that_fit` takes 0.07 MiB a token for
both, so the default budget of 120,000 is not lowered on a 12 GB card. Capped at that limit
(7,476 MiB), the frog at 1536 with 107,000 tokens finished with the same mesh.

**Checked.** `released` gives the frog's old mesh byte for byte. A kernel broken half-way: the pass is done again in full precision from
the same random numbers, with a warning. INT8 asked for with every stage on the card: not used, with a warning.
Clean-up, texture, fine detail, low-poly mesh, UVs, low-poly textures and skeleton ran on the new mesh of the beaver with sunglasses.

**Not done.** No card but the 4070 was tried. The stage still asks for 9.5 GB free, so 8 GB cards are no nearer.

## BLIP-3D for the rough shape: tried, not adopted (2026-12-25)

Question: is its rough shape better than TRELLIS.2's on our characters? The bar was a clear majority: 3 of 4 characters, so 6 of 8 here.
It reached 4 of 8. Nothing in the pipeline changed.

**Setup.** Same ComfyUI, picture, decoder and clean-up for both; only weights, conditioning, steps and guidance differ. TRELLIS.2 ran as
in the pipeline (INT8), BLIP-3D in bf16 with the authors' settings (24 steps in each of three stages). Eight characters, seeds 2026,
1 and 7: 48 shapes. As a control, TRELLIS.2 with BLIP-3D's steps and guidance, seed 2026. Direct3D-V3 at 1024 on five characters, seed 2026.

| | TRELLIS.2 | BLIP-3D |
|---|---|---|
| Median seconds a shape (range) | 49 (32-90) | 92 (66-184) |
| Card peak, MiB, desktop included | 9,756-11,338 | 11,107-11,717 |
| Mean outline fit to the picture | 0.921 | 0.923 |
| Built facing sideways | 0 of 24 | 1 of 24 (rat, seed 2026) |
| Rough pairs preferred | 11 of 24 | 13 of 24 |
| Characters ahead | 4: beaver, cat, mech, rat | 4: frog, fairy, T-pose beaver, woman |
| Pairs preferred after Direct3D-V3 | 1 of 5 | 4 of 5 |

The control: 60 s, outline fit 0.916. More steps and guidance did not improve TRELLIS.2's fit.

**How the pairs were judged.** Three AI judges a pair (the same model, so not independent opinions) saw picture, front, side, back and
head without names; one of the three saw the order swapped. The majority counts. They agreed fully on 21 of 29 pairs. The lower row was
picked 51 times against 36.

- *Better with BLIP-3D:* the frog on all three seeds (cape, no stray bumps); softer faces on the fairy and the woman on two seeds.
- *Worse:* small things go missing (the cat's gem and tongue on seed 1, the beaver's buttons), limbs melt on the mech from behind, and the
  woman's hair becomes a lump standing off her back. Direct3D-V3 keeps that lump.
- *Likeness against back:* rough likeness went 44 to 28 to BLIP-3D, sides and back 37 to 29 to TRELLIS.2 (single judgements).
- *After Direct3D-V3* the four wins are three slight and one clear (the rat). One seed, five pairs: a hint, not proof.

**What it shows.** The seed matters as much as the model: seven of eight characters changed winner from seed to seed. Two TRELLIS.2 seeds
take about as long as one BLIP-3D shape, so offering two rough shapes to pick from may gain more. Not tested.

**Not tested.** Two to four pictures, where the authors report their largest gain; text; its PBR; an INT8 build, which might bring the time down.

## GeoSAM2 for picking parts by clicking: tried, works (2026-12-25; built, see below)

Question: does it give cleaner parts than the parts stage? Click a part in one of 12 drawings of the model; it finds the part in the
other views, and those masks are put on the triangles. Five finished characters (`bake/final.glb`), 21 parts, against PartLLM asked for 10 and 20.

| | Parts |
|---|---|
| Right with one click | 15 of 21 |
| Right after one or two correction clicks | 2 (rat's horns, T-pose beaver's glasses) |
| Right by adding and subtracting separately clicked pieces | 3 (both shirts, the dress) |
| Not solved | 1 (the frog's breastplate) |

"Right" is judged by eye, by one viewer. A hand comes with its forearm up to the sleeve.

- *Cost:* about 1.2 s a click, then 0.6-4 s to put it on the model. 1.9 GB on the card, under 3 GB of RAM.
- *Where one clicks hardly matters* for a part it gets right: 65 random spots on 13 parts, 59 gave over 0.9 overlap with the first
  click's part and 64 over 0.8. The belt was the least steady.
- *"Not this" clicks are weak.* On the T-pose shirt two of them left both arms in. Clicking the arms as parts and subtracting them works.
- *The 308 MB weights* match the 616 MB ones: 0.97-1.0 overlap on 17 of 18 parts, 0.92 on the dress, itself wrong with one click.

**Against PartLLM.** For 18 solved parts, the best that joining PartLLM's parts can do reaches 0.9 overlap on 9 with 10 asked, 9 with 20,
11 with the better of the two. This takes GeoSAM2's part as the truth, so it favours GeoSAM2; some misses are only another border (the boot).
Real misses: the rat's tail in both, horns not apart from the helmet, the beaver's shirt cut through a sleeve. Its borders are otherwise as clean.

**So:** a way to correct PartLLM's split, not a replacement. To build: a view on the page that takes clicks, pieces to add and subtract,
and a parts stage that accepts them.

**Worth knowing for building it**
- No Blender: a renderer of our own matched the authors' pictures (same outline, depth within 0.0005, same normals).
- Clicks in several views only work when propagation starts from the highest-numbered clicked view; otherwise the authors' code pairs
  masks with the wrong views.
- Their small C++ helper does not compile in a folder with a space in its name; ten lines of torch replace it.
- Use `partslib.smooth` for the borders, as for PartLLM.

**Not checked.** Their example start to finish: its automatic mode ran out of memory on the 12 GB card, and the run without it was
cut off when the computer ran out of memory (four trial programs at once, our mistake). Characters other than these five.

## Pick parts: GeoSAM2 built into the page (2026-12-25)

Click a part on the finished model; it lights up. More clicks add or take away, **Other guess** gives another answer, and the parts stage
cuts out what was picked. The rest stays in one piece or goes to PartLLM.

**How it works.** `stages/parts/pick.py` draws the model from 12 sides with a rasteriser of our own in torch, once. The server
(`app/server/src/pick.rs`) keeps it running while the tool is open: one at a time, 10 GB of memory at most, ended after 5 idle minutes, when
the tool closes and before any job or model setup starts. A click is a place on the model, so it is asked in whichever drawings show it, the
squarest first. Answers are kept in the job (`picks/`), and the stage reads the same ones. The job stores only the clicks (setting `picked`).

| | |
|---|---|
| Getting ready | 6-9 s |
| A click | 0.25-0.3 s for the masks (1.2 s in the trial), 0.1-0.9 s to put it on the model |
| Graphics memory | up to 2.8 GB |
| Cutting, T-pose beaver | 11 s with the rest in one piece (4 parts), 75 s with PartLLM on the rest (10 parts); all parts closed |

- *Why "Other guess" and not a vote.* 29 clicks on five characters, compared with the trial's right parts: the squarest drawing's answer had over 0.8
  overlap for 22, a consensus of three drawings for 23, the best of five for 28. The right answer is usually there, so the user chooses.
- *Same click, same drawing as the trial:* 0.93-1.0 overlap on the parts it had right.
- *By adding and taking away:* the T-pose shirt less both arms 0.988, sunglasses from two lenses 0.992, the woman's dress 0.92.
- *The drawings go through WebP in memory.* With lossless ones the harder parts came out differently; the network learnt from WebP.
- *Small bits of a picked part stay* (`scattered` in `partslib.join_specks`); for PartLLM's parts a bit under a tenth of the largest is still a mistake.

**Weak spots.** About one first click in four needs correcting. The standing beaver's shirt has 0.585 overlap by first guesses, 0.92 by another
drawing. On the game model small parts are coarse: the sunglasses kept 3 open edges.

**Checked:** the whole way through in a browser (pick, correct, name, undo, leave, cut, come back, cut again; also 800 pixels wide), refused
input, a job started while picking. **Not checked:** characters other than the trial's five, a first install on a clean machine, other graphics cards.

## Installed from nothing on a clean Ubuntu 22.04 (2026-12-25)

A bare Ubuntu 22.04 (its 30 MB base image) in bubblewrap: the graphics card, the driver's libraries and the network, nothing else of this computer. Followed the
README: tools, a clone, `scripts/studio.sh`, "Commercial set" in the page, then a character from a description.

| | |
|---|---|
| First build and start | 1 min |
| Programs (geometry, clean-up, texture) | 14 min, nearly all downloading |
| All 21 steps | about 50 min, with most of the large weights copied instead of downloaded |
| Animated character, Kimodo | about 13 min, with other programs busy on the same computer |

**Found and fixed**
- *A step that is off was still started,* and Hair has a program only when HairDeck is chosen, so every animated character stopped there. The server now writes the "skipped" result itself when a
  step is off and its program is missing.
- *`unavailable` took a need of one setting (`with`) for a need of the whole step:* no Mesh2Motion, no clips at all; no GeoSAM2, no parts, not even with PartLLM.
- *`setup-library.sh` called the system's `python3`,* which a bare Ubuntu lacks.
- *Files asked for one by one from raw.githubusercontent.com came back as 503,* over 600 of them for the clips and 56 for the face template. Both scripts now use one sparse git fetch. The clips and the
  template it gives are the same as before, array for array.
- The README did not name git, curl or a Node version (Ubuntu's own is 12; the page needs 20.19 or 22.12).

**Worked:** stopping a setup and taking it up again, a setup waiting for a job and the other way round, Pick parts, ready clips, all eight export formats, Face saying that a visor is no face.
All 100 files of the mirror and their 96 originals can be fetched without an account.

**Not checked:** Hi3D and VecShape; another graphics card, driver or computer; a real download of the largest weights; stages under a memory cap (there is no systemd in the container). The
repository is not public yet, so the clone came from a bundle of the pushed commit. The "best quality" set was checked afterwards:

### The same with "Best quality" (2026-12-25)

A second bare Ubuntu, "Best quality" in the page, its four non-commercial licences accepted there. All of it took 42 minutes; files over 600 MB were copied, except DINOv3. The
programs, the tools and the small models took about 16 GB of the disk (compressed), besides the 101 GB of models. Then a woman in a skirt and a cape (Qwen-Image, Direct3D at 1536, UltraTex, HairDeck,
NeDO, HY-Motion, face parsing; 28 minutes without the cloth), the same split into 8 parts by PartLLM, all closed (83 s), and a fox (four views, Pixal3D, UniMate; about 14 minutes).

**Found and fixed**
- *NeDO could not be set up:* PyMeshLab uses the system's libGL, which a server lacks, and libOpenGL, which a desktop may lack too. With only the first, the old check passed and NeDO would have failed in
  the job. The check now remeshes a ball and names the packages; the README lists them.
- *The page said only "stopped with code 1"* for every model that a script sets up. `get-model.py` wrote that after the script's own reason. The reason is shown now.
- *Direct3D kept each finished denoiser in memory.* At 1536 the step held 13.2 GB while sampling and 16.9 GB while the mesh was reduced; the whole computer ran out of memory once (the test had no swap
  and no cap for each step, which made it worse). They are let go
  now: 8.8 GB while sampling, 11.8 GB at most, and the same mesh to the byte.
- *Loose cloth took a skirt with a cape round it for a pelvis.* The run of skirt slices went on into the cape, whose wavy back counted as the recess between two legs. That test no longer counts when both
  legs already stand free inside the run. Of 25 earlier rigs only one changed: the goblin, whose loincloth is now found.

**Worked:** the page keeps the download shut until all four licences are accepted, warns that the set does not fit on the disk, and says on the Models button that a setup failed. With another
program on the graphics card a step waited, tried again and said so.

**Weak spots seen in the results,** one run each: UniMate's "a fox walks forward" is mostly the tail (fixed since, see "The fox that stood still"); a lock of the woman's hair flips up in her walk; NeDO flings her cape high in one frame of the walk
(stretch 1.6, and without the arms' tubes; both fixed since, see "Hair that flips up, and the cape"); PartLLM left one hand with the coat.

**Not checked:** PartLLM's own download (9.8 GB) and its conversion on the clean system; the same on another computer. Scripts and pictures: `3DStudio-trials/clean-install/`.

## MoCapAnything V2, a video drives our own rigs: tried, works, not built (2026-12-25)

Question: can a video drive our rigs, animals above all? Yes, if the bones are named rightly and its answer is corrected.

**The setup is right.** On the authors' own jaguar and horse, whose real motion is known: joint places 4 % of body length off, its BVH 5 %,
95-109 % of the movement kept.

**On our rigs.** We drew our own saved animations as videos, so the true place of every bone is known: twelve clips of the dog, horse, knight
and beaver. Error is the mean distance from the true joint places, in % of body length. "Follows" is how well the movement matches (1 = exactly).

| | Its BVH | Our fitting, from its places | Our fitting, from the change only |
|---|---|---|---|
| Knight, 4 clips | 14.8-22.0 | 4.3-6.8 | 5.2-8.0 |
| Beaver, 2 clips | 11.0 | 10.2-11.7 | 8.3-10.6 |
| Dog: walk, trot, wag | 11.2-16.4 | 23.5-25.1 | 2.4-7.0 |
| Horse: walk, gallop | 8.7-9.5 | 10.5-11.0 | 3.5-8.4 |
| Mean of all twelve | 14.1 | 14.2 | **7.8** |
| Follows, mean | 0.49 | 0.70 | **0.71** |

"The change only": the model is also shown our rig standing still from twelve sides, and only the difference from that is used. It
imagines a body of slightly other proportions, and this takes that out. The twelfth clip, a dog that sits still, stays wrong (21 % off).
The beaver's walk is not followed either (0.17), though its run is (0.89).

**On real videos** (the authors' samples), judged by eye: a shepherd's trot on our dog, step for step; a rearing horse (a rendered one) on
our horse; martial-arts moves on our knight; a dance on the beaver, arms right, short legs vague. For people our fitting is clearly better than its BVH. On the
dog its BVH looks better, as our fitting lets the head hang; on the horse both are good.

**Names decide.** The model reads the bones' names. Our dog and horse rigs call the neck and head "RightArm", "RightHand" and so on, and hang the right
front leg from a bone called "Head". Named by hand from where they sit: dog walk 0.66 to 0.89, horse gallop 0.44 to 0.87 (places). Our
animate stage notices such rigs (`names_hold`), and the labels it then falls back on are right for the dog but wrong for the horse.

- *Cost:* about 1 s for 5 s of video, and 1-3 s to 15 s to read the pictures, depending on their size. 3.7 GB on the card, 6.6 GB for 10 s, the most it takes at once.
- *No Blender:* our own scripts write its rig folder from our GLB. The rest pose is enough as reference; no motion is needed for a new rig.

**To build**
1. Name animal bones by where they sit, in the rig stage. This also puts the exported rigs right. **Done, see the next section.**
2. A video as a source of motion in the animate stage: cut-out with BEN3, the still-pose correction, then our foot holding and root motion.
   The model itself gives no movement through space.
3. Smoothing: raw places shake about four times as much as the true motion, about twice after our light smoothing.

**Not tested.** Videos with a background (all were cut out already), our cut-out, moving cameras, foot sliding, birds, dragons and snakes, and
GEM-X for people. The twelve measured clips show the very character they drive, which is easier than a stranger's video.
Scripts and pictures: `3DStudio-trials/mocapanything/`.

## Animal bones named by where they sit (2026-12-25)

SkinTokens names an animal's bones as if it were a person: the horse's neck was "RightArm" and its head "RightHand". Those names went into the
exported rigs and misled the models that read them.

**Built:** `stages/rig/beastnames.py`, called from the rig stage. It takes the skeleton apart by position (with `beasts.body`, as the animate stage
does) and names an animal with four paired legs and its head in front: spine, neck, head, the four legs and the tail, in the naming
the export asks for (Mixamo, Unreal or VRoid; other bones become `bone_k`). Anything less clear keeps its old names: wings, arms, more or fewer
legs, a head that cannot be found. The animate stage now also reads "Tail" from the names.

**Checked** on copies of saved jobs, rig and animate stages in full:
- Horse: all four tries named. The animate stage now trusts the names instead of falling back on its guess, which was wrong for the horse. The gallop moves
  much more, with a buck in it; the walk steps properly.
- Dog: the two better tries named, the other two left alone because a leg stood unclear; those had the worse scores and were not used. Its clips look the same as before.
- People, the dragon, the snake and the dog seen from the side keep their names as they were.
- All stage tests pass (160, 12 skipped), three of them new.

**Not covered:** winged and many-legged animals, and rigs made before today, which get the names when the rig stage runs again.

## TriFlow for the low-poly mesh: tried, not adopted (2026-12-25)

Question: is its low-poly mesh better than LATO.2's? No. It loses the businessman's mouth, which LATO.2 part by part keeps, and it does not
clearly beat plain `reduce`.

**The setup is right.** Run from IgorAherne's fork (`7cc7c49`) with current libraries (PyTorch 2.8, CUDA 12.8), with a small stand-in that runs its
torchsparse layers on spconv. Its autoencoder gives back the vectors it was given to 0.2 voxels (median); with the neighbours in the wrong order on purpose, 4.1.
The authors' ring comes out in neat rows of quads.

**Same triangle count for all three**, from the saved prepared meshes. Distances are shares of the model's size.

| | LATO.2 part by part | TriFlow | `reduce` |
|---|---|---|---|
| Businessman, triangles | 6,680 | 6,680 | 6,680 |
| detailed to low: mean, worst 1 % | 0.00084, 0.0032 | 0.00062, 0.0019 | 0.00051, 0.0012 |
| corners where 4 to 7 edges meet | 98 % | 85 % | 88 % |
| slivers (an angle under 10 degrees) | 3.2 % | 2.1 % | 7.9 % |
| Beaver, triangles | 7,218 | 7,218 | 7,218 |
| detailed to low: mean, worst 1 % | 0.00132, 0.0061 | 0.00104, 0.0031 | 0.00087, 0.0020 |
| corners where 4 to 7 edges meet | 97 % | 85 % | 88 % |
| slivers | 3.4 % | 3.5 % | 9.4 % |
| Pirate skeleton, triangles | 7,774 | **12,209** (7,774 asked) | 7,781 |
| detailed to low: mean, worst 1 % | 0.00179, 0.0150 | 0.00104, 0.0041 | 0.00092, 0.0032 |
| open, non-manifold edges | 0, 0 | 56, 66 | 190, 527 |

**In the pictures**
- *Face:* TriFlow's mouth is missing or mangled in all four runs at 6,680 triangles (two seeds, quad settings 0.95, 0.5 and 0) and still at 8,000. LATO.2 and `reduce` keep nose and mouth.
- *Fingers:* all kept by all three; LATO.2's are the cleanest.
- *Edge flow:* some rows on broad, smooth places (the man's back), broken up on the trousers, sleeves and face. LATO.2's rows run through nearly everywhere.
- *Bend test* (businessman, elbows, knee, hip, head): all three bend without tearing. LATO.2's rows round the knee and elbow are the most even.
- *Skeleton:* it would not go down to the count asked, even with its error limit lifted. LATO.2 loses most of the ribs here; `reduce` keeps them best.

**In its favour:** 25-74 s against 215-234 s, 2.4 GB on the card, and closer to the model than LATO.2. Not enough: `reduce` is closer still, takes seconds, and
has no non-commercial licence.

**Worth remembering:** for thin, open shapes such as the skeleton, `reduce` is the better choice today, though its open edges remain.

**Not tested.** Texture on its meshes, its untouched original code, animals, and one part at a time as we do with LATO.2, which might save the face.
Scripts and pictures: `3DStudio-trials/triflow/`.

## LCQRemesh for quads with edge loops: tried, not adopted (2026-12-25)

Question: does it give cleaner quads for the low-poly mesh? On the body yes, the cleanest rows we have seen. On the face no: it loses it, on both
characters, even at 8,000 quads.

**Nothing left the computer.** Its helper CrossLift has Google's Gemini draw quads on six pictures of the model and lifts the drawn directions onto the surface.
We let our own FLUX.2 klein 4B draw them instead, a few seconds each. The drawings are very good: loops round the eyes, muzzle, sleeves and legs, in line with the model.

**The setup is right.** On the authors' "man", rebuilt from the data on their project page: 4,960 quads and 140 closed loops here, 5,486 and 206 in theirs, equally clean to the eye.
Their own published result has a crooked mouth there too.

| | LATO.2 part by part | LCQRemesh, AutoRemesher's field | LCQRemesh, our drawings | our drawings, 8,000 quads asked |
|---|---|---|---|---|
| Businessman, triangles | 6,680 | 6,234 | 5,100 | 13,426 |
| detailed to low: mean, worst 1 % | 0.0008, 0.003 | 0.0014, 0.010 | 0.0015, 0.009 | 0.0008, 0.005 |
| surface lost (over 0.01 away) | 0.02 % | 1.2 % | 0.5 % | 0.1 % |
| closed edge loops | not counted | 51 | 78 | 120 |
| Beaver, triangles | 7,218 | 6,140 | 6,428 | 15,430 |
| detailed to low: mean, worst 1 % | 0.0013, 0.006 | 0.0034, 0.026 | 0.0027, 0.022 | 0.0015, 0.010 |
| surface lost | 0.05 % | 9.4 % | 5.3 % | 1.1 % |

**In the pictures**
- *Faces:* the businessman has no eyes, nose or mouth at 3,340 quads asked, and half a pair of glasses at 8,000. The beaver's sunglasses and mouth collapse. Quads are about even in size, so a small face gets few.
- *Fingers:* partly fused or cut short at the lower count, mostly there at 8,000.
- *Body:* even rows straight round arms, torso and legs. With AutoRemesher's field they spiral round the businessman's body; the drawings fix that.
- *Bend test* (businessman): elbow and knee bend evenly, a little rounder than LATO.2's, which is good as well.

*Time:* 1 to 6.5 minutes on 8 threads, plus about a minute for the drawings.

**Worth keeping in mind:** (1) our local picture model can draw edge flow, which could guide another remesher; (2) its body with LATO.2's head and hands would join the best of both, but
the seam between them is work of its own.

**Not tested.** The pirate skeleton (open and thin; the faces had already decided it), more pictures close to the face, the CrossLift paper's own extraction, texture on its meshes.
SuperLU stood in for CHOLMOD, which only costs time. Scripts and pictures: `3DStudio-trials/lcqremesh/`.

## A video as a source of motion (2026-12-25)

**Built.** A video lies beside the user's own clips in `input/clips` and is named in the same setting (`animate.own`), so the page, `studio clip` and Apply work as
they did. `video.py` tells MoCapAnything V2 of our skeleton and fits its answer to it; `video_motion.py` runs the models in the geometry stage's environment.
The result is written like an own clip, so loops, foot holding, room for the arms, springs and cloth follow as usual. `scripts/setup-mocapanything.sh` sets it up (2.6 GB).

1. **Frames:** up to 30 s; of a faster video than 36 frames a second every second or third frame. Results are brought to 30 a second.
2. **Cut-out:** BEN3 at 640 pixels, not 1024: three times as fast (27-41 ms a frame) and 97-98 % the same. The largest piece is followed from frame to frame.
3. **Correction:** the model is also shown our rig standing still from twelve sides, and only the difference is used. The rig's pictures are drawn with numpy.
4. **Turns:** worked out from the places it gives the joints, mixed with its own turns by part of the body. Heads use its own turns: that ended the hanging head (error 10.3 to 8.2 %).
5. **Way covered:** what is near the floor and moves back under the body carries it. The course is told by the feet being up while they go the way the body goes, so backwards and sideways work too.
6. **Ends:** frames in which the body walks into or out of the picture are left out.

**Measured** on the trial's twelve clips with known motion, now as videos over a photo that moves a little:

| | Trial, clean cut-outs | Now, with a background |
|---|---|---|
| Mean error of the joints, % of the body's length | 7.8 | **7.1** |
| Way covered, knight running, seen from the front (true: 1.01 body lengths) | not made | 0.75 |
| the same, seen from the side | not made | 0.92 |
| Way covered, knight walking (true: 0.64) | not made | 0.57 |

**By eye,** on videos: two shepherds' trots on our dog, step for step; a dance and martial arts on the knight; a jaguar's run on our horse; wild dogs behind a wire fence on our dog, good but for the hind legs;
a cat, good while it is whole in the picture; two people walking to the camera, the nearer one followed, on the beaver.

*Time:* two short dog videos 36 s, two 20 s videos of people 98 s, all of the stage. 3 to 4 GB on the card. A rerun with the same videos and model uses what was read before.

**Fixed on the way:** with "Also the clips written in words" switched off, an animal still got clips from UniMate.

**Weak spots**
- A sitting dog stays wrong (11 %; its hind legs 23 %), and so does the beaver's walk (follows the motion only at 0.28).
- An animal's paws are not held on the ground as a person's feet are, so they may slide a little.
- Jumps stay on the ground. Fingers, toes and faces are not read.
- Anything is taken for a body: a video without a person or an animal gives nonsense, not a message.
- A cut to another scene is not noticed.

**Not tested.** Birds, dragons, snakes and other bodies without four legs or two; a camera that travels with an animal; phone videos turned on their side. GEM-X for people is still to be compared.
The weights and T5 are in our mirror since 2026-12-26. Scripts and pictures: `3DStudio-trials/mocapanything/check/`.

### Loose pieces of a model in motion (2026-12-25)

**The fault.** The pirate's shins and feet came apart in the walk and the jog. His right leg is one loose piece from hip to ankle, and so is each foot. `tidy` in `stages/rig/run.py` tied every loose piece with under 8 % of the vertices to its strongest bone: the leg to the shin, the feet to the toes. SkinTokens' own weights were right. The same rule had tied the swordsman's hands to one index finger bone each.

**The rule now**

| Loose piece (under 8 % of the vertices) | Weights |
|---|---|
| Longer than a tenth of the model, and no bone is the strongest on 90 % of it | Its own: it bends |
| Longer than a tenth, held by one bone (hair, a robot's arm) | That bone, as before |
| Shorter (button, eye, pouch) | The mean of its own, the same for the whole piece |

**Measured** on 12 characters with loose pieces, in their own clips without Idle: how far a piece moves from what it touches at rest (90 % of the touching points stay within this, worst frame), in % of the height. The weights were made again with the seeds used before; for ten of the twelve the finished rigs were identical to the old ones, and the robot and the dog come from the `turned` run.

| Piece | Before | Now |
|---|---|---|
| Pirate, right leg | 30.4 | **0.3** |
| Pirate, feet | 2.9, 3.1 | 0.1, 0.3 |
| Wizard, end of the belt | 6.8 | 0.7 |
| Knight, elbow guards | 5.8, 1.3 | 0.8, 0.4 |
| Swordsman, forearms | 2.4, 1.9 | 0.6, 0.5 |
| Troll, eyes | 2.1 to 3.2 | 0.1 to 0.2 |
| Robot, buttons | 1.8 to 3.8 | 0.2 to 2.2 |

One piece got worse: a pouch of the knight's, 0.65 to 0.75. The pirate was run again through Skeleton and Clips: his toes no longer go under the floor (0.8 % of the height in Idle before), and the rig's bend test tears 0.26 % instead of 0.83 %.

**Tried and left out.** The mean weights for long pieces too: the pirate's leg still opened 17 %. The mean for long pieces that one bone holds: the swordsman's neck guard moved from the two plates on it.

**Weak spots.** A scrap in the knight's armpit still moves 7 % (8.5 before) and changes shape there. An elbow guard bends with the elbow, as cloth would, not as metal.

**The pirate's coat with the new weights** (Clothes and Clips run on copies, old and new weights, springs and NeDO, four ready clips; one run each):

| | Old weights | New weights |
|---|---|---|
| Right shin's capsule, radius at 1.7 m | 106 mm | 56 mm |
| Sinks into the floor in Kneel, % of the height, springs / NeDO | 9.7 / 9.7 | 0.2 / 0.7 |
| NeDO's stretch: walk, jog, Pick Up, Kneel (tears at 3.0) | 1.09, 1.66, 1.28, 1.10 | 1.10, 1.55, 1.25, 1.16 |
| NeDO's fit, mean mm | 10.4, 16.8, 13.7, 13.4 | 10.3, 16.3, 13.2, 12.3 |
| Cloth in the bony legs, deepest mm, springs: walk, jog, Pick Up, Kneel | 4, 42, 52, 61 | 4, 42, 47, 60 |
| the same, NeDO | 0, 25, 38, 13 | 3, 58, 36, 22 |

NeDO kept every clip. In the pictures the coat is whole and the legs hold together under it. NeDO's cloth reaches deeper into the legs in the jog and Kneel than before; most of those points are at the top of the thigh, where the thigh's tube leaves the hips clear, and the old right thigh was often not under the coat at all, so the two columns do not compare exactly.

**The wizard's robe with the new weights** (the same four clips). Only the belt's end has other weights (195 of 5,967 vertices); the robe found, its chains and the capsules are the same.

| | Old weights | New weights |
|---|---|---|
| Belt's end from the robe it lies on, worst frame, mm at 1.7 m: walk, jog, Pick Up, Kneel (springs and NeDO alike) | 16, 22, 26, 25 | 8, 12, 13, 13 |
| NeDO's stretch: walk, Pick Up, Kneel | 1.22, 1.87, 1.91 | 1.30, 1.84, 1.88 |
| NeDO's jog, three runs each (tears at 3.0) | 2.06, 2.10 without arm tubes, torn (8.1) | 2.04, 2.14, 2.07 without arm tubes |

The jog is as borderline as before: one run of each had to leave out the arm tubes, and one with the old weights tore even so and kept the springs. Three runs do not show that the new weights help there. The belt stretches more as it bends (1.9 times at most in Pick Up with NeDO, 1.3 before). With NeDO its lower end still goes into the folds of the robe in the jog and Kneel, as before: the belt is not simulated.

**Not tested.** Loose cloth of the other characters with the new weights (the dancer has no loose pieces, so hers are unchanged); how much NeDO's depths vary from run to run.
Scripts and pictures: `3DStudio-trials/loose-parts/`.

### A second try after a crash (2026-12-25)

A step that fails is run once more if the fault may have been of the moment. `Again` in `app/server/src/jobs.rs` decides:

| How it ended | Second try |
|---|---|
| The step was ended by a crash or for its memory (SIGSEGV, SIGABRT, SIGKILL and the like) | after 5 s |
| It said `crashed`: ComfyUI or another program it started died, or the graphics card failed it or ran out of memory | after 5 s |
| It said `gpu_busy`: too little graphics memory free at the start | after 20 s |
| It stopped with any other message, was asked to end (SIGTERM), or was cancelled | none |

The step says so itself, with an `error` event on its output (`crashed` and `child_failed` in `stages/stagelib.py`); the server does not read the error text. Both tries are in the step's log, and in `comfy.log`.

Whatever the first try left running is stopped first: ComfyUI outlives a step that crashes, and it would have kept the graphics card. This needs `systemd-run`; without it, such a program stays. Files the first try left do no harm, since kept work counts only with its `made_from.json`, which is written last.

**Tested** on a copy of the pirate, with the real server: ComfyUI killed with SIGSEGV during Skeleton (done after 66 s in all), the Skeleton program itself killed (58 s, and its ComfyUI gone within 1.5 s), and too little graphics memory asked for by hand (one wait, then the usual message). Cancelling during the wait, both tries failing, and faults that are not crashes are covered by tests with stand-in steps.

**Not tested.** A real out-of-memory error on the card, and a stop for too much memory by the system.

### Hair that flips up, and the cape (2026-12-26)

Both were weak spots of the "Best quality" test.

**Hair.** Each hair bone swung about its parent's pose as that had swung, so every bone added to the one before, without a limit. A lock of four bones turned over the head. In `hold_to_head` (`stages/hair/run.py`) each bone now gets a pose to swing about: 40 % its parent's, 60 % where the head would carry it, and at most 30° from there. With the head's alone, the lock bent at its root and hung stiff below. Most that any chain turned from its rest on the head:

| | Idle | Walk | Run | Wave |
|---|---|---|---|---|
| Dancer, before | 139° | 123° | 177° | |
| Dancer, now | 29° | 31° | 52° | |
| Woman, now | | 18° | | 5° |
| Girl, now (chains of one bone; fine before) | 8° | 6° | 15° | |
| Wizard, now (a tiny chain by his moustache) | 19° | 24° | 30° | |

**The cape.** Skeleton had bound its lower part to the thighs, 99 % of the edge it hangs from by more than 30 %. Each step pulled that edge apart: the hem went from 0.26 to 0.55 of the height deep, and NeDO tore on the walk (12.5; tears at 3.0). Changes, in `stages/clothes`:

- `find_cape`: cloth that goes 25 to 85 % of the way round between the hips and the waist, joined to the rest only above the waist. What the legs held of it goes to the hips. Of 24 saved rigs it finds the woman's cape and the pirate's open coat (both his versions), and nothing else.
- Over a skirt, the cape has chains of its own. NeDO then moves the cape alone and the skirt stays on the springs. Simulated together they tangled, and the thighs came out between the skirt's separate folds.
- A leg's tube in NeDO narrows only where cloth is near. One close point at the hip had made the whole thigh thin: 35 mm instead of 96 on the woman, 28 instead of 53 on the pirate.
- Folds of a skirt with few points are kept if they reach from the hips far enough down. This changes only the woman among the 24 (863 to 961 cloth points).

| NeDO's stretch, last run (tears at 3.0) | Idle | Walk | Run | Wave |
|---|---|---|---|---|
| Woman (cape) | | 1.10 | | 1.08 |
| Pirate (coat) | 1.06 | 1.09 | 1.11 | |
| Dancer | 1.15 | 1.51 | 1.45 | |
| Wizard | 1.13 | 1.34 | 1.44 | |

No warnings and no clip fell back to the springs. The bones follow NeDO's cape to 18 mm on average on the woman, 6 to 11 mm on the pirate.

**Tried and dropped:** holding NeDO's cape only near the hips instead of down to the knees. With the changes above it made no difference (two runs each on the woman and the pirate).

**Checked** by eye in the Clips pictures: the woman with NeDO and with springs, the pirate, the dancer, the wizard and the girl.

**Not checked:** other capes and open coats; the woman running; the changed models in Blender or an engine. NeDO on a skirt of separate folds without a cape may still let a thigh through. The pirate's run joins its loop over a gap of up to 27 cm in the coat, blended over 10 frames; not looked at in motion.
Scripts and pictures: `3DStudio-trials/hair-cape/`.

### The fox that stood still (2026-12-26)

UniMate was told "An object a fox walks forward." `described` in `stages/animate/creature.py` put "An object" in place of the animal only for a fixed list of names, and the fox was not on it. Neither were wolf, bear or lion. Now everything before the verb goes, whatever the animal.

**"In place".** In the captions UniMate's makers publish, about 2,600 walks and runs are "in place" and about 300 go "forward"; the fox's own is "An object walks in place with its tail swaying". So when loops stay on the spot, a walk or run is asked for "in place". With that setting off, the wording stays "forward", so that the animal travels.

How far a foot goes back and forth in each fifth of a 5 s clip, as a share of the leg's length, lowest to highest (about 0.6 over a whole stride in Mesh2Motion's hand-made fox and horse walks; one or two seeds each):

| | "An object a fox walks forward" | "walks forward" | "walks in place" |
|---|---|---|---|
| Fox, 2 seeds | 0.04 to 0.51 | 0.31 to 0.73 | 0.52 to 0.73 |
| Dog, 2 seeds | 0.01 to 0.12 | 0.19 to 0.58 | 0.35 to 0.66 |
| Horse, 1 seed | 0.08 to 0.31 | 0.20 to 0.54 | 0.32 to 0.52 |

Over eight single takes of 2 s, the middle one stepped 0.68, 0.48 and 0.58 with "forward", and 0.75, 0.66 and 0.67 with "in place" (fox, dog, horse). Adding the tail to the wording did not help.

**Loops.** The horse's stride is not over within the first 2 s, so its walk could count as a movement that does not come back (0.55 to 0.77 of its reach; limit 0.6) and stay 2 s long. For movements that repeat the limit is now 0.9. A clip that says it ends in something else (falls, stops, sits) keeps 0.6 and gets no extra takes.

Animal motion kept from before is written again the next time Clips runs, as its wording has changed.

**Checked** through the Clips step, by eye: the fox (Walk, Look), the dog called a wolf (Walk, Run), the horse (Walk, Gallop). All loop.

**Weak spots.** The horse did not fall when told to: both such clips just ran or walked on, with the old limit too. An old job's beaver cannot walk at all, as its skeleton has no legs (15 bones on one spot).

**Not checked:** birds, snakes and the dragon through the whole step with the new wording (flying, swimming and slithering are worded as before); a walk with "Loops stay on the spot" off.
Scripts and pictures: `3DStudio-trials/fox-walk/`.

## Release test (2026-12-26)

Every step, model and export format once, on an RTX 4070 with 12 GB: the benchmark with six characters, 44 cases of single choices, the page in Chromium with real runs, faults caused on purpose, and the exports opened in Blender, three.js and Unity. What was fixed is in `CHANGELOG.md`; what was left alone is in `TODO.md`, group 10.

**Benchmark** (businessman, dancer, wizard, crossed, dog, snake) against `benchmark/baseline.json` of 2026-12-20. All six finished without a warning. The low-poly model lies nearer to the detailed one on all six. Five took 170 to 215 s longer, about 2 minutes of it for `lato2_parts`, the default since 2026-12-21.

| Torn edges | Baseline | Now | The same job with plain `lato2` |
|---|---|---|---|
| Dancer | 0.0214 | 0.0329 | 0.0199 |
| Wizard | 0.0124 | 0.0262 | not measured |
| Businessman | 0.0056 | 0.0059 | |
| Crossed arms | 0.0075 | 0.0080 | |
| Snake | 0.0124 | 0.0000 | |

So the dancer's extra torn edges come from the triangles of `lato2_parts` in the skirt. The stretched area hardly grew.

**Causes worth knowing**

- `studio run` hung because the program that follows a job asked for its state only when told of a change, and the last change can come just before the queue is idle. It now asks once a second as well.
- A robe that goes in between the boots at its hem met the rule for the pelvis (`classify` in `stages/clothes/clothfind.py`). For a run of skirt longer than half the leg, most of it has to go in, not only its end: trousers in one piece do so all the way, the robe over its lowest third. Over the 26 rigged benchmark models with legs only that wizard changed (0 to 1,783 points of cloth).
- The dog's hind legs share one joint at the hips, and one leg has a second. Shared joints are now left out leg by leg, joints in the middle for both legs together (`four_legged` in `stages/rig/beastnames.py`). Three of its four tries went from 11 to 12 right names; no other animal changed.
- The skin-coloured spots on the businessman's shoulders are painted, not projected: in UltraTex's view from above, the edges of the collar became ears.
- With a red picture for one side, a blue one for the other and a green back, the sides came out right but the back was mixed. The back picture alone coloured the back as it should. Pictures that contradict each other confuse the painter.

**Checked by hand on the page:** drag a bone, Apply, a clip from the library, the other version and back, pick a part and cut it out, each pause with accept and another try, cancel while waiting and while running, the server stopped in the middle and gone on from there.

**Not checked:** VecShape (left out on purpose), a second computer or another graphics card, Unreal and Godot themselves, and the downloads of PartLLM, GeoSAM2 and MoCapAnything from nothing in this test.
Scripts, logs and pictures: `3DStudio-trials/release-test/`.

## Skin on the shoulders (2026-12-26)

**Built.** `stages/texture/poles.py`. The graph now runs in two parts on the same ComfyUI, which keeps what it has painted:

- The first part paints the six views and bakes the four sides alone. It then renders that bake, and how well the sides saw each place, from above and below.
- `compare` looks for connected spots where the painted view and the sides differ by more than 25 (CIE Lab, averaged over a few pixels). A spot is left out as a whole if a side sees at least a quarter of it, even at a slant, and if it is at most 3 % of the model in that view.
- The second part bakes with a mask per view, for colour and for metal and roughness. `unseen.py` then colours what is left poorly seen, as before.
- A view from above or below with a picture of its own is not masked. `result.json` tells the masked share as `poles_overruled`.

**Why whole spots.** The sides see the collar's edge at a slant (median 0.004 of 1). Judged pixel by pixel, at limits that keep the top of a head, the spots stayed.

**Checked** with the same seeds before and after: the businessman in three settings, the dancer, the wizard, the man with crossed arms, the dog and the snake. The spots are gone in all three settings; of the other models at most 0.7 % of the surface changed visibly. The dog had paw pads painted on its chin, which are gone too. 3 to 9 seconds more per model. The dancer, wizard, crossed arms and snake were run with a slightly wider limit (a fifth of a spot seen instead of a quarter), which leaves out more, not less. 221 stage tests (5 new), 58 cargo tests.

**Limits.** The margin is thin: the dog's chin was seen to 26 %, two of its paws, which are right, to 22 and 24 %. The toe pads of one front paw were seen to 42 % and are blurred now. A slip that no side sees at all stays.

## Grey hair ends (2026-12-27)

**Cause.** The dancer's brown hair ended in grey-white on the back. It was painted so, not baked or lit: UltraTex gets no picture of the back and made the colour up. The first guess, pale wisps in the cut-out, was wrong: with every wisp removed, or painted solid in the hair's own brown, the same seed still gave lighter, greyish ends. With today's picture two of seven seeds (1, the default, and 5) gave clear grey-white ends.

**Built.** `stages/texture/invented.py`. The front is painted close to the picture, so it is the yardstick. For each other side, it adds up the colours that have less than 0.3 % of the front within 16 (CIE Lab). Above 2 % of a side, the views are painted again with the next seed, at most three times. The first seed within the limit is kept; if there is none, the best one, provided it is less than half as bad as the first. A side with a picture of its own is not doubted and counts as a yardstick too. The views from above and below are left to `poles.py`. `result.json` tells the share for each seed as `invented`, and the seed used as `seed`.

| Largest share on a side | |
|---|---|
| Dancer, the two grey seeds | 4.0 %, 4.0 % |
| Dancer, the five others | 0.1 to 0.5 % |
| Businessman, wizard, crossed arms, dog | 0.0 to 0.6 % |
| Snake (its belly, which is right) | 1.8 % |

**Checked** with the real step: the dancer went from 4.0 to 0.1 % with seed 2 and is brown to the tips, about 22 s longer; the businessman, dog and snake were painted once and look as before. With the limit set low on purpose, the snake was painted three times (1.8, 1.0 and 3.0 %) and went back to its first seed, with the same result. 228 stage tests (5 new), 58 cargo tests. The wizard and the man with crossed arms were only measured, on the views painted the day before. A model with drawn or photographed sides was not run on the card.

**Limits.** A made-up colour that occurs on the front as well is not found, nor a thing in the wrong place. The snake is close to the limit; another one like it may be painted three times for nothing, and then keeps its first seed. The pale stripe on the dancer's skirt is on the front too and stays.

## The mirror, completed (2026-12-26)

**Added** to `AEmotionStudio/anazurie-models` (25 files, 3.5 GB): HairDeck with Dora-VAE's shape encoder, MoCapAnything V2 with T5, GeoSAM2, the MediaPipe face models, face parsing, ICT-FaceKit Light, NeDO's checkpoint and the Mesh2Motion clips. Each folder has its licence. DINOv2 for MoCapAnything was there already, under `hi3d`.

**PartLLM** followed the same day (14 files, 9.8 GB). Its Hugging Face page names no licence, but its GitHub README releases it under Apache-2.0. The checkpoint contains Utonia, trained further, whose weights are CC BY-NC 4.0: it may be passed on with credit, and stays non-commercial here. Set up from the mirror, its 8-bit weights came out the same, value for value; with the mirror made unusable, a file came from the original page.

**Setups.** Hair, Face and the clip library now take the mirror first and the original when it fails. Two get smaller: Dora-VAE's encoder comes ready-made (0.8 GB instead of 2.2) and so does the face template (2 MB instead of 143). `make-mirror.py` can fill single folders, named after the licence texts.

**Not in the mirror**
- Programs: AutoRemesher, Hullyeah and the code from GitHub. NeDO's code brings its own checkpoint, so its setup does not use the copy.

**Checked.** All 125 files (139 with PartLLM) can be fetched without an account; every copy has the size and SHA-256 of its original; the 100 older entries are unchanged. Hair, Face, face parsing and the clips set up from nothing with the mirror, and all but Hair again with the mirror made unusable; the results are the same files. **Not checked:** Hair from the original pages after this change.

## BiRefNet-V2 for the cut-out (2026-12-27)

BiRefNet-V2 (DINOv3 ViT-L inside; the DIS5K weights, out since 2026-12-04) is `cutout.model=birefnet-v2`. `auto` takes BEN3 first, then BiRefNet-V2, then BiRefNet. `setup-birefnet-v2.sh` fetches code and weights at a fixed version and checks every file; they are in our mirror since the same day (7 files, 0.6 GB; not the ONNX versions). The code is loaded from that folder, without transformers' "trust remote code". Its makers trained these weights for research benchmarks and still advise the first BiRefNet for general use.

Same method as for BEN3 on 2026-12-19, but the old pictures were gone, so the figures cannot be compared with those. 11 of our models, three views each, on four plain backgrounds (132 pictures) and on busy photographs (33). RTX 4070.

| | BiRefNet | BEN3 | BiRefNet-V2 |
|---|---|---|---|
| Overlap with the right answer, plain | 99.4 % | 98.0 % | 99.5 % |
| Overlap, busy | 98.8 % | 97.7 % | 99.6 % |
| Median edge error, plain | 0.26 px | 0.91 px, inside | 0.23 px |
| Below 90 % overlap, busy (of 33) | 1 | 0 | 0 |
| Time per picture | 0.39 s | 0.09 s | 0.15 s |
| Peak graphics memory | 3.8 GB | 1.8 GB | 2.5 GB |

Three more models stand on a floor slab and were left out: the models differ on whether the slab belongs to the object. On 31 drawn pictures and photos BiRefNet-V2 kept the title and scraps of text on a card, which the other two removed, and left a robot's glass dome almost solid, where BEN3 makes it see-through; the clear-glass step needs that. A little white is left on a horse's mane and forelock, far less than with BiRefNet.

**In 3D**, one seed, BEN3 against BiRefNet-V2. The horse is about the same. The dog has shaggier ears, chest, belly and legs with BiRefNet-V2, closer to the picture, with a few stray spikes on its back and a pale hind foot; with BEN3 it is smoother. That dog was also turned a quarter to the side.

**Checked:** the set-up script; the cut-out step with both models by hand, with masks identical to the trial's; 228 Python tests, 58 Rust tests and the page's type check. **Not checked:** BiRefNet-V2 picked in the page or through `studio run` (its licence has to be accepted by a person first), the glass step with it, the lite version, and BiRefNet-V2 in place of BiRefNet in Four views, Texture and Direct3D-V3.

## Wings held up (2026-12-27)

The library's dragon Fly Flap barely moved the wings of the film's dragon. In the clip itself the wing bones turn 106 to 175 degrees from its first frame; on the model at most 5.

**Cause**, in `beasts.body`. The tail lies on the ground with its tip curled aside, so its end passed for a foot. The end furthest back that was left was a wing's, which became the tail and followed the clip's tail. The other wing rises more than half its reach, and was left out as an ear.

**Built**, in `stages/animate/beasts.py`
- When the tail found is a line that goes aside, an end is looked for that keeps to the middle for half its way and goes back further than down, on the ground or not.
- A branch that rises steeply is still a wing when it reaches far out to the side and there is one on the other side too (`raised`).
- The clip's wings are level at rest and these stand up about 45 degrees. With the clip's turns alone they crossed above the back. They are first lowered by 0.75 of the difference (`LEVEL`). Share of the wings past the middle in the worst frame: 33 % at 0, 23 % at 0.25, 9 % at 0.5, 5 % at 0.75, 9 % at 1, where they cross under the belly.
- Both raised wings follow the same bones of the clip, and a finger that starts beside the next joint turns with that joint; left to the springs, it tore a flap of skin loose.
- With raised wings, legs are matched from the thigh down. Otherwise the thighs followed the clip's still hip bones, and the hind stride fell from 0.40 to 0.22 of the hips' height.

| Dragon | Before | After | Clip |
|---|---|---|---|
| Fly Flap, largest turn of a wing bone | 5 degrees | 175 | 175 |
| Fly Flap, torn edges, worst frame | 0.1 % | 1.3 % | |
| Walk, hind stride (of the hips' height) | 0.40 / 0.36 | 0.38 / 0.33 | 0.42 / 0.40 |
| Walk, front stride | 0.29 / 0.39 | 0.74 / 0.60 | 0.69 |

**Checked.** The real step on a copy of the job, all three clips looked at in frames from the front and the side. All animal clips on every rig in `benchmark/runs` and `jobs`, and the eight library skeletons taken apart, with the code before and after: only this dragon differs. 231 stage tests (3 new).

**Limits.** At the bottom of the beat a wing tip still passes close to, or a little into, a front leg. The new rules only act on wings held up in a pair, and on a tail when a wing was taken for it; a wingless animal whose tail lies curled on the ground may still have it read as a leg.

## Without ComfyUI (2026-12-28)

**Built.** Every step that ran on the private ComfyUI (v0.48.2) now runs its models in a program of its own. The networks and mesh tools are in `stages/native`, the way through each model in `stages/*lib.py`. Two models keep their own code outside the repository because of their licences, fetched at the same pinned commits as before: Hi3D (`native/hi3d.py` lends it the few names it asks of ComfyUI) and HY-Motion. `install.sh` installs and starts Anazurie with one command.

**Compared**, old route against new, before the kernels [below](#our-own-kernels-and-what-a-review-found-2026-12-28), same input and seed, RTX 4070. One character per line unless it says otherwise, so these are samples, not averages. Card: graphics memory added, but for the drawing models, where it is the peak.

| Step | Seconds, old | New | Card, old | New |
|---|---|---|---|---|
| Picture, klein 4B | 29 | 16 | 8.7 GB | 5.9 GB |
| Picture, Qwen-Image 2.1 | 61 | 24 | 9.3 GB | 7.7 GB |
| Picture, MOSS-Image | 55 | 72 | 10.0 GB | 6.3 GB |
| Neutral pose, klein / Qwen | 35 / 40 | 29 / 38 | 9.2 / 9.8 GB | 7.6 / 8.7 GB |
| Detail reference, klein / Qwen | 25 / 57 | 26 / 52 | 9.3 / 8.9 GB | 8.1 / 8.9 GB |
| Four views, klein / Qwen | 48 / 112 | 65 / 95 | 9.1 / 9.2 GB | 7.7 / 9.4 GB |
| Rough shape, TRELLIS.2 | 47 | 84 | 9.0 GB | 3.3 GB |
| Rough shape, Pixal3D | 94 | 105 | 9.2 GB | 5.1 GB |
| Hi3D at 1536 | 269 | 332 | 8.9 GB | 5.4 GB |
| Texture, UltraTex, views of 1024 (princess) | 122 | 167 | 9.9 GB | 9.8 GB |
| Texture, UltraTex, 1536 (fox) | 171 | 250 | 10.5 GB | 10.0 GB |
| Texture, UltraTex, 2048 (fox) | 227 | 457 | 9.9 GB | 10.3 GB |
| Texture, TRELLIS.2 (fox / frog) | 109 / 173 | 107 / 116 | 10.3 GB | 4.1 to 6.0 GB |
| Skeleton, four tries (witch / robot / dragon) | 42 / 27 / 47 | 36 / 24 / 51 | 2.3 to 2.5 GB | 2.3 to 2.9 GB |
| HY-Motion, two clips of 5 s, model only | 167 | 62 | not measured | 5.3 GB |

**How close.** The mesh tools give the same result, or one within rounding. Given ComfyUI's state at each step, TRELLIS.2 and Pixal3D make the same cells, points and faces. Run whole, tiny differences in rounding grow, and the same seed gives another sample: the pictures differ by 24 to 44 dB with the same composition (one sheet of four views 17 dB, with two figures shifted), a TRELLIS.2 or Pixal3D shape lies 0.45 % of the model's size from the old one on average, and 30 of 80 skeletons have other bones. By the Skeleton step's own measure, those 80 are as good as the old ones (mean penalty 0.493 against 0.514). HY-Motion's clips stay within 0.8 cm.

**Why slower.** ComfyUI uses compiled kernels (comfy-kitchen) for 8-bit products, sparse attention and closing a mesh. Closing the rough shape takes 28 s in PyTorch against 3. UltraTex painted with full attention; our first sparse attention, without a kernel, was slower still. Against ComfyUI with full attention the colours agree to 37 to 42 dB.

**TRELLIS.2 textures.** The old route's files carried material factors of 0.22 for colour, 0 for metallic and 0.5 for roughness, which made those models too dark and never metallic. The new files have 1, 1 and 1.

**Limits.** On the frog, Pixal3D's colours came out weaker than before at one seed, blotchy on the cape; it looks like another sample, not a fault, but few characters were tried. Painting an old job again with TRELLIS.2 can put colours from the other side on thin parts. The 2048 view resolution leaves white patches on the fox's tail in both routes.

**Not checked.** UltraTex with texture sizes other than 4096 and 8192; Qwen-Image's base model with the Turbo LoRA; cards other than the RTX 4070.

### Our own kernels, and what a review found (2026-12-28)

**Kernels.** `stages/native/kernels.py` has two, written in Triton, which comes with PyTorch: products of 8-bit whole numbers, rounded as ComfyUI rounds them, and attention for 12,288 tokens or more, after Sol-Attn. There a block of 64 tokens looks closely at a quarter of the others and at the rest in sum. Without Triton, without a C compiler or on a card older than the RTX 30 series PyTorch does the work as before, only slower. Compiling takes 5 s the first time and 1.4 s in later runs.

| Whole step, seconds | ComfyUI | Before the kernels | With them |
|---|---|---|---|
| UltraTex, views of 1024 (princess) | 122 | 167 | 136 |
| UltraTex, 1536 (fox) | 171 | 250 | 185 |
| UltraTex, 2048 (fox) | 227 | 457 | 275 |
| Rough shape, TRELLIS.2 (fox) | 47 | 83 | 65 |
| Rough shape, Pixal3D (frog) | 94 | 95 | 70 |
| Picture, MOSS-Image | 55 | 60 | 58 |
| Picture, Qwen-Image | 61 | 25 | 26 |
| Hi3D at 1536 (fox) | 269 | 332 | 314 |

One run each. Runs of the same step differed by up to a tenth from hour to hour, which is why some of the middle figures are not those of the table above. Hi3D at 1024 took 97 s for the detail pass.

**How close.** Against the old route the princess's colours went from 32.5 to 37.5 dB; against ComfyUI with full attention from 41.7 to 36.8, about as far as the old route itself (34.5). The fox at 1536 is mixed: colour 29.4 to 27.1 dB, metallic 21.2 to 22.2. The shapes are as near to ComfyUI's as before. The same seed gives slightly different results with and without the kernels.

**Two reviewers** read the branch and ran steps on copies of jobs. Repaired:
- UltraTex with a texture of 8192 ran out of graphics memory in the last bake. The bake now lets go of its work before it fills the gaps, and fills them in parts. The whole step, with views of 768: 169 s, card at most 10.4 GB with 1.2 GB of that in use by the desktop. The result is the same number for number at smaller sizes.
- `install.sh` took an Anazurie from before it for something else, and failed with a folder named from where one stands (`ANAZURIE_DIR=Anazurie`).
- uv older than 0.5 was accepted, though it does not find our PyTorch. Corepack's stand-in for pnpm made the start wait for ever for an answer to a question nobody saw.
- The setup scripts did not find the uv that `install.sh` fetched when they were run by hand.
- LATO.2's setup never looked at its links again, so dead ones stayed dead.
- The model folder of a ComfyUI elsewhere was forgotten. It is kept in `models/.comfy-models` now, and taken over from the old file.
- The space needed left out the environments of HairDeck and NeDO (12 GB) and setups that broke off. Best quality takes up to about 150 GB, the Commercial set about 95.
- BiRefNet and VecShape counted as downloaded with only their folder there.
- The link with the session key was among the browser's arguments, which every user of the computer can read. The browser gets a key of its own now, that works once; tried with Chromium and Firefox.
- The page was not rebuilt when only a library or a picture changed.

**Not checked.** UltraTex at 8192 with views of 1024 or more; an update from the real repository.
