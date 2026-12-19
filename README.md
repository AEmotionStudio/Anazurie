<p align="center"><img src="docs/img/anazurie-logo.svg" alt="Anazurie" width="560"></p>

# Anazurie

Anazurie (an-AZH-uh-ree) turns a photo into a textured 3D model on your own machine, and on from there to a rigged, animated game character. Drop a photo in the browser page, wait about six minutes, and download a GLB with colour, metallic, roughness and normal maps. With the **Animated character** preset the job goes on for about five more minutes: a low-poly mesh, UVs, baked textures, a skeleton with skin weights, and idle, walk and run clips, exported as GLB or FBX or as a package for Godot, Unity or Unreal.

Geometry comes from TRELLIS.2 (rough shape) and Direct3D-V3 (detail), with VecShape as a second rough-shape model and Hi3D as an optional second detail model. Texture comes from UltraTex. The game mesh comes from LATO.2, the rig from SkinTokens and the motion from HY-Motion 1.0; the UV unwrap, texture baking, motion fitting and the GLB and FBX writers are Anazurie's own. Everything runs locally; the page is served to this machine only, and no step needs Blender.

The character stages are new and have been measured on two characters only; [CHANGELOG.md](CHANGELOG.md) says what changed and [docs/build-plan.md](docs/build-plan.md) what was and was not checked.

Built and measured on Linux with an RTX 4070 (12 GB), 32 GB RAM and swap. It needs about 10 GB of free graphics memory while a job runs.

## Start

```sh
scripts/studio.sh
```

This builds anything that is out of date, then shows the start-up screen and a link such as `http://127.0.0.1:7860/?token=…`. Open it in a browser. The link carries a one-session key; without it the server refuses requests. Stop with Ctrl-C.

The start-up screen reports the machine (system, CPU, memory, graphics card and its free memory, free disk), the settings in use (memory cap, any `STUDIO_*` variables), each stage with the models it needs and whether they are installed (a missing one names the setup script that fetches it), the jobs on disk, and warnings, for example too little free graphics memory for a job. After that, the terminal keeps a line for each event (a stage started, finished, failed with the path of its log, a job waiting for a check) under a status area that shows the running job's stage, progress and time, with the graphics card, memory and disk below it. `scripts/studio.sh run` shows the same.

Colour is used only in a terminal. Set `NO_COLOR=1` or pass `--color never` to turn it off; piped output is always plain.

In the page:

1. Drop one or more photos on the left. Each photo becomes one model, and a preview shows which picture was picked. Or choose **From a description** and say what to make: a picture is drawn from the words first, and the model is built from that.
2. Optionally change settings, then press **Make model**.
3. Watch the job on the right. When it is done, the model shows in the middle.
4. Use the buttons above the viewer to switch between the final model, the textured model without its normal map, the prepared mesh, the full-detail mesh, the rough shape, the detail reference and the photo. Download links are under the viewer.

Best photos: one object, seen from the front, in flat even light. Shadows and highlights in the photo are painted onto the model.

### Useful options in the page

- **Preset** fills in the settings for a common goal. Low-poly makes a 20,000-triangle model with a 2K texture; Max detail turns Enhance on and makes a one-million-triangle model with a 4K normal map; Game character adds the low-poly game mesh with its textures and a rig; Animated character adds motion clips to that. Settings can still be changed after picking one.
- **Check the cut-out and the rough shape before going on** stops the job twice: after a few seconds, to show how the object was cut out of the photo, and after about a minute, to show the rough shape before the slow detail pass. Set **Rough shapes to try** (Geometry settings) to 2–4 to get several shapes to choose from; the one on screen when you press the button is the one used. Each extra shape adds about a minute and a half.
- **From a description** draws a picture with Qwen-Image 2.1 (about 30 seconds) and builds the model from it. Say what the object is, what it is made of and its colours; one object works best. Tick the check box to see the picture first: **Looks right, continue** goes on, **Try another picture** draws a new one. **Frame it for 3D** (Picture from text settings, on by default) adds to your words that the picture should show one whole object from the front on plain white in even light, which is what the later stages build best from. Uses the Qwen-Image 2.1 files listed for Enhance.
- **A photo with a transparent background** is used as it is: your own cut-out replaces the automatic one.
- **Enhance** (off by default) first turns the photo into a normal map, and the detail pass follows that instead of the photo. It gives crisper surface detail and adds about a minute. It can change small features such as eyes; look at **Detail reference** to see what it made.
- **Rough-shape model** (Geometry settings) switches the rough shape from TRELLIS.2 to VecShape. TRELLIS.2, the default, takes about a minute against two, gives a cleaner shape with no tears, and is the better choice for most pictures. It may turn the object to face its own way rather than the photo's, and it needs the cut-out stage left on (or a photo with a transparent background). VecShape is the model Direct3D-V3 was published with and works without a cut-out.
- **Turnaround** (off by default) draws the object from the front, left, back and right with Qwen-Image 2.1 (about a minute and a half), and **Rough-shape model: Pixal3D** (Geometry settings) builds the rough shape from those four views instead of the photo alone. Choosing Pixal3D in the page switches Turnaround on for you, and the page warns when only one of the two is on; on the command line, set both. Worth trying when TRELLIS.2 gets the sides or back of a character wrong; on flat or thin objects the drawn side views are often wrong, and then so is the shape. Tick the check box to see the four views first: **Draw another turnaround** tries a new seed. Needs `scripts/setup-pixal3d.sh` run once.
- **Detail model** (Geometry settings) switches the detail pass from Direct3D-V3 to Hi3D v1.0. Both build on the same rough shape, so it is a second opinion when the first result is not what you wanted: tick the rough-shape check, or use **Run again from here** on Geometry. Hi3D needs `scripts/setup-hi3d.sh` run once. At the default 1024 it takes about two minutes; at 1536, about five.
- **Make a low-poly mesh** (Low-poly mesh settings, or the **Game character** preset) rebuilds the prepared mesh as a light game mesh with LATO.2: about 4,000 vertices and 8,000 triangles by default, 5,000 vertices at most, closed and in one piece where the model is. It appears as **Low-poly** above the viewer; use Wireframe to see the layout. Needs `scripts/setup-retopo.sh` run once, takes about a minute and about 6.5 GB of graphics memory.
- **Low-poly UVs** follows by itself whenever a low-poly mesh was made: it lays the mesh out flat in a few large islands, all at the same texel density, on the CPU in 10 to 30 seconds (up to a minute and a half on some meshes). **Low-poly UVs** above the viewer shows the mesh with a checker pattern, and **UV layout** the islands. The method can be switched to xatlas under Low-poly UVs.
- **Low-poly textures** follows the UVs: the low-poly mesh gets the detailed model's colour, surface detail (as a normal map), metallic and roughness, plus an ambient occlusion map, all at 2048 by default. It takes about a minute on the CPU and needs no graphics memory. **Game model** above the viewer shows the result, and **Detailed vs game model** shows the two side by side under the same light.
- **Rig the model** (Rig settings, or the **Game character** preset) gives the game model a skeleton and skin weights with SkinTokens. It makes four tries with different seeds, a few seconds each, measures how each one bends and keeps the best, then tidies its weights. A two-legged character gets Mixamo bone names by default; other shapes, such as a four-legged animal, get a skeleton too, but the names then mean little. **Skeleton** and **Pose test** above the viewer show the result; the pose test marks in red the faces that tore when the model was bent. Needs `scripts/setup-rig.sh` run once, takes about 25 seconds and about 2.2 GB of graphics memory.
- **Animate the model** (Animate settings, or the **Animated character** preset) writes motion clips from lines of text and fits them to the rigged model. In **Clips**, write one clip per part between semicolons, as `Name: what the person does`; the default is an idle, a walk and a run. The motion comes from HY-Motion 1.0, which only knows how people move, so this works for two-legged characters and is skipped for anything else. Where a motion repeats, the stage keeps one stretch of it and closes it into a loop that stays on the spot; feet that stand on the ground are held still. **Animated** above the viewer plays the clips (pick one in the corner of the view; **Bones** draws the skeleton), and **Clips** shows six moments of each. Needs `scripts/setup-animate.sh` run once (15 GB), takes about 40 seconds a clip plus 20 to start, about 5.5 GB of graphics memory and about 17 GB of system memory. HY-Motion's licence does not allow use in the EU, the UK or South Korea; read it before using the clips.
- **Optional extras** take your own clay render or normal map, or your own rough mesh (GLB, OBJ or PLY). A rough mesh of your own skips the rough-shape model. They also take photos of the back, sides, top and bottom for the texture; without them the unseen sides are made up from the front photo.
- **Other formats** (under the viewer, on a finished job) writes the model for use elsewhere. **Model** picks which one: the most finished the job has (animated, else rigged, else the game model, else the detailed model), the game model, or the detailed model. **Height** is how tall it is in FBX, GLB and the engine packages, where it stands on the floor.
  - **OBJ**: OBJ, MTL and separate texture files in a zip, at the pipeline's own size.
  - **FBX**: binary FBX with the colour and normal pictures embedded and, when the model has them, its skeleton, skin weights and animation clips. Anazurie writes it itself; Blender is not needed. FBX has no place for metallic and roughness, so use GLB or an engine package when those matter.
  - **GLB**: the same model as a GLB in metres.
  - **Godot**, **Unity**, **Unreal**: a zip for that engine with a note on importing. Godot gets a GLB whose repeating clips are named so that Godot loops them. Unity gets an FBX with metallic and smoothness in one picture and occlusion in another. Unreal gets an FBX with Unreal's bone names under a root bone, an occlusion-roughness-metallic picture and a normal map with green flipped.
  - **STL**, **3MF**: the shape only, for 3D printing, from the full-detail mesh, 100 mm on the longest side, standing upright.
- **Soft / Side / Front light**, **Picture** and **Turntable** sit above the viewer. Picture downloads the current view as a PNG with a transparent background; Turntable records one full turn as a WebM video.
- **Free space** (top of the job list, or per job) deletes the full-detail and rough meshes of finished jobs, which are most of a job's size. The finished model stays. Re-baking or exporting print files in full detail afterwards needs Geometry run again.
- **Rename** on a job card changes its name.
- **Run again from here** and **…with a new seed** on each stage row redo that stage and the ones after it, keeping earlier results.

## Command line

The command is called `studio`; `scripts/studio.sh` builds it when needed and passes on whatever follows.

```sh
scripts/studio.sh run photo.png                       # one model, wait for it
scripts/studio.sh run photo.png --review              # stop at the cut-out, then at the rough shape
scripts/studio.sh continue <job>                      # go on after a check
scripts/studio.sh run --prompt "a carved wooden owl" --review   # from a description: stop at the picture first
scripts/studio.sh rerun <job> --from concept --set concept.seed=7 # draw another picture
scripts/studio.sh run photo.png --review --set geometry.candidates=3
scripts/studio.sh continue <job> --set geometry.pick=2   # use the second rough shape
scripts/studio.sh run photo.png --view-back back.png --view-left left.png
scripts/studio.sh rerun <job> --from export --set export.formats=obj,fbx,stl,3mf
scripts/studio.sh rerun <job> --from export --set export.formats=godot,unity,unreal --set export.height_m=1.2
scripts/studio.sh slim [<job>]                        # free space on one job, or all
scripts/studio.sh rerun <job> --from texture --set texture.seed=7
scripts/studio.sh run photo.png --set enhance.enabled=true
scripts/studio.sh run photo.png --clay-image clay.png --coarse-mesh rough.glb
scripts/studio.sh run photo.png --preset low-poly
scripts/studio.sh run photo.png --preset game-character          # also make a LATO.2 low-poly mesh
scripts/studio.sh rerun <job> --from retopo --set retopo.enabled=true --set retopo.vertex_count=5000
scripts/studio.sh rerun <job> --from unwrap --set unwrap.max_stretch=2.0   # fewer, larger UV islands
scripts/studio.sh rerun <job> --from lowbake --set lowbake.size=4096       # larger maps for the game model
scripts/studio.sh rerun <job> --from rig --set rig.enabled=true --set rig.tries=8   # rig the game model, trying eight seeds
scripts/studio.sh rerun <job> --from animate --set animate.enabled=true --set "animate.clips=Wave: A person waves with the right hand"   # animate the rigged model
scripts/studio.sh run photo.png --set geometry.detail_model=hi3d   # Hi3D for the detail pass
scripts/studio.sh run photo.png --set geometry.rough_model=vecshape # VecShape for the rough shape
scripts/studio.sh stages                              # every stage and setting
scripts/studio.sh presets                             # every preset and what it changes
scripts/studio.sh serve --port 7861
```

Results land in `jobs/<job>/`: `bake/final.glb` is the finished model, `texture/textured.glb` the same without the normal map, `geometry/mesh.glb` the full-detail mesh (about 4 million triangles, no texture), and `logs/` holds one log per stage.

## How it is put together

A job passes through fourteen stages, one at a time. Each stage is a separate program in its own folder with its own Python environment, so they cannot break each other.

| Stage | Folder | What it does | Typical time |
|---|---|---|---|
| Picture from text (optional) | `stages/concept` | Draws a picture from a description, with Qwen-Image 2.1 | about 30 s |
| Cut-out | `stages/cutout` | Removes the photo's background once, for every later stage | 8 s |
| Enhance (optional) | `stages/enhance` | Photo → normal map or clay render, with Qwen-Image 2.1 | 50–80 s |
| Turnaround (optional) | `stages/turnaround` | Front, left, back and right views for the Pixal3D rough shape, with Qwen-Image 2.1 | about 90 s |
| Geometry | `stages/geometry` | TRELLIS.2 (or Pixal3D, or VecShape) rough mesh, then Direct3D-V3 (or Hi3D) detail | 4–5 min |
| Mesh preparation | `stages/bridge` | Weld, reduce to 300k faces, drop loose bits, normalise size | 5–10 s |
| Texture | `stages/texture` | UV unwrap on the GPU, UltraTex painting, PBR maps | 75–90 s |
| Detail bake | `stages/bake` | Normal map from the full-detail mesh, on the CPU | about 10 s |
| Low-poly mesh (optional) | `stages/retopo` | LATO.2 rebuilds the prepared mesh as a game mesh of up to 5,000 vertices | about 1 min |
| Low-poly UVs | `stages/unwrap` | UV islands for the low-poly mesh: our own seams and flattening, packed into one square; skipped when there is no low-poly mesh | 10–30 s |
| Low-poly textures | `stages/lowbake` | Colour, normal, and occlusion-roughness-metallic maps for the low-poly mesh, taken from the textured model; skipped when there is no low-poly mesh | about 1 min |
| Rig | `stages/rig` | A skeleton and skin weights for the game model, from SkinTokens; the best of several tries. Off unless asked for | about 25 s |
| Animate | `stages/animate` | Motion clips from text (HY-Motion 1.0), fitted to the rig, looped and with feet held on the ground. Off unless asked for | about 140 s for three clips |
| Export (optional) | `stages/export` | OBJ, FBX and GLB with skeleton and clips, packages for Godot, Unity and Unreal, STL, 3MF | 3 s; about 15 s with print files |

Other folders:

- `app/server` — the Rust program (`studio`): job queue, stage runner, local web server.
- `app/ui` — the browser page (Svelte, TypeScript, Three.js).
- `scripts/` — setup scripts, the launcher, and `capped.sh`, which runs every stage under a memory limit so a runaway stage is stopped without taking the desktop down.
- `models/` — downloaded weights (about 45 GB, and about 21 GB more with the three character stages). `jobs/` — one folder per job. Neither is tracked by git.
- `docs/img/anazurie-logo.svg` and `docs/img/anazurie-mark.svg` — the logo, with and without the name; `scripts/make-logo.py` draws both.
- `docs/build-plan.md` — the build log: decisions, measurements and open items.
- `docs/model-catalogue.md` — the models and tools considered for each step, with licences.
- `CHANGELOG.md` — what changed, newest first.

Meshes passed between stages are GLB, Y up, front facing +Z.

### Presets

Presets live in `stages/presets.toml`. Each lists only the settings it changes. The server checks every value against the stage manifests when it starts, so a preset cannot drift out of step with a stage unnoticed.

### Adding or changing a stage

A stage is a folder under `stages/` with a `stage.toml` and a program that accepts `--job <job folder>`. The manifest lists its command, inputs, outputs and settings; the page builds its settings forms from it, so a new setting needs no UI work. The program reads `<job>/<stage>/params.json`, writes into `<job>/<stage>/`, prints one JSON progress line per update, and writes `result.json` when it succeeds. `stages/stagelib.py` has the helpers; the existing stages are the examples to copy.

## Setting up on a new machine

Needs: an NVIDIA card with 12 GB, the CUDA toolkit (`nvcc`), `uv`, a Rust toolchain, Node with `pnpm`, and about 60 GB of disk.

```sh
scripts/setup-geometry.sh          # builds CUDA extensions; slow the first time
stages/geometry/.venv/bin/python scripts/convert-dinov3.py
scripts/setup-bridge.sh
scripts/setup-texture.sh --models  # private ComfyUI + UltraTex weights
scripts/setup-trellis.sh           # TRELLIS.2 weights, 7.6 GB
scripts/studio.sh
```

The geometry weights (about 30 GB) download on the first job.

Hi3D is optional and set up separately, after the texture stage:

```sh
scripts/setup-hi3d.sh --drop-source   # about ten minutes, mostly downloading
```

Pixal3D, the rough-shape model for jobs with a turnaround, is optional too, after TRELLIS.2:

```sh
scripts/setup-pixal3d.sh   # 6.8 GB: the INT8 multi-view model and DINOv3 with its NAF upsampler
```

The low-poly mesh stage is optional too, and has its own environment:

```sh
scripts/setup-retopo.sh   # about 12 GB: PyTorch 2.8 environment, LATO.2 weights (3.6 GB), DINOv2 (1.1 GB)
scripts/setup-rig.sh      # 1 GB: SkinTokens weights and its node pack, run on the texture stage's ComfyUI
scripts/setup-animate.sh  # 15 GB: HY-Motion 1.0, its text model and node pack, with their own Python environment
```

Nothing is compiled. LATO.2's code and the `sakalond/ComfyUI-LATO2` runners that start it are kept in `stages/retopo/vendor` at pinned commits; the runners replace LATO.2's compiled extensions with plain Python and rebuild its faces into one closed surface. Weights go to `models/lato2`.

Hi3D runs on the private ComfyUI described below, through the `Aero-Ex/ComfyUI-Hi3D` node pack, which is kept in `stages/geometry/vendor/comfy_nodes` at a pinned commit. The script downloads the official weights (7.7 GB), turns them into one INT8 file (4.3 GB, under a minute on the graphics card) and, with `--drop-source`, deletes the download. Two image encoders add 3 GB.

TRELLIS.2 runs on the same private ComfyUI with ComfyUI's own nodes, so `scripts/setup-trellis.sh` only fetches weights: the INT8 model (5.3 GB), its shape decoder (1.1 GB) and the DINOv3 ViT-L image encoder (1.2 GB). It needs about 10 GB of free graphics memory while it runs.

Enhance needs four Qwen-Image 2.1 files from `Comfy-Org/Qwen-Image-2.1`: the INT8 diffusion model (Turbo, or base plus the Turbo LoRA), `qwen3vl_8b_int8_convrot`, and the VAE. The stage says which file is missing and where to put it.

### The other ComfyUI

The texture, enhance, concept and turnaround stages, and Hi3D, TRELLIS.2 and Pixal3D in the geometry stage, run a private, headless ComfyUI in `stages/texture/ComfyUI`, started for each job and stopped after it. If you have a main ComfyUI at `~/ComfyUI`, its `models/` folder is read so weights are not downloaded twice. Nothing is ever written there.

## When something goes wrong

- **"another program is using the graphics card"** — a stage checks for about 9.5 GB of free graphics memory before it starts. Close the other program (a second ComfyUI, a game, a local LLM) and use **Run again from here**. If another program takes the card while a stage is running, that stage fails with an out-of-memory message; the fix is the same.
- **Dents or dark specks on thin parts of a low-poly model** (a sword blade, for example) — 20,000 triangles is too few for that part. Raise **Triangles** under Mesh preparation and use **Run again from here**.
- **Loose fragments or a wrong shape** — run Geometry again with a new seed, or turn on the rough-shape check and retry until the shape is right.
- **Dark or streaky texture** — run Texture again with a new seed. It takes about 80 seconds and keeps the mesh.
- **A stage was stopped for using too much memory** — the limit is 20 GB of RAM plus 4 GB of swap per stage. Raise it with `STUDIO_MEM_MAX=24G scripts/studio.sh` if the machine has room.
- **"Anazurie is already running here"** — only one copy runs jobs at a time. Use the page that is already open, or stop the other one (Ctrl-C in its terminal) first.
- **"the full-detail mesh is gone"** — Free space removed it. Use **Run again from here** on Geometry to rebuild it.
- **The page says "Open the link printed in the terminal…"** — open the full link the server printed, including `?token=…`. A new key is made each time the server starts.

Each stage's full output is in `jobs/<job>/logs/<stage>.log`.

## Licences

**Anazurie** is free software under the [GNU General Public License, version 3](LICENSE). You may use, change, share and sell it; if you pass on a copy, changed or not, you pass on its source under the same licence. The models you make with it are yours as far as Anazurie is concerned. [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) lists the work of others it includes or downloads.

**The models are not part of Anazurie.** The setup scripts and first job download them, and each has its own terms, which you accept by using it. **The standard pipeline is not cleared for commercial use as it stands:** the texture stage, which every normal job runs, uses FLUX.2 klein, and its licence allows non-commercial use only.

| Model | Used for | Licence | Worth knowing |
|---|---|---|---|
| [FLUX.2 klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), with the [UltraTex](https://huggingface.co/Comfy-Org/UltraTex) add-ons | Texture: every normal job | FLUX Non-Commercial License | The model may only be used non-commercially; paid work needs a licence from Black Forest Labs. The licence lets you use the results for any purpose, but not to train a competing model, and asks for content filtering or a review of results before they are shared. |
| [DINOv3](https://github.com/facebookresearch/dinov3) | Geometry (TRELLIS.2, Pixal3D and Direct3D-V3 read the picture with it) | DINOv3 License | Meta's own terms. |
| [TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) | Rough shape (default) | MIT | |
| [Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3-1.1) | Detail (default) | MIT | |
| [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | Cut-out | MIT | |
| [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Optional: From a description, Enhance, Turnaround | Qwen Research License | Research or evaluation only; commercial use needs a licence from Qwen. |
| [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) | Optional rough shape | MIT | Needs Turnaround, so Qwen-Image 2.1 as well. |
| [VecShape](https://github.com/DreamTechAI/VecShape) | Optional rough shape | MIT, with parts under Tencent's FlashVDM licence | The Tencent parts are not licensed for the EU, the UK or South Korea. The code is installed with the geometry stage but runs only when chosen. |
| [Hi3D 1.0](https://huggingface.co/hi3d-official/Hi3Dv1.0) | Optional detail | Hi3D Open License 1.0 | A commercial product must show "Powered by Hi3D 1.0"; above 200,000 monthly users or USD 1,000,000 monthly revenue it needs a separate licence. |
| [LATO.2](https://github.com/LoHhhha/LATO.2) and [DINOv2](https://github.com/facebookresearch/dinov2) | Optional low-poly mesh | MIT; Apache-2.0 | |
| [SkinTokens](https://huggingface.co/VAST-AI/SkinTokens) | Optional rig | MIT | |
| [HY-Motion 1.0](https://huggingface.co/tencent/HY-Motion-1.0) | Optional animation | Tencent HY-Motion Community License | Neither the model nor the clips it makes may be used in the EU, the UK or South Korea. |

Read on 2026-12-19. This is a summary, not legal advice; the licences themselves are what counts, and they can change.
