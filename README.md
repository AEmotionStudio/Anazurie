<div align="center">

<img src="docs/img/anazurie-mark.svg" alt="" width="120">

# Anazurie

**Photo to animated 3D character, on your own computer.**

[![Licence: GPL-3.0](https://img.shields.io/badge/License-GPLv3-red?style=for-the-badge)](LICENSE)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux-blue?style=for-the-badge&logo=linux&logoColor=white)](#what-you-need)
[![Graphics card: NVIDIA RTX](https://img.shields.io/badge/GPU-NVIDIA_RTX-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#what-you-need)
[![Models: GLB, FBX, OBJ, STL, 3MF](https://img.shields.io/badge/Models-GLB_·_FBX_·_OBJ_·_STL_·_3MF-4f9cf5?style=for-the-badge)](docs/guide.md#other-file-formats)
[![Runs locally](https://img.shields.io/badge/Runs-100%25_locally-brightgreen?style=for-the-badge)](#start)
[![Server: Rust](https://img.shields.io/badge/Server-Rust-555555?style=for-the-badge&logo=rust&logoColor=white)](app/server)
[![Page: Svelte](https://img.shields.io/badge/Page-Svelte-FF3E00?style=for-the-badge&logo=svelte&logoColor=white)](app/ui)

[![Tests](https://img.shields.io/github/actions/workflow/status/AEmotionStudio/Anazurie/tests.yml?branch=main&style=for-the-badge&label=Tests)](https://github.com/AEmotionStudio/Anazurie/actions/workflows/tests.yml)
[![Last commit](https://img.shields.io/github/last-commit/AEmotionStudio/Anazurie?style=for-the-badge&label=Last%20Update&color=orange)](https://github.com/AEmotionStudio/Anazurie/commits)
[![Activity](https://img.shields.io/github/commit-activity/m/AEmotionStudio/Anazurie?style=for-the-badge&label=Activity&color=yellow)](https://github.com/AEmotionStudio/Anazurie/commits)

[![Discord](https://img.shields.io/badge/Discord-Join_us-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/UzC9353mfp)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support_the_work-F16061?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/aemotionstudio)

<!-- The pictures and films shown here live in the "README media" release, tag assets-v1, so the repository stays small.
     To replace one: gh release upload assets-v1 FILE --clobber -->

[![Watch the film: a drawn fox becomes a 3D model, gets a skeleton and walks; a beaver dances, a dragon flies, and the whole cast moves together](https://github.com/AEmotionStudio/Anazurie/releases/download/assets-v1/anazurie-showcase.webp)](https://github.com/AEmotionStudio/Anazurie/releases/download/assets-v1/anazurie-showcase.mp4)

[▶ Watch the film with sound](https://github.com/AEmotionStudio/Anazurie/releases/download/assets-v1/anazurie-showcase.mp4)
<!-- When the film is on YouTube, put its address here and take this comment away: • [on YouTube](https://youtu.be/...) -->

*Every character in it was made with Anazurie, with the Best quality models, and none was touched up.*

[What it makes](#what-it-makes) • [The page](#the-page) • [What you need](#what-you-need) • [Start](#start) • [Models and licences](#models-and-what-you-may-do-with-the-results) • [Guide](docs/guide.md)

</div>

---

Drop in a picture, or describe a character, and get a 3D model that is ready for a game: textured, light enough to run in real time, with a skeleton and moving. Take it to Blender, the web, a game engine or a 3D printer. Nothing leaves your computer.

![Eight characters, each beside the picture it was made from: a fox, an elf, a beaver in a Hawaiian shirt, a robot, a frog astronaut, a knight, a tiger and a dragon](https://github.com/AEmotionStudio/Anazurie/releases/download/assets-v1/anazurie-results.jpg)

*Each made from the one picture beside it, as it came out, and picked from a larger set of tries. They have 8,000 to 10,000 triangles. The pictures were drawn from a description by MOSS-Image, which you can add to any choice of models; the sides a picture does not show are the models' guess.*

**This is an early version**, built and tested on one computer with an RTX 4070. Its sister [Selenarie](https://github.com/AEmotionStudio/Selenarie) turns photos into Gaussian splats.

**The name** is from *azurite*, a deep blue crystal that painters ground into pigment, and *menagerie*, a collection of animals and other curious creatures. Say it an-AZH-uh-ree. The logo is an A cut from that crystal.

## What it makes

| | What you get | More |
|---|---|---|
| **Models** | a textured 3D model of nearly anything, from a photo or a description, with up to a million triangles or as few as you like | [Starting a job](docs/guide.md#starting-a-job) |
| **Game characters** | a low-poly mesh with UVs, baked textures, a skeleton and skin weights | [Game characters](docs/guide.md#game-characters) |
| **Movement** | clips from a sentence, from a video, from 334 ready ones or from your own files | [Clips](docs/guide.md#clips-from-words) |
| **Animals and creatures** | the same for four legs, wings, or none at all; ready clips and videos move them, and clips from a sentence need UniMate (non-commercial) | [Ready-made clips](docs/guide.md#ready-made-clips), [creatures](docs/guide.md#creatures) |
| **The finer things** | capes and skirts that sway, hair that swings, a face that blinks and talks | [Cloth](docs/guide.md#loose-cloth), [hair](docs/guide.md#hair), [faces](docs/guide.md#faces) |
| **Parts** | a hat, a bag or an arm as an object of its own, picked with a click | [Pick parts](docs/guide.md#pick-parts) |

### From a picture to a character

![A fox goes through the steps: a rough shape, fine detail, a low-poly mesh, textures, a skeleton, and then it walks](https://github.com/AEmotionStudio/Anazurie/releases/download/assets-v1/anazurie-steps.webp)

*A rough shape first, then four million triangles of detail, rebuilt as a mesh of about 10,000 with the detail kept in its textures. The skeleton is placed for this body, and the walk was made from one sentence. Waiting is left out: each character took 11 to 19 minutes with the Best quality models on an RTX 4070.* [How it works](docs/guide.md#how-it-is-put-together)

### Make it move

![A fox jumps for joy, a beaver copies a dancer in a video, a robot, a frog, a dwarf and a knight play ready-made clips, then a corgi, a tiger and a flying dragon](https://github.com/AEmotionStudio/Anazurie/releases/download/assets-v1/anazurie-moving.webp)

*Say it in a sentence, give a video to follow, or pick a clip. The fox was moved by Kimodo, the beaver follows a video by way of MoCapAnything V2, and the others play clips from [Mesh2Motion](https://github.com/Mesh2Motion/mesh2motion-app). The dancer in the video is AI-generated.* [How it works](docs/guide.md#clips-from-words)

## The page

![The page: an orange robot walking in the viewer, the panels on the left, the finished jobs along the bottom](https://github.com/AEmotionStudio/Anazurie/releases/download/assets-v1/anazurie-page.jpg)

1. **Drop a picture** on the page, or choose *A description* and say what to make. Best is one character or object, seen from the front, in flat even light.
2. **Pick what to make**, such as *Animated character*, and press **Make model**. For an animal, switch *Neutral pose* off in the settings first. If you like, it stops after the first steps so you can check them.
3. **Look at it from every side** and play its clips. Under **Move** you add clips or a weapon, and under **Steps** you run any step again. A bone in the wrong place you can drag to where it belongs.
4. **Download it:** GLB is made by itself. Under **Files** there are also FBX, OBJ, STL and 3MF, and ready-made packages for Godot, Unity and Unreal.

The files were checked in Blender, three.js and Unity. The Godot and Unreal packages have not been tried in those engines yet.

## What you need

- **Linux**, 64-bit, as new as Ubuntu 22.04. It does not run on Windows or macOS.
- **An NVIDIA graphics card** with 12 GB, RTX 20 series or newer, with NVIDIA's driver 580 or newer, and about 10 GB of it free while a job runs. It was built and tested on an RTX 4070; other cards have not been tried yet.
- **Memory:** it was built with 32 GB and swap. One step may use up to 20 GB.
- **Disk space:** 80 to 130 GB for one of the two ready-made choices of models, with the programs they need.
- **These programs:**

  | Program | Version | Where from |
  |---|---|---|
  | git, curl, a C++ compiler (g++) | any | your system's package manager |
  | [uv](https://docs.astral.sh/uv) | any recent one | its website; it also gets the right Python |
  | [Node.js](https://nodejs.org) | 20.19, or 22.12 or newer | its website; the one in Ubuntu 22.04 and 24.04 is too old |
  | [pnpm](https://pnpm.io) | any recent one | `npm install --global pnpm` |
  | [Rust](https://rustup.rs) | a recent stable one | rustup |

  Best quality also needs `libgl1` and `libopengl0` from your package manager. More in [Setting up](docs/guide.md#setting-up).

## Start

```sh
git clone https://github.com/AEmotionStudio/Anazurie.git
cd Anazurie
scripts/studio.sh         # builds the page and the server, and prints the link to open
```

Open the link: the page works only on this computer. The first time, it asks which models you want. There are two ready-made choices:

- **Commercial set** (65 GB), already ticked: only models whose licences allow commercial use, some within limits.
- **Best quality** (101 GB): the sharpest textures, as in the film, but some of its models are for non-commercial use only, and one (HY-Motion) may not be used in the EU, the UK or South Korea.

Accept the licences if it asks, and press **Save and download**. It fetches the models and sets up the programs they need, which can take hours on a slow line; then drop in a picture. You can add or remove models at any time under **Models**. Model files you already have in `~/ComfyUI` are used, not downloaded again. To stop Anazurie, press Ctrl-C in the terminal.

Or stay in the terminal:

```sh
scripts/studio.sh models                                     # do this first
scripts/studio.sh run photo.png                              # a textured model
scripts/studio.sh run photo.png --preset animated-character  # with a skeleton and clips
scripts/studio.sh run --prompt "a stout cartoon beaver"      # from a description
scripts/studio.sh --help
```

[Everything the command line can do](docs/guide.md#command-line) • [When something goes wrong](docs/guide.md#when-something-goes-wrong)

## Models and what you may do with the results

Anazurie comes without models. You choose them in the page. **Each has a licence of its own, and some also limit what you may do with the results.** Models for commercial use have nothing to accept; for the others you accept the licence before the download. A finished job says when a model it used is non-commercial or has limits, and what you make under **Files** comes with a `LICENCES.txt` that lists them all.

| For | Commercial use allowed (* within limits) | Non-commercial or research only |
|---|---|---|
| Pictures and extra views | FLUX.2 klein 4B, MOSS-Image (pictures only) | Qwen-Image 2.1 |
| Cutting out | BEN3*, BiRefNet-V2*, BiRefNet | |
| Rough shape | TRELLIS.2*, Pixal3D*, VecShape* | |
| Detail | Direct3D-V3 1.1*, Hi3D* | |
| Texture | TRELLIS.2* | UltraTex |
| Low-poly mesh | LATO.2, AutoRemesher | |
| Skeleton | SkinTokens | |
| Movement | Kimodo, HY-Motion 1.0*, MoCapAnything V2, the Mesh2Motion clips | UniMate |
| Face, hair and cloth | ICT-FaceKit, MediaPipe, face parsing*, HairDeck*, NeDO* | |
| Parts | GeoSAM2 | PartLLM |
| Collision shapes | Hullyeah | |

**For work you sell, choose the Commercial set.** The sharpest textures come from UltraTex, which is for non-commercial use. Hair and NeDO are not in the Commercial set, because the terms of what they learnt from are not settled; you can add them under **Models**.

\* Many of these read the picture with Meta's DINOv3, whose licence forbids some uses, such as military ones; a few have limits of their own. What they are, and every licence with its link, is in [the guide](docs/guide.md#licences). The publisher's own page is what counts.

## Updating and removing

- **Update:** `git pull`, then start it again. When something has to be set up anew, the start-up screen says so; press **Save and update** under **Models**.
- **Remove:** everything is inside the Anazurie folder; what you made is in `jobs`. Save what you want to keep, then delete the whole folder. uv, pnpm and Rust keep copies of what they downloaded in your home folder, which other projects may use too.

## Working on it

- `app/server` (Rust) keeps the queue and serves the page, `app/ui` (Svelte) is the page.
- `stages/<name>` holds one step each: `stage.toml` describes its settings, inputs and results, and a program does the work. The page and the command line are built from those descriptions.
- `stages/models.toml` lists the models, `stages/presets.toml` the ready-made settings.

[How it is put together](docs/guide.md#how-it-is-put-together), the [tests](docs/guide.md#tests), the [changelog](CHANGELOG.md) and the [build log](docs/build-plan.md), with what was and was not checked.

## Licence

GPL-3.0 (see [LICENSE](LICENSE)). The models are separate works under their own licences and are not included. What is included of others is listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

---

<div align="center">

**Developed by [Æmotion Studio](https://aemotionstudio.org/)**

[![YouTube](https://img.shields.io/badge/YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/@aemotionstudio/videos)
[![Discord](https://img.shields.io/badge/Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/UzC9353mfp)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-F16061?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/aemotionstudio)

</div>
