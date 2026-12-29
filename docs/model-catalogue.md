# Model catalogue: image → animated character pipeline

Researched 2026-12-14. A reference list of models and tools for extending Anazurie from "photo → textured model" to "photo → rigged, animated, game-ready character".

## 1. How to read this

**Ranking rule.** Every category is ranked by quality first. Licence does not disqualify anything: Anazurie never ships weights. Users press a download button, accept each model's terms and choose for themselves. Each category gives a **Best pick** (quality only) and a **Best open pick** (an alternate with open code and weights).

**Licence classes**

| Class | Meaning |
|---|---|
| Open | Permissive or copyleft code and weights (MIT, Apache, BSD, GPL) |
| Open+ | Open with conditions: branding, user-count or revenue thresholds, use restrictions |
| NC | Non-commercial or research-only |
| Territory | Licence excludes some regions (typically the EU, UK and South Korea) |
| Unstated | No licence stated, or not released |

**Verification marks.** **V** = licence read at the primary source (LICENSE file, repo, model card) during this research. **S** = second-hand (search summary, third-party README, recall). Unmarked licence cells should be treated as S.

**Caveats that apply to the whole document**

- Except where an entry says it is in Anazurie or was tested, nothing here was run on this machine, and memory, speed and size figures are claims from a paper, README or community port.
- The target machine is Linux, RTX 4070 12 GB, 32 GB RAM. "Fits 12 GB" means a source claims it; none was measured on a 4070.
- This is not legal advice.
- Anything we train, fine-tune or quantise ourselves and then host inherits its base model's terms. That affects what we can distribute, so it is noted per entry where relevant.

**Standing project rules**

- A model that is too big: make our own int8 (or similar) build.
- A troublesome dependency: swap it, or write our own.
- Missing pieces are scaffolding for us to write.

---

## 2. Lessons from the PixelArtistry video

Source: "I Let Claude Build a Game-Ready Character on 8GB VRAM" (PixelArtistry, 2026-12-14), its [stack page](https://pixel-artistry.com/ClaudeGameCharacter) and [write-up](https://pixel-artistry.com/blog/local-character-pipeline/). Despite the title, it was run on an RTX 5080 with 16 GB and not tested on smaller cards; the 4K texture pass used about 15 GB.

| Stage | Tool | Result | What went wrong |
|---|---|---|---|
| Concept | Qwen Image 2.1 | 3 variants | — |
| Turnaround | Qwen Image Edit 2511 + multiple-angles LoRA | Front, side, back, three-quarter | — |
| Geometry | VecShape → Direct3D-V3 at 1536 | 19.8M triangles | — |
| Cleanup | Mesh reconstruct → WTiVo watertight → LODTailor trim | 300k triangles, 0 holes, 0 non-manifold edges, 15 min | Trimming the raw mesh directly "left only shreds"; it must be reconstructed and made watertight first |
| Retopology | LATO.2 Mesh2Mesh | 4,279 vertices / 8,557 triangles, inference 44–71 s | Triangles only; 9 holes and 11 floating islands to repair; no edge loops at joints. Quad Remesher errored; QRemeshify could not reach the target count with the shape intact |
| Bend test | Blender, bone-heat weights | Volume change LATO.2 −10.2 %, QuadriFlow −12.2 % | Both crease at joints |
| UVs | Own Blender chart script | 56 islands, 51.2 % coverage, even density | Smart UV Project gave about 1,000 islands at under 30 % coverage |
| Texture | UltraTex + FLUX.2 klein base 9B (Q4 GGUF), 10 views at 1024 | First try, about 7.5 min | Albedo only in his setup; flat roughness of 0.75 |
| Bake | LODTailor BakeForger (colour, normal) + Cycles (AO), 2K | 15 s per bake, no visible seams | Four attempts; its AO came out black; loader needed a textured material and a flipped texture |
| Rig | SkinTokens (Aero-Ex port) | 28 bones, Mixamo names, 105 s | One finger chain per hand; some weights fixed by hand |
| Animation | HY-Motion vs Kimodo vs hand-written keyframes | HY-Motion looked best | HY-Motion feet slide and need retargeting; Kimodo erratic; walks had to be cut and crossfaded to loop |
| Detail trick | Head regenerated alone from a close-up, then swapped in | Much sharper face | Head came out slightly tilted |
| Export | Blender glTF | One GLB, 7 clips, clean Godot import | — |

Takeaways for us: the head-as-its-own-part trick is cheap and effective; UVs and loop closing need our own code; the rig needs finger and weight post-processing; an order of "watertight, then reduce" matters.

---

## 3. Concept and turnaround images

**Best pick:** Qwen-Image 2.1 for concepts and turnarounds (in use); Qwen-Image-Edit-2511 untried here. **Best open pick (tested 2026-12-19, in use):** MOSS-Image for concepts, FLUX.2 klein 4B for turnarounds and clay references.

Ideogram 4.5 is offered only as an online service, so a local pipeline cannot use it. Its open-weight relative is Ideogram 4.6-dev, below. Measurements are in [build-plan.md](build-plan.md), "Model chooser and commercial models".

| Model | What it does | Code / weights | Class | Size and memory | Notes |
|---|---|---|---|---|---|
| [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Text/image → image, native RGBA, up to 10 references | Qwen Research License | NC (V, tag) | 7B | Already used by our enhance stage |
| [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Editing, novel views, character consistency | Apache-2.0 | Open (V) | 20B; needs fp8/GGUF and offload on 12 GB | Best open editor; T-pose/A-pose conversion |
| [FLUX.2 klein 9B / base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | Image generation; UltraTex backbone | FLUX Non-Commercial | NC (V) | 9B, ~29 GB native; Q4 GGUF used in the video | Commercial use needs a paid BFL licence |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Smaller sibling | Apache-2.0 | Open (V) | 4B; fp8 4.1 GB plus a 3.8 GB text encoder | **In Anazurie.** Turnarounds are good one view at a time (about 6 s each); a four-view sheet mixes up the order. Clay references good, normal maps wrong. UltraTex LoRAs are 9B-only today |
| [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | Text → image; editing through an add-on | Apache-2.0 | Open (V) | int8 5.4 GB; 20–32 s a picture on the 4070 | **In Anazurie** for pictures from text, where it matched or beat Qwen-Image 2.1 on our prompts. Its editing add-on was poor: two-faced side views, changed poses, invented ornaments |
| Ideogram 4.6-dev | Text → image and editing | Non-commercial; behind a Hugging Face login | NC (S) | int8 9.6 GB | Not tested: the licence has to be accepted by whoever uses it |
| Krea 2 | Text → image | not read | Unstated | 7.7–13.5 GB | Not tested |
| [Z-Image / Turbo](https://github.com/Tongyi-MAI/Z-Image) | Text → image | Apache-2.0 | Open (V) | 6B | Edit variant not released yet |
| [fal Multiple-Angles LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) | Camera orbit views from one image | Apache-2.0 | Open (S) | LoRA | The turnaround method used in the video |
| [AlphaAnything](https://github.com/WLuLi/AlphaAnything) ([weights](https://huggingface.co/WLuLi/AlphaAnything), [paper](https://arxiv.org/abs/2610.32413)) | Generates pictures with a transparent background directly (LoRA plus a small alpha decoder) | Apache-2.0 code; Qwen-Image 2512 / Edit 2511 adapters Apache-2.0; FLUX.2 klein 9B adapters FLUX Non-Commercial | Open (V) for Qwen; NC (V) for klein | ~0.4 GB LoRA + 0.05 GB decoder; base model's memory on top | Not tested. Would skip the cut-out step; low priority while BEN3 cut-outs work. Loads only through its own repo or ComfyUI-RMBG 3.5 (plain diffusers gives no alpha). Released 2026-11-22. Seen in 3D Gen Studio |
| [Turnaround-sheet LoRA](https://huggingface.co/tarn59/character_turnaround_sheet_qwen_edit_2511) | Character sheet in one image | not checked | Unstated | LoRA | Author reports characters about 20 % too narrow |
| [AnyPose LoRA](https://huggingface.co/lilylilith/AnyPose) | Pose transfer from a reference | not checked | Unstated | LoRA | Use with an A-pose reference to canonicalise pose |
| [MV-Adapter](https://github.com/huanngzh/MV-Adapter) | Image → multi-view (SDXL) | Apache-2.0 code | Open (V) | ~14 GB; SD2.1 variant under 10 GB | Lower fidelity than 2511 edits |

No dedicated T-pose LoRA was found; 2511 + AnyPose is the route.

---

## 4. Image → 3D geometry

**Best pick:** TRELLIS.2 rough shape → Direct3D-V3 detail (our current default). Pixal3D multi-view is in as an option; on two photos it did not beat TRELLIS.2 (see below). **Best open pick:** the same.

| Model | Role | Code / weights | Class | Size and memory (claimed) | Notes |
|---|---|---|---|---|---|
| [TRELLIS.2-4B](https://github.com/microsoft/TRELLIS.2) | Rough shape, native PBR | MIT / MIT | Open (V) | 4B; 24 GB official; GGUF Q4–Q8 claimed 6–8 GB | In Anazurie. Deps include nvdiffrast, CuMesh, flash-attn, DINOv3 |
| [trellis2-finetuning](https://github.com/suvadityamuk/trellis2-finetuning) ([guide](https://huggingface.co/blog/3d-lora-finetuning), [shoe LoRAs](https://huggingface.co/suvadityamuk/trellis-2-finetune-gso)) | Training kit: LoRAs for TRELLIS.2's structure and 512 shape steps, from our own meshes | MIT / MIT; needs gated DINOv3 | Open (V) | Two LoRAs, ~37 MB each; training needs 24 GB, about 11 h on an A100 for both | **Not used, on hold (2026-12-24): watch.** Nothing run. Layer names and sizes match our INT8 file, so the LoRAs should load in ComfyUI once the keys are renamed and the missing alpha added. Claims F-score 0.28 → 0.80, but on 9 shoes, with no rotation alignment before scoring, so part of it may be facing direction. No characters tested, no texture training. Our 1024 upsample and Direct3D-V3 come after the trained steps and may hide the gain. Would need a set of character meshes licensed for training (they used 179 shoes). First test if picked up: their shoe LoRAs through our pipeline |
| [BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D) ([weights](https://huggingface.co/weikaih/BLIP-3D), [paper](https://arxiv.org/abs/2612.04855), [demo](https://huggingface.co/spaces/weikaih/BLIP-3D)) | Rough shape and PBR from text, one picture, or 2–4 pictures with no camera angles; TRELLIS.2 retrained | CC BY-NC 4.0, code and weights | NC (V) | Shape only: 18.3 GB as published, ~12 GB with only the parts needed. Here on 12 GB: median 92 s a rough shape (TRELLIS.2 49 s, INT8), card peak 11.7 GB with the desktop. [GGUF build](https://huggingface.co/julienkay/BLIP-3D-gguf) of 4–6 GB runs only in Unity | **Tested, not adopted** (2026-12-25): no clear gain over TRELLIS.2 on our characters. Eight characters, three seeds, one picture each, names hidden: preferred in 13 of 24 rough pairs, ahead on 4 of 8 characters (6 were needed), at about twice the time. Preferred in 4 of 5 pairs after Direct3D-V3, one seed only. Better: the frog all three times, cleaner faces on the fairy and woman. Worse: loses small things (the cat's gem and tongue, the beaver's buttons), hair as a lump behind the woman, 1 of 24 shapes built facing sideways. Outline fit even (0.923 against 0.921). Not tried: 2–4 pictures, where the authors report their largest gain (0.658 to 0.754), text, PBR. Details in the build plan. TRELLIS.2 stays |
| [Direct3D-V3 / 1.1](https://github.com/DreamTechAI/Direct3D-V3) | Detail refiner, up to 1536 | MIT / MIT | Open (V) | 3.04 GB per stage bf16; int8 1.58 GB; ~5–6 GB peak claimed; 4.9 GB at 1024 and 7 GB at 1536 measured here | In Anazurie. Best open detail. INT8 marks smooth surfaces (build plan, 2026-12-25). [int8 build](https://huggingface.co/MostAadTech/Direct3D-V3-int8) |
| [Hi3D v1.0](https://github.com/hi3d-official/Hi3Dv1.0) | Detail refiner (ex-Sparc3D) | Hi3D Open License 1.0 | Open+ (V) | ~3.7 GB per transformer; fp8 ~2 GB | In Anazurie. Needs "Powered by Hi3D 1.0" branding; 200k MAU / USD 1M monthly revenue threshold |
| [VecShape](https://github.com/DreamTechAI/VecShape) | Rough shape | MIT, with two files under Tencent FlashVDM licence | Territory in part (V, NOTICE) | not stated | In Anazurie. `decoder.py` region attention and `mesh.py` grid evaluation carry the Tencent terms; rewriting those two would make it fully open |
| [TRELLIS (v1) text-large / text-xlarge](https://github.com/microsoft/TRELLIS) | Text → 3D, CLIP-conditioned | MIT / MIT | Open (V) | 1.1B / 2B | **Not used.** TRELLIS.2 dropped text input; Microsoft's own notes rate the v1 text models below its image route. Anazurie does text with Qwen-Image 2.1 → TRELLIS.2 instead (`concept` stage) |
| [Pixal3D](https://github.com/TencentARC/Pixal3D) | Pixel-aligned shape, multi-view mode | MIT / MIT (model card, V) | Open (V) | INT8 multi-view 5.6 GB ([Comfy-Org repack](https://huggingface.co/Comfy-Org/Pixal3D)); 105 s, 5.1 GB of graphics memory added | In Anazurie as an option (`rough_model = pixal3d`, from the `turnaround` stage). Frog: level with TRELLIS.2. Axe: worse, because the drawn side views were wrong. Only as good as its views |
| [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | Shape + PBR paint | Tencent community licence | Territory (V) | 10 GB shape, 29 GB with paint | Excludes EU, UK, South Korea; 1M MAU |
| [UltraShape 1.0](https://huggingface.co/infinith/UltraShape) | Refiner | Apache tag; fine-tune of Hunyuan3D 2.1 | Territory likely | 7.4 GB | Superseded by Direct3D-V3 and Hi3D |
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | Light generator | MIT code; weights unstated | Open (V code) | 1.5B; 8 GB+ | Mid quality, light fallback |
| [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D) | Generator | Apache-2.0 | Open (V) | 27–29 GB | Too heavy, weaker |
| [Direct3D-S2](https://github.com/DreamTechAI/Direct3D-S2) | Older refiner | MIT | Open (V) | 10 GB at 512 | Superseded by V3 |
| [AniGen](https://github.com/VAST-AI-Research/AniGen) | Image → already-rigged mesh | MIT / MIT | Open (V weights) | ~23 GB; 18 GB+ | Does not fit 12 GB without our own quantised build; produces fingers |
| [MeshAxiom-Base](https://github.com/AlayaLab/MeshAxiom) ([weights](https://huggingface.co/AlayaLab/MeshAxiom-Base), [paper](https://arxiv.org/abs/2611.36484)) | One picture + a face budget → low-poly triangles directly; no UVs or texture of its own | Apache-2.0 code, except the bundled "Exact" part (licence pending); weights: no licence issued, and they contain DINOv3 | Unstated (V) | 21 GB download; two ~2B models; 6.7 s at 4K faces on an H200. Peak memory not stated; ran out on a 32 GB card until the two models were loaded in turn | **Not used: watch** (2026-12-24). Nothing run. Takes only a picture, so it cannot retopologise our detailed mesh. On the authors' 384 validation objects a mesh averages ~430 open edges and ~18 separate pieces. Beats TRELLIS.2 and LATO.2 in its paper, but on held-out Unreal assets from the same family as its 600,000 training assets, whose origin is not stated; LATO.2 was fed TRELLIS.2's shape. No results for characters. Look again when the weights have a licence and characters are shown; could suit background props |
| [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) | Image → Gaussian splats (up to 262k) | MIT / MIT | Open (V) | not stated | **Not used: splats only, no mesh.** SIGGRAPH 2026 (May 2026). Paper claims a user-study win over TRELLIS.2 (Elo 1137 vs 992), scored on splat renders. A textured-mesh decoder is "future work": **watch for it**, then test against TRELLIS.2. Needs DINOv3, FLUX.2 VAE, BiRefNet |
| [Idol](https://github.com/speridlabs/idol-sdk) | Image → Gaussian splats (up to 1M) | Apache-2.0 / Apache-2.0 | Open (V) | ~1.8B; 7.2 GB peak; ~19 s on a 4090 (262k, 50 steps) | **Not used: splats only, no mesh.** Fine-tune of TripoSplat. Claims to beat TripoSplat and TRELLIS on its own benchmark. Needs gated DINOv3 and FLUX.2-dev (VAE only). Could serve as a fast 3D preview or an extra splat export |
| Hunyuan3D 2.5 / 3.x, Sparc3D | — | not released | Unstated | — | Hosted only / empty repo |

Not checked: TripoSF, CraftsMan3D, LATTICE.

### Shapes written as code (for a language model to write)

Not models: libraries in which a program describes a shape, made so that a language model can write the program. Neither makes organic characters; both suit props, scenery and hard-surface parts. Anazurie has no language model to drive them yet. **Tried 2026-12-20** with Qwen2.5-Coder 14B and Gemma 4 12B through Ollama on eight props: 1–4 of 8 programs ran per model and tool, and none of the props was usable (`docs/build-plan.md`). Worth another try with a bigger local model and Sculta's grammar.

| Tool | What it does | Licence | Class | Notes |
|---|---|---|---|---|
| [sand3d](https://github.com/Sandflow-ai/sand3d) | Python library over Blender's `bpy`: solids, booleans, bevels, nature objects (trees, rocks), joints and assemblies; exports GLB, OBJ, STL, USD, URDF, IFC | Apache-2.0 | Open (V) | v1.8.0, 18 Dec 2026. **Not used.** Broadest of the two, and language models know Python well; but the model's program is arbitrary Python (needs a sandbox), and it brings Blender as a library (wheels for Python 3.11 and 3.13 only). Its joints are rigid articulation, not character animation. The candidate if Anazurie adds props |
| [Sculta](https://github.com/wrong-nebula/sculta) | Rust language of piped operations (shapes, booleans, transforms); command line, WebAssembly, MCP server; ships a GBNF grammar | GPL-3.0 | Open (V) | **Not used.** Narrower than sand3d, but safe to run (a language, not Python) and its grammar lets a local model (llama.cpp, Ollama) produce only valid programs |

---

## 5. Character-specific generation and parts

**Best pick:** A-pose canonicalisation in 2D, then the separate-part technique (head, hands, weapon generated alone and merged). **Best open pick:** the same, with PartCrafter/HoloPart.

| Model | What it does | Code / weights | Class | Notes |
|---|---|---|---|---|
| 2511 + AnyPose (section 3) | Put the concept into A-pose before 3D | Apache / unchecked | Open | Cleaner limbs, easier rigging |
| Separate-head technique (video) | Crop and upscale a part, generate it alone, swap in | — | — | Head went from ~220 px to 1408 px of input; our own stage logic |
| [PixelArtistry Split-Character](https://github.com/pixelartistry/PixelArtistry-Split-Character) | Workflow for the above | not checked | Unstated | Reference for the method |
| [StdGEN](https://github.com/hyz317/StdGEN) | A-pose canonicaliser; separate body, clothes, hair layers | Apache code; research-only weights | NC (V) | Anime-trained, full body only. The only released layered model |
| [HairDeck](https://github.com/hyz317/HairDeck) ([weights](https://huggingface.co/hyz317/HairDeck), [paper](https://arxiv.org/abs/2610.40599)) | One image → stylised hair cards with UVs and colours, plus spring-bone chains; VRM 0.x export | Apache-2.0 / Apache-2.0 | Open (V) | **In use (2026-12-21), `stages/hair`, by its point-cloud route:** the hair is found on our model and its surface, encoded by [Dora-VAE 1.1](https://huggingface.co/Seed3D/Dora-VAE-1.1) (Apache-2.0), is the condition; the image route needs neither SAM 3 nor DINOv3 then. 1.2 GB of graphics memory, about 2 s for 8 takes. Measured in docs/build-plan.md, "Hair cards on spring bones". Before: 2.3 GB weights; ~6.7 GB peak with offload ([visualbruno ComfyUI pack](https://github.com/visualbruno/ComfyUI-HairDeck), Apache). Pulls in SAM 3 (SAM License) and DINOv3 (DINOv3 License). Its rigged GLB needs Blender, so we would build the bones from its chains JSON. Some seeds give no chains (a stiff cap). Released 2026-10-30. Seen in 3D Gen Studio |
| [Hunyuan3D-Part](https://github.com/Tencent-Hunyuan/Hunyuan3D-Part) (P3-SAM, X-Part) | Part segmentation and part generation | Tencent; licence name unconfirmed | Territory likely | Strongest segmenter by Tencent's claim |
| [PartField](https://github.com/nv-tlabs/PartField) | Part hierarchy from a feature field | NVIDIA non-commercial | NC (V) | Also a dependency of PartUV |
| [PartLLM](https://github.com/czvvd/PartLLM) ([weights](https://huggingface.co/Czvvd/PartLLM), [paper](https://arxiv.org/abs/2609.25832)) | Finds and names the parts of a finished mesh; takes "about N parts" | Apache-2.0; the Utonia weights inside it CC BY-NC 4.0 | NC | **In use** (`stages/parts`). Best published score of those that need no hints (78.8 mIoU on PartObjaverse-Tiny; P3-SAM 59.9, PartField 51.5). Tried here against PartField: see `docs/build-plan.md` |
| [Point2Part](https://henrytsui000.github.io/Point2Part) | Part masks from one point per part | Code released 2026-12-18 without a licence file | Unstated | Needs a point for every part. Worth a look for click-to-split |
| [GeoSAM2](https://github.com/VAST-AI-Research/GeoSAM2) ([weights](https://huggingface.co/VAST-AI/GeoSAM2), [paper](https://arxiv.org/abs/2508.14036)) | Picks out the parts you point at: a click or outline in one view, followed around the model through 12 views (SAM2 fine-tuned) | Apache-2.0 / Apache-2.0 | Open (V) | **In use: Pick parts, on the finished model** (built 2026-12-25). Tested before that: 21 parts on five of our finished characters: 15 right with one click, 2 more with correction clicks, 3 more by adding and subtracting separately clicked pieces, 1 not solved. About 1.2 s a click plus 0.6–4 s to put it on the model; 1.9 GB of card memory, under 3 GB of RAM; no Blender (our own renderer, 3–11 s a character). 308 MB weights do as well as the 616 MB ones. Beside PartLLM, not instead of it: PartLLM splits everything without clicks, but missed the rat's tail and cut into the beaver's shirt. Its automatic mode ran out of memory on 12 GB. Details in the build plan |
| [ComfyUI-MeshSegmenter](https://github.com/PozzettiAndrea/ComfyUI-MeshSegmenter) | ComfyUI nodes around PartField and SAMesh | GPL-3.0; PartField's weights non-commercial | NC | Not used: about 40 dependencies, and its model came out behind PartLLM |
| [PartCrafter](https://github.com/wgsxm/PartCrafter) | Image → multi-part meshes | MIT code; weights unstated | Open (V code) | 8 GB+ |
| [HoloPart](https://github.com/VAST-AI-Research/HoloPart) | Completes hidden surfaces of parts | MIT code; weights unstated | Open (V code) | Useful after cutting a head or weapon off |
| [OmniPart](https://github.com/HKU-MMLab/OmniPart) | Part generation from a 2D mask | MIT code | Open (V code) | Acknowledges PartField |
| [PartPacker](https://huggingface.co/nvidia/PartPacker) | Part-level generation | NVIDIA non-commercial | NC (V) | — |
| [CharacterGen](https://github.com/zjp-shadow/CharacterGen) | A-pose anime characters | Apache code | Open (V code) | Dated |

Not checked: SAMPart3D, BANG, AutoPartGen, Make-A-Character, DrawingSpinUp. StdGEN++ and SeparateGen have no public code.

---

## 6. Texturing and materials

**Decision (2026-12-14): UltraTex is the texturing model for this pipeline.** It looks better than TRELLIS.2's own PBR.

**Addition (2026-12-19): TRELLIS.2's texture model is the choice for commercial work**, because UltraTex needs FLUX.2 klein 9B, which is non-commercial. Compared on the same characters, TRELLIS.2 lines up with the mesh from every side but is clearly softer than UltraTex (faces, ornaments, sides and back) and makes mistakes: on one test it painted an eye on the back of the head. A sharp texture with an open licence would take UltraTex LoRAs retrained on klein 4B, which is a project of its own.

For the low-poly character, UltraTex paints the 300k mesh as today and the result is baked down to the game mesh (section 10), as the video did.

| Model | What it does | Code / weights | Class | Memory and speed (claimed) | Notes |
|---|---|---|---|---|---|
| [UltraTex](https://github.com/yiboz2001/UltraTex) | Multi-view texture painting; albedo and metallic-roughness LoRAs | MIT code; weights unstated; backbone NC | NC via backbone (V) | fp8 on a 16 GB card: ~2.3 min at 1024, ~9.6 min at 2048. Video: 4K pass ~15 GB, 21 min | In Anazurie. Best open-source quality. A klein 4B config and training scripts exist (S) |
| [ComfyUI-UltraTex](https://github.com/visualbruno/ComfyUI-UltraTex), [Mstafa-awad nodes](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes) | Node packs | — | — | — | Unseen texels filled by harmonic fill, no generative inpainting |
| Hunyuan3D-Paint 2.1 / [MaterialMVP](https://github.com/ZebinHe/MaterialMVP) | PBR texture painting | no LICENSE in repo; Tencent weights | Territory likely | 29 GB with shape | Strong PBR alternative |
| TRELLIS.2 native PBR | Material from the shape run | MIT | Open (V) | included | Lower resolution |
| [MV-Adapter texturing](https://github.com/huanngzh/MV-Adapter) | SDXL projection texturing | Apache-2.0 | Open (V) | SD2.1 variant under 10 GB | No PBR |
| [Marigold IID Appearance](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) | Albedo, roughness, metallic per view | OpenRAIL++-M | Open+ (V, tag) | 0.9B | Delighting and material maps for albedo-only results |
| [QIE-2511-Studio-DeLight](https://huggingface.co/prithivMLmods/QIE-2511-Studio-DeLight) | LoRA for Qwen-Image-Edit-2511: relights a picture to flat studio light, keeping identity and shape | Apache-2.0 (base Apache-2.0 too) | Open (V) | 0.24 GB LoRA on the 20B editor (~20 GB fp8; offload on 12 GB) | Not tested. Candidate for the delight pass, before 3D or before texturing; compare with Marigold IID. Seen in 3D Gen Studio |
| [StableGen](https://github.com/sakalond/StableGen) | Blender projection texturing with masked edits | GPL-3.0 | Open (V) | — | Good for repairing unseen regions |
| RGB↔X | Intrinsic decomposition | Adobe Research License | NC (S) | — | — |
| Lotus v1 normal | Image → normal map | reported Apache | Open (S) | — | Possible open replacement for Qwen 2.1 in our enhance stage |

Not checked: NaTex (release unconfirmed), Material Anything, TEXGen, UniTEX, RomanTex, Paint3D, StableMaterial. A second, unrelated "UltraTex" paper tied to Meshy has no released code.

**Cut-out note.** RMBG-2.0 is CC BY-NC (V); BiRefNet is MIT (S). [BEN3](https://github.com/PramaLLC/BEN3) (open model) is MIT by its README, with DINOv3 inside; in the cut-out stage since 2026-12-19, see `docs/build-plan.md`. Its best published scores belong to the paid version. [BiRefNet-V2](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K) (MIT, DINOv3 inside; weights since 2026-12-04) is in the cut-out stage as a choice since 2026-12-27.

---

## 7. Mesh cleanup

**Best pick / best open pick:** our bridge stage plus CuMesh; the watertight chain from the video as reference.

| Tool | What it does | Licence | Class |
|---|---|---|---|
| [CuMesh](https://github.com/JeffreyXiang/CuMesh) | GPU remesh, decimation, hole fill, xatlas UV | MIT | Open (V) |
| [Mesh-Quad-Reconstruct](https://github.com/Mstafa-awad/ComfyUI-Mesh-Quad-Reconstruct) | Rebuild raw mesh as one surface | MIT | Open (S) |
| [WTiVo](https://github.com/Mstafa-awad/WTiVo-WatertightVoxel-ComfyuiNode) | Voxel watertighting | GPL-3.0+ | Open (S) |
| [LODTailor Mesh Trimmer](https://github.com/Mstafa-awad/LODTailor-The-Mesh-Trimmer-ComfyuiNode) | Reduction to a target count | GPL-3.0+ | Open (S) |
| fTetWild | Robust tetrahedral cleanup | MPL-2.0 | Open (S) |
| PyMeshFix | Hole and self-intersection repair | GPL-3.0 | Open (S) |
| [CelloCut](https://github.com/rangeryx-66/CelloCut) ([paper](https://arxiv.org/abs/2605.17853)) | Rebuilds a broken mesh (holes, self-intersections, single-layer sheets) as a strictly watertight solid, by labelling tetrahedral cells inside or outside with a graph cut; 512³ distance grid, thin parts thickened by about 1/512 of the size, result reduced. May 2026; needs CUDA and CGAL built. Not tested. Strongest of the watertight repairs here by its own benchmark. Not needed for our generated characters (the prepared beaver had 0 holes and 7 non-manifold edges in 300k triangles; LATO.2's runner already removes the inner wall). **To try** for printing the parts stage's pieces, and for imported meshes with real defects | Apache-2.0; Eigen and libigl inside | Open (V) |
| trimesh, Open3D, pyfqmr, fast-simplification, meshoptimizer | Utilities and decimators | MIT | Open |
| PyMeshLab | MeshLab filters | GPL-3.0 | Open (V) | Used: remeshes the garment for NeDO (Clothes stage) |

Rule from the video: reconstruct and make watertight **before** reducing.

### Collision shapes and levels of detail

| Tool | What it does | Licence | Class |
|---|---|---|---|
| [Hullyeah](https://github.com/wrong-nebula/hullyeah) | Rust command line by Sculta's author: convex decomposition written as `UCX_<mesh>_NN` nodes, levels of detail, mesh checks, renders; GLB in and out. **Used** (since 2026-12-21) for the export's collision shapes, part by part when the job has PartLLM's parts: on the beaver's detailed model the hulls' empty space went from 23 % (8 hulls around the whole) to 9 % (16 over 10 parts), with 90–97 % of the inside covered. **Its `lod` is not used:** it moves the vertices and writes every UV as (0, 0), and drops the skin, so the textures and the skeleton cannot be used on it; the export's levels of detail come from meshoptimizer's simplifier instead | MIT or Apache-2.0 | Open (V) |
| [meshoptimizer](https://github.com/zeux/meshoptimizer) | Simplifier that keeps original vertices and texture seams. **Used** (since 2026-12-21) for the export's levels of detail: built from source (1.3) by `setup-bridge.sh`, called through ctypes; hits the asked triangle count, and a level's UVs, normals, tangents and skin weights are copied, not guessed | MIT | Open (V) |

---

## 8. Retopology

**Best pick: LATO.2.** It is the only option with evidence behind it on a real AI-generated character. In the video's side-by-side it kept the head, hands and armour silhouette at ~8.5k triangles where QuadriFlow lost them, and in the 90° bend test it lost less volume (−10.2 % against QuadriFlow's −12.2 %). Quad Remesher errored and QRemeshify could not reach the target count. AutoRemesher was "okay-ish" and was not bend-tested.

**Alternates to test against it on our own characters:** AutoRemesher 1.2 (built as an option 2026-12-20; on its first character it left out thin parts that LATO.2 kept), LCQRemesh (tested 2026-12-25, loses faces) and QuadWild-BiMDF (quads), QuadriFlow (fallback). The usual argument for quads is cleaner deformation and easier hand editing, but nothing measured here shows them beating LATO.2, so they are candidates, not the default. All of these are open.

No tool, neural or classical, places edge loops at joints automatically ("neither has real edge loops at the joints" — video notes). That is a piece for us to build (see "own work" below).

### Neural

| Model | Output | Code / weights | Class | Size and memory (claimed) | Notes |
|---|---|---|---|---|---|
| [LATO.2](https://github.com/LoHhhha/LATO.2) ([weights](https://huggingface.co/0x4c48/LATO.2), [paper](https://arxiv.org/abs/2607.10623)) | Triangles; 200–5,000 vertices (~10k triangles); no UVs. Mesh2Mesh mode re-topologises an existing mesh | MIT / MIT | Open (V) | 3.58 GB weights. **Measured here (RTX 4070, 2026-12-14): 44–67 s, 5.9–6.4 GB of graphics memory added, 3.4 GB RAM**, at 2,000–5,000 vertices | Top of its paper's table against LATO, MeshRipple, DeepMesh, BPT, FastMesh, MeshAnything V2 (authors' own test). Folded edges on thin parts; holes and islands to repair. **Built as the `retopo` stage**, through the ComfyUI-LATO2 runners with the v1.0+rl weights; no nvdiffrast needed (CPU renderer). The paper's part-wise generation (not in its code) is built too, as `method = lato2_parts`, with PartLLM for the split: on one character the worst 1 % of the detailed surface came out 0.005 from it against 0.011, with no holes and fewer folds, in 4 minutes. Its topology-adaptive editing (stitching parts, repairing a region) is not built. Results in `docs/build-plan.md` |
| [ComfyUI-LATO2](https://github.com/sakalond/ComfyUI-LATO2) | Adds hole fill and orientation | GPL-3.0 | Open (S) | ~7 GB peak | Replaces nvdiffrast with a stand-in |
| [MeshFlow](https://github.com/facebookresearch/meshflow) ([weights](https://huggingface.co/facebook/meshflow)) | Mesh (+ optional image) → artist-style mesh at a set vertex count (64–65,536; default 4,096); no UVs | FAIR Noncommercial Research License; weights gated (manual approval) | NC (V) | 4.51 GB; "~1 second" claimed; memory not stated | Meta, CVPR 2026 Highlight. Not tested: to measure against LATO.2 on our characters. The [visualbruno wrapper](https://github.com/visualbruno/ComfyUI-Meshflow) is FAIR NC too and has a NameError when `use_proj_cond_on_temb` is on. Image conditioning needs DINOv3. Seen in 3D Gen Studio |
| [TriFlow](https://github.com/DerKleineLi/triflow) ([weights](https://huggingface.co/lihcxr/TriFlow), [paper](https://arxiv.org/abs/2606.20131)) | Dense mesh → triangles at a target face count (default 4,000); no UVs. Predicts a layout, then uses it to guide a reduction of the original mesh | ADPNCL 1.0 (Audi), code and weights; also needs MeshLib, which is not open source | NC (V) | 1.3 GB weights. Ours: 25-74 s, 2.4 GB on an RTX 4070 with [this fork](https://github.com/IgorAherne/triflow) | **Tested 2026-12-25: not adopted** ([result](build-plan.md#triflow-for-the-low-poly-mesh-tried-not-adopted-2026-12-25)). ECCV 2026. Against LATO.2 part by part and `reduce` at one triangle count: loses the businessman's mouth in every run, edge rows break up on limbs and face, and the pirate skeleton came out at 12,209 triangles when 7,774 were asked. Closer to the model than LATO.2, but `reduce` is closer still. Changes to the code must be documented and sent to Audi even if never shared |
| [DeepMesh](https://github.com/zhaorw02/DeepMesh) | Triangles; only the 0.5B model released | Apache / MIT | Open (V) | tested on A100/A6000 | 12 GB fit unknown |
| [TreeMeshGPT](https://github.com/sail-sg/TreeMeshGPT) | Triangles; 5.5k or 11k faces | MIT | Open (V) | not stated | Many small triangles |
| [MeshAnything V2](https://github.com/buaacyw/MeshAnythingV2) | Triangles; ~1.6k faces | S-Lab 1.0 | NC (V) | — | Low face cap |
| [FastMesh](https://github.com/jhkim0759/FastMesh) | Triangles; 1k and 4k vertex variants | S-Lab 1.0 | NC (V) | — | — |
| [BPT](https://github.com/Tencent-Hunyuan/bpt) | Triangles; ~8k faces | Tencent Hunyuan community | Territory (V) | — | — |
| [MeshRipple](https://github.com/MayMhappy/MeshRipple) | 10k or 20k faces | no licence file | Unstated (V) | — | — |
| [QuadLoom](https://github.com/AidenZhao/QuadLoom) | ≥97 % quads, plans loops at eyes, mouth, joints | MIT | Open (S) | minutes to hours | An agent driving Blender, not a local model. Reference for loop planning |
| QuadGPT, Hunyuan3D-PolyGen, Meshtron | Quads | not released | Unstated | — | Watch list. QuadGPT only through Tencent's hosted service |
| [QuadLink](https://github.com/Graphic-Kiliani/QuadLink) ([paper](https://arxiv.org/abs/2605.16813)) | Point cloud → quad-dominant mesh | Code and checkpoints "TODO"; only its Tri-to-Quad converter is out (MIT) | Unstated | — | Watch list. Its paper beats QuadWild, QuadriFlow, Instant Meshes and (reimplemented) QuadGPT on 100 models |
| [Q-MAGIC](https://arxiv.org/abs/2610.19777) | Point cloud → quad-only mesh, under ~4.7k faces | No code mentioned | Unstated | — | Watch list. Pacific Graphics 2026 |
| [SQuadGen](https://youkang-kong.github.io/squadgen/) ([paper](https://arxiv.org/abs/2604.27329)) | Simple quad layouts by diffusion | "Code coming soon" | Unstated | — | Watch list. SIGGRAPH 2026 |

### Classical

| Tool | Output | Licence | Class | Notes |
|---|---|---|---|---|
| [QuadWild-BiMDF](https://github.com/cgg-bern/quadwild-bimdf) | Feature-line-aligned quads; best edge flow | GPL-3.0 | Open (V) | Linux binaries; Gurobi optional; slow above ~100k triangles; needs tuning |
| [AutoRemesher 1.2](https://github.com/huxingyi/autoremesher) | Quad-dominant; `--target-quads` | MIT | Open (V) | **In Anazurie** as `method = autoremesher` (2026-12-20). ~10 s on the processor. **Measured on one character:** at the same size as LATO.2 it lost the fingers, shirt edges and sunglasses' arms that LATO.2 kept (worst 1 % of the detailed surface 0.024 from it, LATO.2 0.009), with 84 open edges. Needs a display or xvfb-run. Figures in `docs/build-plan.md`. "Okay-ish" in the video |
| [QuadriFlow](https://github.com/hjwdzh/QuadriFlow) | Pure quads | BSD-style | Open (V) | Also Blender's built-in remesh. Robust, weak feature alignment; lost shape and head detail at 8k in the video |
| [QRemeshify](https://github.com/ksami/QRemeshify) | QuadWild as a Blender add-on, with symmetry | GPL-3.0 | Open (V) | Could not hit the target count in the video. **Not used:** it needs Blender; QuadWild-BiMDF, its engine, can be run directly |
| [LCQRemesh](https://github.com/3dlg-hcvc/lcqremesh) ([paper](https://arxiv.org/abs/2612.14255)) | Quads with closed edge loops for animation (eyes, mouth, limbs); `--quads` | Apache-2.0; no weights | Open (V) | 9 Dec 2026. A picture model draws loops on six renders (Google's hosted Nano-Banana 2 / Gemini API key, not local), lifted to a cross field and kept as constraints; AutoRemesher inside, no Blender. ~1–3 min on 10 cores; CUDA only for the drawing step. On 101 artist meshes: 36.0 % of loops kept (AutoRemesher 26.0 %), scaled Jacobian 0.969 (0.942). **Tested 2026-12-25: not adopted** ([result](build-plan.md#lcqremesh-for-quads-with-edge-loops-tried-not-adopted-2026-12-25)). The cleanest rows on bodies so far, but it loses the faces of the businessman and the beaver, even at 8,000 quads. Our FLUX.2 klein 4B drew the guides locally instead of Gemini, and did it well |
| [Instant Meshes](https://github.com/wjakob/instant-meshes) | Quad-dominant, many singularities | BSD-3 | Open (S) | Last commit 2022 |

**Own work.**
- A repair pass after LATO.2: close holes, drop floating islands, fix non-manifold edges and folded faces (the video needed this).
- A bend test of our own, like the video's (bend shoulder, elbow, knee 90°, measure volume change), so retopology methods are compared by numbers on each character.
- Joint loops: take joint positions from a proxy rig and add edge rings at shoulders, elbows, knees, wrists and neck, either by cutting them into the LATO.2 result or by passing them as feature edges to a quad mesher. Untested idea.

---

## 9. UV unwrapping

**Best pick:** our own chart script with a minimum-stretch unwrap, inside Anazurie. **Built as the `unwrap` stage (2026-12-14):** seams from facing direction, islands joined while they still flatten within a stretch limit, LSCM then as-rigid-as-possible flattening, and our own packer. On the lion and frog at 4,000 vertices it gave 66 and 178 islands (59 and 170 since the retopo stage repairs winding) against xatlas's 209 and 260, with every island at the same texel density and none mirrored; figures in `docs/build-plan.md`. Seams along the symmetry plane and limb rings are not built yet; limb rings need the skeleton. xatlas (already in the bridge stage) stays as the never-fails fallback and as a setting. Its packing of ready-made islands was tried and dropped: it scaled the two axes differently and mirrored islands. Blender is not needed here.

| Tool | Licence | Class | Notes |
|---|---|---|---|
| [xatlas](https://github.com/jpcy/xatlas) | MIT | Open (V) | Robust; many small islands; no sense of artist seams |
| [foil](https://github.com/codepawl/foil) | MIT | Open (V) | **In Anazurie since 2026-12-19**: packs our islands, and is a method of its own. Better than xatlas on low-poly characters, with more seams than ours. Not for dense meshes: heavy stretching at 300k triangles. First released in December 2026, so pinned to one commit |
| Blender unwrap (angle-based, minimum-stretch) + pack | GPL | Open | Best when seams are supplied. Seams from the symmetry plane, limb rings and inner limbs give few large islands |
| [SeamFlow](https://meshy-dev.github.io/seamflow/) (Meshy) | none stated | Unstated (V) | Neural seam prediction; inference code and weights exist |
| [PartUV](https://github.com/EricWang12/PartUV) | Apache code; needs PartField | NC via dependency (V) | Part-aware charts; best packing needs paid UVPackmaster |
| [UVAtlas](https://github.com/microsoft/UVAtlas) | MIT | Open (V) | Solid charting, Windows-centric |
| [OptCuts](https://github.com/liminchen/OptCuts) | MIT | Open (V) | Joint seam and distortion optimisation; slow |
| ComfyUI UnwrapMesh | GPL-3.0 | Open (S) | GPU charting; our texture stage uses its method, rewritten in `stages/native/mesh` |

ArtUV, SeamGPT and Hunyuan UV are not released. The video's 56-island chart script (faces grouped by facing direction, seams on chart borders, minimum-stretch unwrap) is the pattern to copy.

---

## 10. Baking high → low

**Best pick: our own baker inside Anazurie, no Blender.** Decision 2026-12-14: baking should not leave Anazurie.

**Built as the `lowbake` stage (2026-12-14):** colour, normal, roughness, metallic and ambient occlusion onto the low-poly UVs, about a minute on the CPU at 2048, 2.7 GB of RAM. It matches by nearest surface point (a KD-tree over 8.5 million points sampled from the textured model), not by rays, and measures occlusion from depth pictures of the same points. On the lion and frog the game model's pictures differ from the detailed model's by 2.9 % and 2.0 %. Not yet seen in a real renderer. Figures in `docs/build-plan.md`. The notes below are the plan as written before the build; ray casting stays the upgrade if a low-poly mesh sits far from the detailed one.

`stages/bake/run.py` already has most of the parts: a UV rasteriser (`rasterise`), tangent maths (`tangents`), smooth normals and a GLB writer, all numpy/scipy on the CPU. Today it finds the nearest high-poly vertex with a KD-tree. For high → low baking it needs:

- **Ray casting instead of nearest vertex.** For each texel of the low-poly UV map, cast a ray along the interpolated normal, inward and outward, to the high-poly mesh; take the nearest hit within a cage distance measured from the two meshes. Options for the ray caster: Open3D `RaycastingScene` (MIT, Embree, CPU), trimesh with embreex, or our own BVH in torch on the GPU.
- **More maps from the same hits.** Normal (high-poly normal into the low-poly tangent frame); base colour, metallic and roughness by sampling the high-poly's UltraTex textures at the hit point; AO by casting a hemisphere of rays from each hit; optionally curvature and thickness.
- **Edge padding** (dilation) past island borders, which the stage already does with `scipy.ndimage`.

None of this needs a differentiable rasteriser, so nvdiffrast is not involved. The ray-caster choice and speed at 2K–4K are untested.

| Tool | Maps | Licence | Class | Notes |
|---|---|---|---|---|
| Own baker (`stages/lowbake`) | Normal, colour, metallic, roughness, AO | ours | — | Built; nearest-point matching. See above |
| Blender Cycles bake (headless) | Normal, colour, AO, roughness, emission; metallic via emission | GPL | Open | Reference only. Cages, GPU |
| ComfyUI built-in bakers | Normal, AO, texture from views/voxels | GPL-3.0 | Open (S) | Pure torch rasteriser and BVH, no nvdiffrast. Our texture stage bakes after them, in `stages/native/mesh` |
| [LODTailor Bake Forger](https://github.com/Mstafa-awad/LODTailor-Bake-Forger) v1.2 | Colour, normal, roughness, metallic, emission, AO | GPL-3.0+ | Open (S) | A wrapper around background Blender; AO was black in the video |
| Anazurie `stages/bake/run.py` (today) | Tangent-space normal | ours | — | CPU, KD-tree nearest vertex |

### Where else Blender appears, and what replaces it

| Step | Blender-free route | Status |
|---|---|---|
| UV unwrap | Own chart script + xatlas | xatlas already in bridge |
| Bake | Own ray-cast baker | To build |
| Rig | SkinTokens Blender-free ports (pure Python GLB I/O) | Exists (claimed) |
| Weight clean-up, bend test | numpy on the GLB skin data | To build |
| Retargeting, foot lock, looping | Own Python on joint transforms | To build |
| GLB export with skin and clips | Extend our GLB writer (`stages/glblib.py`) | To build |
| FBX export | Our own binary FBX 7.4 writer, `stages/fbxlib.py` (numpy and zlib): mesh, pictures, skeleton, skin, bind pose, clips | **Built 2026-12-14.** Read back in Blender 5.3 and three.js; not yet opened in Unity or Unreal |

No step of the pipeline needs Blender now. It is used here only as one of the programs exported files are checked in.

---

## 11. Rasteriser and dependency notes

| Dependency | Licence | Class | Note |
|---|---|---|---|
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) 0.4.0 | NVIDIA Source Code (1-Way Commercial) | NC (V) | Still non-commercial; the "relicensed to Apache" rumour is false upstream. Used by TRELLIS.2 and many others |
| [DRTK](https://github.com/facebookresearch/DRTK) (Meta) | MIT | Open (V) | Closest open drop-in for rasterise/interpolate |
| PyTorch3D, Mitsuba 3 / Dr.Jit | BSD-3 | Open (S) | Heavier |
| [Kaolin](https://github.com/NVIDIAGameWorks/kaolin) | Apache-2.0 | Open (V) | — |
| Own torch UV rasteriser + BVH | ours | — | Proven feasible by ComfyUI's bakers |
| PartField, diso | NVIDIA NC, CC BY-NC | NC (V) | — |
| CuMesh, spconv, FlexiCubes, xatlas, libigl | MIT / Apache / MPL | Open (V, libigl S) | — |
| PyMeshLab, QuadWild, ComfyUI, Blender/bpy, CGAL | GPL | Open | Copyleft; fine for an open-source product |
| flash-attn | BSD | Open (S) | Painful builds; several ports remove it |
| fbxsdkpy | Autodesk FBX SDK | Unstated | Needed by some motion ports; Blender's FBX exporter avoids it |
| SMPL / SMPL-H / SMPL-X, MANO | research-only body models | NC (S) | Behind many motion and capture models |

Anazurie's own stages currently use none of nvdiffrast, pytorch3d, pymeshlab or cumesh directly (vendored model code not searched).

---

## 12. Rigging and skinning

**Best pick / best open pick:** SkinTokens (TokenRig). **Fallback:** UniRig.

| Model | What it does | Code / weights | Class | Size, memory, speed (claimed) | Output | Notes |
|---|---|---|---|---|---|---|
| [SkinTokens / TokenRig](https://github.com/VAST-AI-Research/SkinTokens) ([paper](https://arxiv.org/abs/2602.04805)) | One autoregressive model emits skeleton and skin weights | MIT / MIT | Open (V) | 1.62 GB; official 14 GB+, ports claim 4–6 GB; ~15 s | GLB; can skin an existing skeleton | Humanoids and creatures. Fails on thin or looped geometry; seed-dependent |
| [Aero-Ex/ComfyUI-SkinTokens](https://github.com/Aero-Ex/ComfyUI-SkinTokens) | Port used in the video | MIT | Open (S) | bf16 1.09 GB, **int8 0.70 GB** | Naming presets: Mixamo, UE5 (adds root), VRoid | Claims no Blender or flash-attn |
| [ComfyUI-SkinTokens-NoBlender](https://github.com/stevelittlefish/ComfyUI-SkinTokens-NoBlender) | Pure Python I/O port | MIT | Open (S) | — | GLB, top-4 influences | Cleanest dependencies |
| [skin-tokens.cpp](https://github.com/localai-org/skin-tokens.cpp) + [GGUF](https://huggingface.co/LocalAI-io/SkinTokens-GGUF) | C++ runtime, CPU or Vulkan | Apache / MIT | Open (S) | F16 ~1.25 GB | Has SOMA → Mixamo-52 retarget | No Q8/Q4 yet |
| [UniRig](https://github.com/VAST-AI-Research/UniRig) | Skeleton model + separate skin model | MIT / MIT | Open (V) | 8 GB+; ~5 s | FBX/GLB, reads VRM | Skeleton can be repaired before skinning. Deps: spconv, flash-attn |
| [Puppeteer](https://github.com/Seed3D/Puppeteer) | Rig + skin (+ animation) | Apache / Apache | Open (V weights) | ~34 s | FBX via Blender | pytorch3d, flash-attn |
| [Make-It-Animatable](https://github.com/jasongzy/Make-It-Animatable) | Humanoid rig in under 1 s, any pose | MIT / Apache | Open (V) | not stated | Mixamo-compatible, optional fingers | Humanoid only; trained on Mixamo data |
| [RigAnything](https://github.com/Isabella98Liu/RigAnything) | Template-free rigging | Adobe Research License | NC (V) | — | GLB | — |
| [MagicArticulate](https://github.com/Seed3D/MagicArticulate) | Skeleton only | Apache | Open (V weights) | 4.6 GB | — | Superseded by Puppeteer |
| [Anymate](https://github.com/yfde/Anymate) | Rig + skin baseline | HF card Apache | Open (V card) | — | — | Weaker |
| [RigNet](https://github.com/zhan-xu/RigNet) | 2020 baseline | GPL-3.0 | Open | — | — | Obsolete |

**Built as the `rig` stage (2026-12-14):** SkinTokens, first through the Aero-Ex node pack on a private ComfyUI and since 2026-12-28 with networks of our own (`stages/native/skintokens`), full-precision weights by default. Four seeds are tried and scored by a bend test, agreement between tries, distance from surface to bones and joints inside the body; the best is kept and its weights are made equal across UV seams, smoothed, pruned and capped at four bones. **Measured here (RTX 4070):** 24 to 51 s for four tries, 1 to 10 s a try, up to 2.9 GB of graphics memory; 27 bones on the frog, 39 on the lion. Checked in three.js against the stage's own posing. The INT8 weights run and scored slightly worse on two models. Rigging the 177,000-vertex detailed model gave 42 to 92 bones depending on the seed, so only the game model is rigged. Figures and shortcomings in `docs/build-plan.md`.

**Benchmark (SkinTokens paper, authors' numbers; lower is better)**

| Method | Skeleton error (ModelsResource / Articulation-XL 2.0) | Skin error | Motion error |
|---|---|---|---|
| RigNet | 3.901 / 7.376 | 0.0573 / 0.0431 | 0.0789 / 0.0915 |
| Puppeteer | 3.841 / 3.033 | 0.0321 / 0.0278 | 0.0279 / 0.0314 |
| UniRig | 3.390 / 3.115 | 0.0381 / 0.0297 | 0.0312 / 0.0419 |
| TokenRig | **2.893 / 2.485** | **0.0169 / 0.0174** | **0.0166 / 0.0214** |

TokenRig's training set includes ModelsResource and VRoid, so the comparison is not fully controlled.

**Post-processing a top pipeline should add (own work)**

- Rig a welded, reduced proxy, then move weights to the final mesh with [Robust Skin Weights Transfer](https://github.com/rin-23/RobustSkinWeightsTransferCode) (MIT).
- Normalise, prune below ~0.01, cap at 4 influences (8 for hero assets), smooth, mirror on symmetric meshes, bind armour plates and props rigidly to one bone.
- Run several seeds and score them; drive a range-of-motion clip and flag stretched triangles or stray weight islands; re-seed or fall back to UniRig.
- Standardise: Mixamo or UE5 names, root bone, bone roll, rest pose.
- Classical weight solvers as last resort: Blender bone heat, [Surface Heat Diffuse Skinning](https://github.com/meshonline/Surface-Heat-Diffuse-Skinning) (MIT, S).

**Fingers and face — open gap.** SkinTokens' VRoid/Mixamo layouts can emit fingers but the video got one chain per hand. [QtMeshEditor](https://github.com/fernandotonon/QtMeshEditor) has a headless `facerig` that fits an ARKit-52 template (MIT, quality unverified); [CaptureForge](https://github.com/H0wZy/captureforge) places a 26-bone face rig from MediaPipe landmarks (GPL-3.0). No open tool separates teeth and eyes automatically; solve that at generation time with the separate-part technique.

**Face shapes (blendshapes) on a finished character** (looked at 2026-12-21). Our characters' mouths are closed surfaces and their eyes are painted on, so a face rig has to cut the lips, add a mouth inside and close painted eyes by squashing them.

| Tool | Code / weights | Class | Notes |
|---|---|---|---|
| [OmniFaceRig](https://arxiv.org/abs/2606.08043) (Meta, 2026-06) | none; only the [Omni-Bench dataset](https://github.com/facebookresearch/omnifacerig) (1,345 rigged characters), FAIR Noncommercial Research License | NC data, no code (S) | **Best results and the recipe to follow.** Whole character mesh with no mouth inside → up to 155 FACS shapes, teeth, gums and tongue built from four kinds (human, dog-like, monster, flat). Fits one of three templates (human, long muzzle, short muzzle) after face points from a landmark detector or segmentation (Sapiens, SAM 3); a vision-language model checks whether a face can be rigged. Turns away beaks, fish faces, insects. 20–30 s on an A100. Beats RigAnyFace and NFR in its own tables (mean error 0.85 against 1.01 and 2.77) |
| [RigAnyFace](https://arxiv.org/abs/2511.18601) (NeurIPS 2025) | none | — (S) | Neutral head → 48 FACS shapes, no landmarks, animals and stylised heads; 3 s on a T4. Fails on smooth shell-like meshes and faces of many loose pieces |
| [NFR](https://github.com/dafei-qin/NFR_pytorch) (SIGGRAPH 2023) | MIT code; weights on Google Drive, licence not stated; trained on ICT-FaceKit and Multiface | Unclear (S) | Mouth and eye holes must be cut by hand, mesh aligned in Blender; interactive viewer only; PyTorch 1.12. Beaten by both above |
| [QtMeshEditor `facerig`](https://github.com/fernandotonon/QtMeshEditor/blob/master/docs/FACE_RIG.md) | MIT; template from ICT-FaceKit | Open, template unclear (S) | MediaPipe FaceMesh landmarks on a front render, non-rigid ICP (Amberg 2007), deformation transfer (Sumner and Popović 2004) of 51 ARKit shapes. People only, no mouth inside. Shapes were 4–9× too weak until a September 2026 fix. Part of a Qt/Ogre editor: rewrite the method rather than depend on it |
| [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit) (Light model) | MIT, model included ("ICT-FaceKit is released under the MIT license") | Open (V) | **Our template, in the face stage (`stages/face`) since 2026-12-21.** One head (26,719 vertices) with 53 expression shapes under ARKit names (left and right split as `_L`, `_R`), 100 identity shapes, 68 landmark vertices and the face area for fitting. About 140 MB without the identity shapes. The separate Full model (FBX rig, albedo) will have a USC-specific licence; ICT's [page](https://vgl.ict.usc.edu/Data/ICTFaceModel) about commercial use refers to it. Prototype 2026-12-21 in `docs/build-plan.md` |
| [MediaPipe Face Landmarker in ONNX](https://github.com/yakhyo/mediapipe-face-mesh-onnx) (yakhyo) | Apache-2.0, Google's models converted | Open (V) | **Finds the face in the face stage.** The same 478 points as the `mediapipe` package (mean gap 0.01–0.24 % of the eye distance), 0.03 s against 0.25 s, onnxruntime only, 5 MB; its presence score rejects non-faces. Measured 2026-12-21 in `docs/build-plan.md` |
| [Face parsing, SegFormer-B2](https://github.com/yakhyo/face-parsing) (yakhyo) | MIT; trained on CelebAMask-HQ (non-commercial research only) | Conditions (V) | **Optional helper in the face stage:** the whole of a painted eye and the lip line; finds some animal eyes and mouths. 0.6 s on the processor, 111 MB |
| [MDFLD](https://github.com/zenonLEE/MDFLD) v3 / v2 | research use only; v3 also DINOv3 licence | NC (V) | Best eyelids on cartoon eyes, jagged on realistic ones; needs torch, SAM 3.1 and a graphics card, about 4 s; invents faces on helmets and skulls. Not used |
| [AU-Blendshape](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_AU-Blendshape_for_Fine-grained_Stylized_3D_Facial_Expression_Manipulation_ICCV_2025_paper.pdf) (ICCV 2025) | said to be released; not checked | (S) | Expressions by facial action units on stylised heads |
| [Audio2Face-3D](https://developer.nvidia.com/blog/nvidia-open-sources-audio2face-animation-model) | MIT SDK and training code / NVIDIA Open Model License | Open+ (S) | Speech → ARKit shape weights. For lip sync once a character has shapes; does not make them |

**Plan:** our own version of OmniFaceRig's recipe in steps: find the face on a front render, fit a template and transfer a small core of shapes (blinks, jaw open, smile, a few mouth shapes for speech), cut the lips and add a simple mouth inside, export to GLB, FBX and the engines.

---

## 13. Animation

### Text → motion

**Best pick:** HY-Motion 1.0 (looked best in the video). **Best open pick:** Kimodo-SOMA-RP.

| Model | Code / weights | Class | Size and memory (claimed) | Output | Notes |
|---|---|---|---|---|---|
| [HY-Motion 1.0 / Lite](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) | Tencent HY-Motion Community Licence | Territory (V) | 1.0B / 0.46B; official 26 / 24 GB | SMPL-H, FBX | Excludes EU, UK, South Korea; 1M MAU. Feet slide; no loops; humanoid only |
| HY-Motion ports: [jtydhr88](https://github.com/jtydhr88/ComfyUI-HY-Motion1), [Aero-Ex](https://github.com/Aero-Ex/ComfyUI-HyMotion) | inherit Tencent terms | Territory | DiT ~8 GB (Lite ~4 GB); Qwen3-8B GGUF Q4 ~5 GB or on CPU | FBX, GLB; Mixamo/UE5/UniRig retarget | Fits 12 GB by claim. Needs fbxsdkpy |
| [Kimodo-SOMA-RP v1.2](https://github.com/nv-tlabs/kimodo) | Apache / NVIDIA Open Model | Open+ (V) | 282M; ~17 GB all-GPU, under 3 GB with the text encoder on CPU; NF4 encoder ~5.4 GB | SOMA 77-joint, BVH; 30 fps; 10 s max | Keyframe, end-effector and path constraints; built-in foot-skate pass. Looked erratic in the video, not in our own test. Text encoder is Llama-3-8B (gated); a [Qwen3-0.6B stand-in](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter) (Apache-2.0) brings the whole model to 2.5 GB. **Built in 2026-12-19** |
| [ARDY](https://research.nvidia.com/labs/sil/projects/ardy/) | Apache / NVIDIA Open Model | Open+ (S) | ~33 ms latency | SOMA, streaming, unbounded length | Long clips |
| [MotionBricks](https://github.com/NVlabs/motionbricks) | Apache / NVIDIA Open Model | Open+ (V) | ONNX/TensorRT | SOMA chunks | In-betweening; useful for closing loops |
| [MoMask](https://github.com/EricGuo5513/momask-codes) | MIT code; HumanML3D-derived weights | NC in effect | small, CPU-capable | BVH 22-joint | Stale since 2024 |
| MoMask++, MotionGPT3, MDM, T2M-GPT, MotionStreamer, MotionLCM, DART and similar | mostly MIT code; AMASS/HumanML3D weights | NC in effect (S) | — | SMPL | Not checked individually |

**Built as the `animate` stage (2026-12-14):** HY-Motion 1.0 (full model) in its own Python environment, first through the Aero-Ex node pack on a private ComfyUI and since 2026-12-28 by `stages/animate/hymotion.py`, which loads only Tencent's network files from that pack; the FBX SDK is not needed. Looping, retargeting, foot placement and holding, and the checks are our own code. **Measured here (RTX 4070):** about 16 s to read the descriptions, then 20 s for each clip of 5 s; 5.3 GB of graphics memory, 1 GB of system memory and up to 7.7 GB with model files that the system can drop. Seven clips on one character. Figures and shortcomings in `docs/build-plan.md`.

### Video → motion, hands, face

**Best pick / best open pick:** GEM-X (same skeleton as Kimodo).

| Model | Code / weights | Class | Notes |
|---|---|---|---|
| [GEM-X](https://github.com/NVlabs/gem-x) | Apache / NVIDIA Open Model | Open+ (V) | World-space SOMA body + hands with contact/IK pass; ~8 GB by third-party claim |
| [MoCapAnything V2](https://github.com/phongdaot/MocapAnything) ([weights](https://huggingface.co/kehong/MoCapAnythingV2-weights), [paper](https://arxiv.org/abs/2604.28130)) | MIT / MIT | Open (V) | Video + any target skeleton (people, animals, custom rigs; own FBX through preprocessing) → BVH, with no IK and no body template. 0.46 GB weights, plus DINOv2 (shared with other stages) and T5-base (0.9 GB, only for the bone names). **Built into the `animate` stage 2026-12-25** ([how](build-plan.md#a-video-as-a-source-of-motion-2026-12-25), [the trial](build-plan.md#mocapanything-v2-a-video-drives-our-own-rigs-tried-works-not-built-2026-12-25)). A real dog's trot, a rearing horse and a man's martial-arts moves carried over to our dog, horse and knight. Two conditions: the bones' names must be right (since 2026-12-25 the rig stage names clear four-legged animals itself), and its answer must be corrected by how it sees our rig standing still. 5 s of video takes about 1 s once the pictures are read; 3.7 GB on the card, 6.6 GB for 10 s, the most it takes at once. No movement through space: our stage works that out from the feet. No Blender needed: our own code replaces that part. Its cut-out uses RMBG-1.4 (BRIA terms, likely non-commercial): our stage uses BEN3 instead. The authors have not settled what the terms of the Truebones training data mean for the model. [A user's report](https://github.com/phongdaot/MocapAnything/issues/46) of BVHs that keep only 12 % of the movement did not repeat here (animals 60–139 %, people 55–116 %, leaving out a still-sitting clip). Seen in 3D Gen Studio |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) | SAM License | Open+ (V) | Per-frame; needs our own smoothing |
| [GVHMR](https://github.com/zju3dv/GVHMR) | PRL v1.0 | NC for animation (V) | Relicensed in 2026; excludes entertainment animation commercially |
| [GENMO](https://github.com/NVlabs/GENMO) | NVIDIA non-commercial | NC (V) | — |
| HaMeR, WiLoR | MIT code / CC BY-NC-ND; need MANO | NC (S) | Hand capture |
| MediaPipe Face Landmarker | Apache-2.0 | Open (S) | 52 ARKit blendshapes, CPU |
| NVIDIA Audio2Face-3D | MIT SDK / NVIDIA Open Model | Open+ (S) | Audio → ARKit blendshapes |
| [video2mocap](https://github.com/freddysae0/video2mocap) | Apache-2.0 | Open (V) | GEM-X + MediaPipe + foot-lock; very early; a reference design |

### Retargeting onto our rig

**Best pick:** our own retargeter in Python, no Blender (generated skeleton → SkinTokens rig by bone-name map, proportion-scaled root, foot IK from contact flags).

| Tool | Licence | Class | Notes |
|---|---|---|---|
| [toyxyz-blender-retargeter](https://github.com/toyxyz/toyxyz-blender-retargeter) | GPL-3.0+ | Open (V) | Handles proportions, stride and foot placement; auto bone matching; humanoid only |
| [ComfyUI-Kimodo-Bridge](https://github.com/GuardSkill/ComfyUI-Kimodo-Bridge) | Apache-2.0 | Open (V) | SOMA → Mixamo-named FBX; needs fbxsdkpy |
| [kimodo-mcp](https://github.com/wifimetas/kimodo-mcp) | Apache-2.0 | Open (V) | Kimodo → BVH → headless Blender, with foot-skate, jitter and loopability checks |
| [Rokoko Studio Live](https://github.com/Rokoko/rokoko-studio-live-blender) | LGPL/MIT (inconsistent) | Open | Large foot error reported |
| [UniMate](https://github.com/Friedrich-M/UniMate), AnyTop | MIT code / NC weights | NC (V / S) | Generate motion directly on any rig, creatures included. In the animate stage since 2026-12-19, see `docs/build-plan.md` |
| GMR, soma-retargeter | MIT / Apache | Open | Robots only |

Not researched: KeeMap, SAME, R2ET, MeshRet, Motion2Motion.

### Cleanup, creatures, secondary motion (mostly own work)

- **Foot lock:** Kimodo's and GEM-X's contact channels drive foot IK.
- **Looping:** no model makes seamless loops. Generate long, pick the best-matching cycle, close it with a blend or MotionBricks.
- **Root motion:** small custom step; no turnkey library.
- **Creatures:** UniMate / AnyTop (NC weights) are the only learned options; otherwise CC0 clips per archetype plus procedural motion.
- **Secondary motion:** our own spring-bone simulation baked into the clips, or VRM spring bones (MIT) at runtime; Wiggle Bones (Blender, GPL-3.0) as reference.

### Cloth (added 2026-12-21)

Our clothes are fused with the body and nothing is modelled under them, so a cloth solver needs the garment cut out, a body to collide with and pins at the waist or shoulders first. Engines play bones, so a simulated garment has to be fitted back onto bones before it goes into the clips. The springs on added bones (in Anazurie since 2026-12-21 for hair) come first; a solver is the better-looking second layer.

| Tool | What it does | Code / weights | Class | Notes |
|---|---|---|---|---|
| [NeDO](https://github.com/zhojyu/nedo) (NVIDIA and Dalian University of Technology, [paper](https://zhoujingyu.com/nedo.pdf), released 2026-12-06) | A learned iterative cloth solver, about 110K parameters: garments (triangle sheets joined by stitches, or tetrahedra for soft bodies) against a moving triangle-mesh body, with Divide-and-Truncate collisions from Newton, so no passing through the body, other layers or itself | Apache-2.0 code (V); the README gives the checkpoint no terms of its own; trained on HOOD, ContourCraft and VTO-Dataset garments with SMPL bodies | Open (code, V); weights unclear | **Used (2026-12-21) as the Clothes stage's NeDO motion, baked onto its bones; tried on the dancer, the wizard and the pirate (build plan). Stable once the garment is remeshed evenly, with no edges much shorter than the rest.** Any triangle mesh body; SMPL only for training. Pins and attachments to the body in its code (not described in the README). Writes per-frame vertex positions (`rollout.npz`). Faster than real time for a two-layer outfit on an RTX 4090 (authors); 5 iterations fail on breakdancing, 20 hold (a third-party benchmark). Training is self-supervised (the loss is the incremental potential), 48–98 min and 9–10 GB on an RTX 4090 (the README gives both), so we could train our own checkpoint on our own clips and garments. Python ≥ 3.12, torch 2.14.1, Warp 1.18. Two checkpoints of 462 KB in the repository itself, under its Apache-2.0 licence with no terms of their own: 2026-12-05 (the README's) and 2026-12-08. A third-party CPU copy ([darkaIO/nedo-full-cpu](https://huggingface.co/darkaIO/nedo-full-cpu)) calls the weights research-only; unconfirmed upstream. |
| [Dem Bones](https://github.com/electronicarts/dem-bones) (EA SEED) | Fits bone motion and skin weights to a sequence of meshes (smooth skinning decomposition) | BSD-3-Clause (S) | Open (S) | The usual way to turn a cloth simulation into bones an engine plays. The method is small enough to write ourselves in numpy against the skirt bones we add. |
| [Newton](https://github.com/newton-physics/newton) (NVIDIA, Disney, Google DeepMind) | GPU physics on Warp, with a classical cloth solver (VBD) | Apache-2.0 (S) | Open (S) | The engine NeDO's collision code comes from and is being added to as `SolverNeDO`; a classical baseline to measure NeDO against. |

### Clip libraries

| Library | Licence | Class |
|---|---|---|
| [Quaternius Universal Animation Library 1 & 2](https://quaternius.com/packs/universalanimationlibrary.html) | CC0 | Open (S) |
| [Mesh2Motion](https://github.com/scottpetrovic/mesh2motion-app) | MIT code, CC0 assets | Open (V) |
| 100STYLE | CC BY 4.0 | Open (S) |
| CMU mocap | free for all uses, no resale of the data | Open+ (S) |
| LAFAN1 (Ubisoft), Bandai Namco | CC BY-NC(-ND) | NC (V) |
| Mixamo | usable in a game; no redistribution or ML use | Open+ (S) |

---

## 14. Quantisation

| Model | Existing small builds | Candidate for our own |
|---|---|---|
| Direct3D-V3 | int8, ~3× smaller, "near-identical" (self-reported) | — |
| SkinTokens | int8 0.70 GB; GGUF F16/F32 | Q8/Q4 GGUF |
| TRELLIS.2 | GGUF Q4–Q8, fp8 | — |
| Hi3D | fp8, int8/nvfp4 in ComfyUI formats | GGUF |
| FLUX.2 klein, Qwen-Image-Edit-2511 | fp8 and GGUF | — |
| Kimodo text encoder (Llama-3-8B) | NF4 ~5.4 GB | int8 |
| HY-Motion text model (Qwen3-8B) | GGUF Q4_K_M 5.0 GB | HY-Motion DiT int8 |
| LATO.2 (3.58 GB) | none found | int8 |
| AniGen (~23 GB) | none found | int8, to reach 12 GB |
| SAM 3D Body backbone | none found | fp16/int8 |

No controlled quality-loss measurements were found for any of these.

---

## 15. Recommended stack and build order

| Stage | Best pick | Best open pick | Own work needed |
|---|---|---|---|
| Concept / turnaround | Qwen-Image 2.1 + Edit-2511 | MOSS-Image + klein 4B (in use) | A-pose step; turnaround views into texture. Turnaround now runs on Qwen-Image 2.1 (no download); Edit-2511 untried here (about 20 GB more disk) |
| Geometry | TRELLIS.2 → Direct3D-V3 (current) | same | Pixal3D multi-view added (option); better turnaround views; separate-head/part stage |
| Texture | UltraTex on klein 9B (current; decided) | TRELLIS.2 texture (in use, softer); UltraTex on klein 4B, if we retrain the LoRAs | Delight / material pass (Marigold IID) |
| Retopology | LATO.2 (best in the video's shape and bend tests) | same; AutoRemesher, QuadWild-BiMDF, QuadriFlow as alternates to test | Repair pass; our own bend test; joint loops |
| UVs | Own chart script + xatlas, no Blender | same | Seam generator / chart script |
| Low-poly bake | Own ray-cast baker in `stages/bake`, no Blender | same | Ray caster; colour, metallic, roughness, AO maps; cage measurement |
| Rig | SkinTokens (int8) | same; UniRig fallback | Weight clean-up, validation, fingers, face |
| Animation | HY-Motion | Kimodo; GEM-X for video | Retargeter, foot lock, loop closer, root motion |
| Export | Own GLB and FBX writers with skin and clips; packages for Godot, Unity and Unreal | same | Built as the `export` stage; engine imports still to be tried by hand |

**Build order:** retopology → UVs → low-poly bake → rig → animation and retargeting → engine export. The pipeline stays inside Anazurie with no Blender step.

---

## 16. Fit with Anazurie's stage system

- A stage is a folder with `stage.toml` and `run.py`, found by `load_all` in `app/server/src/manifest.rs` and sorted by `order`. `export` (order 5) must be renumbered to make room.
- Stage contract and helpers are in `stages/stagelib.py` (`previous_result`, `finish`, `require_free_gpu`).
- Alternative models within a stage are a string setting with `choices`, as in `stages/geometry/stage.toml` and `plan_steps` in `stages/geometry/run.py`.
- Optional stages use a `bool enabled` setting and finish with `{"skipped": True}`.
- Blender is not used by any stage (the FBX writer is `stages/fbxlib.py`). New stages should not depend on it; see section 10.
- UI: settings forms are built from the manifests, but the viewer's model list is fixed in `app/ui/src/App.svelte`, and `app/ui/src/lib/Viewer.svelte` has no `AnimationMixer`, so animations will not play until it is added.
- To add later: a per-model download button with licence acceptance, showing the licence class from this catalogue.

---

## 17. Open questions and unverified items

- LATO.2: output is triangles; as run here it needs no nvdiffrast. Still open: what its 8–12 separate pieces on the frog are, and its ~1 % folded edges.
- Weights licences left unstated: UltraTex, Pixal3D, HoloPart, OmniPart, PartCrafter, TripoSG.
- Whether VecShape's weights derive from Hunyuan3D 2.1 weights.
- Hunyuan3D-Part's licence name and territory clause.
- Licences of the parts TripoSplat and Idol download (DINOv3, FLUX.2 VAE / FLUX.2-dev, BiRefNet); whether their inference code needs a CUDA splat rasteriser.
- NeDO's checkpoint terms (none stated in its README; trained on HOOD, ContourCraft, VTO-Dataset and SMPL bodies); Dem Bones' and Newton's licences read second-hand.
- HairDeck's SAM 3 and DINOv3 terms; MoCapAnything V2's DINOv2 terms and what its Truebones training data means for the weights; MeshFlow's upstream code licence (the wrapper copies FAIR NC). Memory figures for MeshFlow.
- Whether rig-model training data (VRoid Hub, ModelsResource, Mixamo) encumbers their weights.
- Llama 3 terms for Kimodo's text encoder; ARDY's licence (read via search only).
- GEM-X's reported use of SAM 3D Body weights in its image-feature stage.
- AutoRemesher's Qt and TBB obligations; QuadWild-BiMDF's behaviour on 300k-triangle input.
- Every 12 GB memory figure and every speed figure.
- No independent late-2026 benchmark exists for geometry or texture models; those rankings are judgement from papers and community reports.

---

## 18. Sources

**Video and creator pages**
- https://youtu.be/ez31tgaVFfA
- https://pixel-artistry.com/ClaudeGameCharacter
- https://pixel-artistry.com/blog/local-character-pipeline/
- https://soldopen.org/

**Images, geometry, parts, texture**
- https://huggingface.co/Qwen/Qwen-Image-2.1
- https://huggingface.co/Qwen/Qwen-Image-Edit-2511
- https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B
- https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
- https://github.com/Tongyi-MAI/Z-Image
- https://github.com/microsoft/TRELLIS.2
- https://github.com/DreamTechAI/Direct3D-V3
- https://huggingface.co/MostAadTech/Direct3D-V3-int8
- https://github.com/hi3d-official/Hi3Dv1.0/blob/main/LICENSE
- https://github.com/DreamTechAI/VecShape/blob/main/NOTICE
- https://github.com/TencentARC/Pixal3D
- https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE
- https://github.com/VAST-AI-Research/TripoSG
- https://github.com/VAST-AI-Research/TripoSplat
- https://arxiv.org/abs/2605.16355
- https://github.com/speridlabs/idol-sdk
- https://huggingface.co/speridlabs/idol
- https://github.com/visualbruno/3DGenStudio
- https://github.com/hyz317/HairDeck
- https://huggingface.co/hyz317/HairDeck
- https://github.com/visualbruno/ComfyUI-HairDeck
- https://github.com/phongdaot/MocapAnything
- https://huggingface.co/kehong/MoCapAnythingV2-weights
- https://huggingface.co/prithivMLmods/QIE-2511-Studio-DeLight
- https://github.com/WLuLi/AlphaAnything
- https://huggingface.co/WLuLi/AlphaAnything
- https://github.com/facebookresearch/meshflow
- https://huggingface.co/facebook/meshflow
- https://github.com/stepfun-ai/Step1X-3D
- https://github.com/hyz317/StdGEN
- https://github.com/Tencent-Hunyuan/Hunyuan3D-Part
- https://github.com/nv-tlabs/PartField/blob/main/LICENSE
- https://github.com/rangeryx-66/CelloCut
- https://arxiv.org/abs/2605.17853
- https://github.com/Sandflow-ai/sand3d
- https://github.com/wrong-nebula/sculta
- https://github.com/wrong-nebula/hullyeah
- https://github.com/wgsxm/PartCrafter
- https://github.com/VAST-AI-Research/HoloPart
- https://github.com/HKU-MMLab/OmniPart
- https://github.com/yiboz2001/UltraTex
- https://github.com/visualbruno/ComfyUI-UltraTex
- https://github.com/ZebinHe/MaterialMVP
- https://github.com/huanngzh/MV-Adapter
- https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1
- https://github.com/sakalond/StableGen
- https://huggingface.co/briaai/RMBG-2.0
- https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
- https://github.com/JeffreyXiang/CuMesh

**Retopology, UVs, baking, dependencies**
- https://github.com/LoHhhha/LATO.2
- https://huggingface.co/0x4c48/LATO.2
- https://arxiv.org/abs/2607.10623
- https://github.com/sakalond/ComfyUI-LATO2
- https://github.com/pixelartistry/LATO.2-Windows
- https://github.com/zhaorw02/DeepMesh
- https://github.com/sail-sg/TreeMeshGPT
- https://github.com/buaacyw/MeshAnythingV2
- https://github.com/jhkim0759/FastMesh
- https://github.com/Tencent-Hunyuan/bpt
- https://github.com/MayMhappy/MeshRipple
- https://github.com/AidenZhao/QuadLoom
- https://github.com/huxingyi/autoremesher
- https://github.com/cgg-bern/quadwild-bimdf
- https://github.com/nicopietroni/quadwild
- https://github.com/ksami/QRemeshify
- https://github.com/3dlg-hcvc/lcqremesh
- https://arxiv.org/abs/2612.14255
- https://github.com/Graphic-Kiliani/QuadLink
- https://arxiv.org/abs/2610.19777
- https://arxiv.org/abs/2604.27329
- https://github.com/hjwdzh/QuadriFlow
- https://github.com/wjakob/instant-meshes
- https://github.com/jpcy/xatlas
- https://github.com/microsoft/UVAtlas
- https://github.com/liminchen/OptCuts
- https://github.com/EricWang12/PartUV
- https://meshy-dev.github.io/seamflow/
- https://github.com/Mstafa-awad/LODTailor-Bake-Forger
- https://docs.comfy.org/built-in-nodes/BakeNormalMapFromMesh
- https://raw.githubusercontent.com/NVlabs/nvdiffrast/main/LICENSE.txt
- https://github.com/facebookresearch/DRTK
- https://github.com/NVIDIAGameWorks/kaolin

**Rigging**
- https://github.com/VAST-AI-Research/SkinTokens
- https://huggingface.co/VAST-AI/SkinTokens
- https://arxiv.org/abs/2602.04805
- https://github.com/Aero-Ex/ComfyUI-SkinTokens
- https://github.com/stevelittlefish/ComfyUI-SkinTokens-NoBlender
- https://github.com/Rizzlord/ComfyUI-SkinToken
- https://github.com/localai-org/skin-tokens.cpp
- https://github.com/VAST-AI-Research/UniRig
- https://github.com/Seed3D/Puppeteer
- https://github.com/Seed3D/MagicArticulate
- https://github.com/jasongzy/Make-It-Animatable
- https://github.com/Isabella98Liu/RigAnything
- https://github.com/yfde/Anymate
- https://github.com/VAST-AI-Research/AniGen
- https://github.com/zhan-xu/RigNet
- https://github.com/rin-23/RobustSkinWeightsTransferCode
- https://github.com/meshonline/Surface-Heat-Diffuse-Skinning
- https://github.com/fernandotonon/QtMeshEditor
- https://github.com/H0wZy/captureforge

**Animation**
- https://github.com/zhojyu/nedo
- https://zhoujingyu.com/nedo/
- https://magica.com/news/nedo-learned-cloth-solver-collision-checks
- https://github.com/electronicarts/dem-bones
- https://github.com/newton-physics/newton
- https://github.com/Tencent-Hunyuan/HY-Motion-1.0
- https://huggingface.co/tencent/HY-Motion-1.0/blob/main/LICENSE.txt
- https://github.com/Tencent-Hunyuan/HY-Motion-1.0/issues/49
- https://github.com/jtydhr88/ComfyUI-HY-Motion1
- https://github.com/Aero-Ex/ComfyUI-HyMotion
- https://github.com/nv-tlabs/kimodo
- https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2
- https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
- https://research.nvidia.com/labs/sil/projects/ardy/
- https://github.com/NVlabs/motionbricks
- https://github.com/NVlabs/gem-x
- https://github.com/NVlabs/GENMO
- https://github.com/facebookresearch/sam-3d-body
- https://raw.githubusercontent.com/zju3dv/GVHMR/main/LICENSE
- https://github.com/freddysae0/video2mocap
- https://github.com/EricGuo5513/momask-codes
- https://github.com/Friedrich-M/UniMate
- https://github.com/toyxyz/toyxyz-blender-retargeter
- https://github.com/GuardSkill/ComfyUI-Kimodo-Bridge
- https://github.com/wifimetas/kimodo-mcp
- https://github.com/Rokoko/rokoko-studio-live-blender
- https://quaternius.com/packs/universalanimationlibrary.html
- https://github.com/scottpetrovic/mesh2motion-app
- https://github.com/ubisoft/ubisoft-laforge-animation-dataset
- https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset
