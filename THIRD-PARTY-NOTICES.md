# Third-party notices

Anazurie itself is under the GNU General Public License, version 3 ([LICENSE](LICENSE)). This file lists the work of others that is included in this repository, and points to what the setup scripts download.

## Included in this repository

### Direct3D-V3 prompts

`stages/enhance/prompts/clay.txt` and `stages/enhance/prompts/normal.txt` are unchanged copies of `assets/prompt.txt` and `assets/prompt_normal.txt` from [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3), under this licence:

```
MIT License

Copyright (c) 2026 Direct3D-V3 contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Direct3D-V3's forward pass with less memory

`stages/geometry/lean_forward.py` is adapted from `direct3d/models/lean.py` in Igor Aherne's fork of Direct3D-V3, made for [spellcast3d](https://github.com/IgorAherne/spellcast3d) (commit a51e6aa). It is under the same MIT licence as above, with the same copyright line. What was changed is listed at the top of the file.

### Networks and mesh tools written after ComfyUI

Anazurie runs its models with its own programs. Most of the networks in `stages/native`, the mesh tools in `stages/native/mesh`, and the files that lead through each model (`stages/*lib.py`, `stages/texture/run.py` and `stages/animate/hymotion.py`) were written after [ComfyUI](https://github.com/comfyanonymous/ComfyUI) v0.48.2, which is under the GNU General Public License, version 3, like Anazurie. Each file says at its top which part of ComfyUI it follows and what was changed.

Much of that code comes from others in turn, and keeps their licences:

| Work | Copyright | Licence | Where |
|---|---|---|---|
| [FLUX.2](https://github.com/black-forest-labs/flux2): the drawing network and its VAE | Black Forest Labs | Apache-2.0, [text](stages/native/flux2.LICENSE) | `stages/native/flux2.py` |
| [Transformers](https://github.com/huggingface/transformers): Qwen3, Qwen3-VL, Qwen3.5, DINOv2, DINOv3 and CLIP | The Hugging Face team; the Qwen team, Alibaba Group; Meta AI; the OpenAI team authors | Apache-2.0, [text](stages/native/flux2.LICENSE) | `flux2.py`, `qwen.py`, `moss.py`, `dinov2.py`, `dinov3.py` and `skintokens/writing.py` in `stages/native`; `stages/animate/hymotion.py` |
| [Diffusers](https://github.com/huggingface/diffusers): the drawing network of Qwen-Image 2.1 | 2025 Qwen-Image Team, The InstantX Team and The HuggingFace Team | Apache-2.0, [text](stages/native/flux2.LICENSE) | `stages/native/qwen.py` |
| [Wan 2.2](https://github.com/Wan-Video/Wan2.2): the layout of the VAE | 2024-2025 The Alibaba Wan Team Authors | Apache-2.0, [text](stages/native/flux2.LICENSE) | `stages/native/qwen.py` |
| [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT): the drawing network | OpenMOSS Team | Apache-2.0, [text](stages/native/flux2.LICENSE) | `stages/native/moss.py` |
| [NAF](https://github.com/valeoai/NAF) | valeo.ai | Apache-2.0, [text](stages/native/flux2.LICENSE) | `stages/native/dinov3.py` |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | 2024 ZhengPeng | MIT, [text](stages/native/birefnet.LICENSE) | `stages/native/birefnet.py` |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | Microsoft Corporation | MIT, [text](stages/native/trellis2.LICENSE) | `trellis2.py`, `trellis2_sparse.py` and `trellis2_vae.py` in `stages/native` |
| [Pixal3D](https://github.com/TencentARC/Pixal3D): the views, seen from the cells of the grid | 2026 Tencent | MIT, [text](stages/native/pixal3d.LICENSE) | `stages/native/trellis2.py` |
| [SkinTokens](https://github.com/VAST-AI-Research/SkinTokens), by way of [ComfyUI-SkinTokens](https://github.com/Aero-Ex/ComfyUI-SkinTokens) by Aero-Ex | 2025 VAST-AI-Research | MIT, [text](stages/native/skintokens/LICENSE) | `stages/native/skintokens` |

The mesh tools follow the methods of [CuMesh](https://github.com/JeffreyXiang/CuMesh) (closing a surface by dual contouring) and CelloCut ([arXiv 2605.17853](https://arxiv.org/abs/2605.17853)) as ComfyUI does. No code was copied from either project directly.

The kernels for the graphics card in `stages/native/kernels.py` are our own. Their attention follows Sol-Attn ([arXiv 2607.24027](https://arxiv.org/abs/2607.24027)), and was written after reading the version of it in ComfyUI's comfy-kitchen (Apache-2.0), whose way of rounding they follow too. No code was copied from it.

### Word lists

`stages/assets/qwen_merges.txt` and `stages/assets/qwen35_words.txt.xz` are the word lists of the Qwen models, by the Qwen team, Alibaba Group, under Apache-2.0 ([text](stages/assets/qwen_merges.LICENSE)).

### Fonts

The page carries one font, under the SIL Open Font License, version 1.1. The files are unchanged copies of the Latin and extended Latin files from [Fontsource](https://github.com/fontsource/font-files), and a copy of the licence, `OFL.txt`, lies beside them.

- **Instrument Sans**: the `.woff2` files in `app/ui/src/page/fonts/`, from [instrument-sans](https://github.com/Instrument/instrument-sans).

```
Copyright 2022 The Instrument Sans Project Authors (https://github.com/Instrument/instrument-sans)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
http://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

## Built into the page and the server

Building Anazurie links in open-source libraries that are fetched at build time and are not kept here: [three.js](https://github.com/mrdoob/three.js) and [Svelte](https://github.com/sveltejs/svelte) (both MIT) in the page, and the Rust crates named in `app/server/Cargo.lock` (MIT, Apache-2.0, BSD and similar permissive licences) in the server. One of them is [foil](https://github.com/codepawl/foil) (MIT, Copyright (c) 2026 CodePawl), which packs and unwraps the low-poly UVs. Another is [ufbx](https://github.com/ufbx/ufbx-rust) (MIT or Unlicense, by Samuli Raivio), which reads the FBX animation files you add. Anyone who passes on a built copy has to include those libraries' notices with it.

## Downloaded when you set Anazurie up

None of this is part of the repository. Each item is downloaded to the user's machine and stays under its own licence.

| Program | Licence | How it is used |
|---|---|---|
| [uv](https://github.com/astral-sh/uv), [Node.js](https://github.com/nodejs/node), [pnpm](https://github.com/pnpm/pnpm), [Rust](https://github.com/rust-lang/rust) | MIT or Apache-2.0; MIT; MIT; MIT or Apache-2.0 | Fetched by `install.sh` into `.programs` when the computer does not have them; Anazurie is built with them |
| [ComfyUI-LATO2](https://github.com/sakalond/ComfyUI-LATO2) | GPL-3.0 | Its runner is started as a separate program |
| [LATO.2](https://github.com/LoHhhha/LATO.2) | MIT | Run by ComfyUI-LATO2 |
| [AutoRemesher](https://github.com/huxingyi/autoremesher) 1.2.0 | MIT; the Qt libraries inside its AppImage LGPL-3.0, as separate shared libraries | Started as a separate program by the low-poly stage, when chosen |
| [Hullyeah](https://github.com/wrong-nebula/hullyeah) 0.4.0 | MIT or Apache-2.0 | Started as a separate program by the export stage, for collision shapes |
| [meshoptimizer](https://github.com/zeux/meshoptimizer) 1.3 | MIT | Its simplifier, built from source by `setup-bridge.sh` into a shared library that the export stage loads, for levels of detail |
| [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) | MIT | Loaded by the geometry and cut-out stages |
| [BiRefNet-V2](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K) | MIT | Loaded by the cut-out stage |
| [BEN3](https://github.com/PramaLLC/BEN3) | MIT, says its README; there is no licence file | Loaded by the cut-out stage |
| [VecShape](https://github.com/DreamTechAI/VecShape) | MIT, except parts adapted from FlashVDM (region attention in `decoder.py`, grid evaluation in `mesh.py`), which are under the Tencent Hunyuan FlashVDM Community License. That licence does not apply in the EU, the UK or South Korea. | Installed with the geometry stage; runs only when chosen as the rough-shape model |
| [ComfyUI-Hi3D](https://github.com/Aero-Ex/ComfyUI-Hi3D) | Hi3D Open License Agreement 1.0; parts of TRELLIS, Pointcept and O-CNN in it MIT, FlexiCubes Apache-2.0 | Hi3D's own code in it is loaded by the geometry stage when Hi3D is chosen. The licence limits what it may be used for, so none of it is in this repository |
| [ComfyUI-HyMotion](https://github.com/Aero-Ex/ComfyUI-HyMotion) | States MIT; its folder `hymotion` appears to be Tencent's own code, which we treat as under the Tencent HY-Motion Community License | The network, the body and the prompt texts in `hymotion` are loaded by the animate stage when HY-Motion is chosen. None of them is in this repository |
| [Kimodo](https://github.com/nv-tlabs/kimodo) | Apache-2.0 | Run by the animate stage when chosen as the motion model |
| [MoCapAnything V2](https://github.com/phongdaot/MocapAnything) | MIT | Its network is loaded by the animate stage to read a motion from a video |
| [UniMate](https://github.com/Friedrich-M/UniMate) | MIT | Its network is loaded by the animate stage to move creatures |
| [GeoSAM2](https://github.com/VAST-AI-Research/GeoSAM2), with [SAM 2](https://github.com/facebookresearch/sam2) | Apache-2.0 | Its network is loaded by the parts stage to find the part you click on |
| [PartLLM](https://github.com/czvvd/PartLLM), with parts of Transformers, Utonia and verl | Apache-2.0 | Run by the parts stage to find the parts of a model |

Python packages, including NVIDIA's CUDA libraries, are installed from their publishers under their own terms.

Copies of the models are kept in a separate repository, [anazurie-models](https://huggingface.co/AEmotionStudio/anazurie-models), with each model's licence and notices beside it.

The models' licences are listed under [Licences in the guide](docs/guide.md#licences).
