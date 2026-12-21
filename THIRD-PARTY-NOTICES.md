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

## Built into the page and the server

Building Anazurie links in open-source libraries that are fetched at build time and are not kept here: [three.js](https://github.com/mrdoob/three.js) and [Svelte](https://github.com/sveltejs/svelte) (both MIT) in the page, and the Rust crates named in `app/server/Cargo.lock` (MIT, Apache-2.0, BSD and similar permissive licences) in the server. One of them is [foil](https://github.com/codepawl/foil) (MIT, Copyright (c) 2026 CodePawl), which packs and unwraps the low-poly UVs. Another is [ufbx](https://github.com/ufbx/ufbx-rust) (MIT or Unlicense, by Samuli Raivio), which reads the FBX animation files you add. Anyone who passes on a built copy has to include those libraries' notices with it.

## Downloaded when you set Anazurie up

None of this is part of the repository. Each item is downloaded to the user's machine and stays under its own licence.

| Program | Licence | How it is used |
|---|---|---|
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | GPL-3.0 | Started as a separate program, spoken to over local HTTP |
| [ComfyUI-LATO2](https://github.com/sakalond/ComfyUI-LATO2) | GPL-3.0 | Its runner is started as a separate program |
| [LATO.2](https://github.com/LoHhhha/LATO.2) | MIT | Run by ComfyUI-LATO2 |
| [AutoRemesher](https://github.com/huxingyi/autoremesher) 1.2.0 | MIT; the Qt libraries inside its AppImage LGPL-3.0, as separate shared libraries | Started as a separate program by the low-poly stage, when chosen |
| [Hullyeah](https://github.com/wrong-nebula/hullyeah) 0.4.0 | MIT or Apache-2.0 | Started as a separate program by the export stage, for collision shapes |
| [meshoptimizer](https://github.com/zeux/meshoptimizer) 1.3 | MIT | Its simplifier, built from source by `setup-bridge.sh` into a shared library that the export stage loads, for levels of detail |
| [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) | MIT | Loaded by the geometry and cut-out stages |
| [BEN3](https://github.com/PramaLLC/BEN3) | MIT, says its README; there is no licence file | Loaded by the cut-out stage |
| [VecShape](https://github.com/DreamTechAI/VecShape) | MIT, except parts adapted from FlashVDM (region attention in `decoder.py`, grid evaluation in `mesh.py`), which are under the Tencent Hunyuan FlashVDM Community License. That licence does not apply in the EU, the UK or South Korea. | Installed with the geometry stage; runs only when chosen as the rough-shape model |
| [ComfyUI-Hi3D](https://github.com/Aero-Ex/ComfyUI-Hi3D) | Hi3D Open License Agreement 1.0 | Optional ComfyUI nodes |
| [ComfyUI-SkinTokens](https://github.com/Aero-Ex/ComfyUI-SkinTokens) | MIT | Optional ComfyUI nodes |
| [ComfyUI-HyMotion](https://github.com/Aero-Ex/ComfyUI-HyMotion) | States MIT; the HY-Motion model it runs has its own licence | Optional ComfyUI nodes |
| [Kimodo](https://github.com/nv-tlabs/kimodo) | Apache-2.0 | Run by the animate stage when chosen as the motion model |
| [UniMate](https://github.com/Friedrich-M/UniMate) | MIT | Its network is loaded by the animate stage to move creatures |
| [PartLLM](https://github.com/czvvd/PartLLM), with parts of Transformers, Utonia and verl | Apache-2.0 | Run by the parts stage to find the parts of a model |

Python packages, including NVIDIA's CUDA libraries, are installed from their publishers under their own terms.

Copies of the models are kept in a separate repository, [anazurie-models](https://huggingface.co/AEmotionStudio/anazurie-models), with each model's licence and notices beside it.

The models' licences are listed under [Licences in the README](README.md#licences).
