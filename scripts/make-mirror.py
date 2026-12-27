"""Copy the models Anazurie uses to a Hugging Face repository of our own.

    stages/texture/.venv/bin/python scripts/make-mirror.py <account/repo> <folder with licence texts> [folder of the mirror]...

For the maintainer, not for users. The files are copied inside Hugging Face, at
fixed versions, so only the few we made ourselves are uploaded from this
computer. Afterwards stages/mirror.json lists every file with its size and
SHA-256. With folders named, only those are filled; the others and HY-Motion stay as
they are. Anazurie downloads from the mirror, and from the originals only when it fails.

HY-Motion's own weights go to a second repository, <account>/anazurie-hy-motion,
because its licence applies only outside the EU, the UK and South Korea. Its page
says so; who may use it is for each user to check.
"""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi

ROOT = Path(__file__).resolve().parent.parent
COMFY = ROOT / "models" / "comfy"
TRELLIS = ("Comfy-Org/TRELLIS.2", "430a9d09b2416687018c8fe8edced2ad4858a439")
ULTRATEX = ("Comfy-Org/UltraTex", "42368baa82740df7888146a94989eb9f566651bd")
QWEN = ("Comfy-Org/Qwen-Image-2.1", "aacf31a6d48e707f352ecba714cee0680da3479b")
KLEIN = ("Comfy-Org/Flux-2-Klein-4B", "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965")
MOSS = ("Comfy-Org/MOSS-Image", "2929efe3cdd506c0a430bcfca70a9a8d805cc095")
DIRECT3D = ("wushuang98/Direct3D-V3-1.1", "3df0baaf29128ec512e878e4d630489aec72a85d")
VECSHAPE = ("wushuang98/VecShape", "91ce3b055dd3564e5db9f519e5a63195ce640050")
LATO = ("0x4c48/LATO.2", "c6d7893da011f279325d81d63ac30820f6706f80")
SKIN = ("Aero-Ex/ComfyUI-SkinToken", "7dc9fa35c5255f485b3681e837d8dac827709cda")
MOTION = ("Aero-Ex/Hy-Motion1.0", "7d81be2d8f85c06f60ca2f90fbbf6bff1db82b6a")
KIMODO = ("nvidia/Kimodo-SOMA-RP-v1.2", "0e3c89024d896064b6851201373f7834784a386b")
QWEN_SMALL = ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")
UNIMATE = ("Linzhan/UniMate", "12bbb516dea4216c4b3576f78fb5b459593061cd")
FLAN = ("google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2")
ADAPTER = ("ubaada/kimodo-qwen3-0.6b-adapter", "96a6b9eb31a396d2c3600e874cada0a82a0ea94d")

HAIRDECK = ("hyz317/HairDeck", "7d2e07c5b4b22fbffa2df58d20b242db035ed69c")
MOCAP = ("kehong/MoCapAnythingV2-weights", "4b8c28e69aea9e39610264818d83153d59219bd6")
GEOSAM = ("VAST-AI/GeoSAM2", "ba92f5f50418f2fe9af1078448b63176df13b1ee")
PARTLLM = ("Czvvd/PartLLM", "0c546a88ca52cced296200e173c8961b8f2ca0ba")
T5 = ("google-t5/t5-base", "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1")
FACE = ROOT / "stages/face/vendor"
CLIPS = ROOT / "stages/animate/vendor/mesh2motion"


def clips_archive() -> Path:
    """The Mesh2Motion files that scripts/setup-library.sh takes from its repository, in one file."""
    path = Path(tempfile.mkdtemp()) / "mesh2motion.tar"
    with tarfile.open(path, "w") as tar:
        for name in ("LICENSE-CC0.md", "manifest.json", "files.txt", "glb", "videos"):
            for file in [CLIPS / name] if (CLIPS / name).is_file() else sorted(f for f in (CLIPS / name).rglob("*") if f.is_file()):
                entry = tarfile.TarInfo(str(file.relative_to(CLIPS)))
                entry.size, entry.mode = file.stat().st_size, 0o644
                with file.open("rb") as f:
                    tar.addfile(entry, f)
    return path


# folder: (title, licence, where it comes from, licence files {name in repo: name in the given folder},
#          [(source repo and version, files; a name ending in / is a whole folder)], {name in repo: local file}, extra notice)
FOLDERS: dict[str, tuple] = {
    "birefnet": ("BiRefNet", "MIT", "ZhengPeng7/BiRefNet", {"LICENSE": "birefnet"},
                 [(("Comfy-Org/BiRefNet", "884af709e9b795d89dafbf97f29c8d6a2386f5c6"), ["background_removal/birefnet.safetensors"]),
                  (("ZhengPeng7/BiRefNet", "ee8863f3d5a45cee9a24359528309b5b8b8ced06"), ["BiRefNet_config.py", "birefnet.py", "config.json", "model.safetensors"])], {}, ""),
    "ben3": ("BEN3", "MIT; it contains DINOv3, under the DINOv3 License", "PramaLLC/BEN3", {"LICENSE-DINOv3.md": "dino.md"},
             [(("PramaLLC/BEN3", "65375e59851e9ce58ca5033bfa44f4ff75aa00d5"), ["ben3.safetensors"])], {},
             "BEN3, by Prama LLC, from https://github.com/PramaLLC/BEN3 and https://huggingface.co/PramaLLC/BEN3. This file is unchanged.\n\n"
             "Its makers publish no licence file. Their README says: \"The BEN3 implementation and publicly released hypothesis generator are released under the MIT License, "
             "subject to applicable third-party licensing terms.\" The model contains Meta's DINOv3 ViT-B/16 encoder; see LICENSE-DINOv3.md."),
    "birefnet-v2": ("BiRefNet-V2, the DIS5K weights", "MIT; it contains DINOv3, under the DINOv3 License", "ZhengPeng7/BiRefNet-V2-DIS5K", {},
                    [(("ZhengPeng7/BiRefNet-V2-DIS5K", "aac41a2f9b42a1a43b6b386f938c8dfbad41e91f"),
                      ["LICENSE", "LICENSE-DINOv3.md", "config.json", "configuration_birefnet_v2.py", "blocks_birefnet_v2.py", "modeling_birefnet_v2.py", "model.safetensors"])], {},
                    "BiRefNet-V2, by Peng Zheng, from https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K. These files are unchanged. The model contains Meta's DINOv3 ViT-L/16 encoder; see LICENSE-DINOv3.md."),
    "dinov3": ("DINOv3", "DINOv3 License", "facebookresearch/dinov3", {"LICENSE.md": "dino.md"},
               [(("VAST-AI/TripoSplat", "56a96e603204ec410c4da60c13ea4fa09a2169a9"), ["clip_vision/dino_v3_vit_h.safetensors"])],
               {"vith16plus/config.json": ROOT / "models/dinov3-vith16plus/config.json", "vith16plus/model.safetensors": ROOT / "models/dinov3-vith16plus/model.safetensors"},
               "vith16plus/ was converted by Anazurie from clip_vision/dino_v3_vit_h.safetensors to the layout of the transformers library; the values are unchanged."),
    "trellis2": ("TRELLIS.2", "MIT; the image encoder in clip_vision/ is DINOv3, under the DINOv3 License", "microsoft/TRELLIS.2-4B",
                 {"LICENSE": "trellis2", "LICENSE-DINOv3.md": "dino.md"},
                 [(TRELLIS, ["diffusion_models/trellis_2_int8_convrot.safetensors", "vae/trellis_2_shape_vae_bf16.safetensors",
                             "vae/trellis_2_texture_vae_bf16.safetensors", "clip_vision/dino_v3_vit_l.safetensors"])], {}, ""),
    "pixal3d": ("Pixal3D", "MIT; the image encoder in clip_vision/ contains DINOv3, under the DINOv3 License", "TencentARC/Pixal3D",
                {"LICENSE": "pixal3d", "NOTICE": "pixal3d.notice", "LICENSE-DINOv3.md": "dino.md"},
                [(("Comfy-Org/Pixal3D", "18e1dedea2294d98e81a74897e6e760fb268ac07"),
                  ["diffusion_models/pixal3d_multiview_int8_convrot.safetensors", "clip_vision/dino_v3_L_naf_fp32.safetensors"])], {}, ""),
    "direct3d-v3": ("Direct3D-V3", "MIT", "wushuang98/Direct3D-V3-1.1", {}, [(DIRECT3D, ["LICENSE", "config.json", "model_index.json", "shape_transformers_512/",
                    "shape_transformers_1024/", "shape_transformers_1536/", "*.json"])], {}, ""),
    "vecshape": ("VecShape", "MIT", "wushuang98/VecShape", {}, [(VECSHAPE, ["LICENSE", "config.json", "model_index.json", "dit/", "vae_decoder/"])], {}, ""),
    "hi3d": ("Hi3D, reduced to INT8", "Hi3D Open License Agreement 1.0; DINOv2 Apache-2.0; CLIP MIT", "hi3d-official/Hi3Dv1.0",
             {"LICENSE": "hi3d.txt", "NOTICE": "hi3d.notice", "THIRD_PARTY_LICENSES.md": "hi3d.third", "LICENSE-DINOv2": "dinov2", "LICENSE-CLIP": "clip"},
             [(("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"), ["model.safetensors=clip_vision/dinov2-large.safetensors"]),
              (("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"), ["model.safetensors=clip_vision/clip-vit-large-patch14.safetensors"])],
             {"checkpoints/hi3d_v1_int8.safetensors": COMFY / "checkpoints/hi3d_v1_int8.safetensors"},
             "checkpoints/hi3d_v1_int8.safetensors is a MODIFIED version: the official Hi3D v1.0 weights, reduced to INT8 and put in one file with the converter of ComfyUI-Hi3D. "
             "It is not an official Hi3D product. Use is subject to the Acceptable Use Policy in Schedule 1 of LICENSE."),
    "ultratex": ("UltraTex on FLUX.2 klein base 9B", "FLUX Non-Commercial License v2.1 (the model and everything made from it); UltraTex's own work MIT",
                 "black-forest-labs/FLUX.2-klein-base-9B and yiboz2001/UltraTex", {"LICENSE.md": "flux", "LICENSE-UltraTex": "ultratex"},
                 [(ULTRATEX, ["diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors", "loras/", "embeddings/", "vae/ultratex_flux2_vae_fp32.safetensors"])], {},
                 "This FLUX Model is licensed by Black Forest Labs Inc. under the FLUX Non-Commercial License. Copyright Black Forest Labs Inc. IN NO EVENT SHALL BLACK FOREST LABS INC. "
                 "BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH USE OF THIS MODEL.\n\n"
                 "The FLUX model here has been MODIFIED (reduced to INT8, and fine-tuned for texturing in the LoRA files) and is not an official product of Black Forest Labs. Any right to use it "
                 "is granted to you directly by Black Forest Labs Inc. under that licence. NON-COMMERCIAL USE ONLY."),
    "qwen-image": ("Qwen-Image 2.1", "Qwen Research License", "Qwen/Qwen-Image-2.1", {"LICENSE": "qwen.txt"},
                   [(QWEN, ["diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "vae/qwen_image_2.1_vae_bf16.safetensors"])], {},
                   "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.\n\n"
                   "These files were MODIFIED by Comfy-Org: reduced to INT8 and repackaged for ComfyUI. NON-COMMERCIAL USE ONLY."),
    "flux-klein-4b": ("FLUX.2 klein 4B", "Apache-2.0", "black-forest-labs/FLUX.2-klein-4B", {"LICENSE.md": "klein4b"},
                      [(("black-forest-labs/FLUX.2-klein-4b-fp8", "5b4408e59397a4a37ccb46afe426d8ed86379441"), ["flux-2-klein-4b-fp8.safetensors"]),
                       (KLEIN, ["split_files/text_encoders/qwen_3_4b_fp4_flux2.safetensors", "split_files/vae/flux2-vae.safetensors"])], {}, ""),
    "moss-image": ("MOSS-Image", "Apache-2.0", "OpenMOSS-Team/MOSS-Image-SFT", {"LICENSE": "moss"},
                   [(MOSS, ["diffusion_models/moss_image_sft_int8_convrot.safetensors", "text_encoders/qwen3.5_9b_int8_convrot.safetensors", "vae/flux2-vae.safetensors"])], {}, ""),
    "lato2": ("LATO.2", "MIT; DINOv2 Apache-2.0", "LoHhhha/LATO.2", {"LICENSE": "lato2", "LICENSE-DINOv2": "dinov2"},
              [(LATO, ["vflow.pt", "vvae.pt", "offset_head.pt", "tflow.pt", "tvae.pt", "voxel_encoder.pt"])],
              {"dinov2/dinov2_vitl14_reg4_pretrain.pth": ROOT / "models/lato2/dinov2/checkpoints/dinov2_vitl14_reg4_pretrain.pth"}, ""),
    "skintokens": ("SkinTokens", "MIT", "VAST-AI/SkinTokens", {"LICENSE": "skintokens"},
                   [(SKIN, ["checkpoints/skintokens_bf16.safetensors", "checkpoints/skintokens_int8_convrot.safetensors"])], {}, ""),
    "hy-motion-text-encoders": ("Text encoders that HY-Motion uses (Qwen3-8B and CLIP)", "Apache-2.0 (Qwen3-8B); MIT (CLIP)", "Qwen/Qwen3-8B and openai/CLIP",
                                {"LICENSE-Qwen3": "qwen3", "LICENSE-CLIP": "clip"},
                                [(MOTION, ["text_encoders/Qwen3-8B_fp8.safetensors", "text_encoders/clip-vit-large-patch14.safetensors"])], {},
                                "HY-Motion itself is in a repository of its own, anazurie-hy-motion, because its licence applies only outside the EU, the UK and South Korea."),
    "kimodo": ("Kimodo-SOMA-RP v1.2", "NVIDIA Open Model License", "nvidia/Kimodo-SOMA-RP-v1.2", {},
               [(KIMODO, ["LICENSE", "config.yaml", "model.safetensors", "stats/"])], {},
               "Licensed by NVIDIA Corporation under the NVIDIA Open Model License"),
    "kimodo-text-encoder": ("A small text encoder for Kimodo (Qwen3-Embedding-0.6B with an adapter)", "Apache-2.0", "Qwen/Qwen3-Embedding-0.6B and ubaada/kimodo-qwen3-0.6b-adapter",
                            {"LICENSE": "qwen3"},
                            [(QWEN_SMALL, [f"{n}=base/{n}" for n in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "model.safetensors")]),
                             (ADAPTER, ["config.json=adapter/config.json", "adapter.safetensors=adapter/adapter.safetensors"])], {}, ""),
    "unimate": ("UniMate", "CC BY-NC 4.0", "Linzhan/UniMate", {},
                [(UNIMATE, ["LICENSE", *(f"{m}/{n}" for m, step in (("unimate_uniml3d_f60_v3", 150000), ("unimate_truebones_f60_v2", 80000))
                                         for n in ("config.json", "dataset_stats.npy", f"checkpoints/checkpoint_step_{step}.pt"))])], {},
                "UniMate, Copyright (c) 2026 Linzhan Mou, from https://github.com/Friedrich-M/UniMate and https://huggingface.co/Linzhan/UniMate. Licensed under the Creative Commons "
                "Attribution-NonCommercial 4.0 International License, https://creativecommons.org/licenses/by-nc/4.0/. These files are unchanged. NON-COMMERCIAL USE ONLY."),
    "flan-t5-base": ("FLAN-T5 base, the text encoder that UniMate uses", "Apache-2.0", "google/flan-t5-base", {"LICENSE": "apache2"},
                     [(FLAN, ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model"])], {}, ""),
    "hairdeck": ("HairDeck, point-cloud route, with Dora-VAE 1.1's shape encoder", "Apache-2.0", "hyz317/HairDeck and Seed3D/Dora-VAE-1.1", {"LICENSE": "hairdeck", "LICENSE-Dora": "apache2"},
                 [(HAIRDECK, ["ckpt/pointcloud_model/model.safetensors", "ckpt/chain_model/model.safetensors", "ckpt/card_vae/model.safetensors", "ckpt/card_vae/stats.json",
                              "ckpt/card_vae/latent_stats.json", "ckpt/card_vae/latent_stats_head.json", "data/token_stats.json", "data/token_stats_head.json", "data/spring/chain_stats_head.json"])],
                 {"dora_vae_1_1_shape_model.safetensors": ROOT / "stages/hair/vendor/root/third_party/weights/dora_vae_1_1/dora_vae_1_1_shape_model.safetensors"},
                 "dora_vae_1_1_shape_model.safetensors is a MODIFIED version: the shape encoder taken out of dora_vae_1_1.ckpt of https://huggingface.co/Seed3D/Dora-VAE-1.1 with HairDeck's own converter; "
                 "the values are unchanged. The other files are unchanged."),
    "mocapanything": ("MoCapAnything V2", "MIT", "kehong/MoCapAnythingV2-weights", {"LICENSE": "mocapanything"}, [(MOCAP, ["video2pos2rot_epoch60.pt"])], {},
                      "This file is unchanged. Its page names the MIT License. Its makers' notice says that the animal motion data it learnt from is derived from Truebones Zoo and subject to Truebones' terms; see the end of LICENSE."),
    # Its weights are the ones in hi3d/clip_vision already.
    "dinov2-large": ("DINOv2 ViT-L/14, the picture reader of MoCapAnything (settings only; the weights are in hi3d/clip_vision)", "Apache-2.0", "facebook/dinov2-large", {"LICENSE": "dinov2"},
                     [(("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"), ["config.json"])], {}, ""),
    "t5-base": ("T5 base, the text reader of MoCapAnything", "Apache-2.0", "google-t5/t5-base", {"LICENSE": "apache2"}, [(T5, ["config.json", "model.safetensors", "tokenizer.json"])], {}, ""),
    "geosam2": ("GeoSAM2", "Apache-2.0", "VAST-AI/GeoSAM2", {"LICENSE": "geosam2", "NOTICE": "geosam2.notice"}, [(GEOSAM, ["geosam2-bf16.pt"])], {}, ""),
    "partllm": ("PartLLM", "Apache-2.0; the Utonia encoder inside it CC BY-NC 4.0, so non-commercial", "Czvvd/PartLLM", {"LICENSE": "partllm", "LICENSE-Utonia": "cc-by-nc"},
                [(PARTLLM, [f"model-0000{n}-of-00002.safetensors" for n in (1, 2)] + ["model.safetensors.index.json", "config.json", "generation_config.json", "added_tokens.json", "chat_template.jinja", "merges.txt",
                            "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json"])], {},
                "PartLLM, by Zhe Zhu and others, from https://github.com/czvvd/PartLLM and https://huggingface.co/Czvvd/PartLLM, whose README releases it under the Apache License 2.0. These files are unchanged.\n\n"
                "The weights named model.utonia_model.* are Utonia, by Pointcept, from https://huggingface.co/Pointcept/Utonia, MODIFIED (trained further) by PartLLM's authors. Utonia's weights are licensed under the "
                "Creative Commons Attribution-NonCommercial 4.0 International License, https://creativecommons.org/licenses/by-nc/4.0/ (LICENSE-Utonia). NON-COMMERCIAL USE ONLY."),
    "mediapipe-face": ("MediaPipe Face Landmarker, in ONNX", "Apache-2.0", "[yakhyo/mediapipe-face-mesh-onnx](https://github.com/yakhyo/mediapipe-face-mesh-onnx)", {}, [],
                       {n: FACE / "mediapipe" / n for n in ("LICENSE", "face_detection_short_range.onnx", "face_landmarker_Nx3x256x256.onnx")}, ""),
    "face-parsing": ("Face parsing, SegFormer-B2", "MIT; trained on CelebAMask-HQ, whose pictures are for non-commercial research only",
                     "[yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)", {}, [], {"LICENSE": FACE / "face-parsing/LICENSE", "segformer_b2.onnx": FACE / "face-parsing/segformer_b2.onnx"}, ""),
    "ict-facekit": ("ICT-FaceKit Light, packed", "MIT", "[ICT-VGL/ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit)", {}, [], {"LICENSE": FACE / "ict/LICENSE", "ict_light.npz": FACE / "ict/ict_light.npz"},
                    "ict_light.npz is a MODIFIED version: the neutral face and 53 expressions of ICT-FaceKit Light at commit da5f95a607f5e6b37755b38d3385d7f2853732e5, packed into one file by Anazurie (stages/face/pack_ict.py)."),
    "nedo": ("NeDO", "Apache-2.0", "[zhojyu/nedo](https://github.com/zhojyu/nedo)", {"LICENSE": "nedo"}, [], {"2026-12-08.pt": ROOT / "stages/clothes/vendor/nedo/checkpoints/2026-12-08.pt"}, ""),
    "mesh2motion": ("Mesh2Motion clips and their preview videos", "CC0 1.0 (clips); MIT (the program the videos come from)", "[Mesh2Motion/mesh2motion-app](https://github.com/Mesh2Motion/mesh2motion-app)", {"LICENSE-CC0.md": "mesh2motion", "LICENSE-MIT.md": "mesh2motion.mit"}, [],
                    {f"mesh2motion-{(CLIPS / 'commit.txt').read_text().strip()[:12]}.tar": clips_archive}, ""),
}
# Not here: programs (AutoRemesher, Hullyeah), which are not models.

HY_MOTION = ("tencent/HY-Motion-1.0", "620dd559f8d964aac2f82f1204fe6a35ad8ad14d", "HY-Motion-1.0/latest.ckpt")
HY_BODY = [f"assets/dump_wooden/{n}" for n in ("j_template.bin", "kintree.bin", "joint_names.json", "v_template.bin", "faces.bin", "skinWeights.bin",
                                                "skinIndice.bin", "keypoints.bin", "uvs.bin")]  # the standard body, from MOTION
HY_NOTICE = """Tencent HY-MOTION 1.0 is licensed under the Tencent HY-MOTION 1.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of “Tencent HY” are owned by Tencent or its affiliate.

Use of these files is subject to the restrictions in Sections 5(a) and 5(b) of that agreement and to its Acceptable Use Policy (see LICENSE.txt). They may not be used, copied, changed, passed on or displayed in the European Union, the United Kingdom or South Korea, and neither may what they make.
"""
HY_CARD = """---
license: other
license_name: tencent-hunyuan-community
license_link: https://huggingface.co/{repo}/blob/main/LICENSE.txt
tags:
- mirror
---

# HY-Motion 1.0, for Anazurie

Unchanged copies of `{file}` from [{source}](https://huggingface.co/{source}) and of the standard body in `assets/dump_wooden` from [{extras}](https://huggingface.co/{extras}), kept so that [Anazurie](https://github.com/AEmotionStudio/Anazurie) goes on working if the original moves. We did not make this model, and Tencent does not endorse this copy. The original page is linked above.

**Not for use in the European Union, the United Kingdom or South Korea.** Tencent's licence (`LICENSE.txt`) does not apply there, so nobody there has permission to use this model or the animations it makes. Other limits are in the licence, among them a separate licence for very large products and a ban on using the model to improve other AI models.
"""


def card(repo: str, rows: list[str]) -> str:
    return "\n".join([
        "---", "license: other", "license_name: several-see-each-folder", f"license_link: https://huggingface.co/{repo}/blob/main/LICENSES.md", "tags:", "- mirror", "- 3d", "---", "",
        "# Anazurie model mirror", "",
        "Copies of the models that [Anazurie](https://github.com/AEmotionStudio/Anazurie) uses, kept so that it goes on working when an original moves or disappears. "
        "We did not make these models, and their makers do not endorse this copy. The original pages are linked below.", "",
        "**Each folder has its own licence, and you have to keep to it.** Four folders, `ultratex`, `qwen-image`, `unimate` and `partllm`, are for non-commercial use only. `LICENSES.md` has the same list.", "",
        "| Folder | Model | Licence | Original |", "|---|---|---|---|", *rows, "",
        f"HY-Motion is in [a repository of its own](https://huggingface.co/{repo.split('/')[0]}/anazurie-hy-motion), because its licence applies only outside the EU, the UK and South Korea.", "",
        "The files are unchanged copies, except where a folder's `NOTICE` says otherwise. If you hold the rights to something here and want it removed, open a discussion on this page.", "",
    ])


def mirror_hy_motion(api: HfApi, repo: str, licence: bytes) -> list[dict]:
    """Fill the second repository and return its entries for stages/mirror.json."""
    source, revision, file = HY_MOTION
    wanted = [(source, revision, file), *((*MOTION, name) for name in HY_BODY)]
    if not api.repo_exists(repo):
        api.create_repo(repo, repo_type="model", private=False)
    operations: list = [
        CommitOperationAdd("README.md", HY_CARD.format(repo=repo, source=source, file=file, extras=MOTION[0]).encode()),
        CommitOperationAdd("LICENSE.txt", licence),
        CommitOperationAdd("NOTICE.txt", HY_NOTICE.encode()),
    ]
    have = {s.rfilename for s in api.model_info(repo).siblings}
    operations += [CommitOperationCopy(name, name, src_revision=version, src_repo_id=origin, src_repo_type="model")
                   for origin, version, name in wanted if name not in have]
    api.create_commit(repo, operations, commit_message="Copy HY-Motion 1.0, with its licence")
    info = api.model_info(repo, files_metadata=True)
    copies = {s.rfilename: s for s in info.siblings}
    entries = []
    for origin, version, name in wanted:
        original = next(s for s in api.model_info(origin, revision=version, files_metadata=True).siblings if s.rfilename == name)
        copy = copies[name]
        if copy.blob_id != original.blob_id or copy.lfs and copy.lfs.sha256 != original.lfs.sha256:
            sys.exit(f"{repo}: {name} differs from the original")
        entries.append({"path": name, "size": copy.size, **({"sha256": copy.lfs.sha256} if copy.lfs else {}),
                        "from": {"repo": origin, "revision": version, "file": name}, "in": {"repo": repo, "revision": info.sha}})
    return entries


def main() -> None:
    if len(sys.argv) < 3 or not set(sys.argv[3:]) <= set(FOLDERS):
        sys.exit(__doc__)
    repo, texts, only = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    now = api.model_info(repo, files_metadata=True).siblings
    have = {s.rfilename for s in now}
    # Where a file's contents already are. The Hub refuses the same contents from a second repository,
    # so later copies of a file are made from the mirror itself.
    place = {s.lfs.sha256: s.rfilename for s in now if s.lfs}
    sources: dict[str, dict] = {}
    for folder, (title, licence, origin, licences, copies, local, notice) in FOLDERS.items():
        operations: list = []
        again: list = []
        for (source, revision), wanted in copies:
            found = {s.rfilename: s.lfs.sha256 if s.lfs else None for s in api.model_info(source, revision=revision, files_metadata=True).siblings}
            listed = set(found)
            for item in wanted:
                name, _, renamed = item.partition("=")
                names = sorted(n for n in listed if n.startswith(name)) if name.endswith("/") else \
                    sorted(n for n in listed if "/" not in n and n.endswith(name[1:])) if name.startswith("*") else [name]
                if not names or not listed.issuperset(names):
                    sys.exit(f"{source} has no {item}")
                for n in names:
                    target = f"{folder}/{renamed or n}"
                    if target in sources:
                        continue
                    sources[target] = {"repo": source, "revision": revision, "file": n}
                    if target in have:
                        continue
                    if found[n] in place:
                        again.append(CommitOperationCopy(place[found[n]], target))
                    else:
                        if found[n]:
                            place[found[n]] = target
                        operations.append(CommitOperationCopy(n, target, src_revision=revision, src_repo_id=source, src_repo_type="model"))
        for target, path in local.items():
            sources[f"{folder}/{target}"] = {}
            if f"{folder}/{target}" not in have and (not only or folder in only):
                path = path() if callable(path) else path
                operations.append(CommitOperationAdd(f"{folder}/{target}", str(path.resolve(strict=True))))
        if only and folder not in only:
            continue
        for target, text in licences.items():
            operations.append(CommitOperationAdd(f"{folder}/{target}", (texts / text).read_bytes()))
        if "NOTICE" in licences and notice:
            body = (texts / licences["NOTICE"]).read_text() + "\n\n" + notice + "\n"
            operations = [o for o in operations if o.path_in_repo != f"{folder}/NOTICE"]
            operations.append(CommitOperationAdd(f"{folder}/NOTICE", body.encode()))
        elif notice:
            operations.append(CommitOperationAdd(f"{folder}/NOTICE", (notice + "\n").encode()))
        print(f"{folder}: {sum(isinstance(o, CommitOperationCopy) for o in operations)} copied, {len(operations)} in all", flush=True)
        api.create_commit(repo, operations, commit_message=f"Add {title}")
        if again:
            api.create_commit(repo, again, commit_message=f"Add {title}: files that are here already")
    rows = [f"| `{f}` | {t} | {lic} | {o} |" for f, (t, lic, o, *_) in FOLDERS.items()]
    api.create_commit(repo, [CommitOperationAdd("README.md", card(repo, rows).encode()),
                             CommitOperationAdd("LICENSES.md", "\n".join(["# Licences", "", "| Folder | Model | Licence | Original |", "|---|---|---|---|", *rows, ""]).encode())],
                      commit_message="Describe the mirror")

    info = api.model_info(repo, files_metadata=True)
    files = []
    for s in info.siblings:
        if s.rfilename in sources:
            files.append({"path": s.rfilename, "size": s.size, **({"sha256": s.lfs.sha256} if s.lfs else {}), **({"from": sources[s.rfilename]} if sources[s.rfilename] else {})})
    missing = set(sources) - {f["path"] for f in files}
    if missing:
        sys.exit(f"not in the mirror: {sorted(missing)}")
    listing = ROOT / "stages" / "mirror.json"
    if only:
        files.extend(f for f in json.loads(listing.read_text())["files"] if "in" in f)
    else:
        files.extend(mirror_hy_motion(api, f"{repo.split('/')[0]}/anazurie-hy-motion", (texts / "hy-motion").read_bytes()))
    listing.write_text(json.dumps({"repo": repo, "revision": info.sha, "files": files}, indent=1) + "\n")
    print(f"{len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB; wrote stages/mirror.json")


if __name__ == "__main__":
    main()
