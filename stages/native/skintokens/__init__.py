"""SkinTokens: one model that writes a skeleton for a mesh, bone by bone, and then how much each bone moves every point.

After the ComfyUI-SkinTokens node pack by Aero-Ex (https://github.com/Aero-Ex/ComfyUI-SkinTokens, commit c02e935, MIT), which
is after SkinTokens by VAST-AI-Research (https://github.com/VAST-AI-Research/SkinTokens, MIT): see LICENSE in this folder.
What the pack took from ComfyUI v0.48.2 (GPL-3.0) is written here on PyTorch alone: the attention, the frequencies of a place,
and the writer, which is Qwen3 0.6B from transformers (Apache-2.0, see ../flux2.LICENSE; Copyright 2025 The Qwen team, Alibaba
Group and the HuggingFace Inc. team). Reading and writing model files is left to the stage that calls this.

- tokens.py: a skeleton as a row of numbers and back, and which number may follow which;
- network.py: the networks, under the names of the converted file;
- writing.py: how the row is drawn, ten attempts side by side;
- shape.py: points and distances on the mesh, and what is put right in the weights;
- names.py: the bones' names for Mixamo, Unreal and VRoid;
- rigging.py: the whole way from a mesh to its bones and weights.
"""
