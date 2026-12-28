"""Mesh tools: reading and writing, a closed surface, texture coordinates, pictures of a mesh, and baking.

Written after the mesh nodes of ComfyUI v0.48.2 (comfy_extras/nodes_mesh_io.py, nodes_save_3d.py, nodes_camera.py,
nodes_mesh_postprocess.py and mesh3d/, all GPL-3.0). Plain functions on tensors; the pieces they are made of are in the
modules named here.

    Load3DAdvanced, Get3DComponents     load_mesh            files.py, gltf.py, objstl.py
    SaveGLB                             save_glb, glb_bytes  files.py
    RemeshMesh, sign mode "solid"       remesh               remeshing.py, solid.py, topology.py
    UnwrapMesh, segmenter "pec"         unwrap               unwrapping.py, charts.py, flatten.py, pack.py
    CreateCameraInfo, mode "orbit"      orbit_camera         camera.py
    CreateCameraOrbit, a full turn      rig                  camera.py
    RenderMesh                          render               rendering.py
    BakeTextureFromVoxel                bake_from_voxels     baking.py
    BakeTextureFromViews                bake_from_views      baking.py, with the change that setup-texture.sh made to it
    ApplyTextureToMesh                  apply_textures       baking.py

Below them, nearest.py finds the nearest place on a mesh and raster.py the triangle that a pixel or texel shows; they
stand for the search trees of the compiled comfy-kitchen.
"""

from .baking import apply_textures, bake_from_views, bake_from_voxels
from .camera import Camera, orbit_camera, rig
from .files import Mesh, glb_bytes, load_mesh, save_glb
from .remeshing import remesh
from .rendering import render
from .unwrapping import unwrap

__all__ = ["Camera", "Mesh", "apply_textures", "bake_from_views", "bake_from_voxels", "glb_bytes", "load_mesh", "orbit_camera",
           "remesh", "render", "rig", "save_glb", "unwrap"]
