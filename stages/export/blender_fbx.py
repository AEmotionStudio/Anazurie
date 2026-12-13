"""Run inside Blender: turn a GLB into an FBX with its textures embedded.

    blender --background --factory-startup --python blender_fbx.py -- in.glb out.fbx
"""

import sys

import bpy

source, target = sys.argv[sys.argv.index("--") + 1 :][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=source)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("no mesh found in the model")
bpy.ops.export_scene.fbx(
    filepath=target,
    object_types={"MESH"},
    path_mode="COPY",
    embed_textures=True,
    use_tspace=True,  # tangents, so the normal map reads the same everywhere
    mesh_smooth_type="FACE",
    bake_anim=False,
    add_leaf_bones=False,
    apply_scale_options="FBX_SCALE_ALL",
)
print(f"FBX-OK meshes={len(meshes)} faces={sum(len(o.data.polygons) for o in meshes)}")
