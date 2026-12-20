# Trying an export in Unity and Unreal

The Unity package was checked in Unity 6000.6.9f1 (URP) on 2026-12-20, by a script; what it found is at the end of [build-plan.md](build-plan.md). A Mixamo or Asset Store animation was not tried. The Unreal package follows the documentation only, and nobody has opened it there. That check is not planned for now. The lists stay for anyone who wants to do it by hand. Allow about 20 minutes for each engine.

Use two finished jobs: a two-legged character and an animal, both animated. For each, open **Export** in the page, tick **Unity** and **Unreal**, and download the zips. Follow the `README.txt` in each zip, step by step, as if you had never seen it.

## Unity (a URP project)

| Look at | Right when |
| --- | --- |
| Console after copying the files in | No red lines about `character.fbx` |
| Size, next to a new cube (1 m) | As tall as the height set in the export, feet on the floor, facing along the blue arrow |
| Each step of the note | The menu, tab or button exists under that name |
| Colours and shine | Like the page's preview: not all glossy, no dark seams between UV pieces |
| Two-legged: Rig tab, Humanoid, Configure | Every bone green. Write down the red ones |
| Two-legged: a Mixamo or Asset Store walk | Arms and legs go the right way |
| Animal: the clips with Generic | They play and look like the preview |
| Clips that repeat | No hitch when they start over |

## Unreal Engine 5

| Look at | Right when |
| --- | --- |
| Import window and Message Log | No errors. Write down the warnings |
| Size, next to the mannequin | As tall as the height set in the export, upright, feet on the floor |
| Each step of the note | The option exists under that name in the import window |
| Normal map | Bumps stand out, not in, with light from the side |
| Roughness and metal | Like the page's preview |
| Clips | All there, play, and do not shrink or fly off |
| Two-legged: IK Retargeter from the mannequin | The chains are found by themselves, and a mannequin walk looks right |

Send back what did not match, with a picture where it helps. Once Unreal was tried, its note in `stages/export/run.py` can drop the sentence saying it was not.
