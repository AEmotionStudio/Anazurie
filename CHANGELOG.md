# Changelog

What changed in Anazurie (called 3DStudio until 2026-12-19), newest first. 0.1.0, of 2026-12-28, is the first release, an early one; entries are grouped by day. Measurements, and what was and was not checked for each change, are in [docs/build-plan.md](docs/build-plan.md).

## 2026-12-28: one command to install, and no more ComfyUI

- **Anazurie installs and starts with one command.** It fetches Anazurie and the programs it is built with into a folder of its own, adds it to the applications menu and opens the page. It asks for your password only when your system lacks something. Run it again to update. See [Start](README.md#start).
- **Anazurie no longer runs on ComfyUI.** The steps that draw, build, paint, rig and move used to start a private copy of it; they now run the models themselves. There is less to install and nothing to start first. Model files in `~/ComfyUI/models` are still found and used.
- **The same seed gives another character than before.** The numbers are rounded a little differently, and the models make another version of the same thing from that: a picture changes in small details, a shape or a skeleton can change more. Finished jobs keep all their files.
- **Some steps are faster:** a picture from a description takes 16 seconds instead of 29 with FLUX.2 klein 4B and 24 instead of 61 with Qwen-Image. The rough shape with Pixal3D takes 70 seconds instead of 94. Two clips with HY-Motion take about a minute instead of nearly three.
- **Others are slower:** UltraTex took 136 seconds instead of 122 on one character, and at a view resolution of 2048 on another 275 instead of 227. The rough shape took 65 seconds instead of 47 with TRELLIS.2, and Hi3D 314 instead of 269 at 1536. On cards older than the RTX 30 series UltraTex and the rough shape are slower still.
- **Most need less memory.** TRELLIS.2 adds 3.3 GB to the graphics card instead of 9, Pixal3D and Hi3D about 5 instead of 9. HY-Motion no longer needs 17 GB of the computer's memory: it uses 1 GB of its own, and up to 8 with model files that the system can let go. UltraTex still takes about 10 GB of the card.
- **Fixed: TRELLIS.2 textures came out too dark and never metallic.**
- **Fixed: Models said that an update did not fit on the disk,** because it counted Python programs that were there already. It now also counts those of Hair and NeDO, and a setup that broke off.
- **Fixed: models that seemed to be there but were not.** A BiRefNet or VecShape whose download had stopped halfway counted as downloaded, and LATO.2's weights could not be set up again after the folder was moved.
- **The page is rebuilt after every update that changes it,** also when only a library did.
- **The browser is opened with a key that works once,** so that nobody else who uses the computer can open the page with it.

**If you have Anazurie already:** open **Models** and press **Save and update**. Models you have are not downloaded again. A model folder that you named in `MAIN_COMFY_MODELS` is taken over at the first start. After that, the folder `stages/texture/ComfyUI`, the file `stages/texture/extra_model_paths.yaml` and the folder `stages/rig/vendor` are no longer used; you can delete them by hand.

For a model made before this, run Shape again before you paint it with TRELLIS.2: its colours are made for a shape that now comes out slightly different, and thin parts can pick up the colour of their other side. UltraTex is not affected. If the skeletons of an old job are made again, joints you placed by hand may no longer fit.

## 2026-12-28: a film, and a shorter README

- **A film of Anazurie at work,** and new pictures and clips in the README. They are kept in the `assets-v1` release, so the repository stays small.
- **The README is a fifth as long.** Every option, the setup, the help when something goes wrong and the table of licences are now in [docs/guide.md](docs/guide.md).

## 2026-12-27: dragons beat their wings

- **Fixed: a dragon with raised wings hardly moved them in Fly Flap.** Its tail, curled on the ground, was taken for a leg, one wing for the tail and the other for an ear. The wings now beat with the clip without passing through each other, and the front legs step further in Walk. Other animals' clips are unchanged.

For a model made before this, run Clips again.

## 2026-12-27: BiRefNet-V2 for the cut-out

- **BiRefNet-V2**, a third choice for `cutout.model`, with the most exact edges of the three. A furry dog came out shaggier with it, closer to its picture. It may keep lettering that is in the picture, and leaves glass solid, so BEN3 stays the first choice. It is a 0.6 GB download, under **Models**, from our mirror first.

## 2026-12-27: no more grey hair ends

- **Fixed: long brown hair that ended in grey-white on the back.** UltraTex has no picture of the back and now and then makes a colour up. Texture now notices when a side or the back shows a colour that the front does not have, and paints again with the next seed, up to three times. That adds about 20 seconds for each time; most models are painted once, as before.

For a model made before this, run Texture again.

## 2026-12-26: smaller and safer downloads

- **Hair, Face, video motion, Pick parts and the ready-made clips now download from our mirror first,** and from their own pages when it fails, as the other models did already.
- **Hair downloads 1.4 GB less,** and Face 141 MB less.

PartLLM is in the mirror too. Its licence is now shown correctly: Apache-2.0, with a part inside (Utonia) that is not for commercial use.

## 2026-12-26: no more skin on the shoulders

- **Fixed: two skin-coloured spots on the shoulders of a jacket.** In the view from above, UltraTex took the edges of the collar for ears. Small spots in the views from above and below are now left out where a side shows another colour. The same rule took paw pads off a dog's chin. Texture takes 3 to 9 seconds longer.

For a model made before this, run Texture again.

## 2026-12-26: faults found in the release test

Every step, model and export was run at least once before the release. What came to light is fixed:

- **Fixed: `studio run`, `rerun` and `continue` could wait for ever** although the job was finished.
- **Fixed: cancelling an export, or a step right after a pause, marked a finished job as cancelled.** The job is now as it was before. If a job that was waiting cannot go on after a restart, it keeps its results and says why.
- **Fixed: programs could stay on the graphics card** after the server was killed or its terminal closed. Closing the terminal now stops the step properly, and the next start ends whatever is left of an interrupted job.
- **A step is also run once more when ComfyUI ends before the work is handed to it,** or when a part of Shape is ended from outside.
- **Fixed: Loose cloth took a robe to the ankles for the hips** and left it stiff when the robe goes in between the boots.
- **Fixed: Hair and Face put the chin at the end of a long beard.**
- **Fixed: some dogs had a hind leg with wrong or missing bone names,** because both legs share a joint at the hips. If not all legs can be told apart, the names are now left as they were.
- **Fixed: "Move" lost your first change** when you moved a weapon again after an Apply that was refused, and a new seed for Skeleton took the weapon away. Each weapon is now a file of its own, so the version before keeps its weapon.
- **Fixed: a picture that cannot be opened took the place of a good one.** The page now says so and keeps the one before.
- **Fixed: the 3D view stayed dark** after the graphics card had reset it, and a turntable went on recording when you chose another model.
- **Texture says in plain words when a model has no UVs** and Make UVs is set to "never".

For a robe that stayed stiff, run Loose cloth again; for a dog's names, Skeleton; for a long beard, Face and Hair.

## 2026-12-26: animals walk properly

- **Fixed: an animal hardly moved its legs when its clip named it,** as in "A fox walks forward". Only some names, such as dog and horse, were understood; now any animal can be named, or called "it".
- **Walks and runs of animals step wider and more steadily,** as long as "Loops stay on the spot" is on (it is unless you change it).
- **A slow walk, such as a horse's, now always loops** instead of sometimes stopping after two seconds.

For an animal made before this, run Clips again.

## 2026-12-26: hair and capes hang right in motion

- **Fixed: a lock of hair could flip up over the head as a character walked or ran.** Long chains of hair bones swung further with each bone. They now swing about where the head carries them.
- **Fixed: a cape crumpled or flew up in motion,** most of all with NeDO. The cape hung from the thighs, which pulled it apart at each step. It now hangs from the hips, as does a coat that is open in front. Over a skirt it has bones of its own; with NeDO chosen, NeDO moves the cape and the springs move the skirt.
- **Fixed: with NeDO, thighs could come out through a dress** that lies close at the hips.
- **Fixed: some folds of a skirt stayed stiff** because they have few points.

For a model made before this, run Hair, Loose cloth and Clips again.

## 2026-12-25: "Best quality" installed from nothing

The same test as before with the "Best quality" set, on a bare Ubuntu 22.04. What it brought to light is fixed:

- **Fixed: NeDO could not be set up on a system without two graphics libraries,** and on some desktops it would have failed only in the job. Setup now says what to install (`sudo apt install libgl1 libopengl0`), and the README lists it. Models offers to run NeDO's setup again; it takes seconds, and nothing is lost if you do not.
- **Fixed: when a model could not be set up, the page said only "stopped with code 1".** It now gives the reason.
- **Fixed: Loose cloth found nothing on a character with a cape round a skirt.** Both now swing. Some loincloths that were missed are found too. For a model made before this, run Loose cloth again.
- **The Direct3D detail pass needs a third less of the computer's memory,** 11.8 GB instead of 16.9 GB at 1536. The shapes are the same.
- **The README gives the right sizes** for the two ready-made sets: 65 GB and 101 GB.

## 2026-12-25: a crash no longer ends a job

- **A step that crashes is run once more by itself,** also when the graphics card runs out of memory or the step is stopped for using too much. Work it had finished, such as the motion, is used again. If the second try fails too, the job stops as before and the message says that it was tried twice. A step that stops for a reason, such as a picture it cannot use, is not repeated.
- **If another program has the graphics card,** the step waits 20 seconds and looks once more before it gives up.
- **Fixed: a program that a crashed step had started could stay on the graphics card.**

## 2026-12-25: loose pieces stay on the body

- **Fixed: limbs that are pieces of their own came apart from the body in motion.** Skeleton tied every small loose piece to one bone. A skeleton pirate's leg, one piece from hip to ankle, swung loose of the hip, and its feet came off the ankles. Long pieces that several bones hold (a bony leg, a hand in a sleeve, a forearm, a belt's end) now bend.
- **Buttons, eyes and pouches keep their shape and stay where they sit.** A troll's eyes no longer sink into its head as it walks. For a model made before this, run Skeleton again.

## 2026-12-25: installed from nothing on a clean Ubuntu

A complete installation on a bare Ubuntu 22.04 with the commercial set of models, up to a finished animated character. What it brought to light is fixed:

- **Fixed: an animated character failed at Hair, although Hair was off,** when no model for hair had been chosen. A step that is off no longer needs its program.
- **Fixed: Clips could not be used at all without the Mesh2Motion clips, nor Separate parts without GeoSAM2.** Each is now asked for only when it is used.
- **Fixed: the Mesh2Motion clips could not be set up on a system without Python,** and they and the face template often failed because GitHub refuses hundreds of single files. Each now comes in one transfer, in under half a minute. Models offers to run these two setups again; nothing is lost if you do not.
- **The start-up screen** no longer lists a model twice or a model called "Nothing".
- **The README names every tool that is needed,** with the version of Node.

## 2026-12-25: pick parts by clicking

- **Pick parts:** click on a shirt, a hat or a tail of a finished model and it becomes a piece of its own. GeoSAM2 finds the whole part from one click, in about a second. **Other guess**, more clicks and **Take away** put a wrong one right, and each part can have a name. The rest stays in one piece, or PartLLM splits it. The parts can be exported like any others, also as one STL each.
- **It needs GeoSAM2** (0.3 GB, Apache-2.0), which does not need PartLLM. Models lists it under Separate parts.

## 2026-12-25: motion from a video, and animal bones with the right names

- **Motion from a video:** add a video beside your own clips and your model does what the person or animal in it does, whatever its own build. MoCapAnything V2 reads the motion, BEN3 takes the background away, and the way covered is worked out from the feet. Up to 30 seconds, one body, best filmed from the side. A walk or a run becomes a loop. Jumps stay on the ground, fingers are not read, and an animal's paws may slide a little.
- **It needs MoCapAnything V2** (2.6 GB, MIT and Apache-2.0), under Models, and BEN3.
- **A four-legged animal's bones are named for what they are:** spine, neck, head, legs and tail. They used to get a person's names, so that a horse's neck was called an arm, also in the exported files. The horse walks and gallops better for it. Winged and many-legged animals, and any whose legs or head are not clear, keep the old names. For a model made before this, run Skeleton again.
- **Fixed: an animal no longer gets clips written in words when those are switched off.**

## 2026-12-25: the detail pass needs less graphics memory

- **Direct3D-V3 needs about half the graphics memory, and its sampling is 12 to 16 % shorter,** with shapes as good as before. At 1024 it took 7.1 to 9.6 GB on five characters; now it takes 4.9 GB, and at 1536 up to 7 GB. It leaves out a second pass in the steps where guidance is off, keeps less on the card, and takes the model off the card before the mesh is made. Shapes differ slightly from those made before, far less than with another seed. `released` in the new setting **Detail speed** gives exactly the old ones.
- **The full token budget now fits a 12 GB card,** also at 1536, where it had to be lowered to about 60,000 by hand. Large, cube-shaped and hollow objects keep more detail.
- **INT8 is there for drafts** (Detail speed: `int8`): sampling about a third shorter than before on most characters. It is not the default because it leaves faint steps and grain on smooth surfaces, and at 1536 it half closed a woman's eye. If its kernels do not work on a card, the pass runs at full precision and the job says so.

## 2026-12-24: a new page

- **The model fills the window, and one panel opens at a time.** The long column of settings, the rows of result buttons and the job cards are gone. A rail on the left opens New, View, Steps, Move or Files, and the jobs run along the bottom, each with its picture, name and time. Gold is used only for a job that waits for you.
- **The photo and your own rough mesh have a place each,** and both show what was chosen: the photo as a print, the mesh as a 3D preview that turns, with name, size, Replace and Remove. GLB, OBJ and PLY can be previewed. A mesh the pipeline cannot use (only points, empty or compressed) is refused with the reason. If the photo is changed, the page asks whether the mesh and the other pictures still go with it.
- **Settings are found, not scrolled to.** What to make is a short list. All settings open beside the photo with a list of steps and a search, one line of help each and the rest on request. A step that needs another switches it on and says so.
- **Clips ticked but not applied are kept** while you look at another job.
- **Steps have one name each,** in plain words: Shape (was Geometry), Clean-up (Mesh preparation), Four views (Turnaround), Detail reference (Enhance), Fine detail (Detail bake), Skeleton (Rig), Loose cloth (Clothes), Clips (Animate), Separate parts (Parts) and Files (Export). Messages, the Models window and the start-up screen use them too. The command line and the setting files keep the old short names, such as `geometry`, and the settings search still finds them.
- **Fixed: UltraTex got the left and right side pictures swapped.** Its "right" is the camera on the object's own left, so a photo of one side, or a side drawn by Four views, was painted on the other. The four cameras were rendered on a finished model to check it. Left and right now mean the object's own sides everywhere, and the page and the command line say so. Models textured from side pictures before this can be put right by running Texture again; the shape was never affected.
- **The check box for pauses names the steps that will really stop.** It used to name the neutral pose even when that step was off.
- **The page can be used with the keyboard alone,** and text contrast meets WCAG AA. Its font, Instrument Sans, comes with it.

## 2026-12-22: choosing models in the page

- **A Models window.** The button at the top of the page opens it at any time, and it opens by itself at the first start, which no longer asks in the terminal. Models for commercial use are on one side, non-commercial and research ones on the other, both by step of the pipeline, and each non-commercial one says what to use instead for commercial work.
- **Only non-commercial licences have to be accepted:** Qwen-Image 2.1, UltraTex, UniMate and PartLLM. Models for commercial use are just ticked; limits, such as countries, are shown beside them. `scripts/studio.sh models` follows the same rule.
- **Downloads run from the page,** with their progress, and can be stopped and taken up again. One that fails no longer keeps the others from being fetched. What was printed is in `models/setup.log`.
- **Models added by an update can be chosen without a terminal.** Until now the page only said that their licence had not been accepted. This includes those whose files are already there.
- **Fixed: AutoRemesher, Hullyeah and the Mesh2Motion clips never counted as installed,** because their setup scripts did not note that they had finished. Both ready-made choices stopped at AutoRemesher, and what came after it was never fetched.

## 2026-12-21: NeDO for loose cloth

- **The pirate's coat no longer tears when he squats.** NeDO pins the cloth's top edge to the body where the mesh joins it. On the pirate and the wizard, the Clothes step had bound part of the body there to the cloth bones, so the pins swung with the springs and pulled apart, up to 7 times their distance at rest in the pirate's squat. His Pick Up tore in 8 of 9 runs and fell back to the springs. NeDO's body is now posed as it was bound before the Clothes step: in five runs his Pick Up held every time (stretch 1.16 to 1.73), and all six of his clips now run on NeDO, fitting back closer (walk 12.7 to 10.0 mm, jog 20.5 to 16.0). The wizard is as before, and the dancer unchanged.
- **NeDO's cloth no longer goes through a wide sleeve's arm.** The arms' tubes were as wide as the skin round the arm bones, and the wizard's bell sleeves made his forearms 7.5 cm thick. Picking something up, he swung them down through his robe faster than the cloth could get out of the way: it went up to 4 cm through them, and the clip sometimes tore (stretch up to 8.3 in reruns) and was simulated again without the arms. NeDO's tubes are now no wider than an arm: 3.7 cm at the forearm for a model 1.7 m tall. In three reruns, the robe went 8 to 9 mm into the forearm, only at the wrist, and the clip never came near tearing (stretch 1.91 to 1.95). The sleeves still keep the robe out in the export, through the pass after NeDO. The dancer is unchanged.
- **The hands no longer go into a long dress.** A dress's bones swing at most 15°, and the cloth hangs outside them, so a hand reaching down or resting in the lap came between them: up to 7 cm into the wizard's robe picking something up, 4 cm sitting. After the swing, and after NeDO, Animate now pushes the cloth out of the arms wherever it went in and fits the cloth bones that hold it to that, the rest of the cloth held where it was. In the four clips where the hands come down to the cloth, on the dancer, the wizard and the pirate, the deepest is now 8 mm, against 69 mm before, and no frame is over 1 cm. The cloth does not shake more than it did, and the walks and jogs are unchanged. Up to 12 seconds more a clip where the hands stay in the lap, nothing where they never come near.
- **NeDO keeps the cloth off the arms.** The Clothes step now writes capsules for the upper arms, forearms and hands (to the fingertips) beside the legs', and NeDO simulates the cloth against tubes round them. Reaching down to pick something up, the dancer's hands went up to 52 mm into her dress, in 22 frames; now 25 mm, in 7. In NeDO's own cloth nothing comes into the arms beside the dancer's fingertips, and the rest is lost fitting the cloth back onto the bones. Where a forearm or hand comes near a leg or the floor, its tube narrows to leave the cloth 2 cm, and a clip that tears all the same is simulated again without the arms. The walks and jogs are unchanged. The springs get the capsules too but cannot use them: a long dress's bones swing at most 15° and cannot get out of the hands' way.
- **A clip on springs after a clip on NeDO is no longer torn apart.** NeDO moves the cloth bones as well as turning them, and a clip whose cloth swung on springs did not set those places back, so Blender (and any player that leaves an unkeyed bone where the last clip put it) showed the dancer's jog in shreds after the walk. Every clip now keys every bone any clip keys, at its rest where it has no motion of its own.
- **The hem's underside goes with the simulated dress.** What the Clothes step cut from the hem, and the dress's rim under it, stayed on the legs' old weights at the shoes while NeDO threw the hem up, so a red lump showed round the feet. They now ride on the simulated cloth. Where no legs are modelled under the cloth, as on the dancer, whose dress stands on its shoes alone, a clip in which the shoes come more than 15 cm out from under the fitted cloth keeps the springs, with a warning: the dancer's jog (28 cm) does; her walk (11 cm), the wizard and the pirate keep NeDO.
- **NeDO's loops no longer slide.** Cloth in a jog never comes back to quite the same place, and the gap between a loop's end and its start (up to 19 cm on average, on the pirate's jog) was spread over the whole loop, so the cloth crept steadily all the way round. Now the cloth goes round four times, the stretch of one clip's length that comes back nearest where it began is kept (14 to 95 mm, the jogs the most), and only the third of a second before that seam is blended across it. The loops are now no jerkier anywhere than the simulation itself. About 2 seconds more a clip.
- **Loose cloth can be simulated with NeDO** (Clothes settings, **Motion**: NeDO; springs stay the default). Animate runs NVIDIA's learned cloth solver on the cloth through each clip, against tubes round the legs and the floor, and fits the result back onto the Clothes step's bones, as turns and places, so every export plays it without physics. The dress hangs from the waist and takes the shape of each stepping leg. Tried on the dancer, the wizard and the pirate: it held on all three, and fits back to 14 to 42 mm on average. About 20 seconds more for two clips and under 1 GB of graphics memory; `scripts/setup-nedo.sh` sets it up. Where NeDO is not set up, the card is busy or a clip fails, that clip keeps the springs and gets a warning. Checked in Blender as GLB and FBX on the dancer.

## 2026-12-21: loose cloth on spring bones

- **A new Clothes step** (off by default, between Rig and Hair) makes skirts, dresses and robes to the floor, coat tails and loincloths sway. It finds the cloth below the hips by slicing the legs, hangs up to eight chains of bones from the hips in it, binds the cloth to them and cuts a hem that is joined to the ankles free. Animate swings the new bones from where the legs would carry the cloth, keeps them out of the legs and holds how far they swing; Hair, Face and every export carry them. About 3 seconds, no graphics card. Tried on ten characters: cloth found on the dancer, the wizard, the pirate, the troll and the girl in the raincoat, and none on the five in trousers, armour or a body suit. Checked in Blender as GLB and FBX on the dancer.
- **No false floor warning for swung parts.** Animate measured how far a clip reaches below the floor before the loose parts swung, so a long dress's bones, hanging straight from the hips, sank 7 % into the floor in a jog and the clip got a warning. The floor and the Clips picture are now taken from the clip as written.

## 2026-12-21: hair cards on spring bones

- **A new Hair step** (off by default) gives a rigged character hair cards on bones that swing when it moves. It finds the hair on the model by face parsing of pictures from all round the head, and HairDeck draws cards and chains of bones for that hair. The model's own hair is drawn in a little under the cards and bound to the same bones. Animate swings the new bones after the body; the face step and every export carry them. About 35 seconds and 1.2 GB of graphics memory; characters with no face MediaPipe recognises are passed over. Tried on four characters (girl with pigtails, dancer, wizard, man in a suit); checked in Blender as GLB and FBX.
- **Loose bones swing with ready-made clips too.** A bone the clip does not drive (hair, an ear) that only followed the bone above it got a track of its own from rounding in the clip's blended turns, and a bone with a track is never swung: on the girl with two library clips, nothing swung.

## 2026-12-21: face shapes

- **A new Face step** (off by default) gives a rigged character 53 face shapes under ARKit's names (blinks, jaw, smiles, brows and the rest), copied from the ICT-FaceKit template onto the face MediaPipe finds. The lips are cut apart with a mouth inside, the eyes close fully even when they are painted on, and blinks and a breathing mouth go into the clips. It takes about 10 seconds with no graphics card. Characters with no face MediaPipe recognises are passed over.
- **The exports carry the shapes**: morph targets in GLB and blend shapes in FBX and the Godot, Unity and Unreal packages, with their curves in the clips, on the lighter copies too. Checked in three.js, Blender and Unity 6.6 on the cartoon girl; not in Unreal or Godot.

## 2026-12-21: the game mesh made part by part

- **LATO.2 part by part is now the default way to make the game mesh**, whenever PartLLM is set up beside LATO.2. Plain LATO.2 loses a realistic face: on the bouncer, the dancer and the man in a suit its mesh had already lost the eyes, nose and mouth, so the texture there came out in smeared patches. Made part by part, all three faces came out clean, with far fewer folds (103 to 129 down to 0 to 9) and the glasses' frames whole. It takes about two minutes more and about 8 GB of graphics memory. Without PartLLM the job uses plain LATO.2 and warns that faces may come out rough.

## 2026-12-21: loose ears, tails and wings swing

- **Parts that no clip moves swing after the body** (Animate settings: **Swing loose parts**, on by default, and **Looseness**, 0 to 1). An animal's ears, tail or wings lag behind, swing and settle. The swing is baked into the clips as ordinary turns, so every engine plays it without physics of its own. A loop still runs smoothly into its start, and a still pose stays still. Fingers, toes, hands, feet and weapons are left alone, and so is a body without limbs. Tried on the beaver (ears and tail) and the dragon (tail, wings and neck): the tails trail and stay above the floor, with no torn skin. Under 2 seconds a run.

## 2026-12-21: levels of detail and collision shapes

- **Levels of detail** (Export settings, 0 to 3) add lighter copies of the model, each with half the triangles of the one before, for an engine to show from further away. They keep the model's own UVs, textures and skin weights, so they move with the skeleton in every clip. FBX and the Unreal package hold them in a LOD group. The Unity package names them `_LOD1` and on, and Unity made a LOD Group from them by itself. GLB keeps them with `MSFT_lod`, which viewers that do not know it ignore. Godot makes its own, so its package has none. `scripts/setup-bridge.sh` now builds meshoptimizer for this, which needs a C++ compiler.
- **Collision shapes** for a model without a skeleton, made by Hullyeah: **Convex parts** (at most 8 by default) or **One hull**. When the job was split into parts, each part gets its own shapes, which fit much better. FBX and the Unreal package get them as `UCX_` meshes, the Godot package as `-convcolonly` nodes, and the Unity package as `collision.fbx`, with a note on making Mesh Colliders. A rigged model gets none, since engines give a moving character a capsule of their own. Needs Hullyeah among your models (`scripts/setup-hullyeah.sh`). Checked in Blender, three.js and Unity 6.6; not in Unreal or Godot.

## 2026-12-20: ground plates removed

- **A generated ground plate is cut away.** TRELLIS.2 sometimes puts a flat slab under a character's feet, as wide as the model: 3 of 9 models looked at had one, taking up to 47 % of the raw triangles. The mesh preparation step now cuts it off just above its top and closes the soles flat (**Remove a ground plate**, on by default; turn it off for a statue that should stand on a base). Models without one are left alone. Under 5 seconds, even on 4 million triangles.
- Fixed: part by part ran the machine out of memory (22 GB) on a large character without its plate. The same run now peaks at 6.4 GB.

## 2026-12-20: two more ways to make the low-poly mesh

- **LATO.2 part by part** (Low-poly mesh settings, **Way of making it**: lato2_parts) works as LATO.2's paper describes, which its code does not include. PartLLM splits the model into about ten parts, each part's vertices are placed on a grid of their own, and LATO.2 joins them all. On the beaver it kept the whole sunglasses frame, the ears, the teeth and the fingers, which plain LATO.2 tears or rounds off, and left no open edges; the shirt front came out more ragged. Up to 8,000 vertices, about 4 minutes; needs PartLLM as well as LATO.2.
- **AutoRemesher** (**Way of making it**: autoremesher) lays the model out in quads and also saves them as `lowpoly_quads.obj`, for editing by hand. It needs no graphics card and takes about 10 seconds. On the beaver it lost the fingers, the shirt's edges and the sunglasses' arms that LATO.2 kept, and it left more small holes, so it suits solid shapes better than clothes and hands. `scripts/setup-autoremesher.sh` sets it up; it needs a display, or `xvfb-run`.
- **Folds counted right.** The low-poly step's count of folded edges no longer includes places where the detailed model folds too, at a thin edge such as a shirt's hem or a lens rim. These are now reported separately as thin edges. On the beaver, LATO.2's 103 folds turned out to be 32 real folds and 71 thin edges.
- Fixed: LATO.2 sometimes wrapped a flat patch, such as a sealed sole, in a thin closed shell of its own; such shells are now removed. The 5,000-vertex limit for plain LATO.2 is applied again.

## 2026-12-20: weapons in the exports

- **A held weapon checked in every export.** The swordsman's sword was exported as GLB, FBX and the Godot, Unreal and Unity packages and read back in Blender: in each it hangs on its own bone under the right hand and keeps its grip, unbent, through all four clips. Nothing had to change.

## 2026-12-20: placing bones on bodies without limbs

- **Place bones and Paint weights on a snake.** The Rig step now marks a limbless body's skeleton, so both buttons appear. A moved joint takes the skin of the two stretches beside it with it, measured again along the middle line, which bends with the joints; the rest of the body keeps its weights. No SkinTokens run is needed, so Apply takes seconds.

## 2026-12-20: Mixamo files

- **Mixamo files checked.** Three files exported from Mixamo (the Samba dancer as FBX, and the Xbot and Soldier robots as GLB with seven and four clips) all became clips of the swordsman. One of Xbot's poses moves its joints off its own bone lengths, which used to stop the whole Animate step; such a clip from a file is now used, as its turns are all that is taken.

## 2026-12-20: your own clips for any animal

- **Your own animation files for birds, dragons, spiders and snakes.** An animal's file is no longer refused when its skeleton lacks four legs: it is taken apart by its shape as the library's animal clips are, and turned towards a bone named head, neck, skull, jaw, beak or snout. The benchmark snake's own crawl, put back in as a file, plays as it did.

## 2026-12-20: flying clips

- **A clip written in words that flies leaves the ground.** "Fly: it flaps its wings" used to flap the wings where the creature stood; a clip whose name or words say it flies, soars, glides or hovers is now lifted a fifth of the model's size into the air. The library's flying clips for birds and dragons already kept their height; the job now measures how far each clip stays off the floor.

## 2026-12-20: see-through glass

- **Round glass can be seen through.** A dome, bubble or jar is left out of the cut-out, so that what is inside it is built as a shape of its own; Low-poly textures puts the glass back as a clear, tinted shell. It moves with the bone under it in every clip, and goes into the GLB, FBX and engine packages as a second material. The benchmark's robot now shows its eye mechanism inside a clear dome from every side. Flat glass, such as a visor, is still tinted and solid; **Glass: tint** in the Cut-out settings keeps that for all glass.

## 2026-12-20: bending while placing bones

- **Try a clip** in Place bones: the model plays it with the joints where you put them, the skin near the moved joints shared out roughly by distance, so you see where an elbow or knee will bend before pressing Apply. Rest pose goes back to placing.

## 2026-12-20: ready clips for more animals

- **Clips for birds, dragons, kaiju, sharks, snakes and spiders** in the Clip library, 51 more from Mesh2Motion. Every animal's clips now fit any skeleton that is not a person's, by its shape: its line from head to tail and its legs, wings and arms, matched by kind, side and place. Choose the body above the list. A library set up before needs `scripts/studio.sh models` once more for the new animals.

## 2026-12-20: a weapon in the hand

- **Whole piece**, a new way of painting weights: one click gives a whole separate piece of the mesh, such as a sword or shield modelled with the character, to the chosen bone alone, so that it stays stiff. A piece joined to the body is refused with a note.
- Fixed: the weight brush took the shape of the last frame of a clip for the rest pose, so strokes could miss after a clip had played; and the bone and clip lists in its toolbar stretched across the view.
- **Weapon in the hand**, under the view once a job is rigged: a GLB file, or the game model of another job, is joined to the right or left hand on a bone of its own (`weapon_r` or `weapon_l`). It moves with every clip and goes into every export. By itself its narrower end goes into the palm and it points forward, 45 % as long as the character is tall; **Place weapon** in the corner of the view moves, turns and sizes it, and **Apply** reruns the Rig step in seconds.

## 2026-12-20: a brush for the skin weights

- **Paint weights** in the viewer, beside Place bones: the model shows one bone's share of the skin in colour, and the brush adds to it, takes from it or evens it out, on both sides at once if you like. Alt-click picks the bone under the pointer; a clip can be played to see the result. **Apply** reruns the Rig step in a few seconds with your weights kept, and **Start over** goes back to the weights as made.

## 2026-12-20: animations of your own

- **Your own animation files**, FBX or GLB, such as ones from Mixamo: add them at the top of the **Clip library**, and every animation in them is fitted to your character. People are told by their bone names, four-legged animals by the shape of their skeleton. From the command line: `studio clip JOB FILE…` and the Animate setting `own`.
- Using only ready clips or your own (Motion model = library) no longer asks for the Mesh2Motion licence unless ready clips are chosen.

## 2026-12-20: ready clips for four-legged animals

- **33 ready-made clips for four-legged animals**, from Mesh2Motion's fox and horse: walk, trot, run, sit, sleep, bark, howl, rear up, eat and more. The **Clip library** shows them for a job whose skeleton is not a person's. They are fitted to the model's own legs, back, neck and tail, whatever the bones are called.
- The licence of the Mesh2Motion clips is now asked for whenever ready clips are chosen, not only when they are used alone.
- Run `scripts/studio.sh models` again to fetch the animals' clips (2 MB more).

## 2026-12-20: a library of ready clips

- **250 ready-made clips for people**, from Mesh2Motion: walks, runs, sword and bow attacks, dances, work, climbing, swimming. They are free for any use (CC0). Open **Clip library** under the view, search, watch a clip, tick the ones you want and press **Apply**: they are fitted to your character in a few seconds each and appear in **Animated** and in every export.
- They go with the clips written in words, or instead of them: then no motion model and no graphics card are needed.
- Set up with `scripts/studio.sh models` (Mesh2Motion clips, 45 MB). For two-legged characters only; animals follow later.

## 2026-12-20: place the bones by hand

- **Drag a joint to where it belongs.** Show **Rigged model** or **Animated**, press **Place bones** in the corner of the view and drag the dots. A dot goes to the middle of the arm or leg under the pointer, the other side follows like a mirror, and **Undo** takes a step back. **Apply** fits the skin to your skeleton in about 15 seconds and runs the animation again. **Start over** brings back the skeleton as it was made.
- **A skeleton that is not good enough is no longer thrown away.** It appears as **Skeleton to correct**: put it right with Place bones and the job goes on with it.
- **A person's skeleton to start from**, for when the made skeletons miss an arm or a leg: **Use a person's skeleton** while placing bones, or Body = person in the Rig settings. It is sized to the model.

## 2026-12-20: glass

- **Glass no longer turns solid white.** A dome, visor or bottle in the picture gets a blue-grey tint before painting. It stays a solid surface that cannot be seen through, and the job says so.

## 2026-12-20: the Unity package, checked in Unity

- **Unity no longer has to guess which bone is which.** It got a foot, the hands, the head or fingers wrong on 5 of 13 characters. The package now tells it, and all 13 are right.
- **Fewer steps by hand.** Normals, tangents, the normal map, the data pictures and Humanoid are set by files in the package. Copy the `.meta` files along with the others.
- The note no longer says that it was not tried in Unity.

## 2026-12-20: better results

- **No more streaks in hidden places.** Inside clothes, under coats and along inner arms and legs the texture had bands of colour and dotted seams. Places that no view shows well now take a smooth colour from around them. This adds 10 to 15 seconds.
- **Fewer holes in game engines.** Triangles of the game model that faced inwards are turned outwards.
- **Models face forward.** An animal drawn from the side is turned to the front before it gets its skeleton. Set **Faces** in the Rig settings if it guessed wrong.
- **Choose another skeleton.** All tries are shown under **All tries**; enter a number as **Use try** in the Rig settings. The skeletons are not made again.
- **A new texture no longer makes the skeletons and the motion again.** That saves about three minutes.
- **Left and right arms** that the rigging model named the wrong way round are put right.
- **Max detail** no longer switches Enhance on, because Enhance can add relief that your picture does not have.

## 2026-12-20: everyday use

- **The page says when it lost Anazurie**, or when Anazurie was restarted and has a new link. The browser tab shows the step, "Waiting for you", "Done" or "Failed".
- **Make model stays in sight** at the bottom of the window, with its errors, and is switched off while a model is missing.
- **A new texture keeps the low-poly mesh and its UVs** when nothing they depend on changed ("Unchanged"). That saves about a minute and a half.
- **A rerun that cannot work is refused at once**, for example a new texture after Free space deleted the full-detail mesh.
- **A warning when the picture cuts the figure off.**
- **Switching between models is faster.** The browser keeps them until they change.
- **The first start looks at the computer first** (graphics card, memory), and counts the programs in the disk space.
- **Clearer about UltraTex:** treat textures made with it as not for sale without a licence from Black Forest Labs. The README said more than the licence does.
- Removed the Geometry setting "Official Qwen reference", which could never work. Output triangles below 10,000 are refused at the start.
- A job that could not be started leaves no card behind, and a job whose record cannot be read is named at the start.

## 2026-12-20: easier to set up, and licences with every result

- **No CUDA toolkit needed.** The two extensions that had to be compiled now come ready-made.
- **A setup that broke off is noticed** and offered again. So is one that changed with an update: run `scripts/studio.sh models` and keep your choice. If you set Anazurie up before today, it will ask for this once.
- **Fixed versions.** The Python packages are installed in the versions Anazurie was tested with.
- **Licences with every result.** The job card, the terminal and every export say which models made a character and whether they are for non-commercial use only.
- **A second way to make the low-poly mesh**, "reduce", in the Low-poly mesh settings. It keeps faces, glasses and thin parts much closer to the original.
- **Snakes are drawn stretched out** when the job makes a skeleton, and a body that touches itself gives a warning.
- **Snakes can be exported as GLB** and for Godot again. It stopped with an error about a moved top node.
- **`studio rerun --set`** keeps the stage's other settings. It used to set them back to their defaults.
- **Pictures of results** in the README.

## 2026-12-20: sharper faces, whole whiskers, upright creatures

- **No more blurry patches.** On some game models part of the face got almost no texture. The layout now keeps full sharpness there.
- **Thin parts survive.** Whiskers, strands and glasses frames are no longer chipped or deleted when the detailed mesh is reduced. This takes no extra time.
- **Upright creatures.** When every clip is written for a creature ("it walks forward"), an upright dragon is animated as a creature, not as a person. Creatures that walk now keep a foot on the floor.
- **A warning when a character sinks into the floor.**
- **The detail pass fits the graphics memory.** It is made a little coarser when the free memory is too small, where cube-shaped and hollow objects could run out of memory before.
- **Use the drawn views**, a new switch in the Texture settings: paints the back and sides after Turnaround's drawings. Off by default.

## 2026-12-20: tests, and a fixed set of characters

- **The Animated character preset redraws the picture in a neutral pose first.** The step is left out when the picture was drawn from words in such a pose, and when the words name an animal. For a photo of an animal, switch Neutral pose off.
- **Corrected notes in the Unity, Unreal and Godot packages.** Animals are no longer described as Humanoid, the normals are kept on import, and Unity's metallic picture now holds occlusion too. The notes say that they have not been tried in the engines yet; [docs/engine-check.md](docs/engine-check.md) is a list for doing so.
- **Tests** for the Python stages, and all tests run on every push.
- **`scripts/benchmark.py`** runs the same 16 characters each time and compares the figures with an earlier run.

## 2026-12-20: characters that move better

- **Neutral pose**, a new optional step: a picture with the arms close to the body, or of a character that sits or crouches, is redrawn upright with the arms held away before the model is built. The drawing is close to the picture, not identical, and leaves out things held in the hands.
- **Hands stay out of the body.** On stout characters the arms are held further out, by the smallest angle that clears them. On the test beaver the share of the hands inside the body fell from 99 % to 1 % in Idle and from 84 % to 3 % in Run. If they still sink in, the job says so.
- **A character drawn in a squat stands up to walk**, with its feet under its hips. A calm idle also keeps its full length instead of repeating every 1.7 seconds.
- **Creature clips no longer jump** every two seconds and where the loop closes.
- **Clean eyes.** The texture no longer smears the whites of eyes. If you set Anazurie up before today, run `scripts/setup-texture.sh` once to get this.
- **Two-legged characters with wrongly named bones** are recognised by where the bones are, and the bones get the right names.
- **Tidier game model.** The low-poly mesh now lies on the detailed surface: 20 to 25 % closer, with a quarter fewer wrongly coloured spots on two faces. Thin parts such as glasses can still chip.

## 2026-12-20: reruns no longer lose finished work

- **The earlier version is kept.** Running a job again used to delete the later results at once, and cancelling did not bring them back. Now they are set aside, stay visible as "(before)", come back when you cancel before anything new was made, and can be switched with the new version at any time. One earlier version is kept per job; **Free space** deletes it.
- **Change settings or add steps** on a finished job: add a skeleton, animation or Parts later, or change any setting. The job runs again from the first stage that changed.
- **Export after a failed step.** When the skeleton or animation fails, the finished model can still be exported. Export no longer picks up a character left over from before a rerun.
- **The queue survives a restart.** Jobs that were waiting are queued again instead of being marked as failed.
- A refused action now says why on the job card itself.

## 2026-12-19: better characters, and results that say when they are poor

- **Doubts are shown.** A stage's warnings now appear on the job card and in the terminal, and the job says "Done, please check" instead of "Done".
- **A poor skeleton is refused.** When even the best try scores above 1.5, the model goes on without a skeleton and is not animated. Switch off **Refuse a poor skeleton** under Rig to use it anyway. The limit rests on nine models.
- **Pose setting for drawn pictures.** When a job also makes a skeleton, the character is drawn upright with its arms away from the body. The words that gave a beaver without arms or legs in its skeleton now give a good one in 4 of 4 tries (one picture). Descriptions that name an animal are left alone, because the drawing model gave a horse and a wolf human arms. Photos are not changed.
- **Cleaner game model.** Low-poly textures takes its colours from the outermost layer, which repairs torn shirts and spotted glasses. It takes about a minute longer. Ragged teeth remain.
- **Cut-out.** Invisible specks left by BEN3 no longer make the object smaller in the picture the shape is built from.

## 2026-12-19: a new name, a model chooser, models for commercial work, and creatures

3DStudio became **Anazurie**, under the GPL. You now choose the models yourself and accept their licences, one of the ready-made sets may be used commercially from start to finish, and birds, snakes and four-legged animals can be animated.

If you set it up before today, run `scripts/studio.sh models` once: jobs use only models you have accepted there. Files you already have are not downloaded again.

### Added

**Choosing and downloading models**

- **Model chooser.** The first start asks which models to use: **Commercial-friendly** (62 GB), **Best quality** (96 GB) or **Pick your own**. It shows each model's licence and size, and downloads nothing until you have accepted the licences. `scripts/studio.sh models` opens it again; `models list` and `models add <id>` do single steps. The choices stay on your computer, in `models/accepted.json`. Stages use only the models you chose; the page greys out the others and warns when a job cannot run.
- **A full set of models that may be used commercially:** **MOSS-Image** for pictures from a description, **FLUX.2 klein 4B** for the turnaround and the clay detail reference, **TRELLIS.2** for the texture and **Kimodo** for motion. The TRELLIS.2 texture is clearly softer than UltraTex's and sometimes wrong in places, so check the back and the face.
- **Settings to choose between models:** `concept.model`, `cutout.model`, `enhance.model`, `turnaround.model`, `texture.painter`, `animate.model` and `animate.creatures`. `auto` takes the first one you have set up.
- **A mirror of the models**, [AEmotionStudio/anazurie-models](https://huggingface.co/AEmotionStudio/anazurie-models) on Hugging Face (140 GB), so Anazurie does not depend on other people's pages staying up. Downloads come from the mirror and are checked against `stages/mirror.json`; the original, at a fixed version, is used only when the mirror fails. HY-Motion is in [a repository of its own](https://huggingface.co/AEmotionStudio/anazurie-hy-motion), because its licence applies only outside the EU, the UK and South Korea. `scripts/make-mirror.py` fills the mirror.

**New models and abilities**

- **BEN3**, a second background remover, and the first choice for `cutout.model`. It leaves no pale fringe around hair and fur, which used to end up in the texture, and keeps less of a busy background. It is a 0.5 GB download and takes half the graphics memory. BiRefNet stays for clean, hard edges, and other stages still need it.
- **Kimodo**, a second motion model for two-legged characters (`animate.model`): NVIDIA's, free to use commercially and in every country, where HY-Motion's licence leaves out the EU, the UK and South Korea. It is a 2.5 GB download instead of 15.5, makes a clip in a few seconds, and needs 2.5 GB of graphics memory. HY-Motion stays the livelier one for big moves.
- **UniMate**, a motion model for creatures (`animate.creatures`): birds, snakes, dogs, horses and other bodies that the stage used to skip. A 3.0 GB download, under 2 GB of graphics memory, not for commercial use, so it is only in **Best quality**. Tried on an eagle, two snakes, a dog and a horse: flying, slithering, walking, running, leaping and sitting come out well, unusual moves less so.
- **A skeleton for bodies without limbs** (`rig.body`): a snake's bones are laid along the middle of its body, from tail to head, in about two seconds. SkinTokens had left a third of a snake without any bone.
- **foil's own unwrapping** for the low-poly mesh (`unwrap.method = foil`): about a second, with more and smaller pieces.
- **Parts** (`parts`, off by default): splits the finished model into separate objects with **PartLLM**, each with its texture and closed where it was cut, and splits the game model along the same borders. Ask for a number of parts or let the model decide. The page shows each part in its own colour, and **STL parts** exports one STL for each. Borders follow the shape well; names are guesses and often wrong, so parts are numbered. PartLLM is a 9.8 GB download of which 4.8 GB is kept, plus 7 GB for its own Python environment. Its publisher names no licence for the model, so it is only in **Best quality**.

### Changed

- **3DStudio is now Anazurie**, with a logo: an A cut from blue crystal (azurite) with a fleck of gold. The page, the terminal and exported files carry the new name, and the page has a deeper blue look. The `studio` command, `scripts/studio.sh` and the `STUDIO_*` variables keep their names. `scripts/make-logo.py` draws the logo.
- **Licence:** Anazurie is under the GNU General Public License, version 3. `THIRD-PARTY-NOTICES.md` credits the work of others that it includes, and the README now lists every model's licence, including FLUX.2 klein 9B (non-commercial), which the texture stage uses and the README had not mentioned.
- Jobs never download anything.
- **Low-poly UVs** are packed by [foil](https://github.com/codepawl/foil), which fills more of the texture and is faster than our own packer. It also steps in before xatlas when the charts method fails. foil is built into the `studio` program, so there is nothing to install.
- **Hi3D** downloads as one ready-made INT8 file (4.3 GB) instead of 7.7 GB that had to be converted first.
- Choosing the **Pixal3D** rough-shape model in the page switches **Turnaround** on, and choosing another switches it off. The page warns, with a button to put it right, when one is on without the other.
- Every settings panel starts with what the stage is for, and the explanations are rewritten in plainer words, one line per choice.
- `stages/models.toml` is the one list of models. `setup-geometry.sh`, `setup-bridge.sh` and `setup-texture.sh` install programs only; `setup-texture.sh --models` is gone, and the VecShape weights come only with `setup-geometry.sh --vecshape`.

### Fixed

- Jobs started from a description often kept their white background. Qwen-Image saves its pictures with a slightly noisy alpha channel, and the cut-out stage took a single soft pixel for a background that was already transparent, so it skipped the removal. A picture now counts as already cut out only when at least 1% of it is see-through, and **Picture from text** saves without an alpha channel.
- On some characters the rig has a bone above the hips that moves part of the body. Animation left that part behind, so in a walk or run the clothes and a leg stretched, and the loop jumped. It now goes along with the hips.
- A walk or run that starts or ends with standing still now loops: only the steady part is used. A calm idle, which was often taken for a motion that does not repeat, loops as well.
- One long, thin island could shrink everything else in the low-poly UV layout: on one model only 28% of the texture was used. Such an island is now cut in two, and the same model uses 73%.

## 2026-12-15: a turnaround, and Pixal3D

### Added

- **Turnaround** (`turnaround`, off by default): draws the object from the front, left, back and right with Qwen-Image 2.1, which is already on disk for Enhance, so there is nothing new to download. It cuts each view out with BiRefNet and frames all four at one scale. About a minute and a half. It pauses for checking with the check box ticked; **Draw another turnaround** tries a new seed. The front view is the drawn one by default (`front = drawn`); `photo` puts the cut-out there instead.
- **Pixal3D** as a third rough-shape model (`geometry.rough_model = pixal3d`): a TRELLIS.2 fine-tune that builds the shape from the four turnaround views. It runs the same graph as TRELLIS.2 on the private ComfyUI and takes about 50 s. `scripts/setup-pixal3d.sh` fetches its weights (6.8 GB).
- **Turnaround** above the viewer shows the four-view sheet.

TRELLIS.2 from the photo stays the default. On a simple figure, Pixal3D from a drawn turnaround was about as good. On an axe it was worse, because the drawn side views were wrong. See `docs/build-plan.md`.

## 2026-12-15: models from a description, and a look at the photo

### Added

- **From a description**: a job can start from words instead of a photo. A new first stage, **Picture from text** (`concept`), draws one picture with Qwen-Image 2.1 (the files the Enhance stage already uses), and every later stage builds from that picture as it would from a photo. About 30 s. With the check box ticked, the job stops at the picture first; **Try another picture** draws a new one with another seed. In the page, pick **From a description** above the drop area; on the command line, `studio run --prompt "…"`. TRELLIS.2 has no text input of its own; see `docs/build-plan.md` for why this route was chosen over the original TRELLIS text models.
- **Photo preview** in the page: one chosen photo shows large, over a checker pattern so a transparent background is visible, with its pixel size and file size; several show as thumbnails, each with ✕ to remove it. Clay images and side views show a small thumbnail once chosen.

### Changed

- `studio rerun --set concept.…` keeps the job's description, as it already kept uploaded files.

## 2026-12-15: the terminal

### Added

- **Start-up screen** for `scripts/studio.sh`: the Æmotion Studio logo and the 3DStudio wordmark, then the system (OS, CPU, memory, graphics card, free disk), the settings in use (address, memory cap, `STUDIO_*` variables, presets), each stage with its models and whether they are installed, a summary of the jobs on disk, warnings, and the link in a box. It fits itself to narrow terminals.
- **Live activity** in the terminal while the server runs: one timestamped line per event (job queued, started, finished; stage started, done, ready to check, failed with its log path, cancelled) above a status area with the running job's stage, progress bar and time, the queue, and the graphics card, memory and disk. `studio run`, `continue` and `rerun` use the same view and end with a summary.
- `[[requires]]` in `stage.toml`: the files a stage needs, with the setup script that fetches them. The start-up screen and `studio stages` check them.
- `--color auto|always|never`; `NO_COLOR` is respected and piped output is plain.
- `scripts/logo-to-text.py` and `docs/img/aemotion-logo.png`: the source of the terminal logo.

### Changed

- A stage that cannot start now names its setup script.
- Sizes in the terminal are in binary units, as `free -h` and nvidia-smi show them.

## 2026-12-14: the character pipeline

A finished model can now go on to become a rigged, animated game character. Six stages were added or reworked; all are off unless asked for, so a plain photo-to-model job behaves as before. The **Game character** and **Animated character** presets turn them on.

### Added

- **Low-poly mesh** (`retopo`): LATO.2 rebuilds the 300,000-triangle model as a game mesh of about 4,000 vertices. About a minute, 6.5 GB of graphics memory. Set up with `scripts/setup-retopo.sh`.
- **Low-poly UVs** (`unwrap`): our own seams, flattening and packing, giving a few large islands at one texel density. xatlas remains as a setting.
- **Low-poly textures** (`lowbake`): colour, normal, and occlusion-roughness-metallic maps baked from the detailed model onto the game mesh, on the CPU, without Blender.
- **Rig** (`rig`): a skeleton and skin weights from SkinTokens. Several seeds are tried and the one that bends best is kept. Set up with `scripts/setup-rig.sh`.
- **Animate** (`animate`): motion clips written from lines of text by HY-Motion 1.0 and fitted to the rig by our own code, which finds a loop, retargets the motion, and holds standing feet still. Two-legged characters only. Set up with `scripts/setup-animate.sh` (15 GB).
- **Export of the game character**: FBX and GLB now carry the skeleton, skin weights and clips, at a height you set, standing on the floor.
- **Engine packages**: a zip each for Godot, Unity and Unreal, with the model, its pictures arranged for that engine, and import steps.
- **Viewer**: plays animation clips, shows the rest pose, and can draw the bones. New views for the low-poly mesh, its UV layout, the game model, a side-by-side with the detailed model, the skeleton, the pose test and the clips.
- **Presets**: Game character and Animated character.
- `docs/model-catalogue.md`: the models and tools considered for each step, with licences.

### Changed

- **FBX is written by 3DStudio itself** (`stages/fbxlib.py`). Blender is no longer needed by any stage.
- **Export follows a Model choice**: the most finished model the job has, the game model, or the detailed model. Before, it always wrote the detailed model. Pick **Detailed model** to get the old behaviour on a job that has a game model.
- The export stage runs after the new stages (order 10).

### Removed

- `stages/export/blender_fbx.py` and the `STUDIO_BLENDER` setting.

### Known limits

- The character stages have been measured on two characters, a frog and a lion. The lion is rigged but not animated, because the motion model only knows how people move.
- The exported files were read back in Blender and three.js and match what was written. They have not yet been imported into Unity, Unreal or Godot.
- FBX carries colour and normal pictures only; the engine packages bring metallic, roughness and occlusion as separate files to connect by hand.
- Animation is slow to start and uses about 17 GB of system memory, because its text model runs on the processor.
- HY-Motion's licence does not allow use in the EU, the UK or South Korea. The ComfyUI-LATO2 runners used by the low-poly stage are under GPL-3.0.

## 2026-12-13: first version

### Added

- Photo to textured 3D model on one machine: cut-out, optional Enhance, geometry, mesh preparation, texture and detail bake, run as separate stages by a local server with a browser page.
- **Rough-shape models**: VecShape, then TRELLIS.2 as a second choice.
- **Detail models**: Direct3D-V3, then Hi3D v1.0 as a second choice.
- **Texture**: UltraTex, with colour, metallic, roughness and a normal map baked from the full-detail mesh.
- Checks before the slow steps: the cut-out, and a choice between several rough shapes.
- Photos of the back, sides, top and bottom for the texture.
- Export to OBJ, FBX (through Blender), STL and 3MF.
- Presets, a job list with **Run again from here**, and **Free space**.

### Changed

- TRELLIS.2 became the default rough-shape model.
