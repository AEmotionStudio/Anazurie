# Guide

Everything the [README](../README.md) leaves out: each option in the page, the command line, the setup, what to do when something goes wrong, and the licence of every model.

[Starting](#starting) • [The page](#the-page) • [Options](#options) • [Command line](#command-line) • [Setting up](#setting-up) • [When something goes wrong](#when-something-goes-wrong) • [How it is put together](#how-it-is-put-together) • [Licences](#licences)

## Starting

Start Anazurie from the applications menu, or in a terminal in its folder (`~/Anazurie`, unless you chose another):

```sh
scripts/studio.sh
```

If it is not installed yet, see [Setting up](#setting-up).

Anazurie comes without models, so at the first start the page opens its **Models** window. Models for commercial use are on one side, those for non-commercial or research use on the other. Tick the ones you want, or begin with a ready-made choice:

- **Commercial set** (65 GB): only models whose licences allow commercial use, some within limits. It is ticked to begin with.
- **Best quality** (101 GB): the sharpest texture and more, but some of these models are for non-commercial use only, or not for every country.

Each model is listed with its size, its licence, a link and a plain warning where there is one. Models for commercial use have nothing to accept; a non-commercial one is downloaded only after you accept its licence, which is between you and its publisher. Your answers stay on this computer, in `models/accepted.json`. Jobs use only the models you chose and never download anything themselves. **Models**, at the bottom of the rail, opens the window again at any time: to add a model you left out, one that a newer version of Anazurie can use, or to leave one out. The download goes on in the background and can be stopped; jobs with the models you have can run meanwhile, and wait only while a setup script is busy. In a terminal, `scripts/studio.sh models` and `scripts/studio.sh models add <id>` do the same.

Models come from [our mirror](https://huggingface.co/AEmotionStudio/anazurie-models), and the files in [stages/mirror.json](../stages/mirror.json) are checked against known checksums. Only when the mirror cannot be used is the same file fetched from its original page, at a fixed version and with the same check. The licences are the same wherever a file comes from. HY-Motion has [a mirror of its own](https://huggingface.co/AEmotionStudio/anazurie-hy-motion), because its licence applies only outside the EU, the UK and South Korea.

Each start builds anything that is out of date, then shows the start-up screen and a link such as `http://127.0.0.1:7860/?token=…`. From the menu the page opens by itself; from a terminal, open the link in a browser, or start with `scripts/studio.sh serve --open`. The link carries a one-session key; without it the server refuses requests. Stop with Ctrl-C, or close the terminal window.

The start-up screen reports the machine (system, CPU, memory, graphics card and its free memory, free disk), the settings in use (memory cap, any `STUDIO_*` variables), each stage with the models it needs and whether they are installed (a missing one says how to get it), the jobs on disk, and warnings, for example too little free graphics memory for a job. After that, the terminal keeps a line for each event (a stage started, finished, failed with the path of its log, a job waiting for a check) under a status area that shows the running job's stage, progress and time, with the graphics card, memory and disk below it. `scripts/studio.sh run` shows the same.

Colour is used only in a terminal. Set `NO_COLOR=1` or pass `--color never` to turn it off; piped output is always plain.

## The page

1. The page opens on **New**. Drop one or more photos on the white print; each becomes one model. If you have a rough 3D shape of your own (GLB, OBJ or PLY), drop it in the dark case beside it. Everything you chose is shown there with its name and size, to check, replace or remove. Or choose **A description** and say what to make: a picture is drawn from the words first, and the model is built from that.
2. Pick what to make, change **All settings** if you like, then press **Make model**.
3. Watch the job in the strip along the bottom. Gold means that it waits for you. When it is done, the model fills the window.
4. The rail on the left opens one panel at a time: **View** lists everything the job can show, from the final model to the photo; **Steps** runs a step again or changes its settings; **Move** has clips and a weapon; **Files** has every download and the other formats. **Download** below the model saves the finished one.

![The page with a photo and a rough mesh chosen for the next model](img/page-new.jpg)

Best photos: one object, seen from the front, in flat even light. Shadows and highlights in the photo are painted onto the model.

## Options

### Starting a job

- **What to make** fills in the settings for a common goal. Low-poly makes a 20,000-triangle model with a 2K texture; Max detail makes a one-million-triangle model with a 4K normal map; Game character adds the low-poly game mesh with its textures and a rig; Animated character adds motion clips to that, and redraws a photo in a neutral pose first (switch that off for an animal). Settings can still be changed after picking one.
- **Check the cut-out and the rough shape before going on** stops the job twice: after a few seconds, to show how the object was cut out of the photo, and after about a minute and a half, to show the rough shape before the slow detail pass. Set **Rough shapes to try** (Shape settings) to 2–4 to get several shapes to choose from; the one on screen when you press the button is the one used. Each extra shape adds about a minute and a half.
- **From a description** draws a picture (15 to 25 seconds, or a little over a minute with MOSS-Image) and builds the model from it. Say what the object is, what it is made of and its colours; one object works best. Tick the check box to see the picture first: **Looks right, continue** goes on, **Try another picture** draws a new one. **Frame it for 3D** (Picture from text settings, on by default) adds to your words that the picture should show one whole object from the front on plain white in even light, which is what the later stages build best from. **Drawing model** picks Qwen-Image 2.1, MOSS-Image or FLUX.2 klein 4B; the last two may be used commercially.
- **A photo with a transparent background** is used as it is: your own cut-out replaces the automatic one.
- **Redraw it in a neutral pose** (Neutral pose settings, off by default) is for characters on two legs that should get a skeleton. The character is redrawn upright with its arms away from its body, and the model is built from that drawing. Use it when the picture shows the arms close to the body, or the character sitting or crouching. It takes about half a minute. The drawing is close to the picture but not identical, and things held in the hands are usually left out, so tick the check box and compare it first. FLUX.2 klein 4B, the first choice, keeps the body shape closest; Qwen-Image 2.1 tends to make stout characters slimmer.
- **Cut-out model** (Cut-out settings) picks what removes the background. **BEN3**, the first choice, leaves no pale fringe around hair and fur and copes better with a busy background, but may trim the thinnest strands. **BiRefNet-V2** has the most exact edges of the three and keeps fine strands of hair and fur, but may keep lettering that is in the picture, and leaves glass solid, so a glass dome is not made clear. **BiRefNet** is the older version, which other steps need anyway.
- **Glass** (Cut-out settings) — a round piece of glass, such as a dome over a robot's head, a bubble or a jar, is left out of the cut-out, so that the model is built of what is inside it. Low-poly textures puts it back as a clear shell: turned round from its outline in the picture, see-through, tinted as in the picture. It rides on the bone under it in every clip and goes into every export as a second material, called glass; in Unity and Unreal set it to transparent by hand, as the package's note says. Glass that is not round, such as a visor or spectacles, keeps the old way: it stays in, tinted, and cannot be seen through. **tint** does that for all glass.

### Shape and texture

- **Detail reference** (off by default) first turns the photo into a normal map, and the detail pass follows that instead of the photo. It gives crisper surface detail and adds half a minute to a minute. It can change small features such as eyes and add relief that your picture does not have, so no preset switches it on; look at **Detail reference** to see what it made. With FLUX.2 klein 4B as the drawing model it makes a grey clay render instead of a normal map.
- **Rough-shape model** (Shape settings) switches the rough shape from TRELLIS.2 to VecShape. TRELLIS.2, the default, takes about a minute and a half against two, gives a cleaner shape with no tears, and is the better choice for most pictures. It may turn the object to face its own way rather than the photo's, and it needs the cut-out stage left on (or a photo with a transparent background). VecShape is the model Direct3D-V3 was published with and works without a cut-out.
- **Four views** (off by default) draws the object from the front, left, back and right with Qwen-Image 2.1 (about a minute and a half) or FLUX.2 klein 4B (about a minute), and **Rough-shape model: Pixal3D** (Shape settings) builds the rough shape from those four views instead of the photo alone. Choosing Pixal3D in the page switches Four views on for you, and the page warns when only one of the two is on; on the command line, set both. Worth trying when TRELLIS.2 gets the sides or back of a character wrong; on flat or thin objects the drawn side views are often wrong, and then so is the shape. Tick the check box to see the four views first: **Draw another turnaround** tries a new seed. Needs Pixal3D among your models.
- **Texture model** (Texture settings) chooses between UltraTex, which is the sharpest and keeps closest to the picture but may not be used commercially, and TRELLIS.2, which may. TRELLIS.2 is softer, most of all in faces and small patterns. It can only colour a model whose rough shape came from TRELLIS.2 or Pixal3D, not your own rough mesh. TRELLIS.2 takes about two minutes. UltraTex takes about three, and more with a larger **View resolution**: about four at 1536 and seven and a half at 2048.
- **Detail model** (Shape settings) switches the detail pass from Direct3D-V3 1.1 to Hi3D v1.0. Both build on the same rough shape, so it is a second opinion when the first result is not what you wanted: tick the rough-shape check, or use **Run again from here** on Shape. Hi3D needs to be among your models (**Models**, at the bottom of the rail). At 1536 it takes about five and a half minutes, at the default 1024 less.
- **Your own rough mesh** and **More pictures** go with a single photo: a rough mesh (GLB, OBJ or PLY), and your own clay render or normal map. A rough mesh of your own skips the rough-shape model. More pictures also takes photos of the back, sides, top and bottom for the texture; without them the unseen sides are made up from the front photo.

### Game characters

#### Low-poly mesh

**Make a low-poly mesh** (Low-poly mesh settings, or the **Game character** preset) rebuilds the prepared mesh as a light game mesh with LATO.2, part by part when PartLLM is among your models (see **lato2_parts** below), otherwise in one go: about 4,000 vertices and 8,000 triangles by default, closed and in one piece where the model is. It appears as **Low-poly** in the **View** panel; use Wireframe to see the layout. Needs LATO.2 among your models; in one go it takes about a minute and about 6.5 GB of graphics memory, but loses small realistic faces (the eyes and nose go, and their texture comes out broken), so the job warns when PartLLM is missing.

**Way of making it: reduce** takes triangles away from the detailed mesh instead: it needs no model, takes seconds, allows up to 20,000 vertices and keeps faces, glasses and other thin parts much closer to the original, with less regular triangles and sometimes open edges. On three test characters the surface was two to five times closer; two of them also bent better, and one got a worse skeleton.

**Way of making it: autoremesher** lays the model out in quads with AutoRemesher and also saves them as `lowpoly_quads.obj`, for editing by hand: no graphics card, about 10 seconds. On a test character it lost the fingers, the edges of a shirt and the arms of sunglasses that LATO.2 kept, and left more small holes, so it suits solid shapes better than clothes and hands. It needs AutoRemesher among your models, and a display (or `xvfb-run`).

**Way of making it: lato2_parts** runs LATO.2 part by part, as its paper describes but its code does not include: PartLLM splits the model into about ten parts first (**Parts** setting), each part gets its vertices alone, enlarged to fill LATO.2's grid, and LATO.2 then joins them all. It is the default when PartLLM is set up. On five test characters it came out better than plain LATO.2: realistic faces whole where plain LATO.2 lost them, the sunglasses, ears and fingers kept, far fewer folds and no holes; one shirt front came out more ragged. Up to 8,000 vertices, about three to four minutes; needs PartLLM as well as LATO.2. **lato2** asks for plain LATO.2 in one go.

#### Low-poly UVs

**Low-poly UVs** follows by itself whenever a low-poly mesh was made: it lays the mesh out flat in a few large islands, all at the same texel density, on the CPU in 10 to 30 seconds (up to a minute and a half on some meshes). **Low-poly UVs** in the **View** panel shows the mesh with a checker pattern, and **UV layout** the islands. The islands are packed by [foil](https://github.com/codepawl/foil). Under Low-poly UVs the method can be switched to foil's own unwrapping, which takes about a second but cuts the mesh into more pieces, or to xatlas.

#### Low-poly textures

**Low-poly textures** follows the UVs: the low-poly mesh gets the detailed model's colour, surface detail (as a normal map), metallic and roughness, plus an ambient occlusion map, all at 2048 by default. It takes about a minute on the CPU and needs no graphics memory. **Game model** in the **View** panel shows the result, and **Detailed vs game model** shows the two side by side under the same light.

#### Skeleton

**Rig the model** (Skeleton settings, or the **Game character** preset) gives the game model a skeleton and skin weights with SkinTokens. A snake, or anything else without limbs, gets its bones laid along the middle of its body instead. Otherwise it makes four tries with different seeds, a few seconds each, measures how each one bends and keeps the best, then tidies its weights. A two-legged character gets Mixamo bone names by default; a four-legged animal gets the same kind of names for its spine, neck, head, legs and tail where they are clear. Other shapes, such as a bird or a spider, get a skeleton too, but the names then mean little. **Skeleton** and **Pose test** in the **View** panel show the result; the pose test marks in red the faces that tore when the model was bent. **All tries** shows every skeleton that was made: to take another one, enter its number as **Use try** and run from Rig again. A model drawn from the side, as animals often are, is turned to face forward first; set **Faces** when it guessed wrong.

A joint in the wrong place can be put right by hand: show **Rigged model** or **Animated**, press **Place bones** under **Correct the rig** below the model and drag the dots (with Shift, the bones below come along; **Both sides** mirrors the other side), then **Apply**. To see where the model will bend, pick a clip beside it: it plays with the bones where you put them, the skin around the moved joints shared out roughly by distance (dragging waits until you choose Rest pose again). SkinTokens then fits the skin to the bones where you put them, in about 15 seconds; on a body without limbs the skin around each moved joint is shared out again along the bones, in seconds. When no skeleton is good enough, the best one appears as **Skeleton to correct**, to be put right the same way, and **Use a person's skeleton** puts a standard one in its place, sized to the model.

**Paint weights**, beside Place bones, shows how strongly one bone moves the skin, from blue (not at all) to red (alone), and lets you paint it: **Add**, **Take away** or **Even out**, with a size and strength, on both sides at once if you like; Alt-click picks the bone that moves a spot most, and a clip can be played to see the result. **Whole piece** gives a whole separate piece of the mesh to the bone with one click: choose the hand and click a sword modelled with the character, and it stays stiff in the hand. **Apply** runs the Rig step again in a few seconds, with your weights put over the ones it made, and what follows.

**Weapon**, in the **Move** panel, joins a model to the right or left hand: a GLB file, or the game model of another job. It hangs from a bone of its own, moves with every clip and goes into every export; its colours share the character's textures, at half their size. By itself the narrower end of the model goes into the palm, pointing forward, 45 % as long as the character is tall. **Place in the view** moves it, turns it and makes it larger or smaller with handles; **Apply** runs the Rig step again in seconds.

The whole Skeleton step takes 25 to 50 seconds and up to 3 GB of graphics memory, and needs SkinTokens among your models.

#### Clips from words

**Animate the model** (Clips settings, or the **Animated character** preset) writes motion clips from lines of text and fits them to the rigged model. In **Clips**, write one clip per part between semicolons, as `Name: what the person does`; the default is an idle, a walk and a run. Where a motion repeats, the stage keeps one stretch of it and closes it into a loop that stays on the spot; feet that stand on the ground are held still. A stout character holds its arms just far enough out to keep its hands clear of its body, and one drawn in a squat stands up to walk.

Parts that no clip moves, such as an animal's ears, tail or wings, swing after the body, lag behind and settle (**Swing loose parts**, on by default, with a **Looseness** from 0 to 1); the swing is baked into the clips, so every engine plays it without physics of its own, and a loop still runs smoothly into its start. Fingers, toes and weapons stay as they are. A person's hair and loose cloth swing too when the Hair and Clothes steps have given them bones. **Animated** in the **View** panel plays the clips (pick one below the model; **Bones** draws the skeleton), and **Clips** shows six moments of each.

#### Ready-made clips

**Clip library** (in the **Move** panel, once a job has a skeleton) holds 250 ready-made clips for people from [Mesh2Motion](https://github.com/Mesh2Motion/mesh2motion-app): walks and runs, attacks with sword, bow or pistol, dances, work, climbing, swimming.

For animals it has 84 more: 33 made for a fox and a horse (walk, trot, run, sit, sleep, bark, howl, rear up, eat), and others for a bird (flap, glide, hop, take off, land), a dragon (fly, breathe fire, roar), a kaiju (a two-legged beast with a tail: walk, tail attack, swim), a shark (swim), a snake (side winding, coil, bite) and a spider (walk, jump, threaten). The library first shows the clips that suit the job's skeleton; choose another body above the list for the others. Search, watch a clip on Mesh2Motion's figure, tick the ones you want and press **Apply**. They are fitted to your character the same way as the motion written from words, a few seconds each, and added to those clips; untick **Also the clips written in words** to use only these, which needs no motion model. The clips are CC0, free for any use.

The animals' clips are fitted to any skeleton by its shape, whatever the bones are called, and keep the model's own stance: its line from head to tail, and its legs, wings and arms, are paired with the clip's by kind, side and place along the body. So a dragon's clips also move a bat, a fox's a cat, and a dragon sitting up with its front legs held like arms moves them as the clip's dragon moves its front legs. A snake lying in any direction is followed from its head. A clip moves only what both bodies have: a spider's clip on a dog moves the dog's four legs as four of the spider's. Flying clips keep the clip's height in the air; a clip written in words whose name or words say it flies, soars, glides or hovers is lifted until its lowest point is a fifth of the model's size off the floor. Choose them under **Models** (54 MB, no graphics card needed). In the settings they are **Ready clips**: names with semicolons between them.

#### Your own clips

Below the clip library in the **Move** panel, add FBX or GLB animation files, such as ones downloaded from Mixamo, and every animation in them becomes a clip of your character after **Apply**. A skeleton with Mixamo, Unreal or VRoid bone names (a prefix such as `mixamorig:` does not matter) is taken for a person's; any other is taken apart by its shape as an animal's, of any build: four legs, wings, eight legs, or none, lying like a snake. Either may face any way; an animal is turned towards a bone named head, neck, skull, jaw, beak or snout, or, with no such name, towards the highest end the front legs or wings branch off on the way to (less sure: on Mesh2Motion's skeletons without their names the bird, dragon, fox, horse and kaiju came out right, the shark and spider backwards). An FBX file is turned into GLB when you add it, by the server itself; nothing else is needed. The files are kept in the job's `input/clips` folder; from the command line, `studio clip JOB FILE…` adds them, and the Animate setting **Your own clips** names them. A clip whose last frame matches its first repeats; otherwise a loop is looked for in it, as in the clips written in words.

#### Motion from a video

Add a video under **Your own clips** in the **Move** panel, and your model does what the person or animal in it does, whatever its own build; a jaguar's run also moves a horse. Film one body, whole, for up to 30 seconds, best from the side with the camera level; if there are several, the largest is followed. The background is taken away first, the way covered is worked out from the feet, and a motion that repeats becomes a loop. Jumps stay on the ground, and fingers are not read. It needs **MoCapAnything V2** (2.6 GB, under Models) and takes about 15 seconds plus twice the length of the video, with 3 GB of graphics memory.

#### Which motion model

**Motion model** (Clips settings) picks what makes the motion of a two-legged character. **Kimodo** is free to use commercially in every country, small (2.5 GB) and quick: a few seconds a clip, 2.5 GB of graphics memory. **HY-Motion 1.0** is livelier in big moves such as punches and dancing, but takes 15 GB of disk, about 20 seconds a clip after about 20 seconds to begin, and about 5.5 GB of graphics memory, and its licence does not allow use in the EU, the UK or South Korea; read it before using the clips.

#### Creatures

**Creatures** (Clips settings) lets **UniMate** animate birds, snakes, four-legged animals and other bodies that Kimodo and HY-Motion do not know. It is not for commercial use. Start a clip with "it" and describe one simple movement, such as `Fly: it flies in place with its wings` or `Slither: it slithers in place`; an animal on four legs may also be named, as in `Walk: a fox walks forward`. It is good at flying, slithering and the moves of four-legged animals (walk, run, leap, sit, rear up), and weaker at anything unusual; without it, clips for creatures cannot be written from words, but [ready-made clips](#ready-made-clips), [your own](#your-own-clips) and [a video](#motion-from-a-video) still move them.

#### Loose cloth

**Loose cloth** (Loose cloth settings, off by default) makes skirts, dresses and robes to the floor, coat tails and loincloths sway. It slices the legs from the hips to the ankles and finds the cloth: rings that cross the middle line between the legs facing outwards (a skirt), or that cover less than half the way round a leg (a flap). It then hangs up to eight chains of bones from the hips, one in each direction the cloth hangs (**Directions**, 8). The cloth is bound to the two chains either side of it, and where its hem is joined to the ankles the mesh is cut so it comes away. **Animate** swings these bones after the body: from where the legs would carry the cloth, kept out of the legs, and no further than 45° from there (15° for cloth to the floor all round, which hides legs that were never modelled whole). Trousers, body suits and armour skirts are told apart by the body going in between the legs, and a round body by the hips holding more of it than the legs; on these the step passes by itself. A cape, or a coat open in front, hangs from the hips instead of the legs, and over a skirt it has chains of its own.

**Motion** chooses what swings these bones. **Springs** (the default) needs nothing more. **NeDO** has [NeDO](https://github.com/zhojyu/nedo), a learned cloth solver, simulate the cloth through each clip against tubes round the legs and arms and the floor; the cloth then hangs from the waist and folds round each stepping leg, and its motion is fitted back onto the same bones (to 1.4 to 4.2 cm on average), so the exports need no physics. It adds about 10 seconds a clip and under 1 GB of graphics memory to Animate; with a cape over a skirt, NeDO moves the cape and the springs the skirt; a clip NeDO fails on keeps the springs, with a warning. **Loose cloth** in the **View** panel shows the model from three sides with the cloth tinted and the chains drawn on; **With loose cloth** is the model. About 3 seconds, no graphics card.

#### Hair

**Hair cards** (Hair settings, off by default) gives a rigged character hair that swings. MediaPipe finds the face, which gives the head's size and place; face parsing on pictures from all round the head finds the model's own hair; [HairDeck](https://github.com/hyz317/HairDeck) draws hair cards for that hair several times (**Takes to choose from**, 8) and the take closest to it is kept, each card cut where it leaves the hair or would hang over the eyes or mouth. HairDeck then draws chains of bones for the cards, which become bones under the head; the cards and the model's own hair are bound to them, the own hair drawn in a little so the cards lie over it. **Animate** swings these bones about where the head carries them, so that a long lock does not fly up, and the exports carry them. **Most cards** (80) and **Rows per card** (10) keep the cards light: 1,000 to 1,700 vertices on four test characters. **Hair cards** in the **View** panel shows the head from four sides with the chains drawn on, and the hair that was found; **With hair** is the model. The cards' colours are painted into a free square of the colour picture. About 35 seconds and 1.2 GB of graphics memory; needs HairDeck, MediaPipe and face parsing among your models. On a model with no face MediaPipe recognises, or no hair it can find, the step passes by itself.

#### Faces

**Face shapes** (Face settings, off by default) gives a rigged character's face the 53 expression shapes Apple's ARKit names (eyeBlinkLeft, jawOpen, mouthSmileLeft and the rest), so a game, a face-capture app or your own animation can move it. MediaPipe finds 478 points on a front picture of the head; the face of the [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit) template is laid onto them and its expressions copied over. The mesh gets more vertices around the eyes and mouth, the lips are cut apart with a dark mouth inside, and the blinks are built on the whole painted eye, so cartoon eyes close all the way. Every clip of 2.5 seconds or more gets a blink every few seconds, and an idle clip a breathing mouth. **Face shapes** in the **View** panel shows the face at rest, blinking, with the jaw open, talking, smiling and with the brows up; **With face** is the model. People, and cartoon and creature faces close to a person's; on a model with no face MediaPipe recognises (an animal, a helmet, a robot) the step passes by itself. **Finding the eyes**: face parsing (SegFormer-B2) sees the whole of a painted eye and the line between the lips; without it, the white of the eye is followed. No graphics card, about 10 seconds; adds 1 to 2 MB to the model. The shapes go into the GLB as morph targets and into FBX and the engine packages as blend shapes, with the lighter copies too.

### Results

#### Split into parts

**Split into parts** (Separate parts settings) takes the finished model apart with PartLLM: a head, arms and a base, for example, each a separate object in one GLB, with its texture and closed where it was cut. Ask for a **Number of parts** (10 by default), or 0 to let the model decide, which can give anything from 2 to 20. It takes one to two minutes and about 7.5 GB of graphics memory. **Parts** in the **View** panel gives each part its own colour; point at its name to see it alone. Parts are numbered from the largest, and the name beside the number is a guess that is often wrong. If the job has a game model, that is split along the same borders as **Game parts**, where very small parts can disappear. A rigged or animated model is not split. To add it to a job that was made without it, use **Change settings or add steps** on the job.

#### Pick parts

**Pick parts** (beside Download, on the finished or textured model) makes just the parts you want: click on a shirt, a hat or a tail, and GeoSAM2 finds all of it. If it takes too much or too little, press **Other guess**, click more places to add, or **Take away** what does not belong (Alt-click does the same); a shirt that comes with the arms is put right by taking the arms away. Name the parts if you like, then **Cut out these parts**. The rest stays in one piece, or **Split the rest too** has PartLLM divide it. Getting ready takes 6 to 9 seconds and each click about a second, with about 3 GB of graphics memory; cutting takes about 10 seconds. A spot that cannot be seen from outside is refused. Your picks are kept with the job, so you can come back and change them. Needs GeoSAM2 among your models; PartLLM only for the rest.

#### Other file formats

**Other formats** (in the **Files** panel, on a finished job) writes the model for use elsewhere. **Model** picks which one: the most finished the job has (animated, with its face shapes when the Face step made some and its hair cards and cloth bones when the Hair and Clothes steps made them, else rigged, else the game model, else the detailed model), the game model, or the detailed model. **Height** is how tall it is in FBX, GLB and the engine packages, where it stands on the floor.

- **OBJ**: OBJ, MTL and separate texture files in a zip, at the pipeline's own size.
- **FBX**: binary FBX with the colour and normal pictures embedded and, when the model has them, its skeleton, skin weights, face shapes (blend shapes, with their curves in the clips) and animation clips. Anazurie writes it itself; Blender is not needed. FBX has no place for metallic and roughness, so use GLB or an engine package when those matter.
- **GLB**: the same model as a GLB in metres.
- **Godot**, **Unity**, **Unreal**: a zip for that engine with a note on importing. Godot gets a GLB whose repeating clips are named so that Godot loops them. Unity gets an FBX with metallic, occlusion and smoothness in one picture and occlusion in another, and settings files (`.meta`) that tell it which bone is which. Unreal gets an FBX with Unreal's bone names under a root bone, an occlusion-roughness-metallic picture and a normal map with green flipped. The Unity package was checked in Unity 6.6 (URP); the other two have not been imported into their engines yet, so check the result.
- **STL**, **3MF**: the shape only, for 3D printing, from the full-detail mesh, 100 mm on the longest side, standing upright.
- **STL parts** (only when the job was split): a zip with one STL for each part, all in one size, for printing in pieces.
- **Levels of detail** (1 to 3) adds lighter copies of the model, each with half the triangles of the one before, for an engine to show from further away. They are made by taking triangles away and keep the model's own UVs, textures and skin weights, so they move with the skeleton in every clip. FBX and the Unreal package hold them in a LOD group, the Unity package names them `_LOD1` and on, which Unity turns into a LOD Group by itself, and GLB keeps them with the `MSFT_lod` extension, which viewers that do not know it ignore. Godot makes its own, so its package has none.
- **Collision** adds convex shapes around a model without a skeleton, for an engine's physics, made by Hullyeah: **Convex parts** (at most 8 by default, 32 corners each; part by part when the job was split into parts, which fits a character standing with its arms out much better) or **One hull**. FBX and the Unreal package get them as `UCX_` meshes, the Godot package as `-convcolonly` nodes, and the Unity package as `collision.fbx`, with a note on making Mesh Colliders. A rigged or animated model gets none: engines give a moving character a capsule or a physics body of their own. Needs Hullyeah among your models.

### Looking and tidying up

- **Soft / Side / Front light**, **Picture** and **Turntable** sit above the viewer. Picture downloads the current view as a PNG with a transparent background; Turntable records one full turn as a WebM video.
- **Free space** (under **All jobs**, or per job in **Steps**) deletes the full-detail and rough meshes of finished jobs, which are most of a job's size, and the version from before the last rerun. The current model stays. Re-baking or exporting print files in full detail afterwards needs Shape run again.
- **Rename** in **Steps** changes its name.
- **Run again from here** and **…with a new seed** on each stage row redo that stage and the ones after it. The stages before it are kept as they are.
- **Change settings or add steps** on a finished job opens its settings. Change what you like, or switch on a step such as the skeleton or Parts; the job runs again from the first stage you changed.
- **The version from before a rerun is kept.** While the rerun is busy you can still look at it, marked "(before)". If you cancel before anything new was made, it comes back by itself. Afterwards **Switch to the other version** changes between the two. Only one earlier version is kept, so the next rerun replaces it.

## Command line

The command is called `studio`; `scripts/studio.sh` builds it when needed and passes on whatever follows.

```sh
scripts/studio.sh run photo.png                       # one model, wait for it
scripts/studio.sh run photo.png --review              # stop at the cut-out, then at the rough shape
scripts/studio.sh continue <job>                      # go on after a check
scripts/studio.sh run --prompt "a carved wooden owl" --review   # from a description: stop at the picture first
scripts/studio.sh rerun <job> --from concept --set concept.seed=7 # draw another picture
scripts/studio.sh run photo.png --review --set geometry.candidates=3
scripts/studio.sh continue <job> --set geometry.pick=2   # use the second rough shape
scripts/studio.sh run photo.png --view-back back.png --view-left left.png
scripts/studio.sh rerun <job> --from export --set export.formats=obj,fbx,stl,3mf
scripts/studio.sh rerun <job> --from export --set export.formats=godot,unity,unreal --set export.height_m=1.2
scripts/studio.sh slim [<job>]                        # free space on one job, or all
scripts/studio.sh rerun <job> --from texture --set texture.seed=7
scripts/studio.sh run photo.png --set enhance.enabled=true
scripts/studio.sh run photo.png --clay-image clay.png --coarse-mesh rough.glb
scripts/studio.sh run photo.png --preset low-poly
scripts/studio.sh run photo.png --preset game-character          # also make a LATO.2 low-poly mesh
scripts/studio.sh rerun <job> --from retopo --set retopo.enabled=true --set retopo.vertex_count=5000
scripts/studio.sh rerun <job> --from unwrap --set unwrap.max_stretch=2.0   # fewer, larger UV islands
scripts/studio.sh rerun <job> --from lowbake --set lowbake.size=4096       # larger maps for the game model
scripts/studio.sh rerun <job> --from rig --set rig.enabled=true --set rig.tries=8   # rig the game model, trying eight seeds
scripts/studio.sh rerun <job> --from animate --set animate.enabled=true --set "animate.clips=Wave: A person waves with the right hand"   # animate the rigged model
scripts/studio.sh rerun <job> --from animate --set animate.enabled=true --set "animate.clips=Walk: it walks forward; Run: it runs forward"   # a rigged animal, with UniMate
scripts/studio.sh clip <job> walk.mp4 && scripts/studio.sh rerun <job> --from animate --set animate.enabled=true --set animate.own=walk.mp4   # move like the video
scripts/studio.sh rerun <job> --from cutout --set cutout.model=birefnet   # another background remover
scripts/studio.sh rerun <job> --from parts --set parts.enabled=true --set parts.parts=12 --set export.formats=parts_stl   # split into parts, with an STL of each
scripts/studio.sh run photo.png --set geometry.detail_model=hi3d   # Hi3D for the detail pass
scripts/studio.sh run photo.png --set geometry.rough_model=vecshape # VecShape for the rough shape
scripts/studio.sh models                              # choose models in the terminal instead of the page
scripts/studio.sh models list                         # every model, its licence and size
scripts/studio.sh models add hi3d vecshape            # add models by name
scripts/studio.sh stages                              # every stage and setting
scripts/studio.sh presets                             # every preset and what it changes
scripts/studio.sh serve --port 7861
```

Results land in `jobs/<job>/`: `bake/final.glb` is the finished model, `texture/textured.glb` the same without the normal map, `geometry/mesh.glb` the full-detail mesh (about 4 million triangles, no texture), and `logs/` holds one log per stage.

## Setting up

You need Linux as new as Ubuntu 22.04 on a 64-bit Intel or AMD processor, an NVIDIA card with 12 GB (RTX 20 series or newer) with NVIDIA's driver 580 or newer, and 80 to 130 GB of disk for the two ready-made choices of models with their Python environments. Then one command does the rest:

```sh
curl -fsSL https://raw.githubusercontent.com/AEmotionStudio/Anazurie/main/install.sh | bash
```

If the system says that `curl` is not found, install it first, on Ubuntu with `sudo apt install curl`. This is what the command does:

1. **It looks for what only your system can give:** git, curl, a C++ compiler, xz and two OpenGL libraries. If one is missing, it names it, asks for your password and installs it with apt, dnf, pacman or zypper. With another package manager it stops and says what to install.
2. **It fetches Anazurie** into `~/Anazurie`.
3. **It gets the programs Anazurie is built with:** [uv](https://docs.astral.sh/uv/), [Node.js](https://nodejs.org), [pnpm](https://pnpm.io) and [Rust](https://rustup.rs). They go into the folder `.programs` inside Anazurie's own; one you already have is used when it is new enough, and is not changed.
4. **It builds Anazurie,** which takes a few minutes the first time, adds it to your applications menu, starts it and opens the page.

It does not install NVIDIA's driver, only says when it finds none. It downloads no models: you choose those in the page, which then sets up the Python environments they need. Nothing has to be compiled for the graphics card: the two CUDA extensions come ready-made, and only where they do not load is NVIDIA's CUDA toolkit needed to build them. A download that was stopped goes on where it was when you save your choice under **Models** again.

**Options.** They go after `bash -s --`, and another folder before `bash`:

```sh
curl -fsSL https://raw.githubusercontent.com/AEmotionStudio/Anazurie/main/install.sh | bash -s -- --no-start   # install, do not start
curl -fsSL https://raw.githubusercontent.com/AEmotionStudio/Anazurie/main/install.sh | bash -s -- --no-menu    # no entry in the applications menu
curl -fsSL https://raw.githubusercontent.com/AEmotionStudio/Anazurie/main/install.sh | ANAZURIE_DIR=/big/disk/Anazurie bash   # another folder
```

If you have fetched the folder yourself, with `git clone`, run `./install.sh` in it; it knows the same two options.

**Models you already have.** If there is a ComfyUI on this computer, the model files in `~/ComfyUI/models` are found and not downloaded again. If its models are somewhere else, name that folder in `MAIN_COMFY_MODELS` each time you start Anazurie: `MAIN_COMFY_MODELS=/big/disk/models scripts/studio.sh`. Anazurie only reads there, and does not need ComfyUI itself.

### Updating

Stop Anazurie and run the same command again, with the same `ANAZURIE_DIR` if you gave one. It fetches the newest version, builds it and starts it; your models, settings and jobs stay. In a folder that you cloned yourself, use `git pull` and then `./install.sh`.

When a setup script has changed, or an earlier setup broke off, the start-up screen says so; open **Models** and press **Save and update**, and only what changed is done again. Models that are there already are not downloaded again. The Python packages are installed in the versions Anazurie was tested with, listed in `scripts/versions`.

### Moving and removing

**To move Anazurie,** for example to a larger disk, stop it, move the folder and leave a link in the old place:

```sh
mv ~/Anazurie /big/disk/Anazurie
ln -s /big/disk/Anazurie ~/Anazurie
```

The link is needed, because the folder holds links to its model files by their full path; without it, models seem to be missing. The menu entry goes on working through the link.

**To remove it,** save what you want to keep from `jobs`, then:

```sh
~/Anazurie/scripts/menu.sh remove   # takes it out of the applications menu
rm -rf ~/Anazurie
```

If you moved the folder as above, `~/Anazurie` is only the link; delete the real folder as well.

What stays in your home folder is what uv and pnpm keep of their downloads, in `~/.cache/uv`, `~/.local/share/uv` and `~/.local/share/pnpm`, and Rust in `~/.cargo` if you had your own. Other projects may use those too. Programs that were installed with your password stay as well.

### The setup scripts

**Save and download** runs these by itself. They can also be run by hand; each one says at its top what it does. `setup-geometry.sh`, `setup-bridge.sh` and `setup-texture.sh` install programs only; the environment of `setup-texture.sh` (6 GB) serves every step that draws, paints or makes a skeleton. The others (`setup-ben3.sh`, `setup-birefnet-v2.sh`, `setup-trellis.sh`, `setup-pixal3d.sh`, `setup-hi3d.sh`, `setup-retopo.sh`, `setup-autoremesher.sh`, `setup-hullyeah.sh`, `setup-rig.sh`, `setup-animate.sh`, `setup-kimodo.sh`, `setup-unimate.sh`, `setup-library.sh`, `setup-mocapanything.sh`, `setup-parts.sh`, `setup-geosam2.sh`) also download models, under the licences listed [below](#licences), without asking.

LATO.2's code and the `sakalond/ComfyUI-LATO2` runners that start it are kept in `stages/retopo/vendor` at pinned commits; the runners replace LATO.2's compiled extensions with plain Python and rebuild its faces into one closed surface. Weights go to `models/lato2`. AutoRemesher's AppImage is checked against the copy we tested and unpacked into `stages/retopo/vendor/autoremesher`, so it needs no FUSE.

NeDO has a Python environment of its own in `stages/clothes/vendor`, with PyTorch (its files linked from uv's cache, shared with the other stages) and PyMeshLab (about 300 MB). `setup-nedo.sh` fetches NeDO's code and its 0.5 MB checkpoint from its repository at a pinned commit and checks the checkpoint.

PartLLM has a Python environment of its own in `stages/parts/vendor` (7 GB). `setup-parts.sh` downloads its weights (9.8 GB) and keeps an 8-bit copy of 4.8 GB in `models/partllm`.

GeoSAM2 runs in the geometry stage's Python environment, so `setup-geometry.sh` has to come before `setup-geosam2.sh`. Its code goes to `stages/parts/vendor` at a pinned commit; its weights (0.3 GB) come from the publisher, not from our mirror, and are checked.

BEN3 runs in the geometry stage's Python environment, so `setup-geometry.sh` has to come before `setup-ben3.sh`. Its code goes to `stages/cutout/vendor` at a pinned commit. The same goes for `setup-birefnet-v2.sh`, but BiRefNet-V2's code comes with its weights.

MoCapAnything V2 runs there too, beside BEN3, so `setup-geometry.sh` and `setup-ben3.sh` have to come before `setup-mocapanything.sh`. Its weights and its two readers (2.6 GB in all) come from their publishers, not from our mirror.

Hi3D runs in the geometry stage's Python environment, so `setup-geometry.sh` has to come before `setup-hi3d.sh`. Its licence does not let its code be part of Anazurie, so the code is fetched from the `Aero-Ex/ComfyUI-Hi3D` repository into `stages/geometry/vendor/comfy_nodes` at a pinned commit. The weights are one INT8 file (4.3 GB) that we made from the official ones, and two image encoders (3 GB).

TRELLIS.2 and Pixal3D run in the same environment, and their networks are part of Anazurie, so `setup-trellis.sh` and `setup-pixal3d.sh` only fetch weights: for TRELLIS.2 the INT8 model (5.3 GB), its shape decoder (1.1 GB) and the DINOv3 ViT-L image encoder (1.2 GB); for Pixal3D 6.8 GB more. While they run, TRELLIS.2 took 3.3 GB of graphics memory and Pixal3D 5.1 GB.

SkinTokens' networks are part of Anazurie too, and `setup-rig.sh` only fetches weights (1.1 GB). It needs `setup-texture.sh` first.

HY-Motion, Kimodo and UniMate share one Python environment in `stages/animate` (6 GB with all three). HY-Motion's network code is Tencent's and is not part of Anazurie; `setup-animate.sh` fetches it with the `Aero-Ex/ComfyUI-HyMotion` repository at a pinned commit.

Neither of these two repositories needs ComfyUI here.

## When something goes wrong

- **"another program is using the graphics card"** — a stage checks for enough free graphics memory before it starts, about 9.5 GB for the larger ones. If there is too little, it waits 20 seconds and looks once more. Close the other program (ComfyUI, a game, a local LLM) and use **Run again from here**. If another program takes the card while a stage is running, that stage runs out of memory, is tried once more, and then fails; the fix is the same.
- **"tried twice"** — a step that crashes is run once more by itself. This one crashed both times, so trying again seldom helps. Its log has the output of both tries.
- **Dents or dark specks on thin parts of a low-poly model** (a sword blade, for example) — 20,000 triangles is too few for that part. Raise **Triangles** under Mesh preparation with **Change settings or add steps**.
- **Loose fragments or a wrong shape** — run Shape again with a new seed, or turn on the rough-shape check and retry until the shape is right.
- **Ragged edges or a seam that came from the cut-out** — look at the cut-out picture. If its edges are rough, choose another **Cut-out model** with **Change settings or add steps**.
- **A joint of the skeleton in the wrong place** — choose **Place bones** under **Correct the rig** below the model and drag it.
- **No usable skeleton, or limbs that stick together when the character moves** — switch on **Redraw it in a neutral pose** with **Change settings or add steps**. It builds the whole model again from the new drawing.
- **A pale fringe on hair, ears or fur** — choose BEN3 as the **Cut-out model** with **Change settings or add steps**.
- **Dark or streaky texture** — run Texture again with a new seed. It takes two to three minutes and keeps the mesh.
- **Thin parts of an older model show the colour of their other side** — that can happen when TRELLIS.2 paints a model again whose shape was made before 2026-12-28, because the same seed now gives a slightly different shape. Run Shape again, or paint with UltraTex.
- **A stage was stopped for using too much memory** — the limit is 20 GB of RAM plus 4 GB of swap per stage. Raise it with `STUDIO_MEM_MAX=24G scripts/studio.sh` if the machine has room.
- **"Anazurie still needs: …"** — a program it is built with is missing or too old. Run `./install.sh` in Anazurie's folder; it gets what is missing.
- **"Anazurie is already running here"** — only one copy runs jobs at a time. Use the page that is already open, or stop the other one (Ctrl-C in its terminal) first.
- **"the full-detail mesh is gone"** — Free space removed it. Use **Run again from here** on Shape to rebuild it.
- **The page says "Open the link printed in the terminal…"** — open the full link the server printed, including `?token=…`. A new key is made each time the server starts.

Each stage's full output is in `jobs/<job>/logs/<stage>.log`.

## How it is put together

A job passes through nineteen stages, one at a time. Each stage is a separate program in its own folder with its own Python environment, so they cannot break each other.

| Stage | Folder | What it does | Typical time |
|---|---|---|---|
| Picture from text (optional) | `stages/concept` | Draws a picture from a description, with Qwen-Image 2.1, MOSS-Image or FLUX.2 klein 4B | 15–25 s; about 70 s with MOSS-Image |
| Neutral pose (optional) | `stages/pose` | Redraws a two-legged character upright with its arms away from its body, with FLUX.2 klein 4B or Qwen-Image 2.1 | 30–40 s |
| Cut-out | `stages/cutout` | Removes the photo's background once, for every later stage, with BEN3, BiRefNet-V2 or BiRefNet | 6–8 s |
| Detail reference (optional) | `stages/enhance` | Photo → normal map or clay render, with Qwen-Image 2.1 or FLUX.2 klein 4B | 25–55 s |
| Four views (optional) | `stages/turnaround` | Front, left, back and right views for the Pixal3D rough shape, with Qwen-Image 2.1 or FLUX.2 klein 4B | about 95 s; about 65 s with klein |
| Shape | `stages/geometry` | TRELLIS.2 (or Pixal3D, or VecShape) rough mesh, then Direct3D-V3 1.1 (or Hi3D) detail | 2–5 min, of which TRELLIS.2 about 85 s |
| Clean-up | `stages/bridge` | Weld, cut away a generated ground plate (closing the soles), reduce to 300k faces, drop loose bits, normalise size | 5–10 s |
| Texture | `stages/texture` | UV unwrap on the GPU, UltraTex or TRELLIS.2 colours, PBR maps | about 3 min with UltraTex, about 2 min with TRELLIS.2 |
| Fine detail | `stages/bake` | Normal map from the full-detail mesh, on the CPU | about 10 s |
| Low-poly mesh (optional) | `stages/retopo` | LATO.2 rebuilds the prepared mesh as a game mesh, part by part when PartLLM is set up (up to 8,000 vertices), otherwise in one go (up to 5,000) | 3–4 min (in one go: about 1 min) |
| Low-poly UVs | `stages/unwrap` | UV islands for the low-poly mesh: our own seams and flattening, packed into one square by foil; skipped when there is no low-poly mesh | 10–30 s |
| Low-poly textures | `stages/lowbake` | Colour, normal, and occlusion-roughness-metallic maps for the low-poly mesh, taken from the textured model; skipped when there is no low-poly mesh | about 1 min |
| Skeleton | `stages/rig` | A skeleton and skin weights for the game model, from SkinTokens; the best of several tries. Bodies without limbs get a line of bones. Off unless asked for | 25–50 s |
| Loose cloth (optional) | `stages/clothes` | Chains of spring bones from the hips in loose cloth below them (skirts, dresses, robes, coat tails, loincloths), the cloth bound to them and cut from the ankles | about 3 s |
| Hair (optional) | `stages/hair` | Hair cards on chains of spring bones under the head, from HairDeck, for the hair face parsing finds on the model; the model's own hair is drawn in under the cards and bound to the same bones | about 35 s |
| Clips | `stages/animate` | Motion clips from text (HY-Motion 1.0 or Kimodo for people, UniMate for creatures), from a video (MoCapAnything V2), from ready clips or from files of your own, fitted to the rig, looped and with feet held on the ground; loose parts such as tails and ears swing after the body. Off unless asked for | two clips: about 1 min with HY-Motion; three clips: 30 s with Kimodo, about 60 s with UniMate |
| Face (optional) | `stages/face` | 53 face shapes under ARKit's names for a rigged character: MediaPipe finds the face, the ICT-FaceKit template's expressions are moved onto it, the lips are cut apart with a mouth inside, and blinks go into the clips | about 10 s |
| Separate parts (optional) | `stages/parts` | PartLLM finds the parts, or GeoSAM2 those you click on; our own code cuts the model along their borders and closes the cuts | 1–2 min (only clicked parts: about 10 s) |
| Files (optional) | `stages/export` | OBJ, FBX and GLB with skeleton and clips, packages for Godot, Unity and Unreal, STL, 3MF, STL of each part; levels of detail and collision shapes | 3 s; about 15 s with print files; about 40 s with levels of detail of a full-detail model |

Other folders:

- `app/server` — the Rust program (`studio`): job queue, stage runner, local web server.
- `app/ui` — the browser page (Svelte, TypeScript, Three.js).
- `stages/native` — the networks of the drawing, painting, shape and skeleton models, and the mesh tools (closing, unwrapping, rendering, baking), in plain PyTorch. The files beside it (`stages/*.py`) are the way through each model, shared by the stages.
- `install.sh` — fetches, builds and starts Anazurie; `.programs/` holds the programs it got.
- `scripts/` — setup scripts, the launcher, and `capped.sh`, which runs every stage under a memory limit so a runaway stage is stopped without taking the desktop down.
- `stages/models.toml` — every model, with its licence, size and source.
- `models/` — downloaded weights (about 65 GB or 101 GB for the two ready-made choices), your choice of models and the licences you accepted. `jobs/` — one folder per job. Neither is tracked by git.
- `docs/img/anazurie-logo.svg` and `docs/img/anazurie-mark.svg` — the logo, with and without the name; `scripts/make-logo.py` draws both.
- `docs/build-plan.md` — the build log: decisions, measurements and open items.
- `docs/model-catalogue.md` — the models and tools considered for each step, with licences.
- `CHANGELOG.md` — what changed, newest first.

Meshes passed between stages are GLB, Y up, front facing +Z.

### Presets

Presets live in `stages/presets.toml`. Each lists only the settings it changes. The server checks every value against the stage manifests when it starts, so a preset cannot drift out of step with a stage unnoticed.

### Adding or changing a stage

A stage is a folder under `stages/` with a `stage.toml` and a program that accepts `--job <job folder>`. The manifest lists its command, inputs, outputs and settings; the page builds its settings forms from it, so a new setting needs no UI work. The program reads `<job>/<stage>/params.json`, writes into `<job>/<stage>/`, prints one JSON progress line per update, and writes `result.json` when it succeeds. `stages/stagelib.py` has the helpers; the existing stages are the examples to copy.

### Tests

Every push runs these on GitHub; none of them needs a graphics card or the models:

```bash
(cd app/server && cargo test)
(cd app/ui && pnpm check)
uv run --no-project --python 3.12 --with-requirements stages/tests/requirements.txt pytest stages/tests
```

The tests of the models' networks need PyTorch and are left out without it. To run them too, once the drawing environment is set up:

```bash
uv run --no-project --python stages/texture/.venv/bin/python --with-requirements stages/tests/requirements.txt pytest stages/tests
```

To see whether a change made the characters better or worse, `scripts/benchmark.py` runs the 16 characters of `benchmark/characters.toml` with the models on your machine, at 12 to 15 minutes each, and compares their figures with an earlier run. It also puts their pictures on one sheet, because much of what matters cannot be measured. `--help` shows how to run only some characters, or only the later stages.

## Licences

**Anazurie** is free software under the [GNU General Public License, version 3](../LICENSE). You may use, change, share and sell it; if you pass on a copy, changed or not, you pass on its source under the same licence. The models you make with it are yours as far as Anazurie is concerned. [THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md) lists the work of others it includes or downloads.

**The models are not part of Anazurie.** You choose them in the page and download them from our mirror or from their publishers, so it is up to you to keep to their terms. Only the non-commercial ones ask you to accept their licence. **For commercial work, choose the Commercial set.** Every model in it allows commercial use as we read its licence; **Best quality** includes models that do not, above all the one that paints the texture.

Each finished job says on its card when a model it used is for non-commercial use only or has conditions. Every export comes with a `LICENCES.txt` that lists the models behind that result and their licences; it is also inside each zip, and a GLB carries the same in its `asset` block.

| Model | Used for | Licence | Worth knowing |
|---|---|---|---|
| [FLUX.2 klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), with the [UltraTex](https://huggingface.co/Comfy-Org/UltraTex) add-ons | Texture (Best quality) | FLUX Non-Commercial License | Treat what it makes as not for sale unless you have a licence from Black Forest Labs: one paragraph of the licence allows commercial use of results, another forbids it, and the publisher's site asks for a [paid licence](https://bfl.ai/licensing) for work you are paid for. Results may not be used to train a competing model. It also asks for content filtering, or a review of results before they are shared. |
| [DINOv3](https://github.com/facebookresearch/dinov3) | Cut-out (inside BEN3 and BiRefNet-V2) and Geometry (TRELLIS.2, Pixal3D and Direct3D-V3 read the picture with it) | DINOv3 License | Meta's own terms. Commercial use is allowed; some uses, such as military ones, are not. |
| [TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) | Rough shape (default); texture (Commercial set) | MIT | |
| [Direct3D-V3 1.1](https://huggingface.co/wushuang98/Direct3D-V3-1.1) | Detail (default) | MIT | |
| [BEN3](https://huggingface.co/PramaLLC/BEN3) | Cut-out | MIT, says its README; contains DINOv3, under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) | Meta's licence forbids some uses, such as military ones. |
| [BiRefNet-V2](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K) | Cut-out (optional) | MIT; contains DINOv3, under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) | Meta's licence forbids some uses, such as military ones. |
| [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | Cut-out; Turnaround, Direct3D-V3 and Texture use it too | MIT | |
| [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Optional: From a description, Enhance, Turnaround (Best quality) | Qwen Research License | Research or evaluation only; commercial use needs a licence from Qwen. |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Optional: Turnaround, Enhance, From a description (Commercial set) | Apache-2.0 | |
| [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | Optional: From a description (Commercial set) | Apache-2.0 | |
| [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) | Optional rough shape | MIT | Needs Turnaround, so a drawing model as well. |
| [VecShape](https://github.com/DreamTechAI/VecShape) | Optional rough shape | MIT, with parts under Tencent's FlashVDM licence | The Tencent parts are not licensed for the EU, the UK or South Korea. Neither its code nor its weights are installed unless you choose it. |
| [Hi3D 1.0](https://huggingface.co/hi3d-official/Hi3Dv1.0) | Optional detail | Hi3D Open License 1.0 | A commercial product must show "Powered by Hi3D 1.0"; above 200,000 monthly users or USD 1,000,000 monthly revenue it needs a separate licence. |
| [LATO.2](https://github.com/LoHhhha/LATO.2) and [DINOv2](https://github.com/facebookresearch/dinov2) | Optional low-poly mesh | MIT; Apache-2.0 | |
| [AutoRemesher](https://github.com/huxingyi/autoremesher) | Optional low-poly mesh in quads | MIT; the Qt libraries it carries LGPL-3.0 | |
| [Hullyeah](https://github.com/wrong-nebula/hullyeah) | Optional collision shapes in the export | MIT or Apache-2.0 | |
| [SkinTokens](https://huggingface.co/VAST-AI/SkinTokens) | Optional rig | MIT | |
| [Mesh2Motion clips](https://github.com/Mesh2Motion/mesh2motion-app) | Optional ready-made animation | CC0 1.0 (the app's code, MIT, is not used) | |
| [Kimodo](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) | Optional animation | NVIDIA Open Model License; its text reader ([Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) with [an adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter)) Apache-2.0 | |
| [MoCapAnything V2](https://huggingface.co/kehong/MoCapAnythingV2-weights) | Optional motion from a video | MIT; its picture reader ([DINOv2](https://huggingface.co/facebook/dinov2-large)) and text reader ([T5 base](https://huggingface.co/google-t5/t5-base)) Apache-2.0 | It learnt from the Truebones animations among others; its authors have not said what those terms mean for it. |
| [UniMate](https://huggingface.co/Linzhan/UniMate) | Optional animation of creatures | CC BY-NC 4.0; its text reader ([FLAN-T5 base](https://huggingface.co/google/flan-t5-base)) Apache-2.0 | Not for commercial use. |
| [HY-Motion 1.0](https://huggingface.co/tencent/HY-Motion-1.0) | Optional animation | Tencent HY-Motion Community License | Neither the model nor the clips it makes may be used in the EU, the UK or South Korea. |
| [ICT-FaceKit Light](https://github.com/ICT-VGL/ICT-FaceKit) | Optional face shapes: the template whose 53 expressions are copied | MIT | Only the Light model; ICT's Full model has a licence of its own. |
| [MediaPipe Face Landmarker](https://github.com/yakhyo/mediapipe-face-mesh-onnx), in ONNX | Optional face shapes: finds the face | Apache-2.0 | Google's models, converted to ONNX by Yakhyokhuja Valikhujaev. |
| [Face parsing, SegFormer-B2](https://github.com/yakhyo/face-parsing) | Optional face shapes: the whole eye and the lip line | MIT | Trained on CelebAMask-HQ, whose pictures may be used for non-commercial research only; whether that reaches a model trained on them has not been settled. The step works without it. |
| [HairDeck](https://github.com/hyz317/HairDeck) and [Dora-VAE 1.1](https://huggingface.co/Seed3D/Dora-VAE-1.1) | Optional hair cards: the cards and their chains of bones, from the hair's surface | Apache-2.0; Apache-2.0 | Finding the hair uses face parsing, whose training pictures carry non-commercial terms (above). |
| [NeDO](https://github.com/zhojyu/nedo) | Optional cloth motion: the learned solver and its checkpoint | Apache-2.0 (code and checkpoint, in one repository); the garment is remeshed with [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab), GPL-3.0 | The checkpoint has no terms of its own; a third-party copy calls it research-only, which its authors have not said. Trained on HOOD, ContourCraft and VTO-Dataset garments with SMPL bodies. |
| [GeoSAM2](https://huggingface.co/VAST-AI/GeoSAM2) | Optional parts, picked by clicking | Apache-2.0 | Built on Meta's SAM 2, also Apache-2.0. |
| [PartLLM](https://huggingface.co/Czvvd/PartLLM) | Optional parts | [Apache-2.0](https://github.com/czvvd/PartLLM); the [Utonia](https://huggingface.co/Pointcept/Utonia) encoder inside it CC BY-NC 4.0 | Not for commercial use, because of Utonia. |

Read on 2026-12-19. This is a summary, not legal advice; the licences themselves are what counts, and they can change.
