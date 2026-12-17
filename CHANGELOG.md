# Changelog

Each release's section here is the top of its release page on GitHub.

## Unreleased

**Fixed**
- On Mac and Linux, **Delete** moves projects, alignments and models to the trash. Before, they were deleted for good. Where a drive has no trash that can be used, nothing is deleted and a message says so.

**Better**
- On Macs, newly trained models come out sharper: the trainer now adds up the tiny per-photo corrections in floating point, using a feature of Apple graphics chips, instead of rounding each one to a coarse grid. A bit over a third of a decibel of image quality on the test scene.

## 0.3.0

**New**
- Photos from 360° cameras: add stitched panoramas (equirectangular, twice as wide as high) like any other photos, alone or mixed with them. They are recognized by themselves and aligned as one photo each, and the model trains on all they see. The alignment step's advanced settings can hide the person or pole below the camera.
- A sky behind the model in the 3D view: choose one of five 360° skies or your own panorama, and turn it. Click the statistics at the top left of the view, or use the **View** menu. It is only shown in the view: training, exports and saved frames do not contain it.

**Fixed**
- When only some of the photos have GPS, the others are no longer left out. They are placed by what they share with the rest, and the result is georeferenced as before.
- Black and very dark surfaces become solid in newly trained models, not see-through holes.
- Newly trained models no longer have a haze of a few hundred giant splats over them.
- **Hide floaters** keeps the ground under trees, roofs and cables, and is off until you turn it on.

**Better**
- On Macs with Retina displays the 3D view and the Studio interface now render at full resolution, with a dock icon and the application name in the menu bar.

## 0.2.18

**Fixed**
- Training no longer needs almost twice its memory for a moment while it starts. Graphics cards with 8 GB could stop there with an error.
- A region drawn tightly around one subject no longer fills the air around it with floating copies of the room behind. Training now also models what the photos show around the region, and leaves it out of the result. Refining does the same and adds far fewer such copies than before, but still some. The new detail goes into the region only, so training takes about as long as before.
- The training log no longer shows false warnings about uninitialized variables.

**Better**
- Further work towards a Mac version, by paki81: a photo matching shader now fits the limits of Apple graphics.

## 0.2.17

**New**
- A short tour the first time Studio opens. Replay it with **Help > Start guided tour**.
- The guide is online, with every menu, panel and setting: **Help > Open Studio documentation**.

**Fixed**
- Studio dims the page behind a dialog again; 0.2.16 did not.
- Resizing Studio's window on Vulkan no longer reports a failed frame.

## 0.2.16

**Better**
- The graphics library behind every step, SlangPy, is updated to 0.43.1. Results and speed stay about the same. This update downloads the full installer, once.
- First work towards a Mac version, by paki81: training and Studio run on Apple Silicon from the source code. There is no Mac installer yet, and photos cannot be aligned there.

## 0.2.15

**Fixed**
- Photos without GPS: the orthophoto and the surface model are made too; until now both steps were skipped. They are level, but not georeferenced: no coordinate system is written, and their units are the model's own, not metres.

## 0.2.14

**Better**
- Balanced trains about 5% faster on graphics cards with plenty of free memory: the photos stay in it. Other cards work as before.

## 0.2.13

**Fixed**
- Large pictures and 4K videos of big models: the farthest parts could be missing, without a warning. The live view was not affected.
- Photos without GPS that do not record their focal length: it is found from the matches in more surveys. A wrong guess could leave out a whole flight.

**Better**
- Quality and Quality+ show more fine detail: splats divide into finer ones sooner, and a tile may hold more of them, up to what the graphics card holds. Training takes longer and the models are about twice as large; Balanced and Ultrafast are unchanged.

## 0.2.12

**New**
- Photo locations: the 3D view shows where each photo was taken, as a small cone. Click one to look from there and compare the photo with the model, with the divider. The camera button in the toolbar hides them.
- Click the statistics in the top left of the 3D view for a slider of how many splats are drawn, from 100 thousand to 10 million: fewer is faster.

**Fixed**
- Graphics cards with 8 GB or less: projects of more than 250 photos stopped with a "VRAM budget" error, or trained every tile after the first with far fewer splats. Each tile's video memory is now given back before the next one starts.
- Fast presets: when the photos do not fit in video memory beside the splats, they are streamed from the computer's memory, with the same result.
- After training fails or is stopped, the 3D view goes back to the last finished model or alignment by itself.

**Better**
- Large projects: photos are given to training tiles by the ground they show and the air they look through, not only by where they point, and each tile starts from the surroundings its photos show. Angled photos gain most; straight-down surveys train as before.
- Graphics cards with 8 GB or less: tiles get smaller with the memory there is, from 250 down to 50 photos, so each has room for its detail.
- Memory errors say in plain words what happened and what to do.
- When a training starts on a graphics card with less than 7.5 GB to use (most 8 GB ones), Studio suggests turning off "Show the model while it trains", which takes memory the training needs. The choice is remembered.
- A report sent with logs now has the log of the step that failed, how the last runs went, and the graphics card's memory and driver.

## 0.2.11

**New**
- Feedback takes pictures: paste a screenshot with Ctrl+V or choose a file, up to four, in Studio and on the web pages. They are converted to WebP, without a photo's GPS position, and shown on the GitHub issue.
- The GitHub issue now holds everything you include: the pictures, the logs and the computer's description, so others can see the problem and help. Only your email stays private. Your account's name, share links and keys are taken out of the logs first.
- Each computer has a short code, such as PC-1A2B3C4D. It is in every log and on every report from that computer, to keep them together, and tells nothing else about you.

## 0.2.10

**Fixed**
- Smaller downloads: 0.2.9 carried the website's films by mistake, 57 MB the program never used. Nothing else changed.

## 0.2.9

**Fixed**
- Photo over model: on some projects without GPS the model was shown shifted from its cameras, so a photo laid over it did not line up. Only the display was wrong: there is no need to align or train again.
- Photo over model: the photo is now placed by the lens's true centre. It was a few pixels off on every project.

## 0.2.8

**Changed**
- Camera path: a keyframe dragged in the 3D view now moves across the view, never nearer or further. Turn the view and drag again to place it in the other direction. The handles, the yellow ring and the point looked at move the same way; Shift still moves straight up and down.

**Fixed**
- Alignment: a clip that only a few photos tie to the rest could end up in the wrong place, as one block, and show its subject twice in the model, while the log reported a good error. The adjustment stopped before such a clip had reached its place. It now goes on until no camera moves any more. On the 372-photo test every camera is now where Metashape puts it, for a few seconds more. Align again the projects without GPS where something shows twice, then train again.
- Camera path: seen from right behind a camera, a click on it could turn it instead of moving it.

## 0.2.7

**Fixed**
- Photos that do not record their focal length (video frames, edited photos): it is now found from the matches instead of guessed. With a wrong guess most links between photos were wrong, so a whole clip could be placed crooked and the model showed everything twice. On a 372-photo test from seven clips, all photos now align (340 before, 118 of them in the wrong place), in half the time. Align such projects again to get the better result.
- Clips left without any match to the rest are now matched against all the others, so they join up more often.
- A part that only a few links tie to the rest is left out instead of being placed wrongly.

## 0.2.6

**New**
- Camera path: fly the camera through a model along a smooth curve. Press K at each view to add a keyframe, then edit the path in 3D: drag keyframes, bend the curve with its handles, turn the camera. Time it on a timeline, play it, and record it as a video.
- Orbit: click a point of the model and the camera circles it. The orbit is a path like any other and can be edited.
- Sky masking, on by default in alignment, training and refinement (**Mask out the sky**): the sky is found in each photo and left out, so clouds neither mislead the alignment nor become floating splats, and the skyline comes out cleaner. It runs on any DirectX 12 GPU, else on the CPU; thermal and other grey photos are used whole. The first use downloads a 50 MB network, whose licence chain includes a non-commercial one (see NOTICE.md): turn the mask off where that matters.
- Updates: Aertak looks for a newer version each time it opens (it was once a day) and shows what is new in it, and in any version you skipped, with a button to update now. This one update is a full download (over 200 MB), because a package was added; most are about 5 MB. "Later" asks again the next day; **File > Preferences** turns the check off.

**Fixed**
- Photos without GPS: whether a weakly linked clip was placed could hang on chance, and a whole clip could be left out. Several starts are now tried when the first does not place every photo.

## 0.2.5

**Fixed**
- 3D models trained on Intel graphics came out blurred and broken. Training assumed the GPU works on 32 values at a time; Intel graphics often work on 16, so most of what the model learned from the photos was wrong. Models now train correctly there, on DirectX 12 and Vulkan: on a test scene, the detail kept from the photos went from 9% to 86%. Train such models again to get the better result; the alignment can be kept. NVIDIA and AMD cards were not affected.
- Sorting on Intel graphics with Vulkan gave wrong results, which also affected the 3D view.

**Changed**
- Feedback includes only the latest session's logs.

## 0.2.4

**New**
- A Feedback button at the top of Studio and of the web pages. Write a title and what happened; tick whether to include the recent logs (with the crash report, if any) and this computer's description. The title and description become an issue on GitHub; the email, logs and computer description reach only the developer.
- Photos without GPS: photos that look alike are matched too, wherever they are in the folder, so separate flights and clips of the same place join up.
- Sequential matching by clip, an advanced alignment setting (off by default): for video frames, matches frames within each clip, as told by the file names.

**Fixed**
- Photos without GPS align far more often. Where the old way stopped with "the photos do not fit together", the cameras are now placed step by step from a consistent core, and parts that could only be placed on their own are joined to the rest. On a 372-photo test from three drone clips, 344 photos align, where none did before.

## 0.2.3

**New**
- Aertak looks for a newer version once a day and offers to install it, from the start window or Studio. It is on by default; turn it off in Preferences.

**Faster**
- Photo matching during alignment picks the fastest way on each computer: at the start of an alignment it times the GPU with its built-in byte dot products, the GPU with them done by hand, and the CPU, and keeps the fastest. The matches are the same either way. On Intel integrated graphics with DirectX 12, matching is about 10 times faster.

## 0.2.2

**New**
- Photos without GPS are processed. They are aligned from the matches alone into a level model in local units, with no coordinate system. The 3D model is made as usual; the orthophoto and surface model need GPS: those steps are skipped with a note.
- Studio shows the Aertak logo on its taskbar button and title bar, and has its own taskbar group.

**Fixed**
- Studio no longer redraws 30 times a second when nothing happens: after 2 s with no input it draws 5 frames a second and wakes at once on the mouse or keyboard.

## 0.2.1

**New**
- On first start (and after a driver or GPU change) the program tests Vulkan and DirectX 12 on this computer in a few seconds and uses one that works. Nothing has to crash first. The choice stays in Settings (Automatic, Vulkan, DirectX 12).

## 0.2.0

**New**
- Installs for all users in Program Files, so the installer asks for admin rights. An older per-user install is removed.
- When the program stops unexpectedly, a window says why, shows the error code and the end of the log, and can copy the details or open the logs folder. After a graphics crash it retries once with the other graphics API.
- Works on integrated graphics, including DirectX 12 only. With more than one GPU the most powerful is used by default, and Settings can pick another.
- A spinner shows while a model, map or photo loads, and the interface stays responsive.
- PNG, TIFF, WebP and BMP photos, besides JPEG.

**Fixed**
- Logs are in a `logs` folder (in `%USERPROFILE%\.aertak` for installed copies) and are named `aertak_<date>.log`.
