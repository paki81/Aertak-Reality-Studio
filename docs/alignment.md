# GPU alignment

Photos to aligned cameras entirely on the GPU, in Slang over Vulkan or Direct3D 12: any recent
NVIDIA, AMD or Intel GPU, no CUDA. Code: `src/engine/sfm` and `shaders/sfm`; the survey around it
is `src/engine/survey`.

| Part | Where |
|---|---|
| SIFT features | `shaders/sfm/sift.slang`, `src/engine/sfm/features.py` |
| matching and geometric verification | `shaders/sfm/match.slang`, `src/engine/sfm/matching.py` |
| match database (COLMAP format) | `src/engine/sfm/database.py`, `correspondences.py` |
| start from GPS and gimbal angles | `src/engine/survey/aligner.py` |
| start from the matches alone | `src/engine/sfm/mapper.py` |
| focal length where photos do not record it | `src/engine/sfm/focal.py` |
| cameras, residuals, Jacobians | `shaders/sfm/camera.slang`, `src/engine/sfm/state.py` |
| triangulation and tracks | `shaders/sfm/triangulate.slang`, `tracks.slang`, `src/engine/sfm/tracks.py` |
| 360° panoramas | `src/engine/sfm/cube.py`, `cutting.py`, `rays.py`, `shaders/sfm/panorama.slang`, `pose.slang` |
| bundle adjustment | `shaders/sfm/bundle.slang`, `src/engine/sfm/bundle.py` |
| sky mask (optional) | `src/engine/data/sky.py` |
| refinement rounds, large surveys | `src/engine/sfm/refine.py`, `survey.py`, `align.py` |
| undistortion | `src/engine/sfm/undistort.py` |

`src/engine/sfm/reference.py` is a float64 numpy version of the camera models, used by the tests.

## Features and matches

- SIFT: image doubled, 3 levels per octave, σ 1.6, up to two orientations, 128-byte L1-root
  descriptors; whole levels from the coarsest until 6,000 features, at most 9,000. The pyramid,
  detection and descriptors stay on the GPU; descriptors stay there for matching.
- Matching: brute force on 8-bit dot products, ratio 0.8, cross-check. Each pair is verified by
  RANSAC on the fundamental matrix and a homography (adaptive trials, 4 px), seeded by the pair,
  so results repeat exactly whatever the batching.
- Pairs come from the photos' GPS look points (and video neighbours), not from all pairs.
- Without GPS: pairs along the sequence and of photos that look alike; groups of photos the matches
  still leave apart are then matched against each other.
- When only some have GPS: those pair as ever, and the photos without it pair as above with all of
  them.
- Any number of photos: at most 2 GiB of descriptors stay on the GPU; the rest is reloaded from
  the database when a pair needs it. The database grows: photos and pairs already done are kept.

## Start

With GPS and gimbal angles (DJI XMP), each photo starts where it says it was and looked. Without
them, or if that start fails, `mapper.py` finds one from the matches: relative poses per pair,
rotations averaged over the pair graph (spanning tree, then reweighted least squares), centres from
GPS, or without GPS from the tracks (LiGT). The rounds only use pixel and angle thresholds, so a
rough start converges.

When only some photos have GPS, `place_among` places all from the tracks, then moves the result as one
onto the GPS there is. Photos that also know their gimbal angles still start from those, and only the
others take their start from the matches. At the end the model is fitted to the GPS of those that have it.

Relative poses need the focal length. Where EXIF lacks it (video frames), it is the length at which
most pairs' fundamental matrices make valid essential matrices; when they do not single one out
(flat ground seen straight down), 1.2 image widths. Parts placed apart are joined only when at least
a fifth of the pairs between them agree.

## 360° panoramas

A stitched 360° photo (equirectangular, twice as wide as high) is one photo with one pose, also when the
survey mixes panoramas with ordinary photos.

- A photo is a panorama when its file says so (GPano). Without that: when it is exactly twice as wide as
  high, records no focal length, and its left and right edges continue each other. Panoramas that do not
  cover the whole sphere are left out, with a line in the log.
- Features are found on the six faces of a cube, each with a margin of a sixteenth so that none is lost at
  an edge; each face is an ideal 90° pinhole camera. A feature belongs to the face its direction falls on.
  Up to 2,000 features a face, at most 3,000.
- Matches are verified on directions instead of pixels, all around at once. Without poses in the files, the
  first pose of each pair also comes from directions, for all pairs at once on the GPU.
- In the adjustment a face is a fixed turn of its panorama: six faces share one pose, and there is no lens
  to refine. A point may be seen on two faces of one panorama.
- Training gets the faces as six photos at one place, cut from the original. A panorama is held out of
  training whole, and counts as two photos when a survey is split into tiles.
- The faces are cut on the GPU, on Windows always over Direct3D 12 (reading back over Vulkan is many times
  slower there). Where the GPU cannot do a step, all processor cores do it, in processes.

RTX 4090, alignment from the matches alone, all panoramas placed:

| | Panoramas | Time | Camera position, median (worst) |
|---|---|---|---|
| TinyHouseDay, 2048 × 1024, Vulkan | 50 | 14 s | 0.27 (0.80) cm |
| TinyHouseDay, Direct3D 12 | 50 | 15 s | 0.05 (0.42) cm |
| House, 2048 × 1024, Vulkan | 50 | 13 s | 0.18 (0.39) cm |
| House, Direct3D 12 | 50 | 9 s | 0.27 (0.73) cm |
| Sewerage, 2048 × 1024, Vulkan | 50 | 16 s | 0.78 (1.67) cm |
| Sewerage, Direct3D 12 | 50 | 11 s | 0.81 (1.66) cm |
| AmericanDiner, 2048 × 1024, Vulkan | 50 | 15 s | 1.21 (2.08) cm |
| AmericanDiner, Direct3D 12 | 50 | 10 s | 1.19 (2.88) cm |
| Big Sur, 7680 × 3840, Vulkan | 100 | 49 s | 0.17 (0.33) |
| Big Sur, Direct3D 12 | 100 | 46 s | 0.13 (0.28) |

TartanAir scenes have exact positions. Big Sur (real photos, CC BY 4.0, by Jamesbass) is compared with its
COLMAP alignment, in hundredths of a unit; the cameras span 5.4 units.

## Refinement

Rounds of triangulation, track completion and merging, filtering and bundle adjustment, on a share
of the tracks chosen to fit the GPU's free memory, then every point triangulated at the end.

- Per-observation work in float32, with points and centres stored as float pairs about the cameras'
  mean, so precision holds at any distance; the camera system in float64 where the GPU has it.
- Levenberg–Marquardt on the Schur complement. Up to `direct_max` camera parameters (from free
  memory, about 13k on 24 GB) it is solved exactly (dense Cholesky). Above, by conjugate gradients
  on the implicit Schur complement with a block-Jacobi preconditioner: memory grows with the
  observations, not with the square of the photos.
- The whole survey's last stage stops at a relative change of 1e-6 (the rough stage 1e-3), and runs
  up to three more rounds while any camera still moves by more than a thousandth of the survey's
  size. A clip that few matches tie to the rest can be far off while the mean error hardly shows it.
- Surveys past `chunk_photos` photos are adjusted whole on few tracks, then in overlapping chunks
  on many, each laid back onto the whole by the photos they share.

The **Large-survey solver precision** setting (alignment step, advanced) sets how far the
conjugate gradients solve each step: Fast (relative residual 0.1, at most 200 iterations) is the
default; Balanced and Precise solve further and take longer. Surveys small enough for the exact
solve are not affected.

## Undistortion

The same pinhole camera as COLMAP's undistorter (largest view with no blank pixels), with a remap
table per camera, run in threads; JPEG quality 98.

## Results

RTX 4090, through the Aertak service, photos from DJI drones.

Charlie (88 photos), Balanced preset:

| | Vulkan | Direct3D 12 |
|---|---|---|
| alignment | 8.6 s | 8.3 s |
| of which features, matching | 2.3 s, 1.7 s | 1.8 s, 1.4 s |
| photos aligned | 88 / 88 | 88 / 88 |
| reprojection error | 0.70 px | 0.70 px |
| whole preset (align, train, orthophoto, DSM) | 50.8 s | 47.9 s |

Campogalliano (928 photos, five areas), alignment only, Direct3D 12: 67 s in all (features 15 s,
matching 12 s, adjustment 26 s, undistortion 4 s), 928 / 928 photos, 0.55 px adjusted, 414,827
points, 4.5 GB peak GPU memory for the whole card. Against a Metashape alignment of the same
photos, after a similarity fit per area, camera centres agree to 0.11–0.17 m (median).

| solver | adjustment | photos in the GPS fit | worst photo vs exact |
|---|---|---|---|
| exact (dense) | 19 s | 928 | |
| conjugate gradients, Fast | 35 s | 926 | 6.6 m |
| conjugate gradients, Precise | 53 s | 928 | 0.33 m |

The exact solve is chosen whenever it fits in memory, so on this GPU the 928 photos took it; the
rows below it force the iterative solve, which larger surveys or smaller GPUs need.
