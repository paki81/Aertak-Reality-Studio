# Baseline dataset

Charlie is a small drone survey with a known result. Align and train it on your computer, compare, and you
know whether a change, a graphics card or a platform gives the results it should.

**[Download charlie-88-v1.zip](https://studio.aertak.com/datasets/charlie-88-v1.zip)** (599 MB)

`SHA-256 e8323a60eb1dd8f30cfc4618ce0f02bb7a35968aa944dd4d92a9e9a5a98b4997`

88 photos of Campogalliano, Italy, from about 100 m: DJI Matrice 4T, wide camera, 4032 x 3024, RTK positions
and gimbal angles, mostly straight down.

| In the zip | What |
|---|---|
| `photos/` | the photos as the drone wrote them |
| `reference/metashape/` | the alignment by Agisoft Metashape, COLMAP format, with its report: the independent reference |
| `reference/aertak-vulkan/`, `reference/aertak-d3d12/` | Aertak's alignments, COLMAP format, with `result.json` |
| `training/scene/` | a ready scene, undistorted photos and cameras: training is then compared on its own |
| `training/reference/` | the training reports, with the score of each held-out photo |
| `baseline.json` | every reference number, with the versions, settings and graphics card |
| `SHA256SUMS` | a checksum for each file |

## Use it

Unzip it outside the repository. Use a new output folder each time, so that nothing is reused.

```powershell
$py = ".\runtime\python\python.exe"
& $py scripts\baseline.py align D:\charlie-88-v1\photos D:\out\align --api vulkan
& $py scripts\baseline.py compare D:\charlie-88-v1\reference\aertak-vulkan D:\out\align
& $py scripts\baseline.py compare D:\charlie-88-v1\reference\metashape D:\out\align
& $py scripts\baseline.py train D:\charlie-88-v1\training\scene D:\out\train --api vulkan
```

`--api` is `vulkan`, `d3d12` or `metal`. `compare` takes any two COLMAP models, text or binary: it pairs the
photos by name, fits one frame onto the other (shift, rotation and scale), and reports what is left.

## What to expect

RTX 4090, Aertak 0.2.17 with SlangPy 0.43.1. Positions are in metres.

| Alignment | Photos | Reprojection error | Position, median / max | Rotation, median / max |
|---|---|---|---|---|
| Vulkan, run twice | 88 / 88 | 0.70 px | 0 / 0 | 0 / 0 |
| Direct3D 12 against Vulkan | 88 / 88 | 0.70 px | 0.026 / 0.089 | 0.018° / 0.062° |
| Vulkan against Metashape | 88 / 88 | | 0.073 / 0.182 | 0.22° / 0.35° |
| Direct3D 12 against Metashape | 88 / 88 | | 0.068 / 0.188 | 0.23° / 0.34° |

Metashape Professional 2.3.2, accuracy Highest: 88 of 88 photos, 140,251 tie points, 1.49 px on its own
measure, which cannot be compared with Aertak's. Its photos differ from the drone's RTK positions by 10, 7
and 10 cm (east, north, up); Aertak's by 10, 7 and 11.

Nearly all of the rotation against Metashape is one turn that every photo shares (0.22°): the two programs
put the lens's centre in slightly different places. `compare` shows it apart; without it 0.07° are left.

| Training, 11 held-out photos | PSNR | SSIM | Splats |
|---|---|---|---|
| Vulkan, three runs | 23.81, 23.84, 23.82 dB | 0.719 | 2.54 million |
| Direct3D 12 | 23.83 dB | 0.719 | 2.54 million |

Look into it when

- a photo is missing, or the reprojection error is above 0.75 px;
- a change that should not alter the results moves any camera, on the same graphics card and API;
- another graphics card, API or platform is more than 0.05 m or 0.04° (median) from Aertak's reference;
- the positions are more than 0.10 m (median) from Metashape's;
- training is more than 0.2 dB or 0.005 SSIM below the reference.

These limits come from one graphics card. If yours is outside them and everything looks right, report the
numbers: that is how the limits get better. Aertak's own reference shows what changed; Metashape's shows
which result is closer to an independent one, and is not the ground truth either.

## Report

The graphics card, API, platform and commit, what `compare` printed against both references, the reprojection
error, and the line of the training that starts with `[run-report]`.

## Rules

- Never change a published zip. A new reference is a new file, `charlie-88-v2.zip`, with its numbers here.
- Do not move the reference to make a change pass.
- The photos are © Miro Rava, free to use for testing and comparing Aertak Reality Studio. Ask before any
  other use.
