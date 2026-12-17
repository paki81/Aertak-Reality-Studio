<div align="center">

<a href="https://studio.aertak.com">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" alt="Aertak Reality Studio logo" width="88">
  </picture>
</a>

<h1>Aertak Reality Studio</h1>

<h3>Ultra-Fast Processing, Digital twins from any camera.</h3>

<p>
  Photos or video frames become 3D Gaussian splat models, orthophotos and surface models.<br>
  With GPS or without, on any recent NVIDIA, AMD or Intel graphics card. In minutes, not hours.
</p>

<p>
  <a href="https://github.com/MiroRavaProj/Aertak-Reality-Studio/releases/latest"><img src="https://img.shields.io/github/v/release/MiroRavaProj/Aertak-Reality-Studio?label=release&color=2f81f7" alt="Latest release"></a>
  <a href="https://github.com/MiroRavaProj/Aertak-Reality-Studio/releases"><img src="https://img.shields.io/github/downloads/MiroRavaProj/Aertak-Reality-Studio/total?color=2da44e" alt="Downloads"></a>
  <a href="#requirements"><img src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078d4" alt="Windows 10 and 11"></a>
  <a href="#requirements"><img src="https://img.shields.io/badge/GPU-Vulkan%20%7C%20Direct3D%2012-8957e5" alt="Vulkan or Direct3D 12"></a>
  <a href="#licence"><img src="https://img.shields.io/github/license/MiroRavaProj/Aertak-Reality-Studio?color=6e7781" alt="Licence"></a>
  <a href="https://github.com/MiroRavaProj/Aertak-Reality-Studio/stargazers"><img src="https://img.shields.io/github/stars/MiroRavaProj/Aertak-Reality-Studio?style=flat&color=d4a72c" alt="Stars"></a>
</p>

<p>
  <a href="https://github.com/MiroRavaProj/Aertak-Reality-Studio/releases/latest"><b>Download for Windows</b></a> ·
  <a href="https://studio.aertak.com">Website</a> ·
  <a href="https://documentation.studio.aertak.com/">Studio guide</a> ·
  <a href="CHANGELOG.md">What's new</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

<a href="https://studio.aertak.com"><img src="docs/images/film-hero.webp" alt="A flight around a 3D model of a Greek temple, in Studio" width="100%"></a>

</div>

Aertak Reality Studio takes a folder of photos and does the rest: it finds where each one was taken, trains
a 3D model you can fly through, and makes the maps. Every one of those steps runs on the graphics card, with
no CUDA. Use it in a window, from the command line or from a browser on your network; all three share the
same projects and queue.

**Contents:** [How it works](#how-it-works) · [Tools](#measure-the-twin-not-the-site) · [Speed](#minutes-not-hours) ·
[Features](#features) · [Install](#install) · [Command line](#command-line) · [Documentation](#documentation) ·
[Contributing](#contributing) · [Licence](#licence)

## How it works

<img src="docs/images/film-process.webp" alt="Studio turns 116 video frames of a temple into a 3D model: the cameras appear around it, then the model sharpens" width="100%">

<sub>116 frames of a video, without GPS, to a model of 2.2 million splats in 1 min 14 s on an RTX 4090. Only the waits are cut.</sub>

| Step | What it makes |
|---|---|
| **1. Align** | Where each photo was taken, and the lens of each camera |
| **2. Train** | The 3D Gaussian splat model, which grows in the view while it trains |
| **3. Refine** (optional) | More detail, from sharper photos |
| **4. Orthophoto** | A map seen from straight above, as a GeoTIFF |
| **5. Surface model** | The height of everything, as a GeoTIFF |

Choose a preset and press **Start**, or run any step on its own.

## Measure the twin, not the site

<img src="docs/images/film-measure.webp" alt="On a 3D model of a temple, the length of a side, the height of the front and the area of the roof line are measured" width="100%">

Distances, heights, areas, volumes with cut and fill, polylines and cross-sections, all on the model itself.
They stay in the project and export as CSV or GeoJSON. No GPS in the photos? One known distance sets the scale.

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/images/film-photo.webp" alt="A photo is laid over the model from the same camera, and a divider wipes between the two" width="100%"><br>
<b>Hold the model against the photo.</b> Click any spot to see the photos of it, then wipe between photo and model.
</td>
<td width="50%" valign="top">
<img src="docs/images/film-path.webp" alt="A camera path is drawn over a 3D model of a town, then the view flies along it" width="100%"><br>
<b>Direct the camera again.</b> Draw a path through the model and record an MP4, up to 4K and 60 frames a second.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/images/studio-ortho.jpg" alt="Orthophoto of a town over the background map" width="100%"><br>
<b>Orthophoto</b> over a background map: 928 photos at 12.6 cm per pixel.
</td>
<td width="50%" valign="top">
<img src="docs/images/studio-dsm.jpg" alt="Surface model of the same area, coloured by height" width="100%"><br>
<b>Surface model</b> of the same area, coloured by height.
</td>
</tr>
</table>

## Minutes, not hours

| | |
|---|---|
| **< 5 min** | the whole job for about 1,000 photos: cameras, 3D model, orthophoto, surface model |
| **< 1 min** | to align those photos |
| **74 s** | 116 video frames to a 3D model, without GPS |
| **8 s** | 88 photos to aligned cameras |

<sub>First two: Ultrafast mode. RTX 4090.</sub>

How the alignment works is in [docs/alignment.md](docs/alignment.md).

## Features

| | |
|---|---|
| **Any camera** | Phones, cameras, drones, 360° cameras and video frames, as JPEG, PNG, TIFF, WebP or BMP. |
| **GPS if you have it** | With it, everything is placed in UTM. Without it, the model, orthophoto and surface model are still made, level but not georeferenced. If only some photos have it, the others are placed among them. |
| **Any graphics card** | NVIDIA, AMD or Intel, through Vulkan or Direct3D 12. The one that works is found by itself. |
| **Any size** | The work is sized to the card's memory. Large projects align whole, without seams, and train in tiles. |
| **Nothing is replaced** | Each new model is kept beside the others. Compare two with a divider. |
| **Share with a link** | The 3D model and its maps in any browser, with no login, from your own PC. |

<details>
<summary><b>All the features</b></summary>

**Processing**
- Alignment from GPS and gimbal angles, or from the matches alone for photos without them.
- Four qualities, from Ultrafast to Quality+, then an optional refinement on sharper photos.
- Orthophotos and surface models as GeoTIFFs, from draft to the full detail of the photos.
- Presets for the common jobs, or your own. Every step queues.
- A reconstruction region, made automatically, that every step keeps to; edit it in 3D or on the map.
- The sky is masked out by itself.

**Viewing**
- Photo locations in the 3D view: click one to look from there.
- One slider hides haze and floaters.
- A 360° sky behind the model: one of five, or your own.
- Saved views, tours and a mini-map.
- Orthophoto and surface model over a background map, kept on the PC once loaded.

**Working together**
- A background service runs the queue: close the window and the work goes on.
- Web pages for the local network with Studio's panels and views. They stay off until you turn them on.
- Users with roles (Viewer, Operator, Manager, Administrator) or single permissions, per project.
- XYZ map tiles for QGIS, Leaflet, Cesium and MapLibre.
- A REST API with access keys, documented at `/api/docs`.

**Extending**
- A tool is one Python file: its settings appear in Studio, on the web pages and on the command line.
  See [Adding a tool](docs/studio.md#adding-a-tool).

</details>

<p align="center">
  <img src="site/assets/img/web-ui.webp" alt="A project in the browser: the processing steps on the left and the 3D model of a town on the right" width="100%"><br>
  <sub>The same project in a browser on the network. Nothing to install on the other computers.</sub>
</p>

## Install

1. Download **Aertak-Reality-Studio-Setup-&lt;version&gt;.exe** from the
   [latest release](https://github.com/MiroRavaProj/Aertak-Reality-Studio/releases/latest) and run it.
2. Choose where to keep your projects.
3. Press **New project**, add a folder of photos, choose a preset and press **Start**.

> [!NOTE]
> The installer is not signed yet, so Windows may warn about an unknown publisher: choose
> **More info > Run anyway**. It asks for admin rights and installs for all users.

New versions are offered when the program opens, and keep your projects and settings.

### Requirements

| | |
|---|---|
| **System** | Windows 10 or 11, 64-bit |
| **Graphics** | Vulkan or Direct3D 12 (Shader Model 6.6); 12 GB of video memory or more for large projects |

On Apple Silicon Macs the studio runs natively on Metal, from the source for now — see
[docs/macos.md](docs/macos.md) for what works, what is missing and how to run it.

<details>
<summary><b>Where it keeps files, updates, and what to do if it does not start</b></summary>

- The program is in `C:\Program Files\Aertak Reality Studio`. Settings, logs and working files are in
  `%USERPROFILE%\.aertak`; the error logs are in its `logs` folder. Remove it from Apps & features.
- On the first start, and after a graphics driver update, it draws a small test model with each graphics API
  and uses the first that works: Vulkan, else Direct3D 12.
- If Studio stops in the graphics driver, it starts again on the other one. If that fails too, a window shows the
  error and the log, and lets you pick the graphics API and the card.
- **Help > Check for updates** looks at once. Set `AERTAK_NO_UPDATE_CHECK=1` to turn the check off.

</details>

### From the source

```powershell
git clone https://github.com/MiroRavaProj/Aertak-Reality-Studio.git
cd Aertak-Reality-Studio
.\install.bat          # add -Dev for the test tools
.\start-studio.bat
```

It builds a Python of its own in `runtime\python`; nothing is installed system-wide. `start-aertak.bat` also
offers to run in the background, for the web pages.

On **Linux** Aertak is being tried out: it installs and aligns photos, but training and Studio's window have not been
tested on a real graphics card yet. Tried on Ubuntu 22.04, Ubuntu 24.04 and Fedora 43; Debian 12, Fedora 35 and later
versions should work. See the [plan](docs/linux-plan.md), and tell us how it goes on yours.

```bash
./install.sh           # add --dev for the test tools
./start-studio.sh
```

## Command line

From a source folder, on the same projects and queue as Studio:

```powershell
.\aertak new "Temple"
.\aertak add "Temple" "E:\photos\temple"
.\aertak run "Temple" --preset balanced --wait
.\aertak --help
```

## Documentation

| | |
|---|---|
| [Studio UI guide](https://documentation.studio.aertak.com/ui-guide/) | Desktop and browser controls, panels, menus and settings |
| [Full guide](https://documentation.studio.aertak.com/studio/) | Projects, presets, the region, command line, web pages, users and API |
| [Alignment](docs/alignment.md) | How the cameras are found, and how well |
| [Baseline dataset](docs/baseline.md) | 88 photos with reference results, to check a computer or a change |
| [Survey mode](docs/survey-plan.md) | The steps from photos to products |
| [Changelog](CHANGELOG.md) | What changed in each version |

## Contributing

Bug reports, ideas and pull requests are welcome, and so are tests on graphics cards we do not have.
Start with [CONTRIBUTING.md](CONTRIBUTING.md); coding agents follow [AGENTS.md](AGENTS.md). If the project is useful
to you, a star helps others find it.

<a href="https://github.com/MiroRavaProj/Aertak-Reality-Studio/issues"><b>Report a problem or an idea</b></a>

### Layout

| Folder | What |
|---|---|
| `src/aertak` | the service, queue, projects, Studio, web pages and API, the processing steps |
| `src/engine` | the GPU runtime, alignment (`sfm`, `survey`), training, viewer |
| `shaders` | Slang compute shaders |
| `installer` | the Windows installer: `build.py`, the setup program and the launcher (C#) |
| `site` | the website |
| `tests` | the tests: `.\runtime\python\python.exe -m pytest -q` |

## Licence

The licence is in [LICENSE](LICENSE). Parts come from other projects under their own terms, some of them for
non-commercial use only: read [NOTICE.md](NOTICE.md) before commercial work. The Ultrafast quality uses an NVIDIA noise file
for non-commercial use; tick **Free noise pattern only** on Studio's first page to do without it.

## Acknowledgements

Aertak Reality Studio is made by [AERTAK](https://aertak.com) and builds on the work of others, with thanks:

- **PERF-GS** by Electronic Arts, the Gaussian splat trainer and viewer at the heart of the studio.
- **Keystone**, whose GPU alignment from GPS and gimbal angles the alignment follows, ported to Slang (MIT).
- **COLMAP** (ETH Zurich and UNC Chapel Hill), whose SIFT, matching, mapping and undistortion the
  alignment follows (BSD 3-Clause), and whose model format the studio reads and writes.
- **3D Gaussian Splatting** by Inria GRAPHDECO.
- **Slang** and **SlangPy**, **Dear ImGui** through imgui-bundle, **Spark** and **three.js** for
  the browser's 3D view, **GPUSorting**, and **OpenStreetMap** for the background map.
