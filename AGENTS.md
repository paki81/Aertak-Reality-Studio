# Instructions for coding agents

Aertak Reality Studio turns photos into aligned cameras, Gaussian splat models, orthophotos and surface models,
all in GPU compute shaders. Python 3.11, [SlangPy](https://slangpy.shader-slang.org) and Slang, on Windows with
Vulkan and Direct3D 12. Read [CONTRIBUTING.md](CONTRIBUTING.md) too: its rules apply to you.

## Commands

Run from the repository's root, in PowerShell. Always use the project's own Python.

```powershell
.\install.bat -Dev                                               # set up runtime\python
.\runtime\python\python.exe -m ruff check src tests installer    # code check
.\runtime\python\python.exe -m pytest -q tests/test_products.py  # one file
.\runtime\python\python.exe -m pytest -q -m "not gpu"            # no graphics card needed
.\runtime\python\python.exe -m pytest -q --require-backends vulkan,d3d12   # everything
```

On Linux: `./install.sh --dev`, then `runtime/python/bin/python3` with the same arguments.

Set these before running tests, so they touch neither the user's settings and projects nor the feedback server:

```powershell
$env:AERTAK_HOME = "$env:TEMP\aertak-test"
$env:AERTAK_FEEDBACK_URL = "http://127.0.0.1:9/none"
```

## Where things are

| Path | What |
|---|---|
| `src/aertak` | service, queue, projects, command line (`cli.py`) |
| `src/aertak/studio` | the Studio window (Dear ImGui) |
| `src/aertak/web` | web pages and REST API |
| `src/aertak/tools` | the tools that steps can run, one file each |
| `src/aertak/work` | what each processing step does |
| `src/engine/backend` | GPU runtime, rasterizer, optimizer, densification, memory |
| `src/engine/sfm`, `src/engine/survey` | alignment |
| `src/engine/frontend` | training application and 3D viewer |
| `shaders` | Slang compute shaders |
| `installer` | Windows installer and pinned packages |
| `scripts` | `baseline.py` (compare with the [baseline dataset](docs/baseline.md)), website upload |
| `site` | the website, studio.aertak.com |
| `docs` | [guide](docs/studio.md), [alignment](docs/alignment.md), [survey mode](docs/survey-plan.md) |

## Rules for the code

- **GPU work goes through `GpuRuntime` and `CommandRecorder`** (`src/engine/backend/compute/gpu.py`). Do not
  submit to the device or wait on it directly: the viewer and the trainer share one queue and one lock.
  `tests/test_runtime_ownership.py` checks this.
- **Every shader must compile and give the same results on Vulkan and Direct3D 12.** A shared `.slang` file that
  fails to compile breaks every step that includes it, so run the tests of all of them.
- **Do not assume 64-bit atomics.** Take the type and scale from `fixed_point_format()`.
- **A layout shared by Python and a shader changes in both places at once.**
- **Photos may have no GPS.** Then the model is in its own units, not metres, and has no coordinate system. Never
  write an invented one.
- **Measure memory, do not guess it.** The work must also fit on small graphics cards.
- **Settings, command line flags and project files are used by existing projects.** Keep old ones readable.
- **Pinned versions change in `pyproject.toml`, `installer/requirements.lock` and `installer/requirements-linux.lock`
  together.**

## Tests

- Run the files nearest to your change while you work, and the full suite before you finish.
- A bug fix needs a test that fails without it.
- For changes to alignment, training, shaders or a platform, also run `scripts/baseline.py` on the
  [baseline dataset](docs/baseline.md) and report its numbers. Ask before downloading it, keep it outside the
  repository, and never change the reference to get a pass.
- Compare with `main` before you call a failure old or unrelated.
- Never skip a test, loosen a tolerance or remove a check just to get a pass.
- Run one GPU job at a time, and do not stop programs you did not start.

## Do not

- Commit photos, models, logs, keys, passwords, or anything in `runtime/`, `outputs/` or `dist/`.
- Change the version, create tags or publish releases, unless the maintainer asks.
- Deploy the website or post on GitHub, unless the person you work for asks.
- Edit or delete files outside the repository, above all the user's projects and photos.
- Reformat or rename code that your change does not need.

## When you finish

Report what changed, the exact test commands and results with the graphics card and API, and what you did not
test or could not make work. Never state a result that you did not see.
