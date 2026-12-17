# Contributing to Aertak Reality Studio

Bug reports, ideas, fixes, documentation and tests on other graphics cards all help. Thank you.

## Report a problem or an idea

Use the **Feedback** button at the top of Studio, which adds the useful logs, or
[open an issue](https://github.com/MiroRavaProj/Aertak-Reality-Studio/issues). Say what you did, what you
expected and what happened, with the version, the graphics card and the graphics API (Vulkan or Direct3D 12).
Issues are public: leave out photos and places you do not want to share.

## Before you start

- A small fix can go straight to a pull request.
- For a new feature, a new dependency or platform, or a large refactor, open an issue first, so we agree on
  the direction before you spend time on it.

## Set up

You need Windows 10 or 11 and a graphics card with Vulkan or Direct3D 12.

```powershell
git clone https://github.com/MiroRavaProj/Aertak-Reality-Studio.git
cd Aertak-Reality-Studio
.\install.bat -Dev
.\start-studio.bat
```

This builds a Python of its own in `runtime\python`. Nothing is installed system-wide. The
[layout](README.md#layout) in the README says what is where.

On Linux, which is [being worked on](docs/linux-plan.md), use `./install.sh --dev` and `./start-studio.sh`; the
Python is `runtime/python/bin/python3`.

## Test

```powershell
# The code check, as the release build runs it
.\runtime\python\python.exe -m ruff check src tests installer

# Everything; a graphics API that does not work fails instead of being skipped
.\runtime\python\python.exe -m pytest -q --require-backends vulkan,d3d12

# Only the tests that need no graphics card
.\runtime\python\python.exe -m pytest -q -m "not gpu"
```

The full run takes about 4 minutes on an RTX 4090. A few tests are skipped without optional data. Use a
separate settings folder, so that tests never touch your own projects, and an address that feedback cannot reach:

```powershell
$env:AERTAK_HOME = "$env:TEMP\aertak-test"
$env:AERTAK_FEEDBACK_URL = "http://127.0.0.1:9/none"
```

### Compare with the baseline

If your change touches alignment, training, shaders or a platform, also run the
[baseline dataset](docs/baseline.md): 88 photos
([download](https://studio.aertak.com/datasets/charlie-88-v1.zip)) with reference alignments by Metashape and
Aertak, and reference training scores. It shows whether your computer gives the same result as ours:

```powershell
.\runtime\python\python.exe scripts\baseline.py align D:\charlie-88-v1\photos D:\out\align --api vulkan
.\runtime\python\python.exe scripts\baseline.py compare D:\charlie-88-v1\reference\aertak-vulkan D:\out\align
```

Put what `compare` prints in the pull request.

### Before you send it

GitHub runs the code check and the tests that need no graphics card, on Linux. Nothing there has a graphics card,
so **your own test run is the check** for everything else. If you cannot run a
backend, say which one: we run it before merging.

## Pull requests

1. **One subject each.** Keep unfinished or unrelated work in its own pull request, as a draft if it is not ready.
2. **Start from the latest `main`** and keep the branch up to date with it.
3. **Add or update tests.** A fix comes with a test that fails without it. Do not loosen a tolerance or skip a
   test to make it pass; if the old value was wrong, explain why.
4. **Keep every backend working.** Code for one platform must not change the results on the others.
5. **Update the docs** that your change makes out of date. If users will notice the change, add a line under
   `## Unreleased` at the top of [CHANGELOG.md](CHANGELOG.md), in plain words. For changes to Studio controls
   or workflows, update [the UI guide](docs/ui-guide.md) as part of the same change.
6. **Leave the version number alone.** It changes only when a release is made.

In the description, say:

- what changes for the user, and why;
- what you tested: the commands, their results, the graphics card and the graphics API;
- what you did not test, and what does not work yet.

For changes to speed or quality, give numbers from before and after on the same photos, settings and graphics card.

### Dependencies

Versions are pinned. Change `pyproject.toml`, `installer/requirements.lock` and `installer/requirements-linux.lock`
together, or the release build and the tests fail. SlangPy brings its own shader compiler, so a new version needs the full tests on Vulkan and Direct3D 12.

### AI coding tools

You are welcome to use them. Point them to [AGENTS.md](AGENTS.md), say in the pull request that you used one,
and read and test the result yourself: you answer for what you send.

## Style

- Match the code around you. Short comments that say why, not what.
- Text that users see is short and plain, and says what to do next.
- Shaders are [Slang](https://shader-slang.org), in `shaders/`, and must compile for every backend.

## Licence

By contributing you agree that your work is published under the repository's [licence](LICENSE). Send only code
that you may share. If you bring in someone else's, name its source and add its licence to
[NOTICE.md](NOTICE.md).
