# Linux version: what it needs

Status: started. The first fixes (section 1), `install.sh` and the tests on GitHub are done; the rest is what a first trial of version 0.3.0 showed.

**Goal.** Install and run Aertak Reality Studio on a Linux PC as on Windows: Studio, the background service, the
web pages and every processing step, on Vulkan, with NVIDIA, AMD and Intel cards.

**Answer.** It is close. Vulkan is already our main graphics API, and the code has many Linux branches. What is
missing is an installer, a handful of fixes, and above all tests on real graphics cards.

It is also easier than the Mac version: no new graphics API, so no new shader language and no work around
missing 64-bit numbers.

## What I tried

Version 0.3.0 in Docker containers on Windows, Python 3.11, the pinned packages (only `onnxruntime-directml`
replaced by `onnxruntime`), no code changed. Two Vulkan drivers, both from Mesa:

- **Software** (llvmpipe, Ubuntu 24.04): runs the shaders on the processor. Shows whether things work, not how fast.
- **A real RTX 4090** (Dozen, Fedora 43): Docker and WSL have no NVIDIA driver for Vulkan, but Dozen translates
  Vulkan to the Direct3D 12 of Windows. It is meant for testing only, and opened our engine only with a small
  Vulkan layer of mine that makes up for two extensions it lacks.

| | Software driver | RTX 4090 through Dozen |
|---|---|---|
| Tests without a graphics card | 931 passed, 21 skipped, none failed | – |
| Tests with a graphics card | 334 passed, 86 failed, 8 skipped | 342 passed, 80 failed, 6 skipped |
| Alignment of the [baseline survey](baseline.md) | 88 of 88 photos, 2.8 cm median from the Windows reference, 8.6 cm the worst | 88 of 88 photos **in 19 s**, 3.6 cm median, 11.5 cm the worst |
| Drawing, so training and the 3D view | crashes in the driver | one shader does not build |

The command line and the background service start and work too (a project made and listed).

**The failures.**

- On the RTX 4090, 78 of the 80 have one cause: Dozen cannot build the shader that draws the splats. Why is not known.
- On the software driver 62 are crashes of the driver, many in the radix sort. The radix sort passes on the RTX 4090,
  so those point to the driver, not to our shaders.
- Two alignment tests fail on both. One is a **real bug of ours**, fixed since (section 1). The other misses its
  tolerance by a tenth (2.2 instead of 2 millionths of a radian).

**Not tried:** NVIDIA's own Linux driver, AMD and Intel cards, training, the Studio window on a real desktop, and real
speed.

## What has to change

### 1. Fixes, before anyone uses it

Done on this branch, each with a test:

| What | Before, on Linux | Now |
|---|---|---|
| **Delete** (Mac too) | Studio said "goes to the Recycle Bin", but the files were **deleted for good** | They go to the desktop's trash. Where a drive has none, nothing is deleted and a message says so |
| **Stop** (Mac too) | Ended only the step's main process; the processes it had started could go on using the card | Ends all of them, as on Windows |
| Graphics memory in the alignment (Mac too) | Always taken as 8 GB | Read from the card: 20 GB free on the RTX 4090 of the trial |
| Points between two alignment steps | Mesa's compiler dropped the second half of each coordinate: 32 bits instead of 64. AMD and Intel cards use Mesa too. The baseline survey came out the same with and without | Both halves are kept |

Open: the memory of Intel cards is not read (NVIDIA and AMD are), so the alignment still takes 8 GB there. It needs
such a card to be written and tested.

### 2. Installing and updating

Windows has `install.bat`, a C# installer and updates from inside the program. Linux needs its own of each:

- **From source (done):** `./install.sh` makes a Python of its own in `runtime/python`, from the pinned packages in
  `installer/requirements-linux.lock`. It asks for no admin rights. `start-aertak.sh`, `start-studio.sh` and
  `aertak.sh` do the same as on Windows.
- **System libraries (done):** `install.sh` looks for them first and prints the exact command for the missing ones, for
  Ubuntu, Debian, Fedora, Arch and openSUSE. At the end it says whether a card with Vulkan was found.
- **Download:** one `.tar.gz` with everything in it, for the user's own folder (`~/.local/share/aertak`), without
  admin rights, with an entry and icon in the applications menu. It keeps the small code-only updates of Windows.
  An AppImage or Flatpak can follow, if asked for.
- **Release:** a Linux build beside the Windows one in `release.yml`.

### 3. Smaller differences

- **Sky mask:** runs on the processor. `onnxruntime-gpu` would use NVIDIA cards, but is a 250 MB download.
- **Icon beside the clock:** Windows only. The service works without it.
- **A second start** does not bring the open window to the front.
- **Open and save windows** need `zenity` or `kdialog`; an installer check or our own dialog.
- **Feedback reports** do not name the processor and the graphics driver.
- **Wayland:** to be tried; Studio may run through XWayland. On a virtual X11 screen its first page opens.
- **360° panoramas:** faces are cut on Vulkan, because Direct3D 12 does not exist here. On Windows reading back
  over Vulkan was slow, so measure it.

## Which Linux

SlangPy's builds need glibc 2.34 or newer: **Ubuntu 22.04, Debian 12, Fedora 35 and RHEL 9, or later**. I propose to
support Ubuntu 24.04 first, and to treat the others as "should work". Only PCs with Intel or AMD processors (x86_64) at
first; builds of the packages for ARM exist too.

## How to test it

| Where | What for |
|---|---|
| **Docker** | Installing, the program's logic, the alignment, other distributions. Repeatable, and cleaned up by deleting it |
| **Docker with Dozen** | Most shaders on the real card of a Windows PC, without installing Linux. Not drawing, not speed |
| **GitHub's Linux machines** | The tests without a graphics card on every change, so that Linux does not break unnoticed |
| **A real PC with Linux** | Training, the 3D view, the window, drivers and speed. Ubuntu on a separate SSD is enough |

Cards to cover: NVIDIA with its own driver, AMD and Intel with Mesa. The results have to match the Windows
references of the baseline dataset within the usual limits.

The container of the trial with the software driver:

```dockerfile
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git \
    libatomic1 libx11-6 libxext6 libgl1 libvulkan1 mesa-vulkan-drivers \
    libxrandr2 libxinerama1 libxcursor1 libxi6 xvfb xauth
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
RUN uv venv --python 3.11 /venv
ENV VIRTUAL_ENV=/venv PATH=/venv/bin:$PATH PYTHONPATH=/app/src \
    AERTAK_HOME=/tmp/aertak AERTAK_FEEDBACK_URL=http://127.0.0.1:9/none
COPY . /app
WORKDIR /app
RUN sed 's/^onnxruntime-directml.*/onnxruntime/' installer/requirements.lock > /tmp/lock.txt \
    && uv pip install -r /tmp/lock.txt pytest ruff "setuptools>=77"
# python -m pytest -q -m "not gpu"
```

## Order of work

1. ~~The fixes of section 1, each with a test.~~ Done.
2. ~~The tests without a graphics card on GitHub's Linux machines.~~ Done: Ubuntu 22.04 and 24.04, at every push.
3. ~~`install.sh`, the Linux lock file and the start scripts.~~ Done: tried on clean Ubuntu 24.04 and Fedora 43.
4. **Ubuntu on a real PC:** the graphics check, all tests, the baseline alignment and training. This decides how
   much shader work is left, so do it as early as possible.
5. AMD and Intel cards, with help from testers.
6. The download, updates and the release build.

## Done when

- One download installs and starts on a clean Ubuntu 24.04, without admin rights beyond the graphics driver.
- Photos become an alignment, a model, an orthophoto and a surface model, in Studio and on the web pages.
- The baseline numbers match Windows on at least one NVIDIA and one AMD card.
- Windows and Mac behave as before.

## To decide

- Is Ubuntu 24.04 on x86_64 the right first target?
- Is the `.tar.gz` enough for the first version, or is an AppImage expected?
- Is a version without a window, for servers, wanted too? The service and the web pages already work that way.
