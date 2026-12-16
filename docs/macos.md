# macOS (Apple Silicon) port — status and roadmap

Goal: run Aertak Reality Studio natively on macOS with Apple Silicon, on **Metal** through
SlangPy's Metal backend — the same Slang compute shaders as on Vulkan/D3D12, compiled to
Metal Shading Language by the Slang compiler. No CUDA, no Rosetta, no MoltenVK.

## A note on MLX

MLX was evaluated as the native Apple ML framework and is **not** the right tool for this
engine: the trainer does not use autograd at all. Rasterization forward and backward,
Adam, densification, sorting and scanning are hand-written compute kernels with manual
derivatives and fixed-point gradient accumulators (see `src/engine/backend/`). Rewriting
them for MLX would mean a new engine, slower and less precise than the one being ported
(fixed-point atomics, wave-wide algorithms and tiled rasterization have noMLX equivalent
abstraction). Metal compute through Slang *is* the Apple-native path: kernels run
unchanged on the GPU, in the same memory model as the other backends.

## What already works (branch `macos-metal`)

- SlangPy's `DeviceType.metal` enumerates and opens Apple GPUs (tested: Apple M5 Max).
- `src/engine/backend/compute/device.py`: `metal` backend registered; Apple adapters are
  detected by name (`vendor_id` is 0x0 through Metal) and treated as wide-wave
  (Apple SIMD groups are 32 lanes) and as the preferred adapter.
- `src/engine/backend/platform/macos.py`: VRAM budget probe through the Metal framework
  (`recommendedMaxWorkingSetSize` / `currentAllocatedSize` via libobjc, no PyObjC).
  Measured 28.1 GiB on the test machine, matching Metal's own accounting.
- `aertak.gpucheck`, `aertak.config`, `aertak.start`, `aertak.crash`, Studio's settings
  panel and the engine CLI are Metal-aware; probe order on macOS is Metal only.
- A platform-independent path-safety fix in `aertak.projects.inside` (Windows-style
  drive paths and `..\` traversal are now refused everywhere, not only on Windows).

## The solved blocker: Slang version (history)

*This blocker is resolved: the engine is on slangpy 0.43.1 and compiles on Metal.
Kept for context on why the slangpy upgrade was the critical path.*

`python -m aertak.gpucheck metal` gets as far as creating the device, allocating viewer
resources and loading the model, then fails compiling the first kernels. Root cause,
reduced to a minimal repro:

```slang
[shader("compute")]
[numthreads(64, 1, 1)]
void k(StructuredBuffer<uint> input, RWStructuredBuffer<uint> output, uniform uint scale)
{
    output[0] = input[0] + scale + WaveGetLaneIndex();   // any wave intrinsic does it
}
```

With any wave intrinsic reachable, Slang ≤ 2026.5.x emits the entry-point parameter
struct **by value** in the kernel signature:

```metal
[[kernel]] void k(uint _builtinWaveLaneIndex_0 [[thread_index_in_simdgroup]],
                  EntryPointParams_0 entryPointParams_1, ...)   // rejected
```

which the Metal compiler refuses: `invalid type 'EntryPointParams_0' for input
declaration in a kernel function` / `type 'uint' cannot be used in struct of
resources/colors`. Without wave intrinsics the same shader compiles fine — the engine's
`initWaveLanes()` pattern is what triggers it, so nearly every kernel is affected.

**This is fixed in Slang 2026.12 and later** (verified with 2026.12 and 2026.24.1: the
params struct is correctly emitted as `constant EntryPointParams* [[buffer(0)]]`).

The pin `slangpy==0.42.0` bundles Slang **2026.5.2** — too old. `slangpy==0.43.1`
bundles **2026.12** and passes the repro on Metal. Therefore:

### Required step 1 — migrate the engine to SlangPy 0.43.x (the critical path)

SlangPy 0.43 removed the legacy `NDBuffer` type ("Native reflection, binding, and
tensor overhaul") — the reason `pyproject.toml` pins 0.42.0. Usage is concentrated:

- `src/engine/backend/memory/buffers.py` — 84 of ~106 references, the resource layer
  (`NativeNDBuffer`, `NativeNDBufferDesc`, `Shape` from `slangpy.core.native`).
- Small uses in `memory/arena.py`, `sfm/tracks.py`, `sfm/state.py`, `densify/*`,
  `optimize/*`, `compute/algorithms.py`, `compute/gpu.py`, `compute/passes.py`.

The migration is mostly mechanical: `spy.NDBuffer` → `spy.Tensor` (`Tensor.zeros` /
`Tensor.empty` with dtype/shape/usage), and the labeled-buffer construction in
`_make_labeled_ndbuffer` re-expressed over the 0.43 native tensor API. What needs care:
binding semantics for `inout` parameters, cursor reads/writes of individual elements
(used by Adam state and sort bookkeeping), and `.storage` access used by the memory
budget accounting. GPU tests (`pytest -m gpu`) validate the migration on Vulkan/D3D12
before Metal is even involved — this part is platform-independent and reviewable upstream.

### Required step 2 — Metal toolchain on the host

Slang compiles MSL source with Apple's `metal` command-line compiler, located through
`xcrun`. Xcode alone is not enough: the *Metal Toolchain* component must be present:

```
xcodebuild -downloadComponent MetalToolchain
```

Without it every pipeline creation fails with `pass-through compiler not found`
(E52002). The installer/first-run check should detect this and say exactly that.

### Known remaining work after that

- Fixed-point fallback: Metal has no 64-bit integer atomics. Verified: the engine
  falls back to `FIXED_POINT_INT32` through SlangPy's Metal feature reporting and
  training numerics match the fixed-point references in the GPU suite.
- Wave width: Apple SIMD groups are 32 lanes and truly reported; `wide_waves()` accepts
  them. Tile/raster kernels written for 32/64 should be audited once they run.
- onnxruntime on macOS runs the sky-mask network on CPU; CoreML execution provider is
  the Apple-native acceleration, optional.
- Installer/packaging: `installer/` is a Windows C# bootstrapper; macOS needs its own
  (a signed `.app` or a documented pip install). The service/tray/single-instance code
  already has POSIX fallbacks that mostly cover macOS — audit `aertak/service.py`,
  `aertak/tray.py`, `aertak/single.py`, `aertak/update.py` (auto-update is Windows-only).
- imgui-bundle and fastapi already support macOS.

## Experiment log (for the record)

- Swapping slangpy 0.42.0's bundled `libslang-compiler` for 2026.24.1 fixes the wave
  codegen but breaks slangpy's own shader library (`slangpy/slang/*.slang` uses type
  system features whose meaning changed across 19 Slang releases, e.g. `E30019` in
  `staticarray.slang`'s matrix extension). Not viable; the 0.43 migration is the way.
- `libsgl` links `@rpath/libslang-compiler.0.<ver>.dylib` by filename; any swapped dylib
  must be re-signed ad-hoc (`codesign -s -`) or macOS kills the process with `Killed: 9`.
- Environment used: macOS 27.x, Xcode 27.x + Metal Toolchain 27C47, Python 3.13, Apple M5 Max.


## Status after the slangpy 0.43 migration (update)

The migration to slangpy 0.43.1 is done and the port is functional:

- **gpucheck renders correctly on Metal** (Apple M5 Max): splat rasterization
  forward and backward, compaction, scan and radix sort all work.
- GPU test suite: **359 passed / 28 failed** (was all-failing before).
- Training loop runs end to end.

### Metal-specific fixes in the tree

1. **Indirect dispatch**: slang-rhi only implemented `dispatchComputeIndirect`
   for Metal after the pin in slangpy 0.43.1, where it is a silent no-op. A
   startup probe (`backend/compute/indirect.py`) detects support; where missing,
   indirect dispatches flush the batch, read the group counts back and record an
   equivalent direct dispatch — correct at the price of a queue sync each. The
   native path returns automatically once slangpy ships the fix (already merged
   upstream in slang-rhi PR #800).
2. **`WavePrefixCountBits`** is not implemented by slang's Metal target (it is
   the only missing wave intrinsic); `wavePrefixCountBits` in
   `common/waves.slang` reimplements it from `WaveActiveBallot` + `countbits`.
3. **No 64-bit atomics**: Metal correctly falls back to `FIXED_POINT_INT32`;
   tests are now format-aware instead of hardcoding int64/65536.
4. **Hot reload disabled on every backend**: slangpy's file watcher
   non-deterministically invalidates live reflection objects when kernels compile
   lazily at first use (seen on Metal, Vulkan and D3D12). Cost: the viewer's
   shader hot-reload is inert until slangpy fixes the watcher upstream, because
   slangpy's `reload_all_programs()` only forwards to the hot-reload system.

### Known limitations / remaining work

SfM uses fp64 throughout, which Metal does not implement in hardware (slang
silently demotes `double` to fp32). It is being ported through double-float
(df64) emulation — fp64 as error-free float pairs — in a follow-up pull request:
the library and the triangulation/tracks shaders are validated numerically on
Metal at ~1e-15 relative error against fp64 host references. Until it lands,
photos are processed through the COLMAP import path (see below), which is how
the end-to-end training validation in this document was run.
- Timestamp query pools are unavailable in slang-rhi's Metal backend
  (`SLANG_E_NOT_AVAILABLE`), so the mutation-timing profiler test fails;
  training itself is unaffected.
- Marginal int32 fixed-point quantization tolerances are now format-aware in the
  tests and pass; one
  regularization gradient check — under investigation.
### Preparing a scene on macOS with COLMAP 4.x (verified end-to-end)

`brew install colmap` gives COLMAP 4.2.1 (CPU-only). The engine's importer reads
`sparse/0/text/*.txt` first and supports only PINHOLE / SIMPLE_PINHOLE cameras, and
COLMAP 4.x renamed several CLI options. A working pipeline for drone photos:

```
colmap feature_extractor --database_path database.db --image_path images \
  --ImageReader.single_camera 1 --ImageReader.camera_model PINHOLE --FeatureExtraction.use_gpu 0
colmap exhaustive_matcher --database_path database.db            # few photos
# or, for video frames (continuous path):
colmap sequential_matcher --database_path database.db --SequentialMatching.overlap 30
colmap mapper --database_path database.db --image_path images --output_path sparse
mkdir -p sparse/0/text
colmap model_converter --input_path sparse/0 --output_path sparse/0/text --output_type TXT
```

Then `python -m engine.frontend.app --scene <folder> --iters N` trains on Metal with the
live viewer. Verified on an M5 Max with 18 DJI drone photos (5280x2970): all registered,
~90 it/s at downsample 4, reconstruction visible in the viewer. For usable quality, video
frames (2 fps extraction, ~600 frames) give far denser coverage than a handful of photos.

Viewer notes on macOS: the studio UI (imgui_bundle) currently renders without its font
atlas — use `PERFGS_CLASSIC_UI=1` to fall back to the classic panel, which also avoids
the invisible-UI mouse capture that blocks orbit navigation. Controls: left-drag pan,
right-drag orbit, wheel zoom, WASD/QE fly.

## Studio UI on macOS — required slangpy patches (2026-12-16)

The studio UI (imgui_bundle) requires two fixes to slangpy built from source,
saved in `patches/slangpy-metal-imgui-fixes.patch`:

1. **`Viewport has non-positive width or height` / black panel**: in
   `sgl::ui::Context::draw()` the viewport and projection used the
   `io.DisplaySize` of libsgl's *internal* imgui context, which is 0x0 when
   rendering *external* draw data (imgui_bundle). Result: zero viewport,
   nothing renders. The fix uses `draw_data->DisplaySize` and
   `draw_data->FramebufferScale`. A real upstream bug, reproducible with the
   official test `slangpy/tests/device/test_external_imgui.py` on Metal.
   Proposed upstream as https://github.com/shader-slang/slangpy/pull/1333.
2. **Explicit `IMGUI_ENABLE_STB_TRUETYPE`** in `imgui_config.h` (since imgui
   1.92 the stb loader is opt-in).

### Rebuilding the patched libsgl

```bash
git clone https://github.com/shader-slang/slangpy /tmp/slangpy-src
cd /tmp/slangpy-src
git submodule update --init --recursive   # ESSENTIAL: the `data` submodule
git lfs install && git lfs pull           # holds the fonts via Git LFS!
cd data && git lfs pull && cd ..
git apply /path/to/patches/slangpy-metal-imgui-fixes.patch
cmake --preset macos-arm64-clang
cmake --build --preset macos-arm64-clang-release
cp build/macos-arm64-clang/Release/libsgl.dylib .venv/lib/python3.13/site-packages/slangpy/
```

**Warning**: without the `data` submodule + `git lfs pull`, the embedded fonts
are 131-byte LFS pointer files and the internal UI fails with
`stbtt_GetFontOffsetForIndex(): FontData is incorrect` — a misleading error
that cost hours of debugging.

### HiDPI rendering (true Retina)

The viewer renders in physical framebuffer pixels end-to-end — surface,
rasterization and UI layout — so text and the scene are full-resolution on
Retina displays. Input coordinates are scaled once at the event entry point
(as a real `spy.MouseEvent` copy: slangpy's classic panel type-checks its
events, so a duck-typed proxy would be rejected).

The framebuffer scale is chosen by `framebuffer_scale()` in
`src/engine/frontend/viewer/ui/scale.py`:

1. `window.content_scale`, where slangpy exposes it (after 0.43.1);
2. otherwise the screen's backing scale factor through AppKit
   (`pyobjc-framework-Cocoa`, a darwin dependency since 0.2.17+);
3. when neither is readable the Retina framebuffer is disabled as a whole
   (`GLFW_COCOA_RETINA_FRAMEBUFFER=FALSE`, a glfw hint that must precede the
   first window) and everything renders at logical size — correct but not
   sharp — with the UI scale pinned to base dpi, because logical and physical
   pixels then coincide.

**Known limitation**: the scale is read once at startup from the main screen.
Moving the window between a Retina and a non-Retina display leaves the
rendering at the startup scale until the viewer is restarted.
