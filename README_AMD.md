# gsplat on AMD ROCm/HIP — Build & Test

Exact, copy-pasteable commands to clean, build (including all experimental
features), and test `gsplat` on AMD ROCm.

## Verified environment

| Component | Value |
|---|---|
| GPU | AMD Instinct MI300X (gfx942, wavefront-64); also run on MI325X (gfx942) and MI355X (gfx950). MI455X (gfx1250, wavefront-32): see [MI455X](#mi455x-gfx1250-wavefront-32) |
| ROCm SDK | 10.1.0 (pip `rocm[libraries,devel,device-gfx942]`) |
| PyTorch | 2.14.0+rocm10.1.0 (HIP build) |
| Python | 3.12 |
| Compiler | `hipcc` from the pip `_rocm_sdk_devel` package |
| Host GCC for clang pin | `/usr/lib/gcc/x86_64-linux-gnu/13` (12/13/14 present; 13 chosen) |

> The build pins ROCm's clang to GCC 13 via `--gcc-install-dir` because GCC 14's
> libstdc++ `<format>`/`bits/unicode.h` breaks clang. Ensure GCC 12 or 13 is
> installed (`sudo apt-get install g++-13`).

---

## Install PyTorch and ROCm 10.1

Create a virtual environment, then install the stable ROCm 10.1 torch wheel
and the matching SDK (`hipcc` comes from the `devel` extra). `device-gfx942`
is MI300X / MI325X; swap it for another `[device-*]` extra if needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "torch[device-gfx942]==2.14.0+rocm10.1.0" \
    "rocm[libraries,devel,device-gfx942]==10.1.0"
```

---

## Step 0 — Activate environment

Every shell that builds or tests must have the venv **and** the ROCm env sourced.

```bash
cd /path/to/gsplat
source .venv/bin/activate          # your Python venv with torch-rocm installed
source ./path.sh                   # exports ROCM_PATH/HIP_PATH + headers onto CPATH
```

`path.sh` is required — without it, JIT builds fail with `hip/hip_runtime.h: No such
file or directory`. It sets `ROCM_PATH`, `HIP_PATH`, device-lib paths, and puts ROCm
headers on `CPATH`/`CPLUS_INCLUDE_PATH`.

Optional but recommended (silences an all-archs warning and speeds compiles):

```bash
export PYTORCH_ROCM_ARCH=gfx942
```

Sanity check:

```bash
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
which hipcc && hipcc --version | head -2
```

---

## Step 1 — Clean everything

Removes build artifacts, **all generated `hip/` hipify trees**, and the torch JIT
cache. Deleting the `hip/` trees is mandatory: hipify skips files that already
exist, so a stale tree causes phantom "file not found" errors and ignores source
edits.

```bash
rm -rf build dist *.egg-info
rm -rf gsplat/hip \
       gsplat/experimental/render/kernels/hip \
       gsplat/geometry/kernels/hip \
       gsplat/scene/kernels/hip \
       gsplat/sensors/kernels/hip
rm -rf ~/.cache/torch_extensions/*
```

Verify clean:

```bash
ls build dist 2>/dev/null || echo "build/dist gone"
find gsplat -type d -name hip -path '*/kernels/*' ; echo "(no lines above = clean)"
```

---

## Step 2 — Full AOT wheel build (with camera wrappers)

Builds the main `gsplat/csrc.so` extension **including camera wrappers**. Must use
`CC=hipcc CXX=hipcc` (plain g++ can't parse the vendored GLM `__device__` code under
`-D__HIP__`).

```bash
BUILD_CAMERA_WRAPPERS=1 CC=hipcc CXX=hipcc python setup.py bdist_wheel
```

Expected: `[N/N]` compile steps with **0 errors**, ending in a `dist/gsplat-*.whl`.

Install the wheel and copy the fresh `.so` into the repo tree (pytest uses
`pythonpath=.`, so it imports the repo copy):

```bash
pip install --force-reinstall --no-deps dist/gsplat-*.whl
cp build/lib.linux-x86_64-cpython-312/gsplat/csrc.so gsplat/csrc.so
```

Verify import:

```bash
python -c "import gsplat, gsplat.csrc, torch; print('import OK', torch.cuda.get_device_name(0))"
```

> **Note:** `setup.py` builds for ROCm automatically when the installed PyTorch is a
> ROCm build (version tag `+rocm...`). Set `BUILD_ROCM=1` (or `0`) to force it on (or
> off), e.g. for a source-built ROCm PyTorch. On ROCm, CUDA-cupy detection is skipped.

---

## Step 3 — Build all experimental / JIT extensions

These are JIT-compiled on first import; build them explicitly to confirm they
compile clean before testing. Covers **geometry, sensors, scene, and the
experimental render inference** extension.

```bash
VERBOSE=1 MAX_JOBS=10 python - <<'PYEOF'
import sys; sys.path.insert(0, '.')
def run(name, fn):
    try:
        fn(); print(f"{name}: OK")
    except Exception as e:
        print(f"{name}: FAIL: {type(e).__name__}: {str(e)[:200]}")

from gsplat.geometry.kernels.cuda.build import build_and_load_geometry_cuda
run("geometry", build_and_load_geometry_cuda)

from gsplat.sensors.kernels.cuda.build import build_and_load_sensors_cuda
run("sensors", build_and_load_sensors_cuda)

from gsplat.scene.kernels._backend import _get_backend
run("scene", _get_backend)

from gsplat.experimental.render.kernels.cuda.build import (
    build_and_load_experimental_gaussian_render_inference_scene as exp,
)
run("experimental_render_inference", exp)
PYEOF
```

Expected output:

```
geometry: OK
sensors: OK
scene: OK
experimental_render_inference: OK
```

---

## Step 4 — Full test run

```bash
python -m pytest tests/ -q -rfE --tb=line --continue-on-collection-errors 2>&1 | tee /tmp/pytest.log
```

- `--continue-on-collection-errors` avoids a transient first-build collection abort.
- Runtime ≈ 15 min once extensions are cached.

Quick triage of the log:

```bash
# Hard failures (should be none): build/link/crash/collection
grep -cE 'Segmentation|core dumped|HIP error|illegal memory|error collecting|ImportError|ModuleNotFound|internal compiler|file not found' /tmp/pytest.log

# Failure summary line + list
grep -E '[0-9]+ (failed|passed)' /tmp/pytest.log | tail -1
grep -E '^FAILED' /tmp/pytest.log
```

---

## Expected result (MI300X, gfx942, ROCm 10.1.0 / torch 2.14.0+rocm10.1.0)

- Build: wheel + all JIT/experimental extensions compile with **0 errors**.
- Tests: **2572 passed, 145 skipped, ~15 xfailed, ~1 xpassed, 8 failed** (~15-18 min; the xfail/xpass split varies by one test between runs).
- **0 hard failures** (no build/link/crash/collection errors). The 8 failures are:
  - 7 single-element float32 gradient mismatches in `tests/test_basic.py`
    (`test_projection[...-pinhole]`, `test_fully_fused_projection_packed[...]`;
    1 element out of ~3.4e5-6.8e5, relative error <1e-2);
  - `test_compression.py::test_png_compression`, which only needs the optional
    `PLAS` package (`pip install git+https://github.com/fraunhoferhhi/PLAS.git`).
- Known ROCm xfails are listed in `conftest.py`.
- The MI300X test counts above were recorded when `rasterization()` still
  defaulted to `tile_size=16` on ROCm and before the projection and SH backward
  switches (see [MI455X](#mi455x-gfx1250-wavefront-32)) were on for
  wavefront-64. They have not been re-recorded on MI300X since.
- **MI355X (gfx950)**, with the `tile_size=8` default and the two switches on
  (commit `5bbde09`, fresh clone and clean build, ROCm build of `nerfacc`
  installed): build with 0 errors; **3037 passed, 158 skipped, 11 xfailed,
  2 xpassed, 18 failed** (~22 min), 0 hard failures. The 18 failures are:
  - 5 `test_basic.py::test_projection` cases
    (`batch_dims{0,1,2}-True-True-pinhole`, `batch_dims{1,2}-True-True-ortho`)
    and 12 `test_basic.py::test_fully_fused_projection_packed` cases
    (`batch_dims{0,1,2}` x pinhole / fisheye x `False-False-True` /
    `True-False-True`): single-element `v_quats` / `v_scales` gradient
    mismatches of the kind described above;
  - `test_compression.py::test_png_compression` (`PLAS`).

  The count is the same as in the run made on MI355X before the default tile
  size and the switches changed (18 failed, 2676 passed; the test IDs of that
  run were not kept). `tests/test_rocm_tile8.py::test_rasterization_default_tile_size`
  passed in 10 of 10 repeats. Timings were not taken on MI355X.
- **MI300 performance path:** on ROCm, `rasterization(..., tile_size=8)` selects a
  wave64 backward kernel (`rasterize_bs64_to_pixels_3dgs_bwd_kernel`: one 64-thread
  wavefront per 8x8 tile, register-resident gaussians, DPP reductions, wave-coalesced
  `v_colors` atomics). On MI300X (1920x1080, 300k gaussians, fwd+bwd) CDIM=32 takes
  ~6 ms at `tile_size=8` vs ~16 ms at `tile_size=16`; CDIM=3 ~1.9 ms vs
  ~2.2 ms. `tile_size=8` for dense 3DGS rasterization is ROCm-only; CUDA builds keep
  `{4, 16}`.
- **Default tile size:** on ROCm builds `rasterization()` uses `tile_size=8` for
  3DGS when the caller does not pass one; on CUDA builds the default stays 16.
  An explicit `tile_size` is used as given, and the image does not depend on
  it: in the five `tests/test_rasterization.py` cases compared on MI455X, the
  images at 8 and 16 are bit-identical. The defaults of 3DGUT (by resolution)
  and 2DGS (16) are unchanged, and so is that of `_rasterization()`, the
  PyTorch-autograd version (16). Its rasterizer blends `100 * tile_size**2`
  Gaussians of a tile per iteration and is only exact for tiles that hold no
  more than that, 25,600 at 16 and 6,400 at 8; the test scene has up to 8,833
  in a tile. `rasterize_to_pixels_sparse` and the
  `rasterize_*contributing_gaussian*` functions accept tile sizes 4 and 16
  only, so to feed them the intersection lists in `meta`, call
  `rasterization()` with `tile_size=16`.
- On MI355X (gfx950) install the `device-gfx950` extras instead of `device-gfx942`
  (otherwise `hipErrorInvalidKernelFile`); results are in the same range.

---

## MI455X (gfx1250, wavefront-32)

MI455X executes 32-lane wavefronts; the GPUs above execute 64. The steps are
the same as above, with these differences.

**Install.** Use the `device-gfx1250` extras, including the matching
torchvision if you run the example trainer:

```bash
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "torch[device-gfx1250]==2.14.0+rocm10.1.0" \
    "rocm[libraries,devel,device-gfx1250]==10.1.0" \
    "torchvision==0.29.0a0+rocm10.1.0" \
    "amd-torchvision-device-gfx1250==0.29.0a0+rocm10.1.0"
export PYTORCH_ROCM_ARCH=gfx1250
```

**Wavefront width.** The build derives it from the offload architecture
(`gfx10`/`gfx11`/`gfx12` are 32, everything else 64) and compiles every
translation unit with `-DGSPLAT_WARP_SIZE=32|64`. A library is built for one
width: an architecture list that mixes the two is rejected. Setting
`GSPLAT_WARP_SIZE` in the environment overrides the detection. The JIT
extensions take the architecture from `PYTORCH_ROCM_ARCH`, or from the visible
devices when it is unset.

**What differs in the kernels on wavefront-32.**

- `tile_size=8` for dense 3DGS rasterization, the ROCm default (see above), uses
  `rasterize_bs32_multitile_to_pixels_3dgs_bwd_kernel` for up to 16 colour
  channels, and the generic backward kernel above that. The wave64 kernel
  described above is not compiled. Known limitation: where a Gaussian's alpha
  in a pixel is within about 1e-6 of the 1/255 threshold, this kernel can
  decide differently from the forward pass and from the `tile_size=16`
  backward kernel whether the Gaussian counts there. The image is not
  affected. In the two pixels traced, that Gaussian's `means2d` gradient moved
  by 1%; in 9 of 40 random test scenes at least one gradient element differed
  from `tile_size=16` by more than rtol 1e-3. The cause is not established.
- The three world-space (eval3d) rasterizer files are compiled without
  floating-point contraction. With hipcc's default contraction, `v_scales` and
  `v_quats` of Gaussians with a scale below about 3e-4 lose accuracy on gfx1250
  and 16 `test_rasterize_to_pixels_eval3d` cases fail. The cost is about 2% on
  the eval3d forward pass and nothing measurable on the backward pass.
- `intersect_tile_kernel` has a wave32 version. The stock kernel gives every
  Gaussian one thread that walks all of its tiles, so one Gaussian that covers
  the image keeps its whole wave waiting. On wave32 the counting pass takes a
  column of tiles in one step, and in the writing pass a Gaussian with 64 or
  more tile intersections is written by all 32 lanes of its wave. The output is
  the same, entry for entry. The limit is `GSPLAT_ISECT_WAVE_MIN_TILES`;
  `GSPLAT_EXTRA_DEFINES="GSPLAT_ISECT_WAVE_MIN_TILES=0"` builds the stock
  kernel.
- Three more kernel paths are switches in `gsplat/cuda/include/Utils.cuh`.
  `GSPLAT_FWD_F4_MAXCDIM` is on for wavefront-32 targets only.
  `GSPLAT_PROJ_BWD_DIRECT_WRITE` and `GSPLAT_SH_BWD_ROW_KERNEL` are on for
  every ROCm target; on wavefront-64 these two have passed the test suite on
  MI355X (gfx950) and been compiled for gfx942, and every timing below is from
  MI455X.
  `GSPLAT_EXTRA_DEFINES` sets a switch explicitly, for example
  `GSPLAT_EXTRA_DEFINES="GSPLAT_SH_BWD_ROW_KERNEL=0 GSPLAT_PROJ_BWD_DIRECT_WRITE=0"`
  for the stock kernels.
  - `GSPLAT_FWD_F4_MAXCDIM` (64 on wavefront-32, 0 on wavefront-64; 0 builds
    the stock kernel). Up to that many
    colour channels, the forward rasterizer keeps the Gaussians of a tile
    batch in shared memory as two `float4` each and reads the next entry while
    it blends the current one. The image is the same, bit for bit. Above 64
    channels the stock layout is used: there the float4 layout made no
    consistent difference (129 channels: none; 513 channels: 6% slower at
    `tile_size=16`, 7% faster at 8).
  - `GSPLAT_PROJ_BWD_DIRECT_WRITE` (1; 0 builds the stock kernels). In the
    fused and packed projection backward kernels every thread writes the
    gradients of its own Gaussian, with a store when the launch has one camera
    and with atomic adds otherwise. The stock kernels first sum the lanes of a
    wave that hold the same Gaussian and let one of them do the atomic adds.
    The gradients differ from the stock kernels' in the last bits; against a
    float64 reference the mean error is the same to within 6%. The stock
    write-out labels the lanes by Gaussian index alone, so with batch
    dimensions and fewer Gaussians than a wave has lanes it adds the gradients
    of different batch elements together (this is in the upstream code as
    well); writing directly does not have that problem.
  - `GSPLAT_SH_BWD_ROW_KERNEL` (1; 0 uses the stock kernel everywhere). The
    spherical-harmonics backward pass for dense input with masks and three
    channels, which is what `rasterization(packed=False)` runs, clears
    `v_coeffs` with a fill and then uses one thread per Gaussian that writes
    only the Gaussians visible in some image. The stock kernel uses one thread
    per Gaussian and channel and also writes the zeros of the masked
    Gaussians, which is most of its time on a trained scene. Packed input,
    input without masks and other channel counts use the stock kernel.
- ROCm builds pass `-munsafe-fp-atomics` to hipcc. With the ROCm 10.1 compiler
  the generated code is the same with and without it, on gfx1250, gfx950 and
  gfx942: the floating-point atomic adds are native instructions either way.

**Expected result** (MI455X, ROCm 10.1.0 / torch 2.14.0+rocm10.1.0, with
`nerfacc`, `scipy` and the example trainer's requirements installed):

- Build: wheel and all JIT/experimental extensions compile with 0 errors
  (about 18 minutes for the wheel with `MAX_JOBS=64`).
- Tests: **3060 passed, 157 skipped, 8 xfailed, 5 xpassed, 5 failed** (about
  7.5 minutes). In one of three such runs a sixth test failed,
  `test_rasterization.py::test_rasterization[...-batch_dims234-True-True-lidar-...-parallel_batch-render]`,
  with 6 of 1,382,400 elements off by up to 3.6e-4 where 3e-4 is allowed. Its
  two sibling lidar cases are on the ROCm xfail list for mismatches of that
  size. It passed in 12 of 12 runs of the lidar cases on their own; why it
  varies between runs was not looked into. The 5 failures are:
  - `test_basic.py::test_projection[batch_dims{1,2}-{True,False}-True-pinhole]`,
    four cases: one `v_quats` element out of about 677,000 is outside the
    tolerance, the same kind of mismatch as on MI300X. It is the same element
    in all four, of a Gaussian with scales 1.8e-2, 4e-4 and 2.5e-4. The kernel
    and the test's fp32 PyTorch reference differ there by 1.6e-3 and 1.7e-3,
    8% and 1% more than the test allows; from a float64 evaluation the kernel
    is 1.0e-3 away and the fp32 reference 0.5e-3 to 0.7e-3. With
    `GSPLAT_PROJ_BWD_DIRECT_WRITE=0` the two `True-True` cases fail the same
    way and the two `False-True` cases pass: the two write-outs round
    differently, and there the element is just inside the tolerance;
  - `test_compression.py::test_png_compression`, which needs `PLAS`.
- The 5 xpasses are entries of the ROCm xfail list in `conftest.py` that do not
  fail on this GPU: `test_rasterize_to_pixels[batch_dims{0,1,2}-128]` and two
  `test_rasterize_to_pixels_eval3d[...-pinhole-8]` cases.

**Training benchmark.** Mip-NeRF 360 `stump`, `examples/simple_trainer.py
default --data_factor 4`, 30,000 steps, two runs per row, all eight runs in one
session. The trainer has no tile-size option, so it runs at the library
default. These runs were made while that was still 16, and the
`tile_size=8` rows overrode it; the kernels are the same. The "stock" rows are
the build before the three switches above were added, which is what they
compile to when set to 0.

| `tile_size` | Training | PSNR | SSIM | LPIPS | Render | Gaussians |
|---|---|---|---|---|---|---|
| 16 | 226 s, 226 s | 26.83, 26.92 | 0.781, 0.783 | 0.145, 0.144 | 2.30, 2.32 ms/image | 4.64 M, 4.64 M |
| 8 (the ROCm default) | 218 s, 217 s | 26.84, 26.87 | 0.781, 0.781 | 0.145, 0.145 | 2.27, 2.22 ms/image | 4.74 M, 4.68 M |
| 16, stock forward, projection and SH kernels | 242 s, 242 s | 26.91, 26.91 | 0.784, 0.782 | 0.142, 0.143 | 2.50, 2.50 ms/image | 4.71 M, 4.73 M |
| 8, stock forward, projection and SH kernels | 223 s, 221 s | 26.83, 26.88 | 0.781, 0.782 | 0.145, 0.144 | 2.31, 2.28 ms/image | 4.76 M, 4.59 M |

The number of Gaussians differs from run to run because densification is not
deterministic. The wave32 intersection kernel is in all four rows. In an
earlier session, before the three switches, it took training at `tile_size=8`
from 232 s to 221 s and rendering from 2.95 to 2.29 ms/image, and made no
difference at `tile_size=16` (240 s against 241 s).

On a trained model (4.67 M Gaussians, 1244x825), one training step with the
trainer's settings (`packed=False`):

| Kernel | `tile_size=16` | `tile_size=8` |
|---|---|---|
| Backward rasterizer | 1.76 ms | 0.92 ms |
| Forward rasterizer | 0.63 ms (stock layout: 0.78 ms) | 0.43 ms (stock layout: 0.50 ms) |
| SH backward, with the fill of `v_coeffs` | 0.31 ms (stock kernel: 0.79 ms) | 0.30 ms (stock kernel: 0.79 ms) |
| Projection backward | 0.13 ms (stock write-out: 0.18 ms) | 0.13 ms (stock write-out: 0.18 ms) |
| Tile intersection, both passes | 0.11 ms (stock kernel: 0.26 ms) | 0.15 ms (stock kernel: 0.85 ms) |
| All GPU kernels of the step, without the image upload | 5.19 ms (with the three stock kernels: 5.90 ms) | 4.29 ms (4.91 ms) |

`tile_size=8` is the faster setting on MI455X for this scene, by 4% in training
and by 3% in rendering. With the default
in place, the unmodified trainer took 216 s, and 228 s with the default
overridden to 16 (one run each, in a later session; PSNR 26.90 and 26.88). At
`tile_size=8` the three switches save 0.6 ms of kernel time per step on the
trained model, which would be up to 18 s over 30,000 steps, but 4 s of the
training run; why was not investigated.

The forward and backward rasterizer kernels together are faster at 8 for every
channel count measured (same model, random colours and image gradients):

| Channels | `tile_size=16` | `tile_size=8` |
|---|---|---|
| 1 | 2.53 ms | 1.48 ms |
| 3 | 2.81 ms | 1.50 ms |
| 8 | 3.50 ms | 1.74 ms |
| 16 | 4.64 ms | 2.19 ms |
| 21 | 5.25 ms | 4.56 ms |
| 32 | 19.47 ms | 12.48 ms |

Above 16 channels the backward pass at 8 is the generic kernel. The other
kernels of a training step take 0.14 ms more at 8 (step table above), which is
not in this table.

Compare timings of one session only. Between two earlier sessions on this GPU
the same kernels differed by 6 to 8% in training time (223 s and 240 s at
`tile_size=16`).

**Fast math.** `ROCM_FAST_MATH=1` at build time adds `-ffast-math`. It is off
by default. On MI455X it did not change the `stump` timings at `tile_size=16`
(224 s and 223 s, against 223 s and 222 s in the same session), and the test
suite goes from 3 failures to 14.

---

## Key gotchas (why each step matters)

| Gotcha | Consequence if skipped | Guard |
|---|---|---|
| `source ./path.sh` | `hip/hip_runtime.h not found` at JIT time | Step 0 |
| Delete `hip/` trees | Phantom "file not found"; source edits ignored | Step 1 |
| `CC=hipcc CXX=hipcc` | g++ chokes on GLM `__device__` under `-D__HIP__` | Step 2 |
| GCC 13 pin (`--gcc-install-dir`) | clang errors in GCC 14 `<format>`/`bits/unicode.h` | in `build.py` |
| Copy `csrc.so` into repo | pytest (`pythonpath=.`) imports stale extension | Step 2 |
| 64-bit warp mask | `__shfl_*_sync` static-assert on wavefront-64 | in kernels |
| Own `csrc` on include path | hipify never copies extension headers → skips | in `build.py` |
| `export NCCL_IB_DISABLE=1` | On hosts where RCCL's InfiniBand probe crashes in `libibverbs`, the distributed tests segfault at `init_process_group` | env |
| One wavefront width per build | An arch list mixing wave32 (gfx10/11/12) and wave64 targets is rejected | in `build.py` |
