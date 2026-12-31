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
- **MI300 performance path:** on ROCm, `rasterization(..., tile_size=8)` selects a
  wave64 backward kernel (`rasterize_bs64_to_pixels_3dgs_bwd_kernel`: one 64-thread
  wavefront per 8x8 tile, register-resident gaussians, DPP reductions, wave-coalesced
  `v_colors` atomics). On MI300X (1920x1080, 300k gaussians, fwd+bwd) CDIM=32 takes
  ~6 ms at `tile_size=8` vs ~16 ms at the default `tile_size=16`; CDIM=3 ~1.9 ms vs
  ~2.2 ms. `tile_size=8` for dense 3DGS rasterization is ROCm-only; CUDA builds keep
  `{4, 16}`.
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

- `tile_size=8` for dense 3DGS rasterization uses
  `rasterize_bs32_multitile_to_pixels_3dgs_bwd_kernel` for up to 16 colour
  channels, and the generic backward kernel above that. The wave64 kernel
  described above is not compiled.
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

**Expected result** (MI455X, ROCm 10.1.0 / torch 2.14.0+rocm10.1.0, with
`nerfacc`, `scipy` and the example trainer's requirements installed):

- Build: wheel and all JIT/experimental extensions compile with 0 errors
  (about 18 minutes for the wheel with `MAX_JOBS=64`).
- Tests: **2716 passed, 133 skipped, 8 xfailed, 5 xpassed, 3 failed** (about
  6 minutes). The 3 failures are:
  - `test_basic.py::test_projection[batch_dims1-True-True-pinhole]` and
    `[batch_dims2-True-True-pinhole]`: one `v_quats` element out of 676,894,
    relative error 7e-5, the same kind of mismatch as on MI300X;
  - `test_compression.py::test_png_compression`, which needs `PLAS`.
- The 5 xpasses are entries of the ROCm xfail list in `conftest.py` that do not
  fail on this GPU: `test_rasterize_to_pixels[batch_dims{0,1,2}-128]` and two
  `test_rasterize_to_pixels_eval3d[...-pinhole-8]` cases.

**Training benchmark.** Mip-NeRF 360 `stump`, `examples/simple_trainer.py
default --data_factor 4`, 30,000 steps, three runs per tile size. The trainer
has no tile-size option; the `tile_size=8` rows override the library default.

| `tile_size` | Training | PSNR | SSIM | LPIPS | Render | Gaussians |
|---|---|---|---|---|---|---|
| 16 (default) | 241 s, 243 s, 241 s | 26.89, 26.90, 26.86 | 0.782, 0.781, 0.782 | 0.144, 0.145, 0.145 | 2.50, 2.50, 2.52 ms/image | 4.73 M, 4.82 M, 4.71 M |
| 8 | 221 s, 220 s, 223 s | 26.89, 26.92, 26.85 | 0.782, 0.783, 0.782 | 0.145, 0.144, 0.143 | 2.29, 2.24, 2.32 ms/image | 4.65 M, 4.51 M, 4.73 M |

The number of Gaussians differs from run to run because densification is not
deterministic. With the stock intersection kernel, one run per tile size in the
same session took 240 s and 2.56 ms/image at `tile_size=16`, and 232 s and
2.95 ms/image at 8.

On a trained model (4.67 M Gaussians, 1244x825), one training step:

| Kernel | `tile_size=16` | `tile_size=8` |
|---|---|---|
| Backward rasterizer | 1.83 ms | 0.93 ms |
| Forward rasterizer | 0.74 ms | 0.46 ms |
| Tile intersection, both passes | 0.05 ms (stock kernel: 0.22 ms) | 0.10 ms (stock kernel: 0.80 ms) |

`tile_size=8` is the faster setting on MI455X for this scene, by 8% in training
and by 9% in rendering. The library default is 16 on every GPU.

Compare timings of one session only. An earlier session on the same GPU, with
the stock intersection kernel and otherwise the same kernels, took 6 to 8% less
time than the stock-kernel runs above (223 s and 222 s at `tile_size=16`, 218 s
and 217 s at 8).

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
