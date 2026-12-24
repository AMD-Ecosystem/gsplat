# MI455X (gfx1250, wave32) port onto gsplat 1.6 — work in progress

Status as of 2026-12-24, 17:25 UTC. This file is a working note for resuming
the port; delete it before opening a pull request.

**Where it stands.** The branch builds for gfx1250 and the full test suite runs
to completion on an MI455X. The last full run (before the two fixes below) had
2574 passed, 91 failed. The wave32 `tile_size=8` backward kernel is validated.
The 91 failures have three causes:

| Count | Test | Cause | State |
|---|---|---|---|
| 72 | `test_basic.py::test_fully_fused_projection_ut` | HIP/rocSOLVER launch-grid limit hit by the PyTorch reference, not by gsplat | Fixed in `7a0df7c`; the 72 tests pass |
| 16 | `test_basic.py::test_rasterize_to_pixels_eval3d` | FMA contraction in the from-world backward kernel on gfx1250 | Fix committed in `47e25b9`; **full rebuild and full test run from that commit not done yet** |
| 2 | `test_basic.py::test_projection[batch_dims{1,2}-True-True-pinhole]` | Single-element `v_quats` mismatch (1 of 676,894), the kind amd-main documents on MI300X | Known |
| 1 | `test_compression.py::test_png_compression` | `PLAS` not installed | Known |

Performance is still unmeasured, and the numeric fixes, the old-branch tests and
the README section are still not ported.

## Goal

Bring the MI455X support from `sync/mi45x_support` (gsplat 1.5.3 lineage) onto
the latest gsplat, with the whole package working on MI455X, and verify
correctness and performance against the old build.

## Approach

`origin/amd-main` already contains upstream `main` (gsplat 1.6.0) plus a ROCm/HIP
port that assumes 64-lane wavefronts (MI300X/MI325X/MI355X). Merging `main` into
`sync/mi45x_support` was tried first and abandoned: 50+ conflicts, eight of them
modify/delete, because 1.6 restructured the rasterizer sources. So this branch
is cut from `origin/amd-main` (`0b8addf`) and the MI455X changes are ported on
top of it.

No existing branch was changed. `sync/mi45x_support` is still at `b7cb115`.

## Commits on this branch

| Commit | Content | How far it is verified |
|---|---|---|
| `097b4d3` | Build system derives the wavefront width from the offload arch and passes `-DGSPLAT_WARP_SIZE=32\|64` to the host and device compile of every translation unit | Built for gfx1250; flag present on all 51 compiles |
| `90109c3` | Kernels no longer assume 64 lanes | Built (wheel + geometry/sensors/scene/experimental JIT extensions); full test run, see "Test results" |
| `9e28c2b` | wave32 multi-tile backward kernel for `tile_size=8`, ported from `b0d53dd` | Executed and validated on MI455X, see "Multi-tile kernel" |
| `694e11e` | Opt-in build knobs: `ROCM_FAST_MATH`, `KERNEL_RESOURCE_USAGE`, `SAVE_TEMPS`, `GSPLAT_EXTRA_DEFINES` | Flag assembly checked; no build made with any of them enabled |
| `a023440` | `tests/test_rocm_tile8.py`: 60 ROCm-only tests of the `tile_size=8` kernels | All pass on MI455X; not run on a wave64 GPU |
| `7a0df7c` | UT projection reference inverts in chunks of 32,768 on ROCm | `test_fully_fused_projection_ut`: 72 of 72 pass (they all failed before) |
| `47e25b9` | wave32: from-world forward and backward files compiled without FMA contraction | Out-of-tree rebuilds only, see the eval3d section; wave64 builds unchanged by construction |

Nothing in this branch has been re-tested on a wave64 GPU (MI300X/MI355X).

### What was wrong in amd-main for gfx1250

Found by building and by reading the code; the two "silent" items were not
observed misbehaving on hardware, they follow from the code.

- **Does not build.** 4 of 51 objects fail rocprim's wave-size `static_assert`
  (`warp_reduce<float, 64>` on a wave32 target): the 3DGS, 2DGS, from-world and
  sparse backward rasterizers.
- **Silent: projection backward kernels** (`Projection2DGSFused/Packed`,
  `ProjectionEWA3DGSFused/Packed`) computed the lane id as `threadIdx.x % 64`
  and scanned 64 lanes. On wave32 this compiles, and lanes in odd waves would
  never match a leader, dropping their gradients.
- **Silent: experimental `WarpBallot32`** shifted the ballot by
  `threadIdx.x & 32`, which only makes sense when one wavefront holds two
  32-lane halves.

### Design of the fix

- `gsplat/cuda/build.py` is the single source of the width:
  `gfx1…` (gfx10/11/12) is 32, everything else 64. `setup.py` passes the archs
  it gives to hipcc; the JIT path uses `PYTORCH_ROCM_ARCH` or the visible
  devices. Mixed-width arch lists are rejected. `GSPLAT_WARP_SIZE=32|64` in the
  environment overrides detection.
- `Common.h` makes a missing or invalid `GSPLAT_WARP_SIZE` a build error, and
  `Utils.cuh` `static_assert`s it against the compiler's own target in the
  device pass.
- On wave32, `rocprim_warpSum` uses a VALU-only DPP `row_shr` ladder plus
  `readlane` (gfx12 has no cross-row DPP modes). It is guarded for the
  16-thread blocks of `tile_size=4`, which fill only half a wave.
- The wave64 `tile_size=8` backward kernel is compiled only for wave64
  (`GSPLAT_ROCM_BS64_BWD`). Wave64 builds are otherwise unchanged: every
  substitution evaluates to the old constant there.
- The multi-tile kernel (`GSPLAT_ROCM_BS32_MULTITILE_BWD`) is used on wave32
  for `tile_size == 8` and `CDIM <= GSPLAT_BS32_MULTITILE_MAXCDIM` (16). To
  disable it: `GSPLAT_EXTRA_DEFINES="GSPLAT_BS32_MULTITILE_MAXCDIM=0"`.

## Test results

Stack: MI455X (gfx1250), ROCm 10.1.0, torch 2.14.0+rocm10.1.0, Python 3.12,
`nerfacc` (AMD branch) and `scipy` installed, `PLAS` not installed.

**Run 4** — `1946d99` plus the new test module, `NCCL_IB_DISABLE=1`:

```
91 failed, 2574 passed, 141 skipped, 13 xfailed, 3 xpassed   (5 min 34 s)
```

No crash. The breakdown is the table at the top. Reference from amd-main's
`README_AMD.md` on MI300X: 2572 passed, 145 skipped, ~15 xfailed, 8 failed
(7 single-element gradient mismatches and `PLAS`). So relative to MI300X the
MI455X run adds the 72 and the 16; both are explained below.

Earlier runs, for the record: run 1 (`90109c3`, no `nerfacc`/`scipy`) had 219
failed and 76 errors, 221 of them missing packages. Run 2 was cut off at 36%.
Run 3 (`1946d99`) segfaulted at 83%, see "RCCL segfault" below.

### Multi-tile kernel (`tile_size=8`, wave32): validated

`AMD_LOG_LEVEL=4` confirms which kernel runs: 3 channels at `tile_size=8`
launches `rasterize_bs32_multitile_to_pixels_3dgs_bwd_kernel<3u, float, true>`,
21 channels launches the generic `rasterize_to_pixels_3dgs_bwd_kernel<21u, float>`.

The check rasterizes the same scene with 3 channels and again with colours,
backgrounds and `v_render_colors` zero-padded to 21 channels. The padding
contributes nothing, so all gradients must agree, including `absgrad`, which
the PyTorch reference cannot produce.

- Agreement is at float32 rounding: worst difference 1e-7 to 6e-7 of the
  largest gradient, for `v_means2d`, `absgrad`, `v_conics`, `v_opacities`,
  `v_colors` and `v_backgrounds`.
- Covered: dense and packed projection, with and without `absgrad`,
  backgrounds, masks; full, cropped (size not a multiple of 8) and batched
  images. An ad-hoc sweep over every compiled channel count up to 16
  (1, 2, 3, 4, 5, 6, 8, 9, 16) gave 2e-7 to 4e-7.
- The scene is a real load for the kernel: `test_garden`, 111,785 gaussians,
  3 cameras at 648x420, 12,879 tiles, mean 41.6 and max 463 intersections per
  tile, 45.7% of tiles with more than 32.
- `tile_size=8` also passes against the PyTorch reference (channels 1, 3, 8, 32).

This is now `tests/test_rocm_tile8.py` (`a023440`).

### 72 failures: HIP launch-grid limit in rocSOLVER (not gsplat)

All 72 are `test_fully_fused_projection_ut` (every parametrization), not
`test_rasterization` as the earlier version of this note said. The error is
raised by the pure-PyTorch reference, `gsplat/cuda/_torch_impl_ut.py:531`,
`torch.linalg.inv_ex` on a `[B, C, N, 2, 2]` tensor with N = 111,785. The HIP
projection kernel under test is never compared, so it is **not validated on
MI455X** by this test.

- Plain torch, no gsplat: a batched 2x2 inverse is correct up to 65,535
  matrices. From 65,536 every result is wrong; `inv_ex` returns garbage
  silently (max error about 26), `inv` and `solve` raise
  `invalid configuration argument` at 200,000. This torch build has no MAGMA,
  so the batched LU goes to rocSOLVER.
- A standalone HIP program on gfx1250 reports
  `maxGridSize = {2147483647, 65535, 65535}`. A launch with grid y or z equal
  to 65,536 returns success and runs zero blocks; above that it returns
  `hipErrorInvalidConfiguration`. Grid x is fine.
- With `AMD_LOG_LEVEL=4`, rocSOLVER launches `laswp_kernel` with grid
  `{1, batch, 1}` and its substitution kernels with `{1, 1, batch}`.
- gsplat's own kernels put only tile rows/columns or image counts in grid y/z,
  so they are not exposed. Library code inverts per-camera matrices only; the
  large batched inverse and `det` calls are in the test references
  (`_torch_impl_ut.py:292,295,531`, `_torch_cameras.py:1281`).

Minimal reproducer (the full versions are in the logs directory):

```python
import torch
a = torch.randn(65536, 2, 2, device="cuda")
a = a @ a.transpose(-1, -2) + 0.1 * torch.eye(2, device="cuda")
r = torch.linalg.inv_ex(a).inverse
print((r @ a - torch.eye(2, device="cuda")).abs().max())   # ~0 at 65535, ~26 at 65536
```

`torch.linalg.det` is not affected (checked up to 1,000,000 2x2 and 3x3
matrices), so only the `inv_ex` call needed attention.

Done in `7a0df7c`: under `torch.version.hip` the reference inverts in chunks of
32,768 (`_batched_inv` in `_torch_impl_ut.py`). The 72 tests now pass, so the
HIP UT projection kernel agrees with the reference on MI455X. Still worth
reporting upstream as two issues: HIP accepting a grid of 65,536 and running
nothing, and rocSOLVER ignoring `maxGridSize`.

### 16 failures: FMA contraction in the from-world backward kernel

All 16 are `test_rasterize_to_pixels_eval3d` with the pinhole camera: the 12
rolling-shutter cases with `use_hit_distance=False`, and 4 global-shutter cases.
These pass on MI300X according to amd-main's README, so this is specific to
gfx1250 code generation.

What is wrong: in `rasterize_gradient_bwd_kernel<..., UseHitDistance=false>`
(`RasterizeToPixelsFromWorld3DGSParallelBatchBwd.cu`), the first component of
`v_scales` is about 100 times noisier than the other two, and `v_quats` about
20 times noisier than it should be.

Measured against a float64 run of the PyTorch reference (3 channels, global
shutter, tile 16; error is the summed absolute difference over the summed
absolute float64 gradient):

| Gradient | HIP kernel, as built | HIP kernel, contraction off | float32 reference |
|---|---|---|---|
| `v_scales[:, 0]` | 1.7e-2 | 1.6e-4 | 1.3e-4 |
| `v_scales[:, 1]`, `[:, 2]` | 2e-4 | 2e-4 | 2e-4 |
| `v_quats` | 4e-3 | 2e-4 | 2e-4 |
| `v_means`, `v_colors`, `v_opacities` | 1e-4 | 1e-4 | 1e-4 |

- The error sits in a few dozen gaussians with a scale of 1e-5 to 3e-4, where
  the individual `v_scales[:, 0]` value can be off by 20x or have the wrong
  sign. Always component 0, whichever axis is the small one.
- With `use_hit_distance=True` the same kernel template is clean (2e-4).
- It is not the wave32 reduction: reordering the reductions changes nothing,
  and neither does disabling contraction inside the DPP add.
- It is floating-point contraction. hipcc fuses a multiply and an add into an
  FMA across statements by default (checked on a two-line function:
  `t = a * b; return t + c;` compiles to `v_fma_f32`). Rebuilding only this
  translation unit with `-ffp-contract=off` removes the error;
  `-ffp-contract=on` nearly does (4.5e-4).

Bisect, each a rebuild of that one translation unit with
`-ffp-contract=fast-honor-pragmas` and `#pragma clang fp contract(off)` in the
named place:

| Contraction disabled in | `v_scales[:, 0]` error |
|---|---|
| nowhere (as built) | 1.2e-2 to 1.7e-2 |
| whole translation unit | 1.7e-4 |
| all of `Utils.cuh` only | 1.9e-4 |
| the glm headers only | 1.4e-4 |
| kernel body only (helpers still fused) | 1.0e-2 |
| `quat_scale_to_preci_half_vjp` only | 1.2e-2 to 1.7e-2 |
| `safe_normalize_bw` only | 2.1e-2 |
| the kernel's VJP block only | 1.9e-2 |
| the kernel's alpha-recompute block only | 0.9e-2 |

The value moves between runs (the atomic adds are unordered), so rows at 1e-2
and 2e-2 are the same result. The bad result needs fused operations in both glm
and `Utils.cuh`. **The
exact expression was not identified.** The formula is ill-conditioned for small
scales (the `v_scales` terms cancel by a factor of roughly distance/scale,
about 1e5), so a fusion that breaks a symmetric rounding there is plausible,
but that is an inference, not something observed in the generated code.

Effect on the tests, `pytest tests/test_basic.py -k test_rasterize_to_pixels_eval3d`:

| Build | Result |
|---|---|
| As built | 16 failed, 35 passed, 4 xfailed |
| Contraction off in the backward translation unit | 2 failed, 49 passed, 4 xfailed |
| Contraction off in the backward and both forward from-world translation units | 0 failed, 51 passed, 2 xfailed, 2 xpassed |

The 2 that remain with only the backward fixed are
`[3-batch_dims3-4-True-False-False-pinhole-16]` and
`[3-batch_dims7-4-False-False-False-pinhole-16]`: `v_backgrounds`, 2 of 9
elements over an absolute tolerance of 2e-3, the worst at 2.09e-3. Their
`tile_size=8` siblings are already in `_ROCM_FP_NOISE_XFAIL` for MI300X. This
check is marginal: a probe of the same configuration with different random
inputs still exceeded 2e-3 on the build that passes all tests.

Cost, `rasterization(with_ut=True, with_eval3d=True)` on `test_garden`
(111,785 gaussians, 3 cameras), median of 40 iterations, two runs each:

| Image, tile size | Pass | As built | Contraction off (fwd + bwd) |
|---|---|---|---|
| 1944x1260, 16 | forward | 2.43, 2.44 ms | 2.48, 2.50 ms |
| 1944x1260, 16 | backward | 9.41, 9.48 ms | 9.19, 9.20 ms |
| 648x420, 8 | forward | 1.16, 1.18 ms | 1.21, 1.19 ms |
| 648x420, 8 | backward | 1.52, 1.50 ms | 1.51, 1.52 ms |

The forward time includes projection and tile intersection. So about 2% on the
forward and nothing measurable on the backward.

Limits of this evidence:

- The variants were single-translation-unit rebuilds linked against the other
  objects of the regular build. Only the eval3d tests were run on them, not the
  full suite.
- Nothing was tried on wave64.

Committed in `47e25b9`: `#pragma clang fp contract(off)` at the top of
`RasterizeToPixelsFromWorld3DGSParallelBatchBwd.cu`, `...ParallelBatchFwd.cu`
and `...SerialBatchFwd.cu`, above every include (the glm templates have to be
covered), only when `GSPLAT_WARP_SIZE == 32`, so MI300X builds are unchanged.
The forward files are included so that the alpha recomputed in the backward
does not differ from the forward by context-dependent fusions. No compiler
flag is needed: a rebuild of the backward file with the pragma and default
flags is clean (`v_scales[:, 0]` error 2e-4).

Still to do for this fix:

1. Full rebuild from `47e25b9` and a full test run. Expected: the 16 eval3d
   and the 72 UT failures gone. This was in progress when the note was written.
2. `ROCM_FAST_MATH=1` adds `-ffast-math`; whether the pragma still wins there
   was not checked.
3. Decide whether wave64 should get the same pragma. It needs an MI300X to
   measure; the tests pass there without it.

### RCCL segfault in the distributed tests (host, not gsplat)

Run 3 died with SIGSEGV at the first `test_rasterization[True-...]` case.
`gpu-guard why` showed no refusal. The backtrace is
`torch.distributed.all_gather` → `ProcessGroupNCCL` → RCCL `ncclIbInitDevices`
→ `ibv_get_device_list` in the host's `/usr/lib/x86_64-linux-gnu/libibverbs.so.1`
(the host has an RDMA device, `ionic_0`). It reproduces with plain torch and
`init_process_group(backend="nccl", world_size=1, rank=0)`.
`export NCCL_IB_DISABLE=1` avoids it; `NCCL_GIN_ENABLE=0` alone does not. It is
set in the machine-local `env.sh`, not in the repository. It belongs in the
README's gotcha table.

The earlier version of this note blamed the GPU guard for the segfault that
ended run 2. That was on another machine and cannot be checked here.

## Not done

- **Eval3d contraction fix.** Committed; needs the full rebuild and test run.
- **Performance.** Nothing measured. Baseline from the old build, run
  2026-12-23 on the previous machine: 30k steps on Mip-NeRF360 `stump`,
  `--data_factor 4`: 377 s training, PSNR 26.84, SSIM 0.780, LPIPS 0.144,
  2.87 ms/image render, 5.68 M gaussians. The current machine has neither the
  dataset nor the old build.
- **Tile size for a like-for-like benchmark.** The old build defaulted
  `rasterization()` to `tile_size=8`. In 1.6, `_resolve_tile_size` defaults
  3DGS to 16 and `examples/simple_trainer.py` has no tile-size option.
- **Remaining speedups from `b0d53dd`:**
  - forward float4 LDS batch, projection `N >= wave` shortcut: not ported, held
    until they can be tested and measured;
  - IntersectTile pass 2 and the SH backward rewrite: they do not map onto 1.6,
    upstream rewrote both files. Re-evaluate from a profile.
- **Fast math default.** The old build compiled with `-ffast-math`; amd-main
  does not. It is opt-in here (`ROCM_FAST_MATH=1`) until measured. Given the
  contraction finding, check the eval3d tests before enabling it anywhere.
- **Numeric fixes.**
  - amd-main has the near-depth clamp in `persp_proj`, but the forward uses
    `max(near_plane, 1e-4)` and the VJP uses `1e-4`; `bcd989d` unified them
    into `safe_depth`. Not ported.
  - `9c5a476`, zero-length guard on the SH `rsqrtf`
    (`SphericalHarmonicsCUDA.cu`, forward and VJP): not ported.
  - `9c5a476`, `safe_scale` in the from-world rasterizer: probably not needed
    in 1.6. Upstream now culls near-zero scales in the UT projection
    (`ProjectionUT3DGSFused.cu`) and asserts `scale > 0` in the rasterizer.
    Read from the code, not tested with a zero-scale gaussian.
  - The `torch.version.hip` branch of `_persp_proj` in `_torch_impl.py`
    (`b0d53dd`), which makes the reference clamp depth like the ROCm kernel:
    not ported. It may turn the three `test_proj[...-pinhole]` ROCm xfails
    into passes.
- **Tests from the old branch.** `test_nearplane.py` has to be adapted: packed
  `fully_fused_projection` returns 9 values in 1.6. Its backward test compares
  a gradient norm with a constant recorded on the old build at 1e-5, and its
  gaussians sit at depth 1 or more with `near_plane=0.1`, so it does not
  exercise the clamp; a test with gaussians near the plane would say more.
  `synth_rast_bwd_test.py`
  is an int32-overflow crash reproducer, not a tile 8 against 16 comparison as
  this note used to say; 1.6 already uses 64-bit offsets, so it may not be
  needed. `fd0313f`: not looked at yet.
- **`README_AMD.md`.** MI455X section: the `device-gfx1250` install line,
  results, `NCCL_IB_DISABLE`, the GCC note below.

Not needed after all:

- glm staging (`b7cb115`): amd-main's `setup.py` handles glm itself.
- `-munsafe-fp-atomics`: the 1.6 kernels call `unsafeAtomicAdd` explicitly.
- `PROFILE` / `TILE_SIZE` trainer hooks: the old README describes them, but
  they are not in the old branch's code at `b7cb115`.

## How to resume

### 1. GPU

`gpu-guard status` shows the state; `gpu-guard why` explains a refusal. On
2026-12-24 GPU 0 was free in `claim` mode and ordinary jobs ran without a
reservation. Set `CUDA_VISIBLE_DEVICES` to the device you may use. Compiling
needs no GPU.

### 2. Environment

The venv must live outside the repository (hipify rewrites SDK headers found
inside the tree). Python 3.12 is required; where the system has none,
`uv python install 3.12` provides one. On the current machine (GCC 12 and 15
installed) the build uses GCC 12.

```bash
python3.12 -m venv ~/venvs/gsplat-mi45x-v1.6 && source ~/venvs/gsplat-mi45x-v1.6/bin/activate
pip install -i https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1250]==2.14.0+rocm10.1.0" \
  "rocm[libraries,devel,device-gfx1250]==10.1.0" \
  "torchvision==0.29.0a0+rocm10.1.0" \
  "amd-torchvision-device-gfx1250==0.29.0a0+rocm10.1.0"
pip install ninja wheel jaxtyping nvtx rich pytest pytest-check pytest-env typeguard pyyaml \
  scipy Pillow tqdm tyro "imageio>=2.37.2"
# after `source ./path.sh` and `export PYTORCH_ROCM_ARCH=gfx1250`:
pip install --no-build-isolation "git+https://github.com/AMD-Ecosystem/nerfacc@gpinkert/mi450"
```

`examples/requirements.txt`, `fused-ssim` and `PLAS` are **not** installed; the
trainer benchmark needs the first two. Do not let pip replace torch: the
requirements file pins `torch==2.9.1` and `torchvision==0.24.1`, so install the
other lines without those two.

Every shell:

```bash
source ~/venvs/gsplat-mi45x-v1.6/bin/activate
cd /path/to/gsplat && source ./path.sh
export PYTORCH_ROCM_ARCH=gfx1250
export CUDA_VISIBLE_DEVICES=<gpu>
export NCCL_IB_DISABLE=1   # only needed where RCCL's InfiniBand probe crashes
```

### 3. Build (about 18 minutes with `MAX_JOBS=64`)

```bash
rm -rf build dist *.egg-info gsplat/hip gsplat/experimental/render/kernels/hip \
       gsplat/geometry/kernels/hip gsplat/scene/kernels/hip gsplat/sensors/kernels/hip
rm -rf ~/.cache/torch_extensions/*
BUILD_CAMERA_WRAPPERS=1 CC=hipcc CXX=hipcc python setup.py bdist_wheel
pip install --force-reinstall --no-deps dist/gsplat-*.whl
cp build/lib.linux-x86_64-cpython-312/gsplat/csrc.so gsplat/csrc.so
```

Then JIT-build the other extensions with the snippet in `README_AMD.md`
("Step 3"). The last completed build on the development machine is of
`1946d99`; a rebuild with the `47e25b9` sources was running when this note was
written (`20-build-fpcontract.log`).

### 4. Test

```bash
python -m pytest tests/ -q -rfE --tb=line --continue-on-collection-errors 2>&1 | tee /tmp/pytest.log
```

### 5. Order of work

1. Full rebuild from `47e25b9` and a full test run.
2. Numeric fixes (`safe_depth`, SH guard, reference depth clamp), then another
   rebuild and test run.
3. Benchmark `stump` against the old build's numbers; decide the wave32
   tile-size default, the fast-math default, and which remaining `b0d53dd`
   speedups are worth porting. Needs the dataset, `examples/requirements.txt`
   and `fused-ssim`.
4. Old-branch tests, `README_AMD.md`.
5. Remove this file; open a pull request against `amd-main`.

## Local files on the development machine

Machine `heliosr-1b114-e02-4`. Nothing here is in the repository.

- Clone: `/home/dgoplani/gsplat`; venv `~/venvs/gsplat-mi45x-v1.6`.
- `~/gsplat-mi45x-logs/`:
  - `env.sh`, `build.sh <log>`, `jit.sh <log>`;
  - `exp.sh` / `expm.sh` rebuild one or several translation units with extra
    flags and relink into `/tmp/exp/<tag>/csrc.so`; `exprun.sh <tag> <cmd>`
    runs a command with that library swapped in and restores the regular one;
  - logs: `12` build of `1946d99`, `14` JIT builds, `15` test run 3 (segfault),
    `16` the segfault in isolation, `18` test run 4, `19` one UT failure with
    a full traceback;
  - `repro/`: `hip_grid_limit.cpp`, `torch_batched_inv.py`,
    `rccl_ibverbs_segv.py`, and the eval3d probes `eval3d_probe.py`,
    `eval3d_f64.py` (float64 reference comparison), `eval3d_bg.py`, and
    `bench_eval3d.py` (the timing above).
- The old clone, its baseline results and the logs `02` to `09` mentioned in
  earlier versions of this note are on the previous machine.
