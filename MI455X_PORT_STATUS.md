# MI455X (gfx1250, wave32) port onto gsplat 1.6 — work in progress

Status as of 2026-12-23, 16:00 UTC. This file is a working note for resuming
the port; delete it before opening a pull request.

**The branch is not verified on MI455X yet.** It builds, the generic wave32
path has had one incomplete-environment test run, and the wave32 tile_size=8
backward kernel has never executed. Work stopped because the machine's GPU
guard refused further jobs (no reservation).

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
| `097b4d3` | Build system derives the wavefront width from the offload arch and passes `-DGSPLAT_WARP_SIZE=32\|64` to the host and device compile of every translation unit | Built for gfx1250; flag present on all compiles |
| `90109c3` | Kernels no longer assume 64 lanes | Built (wheel + geometry/sensors/scene/experimental JIT extensions); one test run, see "Test results" |
| `9e28c2b` | wave32 multi-tile backward kernel for `tile_size=8`, ported from `b0d53dd` | **Compiled and linked only. Never executed.** |
| `694e11e` | Opt-in build knobs: `ROCM_FAST_MATH`, `KERNEL_RESOURCE_USAGE`, `SAVE_TEMPS`, `GSPLAT_EXTRA_DEFINES` | Flag assembly checked; no build made with any of them enabled |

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
  substitution evaluates to the old constant there. This has not been
  re-tested on a wave64 GPU.
- The multi-tile kernel (`GSPLAT_ROCM_BS32_MULTITILE_BWD`) is used on wave32
  for `tile_size == 8` and `CDIM <= GSPLAT_BS32_MULTITILE_MAXCDIM` (16). To
  disable it: `GSPLAT_EXTRA_DEFINES="GSPLAT_BS32_MULTITILE_MAXCDIM=0"`.

## Test results so far

Stack: MI455X (gfx1250), ROCm 10.1.0, torch 2.14.0+rocm10.1.0, Python 3.12.

**Run 1** — code of `90109c3`, before `nerfacc` and `scipy` were installed:

```
219 failed, 2299 passed, 144 skipped, 16 xfailed, 76 errors   (10 min 29 s)
```

The 295 failures and errors break down as:

| Count | Cause |
|---|---|
| 221 | Missing packages: `nerfacc` (130), `scipy` (90), `PLAS` (1) |
| 72 | `CUDA error: invalid configuration argument`, surfacing at `torch.linalg.inv_ex` in the pure-PyTorch reference, `gsplat/cuda/_torch_impl_ut.py:540`. **Not diagnosed.** It may be a torch/ROCm problem on gfx1250 rather than a gsplat kernel; that is a guess |
| 2 | Single-element `v_quats` gradient mismatch (1 of 676,894 elements), the same kind amd-main documents on MI300X |

**Run 2** — after installing `nerfacc` (AMD branch), `scipy` and the example
extras: cut off at about 36% when the GPU reservation changed. The segfault at
the end of that log is the GPU guard, not a kernel. So the `nerfacc`- and
`scipy`-dependent tests (most of `test_basic.py`, the lidar cases) have never
run on this branch.

Reference for comparison, from amd-main's `README_AMD.md` on MI300X:
2572 passed, 145 skipped, ~15 xfailed, 8 failed.

## Not done

- **Correctness of the multi-tile kernel.** The test suite uses tile sizes 16
  and 4, so it will not exercise it. It needs an explicit `tile_size=8` test
  comparing gradients against `tile_size=16` (port `tests/synth_rast_bwd_test.py`
  from the old branch).
- **Performance.** Nothing measured. Baseline from the old build, run
  2026-12-23 (`/home/dgoplani/gsplat/examples/results/stump/stats`): 30k steps
  on Mip-NeRF360 `stump`, `--data_factor 4`: 377 s training, PSNR 26.84,
  SSIM 0.780, LPIPS 0.144, 2.87 ms/image render, 5.68 M gaussians.
- **Tile size for a like-for-like benchmark.** The old build defaulted
  `rasterization()` to `tile_size=8`. In 1.6, `_resolve_tile_size` defaults
  3DGS to 16 and `examples/simple_trainer.py` has no tile-size option.
- **Remaining speedups from `b0d53dd`:**
  - forward float4 LDS batch, projection `N >= wave` shortcut: not ported, held
    until they can be tested and measured;
  - IntersectTile pass 2 and the SH backward rewrite: they do not map onto 1.6,
    upstream rewrote both files. Re-evaluate from a profile.
- **Fast math default.** The old build compiled with `-ffast-math`; amd-main
  does not. It is opt-in here (`ROCM_FAST_MATH=1`) until measured.
- **Numeric fixes.** amd-main has the near-depth clamp in `persp_proj`, but the
  forward uses `max(near_plane, 1e-4)` and the VJP uses `1e-4` (`bcd989d`
  unified them into `safe_depth`). `9c5a476` (`safe_scale` in the from-world
  rasterizer, zero-length guard on the SH `rsqrtf`) and the matching
  `torch.version.hip` branch in `_torch_impl.py` are absent.
- **Tests from the old branch** (`test_nearplane.py`, `synth_rast_bwd_test.py`,
  `fd0313f`) and the MI455X section of `README_AMD.md`: not ported.

Not needed after all:

- glm staging (`b7cb115`): amd-main's `setup.py` handles glm itself.
- `-munsafe-fp-atomics`: the 1.6 kernels call `unsafeAtomicAdd` explicitly.
- `PROFILE` / `TILE_SIZE` trainer hooks: the old README describes them, but
  they are not in the old branch's code at `b7cb115`.

## How to resume

### 1. Reserve a GPU

`gpu-guard status` and `gpu-guard reservation` show the state. On 2026-12-23
GPU 2 was out of service and 0, 1 and 3 were reserved by other users. Set
`CUDA_VISIBLE_DEVICES` to the reserved device. Compiling needs no GPU.

### 2. Environment

The venv must live outside the repository (hipify rewrites SDK headers found
inside the tree). On this machine it already exists at
`~/venvs/gsplat-mi45x-v1.6`; to recreate it:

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

`examples/requirements.txt` and `fused-ssim` are **not** installed yet; the
trainer benchmark needs them. Do not let pip replace torch: the requirements
file pins `torch==2.9.1` and `torchvision==0.24.1`, so install the other lines
without those two.

Every shell:

```bash
source ~/venvs/gsplat-mi45x-v1.6/bin/activate
cd /path/to/gsplat && source ./path.sh
export PYTORCH_ROCM_ARCH=gfx1250
export CUDA_VISIBLE_DEVICES=<reserved gpu>
```

### 3. Build (about 17 minutes with `MAX_JOBS=64`)

```bash
rm -rf build dist *.egg-info gsplat/hip gsplat/experimental/render/kernels/hip \
       gsplat/geometry/kernels/hip gsplat/scene/kernels/hip gsplat/sensors/kernels/hip
rm -rf ~/.cache/torch_extensions/*
BUILD_CAMERA_WRAPPERS=1 CC=hipcc CXX=hipcc python setup.py bdist_wheel
pip install --force-reinstall --no-deps dist/gsplat-*.whl
cp build/lib.linux-x86_64-cpython-312/gsplat/csrc.so gsplat/csrc.so
```

Then JIT-build the other extensions with the snippet in `README_AMD.md`
("Step 3"). The wheel and `gsplat/csrc.so` currently on this machine were built
from `9e28c2b`.

### 4. Test

```bash
python -m pytest tests/ -q -rfE --tb=line --continue-on-collection-errors 2>&1 | tee /tmp/pytest.log
```

### 5. Order of work

1. Full test run with `nerfacc` and `scipy` present; compare with the MI300X
   reference above.
2. Diagnose the 72 `invalid configuration argument` failures: run one failing
   `test_rasterization` case with a full traceback, and try
   `torch.linalg.inv_ex` on a batched 2x2 input on its own.
3. Validate the multi-tile kernel (`tile_size=8` against 16, with and without
   `absgrad`, with backgrounds and masks, batched images).
4. Benchmark `stump` against the old build; decide the wave32 tile-size
   default, the fast-math default, and which remaining `b0d53dd` speedups are
   worth porting.
5. Numeric fixes, tests, `README_AMD.md`.
6. Remove this file; open a pull request against `amd-main`.

## Local files on the development machine

- Worktree: `/home/dgoplani/gsplat-mi45x-v1.6`
- Old clone and baseline results: `/home/dgoplani/gsplat` (venv `~/venvs/gsplat-eco`)
- Logs and helper scripts: `/home/dgoplani/gsplat-mi45x-logs/`
  - `env.sh`, `build.sh <log>`, `jit.sh <log>`
  - `02`/`03` unmodified amd-main build for gfx1250 (the failure), `04` build
    of `90109c3`, `05` JIT builds, `06` test run 1, `08` test run 2 (cut off),
    `09` build with the multi-tile kernel
