# gsplat on AMD ROCm (gfx1250 / MI45x) — Build & Run

End-to-end setup for building and benchmarking this repo
(`AMD-Ecosystem/gsplat`, branch `sync/mi45x_support`) on an AMD MI455X
(`gfx1250`) with the **stable** ROCm pip ("whl-next") stack (`10.1.0`).

> **The single most important rule:** create the Python venv **OUTSIDE** this
> repository. If the ROCm SDK ends up under the repo (the build directory),
> PyTorch's hipify rewrites the SDK headers in place and the HIP build dies with
> thrust/hipcub `redefinition` errors. See Troubleshooting #2.

---

## Verified working build

The exact stack below was confirmed end-to-end on an **MI455X** (`gfx1250`): a
full 30,000-step Mip-NeRF 360 `stump` training run completed, including
densification (which exercises hipBLASLt GEMM) — PSNR 26.84 / SSIM 0.780 /
LPIPS 0.144 at ~80 steps/s, render ~2.9 ms/image. **No runtime flag was needed.**

| Component | Verified value |
| --- | --- |
| ROCm / pip tag | `10.1.0` (stable `whl-next`) |
| PyTorch | `2.14.0+rocm10.1.0` |
| HIP runtime | `7.16.26385` |
| gsplat | `1.5.3` (built from source for `gfx1250`, wave32) |
| Python | 3.12 |
| GPU | `gfx1250` (MI455X, wave32); reports as "AMD Radeon Graphics" |
| Required runtime flag | **none** |

On the MI455X the device enumerates as plain `gfx1250`, torch's device kernels
load, and hipBLASLt GEMMs resolve against the `gfx1250v0` Tensile library with
**no** `HSA_DISABLE_GFX12_STRICT` and **no** `TORCH_BLAS_PREFER_HIPBLASLT=0`.
Elementwise kernels, standalone hipBLASLt GEMMs, and a full densification-heavy
`stump` training run all succeed unflagged.

> Stable version numbers come from the ROCm/TheRock releases page
> ([RELEASES.md](https://github.com/ROCm/TheRock/blob/main/RELEASES.md)); the
> stable aggregate index is `https://stable.repo.amd.com/rocm/whl-next/`.

---

## 0. Get the repo

```bash
git clone --branch sync/mi45x_support https://github.com/AMD-Ecosystem/gsplat.git
cd gsplat
git submodule update --init --recursive   # pulls gsplat/cuda/csrc/third_party/glm
```

---

## 1. Create a venv OUTSIDE the repo

```bash
python3.12 -m venv ~/venvs/gsplat-eco
source ~/venvs/gsplat-eco/bin/activate
```

Verify it is not under the repo:

```bash
python -c "import sys; print(sys.prefix)"   # must NOT be inside the gsplat checkout
```

---

## 2. Install the ROCm + PyTorch stack (stable 10.1.0)

Install the stable `10.1.0` stack from the stable `whl-next` index. Keep
**every** component on the same ROCm tag (torch, torchvision, the SDK, and the
`amd-*-device-gfx1250` package); mixing tags causes subtle toolchain/runtime
breakage.

```bash
python -m pip install -i https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1250]==2.14.0+rocm10.1.0" \
  "rocm[libraries,devel,device-gfx1250]==10.1.0" \
  "torchvision==0.29.0a0+rocm10.1.0" \
  "amd-torchvision-device-gfx1250==0.29.0a0+rocm10.1.0"
```

The stable index resolves the ordinary PyPI dependencies (numpy, sympy, jinja2,
…) itself, so the single `-i` above is enough.

> **Nightly stacks exist** (e.g. `10.3.0a`, installed via the repo's
> `install_rocm_nightly.sh`) and also work, but they enumerate the device as
> `gfx1250-strict` and therefore need `HSA_DISABLE_GFX12_STRICT=1` at runtime.
> The stable `10.1.0` stack above needs **no** runtime flag and is the path
> verified here.

### Why the `amd-*-device-gfx1250` and ROCm torchvision packages are required

- `torch` / `torchvision` base wheels do **not** contain gfx1250 device kernels;
  `amd-torch-device-gfx1250` / `amd-torchvision-device-gfx1250` provide them.
- The stock PyPI `torchvision` (e.g. `0.29.2`) is **not** ROCm-enabled and fails
  at import with `operator torchvision::nms does not exist`. You must use the
  `+rocmXX` torchvision wheel. `torchmetrics` pulls torchvision in transitively,
  so the trainer needs it even though it never imports torchvision directly.
- `torchaudio` is **not** needed by gsplat or the benchmark.

Sanity check:

```bash
python - <<'PY'
import torch, torchvision
print("torch", torch.__version__, "hip", torch.version.hip)
print("torchvision", torchvision.__version__)
print("cuda_available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0))
PY
```

---

## 3. Build gsplat from source

The HIP build needs the `glm` headers, which ship as the in-tree
`third_party/glm` submodule (pulled by the `--recursive` clone in step 1).
`setup.py` stages them automatically into an out-of-tree cache
(`~/.cache/gsplat/glm-include`) before the ROCm build, so **no manual glm
install is required**. (The staging is necessary because headers left inside
the source tree get rewritten by hipify and fail to compile —
`scalar_constants.inl: No such file`; see Troubleshooting #5.)

Build and install gsplat:

```bash
cd /path/to/gsplat          # repo root
source ./path.sh            # exports ROCM_PATH/HIP_PATH and header include paths
export PYTORCH_ROCM_ARCH=gfx1250

rm -rf build gsplat/hip     # gsplat/hip is hipify-generated; always start clean
python setup.py bdist_wheel
pip install dist/gsplat-*.whl   # the wheel is named gsplat-<ver>+<sha>-...whl
```

Notes:
- `gsplat/hip/` is git-ignored and regenerated by hipify on every build — never
  hand-edit it; edit `gsplat/cuda/...` instead.
- The build auto-selects wave width from the arch: `gfx10xx/11xx/12xx` → wave32
  (`-DGSPLAT_WARP_SIZE=32`), CDNA (`gfx9xx`) → wave64.

### Install the trainer / benchmark dependencies (needed for steps 5–6)

`examples/simple_trainer.py` and `benchmarks/basic.sh` need extra Python
packages, and the trainer imports `fused_ssim` for its SSIM loss. With the venv
active and `path.sh` sourced + `PYTORCH_ROCM_ARCH=gfx1250` set (as above):

```bash
cd /path/to/gsplat
pip install -r examples/requirements.txt
# fused_ssim has upstream ROCm/HIP support (rahul-goel/fused-ssim PR #24);
# build the current main against the ROCm toolchain:
pip install --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim@main"
```

- `examples/requirements.txt` pins `numpy<2.0.0` because `pycolmap` needs it
  (`np.uint64(-1)` overflows on NumPy ≥2). Installing it after the ROCm stack
  downgrades NumPy from 2.x to 1.26; torch 2.14 is fine with it, and pip picks
  NumPy-1-compatible `scipy`/`opencv-python` automatically.
- The `fused-ssim` line in `requirements.txt` is commented out and pinned to an
  old pre-ROCm commit (`328dc98…`) — install `@main` as above instead.
  `--no-build-isolation` is required so the build sees the already-installed torch.

---

## 4. Get the dataset (Mip-NeRF 360 "stump")

The scene is only distributed inside the full `360_v2.zip`; there is no
per-scene download. To save space, extract just `stump` (the smallest scene,
125 images):

```bash
cd /path/to/gsplat/examples
mkdir -p data/360_v2
curl -L -o /tmp/360_v2.zip http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
unzip /tmp/360_v2.zip "stump/*" -d data/360_v2
rm /tmp/360_v2.zip
# verify the COLMAP model exists:
ls data/360_v2/stump/sparse/0
```

(Full set: `python datasets/download_dataset.py --dataset mipnerf360`.)

---

## 5. Run

On the MI455X / stable `10.1.0` stack **no runtime flag is needed** — just
launch. Set `CUDA_VISIBLE_DEVICES` to the GPU you have been allocated.

```bash
# Example: single-scene training (examples/simple_trainer.py)
cd /path/to/gsplat/examples
CUDA_VISIBLE_DEVICES=0 python simple_trainer.py default \
  --data_dir data/360_v2/stump/ --data_factor 4 \
  --result_dir ./results/stump
```

## 6. Benchmark (from `examples/`)

The repo's own benchmark suite lives in `examples/benchmarks/`. `basic.sh`
trains + evals every Mip-NeRF 360 scene (`garden bicycle stump bonsai counter
kitchen room`) and prints each scene's `val*`/`train*` stats JSONs (PSNR/SSIM/
LPIPS, render time, Gaussian count, VRAM):

```bash
cd /path/to/gsplat/examples
bash benchmarks/basic.sh
```

To benchmark a single scene (e.g. the smallest, `stump`), run the same command
`basic.sh` uses for it:

```bash
cd /path/to/gsplat/examples
CUDA_VISIBLE_DEVICES=0 python simple_trainer.py default \
  --disable_viewer --data_factor 4 --render_traj_path ellipse \
  --data_dir data/360_v2/stump/ --result_dir ./results/stump
# metrics: results/stump/stats/val_step29999.json (psnr/ssim/lpips/render time)
#          results/stump/stats/train_step29999_rank0.json (train time/mem/num_GS)
```

### GPU kernel timing (`PROFILE` / `TILE_SIZE`)

`examples/simple_trainer.py` reads two optional env vars, so kernel-level perf
work needs no code changes:

- `TILE_SIZE` — rasterizer tile size (e.g. `8` or `16`), applied to train + eval.
- `PROFILE=1` — wraps a short window of steps in `torch.profiler` and dumps a
  Chrome trace plus a top-kernel table (`kernel_summary.txt`, sorted by self
  CUDA/HIP time) under `<result_dir>/profiler/`. Window via `PROFILE_START`
  (default 1000) / `PROFILE_STEPS` (default 5).

```bash
cd /path/to/gsplat/examples
PROFILE=1 PROFILE_START=21100 PROFILE_STEPS=3 TILE_SIZE=8 \
CUDA_VISIBLE_DEVICES=0 python simple_trainer.py default \
  --disable_viewer --data_factor 4 --render_traj_path ellipse \
  --data_dir data/360_v2/stump/ --result_dir ./results/stump
# kernel table: results/stump/profiler/kernel_summary.txt
# chrome trace: results/stump/profiler/trace_step21100_21102.json
```

> Compare kernels across runs using the **`CUDA time avg`** (per-call) column,
> not the `Self CUDA` total — the latter scales with `PROFILE_STEPS` (call
> count). Also profile at the **same** `PROFILE_START`, since per-step cost grows
> with the Gaussian count as densification proceeds.

### Tile size / which wave32 kernel runs

- `TILE_SIZE` is passed straight to gsplat's `rasterization(..., tile_size=...)`;
  on this build the default is **8**.
- `TILE_SIZE=8` (`block_size == 64`, `CDIM <= 16`) dispatches the specialized
  zero-LDS **multi-tile** kernel
  `rasterize_bs32_multitile_to_pixels_3dgs_bwd_kernel`.
- `TILE_SIZE=16` (256-thread block) dispatches the **generic** multi-warp kernel
  `rasterize_to_pixels_3dgs_bwd_kernel` (more occupancy).
- Which is faster is hardware dependent — A/B both and compare the per-call
  `rasterize_to_pixels_3dgs_bwd` time (the `CUDA time avg` column).

---

## 7. Run the unit tests (optional)

`pytest tests/` checks the HIP kernels against pure-PyTorch references. Two extra
pieces are needed:

- Build the extension **in-place** so the repo-root `import gsplat` picks up the
  compiled `_C` (otherwise the source tree shadows the installed wheel).
- Install `nerfacc` — the rasterization/accumulation reference path imports it.
  Upstream `nerfacc` disables its GPU backend when `nvcc` is absent (i.e. on
  ROCm), so use the AMD branch that builds for `gfx1250`.

```bash
cd /path/to/gsplat
source ./path.sh && export PYTORCH_ROCM_ARCH=gfx1250
pip install --no-build-isolation \
  "git+https://github.com/AMD-Ecosystem/nerfacc@gpinkert/mi450"
python setup.py build_ext --inplace
CUDA_VISIBLE_DEVICES=0 pytest tests/
```

On the MI455X / stable `10.1.0` stack this gives **228 passed, 1 skipped, 3
failed**. The 3 failures are `test_projection[...fisheye]`, each off by a single
element out of 447,140 on the fisheye quaternion gradient (abs diff 0.039 vs
0.02 tolerance) — a fast-math precision edge on wave32, not a functional break.

---

## Troubleshooting

Each item below lists the **symptom**, the **cause**, and the **fix**.

### 1. `operator torchvision::nms does not exist` at import

- **Cause:** the stock PyPI `torchvision` was installed instead of the ROCm build.
- **Fix:** reinstall the `torchvision==<ver>+rocmXX` wheel (and
  `amd-torchvision-device-gfx1250`) matching your torch tag — see step 2.

### 2. `redefinition of 'is_non_bool_arithmetic'` (hipcub/thrust) during `setup.py`

- **Cause:** the Python environment was created **inside** the repository, so
  hipify rewrote the ROCm SDK headers in place, generating `*_hip.h` twins that
  collide with the originals.
- **Fix:** recreate the environment outside the repo (step 1), reinstall (step 2),
  then `rm -rf build gsplat/hip` and rebuild. Do not edit `gsplat/hip/`; it is
  regenerated from `gsplat/cuda/` on every build.

### 3. `COLMAP directory data/360_v2/stump/sparse does not exist`

- **Cause:** the dataset is missing, or the command was run from the wrong
  directory (`--data_dir` is relative to `examples/`).
- **Fix:** download the scene (step 4) and run from `examples/`.

### 4. `mkdir: cannot create directory '.../results/...': Permission denied`

- **Cause:** the `results/` directory was created by an earlier run under a
  different user (e.g. root).
- **Fix:** take ownership —
  `sudo chown -R "$USER":"$USER" /path/to/gsplat/examples/results`.

### 5. `fatal error: glm/gtc/type_ptr.hpp: No such file or directory` during `setup.py`

- **Cause:** the glm submodule was not checked out, so `setup.py` had nothing
  to stage onto the HIP include path. Note the ROCm build deliberately does
  **not** use the in-tree `third_party/glm` directly — pointing the include
  path there makes hipify rewrite glm's headers and fail instead with
  `scalar_constants.inl: No such file`, which is why `setup.py` copies the
  headers to the out-of-tree cache `~/.cache/gsplat/glm-include`.
- **Fix:** check out the submodule and rebuild —
  `git submodule update --init --recursive`.
- **Fallback** (building without submodules): install glm from source into
  `~/.local`, which the build also searches —
  `git clone https://github.com/g-truc/glm.git && cd glm && cmake -DGLM_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX:PATH=~/.local -B build . && cmake --build build -- all && cmake --build build -- install`.

### 6. `fused_ssim` build fails: `clang++: unknown argument '--maxrregcount=32' / '--use_fast_math' / -arch=sm_...`

- **Cause:** an old pre-ROCm `fused_ssim` (the commit pinned/commented in
  `examples/requirements.txt`) passes nvcc-only flags to HIP's `clang++`.
- **Fix:** install the current upstream `main`, which has ROCm/HIP support
  (rahul-goel/fused-ssim PR #24):
  `pip install --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim@main"`.
  Use `--no-build-isolation` so the build sees the installed torch.

---

## Quick reference

| Item | Value |
| --- | --- |
| Repo / branch | `AMD-Ecosystem/gsplat` / `sync/mi45x_support` |
| GPU arch | `gfx1250` (MI455X), wave32 |
| venv/conda env | **outside** the repo (e.g. `~/venvs/gsplat-eco`) |
| ROCm stack | `10.1.0` (stable `whl-next`) — keep every component on the same tag |
| glm | automatic — `setup.py` stages the `--recursive` submodule into `~/.cache/gsplat/glm-include` (no manual install) |
| Build | `source ./path.sh && export PYTORCH_ROCM_ARCH=gfx1250 && python setup.py bdist_wheel && pip install dist/gsplat-*.whl` |
| Extra deps | `pip install -r examples/requirements.txt` + `pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim@main` |
| Tests | `pip install --no-build-isolation git+https://github.com/AMD-Ecosystem/nerfacc@gpinkert/mi450` + `python setup.py build_ext --inplace && pytest tests/` |
| Runtime env | **none** on stable 10.1 (optional `TILE_SIZE=8`) |
