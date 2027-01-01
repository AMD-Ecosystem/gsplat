"""Kernel paths that depend on the ROCm build switches in ``Utils.cuh`` (ROCm only).

Three switches select a different kernel, or a different write-out inside a
kernel, and default to on for wave32 GPUs (gfx1250 / MI455X):

* ``GSPLAT_SH_BWD_ROW_KERNEL``: ``spherical_harmonics`` backward for dense
  input with masks and three channels runs one thread per coefficient row,
  which only writes the rows it evaluates into a cleared ``v_coeffs``.
* ``GSPLAT_PROJ_BWD_DIRECT_WRITE``: the fused and packed projection backward
  kernels write the per-Gaussian gradients from every thread, a plain store
  with one camera and atomic adds otherwise.
* ``GSPLAT_FWD_F4_MAXCDIM``: the forward rasterizer keeps its per-tile batch in
  a different shared-memory layout up to that channel count (64).

The tests compare against references that do not depend on the switches
(PyTorch implementations, a closed form, the other layout), so they hold for
every build; on a wave32 build they run the paths above.

Usage:
```bash
pytest tests/test_rocm_kernel_paths.py -v
```
"""

import math
import os
from typing import Tuple

import pytest
import torch

import gsplat
from gsplat.cuda._backend import _C

if _C is None:
    pytest.skip("gsplat CUDA extension not available", allow_module_level=True)

if not torch.version.hip:
    pytest.skip("these kernel paths are ROCm only", allow_module_level=True)

from gsplat._helper import load_test_data

device = torch.device("cuda:0")

# Gaussians per shared-memory batch of rasterize_to_pixels_3dgs_fwd_kernel.
FWD_BATCH_SIZE = {4: 16, 8: 64, 16: 256}


################################################################
# spherical_harmonics backward, dense input with masks
################################################################


def _sh_inputs(batch_dims: Tuple[int, ...], N: int, C: int, K: int, D: int):
    coeffs = torch.randn(N, K, D, device=device)
    means = torch.randn(*batch_dims, N, 3, device=device)
    viewmats = torch.eye(4, device=device).expand(*batch_dims, C, 4, 4).clone()
    angles = torch.randn(*batch_dims, C, device=device)
    viewmats[..., 0, 0] = angles.cos()
    viewmats[..., 0, 1] = -angles.sin()
    viewmats[..., 1, 0] = angles.sin()
    viewmats[..., 1, 1] = angles.cos()
    viewmats[..., :3, 3] = torch.randn(*batch_dims, C, 3, device=device)
    return coeffs, means, viewmats


def _sh_reference_dirs(means: torch.Tensor, viewmats: torch.Tensor) -> torch.Tensor:
    camera_offsets = torch.matmul(
        viewmats[..., :3, :3].transpose(-1, -2), viewmats[..., :3, 3].unsqueeze(-1)
    ).squeeze(-1)
    return means[..., None, :, :] + camera_offsets[..., :, None, :]  # [..., C, N, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
@pytest.mark.parametrize("padded", [False, True], ids=["K", "K25"])
@pytest.mark.parametrize("batch_dims", [(), (2,)])
@pytest.mark.parametrize("D", [1, 3, 4])
@pytest.mark.parametrize("sh_degree", [0, 1, 2, 3, 4])
def test_sh_backward_masked(
    sh_degree: int,
    D: int,
    batch_dims: Tuple[int, ...],
    padded: bool,
    dtype: torch.dtype,
):
    """Gradients of masked dense SH evaluation against the PyTorch reference.

    ``v_coeffs`` is allocated uninitialized by the backward: rows of Gaussians
    that are masked in every image, and coefficients above the evaluated
    degree, have to come back as exact zeros.
    """
    from gsplat.cuda._torch_impl import _spherical_harmonics
    from gsplat.cuda._wrapper import spherical_harmonics

    torch.manual_seed(42)

    N, C = 1000, 3
    num_bases = (sh_degree + 1) ** 2
    K = 25 if padded else num_bases
    coeffs, means, viewmats = _sh_inputs(batch_dims, N, C, K, D)
    coeffs = coeffs.to(dtype).requires_grad_(True)
    means.requires_grad_(True)
    viewmats.requires_grad_(True)

    masks = torch.rand(*batch_dims, C, N, device=device) > 0.5
    masks[..., :100] = False  # never visible
    masks[..., 100:200] = True  # visible in every image
    # One Gaussian that is visible in a single image only.
    masks[..., 200] = False
    masks.reshape(-1, N)[0, 200] = True

    colors = spherical_harmonics(sh_degree, means, viewmats, coeffs, masks=masks)
    assert colors.shape == (*batch_dims, C, N, D), colors.shape

    # Same (quantized) coefficients through the reference in fp32.
    coeffs_ref = coeffs.detach().float().requires_grad_(True)
    _colors = _spherical_harmonics(
        sh_degree, _sh_reference_dirs(means, viewmats), coeffs_ref
    )
    torch.testing.assert_close(
        colors[masks].float(), _colors[masks], rtol=1e-4, atol=1e-4
    )

    v_colors = torch.randn_like(colors)
    v_coeffs, v_means, v_viewmats = torch.autograd.grad(
        (colors * v_colors)[masks].sum(), (coeffs, means, viewmats), allow_unused=True
    )
    _v_coeffs, _v_means, _v_viewmats = torch.autograd.grad(
        (_colors * v_colors)[masks].sum(),
        (coeffs_ref, means, viewmats),
        allow_unused=True,
    )

    assert v_coeffs.dtype == dtype and v_coeffs.shape == (N, K, D)
    assert torch.isfinite(v_coeffs).all()
    # fp16: the kernel accumulates in fp32 and rounds once on write-back.
    tol = (
        dict(rtol=1e-4, atol=1e-4)
        if dtype == torch.float32
        else dict(rtol=1e-3, atol=1e-3)
    )
    torch.testing.assert_close(v_coeffs.float(), _v_coeffs, **tol)
    assert _v_coeffs[100:].abs().max() > 0  # the comparison is not zeros-vs-zeros

    assert (v_coeffs[:100] == 0).all(), "rows masked in every image must be zero"
    assert (v_coeffs[:, num_bases:] == 0).all(), "unused coefficients must be zero"

    if sh_degree > 0:
        torch.testing.assert_close(v_means, _v_means, rtol=1e-4, atol=1e-4)
        assert (v_means[..., :100, :] == 0).all()
        # Summed over N Gaussians, so compare at the scale of the largest entry.
        scale = _v_viewmats.abs().max()
        assert scale > 0
        torch.testing.assert_close(
            v_viewmats / scale, _v_viewmats / scale, rtol=1e-3, atol=1e-4
        )
    else:
        assert v_means is None or (v_means == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("D", [1, 3])
@pytest.mark.parametrize("sh_degree", [0, 1, 2, 3, 4])
def test_sh_backward_masked_coeffs_only(sh_degree: int, D: int):
    """Only the coefficients take a gradient: no direction gradient is evaluated."""
    from gsplat.cuda._torch_impl import _spherical_harmonics
    from gsplat.cuda._wrapper import spherical_harmonics

    torch.manual_seed(42)

    N, C = 1000, 3
    coeffs, means, viewmats = _sh_inputs((), N, C, (sh_degree + 1) ** 2, D)
    coeffs.requires_grad_(True)
    masks = torch.rand(C, N, device=device) > 0.5

    colors = spherical_harmonics(sh_degree, means, viewmats, coeffs, masks=masks)
    _colors = _spherical_harmonics(
        sh_degree, _sh_reference_dirs(means, viewmats), coeffs
    )
    v_colors = torch.randn_like(colors)
    (v_coeffs,) = torch.autograd.grad((colors * v_colors)[masks].sum(), coeffs)
    (_v_coeffs,) = torch.autograd.grad((_colors * v_colors)[masks].sum(), coeffs)
    torch.testing.assert_close(v_coeffs, _v_coeffs, rtol=1e-4, atol=1e-4)
    assert _v_coeffs.abs().max() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("batch_dims", [(), (2,)])
@pytest.mark.parametrize("D", [1, 3])
def test_sh_backward_all_masked(D: int, batch_dims: Tuple[int, ...]):
    """With every element masked all gradients are exact zeros."""
    from gsplat.cuda._wrapper import spherical_harmonics

    torch.manual_seed(42)

    N, C, sh_degree = 777, 2, 3
    coeffs, means, viewmats = _sh_inputs(batch_dims, N, C, 16, D)
    coeffs.requires_grad_(True)
    means.requires_grad_(True)
    masks = torch.zeros(*batch_dims, C, N, dtype=torch.bool, device=device)

    # Leave non-zero data in the allocator's free list for the backward output.
    junk = torch.full((N, 16, D), 123.0, device=device)
    del junk

    colors = spherical_harmonics(sh_degree, means, viewmats, coeffs, masks=masks)
    v_coeffs, v_means = torch.autograd.grad(
        (colors * torch.randn_like(colors)).sum(), (coeffs, means), allow_unused=True
    )
    assert (v_coeffs == 0).all()
    assert v_means is None or (v_means == 0).all()


################################################################
# fully_fused_projection backward
################################################################


def _wave_size() -> int:
    """Lanes per wave of the GPU; the build switches default to on for 32."""
    from gsplat.cuda.build import rocm_warp_size_for_arch

    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return rocm_warp_size_for_arch(arch) if arch else 64


def _projection_scene(N: int, C: int, batch_dims: Tuple[int, ...]):
    """Gaussians in front of C cameras that look down +z from slightly different
    poses; roughly a third of the (camera, Gaussian) pairs are off screen."""
    gen = torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.rand(*shape, generator=gen)

    means = torch.stack(
        [rand(N) * 4.0 - 2.0, rand(N) * 4.0 - 2.0, rand(N) * 4.0 + 3.0], dim=-1
    )
    means[0] = torch.tensor([0.0, 0.0, 5.0])  # on screen in every camera
    if N >= 4:
        means[1] = torch.tensor([0.0, 0.0, -5.0])  # behind every camera
    quats = torch.nn.functional.normalize(torch.randn(N, 4, generator=gen), dim=-1)
    scales = torch.exp(rand(N, 3) * 2.0 - 3.0)

    viewmats = []
    for i in range(C):
        angle = torch.tensor(0.15 * (i - (C - 1) / 2))
        vm = torch.eye(4)
        vm[0, 0], vm[0, 2] = angle.cos(), angle.sin()
        vm[2, 0], vm[2, 2] = -angle.sin(), angle.cos()
        vm[:3, 3] = torch.tensor([0.4 * i, -0.1 * i, 0.05 * i])
        viewmats.append(vm)
    viewmats = torch.stack(viewmats)
    Ks = torch.tensor([[300.0, 0.0, 128.0], [0.0, 300.0, 128.0], [0.0, 0.0, 1.0]])
    Ks = Ks.expand(C, 3, 3)

    if batch_dims:
        n_batch = math.prod(batch_dims)
        shift = torch.randn(n_batch, 1, 3, generator=gen) * 0.05
        means = (means[None] + shift).reshape(*batch_dims, N, 3)
        quats = quats.expand(*batch_dims, N, 4)
        scales = scales.expand(*batch_dims, N, 3)
        viewmats = viewmats.expand(*batch_dims, C, 4, 4)
        Ks = Ks.expand(*batch_dims, C, 3, 3)
    return tuple(
        t.contiguous().to(device) for t in (means, quats, scales, viewmats, Ks)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("use_covars", [False, True], ids=["quat-scale", "covars"])
@pytest.mark.parametrize("batch_dims", [(), (2,)])
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.parametrize("C", [1, 3])
@pytest.mark.parametrize("N", [1, 20, 31, 32, 33, 257, 5000])
def test_projection_backward_reference(
    request, N: int, C: int, packed: bool, batch_dims: Tuple[int, ...], use_covars: bool
):
    """Per-Gaussian projection gradients against a float64 PyTorch reference.

    Gaussian counts around the wave sizes, one camera (every gradient has one
    writer) and several (the cameras of a Gaussian are summed), and Gaussians
    that are culled everywhere (their gradient is never written and has to be
    zero).
    """
    if batch_dims and N < 64 and _wave_size() == 64:
        # GSPLAT_PROJ_BWD_DIRECT_WRITE is off by default for wave64 targets.
        request.applymarker(
            pytest.mark.xfail(
                strict=False,
                reason="the stock write-out sums the lanes of a wave by Gaussian index "
                "alone: with batch dimensions and fewer Gaussians than a wave holds, "
                "the gradients of different batch elements are added together",
            )
        )
    from gsplat.cuda._torch_impl import (
        _fully_fused_projection,
        _quat_scale_to_covar_preci,
    )
    from gsplat.cuda._wrapper import fully_fused_projection, quat_scale_to_covar_preci

    width = height = 256
    means, quats, scales, viewmats, Ks = _projection_scene(N, C, batch_dims)

    # fp32 leaves for the kernels, fp64 copies of the same values for the reference.
    means = means.requires_grad_(True)
    means64 = means.detach().double().requires_grad_(True)
    if use_covars:
        covars, _ = quat_scale_to_covar_preci(quats, scales, True, False, triu=True)
        covars = covars.detach().contiguous().requires_grad_(True)  # [..., N, 6]
        covars64 = covars.detach().double().requires_grad_(True)
        triu = torch.tensor([[0, 1, 2], [1, 3, 4], [2, 4, 5]], device=device)
        covars64_full = covars64[..., triu]  # [..., N, 3, 3]
        leaves = {"means": (means, means64), "covars": (covars, covars64)}
        proj = fully_fused_projection(
            means, covars, None, None, viewmats, Ks, width, height, packed=packed
        )
    else:
        quats = quats.requires_grad_(True)
        scales = scales.requires_grad_(True)
        quats64 = quats.detach().double().requires_grad_(True)
        scales64 = scales.detach().double().requires_grad_(True)
        covars64_full, _ = _quat_scale_to_covar_preci(
            quats64, scales64, True, False, triu=False
        )
        leaves = {
            "means": (means, means64),
            "quats": (quats, quats64),
            "scales": (scales, scales64),
        }
        proj = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, width, height, packed=packed
        )
    _, ref_means2d, ref_depths, ref_conics, _ = _fully_fused_projection(
        means64, covars64_full, viewmats.double(), Ks.double(), width, height
    )

    # Elements the kernel kept, as an index into the [..., C, N] reference.
    radii, means2d, depths, conics = proj[-5:-1]
    if packed:
        batch_ids, camera_ids, gaussian_ids = proj[0], proj[1], proj[2]
        outputs = (means2d, depths, conics)
    else:
        kept = (radii > 0).all(dim=-1).reshape(-1, C, N)
        batch_ids, camera_ids, gaussian_ids = torch.nonzero(kept, as_tuple=True)
        outputs = tuple(
            t.reshape(-1, C, N, *t.shape[len(batch_dims) + 2 :])[
                batch_ids, camera_ids, gaussian_ids
            ]
            for t in (means2d, depths, conics)
        )
    assert batch_ids.numel() > 0, "nothing on screen"
    ref_outputs = tuple(
        t.reshape(-1, C, N, *t.shape[len(batch_dims) + 2 :])[
            batch_ids, camera_ids, gaussian_ids
        ]
        for t in (ref_means2d, ref_depths, ref_conics)
    )
    for name, out, ref in zip(("means2d", "depths", "conics"), outputs, ref_outputs):
        torch.testing.assert_close(
            out.double(), ref, rtol=1e-4, atol=1e-4, msg=lambda m: f"{name}: {m}"
        )

    gen = torch.Generator().manual_seed(11)
    cotangents = [
        torch.randn(*t.shape, generator=gen, dtype=torch.float64).to(device)
        for t in ref_outputs
    ]
    grads = torch.autograd.grad(
        sum((t * c.float()).sum() for t, c in zip(outputs, cotangents)),
        [fp32 for fp32, _ in leaves.values()],
    )
    ref_grads = torch.autograd.grad(
        sum((t * c).sum() for t, c in zip(ref_outputs, cotangents)),
        [fp64 for _, fp64 in leaves.values()],
    )

    # Gaussians of a batch element that no camera kept.
    written = torch.zeros(math.prod(batch_dims), N, dtype=torch.bool, device=device)
    written[batch_ids, gaussian_ids] = True
    for name, grad, ref in zip(leaves, grads, ref_grads):
        assert torch.isfinite(grad).all(), name
        scale = ref.abs().max()
        assert scale > 0, name
        # The kernels evaluate in fp32: allow rounding at the scale of the
        # largest gradient, far below a missing or doubled camera term.
        error = (grad.double() - ref).abs().max() / scale
        assert error < 2e-3, f"v_{name}: error {error:.3e} of the largest gradient"
        rows = grad.reshape(-1, N, grad.shape[-1])
        assert (rows[~written] == 0).all(), f"v_{name}: culled Gaussians not zero"


################################################################
# rasterize_to_pixels forward
################################################################


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_3dgs(), reason="3DGS support isn't built in")
@pytest.mark.parametrize("channels", [1, 3, 64, 65])
@pytest.mark.parametrize("batches", [0.0, 1.0, 2.0], ids=["b0", "b1", "b2"])
@pytest.mark.parametrize("extra", [-1, 0, 1])
@pytest.mark.parametrize("tile_size", [4, 8, 16])
def test_rasterize_forward_batch_boundaries(
    tile_size: int, extra: int, batches: float, channels: int
):
    """A stack of identical Gaussians on one pixel against the closed form.

    The number of Gaussians in the tile is a multiple of the kernel's
    shared-memory batch, plus or minus one, so the first and the last entry of
    a batch and a partially filled batch are all blended.
    """
    from gsplat.cuda._wrapper import (
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels,
    )

    n = int(batches * FWD_BATCH_SIZE[tile_size]) + extra
    if n < 1:
        pytest.skip("no Gaussians")

    torch.manual_seed(42)
    width = height = 64
    tile_width = tile_height = math.ceil(width / tile_size)
    cx, cy = 37, 21  # pixel under the Gaussians, inside a tile for every tile size
    opacity = 0.01  # low enough that 2 * 256 + 1 layers do not saturate the pixel

    means2d = torch.tensor([cx + 0.5, cy + 0.5], device=device).expand(1, n, 2)
    conics = torch.tensor([1.0, 0.0, 1.0], device=device).expand(1, n, 3)
    radii = torch.full((1, n, 2), 3, dtype=torch.int32, device=device)
    depths = 1.0 + 1e-3 * torch.arange(n, device=device)[None]  # drawn in index order
    opacities = torch.full((1, n), opacity, device=device)
    colors = torch.rand(1, n, channels, device=device)

    _, isect_ids, flatten_ids = isect_tiles(
        means2d.contiguous(), radii, depths, tile_size, tile_width, tile_height
    )
    isect_offsets = isect_offset_encode(isect_ids, 1, tile_width, tile_height)
    isect_offsets = isect_offsets.reshape(1, tile_height, tile_width)
    render, alphas = rasterize_to_pixels(
        means2d.contiguous(),
        conics.contiguous(),
        colors,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
    )
    assert render.shape == (1, height, width, channels)

    # Closed form in float64 on the 5x5 pixels around the Gaussians.
    ys, xs = torch.meshgrid(
        torch.arange(cy - 2, cy + 3), torch.arange(cx - 2, cx + 3), indexing="ij"
    )
    sigma = 0.5 * ((xs - cx) ** 2 + (ys - cy) ** 2).double()
    alpha = opacity * torch.exp(-sigma)  # [5, 5]
    alpha = torch.where(alpha < 1.0 / 255.0, torch.zeros_like(alpha), alpha)
    weights = alpha[..., None] * (1.0 - alpha[..., None]) ** torch.arange(n).double()
    expected = torch.einsum("yxn,nc->yxc", weights, colors[0].double().cpu())
    expected_alpha = 1.0 - (1.0 - alpha) ** n
    assert expected_alpha[2, 2] > 0 and expected_alpha[0, 0] == 0

    window = (0, slice(cy - 2, cy + 3), slice(cx - 2, cx + 3))
    torch.testing.assert_close(
        render[window].double().cpu(), expected, rtol=1e-4, atol=1e-5
    )
    torch.testing.assert_close(
        alphas[window][..., 0].double().cpu(), expected_alpha, rtol=1e-4, atol=1e-5
    )
    # Tiles the Gaussians do not reach stay empty.
    assert (render[0, :8, :8] == 0).all() and (alphas[0, :8, :8] == 0).all()


@pytest.fixture
def test_data():
    (
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
    ) = load_test_data(
        device=device,
        data_path=os.path.join(os.path.dirname(__file__), "../assets/test_garden.npz"),
    )
    return {
        "means": means,  # [N, 3]
        "quats": quats,  # [N, 4]
        "scales": scales,  # [N, 3]
        "opacities": opacities,  # [N]
        "viewmats": viewmats,  # [C, 4, 4]
        "Ks": Ks,  # [C, 3, 3]
        "width": width,
        "height": height,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_3dgs(), reason="3DGS support isn't built in")
@pytest.mark.parametrize("with_backgrounds", [False, True], ids=["nobg", "bg"])
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.parametrize("tile_size", [8, 16])
def test_rasterize_forward_channel_counts_agree(
    test_data, tile_size: int, packed: bool, with_backgrounds: bool
):
    """Rendering a prefix of the channels gives the prefix of the render.

    Each channel is blended independently, so the result of a channel does not
    depend on how many channels are rendered with it. 65 channels use the
    stock batch layout on every build, 64 and fewer the float4 layout where it
    is enabled.
    """
    from gsplat.cuda._wrapper import (
        fully_fused_projection,
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels,
    )

    torch.manual_seed(42)
    width, height = test_data["width"], test_data["height"]
    viewmats, Ks = test_data["viewmats"], test_data["Ks"]
    N, C = test_data["means"].shape[0], viewmats.shape[0]
    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)

    proj = fully_fused_projection(
        test_data["means"],
        None,
        test_data["quats"],
        test_data["scales"] * 0.1,
        viewmats,
        Ks,
        width,
        height,
        packed=packed,
    )
    radii, means2d, depths, conics = proj[-5:-1]
    if packed:
        camera_ids, gaussian_ids = proj[1], proj[2]
        opacities = test_data["opacities"][gaussian_ids]
        _, isect_ids, flatten_ids = isect_tiles(
            means2d,
            radii,
            depths,
            tile_size,
            tile_width,
            tile_height,
            packed=True,
            n_images=C,
            image_ids=camera_ids,
            gaussian_ids=gaussian_ids,
        )
        rows = (means2d.shape[0],)
    else:
        opacities = test_data["opacities"].expand(C, N).contiguous()
        _, isect_ids, flatten_ids = isect_tiles(
            means2d, radii, depths, tile_size, tile_width, tile_height
        )
        rows = (C, N)
    isect_offsets = isect_offset_encode(isect_ids, C, tile_width, tile_height)
    assert flatten_ids.numel() > 0

    colors = torch.rand(*rows, 65, device=device)
    backgrounds = torch.rand(C, 65, device=device) if with_backgrounds else None

    def render(channels: int):
        return rasterize_to_pixels(
            means2d,
            conics,
            colors[..., :channels].contiguous(),
            opacities,
            width,
            height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=(
                backgrounds[..., :channels].contiguous() if with_backgrounds else None
            ),
            packed=packed,
        )

    render_all, alphas_all = render(65)
    assert alphas_all.max() > 0.5  # the scene is actually drawn
    for channels in (1, 3, 32, 64):
        render_prefix, alphas_prefix = render(channels)
        torch.testing.assert_close(
            render_prefix, render_all[..., :channels], rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(alphas_prefix, alphas_all, rtol=0, atol=0)
