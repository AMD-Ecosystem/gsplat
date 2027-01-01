"""Dense 3DGS rasterization with ``tile_size=8`` (ROCm only).

``tile_size=8`` selects a dedicated backward kernel on ROCm:

* wave64 GPUs (gfx9xx, MI300-class): ``rasterize_bs64_to_pixels_3dgs_bwd_kernel``
  for every channel count.
* wave32 GPUs (gfx1250, MI455X): ``rasterize_bs32_multitile_to_pixels_3dgs_bwd_kernel``
  for up to ``GSPLAT_BS32_MULTITILE_MAXCDIM`` (16) channels, and the generic
  kernel with two waves per block above that.

The rest of the suite rasterizes with tile sizes 16 and 4, so without this file
none of those kernels would run.

Usage:
```bash
pytest tests/test_rocm_tile8.py -v
```
"""

import math
import os
from typing import Optional, Tuple

import pytest
import torch

import gsplat
from gsplat.cuda._backend import _C

if _C is None:
    pytest.skip("gsplat CUDA extension not available", allow_module_level=True)

if not torch.version.hip:
    pytest.skip(
        "tile_size=8 dense 3DGS rasterization is ROCm only", allow_module_level=True
    )

from gsplat._helper import (
    assert_close_with_boundary_band,
    assert_grad_sparsity,
    load_test_data,
)

device = torch.device("cuda:0")

TILE_SIZE = 8

# Channel counts handled by the dedicated wave32 kernel (<= 16) and, on wave32,
# by the generic kernel (> 16). All of them are in pytest.ini's NUM_CHANNELS.
DEDICATED_CHANNELS = 3
GENERIC_CHANNELS = 21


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


def _expand(x: torch.Tensor, batch_dims: Tuple[int, ...]) -> torch.Tensor:
    return x.expand(batch_dims + x.shape) if batch_dims else x


def _project_and_intersect(
    test_data,
    batch_dims: Tuple[int, ...],
    width: int,
    height: int,
    packed: bool,
):
    """Project the test scene and build the tile_size=8 intersection lists.

    Returns ``(means2d, conics, opacities, isect_offsets, flatten_ids, n_rows)``,
    where ``n_rows`` is the leading shape of the per-Gaussian tensors
    (``batch_dims + (C, N)``, or ``(nnz,)`` when packed).
    """
    from gsplat.cuda._wrapper import (
        fully_fused_projection,
        isect_offset_encode,
        isect_tiles,
        quat_scale_to_covar_preci,
    )

    means = _expand(test_data["means"], batch_dims)
    quats = _expand(test_data["quats"], batch_dims)
    scales = _expand(test_data["scales"], batch_dims) * 0.1
    opacities = _expand(test_data["opacities"], batch_dims)
    viewmats = _expand(test_data["viewmats"], batch_dims)
    Ks = _expand(test_data["Ks"], batch_dims)

    N = means.shape[-2]
    C = viewmats.shape[-3]
    I = math.prod(batch_dims) * C
    tile_width = math.ceil(width / float(TILE_SIZE))
    tile_height = math.ceil(height / float(TILE_SIZE))

    covars, _ = quat_scale_to_covar_preci(quats, scales, compute_preci=False, triu=True)

    if packed:
        (
            batch_ids,
            camera_ids,
            gaussian_ids,
            _indptr,
            radii,
            means2d,
            depths,
            conics,
            _compensations,
        ) = fully_fused_projection(
            means, covars, None, None, viewmats, Ks, width, height, packed=True
        )
        image_ids = batch_ids * C + camera_ids
        opacities = opacities.reshape(-1, N)[batch_ids, gaussian_ids]
        _, isect_ids, flatten_ids = isect_tiles(
            means2d,
            radii,
            depths,
            TILE_SIZE,
            tile_width,
            tile_height,
            packed=True,
            n_images=I,
            image_ids=image_ids,
            gaussian_ids=gaussian_ids,
        )
        n_rows = (means2d.shape[0],)
    else:
        radii, means2d, depths, conics, _compensations = fully_fused_projection(
            means, covars, None, None, viewmats, Ks, width, height
        )
        opacities = torch.broadcast_to(opacities[..., None, :], batch_dims + (C, N))
        _, isect_ids, flatten_ids = isect_tiles(
            means2d, radii, depths, TILE_SIZE, tile_width, tile_height
        )
        n_rows = batch_dims + (C, N)

    isect_offsets = isect_offset_encode(isect_ids, I, tile_width, tile_height)
    isect_offsets = isect_offsets.reshape(batch_dims + (C, tile_height, tile_width))

    return (
        means2d.detach(),
        conics.detach(),
        opacities.detach().contiguous(),
        isect_offsets,
        flatten_ids,
        n_rows,
    )


def _rasterize_and_backward(
    means2d: torch.Tensor,
    conics: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    width: int,
    height: int,
    isect_offsets: torch.Tensor,
    flatten_ids: torch.Tensor,
    backgrounds: Optional[torch.Tensor],
    masks: Optional[torch.Tensor],
    packed: bool,
    absgrad: bool,
    v_render_colors: Optional[torch.Tensor] = None,
    v_render_alphas: Optional[torch.Tensor] = None,
):
    """Forward + backward of the CUDA/HIP rasterizer on fresh leaf tensors."""
    from gsplat.cuda._wrapper import rasterize_to_pixels

    means2d = means2d.clone().requires_grad_(True)
    conics = conics.clone().requires_grad_(True)
    colors = colors.clone().requires_grad_(True)
    opacities = opacities.clone().requires_grad_(True)
    inputs = [means2d, conics, colors, opacities]
    if backgrounds is not None:
        backgrounds = backgrounds.clone().requires_grad_(True)
        inputs.append(backgrounds)

    render_colors, render_alphas = rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        width,
        height,
        TILE_SIZE,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
        packed=packed,
        absgrad=absgrad,
    )
    if v_render_colors is None:
        v_render_colors = torch.randn_like(render_colors)
    if v_render_alphas is None:
        v_render_alphas = torch.randn_like(render_alphas)

    grads = torch.autograd.grad(
        (render_colors * v_render_colors).sum()
        + (render_alphas * v_render_alphas).sum(),
        inputs,
    )
    out = {
        "render_colors": render_colors.detach(),
        "render_alphas": render_alphas.detach(),
        "v_render_colors": v_render_colors,
        "v_render_alphas": v_render_alphas,
        "v_means2d": grads[0],
        "v_conics": grads[1],
        "v_colors": grads[2],
        "v_opacities": grads[3],
    }
    if backgrounds is not None:
        out["v_backgrounds"] = grads[4]
    if absgrad:
        out["absgrad"] = means2d.absgrad.detach()
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_3dgs(), reason="3DGS support isn't built in")
@pytest.mark.parametrize("channels", [1, 3, 8, 32])
@pytest.mark.parametrize("batch_dims", [(), (2,), (1, 2)])
def test_rasterize_to_pixels_tile8(
    test_data, channels: int, batch_dims: Tuple[int, ...]
):
    """tile_size=8 forward and backward against the PyTorch reference.

    Same checks and tolerances as ``test_basic.py::test_rasterize_to_pixels``,
    which covers tile sizes 16 and 4.
    """
    from gsplat.cuda._torch_impl import _rasterize_to_pixels

    torch.manual_seed(42)

    width, height = test_data["width"], test_data["height"]
    (
        means2d,
        conics,
        opacities,
        isect_offsets,
        flatten_ids,
        n_rows,
    ) = _project_and_intersect(test_data, batch_dims, width, height, packed=False)
    colors = torch.rand(n_rows + (channels,), device=device)
    backgrounds = torch.rand(n_rows[:-1] + (channels,), device=device)

    out = _rasterize_and_backward(
        means2d,
        conics,
        colors,
        opacities,
        width,
        height,
        isect_offsets,
        flatten_ids,
        backgrounds,
        None,
        packed=False,
        absgrad=False,
    )

    # Reference forward and backward
    ref_inputs = [
        t.clone().requires_grad_(True)
        for t in (means2d, conics, colors, opacities, backgrounds)
    ]
    _render_colors, _render_alphas = _rasterize_to_pixels(
        ref_inputs[0],
        ref_inputs[1],
        ref_inputs[2],
        ref_inputs[3],
        width,
        height,
        TILE_SIZE,
        isect_offsets,
        flatten_ids,
        backgrounds=ref_inputs[4],
    )
    torch.testing.assert_close(out["render_colors"], _render_colors)
    torch.testing.assert_close(out["render_alphas"], _render_alphas)

    _grads = torch.autograd.grad(
        (_render_colors * out["v_render_colors"]).sum()
        + (_render_alphas * out["v_render_alphas"]).sum(),
        ref_inputs,
    )

    for (name, rtol, atol), vt in zip(
        [
            ("v_means2d", 2.5e-4, 1.6e-3),
            ("v_conics", 1e-5, 1e-3),
            ("v_colors", 1e-5, 1e-3),
            ("v_opacities", 1e-5, 2e-3),
            ("v_backgrounds", 1e-5, 1e-3),
        ],
        _grads,
    ):
        vc = out[name]
        assert not (
            torch.isnan(vc).any() or torch.isinf(vc).any()
        ), f"{name}: CUDA produced NaN/Inf"
        assert_grad_sparsity(vc, vt, min_ratio=0.1, msg=f"{name} sparsity")
        nz_thresh = vt.abs().max().item() * 1e-5
        assert_close_with_boundary_band(
            vc,
            vt,
            boundary_mask=vt.abs() < nz_thresh,
            interior_atol=atol,
            interior_rtol=rtol,
            boundary_max_flip_ratio=1e-3,
            boundary_symmetry_tol=0.5,
            flip_predicate=lambda a, e, _t=nz_thresh: a.abs() > 10 * _t,
            msg=f"{name} backward (rasterize, tile_size=8)",
        )


def _assert_same_gradient(name: str, actual: torch.Tensor, expected: torch.Tensor):
    """Two float32 kernels that sum the same terms in a different order."""
    assert torch.isfinite(actual).all(), f"{name}: NaN/Inf"
    scale = expected.abs().max().item()
    assert scale > 0, f"{name}: reference gradient is all zero"
    # A dropped or duplicated contribution shows up as an error of the order of
    # the gradient itself, several orders of magnitude above these bounds.
    torch.testing.assert_close(
        actual, expected, rtol=1e-3, atol=1e-5 * scale, msg=lambda m: f"{name}: {m}"
    )


def _assert_same_gradient_except_threshold_pixels(
    name: str, actual: torch.Tensor, expected: torch.Tensor
):
    """`_assert_same_gradient` for the gradients of a whole `rasterization()`
    call at two tile sizes, which allows for pixels on the alpha threshold.

    A Gaussian is left out of a pixel when its alpha there is below 1/255. The
    backward kernels of the two tile sizes evaluate alpha with a difference in
    the last bit, so where alpha is within about 1e-6 of the threshold one of
    them keeps the pixel and the other drops it. That changes the gradient of
    that Gaussian by one pixel's contribution (about 1% where it was looked
    at) and the gradients of the Gaussians in front of it in that pixel by
    less. The scene is random (`load_test_data` draws scales, quaternions and
    opacities), and about one such pixel per image is to be expected.

    So: at most 0.01% of the elements may be outside the bounds of
    `_assert_same_gradient`, and none by more than 100 times the absolute and
    the relative bound. A missing or duplicated contribution of the kernel
    would affect every Gaussian of a tile or a wave, not a handful.
    """
    assert torch.isfinite(actual).all(), f"{name}: NaN/Inf"
    scale = expected.abs().max().item()
    assert scale > 0, f"{name}: reference gradient is all zero"
    error = (actual - expected).abs()
    outside = (error > 1e-5 * scale + 1e-3 * expected.abs()).sum().item()
    assert outside <= 1e-4 * expected.numel(), (
        f"{name}: {outside} of {expected.numel()} elements differ by more than "
        f"rtol=1e-3, atol={1e-5 * scale:.3g}"
    )
    torch.testing.assert_close(
        actual, expected, rtol=0.1, atol=1e-3 * scale, msg=lambda m: f"{name}: {m}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_3dgs(), reason="3DGS support isn't built in")
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.parametrize("with_masks", [False, True], ids=["nomask", "masks"])
@pytest.mark.parametrize("with_backgrounds", [False, True], ids=["nobg", "bg"])
@pytest.mark.parametrize("absgrad", [False, True], ids=["grad", "absgrad"])
@pytest.mark.parametrize(
    "batch_dims,crop",
    [
        # One multi-tile block holds 4 tiles. With the test scene the three
        # cases leave 3, 2 and 0 tiles in the last block.
        ((), (0, 0)),
        # Width and height that are not multiples of the tile size.
        ((), (27, 13)),
        ((2,), (27, 13)),
    ],
    ids=["full", "cropped", "batched-cropped"],
)
def test_rasterize_to_pixels_tile8_kernel_paths(
    test_data,
    batch_dims: Tuple[int, ...],
    crop: Tuple[int, int],
    absgrad: bool,
    with_backgrounds: bool,
    with_masks: bool,
    packed: bool,
):
    """The dedicated tile_size=8 backward kernel against the generic one.

    The same scene is rasterized with ``DEDICATED_CHANNELS`` colour channels and
    again with the colours, backgrounds and ``v_render_colors`` zero-padded to
    ``GENERIC_CHANNELS``. The padding channels contribute nothing, so every
    gradient (including ``absgrad``, which the PyTorch reference cannot produce)
    has to agree. On wave32 the two runs take different kernels (multi-tile vs
    generic); on wave64 both use the wave64 kernel, at two channel counts.
    """
    torch.manual_seed(42)

    width = test_data["width"] - crop[0]
    height = test_data["height"] - crop[1]
    (
        means2d,
        conics,
        opacities,
        isect_offsets,
        flatten_ids,
        n_rows,
    ) = _project_and_intersect(test_data, batch_dims, width, height, packed=packed)
    image_dims = isect_offsets.shape[:-2]
    pad = GENERIC_CHANNELS - DEDICATED_CHANNELS

    def zero_pad(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, x.new_zeros(x.shape[:-1] + (pad,))], dim=-1)

    colors = torch.rand(n_rows + (DEDICATED_CHANNELS,), device=device)
    backgrounds = (
        torch.rand(image_dims + (DEDICATED_CHANNELS,), device=device)
        if with_backgrounds
        else None
    )
    masks = (
        (torch.rand(isect_offsets.shape, device=device) > 0.3) if with_masks else None
    )
    v_render_colors = torch.randn(
        image_dims + (height, width, DEDICATED_CHANNELS), device=device
    )
    v_render_alphas = torch.randn(image_dims + (height, width, 1), device=device)

    out = _rasterize_and_backward(
        means2d,
        conics,
        colors,
        opacities,
        width,
        height,
        isect_offsets,
        flatten_ids,
        backgrounds,
        masks,
        packed=packed,
        absgrad=absgrad,
        v_render_colors=v_render_colors,
        v_render_alphas=v_render_alphas,
    )
    ref = _rasterize_and_backward(
        means2d,
        conics,
        zero_pad(colors),
        opacities,
        width,
        height,
        isect_offsets,
        flatten_ids,
        zero_pad(backgrounds) if with_backgrounds else None,
        masks,
        packed=packed,
        absgrad=absgrad,
        v_render_colors=zero_pad(v_render_colors),
        v_render_alphas=v_render_alphas,
    )

    # The forward kernel is the same in both runs.
    torch.testing.assert_close(
        out["render_colors"], ref["render_colors"][..., :DEDICATED_CHANNELS]
    )
    torch.testing.assert_close(out["render_alphas"], ref["render_alphas"])

    names = ["v_means2d", "v_conics", "v_opacities"]
    if absgrad:
        names.append("absgrad")
    for name in names:
        _assert_same_gradient(
            name,
            out[name].reshape((-1,) + out[name].shape[len(n_rows) :]),
            ref[name].reshape((-1,) + ref[name].shape[len(n_rows) :]),
        )
    _assert_same_gradient(
        "v_colors",
        out["v_colors"].reshape(-1, DEDICATED_CHANNELS),
        ref["v_colors"].reshape(-1, GENERIC_CHANNELS)[:, :DEDICATED_CHANNELS],
    )
    if with_backgrounds:
        _assert_same_gradient(
            "v_backgrounds",
            out["v_backgrounds"].reshape(-1, DEDICATED_CHANNELS),
            ref["v_backgrounds"].reshape(-1, GENERIC_CHANNELS)[:, :DEDICATED_CHANNELS],
        )
    if absgrad:
        # absgrad sums |per-pixel gradient|, so it bounds the signed gradient.
        assert (out["absgrad"] >= out["v_means2d"].abs() * (1 - 1e-4) - 1e-6).all()


def test_resolve_tile_size():
    """The default tile size on ROCm: 8 for 3DGS, otherwise unchanged."""
    from gsplat.rendering import _resolve_tile_size

    assert _resolve_tile_size(None, False, 640, 480, device) == TILE_SIZE
    assert _resolve_tile_size(None, False, 1920, 1080, device) == TILE_SIZE
    assert _resolve_tile_size(None, False, 640, 480, torch.device("cuda")) == TILE_SIZE
    # Without a GPU device (`_rasterization()` passes none) it is the stock one.
    assert _resolve_tile_size(None, False, 640, 480) == 16
    assert _resolve_tile_size(None, False, 640, 480, torch.device("cpu")) == 16
    # An explicit tile size is returned as given.
    for tile_size in (4, 8, 16):
        assert _resolve_tile_size(tile_size, False, 640, 480, device) == tile_size
    # The 3DGUT rule (by resolution) is the stock one.
    assert _resolve_tile_size(None, True, 640, 480, device) == 8
    assert _resolve_tile_size(None, True, 1920, 1080, device) == 16


@pytest.mark.parametrize("packed", [False, True])
def test_rasterization_default_tile_size(test_data, packed: bool):
    """`rasterization()` without `tile_size` uses 8 and renders the same image
    and gradients as with `tile_size=16`."""
    torch.manual_seed(42)
    expected = TILE_SIZE
    width, height = test_data["width"], test_data["height"]
    colors = torch.rand(test_data["means"].shape[0], 3, device=device)

    def render(tile_size: Optional[int]):
        leaves = [
            test_data[name].clone().requires_grad_(True)
            for name in ("means", "quats", "scales", "opacities")
        ] + [colors.clone().requires_grad_(True)]
        image, alpha, meta = gsplat.rasterization(
            *leaves,
            test_data["viewmats"],
            test_data["Ks"],
            width,
            height,
            packed=packed,
            **({} if tile_size is None else {"tile_size": tile_size}),
        )
        weights = torch.linspace(0.5, 1.5, image.numel(), device=device)
        ((image * weights.reshape(image.shape)).sum() + alpha.sum()).backward()
        return image.detach(), alpha.detach(), meta, [x.grad for x in leaves]

    image, alpha, meta, grads = render(None)
    assert meta["tile_size"] == expected
    assert meta["tile_width"] == math.ceil(width / expected)
    assert meta["tile_height"] == math.ceil(height / expected)

    image16, alpha16, meta16, grads16 = render(16)
    assert meta16["tile_size"] == 16
    torch.testing.assert_close(image, image16, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(alpha, alpha16, rtol=1e-4, atol=1e-5)
    for name, grad, grad16 in zip(
        ("means", "quats", "scales", "opacities", "colors"), grads, grads16
    ):
        _assert_same_gradient_except_threshold_pixels(name, grad, grad16)


def test_rasterization_torch_default_tile_size(test_data):
    """`_rasterization()` (the PyTorch-autograd version) keeps the default of 16
    and renders the same image as `rasterization()`."""
    pytest.importorskip("nerfacc")
    from gsplat.rendering import _rasterization

    torch.manual_seed(42)
    N = 2000
    args = (
        test_data["means"][:N],
        test_data["quats"][:N],
        test_data["scales"][:N],
        test_data["opacities"][:N],
        torch.rand(N, 3, device=device),
        test_data["viewmats"][:1],
        test_data["Ks"][:1],
        test_data["width"],
        test_data["height"],
    )
    image, alpha, meta = gsplat.rasterization(*args, packed=False)
    assert meta["tile_size"] == TILE_SIZE
    _image, _alpha, _meta = _rasterization(*args)
    assert _meta["tile_size"] == 16
    torch.testing.assert_close(image, _image, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(alpha, _alpha, rtol=1e-4, atol=1e-4)
