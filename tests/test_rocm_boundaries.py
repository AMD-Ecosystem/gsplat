"""Boundary-size inputs for the 2DGS rasterizer and the tile-offset encoder.

Cases the regular tests do not reach: images whose size is not a multiple of
the tile size (partially filled last row/column of tiles), a 2DGS render with
no Gaussians at all, and ``isect_offset_encode`` with zero or one intersection.
They are checked against the PyTorch references.

Only run on ROCm, which is where they have been validated.

Usage:
```bash
pytest tests/test_rocm_boundaries.py -v
```
"""

import math

import pytest
import torch
from typing_extensions import Tuple
import gsplat
from gsplat.cuda._backend import _C

if _C is None:
    pytest.skip("gsplat CUDA extension not available", allow_module_level=True)

if not torch.version.hip:
    pytest.skip("validated on the ROCm kernels only", allow_module_level=True)

device = torch.device("cuda:0")


def expand(data: dict, batch_dims: Tuple[int, ...]):
    # append multiple batch dimensions to the front of the tensor
    # eg. x.shape = [N, 3], batch_dims = (1, 2), return shape is [1, 2, N, 3]
    # eg. x.shape = [N, 3], batch_dims = (), return shape is [N, 3]
    ret = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor) and len(batch_dims) > 0:
            new_shape = batch_dims + v.shape
            ret[k] = v.expand(new_shape)
        else:
            ret[k] = v
    return ret


@pytest.fixture
def test_data():
    C = 3
    N = 1000
    means = torch.randn(N, 3, device=device)
    quats = torch.randn(N, 4, device=device)
    quats = torch.nn.functional.normalize(quats, dim=-1)
    scales = torch.ones(N, 3, device=device)
    scales[..., :2] *= 0.1
    opacities = torch.rand(C, N, device=device) * 0.5
    colors = torch.rand(C, N, 3, device=device)
    viewmats = torch.broadcast_to(torch.eye(4, device=device), (C, 4, 4))
    # W, H = 24, 20
    W, H = 640, 480
    fx, fy, cx, cy = W, W, W // 2, H // 2
    Ks = torch.broadcast_to(
        torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device),
        (C, 3, 3),
    )
    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "viewmats": viewmats,
        "Ks": Ks,
        "width": W,
        "height": H,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_2dgs(), reason="2DGS support wasn't built")
@pytest.mark.parametrize("width, height", [(641, 481), (37, 19)])
@pytest.mark.parametrize("batch_dims", [(), (2,)])
def test_rasterize_to_pixels_2dgs_partial_tiles(
    test_data, width: int, height: int, batch_dims: Tuple[int, ...]
):
    """Backward pass on image sizes that are not exact multiples of tile_size.

    The last row/column of tiles is only partially filled, so the kernel must
    clamp its pixel loop to the image extent: dropping the partial tiles, or
    accumulating gradients for the out-of-image pixels of those tiles, both show
    up as a mismatch against the pure-Pytorch reference.
    """
    from gsplat.cuda._torch_impl_2dgs import _rasterize_to_pixels_2dgs
    from gsplat.cuda._wrapper import (
        fully_fused_projection_2dgs,
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels_2dgs,
    )

    torch.manual_seed(42)

    tile_size = 16
    assert width % tile_size != 0 and height % tile_size != 0

    channels = 3
    N = test_data["means"].shape[-2]
    C = test_data["viewmats"].shape[-3]
    I = math.prod(batch_dims) * C

    # rebuild the intrinsics for the boundary-shaped image
    fx, fy, cx, cy = width, width, width // 2, height // 2
    test_data.update(
        {
            "colors": torch.rand(C, N, channels, device=device),
            "Ks": torch.broadcast_to(
                torch.tensor(
                    [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device
                ),
                (C, 3, 3),
            ),
        }
    )

    test_data = expand(test_data, batch_dims)
    Ks = test_data["Ks"]
    viewmats = test_data["viewmats"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    means = test_data["means"]
    opacities = test_data["opacities"]
    colors = test_data["colors"]

    radii, means2d, depths, ray_transforms, normals = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    colors = torch.cat([colors, depths[..., None]], dim=-1)
    backgrounds = torch.zeros(batch_dims + (C, channels + 1), device=device)

    # Identify intersecting tiles: the last tile row/column is partially filled
    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))
    assert tile_width * tile_size > width and tile_height * tile_size > height
    _, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height
    )
    isect_offsets = isect_offset_encode(isect_ids, I, tile_width, tile_height)
    isect_offsets = isect_offsets.reshape(batch_dims + (C, tile_height, tile_width))
    densify = torch.zeros_like(means2d, device=means2d.device)

    means2d.requires_grad = True
    ray_transforms.requires_grad = True
    colors.requires_grad = True
    opacities.requires_grad = True
    backgrounds.requires_grad = True
    normals.requires_grad = True
    densify.requires_grad = True

    (render_colors, render_alphas, render_normals, _, _,) = rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        opacities,
        normals,
        densify,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        distloss=True,
    )

    _render_colors, _render_alphas, _render_normals = _rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        normals,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
    )

    # the rendered buffers must be exactly the requested (non-tile-multiple) size
    assert render_colors.shape == batch_dims + (C, height, width, channels + 1)
    assert render_alphas.shape == batch_dims + (C, height, width, 1)
    assert render_normals.shape == batch_dims + (C, height, width, 3)

    # weight the boundary pixels (the partially filled tiles) heavily so that a
    # wrong gradient there cannot be averaged away by the interior pixels
    v_render_colors = torch.rand_like(render_colors)
    v_render_alphas = torch.rand_like(render_alphas)
    v_render_normals = torch.rand_like(render_normals)
    for v in (v_render_colors, v_render_alphas, v_render_normals):
        v[..., (height // tile_size) * tile_size :, :, :] *= 10.0
        v[..., :, (width // tile_size) * tile_size :, :] *= 10.0

    (
        v_means2d,
        v_ray_transforms,
        v_colors,
        v_opacities,
        v_backgrounds,
        v_normals,
    ) = torch.autograd.grad(
        (render_colors * v_render_colors).sum()
        + (render_alphas * v_render_alphas).sum()
        + (render_normals * v_render_normals).sum(),
        (means2d, ray_transforms, colors, opacities, backgrounds, normals),
    )

    (
        _v_means2d,
        _v_ray_transforms,
        _v_colors,
        _v_opacities,
        _v_backgrounds,
        _v_normals,
    ) = torch.autograd.grad(
        (_render_colors * v_render_colors).sum()
        + (_render_alphas * v_render_alphas).sum()
        + (_render_normals * v_render_normals).sum(),
        (means2d, ray_transforms, colors, opacities, backgrounds, normals),
    )

    # assert close forward
    torch.testing.assert_close(render_colors, _render_colors, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(render_alphas, _render_alphas, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(render_normals, _render_normals, atol=1e-3, rtol=1e-3)

    # assert close backward
    torch.testing.assert_close(v_means2d, _v_means2d, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        v_ray_transforms, _v_ray_transforms, rtol=2e-1, atol=5e-2
    )
    torch.testing.assert_close(v_colors, _v_colors, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v_opacities, _v_opacities, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v_backgrounds, _v_backgrounds, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_normals, _v_normals, rtol=1e-3, atol=1e-3)

    # the backward must produce finite gradients everywhere, including for the
    # Gaussians that only touch the partially filled boundary tiles
    for g in (v_means2d, v_ray_transforms, v_colors, v_opacities, v_normals):
        assert torch.isfinite(g).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_2dgs(), reason="2DGS support wasn't built")
@pytest.mark.parametrize("batch_dims", [(), (2,)])
def test_rasterize_to_pixels_2dgs_empty(test_data, batch_dims: Tuple[int, ...]):
    """Forward and backward with zero Gaussians (N=0, no tile intersections).

    The render must be the background, and the backward must neither crash on
    the empty [..., N=0, ...] tensors nor return anything non-finite. The only
    non-trivial gradient, that of the background, has to match the reference.
    """
    from gsplat.cuda._torch_impl_2dgs import _rasterize_to_pixels_2dgs
    from gsplat.cuda._wrapper import (
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels_2dgs,
    )

    torch.manual_seed(42)

    tile_size = 16
    width = test_data["width"]
    height = test_data["height"]
    C = test_data["viewmats"].shape[-3]
    I = math.prod(batch_dims) * C
    N = 0
    channels = 3

    means2d = torch.zeros(batch_dims + (C, N, 2), device=device)
    ray_transforms = torch.zeros(batch_dims + (C, N, 3, 3), device=device)
    colors = torch.zeros(batch_dims + (C, N, channels + 1), device=device)
    opacities = torch.zeros(batch_dims + (C, N), device=device)
    normals = torch.zeros(batch_dims + (C, N, 3), device=device)
    densify = torch.zeros_like(means2d)
    radii = torch.zeros(batch_dims + (C, N, 2), dtype=torch.int32, device=device)
    depths = torch.zeros(batch_dims + (C, N), device=device)
    backgrounds = torch.rand(batch_dims + (C, channels + 1), device=device)

    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))
    _, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height
    )
    isect_offsets = isect_offset_encode(isect_ids, I, tile_width, tile_height)
    isect_offsets = isect_offsets.reshape(batch_dims + (C, tile_height, tile_width))

    # sanity check: there really are no intersections to feed the kernel
    assert flatten_ids.numel() == 0

    means2d.requires_grad = True
    ray_transforms.requires_grad = True
    colors.requires_grad = True
    opacities.requires_grad = True
    backgrounds.requires_grad = True
    normals.requires_grad = True
    densify.requires_grad = True

    (render_colors, render_alphas, render_normals, _, _,) = rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        opacities,
        normals,
        densify,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        distloss=True,
    )

    _render_colors, _render_alphas, _render_normals = _rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        normals,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
    )

    assert torch.isfinite(render_colors).all()
    assert torch.isfinite(render_alphas).all()
    assert torch.isfinite(render_normals).all()
    torch.testing.assert_close(render_colors, _render_colors, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(render_alphas, _render_alphas, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(render_normals, _render_normals, atol=1e-6, rtol=1e-6)

    v_render_colors = torch.rand_like(render_colors)
    v_render_alphas = torch.rand_like(render_alphas)
    v_render_normals = torch.rand_like(render_normals)

    (
        v_means2d,
        v_ray_transforms,
        v_colors,
        v_opacities,
        v_backgrounds,
        v_normals,
    ) = torch.autograd.grad(
        (render_colors * v_render_colors).sum()
        + (render_alphas * v_render_alphas).sum()
        + (render_normals * v_render_normals).sum(),
        (means2d, ray_transforms, colors, opacities, backgrounds, normals),
        allow_unused=True,
    )

    (
        _v_means2d,
        _v_ray_transforms,
        _v_colors,
        _v_opacities,
        _v_backgrounds,
        _v_normals,
    ) = torch.autograd.grad(
        (_render_colors * v_render_colors).sum()
        + (_render_alphas * v_render_alphas).sum()
        + (_render_normals * v_render_normals).sum(),
        (means2d, ray_transforms, colors, opacities, backgrounds, normals),
        allow_unused=True,
    )

    # With N=0 the per-Gaussian tensors may not take part in the graph at all
    # (gradient None); when they do, their gradients are empty.
    for g in (v_means2d, v_ray_transforms, v_colors, v_opacities, v_normals):
        assert g is None or (g.numel() == 0 and torch.isfinite(g).all())
    torch.testing.assert_close(v_backgrounds, _v_backgrounds, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("n_isects", [0, 1])
def test_isect_offset_encode_tiny(n_isects: int):
    """Boundary case of `isect_offset_encode`: 0 or 1 total intersections.

    With n_isects == 0 the kernel is not launched at all and the output must be
    zero-filled; with n_isects == 1 the single thread takes the `idx == 0` and
    the `idx == n_isects - 1` branches simultaneously, so it alone has to fill
    both the leading and the trailing part of the (uninitialized) offsets array.
    """
    from gsplat.cuda._torch_impl import _isect_offset_encode
    from gsplat.cuda._wrapper import isect_offset_encode

    I = 2
    tile_width, tile_height = 5, 3
    n_tiles = tile_width * tile_height
    tile_n_bits = n_tiles.bit_length()

    if n_isects == 0:
        isect_ids = torch.zeros(0, device=device, dtype=torch.int64)
        # every entry of the [I, tile_height, tile_width] output must be zero
        expected = torch.zeros(
            (I, tile_height, tile_width), device=device, dtype=torch.int32
        )
    else:
        # a single intersection on image 1, tile (x=2, y=1), i.e. not the very
        # first nor the very last tile, so that both fill loops do real work.
        image_id, tile_x, tile_y = 1, 2, 1
        tile_id = tile_y * tile_width + tile_x
        depth_bits = 12345  # lower 32 bits carry the depth, they must be ignored
        isect_ids = torch.tensor(
            [(((image_id << tile_n_bits) | tile_id) << 32) | depth_bits],
            device=device,
            dtype=torch.int64,
        )
        # offsets[j] == number of intersections stored before tile j, so it is
        # 0 up to and including the occupied tile and 1 for every tile after it.
        flat_id = image_id * n_tiles + tile_id
        expected = torch.arange(I * n_tiles, device=device, dtype=torch.int32)
        expected = (expected > flat_id).to(torch.int32)
        expected = expected.reshape(I, tile_height, tile_width)

    isect_offsets = isect_offset_encode(isect_ids, I, tile_width, tile_height)
    _isect_offsets = _isect_offset_encode(isect_ids, I, tile_width, tile_height)

    assert isect_offsets.shape == (I, tile_height, tile_width)
    assert (isect_offsets >= 0).all(), isect_offsets
    # The integer width of the offsets is an implementation detail.
    assert torch.equal(isect_offsets.long(), expected.long()), isect_offsets
    assert torch.equal(isect_offsets.long(), _isect_offsets.long()), _isect_offsets
