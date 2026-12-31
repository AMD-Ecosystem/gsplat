"""`isect_tiles` with Gaussians that cover many tiles.

The regular `test_isect` uses a 40x60 image, where a Gaussian covers at most 12
tiles. On wave32 GPUs (gfx1250 / MI455X) `intersect_tile_kernel` writes the
intersections of a Gaussian with `GSPLAT_ISECT_WAVE_MIN_TILES` (64) tiles or
more with all 32 lanes of its wave instead of with its own lane; these tests
have Gaussians on both sides of that limit in the same wave.

* The bounding-box path is compared entry by entry with a vectorised PyTorch
  reference, in the unsorted order the kernel writes.
* The AccuTile path (conics and opacities given) has no PyTorch reference. It
  is checked for what the rasterizer relies on: every Gaussian's entries sit in
  its own slots, carry its image, depth and index, name each tile at most once,
  and include every tile in which the Gaussian is visible. The result for a
  Gaussian must also not depend on where in the input it is.

Only run on ROCm, which is where they have been validated.

Usage:
```bash
pytest tests/test_rocm_isect.py -v
```
"""

import math

import pytest
import torch
from typing_extensions import Tuple

from gsplat.cuda._backend import _C

if _C is None:
    pytest.skip("gsplat CUDA extension not available", allow_module_level=True)

if not torch.version.hip:
    pytest.skip("validated on the ROCm kernels only", allow_module_level=True)

device = torch.device("cuda:0")

ALPHA_THRESHOLD = 1.0 / 255.0  # Common.h
GAUSSIAN_EXTEND = 3.33  # Common.h


def _depth_bits(depths: torch.Tensor) -> torch.Tensor:
    """The 32-bit depth key: the bit pattern of the depth as float32."""
    return depths.flatten().float().view(torch.int32).long() & 0xFFFFFFFF


def _aabb_reference(means2d, radii, depths, tile_size, tile_width, tile_height):
    """Unsorted output of the bounding-box path, as the kernel lays it out."""
    from gsplat.cuda._torch_impl import _bits_for_count

    N = means2d.shape[-2]
    means = means2d.reshape(-1, 2).float()
    rad = radii.reshape(-1, 2)
    n = means.shape[0]

    tile_means = means / tile_size
    tile_radii = rad.float() / tile_size
    limit = torch.tensor([tile_width, tile_height], device=device)
    tile_min = torch.minimum(
        torch.floor(tile_means - tile_radii).int().clamp(min=0), limit
    )
    tile_max = torch.minimum(
        torch.ceil(tile_means + tile_radii).int().clamp(min=0), limit
    )
    wh = tile_max - tile_min
    tiles_per_gauss = wh.prod(dim=-1) * (rad > 0).all(dim=-1)

    flatten_ids = torch.repeat_interleave(
        torch.arange(n, device=device), tiles_per_gauss.long()
    )
    first = torch.cumsum(tiles_per_gauss.long(), dim=0) - tiles_per_gauss
    k = torch.arange(flatten_ids.numel(), device=device) - first[flatten_ids]
    w = wh[flatten_ids, 0]
    # rows outside, columns inside
    tile_y = tile_min[flatten_ids, 1] + k // w
    tile_x = tile_min[flatten_ids, 0] + k % w
    tile_ids = tile_y * tile_width + tile_x

    tile_n_bits = _bits_for_count(tile_width * tile_height)
    image_ids = flatten_ids // N
    isect_ids = (
        (image_ids << (32 + tile_n_bits))
        | (tile_ids << 32)
        | _depth_bits(depths)[flatten_ids]
    )
    return (
        tiles_per_gauss.int().reshape(depths.shape),
        isect_ids,
        flatten_ids.int(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("tile_size", [8, 16])
@pytest.mark.parametrize("batch_dims", [(), (2,), (1, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_isect_aabb_large(
    dtype: torch.dtype, batch_dims: Tuple[int, ...], tile_size: int
):
    from gsplat.cuda._wrapper import isect_tiles

    torch.manual_seed(42)

    # N is not a multiple of the wave or block size, so the last wave is partial.
    C, N = 3, 1003
    width, height = 400, 296
    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)

    shape = batch_dims + (C, N)
    means2d = torch.rand(*shape, 2, device=device, dtype=dtype) * 1.4 - 0.2
    means2d = means2d * torch.tensor([width, height], device=device, dtype=dtype)
    # Sizes from nothing to the whole image, 1 tile to more than 32 tiles wide.
    radii = (torch.rand(*shape, 2, device=device) ** 3 * width).int()
    radii[..., ::7, :] = 0
    radii[..., 1::50, 0] = 2  # one tile column, many rows
    radii[..., 2::50, 1] = 2  # one tile row, many columns
    radii[..., 3::97, :] = 4 * width  # every tile of the image
    depths = torch.rand(*shape, device=device, dtype=dtype)

    tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height, sort=False
    )
    _tiles_per_gauss, _isect_ids, _flatten_ids = _aabb_reference(
        means2d, radii, depths, tile_size, tile_width, tile_height
    )

    # both sides of the limit are present
    assert (_tiles_per_gauss >= 64).sum() > 100
    assert ((_tiles_per_gauss > 0) & (_tiles_per_gauss < 64)).sum() > 100
    assert _tiles_per_gauss.max() == tile_width * tile_height

    torch.testing.assert_close(tiles_per_gauss, _tiles_per_gauss)
    torch.testing.assert_close(isect_ids, _isect_ids)
    torch.testing.assert_close(flatten_ids, _flatten_ids)


def _accutile_data(C: int, N: int, width: int, height: int):
    """Projected Gaussians of all sizes, some invisible, as [C, N, ...]."""
    means2d = torch.rand(C, N, 2, device=device) * 1.4 - 0.2
    means2d = means2d * torch.tensor([width, height], device=device)

    # covariance = R diag(s^2) R^T, standard deviations from 0.3 px to the image
    s = 0.3 + torch.rand(C, N, 2, device=device) ** 4 * width
    s[:, 5::61, :] = 3.0 * width  # covers every tile
    s[:, 6::61, 0] = 0.3  # thin and long
    theta = torch.rand(C, N, device=device) * math.pi
    cos, sin = torch.cos(theta), torch.sin(theta)
    sxx, syy = s[..., 0] ** 2, s[..., 1] ** 2
    cov_xx = cos * cos * sxx + sin * sin * syy
    cov_xy = cos * sin * (sxx - syy)
    cov_yy = sin * sin * sxx + cos * cos * syy
    det = cov_xx * cov_yy - cov_xy * cov_xy
    conics = torch.stack([cov_yy / det, -cov_xy / det, cov_xx / det], dim=-1)

    radii = torch.ceil(
        GAUSSIAN_EXTEND * torch.sqrt(torch.stack([cov_xx, cov_yy], dim=-1))
    ).int()
    radii[:, ::9, :] = 0  # culled

    opacities = 0.02 + 0.98 * torch.rand(C, N, device=device)
    opacities[:, 4::13] = 0.5 * ALPHA_THRESHOLD  # never visible
    depths = torch.rand(C, N, device=device)
    return means2d, radii, depths, conics, opacities


def _tile_table(tiles_per_gauss, isect_ids, flatten_ids, C, N, n_tiles):
    """Check the layout of an unsorted result; return covered[C * N, n_tiles]."""
    from gsplat.cuda._torch_impl import _bits_for_count

    tile_n_bits = _bits_for_count(n_tiles)
    counts = tiles_per_gauss.flatten().long()
    assert isect_ids.numel() == counts.sum()
    assert flatten_ids.numel() == counts.sum()

    # Gaussian g owns the slots [cum[g - 1], cum[g])
    owner = torch.repeat_interleave(torch.arange(C * N, device=device), counts)
    torch.testing.assert_close(flatten_ids.long(), owner)

    tile_ids = (isect_ids >> 32) & ((1 << tile_n_bits) - 1)
    assert (tile_ids < n_tiles).all()
    torch.testing.assert_close(isect_ids >> (32 + tile_n_bits), owner // N)
    return tile_ids, owner


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("tile_size", [8, 16])
def test_isect_accutile_large(tile_size: int):
    from gsplat.cuda._wrapper import isect_tiles

    torch.manual_seed(42)

    C, N = 2, 1003
    width, height = 320, 232
    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)
    n_tiles = tile_width * tile_height

    means2d, radii, depths, conics, opacities = _accutile_data(C, N, width, height)

    def run(order=None):
        args = [means2d, radii, depths, conics, opacities]
        if order is not None:
            args = [a[:, order] for a in args]
        tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
            args[0],
            args[1],
            args[2],
            tile_size,
            tile_width,
            tile_height,
            sort=False,
            conics=args[3],
            opacities=args[4],
        )
        tile_ids, owner = _tile_table(
            tiles_per_gauss, isect_ids, flatten_ids, C, N, n_tiles
        )
        torch.testing.assert_close(isect_ids & 0xFFFFFFFF, _depth_bits(args[2])[owner])
        return tiles_per_gauss, tile_ids, owner

    tiles_per_gauss, tile_ids, owner = run()

    # both sides of the limit are present
    assert (tiles_per_gauss >= 64).sum() > 100
    assert ((tiles_per_gauss > 0) & (tiles_per_gauss < 64)).sum() > 100
    assert tiles_per_gauss.max() == n_tiles
    # culled and invisible Gaussians have no tiles
    assert (tiles_per_gauss[(radii <= 0).any(dim=-1)] == 0).all()
    assert (tiles_per_gauss[opacities < ALPHA_THRESHOLD] == 0).all()

    # no tile is named twice by the same Gaussian
    covered = torch.zeros(C * N, n_tiles, device=device, dtype=torch.int32)
    covered.index_put_(
        (owner, tile_ids), torch.ones_like(tile_ids, dtype=torch.int32), accumulate=True
    )
    assert covered.max() == 1

    # Every tile with a pixel centre at which the Gaussian is visible is there
    # (with a margin, so that rounding at the rim of the ellipse cannot matter).
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device) + 0.5,
        torch.arange(width, device=device) + 0.5,
        indexing="ij",
    )
    pixel_tile = (ys / tile_size).long() * tile_width + (xs / tile_size).long()
    level = torch.clamp(
        2.0 * torch.log(opacities / ALPHA_THRESHOLD), max=GAUSSIAN_EXTEND**2
    )
    flat_means, flat_conics = means2d.reshape(-1, 2), conics.reshape(-1, 3)
    flat_level = level.flatten()
    flat_valid = (radii > 0).all(dim=-1).flatten()
    for g in range(C * N):
        if not flat_valid[g] or flat_level[g] <= 0:
            continue
        dx, dy = xs - flat_means[g, 0], ys - flat_means[g, 1]
        a, b, c = flat_conics[g]
        q = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy
        needed = torch.zeros(n_tiles, device=device, dtype=torch.bool)
        needed[pixel_tile[q <= 0.98 * flat_level[g]]] = True
        missing = needed & (covered[g] == 0)
        assert not missing.any(), (g, missing.nonzero().flatten().tolist())

    # The same Gaussians in another order: each keeps its tiles, in the same order.
    order = torch.randperm(N, device=device)
    tiles_per_gauss_p, tile_ids_p, owner_p = run(order)
    torch.testing.assert_close(tiles_per_gauss_p, tiles_per_gauss[:, order])
    # position of Gaussian (c, j) of the reordered input in the original input
    original = (torch.arange(C, device=device)[:, None] * N + order[None, :]).flatten()
    counts = tiles_per_gauss.flatten().long()
    first = torch.cumsum(counts, dim=0) - counts
    counts_p = tiles_per_gauss_p.flatten().long()
    first_p = torch.cumsum(counts_p, dim=0) - counts_p
    k = torch.arange(owner_p.numel(), device=device) - first_p[owner_p]
    torch.testing.assert_close(tile_ids_p, tile_ids[first[original[owner_p]] + k])
