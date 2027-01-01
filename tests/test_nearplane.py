"""Near-plane culling through packed projection, tile intersection and
rasterization, with a gradient check (ROCm only).

Gaussians in front of one camera go through
``fully_fused_projection(packed=True)`` -> ``isect_tiles`` ->
``isect_offset_encode`` -> ``rasterize_to_pixels`` with the depth appended to
the colours.

* The forward and backward tests use four Gaussians, one of which is on screen.
  ``BASELINE_MEANS_GRAD_NORM`` is the gradient norm this scene had on the
  gsplat 1.5.3 ROCm port; it is kept as a regression value across versions.
* The reference test uses 32 Gaussians around the image centre and compares
  the render and the gradients against the PyTorch implementations in
  ``gsplat/cuda/_torch_impl.py``, once with the near plane in front of every
  Gaussian and once with a near plane that culls the nearest half.

Usage:
```bash
pytest tests/test_nearplane.py -v
```
"""

import math

import pytest
import torch

from gsplat.cuda._backend import _C

if _C is None:
    pytest.skip("gsplat CUDA extension not available", allow_module_level=True)

if not torch.version.hip:
    pytest.skip(
        "the baseline of this test was recorded on ROCm", allow_module_level=True
    )

from gsplat.cuda._wrapper import (
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels,
)

device = torch.device("cuda:0")

# Input shapes and scalar arguments; the data is created with a fixed seed.
NEARPLANE_N = 4
NEARPLANE_C = 1
NEARPLANE_WIDTH = 32
NEARPLANE_HEIGHT = 32
NEARPLANE_NEAR = 0.1
NEARPLANE_SEED = 42

TILE_SIZE = 16
EPS2D = 0.3
FAR_PLANE = 1e10

# means.grad.norm() of test_nearplane_rasterization_backward, recorded on the
# gsplat 1.5.3 ROCm port. Update it if the implementation changes on purpose.
BASELINE_MEANS_GRAD_NORM = 7.45689058303833

GRAD_NAMES = ("means", "quats", "scales", "opacities", "colors")


def _rasterization(
    means, quats, scales, opacities, colors, viewmats, Ks, width, height, near_plane
):
    """Packed projection, tile intersection and rasterization with the kernels.

    Returns the render [C, H, W, channels + 1] (the last channel is the depth),
    the alphas [C, H, W, 1] and the indices of the Gaussians that were kept.
    """
    C = viewmats.shape[0]

    (
        _batch_ids,
        camera_ids,
        gaussian_ids,
        _indptr,
        radii,
        means2d,
        depths,
        conics,
        _compensations,
    ) = fully_fused_projection(
        means,
        None,
        quats,
        scales,
        viewmats,
        Ks,
        width,
        height,
        eps2d=EPS2D,
        near_plane=near_plane,
        far_plane=FAR_PLANE,
        radius_clip=0.0,
        packed=True,
        sparse_grad=False,
        calc_compensations=False,
        camera_model="pinhole",
        opacities=None,
    )
    opacities = opacities[gaussian_ids]
    colors = colors[gaussian_ids]
    colors = torch.cat((colors, depths[..., None]), dim=-1)

    tile_width = math.ceil(width / float(TILE_SIZE))
    tile_height = math.ceil(height / float(TILE_SIZE))

    _tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        TILE_SIZE,
        tile_width,
        tile_height,
        sort=True,
        packed=True,
        n_images=C,
        image_ids=camera_ids,
        gaussian_ids=gaussian_ids,
    )
    isect_offsets = isect_offset_encode(isect_ids, C, tile_width, tile_height)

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
        backgrounds=None,
        masks=None,
        packed=True,
        absgrad=False,
    )
    return render_colors, render_alphas, gaussian_ids


def _rasterization_reference(
    means, quats, scales, opacities, colors, viewmats, Ks, width, height, near_plane
):
    """The same pipeline with the PyTorch implementations (dense layout)."""
    from gsplat.cuda._torch_impl import (
        _fully_fused_projection,
        _isect_offset_encode,
        _isect_tiles,
        _quat_scale_to_covar_preci,
        _rasterize_to_pixels,
    )

    C = viewmats.shape[0]
    covars, _ = _quat_scale_to_covar_preci(quats, scales, triu=False)
    radii, means2d, depths, conics, _ = _fully_fused_projection(
        means,
        covars,
        viewmats,
        Ks,
        width,
        height,
        eps2d=EPS2D,
        near_plane=near_plane,
        far_plane=FAR_PLANE,
    )
    colors = torch.cat((colors[None].expand(C, -1, -1), depths[..., None]), dim=-1)
    opacities = opacities[None].expand(C, -1)

    tile_width = math.ceil(width / float(TILE_SIZE))
    tile_height = math.ceil(height / float(TILE_SIZE))
    _, isect_ids, flatten_ids = _isect_tiles(
        means2d, radii, depths, TILE_SIZE, tile_width, tile_height, sort=True
    )
    isect_offsets = _isect_offset_encode(isect_ids, C, tile_width, tile_height)
    return _rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        width,
        height,
        TILE_SIZE,
        isect_offsets,
        flatten_ids,
    )


def _make_inputs(N: int = NEARPLANE_N, xy_scale: float = 1.0):
    """Synthetic inputs for near-plane rasterization (fixed seed).

    With the defaults this is the scene of the recorded baseline; a smaller
    `xy_scale` moves the Gaussians towards the optical axis, i.e. on screen.
    """
    torch.manual_seed(NEARPLANE_SEED)
    C = NEARPLANE_C
    means = torch.randn(N, 3, device=device) * 0.3
    means[:, :2] *= xy_scale
    means[:, 2] = means[:, 2].abs() + 1.0  # in front of the camera
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(N, 4).clone()
    scales = torch.rand(N, 3, device=device).abs() * 0.1 + 0.01
    opacities = torch.sigmoid(torch.randn(N, device=device))
    colors = torch.sigmoid(torch.randn(N, 4, device=device))

    # Single-camera view and intrinsics
    viewmats = torch.eye(4, device=device).unsqueeze(0).expand(C, 4, 4).clone()
    Ks = torch.eye(3, device=device).unsqueeze(0).expand(C, 3, 3).clone()
    Ks[:, 0, 0] = 300.0
    Ks[:, 1, 1] = 300.0
    Ks[:, 0, 2] = NEARPLANE_WIDTH / 2.0
    Ks[:, 1, 2] = NEARPLANE_HEIGHT / 2.0

    return {
        "means": means.requires_grad_(True),
        "quats": quats.requires_grad_(True),
        "scales": scales.requires_grad_(True),
        "opacities": opacities.requires_grad_(True),
        "colors": colors.requires_grad_(True),
        "viewmats": viewmats,
        "Ks": Ks,
        "width": NEARPLANE_WIDTH,
        "height": NEARPLANE_HEIGHT,
        "near_plane": NEARPLANE_NEAR,
    }


@pytest.fixture
def nearplane_inputs():
    return _make_inputs()


def _culling_near_plane(inputs) -> float:
    """A near plane halfway between the two middle depths: it culls the nearest
    half of the Gaussians (the view matrix is the identity)."""
    z = inputs["means"].detach()[:, 2].sort().values
    mid = z.numel() // 2
    return 0.5 * (z[mid - 1] + z[mid]).item()


def _gradients(inputs, render_colors):
    """Gradients of the loss of the original test: 0.01 on every element of the
    render, in the channel-first layout."""
    permuted = render_colors.permute(0, 3, 1, 2)
    grads = torch.autograd.grad(
        (permuted * 0.01).sum(),
        [inputs[name] for name in GRAD_NAMES],
        allow_unused=True,
    )
    return {
        name: torch.zeros_like(inputs[name]) if grad is None else grad
        for name, grad in zip(GRAD_NAMES, grads)
    }


def test_nearplane_rasterization_forward(nearplane_inputs):
    """Packed projection + rasterization runs and returns the expected shape."""
    render_colors, render_alphas, gaussian_ids = _rasterization(**nearplane_inputs)
    C, H, W = NEARPLANE_C, NEARPLANE_HEIGHT, NEARPLANE_WIDTH
    # 4 colour channels and the depth
    assert render_colors.shape == (C, H, W, 5)
    assert render_alphas.shape == (C, H, W, 1)
    assert torch.isfinite(render_colors).all()
    assert torch.isfinite(render_alphas).all()
    # Something is on screen, and nothing in front of the near plane is drawn.
    assert render_alphas.max() > 0
    assert len(gaussian_ids) > 0


# The reference test: 32 Gaussians, most of them on screen.
REFERENCE_N = 32
REFERENCE_XY_SCALE = 0.1


def test_nearplane_rasterization_backward(nearplane_inputs):
    """Backward through near-plane rasterization: finite gradients and the
    recorded gradient norm."""
    inp = nearplane_inputs
    means = inp["means"]
    render_colors, _, _ = _rasterization(**inp)
    # Dummy upstream gradient, in the channel-first layout
    permuted = render_colors.permute(0, 3, 1, 2)
    grad = torch.ones_like(permuted, device=permuted.device) * 0.01
    permuted.backward(grad)
    assert means.grad is not None
    assert torch.isfinite(means.grad).all()
    computed_norm = means.grad.norm().item()
    assert computed_norm > 0
    assert computed_norm == pytest.approx(
        BASELINE_MEANS_GRAD_NORM,
        rel=1e-5,
        abs=1e-5,
    ), (
        f"means.grad.norm() {computed_norm} does not match baseline "
        f"{BASELINE_MEANS_GRAD_NORM}; update BASELINE_MEANS_GRAD_NORM if the "
        "implementation changed intentionally."
    )


@pytest.mark.parametrize("culling", [False, True], ids=["all-kept", "half-culled"])
def test_nearplane_rasterization_reference(culling: bool):
    """Render and gradients against the PyTorch implementations, with the near
    plane in front of every Gaussian and with one that culls the nearest half."""
    pytest.importorskip("nerfacc")
    inp = _make_inputs(REFERENCE_N, REFERENCE_XY_SCALE)
    full_alphas, full_ids = _rasterization(**inp)[1:]
    if culling:
        inp["near_plane"] = _culling_near_plane(inp)
    depths = inp["means"].detach()[:, 2]
    culled = depths <= inp["near_plane"]
    assert culled.sum() == (REFERENCE_N // 2 if culling else 0)

    render_colors, render_alphas, gaussian_ids = _rasterization(**inp)
    # The packed projection returns the on-screen Gaussians behind the near
    # plane and no others.
    assert len(gaussian_ids) > 0
    assert not culled[gaussian_ids].any()
    assert torch.equal(gaussian_ids, full_ids[~culled[full_ids]])
    grads = _gradients(inp, render_colors)

    _render_colors, _render_alphas = _rasterization_reference(**inp)
    _grads = _gradients(inp, _render_colors)

    torch.testing.assert_close(render_colors, _render_colors, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(render_alphas, _render_alphas, rtol=1e-4, atol=1e-4)
    for name in GRAD_NAMES:
        assert torch.isfinite(grads[name]).all(), name
        torch.testing.assert_close(
            grads[name],
            _grads[name],
            rtol=1e-3,
            atol=1e-4,
            msg=lambda m: f"{name}: {m}",
        )
        # A culled Gaussian gets no gradient at all.
        assert (grads[name][culled] == 0).all(), name
    if culling:
        # Some of the culled Gaussians were on screen: the image has changed.
        assert culled[full_ids].any()
        assert render_alphas.sum() < full_alphas.sum()
