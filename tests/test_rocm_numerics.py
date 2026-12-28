"""Degenerate inputs that must not produce Inf/NaN (ROCm only).

The ROCm kernels guard a few reciprocals that the upstream CUDA kernels leave
unguarded, and this module pins that behaviour down:

* ``persp_proj`` / ``persp_proj_vjp`` keep ``|z| >= 1e-4`` before dividing by
  the depth (``safe_depth`` in ``Utils.cuh``). The forward and the VJP use the
  same clamp, and the PyTorch reference ``_persp_proj`` mirrors it on ROCm.
* The spherical-harmonics kernels normalise the view direction; a Gaussian on
  the camera centre has a zero-length direction.
* The world-space (eval3d) rasterizer divides by the Gaussian scales; the UT
  projection has to keep zero-scale Gaussians away from it.

Usage:
```bash
pytest tests/test_rocm_numerics.py -v
```
"""

import os
from typing import Tuple

import pytest
import torch

import gsplat
from gsplat.cuda._backend import _C

if _C is None:
    pytest.skip("gsplat CUDA extension not available", allow_module_level=True)

if not torch.version.hip:
    pytest.skip(
        "these guards are specific to the ROCm kernels", allow_module_level=True
    )

from gsplat._helper import load_test_data

device = torch.device("cuda:0")

# Depth floor of safe_depth() in gsplat/cuda/include/Utils.cuh.
MIN_DEPTH = 1e-4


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
        "colors": colors,  # [C, N, 3]
        "viewmats": viewmats,  # [C, 4, 4]
        "Ks": Ks,  # [C, 3, 3]
        "width": width,
        "height": height,
    }


def _camera_space(test_data) -> Tuple[torch.Tensor, torch.Tensor]:
    from gsplat.cuda._torch_impl import _world_to_cam
    from gsplat.cuda._wrapper import quat_scale_to_covar_preci

    covars, _ = quat_scale_to_covar_preci(test_data["quats"], test_data["scales"])
    means, covars = _world_to_cam(test_data["means"], covars, test_data["viewmats"])
    return means.detach().clone(), covars.detach().clone()  # [C, N, 3], [C, N, 3, 3]


def _assert_close_relative(name: str, actual: torch.Tensor, expected: torch.Tensor):
    """Relative to the largest reference value.

    Behind the depth clamp the values scale with powers of ``1 / MIN_DEPTH``,
    so an absolute tolerance has no meaning there.
    """
    assert torch.isfinite(actual).all(), f"{name}: NaN/Inf"
    assert torch.isfinite(expected).all(), f"{name}: reference has NaN/Inf"
    scale = expected.abs().max().item()
    assert scale > 0, f"{name}: reference is all zero"
    error = (actual - expected).abs().max().item()
    assert error <= 1e-3 * scale, f"{name}: max |diff| {error:.3e}, scale {scale:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("z", [0.0, 1e-6, -1e-6, 1e-30, 0.99e-4])
def test_proj_degenerate_depth(test_data, z: float):
    """Pinhole ``proj()`` at a depth inside the clamp: forward and backward.

    ``proj()`` calls ``persp_proj`` without any near-plane culling, so a
    camera-space depth of zero reaches ``1 / z`` directly. The clamped rows have
    to be finite and to agree with the PyTorch reference, in the forward and in
    the gradients; the gradient check is what ties ``persp_proj_vjp`` to the
    clamp ``persp_proj`` applied.
    """
    from gsplat.cuda._torch_impl import _persp_proj
    from gsplat.cuda._wrapper import proj

    torch.manual_seed(42)

    Ks = test_data["Ks"]
    width = test_data["width"]
    height = test_data["height"]
    means, covars = _camera_space(test_data)

    means[..., ::128, 2] = z
    # The scene itself has a few Gaussians within 1e-4 of a camera plane; they
    # are clamped as well, so they belong to the rows under test.
    clamped = means[..., 2].abs() < MIN_DEPTH  # [C, N]
    assert clamped[..., ::128].all()

    means.requires_grad = True
    covars.requires_grad = True

    means2d, covars2d = proj(means, covars, Ks, width, height, "pinhole")
    _means2d, _covars2d = _persp_proj(means, covars, Ks, width, height)

    _assert_close_relative("means2d (clamped)", means2d[clamped], _means2d[clamped])
    _assert_close_relative("covars2d (clamped)", covars2d[clamped], _covars2d[clamped])

    # Back-propagate through the clamped rows only, so that their gradients
    # are not hidden behind those of the other 99% of the scene.
    v_means2d = torch.randn_like(means2d) * clamped[..., None]
    v_covars2d = torch.randn_like(covars2d) * clamped[..., None, None]
    v_means, v_covars = torch.autograd.grad(
        (means2d * v_means2d).sum() + (covars2d * v_covars2d).sum(),
        (means, covars),
    )
    _v_means, _v_covars = torch.autograd.grad(
        (_means2d * v_means2d).sum() + (_covars2d * v_covars2d).sum(),
        (means, covars),
    )

    assert (v_means[~clamped] == 0).all() and (v_covars[~clamped] == 0).all()
    _assert_close_relative("v_means (clamped)", v_means[clamped], _v_means[clamped])
    _assert_close_relative("v_covars (clamped)", v_covars[clamped], _v_covars[clamped])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.parametrize("z", [0.0, 1e-6])
def test_fully_fused_projection_zero_near_plane(test_data, z: float, packed: bool):
    """Fused projection with ``near_plane=0``: nothing culls a depth of zero.

    With the default near plane the culling in the projection kernels keeps
    such Gaussians away from ``persp_proj``; with ``near_plane=0`` the depth
    clamp is all there is. Outputs and gradients must stay finite.
    """
    from gsplat.cuda._wrapper import fully_fused_projection

    torch.manual_seed(42)

    Ks = test_data["Ks"][:1]
    width = test_data["width"]
    height = test_data["height"]
    quats = test_data["quats"].clone()
    scales = test_data["scales"].clone()

    # Work in the frame of camera 0 with an identity view matrix, so that the
    # depth the kernel sees is exactly the value written here.
    R, t = test_data["viewmats"][0, :3, :3], test_data["viewmats"][0, :3, 3]
    viewmats = torch.eye(4, device=device)[None]  # [1, 4, 4]
    means = (test_data["means"] @ R.T + t).contiguous()
    moved = torch.zeros(means.shape[0], dtype=torch.bool, device=device)
    moved[::128] = True
    means[moved, 2] = z

    means.requires_grad = True
    quats.requires_grad = True
    scales.requires_grad = True

    outputs = fully_fused_projection(
        means,
        None,
        quats,
        scales,
        viewmats,
        Ks,
        width,
        height,
        near_plane=0.0,
        packed=packed,
    )
    if packed:
        (_, _, gaussian_ids, _, radii, means2d, depths, conics, _) = outputs
        # The Gaussians this test is about must not all have been dropped.
        assert moved[gaussian_ids].any() or z == 0.0
    else:
        radii, means2d, depths, conics, _ = outputs

    for name, value in (("means2d", means2d), ("depths", depths), ("conics", conics)):
        assert torch.isfinite(value).all(), f"{name} has NaN/Inf for depth {z}"

    loss = (
        (means2d * torch.randn_like(means2d)).sum()
        + (depths * torch.randn_like(depths)).sum()
        + (conics * torch.randn_like(conics)).sum()
    )
    v_means, v_quats, v_scales = torch.autograd.grad(loss, (means, quats, scales))
    for name, value in (
        ("v_means", v_means),
        ("v_quats", v_quats),
        ("v_scales", v_scales),
    ):
        assert torch.isfinite(value).all(), f"{name} has NaN/Inf for depth {z}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("split", [False, True], ids=["full", "l0+l1plus"])
@pytest.mark.parametrize("sh_degree", [1, 2, 3, 4])
def test_sh_zero_direction(sh_degree: int, split: bool):
    """A Gaussian on a camera centre must not poison the SH colours or gradients.

    The kernels normalise ``mean - camera position`` with ``rsqrtf``. Unguarded,
    a zero-length direction gives ``0 * Inf = NaN`` in every band above the
    first, in the colours and in ``v_coeffs`` / ``v_means``. ``split`` goes
    through ``spherical_harmonics_l1_plus``, which has its own copy of the
    evaluation.
    """
    from gsplat.cuda._torch_impl import _spherical_harmonics
    from gsplat.cuda._wrapper import (
        spherical_harmonics,
        spherical_harmonics_l0,
        spherical_harmonics_l1_plus,
    )

    torch.manual_seed(42)

    N, C = 8, 2
    # Identity rotations and exactly representable translations, so that
    # mean - camera position is exactly zero for the two pairs below.
    viewmats = torch.eye(4, device=device).repeat(C, 1, 1)
    viewmats[1, :3, 3] = torch.tensor([0.5, -0.25, 2.0], device=device)
    means = torch.randn(N, 3, device=device)
    means[3] = 0.0  # on camera 0
    means[5] = -viewmats[1, :3, 3]  # on camera 1
    degenerate = torch.zeros(C, N, dtype=torch.bool, device=device)
    degenerate[0, 3] = True
    degenerate[1, 5] = True

    coeffs = torch.randn(N, (4 + 1) ** 2, 3, device=device)
    coeffs.requires_grad = True
    means.requires_grad = True

    dirs = (means[None, :, :] + viewmats[:, None, :3, 3]).detach()  # [C, N, 3]
    assert (dirs[degenerate] == 0).all() and (dirs[~degenerate] != 0).any(-1).all()
    dirs.requires_grad = True

    if split:
        colors = spherical_harmonics_l0(coeffs[:, :1]) + spherical_harmonics_l1_plus(
            sh_degree, means, viewmats, coeffs[:, 1:]
        )  # [C, N, 3]
    else:
        colors = spherical_harmonics(sh_degree, means, viewmats, coeffs)  # [C, N, 3]
    _colors = _spherical_harmonics(sh_degree, dirs, coeffs)

    # The reference normalises with F.normalize, which maps 0 to 0, so the
    # colour of a degenerate pair is defined and has to agree as well.
    assert torch.isfinite(colors).all(), f"colors: {colors[degenerate]}"
    torch.testing.assert_close(colors, _colors, rtol=1e-4, atol=1e-4)

    v_colors = torch.randn_like(colors)
    v_coeffs, v_means = torch.autograd.grad((colors * v_colors).sum(), (coeffs, means))
    _v_coeffs, _v_dirs = torch.autograd.grad((_colors * v_colors).sum(), (coeffs, dirs))

    assert torch.isfinite(v_coeffs).all(), f"v_coeffs: {v_coeffs[[3, 5]]}"
    assert torch.isfinite(v_means).all(), f"v_means: {v_means[[3, 5]]}"
    torch.testing.assert_close(v_coeffs, _v_coeffs, rtol=1e-4, atol=1e-4)

    # The direction of a zero vector has no derivative: the kernel gives such a
    # pair no gradient (the reference would give v / eps). Every other pair
    # must contribute exactly what it did before the guard.
    _v_means = (_v_dirs * ~degenerate[..., None]).sum(dim=0)
    torch.testing.assert_close(v_means, _v_means, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_3dgut(), reason="3DGUT support isn't built in")
@pytest.mark.parametrize("degenerate_scale", [0.0, 1e-8])
def test_eval3d_degenerate_scale(test_data, degenerate_scale: float):
    """Zero-extent Gaussians must not corrupt the world-space (eval3d) render.

    The eval3d rasterizer builds ``diag(1 / scale)`` per Gaussian without a
    floor. It relies on the UT projection culling Gaussians whose scale is
    (near) zero. A Gaussian of zero volume covers no ray, so the render has to
    be finite and equal to the render with those Gaussians made transparent;
    the gradients have to be finite.
    """
    from gsplat.rendering import rasterization

    torch.manual_seed(42)

    C = test_data["Ks"].shape[0]
    quats = test_data["quats"]
    scales = test_data["scales"]
    opacities = test_data["opacities"]
    colors = test_data["colors"]

    def render(means_in, scales_in, opacities_in):
        return rasterization(
            means=means_in,
            quats=quats,
            scales=scales_in,
            opacities=opacities_in,
            colors=colors,
            viewmats=test_data["viewmats"],
            Ks=test_data["Ks"],
            width=test_data["width"],
            height=test_data["height"],
            packed=False,
            with_ut=True,
            with_eval3d=True,
        )

    # The largest visible Gaussians cover the most pixels: squashing them would
    # be the most visible if they reached the rasterizer.
    _, _, meta = render(test_data["means"], scales, opacities)
    visible = (meta["radii"] > 0).all(dim=-1).reshape(C, -1).any(dim=0)  # [N]
    assert visible.any()
    selected = torch.topk(scales.sum(dim=-1) * visible, k=32).indices

    degenerate_scales = scales.clone()
    degenerate_scales[selected, 2] = degenerate_scale
    transparent = opacities.clone()
    transparent[selected] = 0.0

    means = test_data["means"].clone().requires_grad_(True)
    degenerate_scales.requires_grad = True

    renders, alphas, _ = render(means, degenerate_scales, opacities)
    renders_ref, alphas_ref, _ = render(test_data["means"], scales, transparent)

    assert torch.isfinite(renders).all(), "render_colors contains NaN/Inf"
    assert torch.isfinite(alphas).all(), "render_alphas contains NaN/Inf"
    torch.testing.assert_close(renders, renders_ref, rtol=0.0, atol=1e-2)
    torch.testing.assert_close(alphas, alphas_ref, rtol=0.0, atol=1e-2)

    v_means, v_scales = torch.autograd.grad(
        (renders * torch.rand_like(renders)).sum() + alphas.sum(),
        (means, degenerate_scales),
    )
    assert torch.isfinite(v_means).all(), "v_means contains NaN/Inf"
    assert torch.isfinite(v_scales).all(), "v_scales contains NaN/Inf"
