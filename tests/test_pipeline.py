"""End to end on a synthetic scene: solve -> register (datum offset) -> colour, against known geometry/texture."""
import numpy as np
import pytest

from photowall import colour, ortho, register, sfm
from synthetic import E0, F, H, N0, W, Z0, make_scene, surface_points, wall_colour


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("scene")
    shots = make_scene(tmp / "photos", z_error=5.0)  # tagged heights 5 m high, like an ellipsoid/orthometric mix-up
    res = sfm.solve(tmp / "photos", shots, tmp / "work", camera_model="PINHOLE",
                    camera_params=f"{F},{F},{W / 2},{H / 2}", max_image_size=1000, log=lambda *a: None)
    return tmp, shots, res


def test_solve_registers_and_matches_rtk(solved):
    _, shots, res = solved
    assert res.n_registered >= len(shots) - 1
    assert res.rtk_residual_median < 0.05


def test_register_recovers_datum_offset(solved):
    tmp, _, res = solved
    rec, origin, _ = sfm.load(tmp / "work")
    ref = surface_points(0.05) - np.array(origin)
    fit = register.fit_translation(sfm.tie_points(rec), ref, end=0.05)
    assert np.allclose(fit["shift"], [0, 0, -5.0], atol=0.1)
    assert fit["residual_median"] < 0.05


def test_colour_matches_texture(solved):
    tmp, _, res = solved
    rec, origin, _ = sfm.load(tmp / "work")
    shift = np.array([0.0, 0.0, -5.0])          # from the registration above
    x, z = np.meshgrid(np.arange(4.0, 26.0, 0.25), np.arange(1.0, 9.0, 0.25))
    pts = np.c_[x.ravel() + E0, np.full(x.size, N0), z.ravel() + Z0]
    local = pts - np.array(origin) - shift      # survey point -> model frame
    normals = np.tile([0.0, 1.0, 0.0], (len(pts), 1))
    rgb, used = colour.colour_points(rec, tmp / "photos", local, normals, log=lambda *a: None)
    seen = used >= 0
    assert seen.mean() > 0.95
    truth = wall_colour(x.ravel(), z.ravel())
    err = np.abs(rgb[seen].astype(float) - truth[seen]).mean()
    assert err < 12, err


def test_ortho_mosaic_matches_texture_and_balances_exposure(solved, tmp_path):
    from PIL import Image

    tmp, _, _ = solved
    rec, origin, _ = sfm.load(tmp / "work")
    shift = np.array([0.0, 0.0, -5.0])

    # Build a 2D wall surface grid (x: 4..26 m, z: 1..9 m, 0.1 m pixels -> 80 x 220)
    px = 0.10
    xs = np.arange(4.0 + px / 2, 26.0, px)
    zs = np.arange(9.0 - px / 2, 1.0, -px)
    xx, zz = np.meshgrid(xs, zs)
    pts = np.stack([xx + E0, np.full_like(xx, N0), zz + Z0], axis=-1) - np.array(origin) - shift
    valid = np.ones(xx.shape, dtype=bool)
    truth = wall_colour(xx, zz)

    rgba, labels, stats = ortho.build_mosaic(
        rec, tmp / "photos", pts, valid, coarse_step=2, sigma_low=8.0, sigma_high=1.5, log=lambda *a: None
    )
    seen = rgba[..., 3] > 0
    assert seen.mean() > 0.95
    err = np.abs(rgba[..., :3][seen].astype(float) - truth[seen]).mean()
    assert err < 10, f"ortho error {err:.2f}"

    # Coherent patches: neighbouring pixels should almost always share the same label
    same_h = (labels[:, 1:] == labels[:, :-1])[seen[:, 1:] & seen[:, :-1]].mean()
    same_v = (labels[1:, :] == labels[:-1, :])[seen[1:, :] & seen[:-1, :]].mean()
    assert same_h > 0.95 and same_v > 0.95, f"speckled labels: h={same_h:.3f} v={same_v:.3f}"

    # Exposure-jump test: scale alternating photos by 0.80 / 1.20 and verify colour balance recovers them
    exp_dir = tmp_path / "exp_photos"
    exp_dir.mkdir()
    for i, p in enumerate(sorted((tmp / "photos").glob("*.jpg"))):
        scale = 0.80 if (i % 2 == 0) else 1.20
        arr = np.clip(np.asarray(Image.open(p), dtype=float) * scale, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(exp_dir / p.name, quality=95)

    rgba_bal, _, _ = ortho.build_mosaic(
        rec, exp_dir, pts, valid, coarse_step=2, sigma_low=8.0, sigma_high=1.5, balance_colour=True, log=lambda *a: None
    )
    rgba_raw, _, _ = ortho.build_mosaic(
        rec, exp_dir, pts, valid, coarse_step=2, sigma_low=8.0, sigma_high=1.5, balance_colour=False, log=lambda *a: None
    )
    err_bal = np.abs(rgba_bal[..., :3][seen].astype(float) - truth[seen]).mean()
    err_raw = np.abs(rgba_raw[..., :3][seen].astype(float) - truth[seen]).mean()
    assert err_bal < err_raw * 0.65, f"colour balance didn't improve: bal={err_bal:.2f} vs raw={err_raw:.2f}"
    assert err_bal < 12, f"balanced ortho error {err_bal:.2f}"


def test_height_field_closes_holes():
    rng = np.random.default_rng(0)
    u = rng.uniform(0.0, 10.0, 20000)
    v = rng.uniform(0.0, 5.0, 20000)
    # Remove a small 0.3 m interior hole
    hole = (np.hypot(u - 5.0, v - 2.5) < 0.15)
    u, v = u[~hole], v[~hole]
    d = 6.0 + 0.2 * np.sin(u)
    grid, valid = ortho.height_field(u, v, d, u0=0.0, u1=10.0, v0=0.0, v1=5.0, px=0.05, cell=0.10, fill_radius=0.35)
    assert valid.shape == (100, 200)
    assert valid[45:55, 95:105].all(), "interior hole was not closed"
    # Check accuracy at the center
    truth_d = np.broadcast_to((6.0 + 0.2 * np.sin(np.linspace(0.025, 9.975, 200)))[None, :], grid.shape)
    assert np.nanmean(np.abs(grid[valid] - truth_d[valid])) < 0.05
