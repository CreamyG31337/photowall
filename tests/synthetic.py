"""A made-up scene for tests: a textured vertical wall (plane y = 0) and floor (plane z = 0), photographed by
pinhole cameras from known positions. Grid coordinates are local (E 1000 / N 2000 / Z 100 + scene x/y/z)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from photowall.exif import Shot

E0, N0, Z0 = 1000.0, 2000.0, 100.0
W, H, F = 800, 600, 600.0
WALL_X, WALL_Z, FLOOR_Y = (0.0, 30.0), (0.0, 10.0), (0.0, 12.0)


def _field(u, v, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros_like(u)
    for _ in range(40):
        fu, fv = rng.uniform(0.3, 6.0, 2)
        ph = rng.uniform(0, 2 * np.pi)
        out += np.sin(fu * u + fv * v + ph) / (fu + fv)
    return out


def texture(u, v, seed=0):
    """RGB 0-255 of a surface at surface coords (u, v) (m). Rich in corners so SIFT finds plenty."""
    chans = [_field(u, v, seed + 3 * k) for k in range(3)]
    rgb = np.stack([(c - c.min()) / (np.ptp(c) + 1e-9) if c.size > 1 else c for c in chans], -1)
    return rgb


def wall_colour(x, z):
    c = np.stack([_field(x, z, k) for k in (1, 2, 3)], -1)
    return np.clip(128 + 90 * c, 0, 255)


def floor_colour(x, y):
    c = np.stack([_field(x, y, k) for k in (11, 12, 13)], -1)
    return np.clip(128 + 90 * c, 0, 255)


def look_at(c, target):
    """World-to-camera rotation (rows: right, down, forward), COLMAP convention."""
    f = target - c
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f])


def cameras():
    cams = []
    for i, x in enumerate(np.arange(3.0, 28.0, 2.2)):
        c = np.array([x, 13.0, 6.0 + (i % 2) * 2.0])
        cams.append((c, look_at(c, np.array([x + 1.0, 0.0, 3.0]))))
    return cams


def render(c, R):
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d_cam = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1)
    d = d_cam @ R  # camera -> world
    img = np.full((H, W, 3), 40.0)
    tw = np.where(d[..., 1] < 0, -c[1] / np.where(d[..., 1] < 0, d[..., 1], -1), np.inf)
    tf = np.where(d[..., 2] < 0, -c[2] / np.where(d[..., 2] < 0, d[..., 2], -1), np.inf)
    pw = c + d * tw[..., None]
    pf = c + d * tf[..., None]
    wall = np.isfinite(tw) & (pw[..., 2] >= WALL_Z[0]) & (pw[..., 2] <= WALL_Z[1]) & \
        (pw[..., 0] >= WALL_X[0]) & (pw[..., 0] <= WALL_X[1])
    floor = np.isfinite(tf) & (pf[..., 1] >= FLOOR_Y[0]) & (pf[..., 1] <= FLOOR_Y[1]) & \
        (pf[..., 0] >= WALL_X[0]) & (pf[..., 0] <= WALL_X[1])
    use_wall = wall & (~floor | (tw < tf))
    use_floor = floor & ~use_wall
    img[use_wall] = wall_colour(pw[..., 0][use_wall], pw[..., 2][use_wall])
    img[use_floor] = floor_colour(pf[..., 0][use_floor], pf[..., 1][use_floor])
    return img.astype(np.uint8)


def make_scene(folder, z_error=0.0) -> list[Shot]:
    """Render the photos into folder; return Shots with grid positions (z off by z_error, like a datum offset)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    shots = []
    for i, (c, R) in enumerate(cameras()):
        name = f"IMG_{i:03d}.jpg"
        Image.fromarray(render(c, R)).save(folder / name, quality=95)
        shots.append(Shot(path=str(folder / name), name=name, width=W, height=H,
                          e=E0 + c[0], n=N0 + c[1], z=Z0 + c[2] + z_error, std_e=0.01, std_n=0.01, std_z=0.02))
    return shots


def surface_points(step=0.1):
    """Dense true surface (grid coordinates) for registration."""
    xs = np.arange(WALL_X[0], WALL_X[1], step)
    xw, zw = np.meshgrid(xs, np.arange(WALL_Z[0], WALL_Z[1], step))
    xf, yf = np.meshgrid(xs, np.arange(FLOOR_Y[0], FLOOR_Y[1], step))
    wall = np.c_[xw.ravel(), np.zeros(xw.size), zw.ravel()]
    floor = np.c_[xf.ravel(), yf.ravel(), np.zeros(xf.size)]
    return np.r_[wall, floor] + [E0, N0, Z0]
