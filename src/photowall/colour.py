"""Paint target points from the photo that sees each point best.

Pass 1 (geometry only, no pixels): for every solved photo, project the target points; keep those in front of the
camera, inside the frame, within max_dist, not hidden (per-photo depth buffer built from the target points
themselves) and facing the camera (if normals are known). Score = facing x closeness x centredness; each point
keeps its best photo. Pass 2: open each chosen photo once and sample its points (bilinear).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def estimate_normals(pts: np.ndarray, k: int = 16, toward: np.ndarray | None = None) -> np.ndarray:
    """PCA normals from the k nearest neighbours, flipped to face the nearest of `toward` (e.g. camera centres)."""
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=min(k, len(pts)))
    nb = pts[idx] - pts[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vec = np.linalg.eigh(cov)
    nrm = vec[:, :, 0]
    if toward is not None and len(toward):
        _, j = cKDTree(toward).query(pts)
        flip = np.einsum("ij,ij->i", nrm, toward[j] - pts) < 0
        nrm[flip] *= -1
    return nrm


def _bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(uv[:, 0] - 0.5, 0, w - 1.001)  # COLMAP pixel centres are at +0.5
    y = np.clip(uv[:, 1] - 0.5, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a, b = img[y0, x0].astype(float), img[y0, x0 + 1].astype(float)
    c, d = img[y0 + 1, x0].astype(float), img[y0 + 1, x0 + 1].astype(float)
    return (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy)


def choose_views(rec, pts: np.ndarray, normals: np.ndarray | None = None, *, max_dist: float = 80.0,
                 min_cos: float = 0.2, margin: float = 0.02, occ_cell: int = 24, occ_tol: float = 0.3,
                 log=print):
    """Pass 1. Returns (image_id per point, -1 = not seen; uv per point; score per point)."""
    n = len(pts)
    best = np.full(n, -1, int)
    best_uv = np.zeros((n, 2))
    best_score = np.zeros(n)
    tree = cKDTree(pts)
    images = [im for im in rec.images.values() if im.has_pose]
    for k, im in enumerate(images):
        cam = rec.cameras[im.camera_id]
        c = im.projection_center()
        near = np.array(tree.query_ball_point(c, max_dist), dtype=int)
        if not len(near):
            continue
        T = im.cam_from_world()
        R, t = T.rotation.matrix(), np.asarray(T.translation)
        pc = pts[near] @ R.T + t
        front = pc[:, 2] > 0.2
        near, pc = near[front], pc[front]
        if not len(near):
            continue
        uv = cam.img_from_cam(pc, check_cheirality=False)
        w, h = cam.width, cam.height
        mx, my = margin * w, margin * h
        inside = np.isfinite(uv).all(1) & (uv[:, 0] > mx) & (uv[:, 0] < w - mx) & (uv[:, 1] > my) & (uv[:, 1] < h - my)
        near, pc, uv = near[inside], pc[inside], uv[inside]
        if not len(near):
            continue
        depth = np.linalg.norm(pc, axis=1)
        # depth buffer on a coarse pixel grid: the nearest target point in each cell is the visible surface there
        cx, cy = (uv[:, 0] // occ_cell).astype(int), (uv[:, 1] // occ_cell).astype(int)
        cell = cy * (w // occ_cell + 1) + cx
        zmin = np.full(cell.max() + 1, np.inf)
        np.minimum.at(zmin, cell, depth)
        vis = depth <= zmin[cell] + occ_tol
        near, uv, depth, pc = near[vis], uv[vis], depth[vis], pc[vis]
        ray = (pts[near] - c) / depth[:, None]
        facing = np.ones(len(near)) if normals is None else -np.einsum("ij,ij->i", ray, normals[near])
        ok = facing >= min_cos
        near, uv, depth, facing = near[ok], uv[ok], depth[ok], facing[ok]
        r = np.hypot((uv[:, 0] - w / 2) / (w / 2), (uv[:, 1] - h / 2) / (h / 2)) / np.sqrt(2)
        score = facing / depth * (1.0 - 0.5 * r)
        better = score > best_score[near]
        idx = near[better]
        best[idx], best_uv[idx], best_score[idx] = im.image_id, uv[better], score[better]
        if (k + 1) % 50 == 0:
            log(f"  views: {k + 1}/{len(images)} photos, {np.count_nonzero(best >= 0)} points seen")
    return best, best_uv, best_score


def colour_points(rec, image_dir, pts: np.ndarray, normals: np.ndarray | None = None, log=print, **kw):
    """Colour pts (local model frame, Nx3). Returns (rgb uint8 Nx3, image_id per point, -1 = not seen = 0,0,0)."""
    best, uv, _ = choose_views(rec, pts, normals, log=log, **kw)
    rgb = np.zeros((len(pts), 3), np.uint8)
    used = np.unique(best[best >= 0])
    for j, iid in enumerate(used):
        im = rec.images[int(iid)]
        sel = np.where(best == iid)[0]
        with Image.open(Path(image_dir) / im.name) as f:
            img = np.asarray(f.convert("RGB"))
        cam = rec.cameras[im.camera_id]
        if img.shape[1] != cam.width or img.shape[0] != cam.height:
            raise ValueError(f"{im.name}: image is {img.shape[1]}x{img.shape[0]}, camera model {cam.width}x{cam.height}")
        rgb[sel] = np.clip(_bilinear(img, uv[sel]), 0, 255).astype(np.uint8)
        if (j + 1) % 25 == 0:
            log(f"  sampled {j + 1}/{len(used)} photos")
    log(f"coloured {np.count_nonzero(best >= 0)}/{len(pts)} points from {len(used)} photos")
    return rgb, best
