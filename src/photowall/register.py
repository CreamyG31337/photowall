"""Fit the solved model onto a reference survey with a translation only (point-to-plane, coarse to fine).

The photos' RTK positions already fix scale and rotation; what's usually left is a datum offset (ellipsoidal vs
orthometric heights, a different base station / frame) of up to tens of metres, mostly vertical. Rotating would let
the fit drift on long, thin sites (a channel), so only a 3D shift is solved.

Point-to-plane, not point-to-point: a tie point on a vertical wall can slide up and down the wall without its
nearest-point distance changing, so it only constrains the shift across the wall. Floors, benches and ground fix the
height. Solving the 3x3 normal equations combines them; the report says how well each axis is constrained.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def ref_normals(ref: np.ndarray, k: int = 12) -> np.ndarray:
    tree = cKDTree(ref)
    _, idx = tree.query(ref, k=min(k, len(ref)))
    nb = ref[idx] - ref[idx].mean(axis=1, keepdims=True)
    _, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    return vec[:, :, 0]


def search_z(src: np.ndarray, tree: cKDTree, z_range=(-30.0, 30.0), init=(0.0, 0.0, 0.0)) -> float:
    """Vertical shift that puts the most src points on the ref surface: coarse (0.5 m steps, 0.5 m tolerance), then
    fine (0.05 m, 0.15 m) around the best. Needed when the datum offset is large compared to the site: shifted points
    then sit nearer the wrong surface (a wall instead of the floor) and nearest-point fitting can't recover."""
    def count(dz, tol):
        d, _ = tree.query(src + np.asarray(init) + [0.0, 0.0, dz], distance_upper_bound=tol)
        return np.isfinite(d).sum()
    coarse = np.arange(z_range[0], z_range[1] + 1e-9, 0.5)
    best = coarse[np.argmax([count(z, 0.5) for z in coarse])]
    fine = np.arange(best - 1.0, best + 1.0 + 1e-9, 0.05)
    return float(fine[np.argmax([count(z, 0.15) for z in fine])])


def fit_translation(src: np.ndarray, ref: np.ndarray, start: float = 2.0, end: float = 0.3, iters: int = 30,
                    init=(0.0, 0.0, 0.0), normals: np.ndarray | None = None, min_support: float = 15.0,
                    z_range=(-30.0, 30.0)) -> dict:
    """Shift t so that src + t lies on the ref surface (both Nx3, same frame).

    Each pass pairs src points with their nearest ref point within a radius that shrinks geometrically from `start`
    to `end`, then solves min sum w (n.(q - p - t))^2 (n = ref normal at q), with weights that down-weight residuals
    beyond the current radius / 3 (Cauchy). Returns shift, residual stats, and the smallest / largest eigenvalue of
    the normal matrix per point ('constraint'): near 0 means some direction is not constrained by the data."""
    tree = cKDTree(ref)
    nrm = ref_normals(ref) if normals is None else normals
    t = np.asarray(init, float).copy()
    z0 = 0.0
    if z_range is not None:
        z0 = search_z(src, tree, z_range, t)
        t[2] += z0
    A = np.eye(3)
    for r in list(np.geomspace(start, end, iters)) + [end] * 5:
        d, i = tree.query(src + t, distance_upper_bound=r)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            continue
        p, q, n = src[ok] + t, ref[i[ok]], nrm[i[ok]]
        res = np.einsum("ij,ij->i", n, q - p)
        w = 1.0 / (1.0 + (res / max(r / 3.0, 1e-3)) ** 2)
        A = np.einsum("i,ij,ik->jk", w, n, n)
        b = np.einsum("i,ij->j", w * res, n)
        # move only along directions the surfaces constrain: an eigenvalue of A is roughly the number of points whose
        # surface faces that way (floor points for height, wall points across the wall). Along a straight wall and
        # floor there is no information, so the RTK position is kept there instead of drifting.
        ev, vec = np.linalg.eigh(A)
        keep = ev >= min_support
        dt = vec[:, keep] @ ((vec[:, keep].T @ b) / ev[keep])
        t += dt
    d, i = tree.query(src + t, distance_upper_bound=end * 3)
    ok = np.isfinite(d)
    plane = np.abs(np.einsum("ij,ij->i", nrm[i[ok]], ref[i[ok]] - (src[ok] + t))) if ok.any() else np.array([])
    ev, vec = np.linalg.eigh(A)
    free = [vec[:, j].round(3).tolist() for j in range(3) if ev[j] < min_support]
    return {"shift": t.tolist(), "z_search": z0, "used": int(ok.sum()), "of": int(len(src)),
            "residual_median": float(np.median(plane)) if len(plane) else None,
            "residual_p90": float(np.percentile(plane, 90)) if len(plane) else None,
            "support_points": ev.round(1).tolist(),
            "not_solved_directions": free}
