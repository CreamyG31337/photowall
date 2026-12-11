"""Build a coherent, colour-balanced orthomosaic of a 2D surface grid from solved cameras.

Instead of picking the best photo independently at every pixel (which flickers between photos with different
exposure and creates speckle), this module:

1. Scores all candidate cameras on a coarse grid (in frame, in front, unoccluded via a per-photo z-buffer that
   can also include foreground occluders such as an opposite wall or bridge, and facing the camera).
2. Assigns large, contiguous patches with a Potts smoothness model (macro-block seeding + vectorized Red-Black
   ICM + small-island cleanup) so neighbouring pixels stay on the same photo.
3. Solves global per-photo RGB gains from pairwise overlaps of the chosen photos (median log-ratios, weighted
   least squares) so illumination and white balance match across seams.
4. Renders at full grid resolution, opening each used photo once, with 2-band (Laplacian) seam blending:
   low-frequency brightness transitions smoothly over a wide band (~20 px) while high-frequency rock/surface
   detail switches sharply (~2 px), avoiding both colour seams and parallax ghosting.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    label as cc_label,
    minimum_filter,
)
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from .colour import _bilinear


def height_field(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    *,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    px: float,
    cell: float = 0.08,
    quantile: float = 0.25,
    fill_radius: float = 0.45,
    smooth_sigma: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a smooth 2D height/depth grid (H, W) from scattered (u, v, depth) points.

    u runs left-to-right (u0 -> u1, columns), v runs bottom-to-top (v0 -> v1; row 0 is v1, matching image coords).
    Takes a low quantile (default 25th percentile) in each coarse `cell` so the nearest-to-viewer face wins over
    points behind ledges/overhangs, closes small interior holes up to `fill_radius`, gently smooths, and upsamples
    bilinearly to `px`. Returns (grid float32 (H, W), valid bool (H, W)).
    """
    W = int(round((u1 - u0) / px))
    H = int(round((v1 - v0) / px))
    Wc = max(2, int(round((u1 - u0) / cell)))
    Hc = max(2, int(round((v1 - v0) / cell)))

    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(depth) & (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
    uc = np.clip(((u[ok] - u0) / (u1 - u0) * Wc).astype(np.int64), 0, Wc - 1)
    vc = np.clip(((v1 - v[ok]) / (v1 - v0) * Hc).astype(np.int64), 0, Hc - 1)
    cid = vc * Wc + uc
    d = depth[ok].astype(np.float64)

    order = np.lexsort((d, cid))
    cid_s, d_s = cid[order], d[order]
    uniq, first, counts = np.unique(cid_s, return_index=True, return_counts=True)
    q_idx = first + np.minimum((counts * quantile).astype(np.int64), counts - 1)

    grid_c = np.full(Hc * Wc, np.nan, dtype=np.float64)
    grid_c[uniq] = d_s[q_idx]
    grid_c = grid_c.reshape(Hc, Wc)
    valid_c = np.isfinite(grid_c)

    if not valid_c.any():
        return np.full((H, W), np.nan, dtype=np.float32), np.zeros((H, W), dtype=bool)

    # Close interior pinholes/gaps without expanding the outer silhouette into empty space
    rad_c = max(1, int(round(fill_radius / cell)))
    yy, xx = np.ogrid[-rad_c : rad_c + 1, -rad_c : rad_c + 1]
    disk = (xx * xx + yy * yy) <= rad_c * rad_c
    closed_c = binary_closing(valid_c, structure=disk)

    # Nearest-neighbor fill for closed holes (and border padding for smooth filtering)
    _, idx = distance_transform_edt(~valid_c, return_indices=True)
    filled_c = grid_c[idx[0], idx[1]]

    # Normalized Gaussian smoothing on the closed mask
    sig_c = smooth_sigma / cell
    if sig_c > 0.1:
        w = closed_c.astype(np.float64)
        num = gaussian_filter(filled_c * w, sigma=sig_c)
        den = gaussian_filter(w, sigma=sig_c)
        smooth_c = np.where(den > 1e-6, num / np.maximum(den, 1e-6), filled_c)
    else:
        smooth_c = filled_c

    # Bilinear upsample to (H, W)
    rc_centers = (np.arange(Hc) + 0.5) / Hc
    cc_centers = (np.arange(Wc) + 0.5) / Wc
    r_out = (np.arange(H) + 0.5) / H
    c_out = (np.arange(W) + 0.5) / W

    interp_h = RegularGridInterpolator((rc_centers, cc_centers), smooth_c, bounds_error=False, fill_value=None)
    interp_v = RegularGridInterpolator(
        (rc_centers, cc_centers), closed_c.astype(np.float32), bounds_error=False, fill_value=0.0
    )

    # Evaluate row-by-row chunks to keep peak memory small on huge grids
    grid = np.empty((H, W), dtype=np.float32)
    valid = np.empty((H, W), dtype=bool)
    chunk = 256
    for r0 in range(0, H, chunk):
        r1 = min(H, r0 + chunk)
        rr, cc = np.meshgrid(r_out[r0:r1], c_out, indexing="ij")
        q = np.stack([rr, cc], axis=-1)
        grid[r0:r1] = interp_h(q).astype(np.float32)
        valid[r0:r1] = interp_v(q) >= 0.5
    grid[~valid] = np.nan
    return grid, valid


def surface_normals(
    pts: np.ndarray,
    valid: np.ndarray,
    toward: np.ndarray | None = None,
    smooth_px: float = 3.0,
) -> np.ndarray:
    """Compute unit surface normals (H, W, 3) for a 2D surface grid of 3D points.

    Uses normalized Gaussian smoothing of the coordinates before central differences so small surface noise does
    not destabilize view-angle scoring. If `toward` is given (a single 3D point, an (N, 3) set of camera centres,
    or an (H, W, 3) field of reference points), flips normals so they face toward it.
    """
    H, W = valid.shape
    w = valid.astype(np.float32)
    if smooth_px > 0:
        den = np.maximum(gaussian_filter(w, sigma=smooth_px), 1e-6)
        sm = np.empty((H, W, 3), dtype=np.float32)
        for k in range(3):
            p = np.where(valid, pts[..., k], 0.0).astype(np.float32)
            sm[..., k] = gaussian_filter(p, sigma=smooth_px) / den
    else:
        sm = np.where(valid[..., None], pts, 0.0).astype(np.float32)

    du = np.gradient(sm, axis=1)
    dv = np.gradient(sm, axis=0)
    nrm = np.cross(du, dv)
    mag = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(mag > 1e-8, nrm / np.maximum(mag, 1e-8), 0.0).astype(np.float32)

    if toward is not None:
        tw = np.asarray(toward, dtype=np.float64)
        if tw.ndim == 1 and tw.shape == (3,):
            vec = tw[None, None, :] - pts
        elif tw.shape == pts.shape:
            vec = tw - pts
        elif tw.ndim == 2 and tw.shape[1] == 3 and len(tw) > 0:
            # Flip using the nearest camera centre to a downsampled set of surface points
            step = max(1, min(H, W) // 128)
            sub_v = valid[::step, ::step]
            sub_p = pts[::step, ::step][sub_v]
            if len(sub_p):
                _, j = cKDTree(tw).query(sub_p)
                sub_n = nrm[::step, ::step][sub_v]
                # Consistent global orientation for a single wall surface
                dots = np.einsum("ij,ij->i", sub_n, tw[j] - sub_p)
                if np.median(dots) < 0:
                    nrm *= -1.0
            vec = None
        else:
            vec = None
        if vec is not None:
            flip = np.einsum("ijk,ijk->ij", nrm, vec) < 0
            nrm[flip] *= -1.0

    nrm[~valid] = 0.0
    return nrm


def _project_points(cam, R: np.ndarray, t: np.ndarray, pts: np.ndarray, margin: float):
    """Project (N, 3) points into a pycolmap camera. Returns (idx, uv, depth, pc) for in-front, in-frame points."""
    pc = pts @ R.T + t
    front = pc[:, 2] > 0.2
    idx = np.where(front)[0]
    if not len(idx):
        return idx, np.empty((0, 2)), np.empty(0), np.empty((0, 3))
    pc = pc[front]
    uv = cam.img_from_cam(pc, check_cheirality=False)
    w, h = cam.width, cam.height
    mx, my = margin * w, margin * h
    inside = (
        np.isfinite(uv).all(axis=1)
        & (uv[:, 0] > mx)
        & (uv[:, 0] < w - mx)
        & (uv[:, 1] > my)
        & (uv[:, 1] < h - my)
    )
    idx, pc, uv = idx[inside], pc[inside], uv[inside]
    depth = np.linalg.norm(pc, axis=1)
    return idx, uv, depth, pc


def _build_zbuffer(
    cam,
    R: np.ndarray,
    t: np.ndarray,
    surf_pts: np.ndarray,
    occ_pts: np.ndarray | None,
    occ_cell: int,
    max_dist: float,
    margin: float,
):
    """Build a per-camera coarse depth buffer (zh, zw) from surface points + optional foreground occluders."""
    w, h = cam.width, cam.height
    zw = w // occ_cell + 1
    zh = h // occ_cell + 1
    zmin = np.full((zh, zw), np.inf, dtype=np.float32)

    if len(surf_pts):
        _, uv, depth, _ = _project_points(cam, R, t, surf_pts, margin=0.0)
        k = depth <= max_dist
        if k.any():
            cx = np.clip((uv[k, 0] // occ_cell).astype(np.int32), 0, zw - 1)
            cy = np.clip((uv[k, 1] // occ_cell).astype(np.int32), 0, zh - 1)
            np.minimum.at(zmin, (cy, cx), depth[k].astype(np.float32))

    if occ_pts is not None and len(occ_pts):
        _, uv, depth, _ = _project_points(cam, R, t, occ_pts, margin=0.0)
        k = depth <= max_dist
        if k.any():
            zocc = np.full((zh, zw), np.inf, dtype=np.float32)
            cx = np.clip((uv[k, 0] // occ_cell).astype(np.int32), 0, zw - 1)
            cy = np.clip((uv[k, 1] // occ_cell).astype(np.int32), 0, zh - 1)
            np.minimum.at(zocc, (cy, cx), depth[k].astype(np.float32))
            # Seal 1-cell gaps in foreground occluders (bridges, opposite wall crests)
            zocc = minimum_filter(zocc, size=3)
            zmin = np.minimum(zmin, zocc)

    return zmin


def _assign_coherent_labels(
    cand_id: np.ndarray,
    cand_score: np.ndarray,
    valid_c: np.ndarray,
    *,
    cover_ratio: float = 0.65,
    smoothness: float = 0.60,
    n_iters: int = 25,
    min_patch_cells: int = 40,
) -> np.ndarray:
    """Choose one candidate camera per coarse cell, favouring a small set of large contiguous patches.

    1. Greedy weighted set-cover selects a compact subset of cameras that each cover large contiguous areas at
       >= `cover_ratio` of each cell's best possible view score (prevents picking hundreds of tiny overlapping
       patches on dense drone flights).
    2. Vectorized Red-Black Potts ICM smooths seam boundaries using only the selected camera subset (plus
       fallback best views on any fringe cells).
    3. Connected-component cleanup absorbs tiny isolated islands into a neighbouring camera that sees them.
    """
    Hc, Wc, K = cand_id.shape
    best_score = np.maximum(cand_score[:, :, 0], 1e-12)
    seen = valid_c & (cand_id[:, :, 0] >= 0)

    labels = np.full((Hc, Wc), -1, dtype=np.int32)
    if not seen.any():
        return labels

    # Step 1: Greedy weighted set-cover for compact, high-quality photo selection
    good = (cand_id >= 0) & (cand_score >= cover_ratio * best_score[:, :, None])
    unassigned = seen.copy()
    selected: set[int] = set()
    flat_id = cand_id.reshape(-1, K)
    flat_sc = cand_score.reshape(-1, K)
    flat_good = good.reshape(-1, K)
    un_flat = unassigned.ravel()
    lab_flat = labels.ravel()

    while un_flat.any():
        idx_u = np.where(un_flat)[0]
        g_u = flat_good[idx_u]
        ids_u = flat_id[idx_u][g_u]
        scs_u = flat_sc[idx_u][g_u]
        if not len(ids_u):
            # Fringe cells with no remaining good candidate: assign their single best view
            lab_flat[idx_u] = flat_id[idx_u, 0]
            selected.update(int(x) for x in np.unique(flat_id[idx_u, 0]) if x >= 0)
            break
        uids, inv = np.unique(ids_u, return_inverse=True)
        totals = np.bincount(inv, weights=scs_u)
        win = int(uids[np.argmax(totals)])
        selected.add(win)
        covered = (flat_id[idx_u] == win) & g_u
        hit = idx_u[covered.any(axis=1)]
        lab_flat[hit] = win
        un_flat[hit] = False

    labels = lab_flat.reshape(Hc, Wc)

    # Restrict ICM candidates to the selected subset (keeping slot 0 as fallback if a cell has none in `selected`)
    sel_arr = np.array(sorted(selected), dtype=np.int32)
    in_sel = np.isin(cand_id, sel_arr)
    eff_id = np.where(in_sel, cand_id, -1)
    # Ensure every seen cell has at least its current label available
    no_cand = seen & ~(eff_id >= 0).any(axis=2)
    eff_id[no_cand, 0] = labels[no_cand]

    # Step 2: Vectorized Red-Black Potts ICM refinement
    data_cost = np.where(eff_id >= 0, 1.0 - cand_score / best_score[:, :, None], 1e6).astype(np.float32)
    rr, cc = np.indices((Hc, Wc))
    red = ((rr + cc) % 2 == 0) & seen
    black = ((rr + cc) % 2 == 1) & seen

    for _ in range(n_iters):
        changed = 0
        for mask in (red, black):
            up = np.pad(labels[:-1, :], ((1, 0), (0, 0)), constant_values=-1)
            dn = np.pad(labels[1:, :], ((0, 1), (0, 0)), constant_values=-1)
            lt = np.pad(labels[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
            rt = np.pad(labels[:, 1:], ((0, 0), (0, 1)), constant_values=-1)

            n_diff = (
                ((up[:, :, None] >= 0) & (up[:, :, None] != eff_id)).astype(np.float32)
                + ((dn[:, :, None] >= 0) & (dn[:, :, None] != eff_id)).astype(np.float32)
                + ((lt[:, :, None] >= 0) & (lt[:, :, None] != eff_id)).astype(np.float32)
                + ((rt[:, :, None] >= 0) & (rt[:, :, None] != eff_id)).astype(np.float32)
            )
            energy = data_cost + smoothness * n_diff
            best_k = np.argmin(energy, axis=2)
            new_lab = np.take_along_axis(eff_id, best_k[:, :, None], axis=2)[:, :, 0]
            upd = mask & (new_lab >= 0) & (new_lab != labels)
            changed += int(upd.sum())
            labels[upd] = new_lab[upd]
        if changed == 0:
            break

    # Step 3: Absorb tiny isolated patches into a neighbouring label that can see them
    min_sz = min(min_patch_cells, max(2, int(seen.sum() * 0.005)))
    if min_sz > 1:
        for uid in np.unique(labels[seen]):
            comp, n_comp = cc_label(labels == uid)
            sizes = np.bincount(comp.ravel())
            small = np.where((sizes > 0) & (sizes < min_sz))[0]
            for cid in small:
                if cid == 0:
                    continue
                cm = comp == cid
                ring = binary_dilation(cm) & ~cm & seen
                nb_labs = labels[ring]
                if not len(nb_labs):
                    continue
                n_u, n_c = np.unique(nb_labs, return_counts=True)
                for nb in n_u[np.argsort(-n_c)]:
                    can = (cand_id[cm] == nb).any(axis=1)
                    if can.all():
                        labels[cm] = int(nb)
                        break

    return labels


def _solve_colour_gains(
    rec,
    image_dir: Path,
    used_ids: list[int],
    pts_c: np.ndarray,
    cand_id: np.ndarray,
    labels_c: np.ndarray,
    *,
    io_workers: int = 6,
    min_overlap: int = 40,
    reg: float = 0.05,
    gain_bounds: tuple[float, float] = (0.65, 1.55),
    log=print,
) -> dict[int, np.ndarray]:
    """Solve per-photo multiplicative RGB gains from overlapping coarse-grid samples of the used cameras."""
    if len(used_ids) <= 1:
        return {int(i): np.ones(3, dtype=np.float32) for i in used_ids}

    Hc, Wc, _ = cand_id.shape
    seen = labels_c >= 0
    # Sample each used camera at coarse cells where it is a valid candidate (and within the seen surface)
    samples: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _sample_one(iid: int):
        mask = seen & (cand_id == iid).any(axis=2)
        rc = np.argwhere(mask)
        if not len(rc):
            return iid, np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float32)
        flat_idx = rc[:, 0].astype(np.int64) * Wc + rc[:, 1].astype(np.int64)
        p = pts_c[rc[:, 0], rc[:, 1]]
        im = rec.images[iid]
        cam = rec.cameras[im.camera_id]
        T = im.cam_from_world()
        R, t = T.rotation.matrix(), np.asarray(T.translation)
        pc = p @ R.T + t
        uv = cam.img_from_cam(pc, check_cheirality=False)
        with Image.open(image_dir / im.name) as f:
            img = np.asarray(f.convert("RGB"))
        rgb = _bilinear(img, uv).astype(np.float32)
        return iid, flat_idx, rgb

    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        for iid, fidx, rgb in pool.map(_sample_one, used_ids):
            if len(fidx):
                samples[iid] = (fidx, rgb)

    # Build weighted pairwise log-gain normal equations: A g = b (separate b per RGB channel)
    n = len(used_ids)
    idx_of = {iid: k for k, iid in enumerate(used_ids)}
    A = np.eye(n, dtype=np.float64) * reg
    b = np.zeros((n, 3), dtype=np.float64)
    n_pairs = 0

    for a_pos in range(n):
        ia = used_ids[a_pos]
        if ia not in samples:
            continue
        fa, ra = samples[ia]
        for b_pos in range(a_pos + 1, n):
            ib = used_ids[b_pos]
            if ib not in samples:
                continue
            fb, rb = samples[ib]
            # Fast sorted intersection (np.argwhere returns row-major sorted indices)
            _, ka, kb = np.intersect1d(fa, fb, assume_unique=True, return_indices=True)
            if len(ka) < min_overlap:
                continue
            ca, cb = ra[ka], rb[kb]
            # Exclude saturated or near-black pixels
            ok = (ca.min(axis=1) > 15) & (ca.max(axis=1) < 245) & (cb.min(axis=1) > 15) & (cb.max(axis=1) < 245)
            if ok.sum() < min_overlap:
                continue
            # We want gain_a * ca ~= gain_b * cb => g_a - g_b ~= log(cb + 1) - log(ca + 1)
            delta = np.median(np.log(cb[ok] + 1.0) - np.log(ca[ok] + 1.0), axis=0)
            w = float(np.sqrt(ok.sum()))
            A[a_pos, a_pos] += w
            A[b_pos, b_pos] += w
            A[a_pos, b_pos] -= w
            A[b_pos, a_pos] -= w
            b[a_pos] += w * delta
            b[b_pos] -= w * delta
            n_pairs += 1

    if n_pairs == 0:
        return {int(i): np.ones(3, dtype=np.float32) for i in used_ids}

    g = np.linalg.solve(A, b)
    # Zero-mean log-gain so overall brightness stays anchored to the photo set's average
    g -= g.mean(axis=0, keepdims=True)
    gains = np.clip(np.exp(g), gain_bounds[0], gain_bounds[1]).astype(np.float32)
    log(
        f"  colour balance: {n} photos, {n_pairs} overlap pairs, "
        f"gain range {gains.min():.2f}–{gains.max():.2f} (std {gains.std():.3f})"
    )
    return {int(used_ids[k]): gains[k] for k in range(n)}


def build_mosaic(
    rec,
    image_dir,
    pts: np.ndarray,
    valid: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    occluders: np.ndarray | None = None,
    coarse_step: int = 8,
    max_dist: float = 80.0,
    min_cos: float = 0.15,
    margin: float = 0.02,
    occ_tol: float = 0.5,
    top_k: int = 16,
    cover_ratio: float = 0.65,
    smoothness: float = 0.60,
    balance_colour: bool = True,
    sigma_low: float = 20.0,
    sigma_high: float = 2.0,
    io_workers: int = 6,
    log=print,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Render a coherent, colour-balanced RGBA orthomosaic for a 2D surface grid.

    Args:
        rec: solved pycolmap.Reconstruction in the local model frame.
        image_dir: folder containing the source photos.
        pts: (H, W, 3) surface coordinates in the local model frame (survey - origin - shift).
        valid: (H, W) bool mask where the surface exists.
        normals: optional (H, W, 3) unit surface normals; computed from `pts` if omitted.
        occluders: optional (M, 3) foreground points in the local model frame (e.g. opposite wall, bridge)
            added to every camera's z-buffer so cameras cannot see through them.
        coarse_step: stride for view selection & seam optimization (auto-clamped for small grids).
        max_dist: ignore cameras farther than this (m).
        min_cos: minimum viewing cosine -dot(ray, normal).
        margin: fractional image border to exclude (0.02 = 2%).
        occ_tol: z-buffer depth tolerance (m).
        top_k: candidate cameras retained per coarse cell for seam optimization.
        cover_ratio: minimum fraction of each cell's best score for greedy set-cover photo selection.
        smoothness: Potts pairwise penalty for neighbouring coarse cells picking different photos.
        balance_colour: solve per-photo RGB gains from pairwise overlaps.
        sigma_low: Gaussian sigma (full-res pixels) for low-frequency seam blending.
        sigma_high: Gaussian sigma (full-res pixels) for high-frequency seam blending.
        io_workers: thread count for parallel image loading & blending.
        log: logging callable.

    Returns:
        rgba: (H, W, 4) uint8 image (alpha = 255 where coloured, 0 elsewhere).
        labels: (H, W) int32 primary camera image_id per pixel (-1 where unseen).
        stats: dict of summary metrics.
    """
    image_dir = Path(image_dir)
    H, W = valid.shape
    pts = np.asarray(pts, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    images = [im for im in rec.images.values() if im.has_pose]

    if normals is None:
        centres = np.array([im.projection_center() for im in images]) if images else None
        normals = surface_normals(pts, valid, toward=centres)
    else:
        normals = np.asarray(normals, dtype=np.float32)

    # Auto-clamp stride & blend sigmas on small test grids
    cs = max(1, min(coarse_step, max(1, min(H, W) // 32)))
    s_low = min(sigma_low, max(2.0, min(H, W) / 10.0))
    s_high = min(sigma_high, s_low / 4.0)

    pts_c = pts[::cs, ::cs]
    valid_c = valid[::cs, ::cs]
    nrm_c = normals[::cs, ::cs]
    Hc, Wc = valid_c.shape

    v_rc = np.argwhere(valid_c)
    if not len(v_rc):
        return np.zeros((H, W, 4), dtype=np.uint8), np.full((H, W), -1, dtype=np.int32), {"used_photos": 0}
    v_pts = pts_c[v_rc[:, 0], v_rc[:, 1]]
    v_nrm = nrm_c[v_rc[:, 0], v_rc[:, 1]]

    # Denser surface points for the z-buffer so camera cells don't have gaps
    zs = max(1, cs // 2)
    z_pts_all = pts[::zs, ::zs][valid[::zs, ::zs]]
    occ_arr = np.asarray(occluders, dtype=np.float64) if (occluders is not None and len(occluders)) else None
    max_dist2 = max_dist * max_dist

    def _within(arr: np.ndarray, c: np.ndarray) -> np.ndarray:
        d = arr - c
        return np.where((d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) <= max_dist2)[0]

    cand_id = np.full((Hc, Wc, top_k), -1, dtype=np.int32)
    cand_score = np.zeros((Hc, Wc, top_k), dtype=np.float32)

    log(f"Pass 1: scoring {len(images)} cameras on {Hc}x{Wc} coarse grid (step={cs}, {len(v_pts):,} valid cells) ...")
    for k_im, im in enumerate(images):
        c = im.projection_center()
        near_v = _within(v_pts, c)
        if not len(near_v):
            continue
        cam = rec.cameras[im.camera_id]
        T = im.cam_from_world()
        R, t = T.rotation.matrix(), np.asarray(T.translation)

        idx_rel, uv, depth, _ = _project_points(cam, R, t, v_pts[near_v], margin=margin)
        if not len(idx_rel):
            continue
        idx_v = near_v[idx_rel]

        # Facing filter before building z-buffer (fast reject of back-facing cameras)
        ray = (v_pts[idx_v] - c) / np.maximum(depth[:, None], 1e-6)
        facing = -np.einsum("ij,ij->i", ray, v_nrm[idx_v])
        ok_f = facing >= min_cos
        if not ok_f.any():
            continue
        idx_v, uv, depth, facing = idx_v[ok_f], uv[ok_f], depth[ok_f], facing[ok_f]

        # Build z-buffer (surface + foreground occluders)
        occ_cell = max(8, cam.width // 250)
        near_z = _within(z_pts_all, c)
        near_occ = occ_arr[_within(occ_arr, c)] if occ_arr is not None else None
        zmin = _build_zbuffer(cam, R, t, z_pts_all[near_z], near_occ, occ_cell, max_dist, margin)
        zh, zw = zmin.shape
        cx = np.clip((uv[:, 0] // occ_cell).astype(np.int32), 0, zw - 1)
        cy = np.clip((uv[:, 1] // occ_cell).astype(np.int32), 0, zh - 1)
        vis = depth <= zmin[cy, cx] + occ_tol
        if not vis.any():
            continue
        idx_v, uv, depth, facing = idx_v[vis], uv[vis], depth[vis], facing[vis]

        w, h = cam.width, cam.height
        r_norm = np.hypot((uv[:, 0] - w / 2) / (w / 2), (uv[:, 1] - h / 2) / (h / 2)) / np.sqrt(2.0)
        score = ((facing ** 2) / np.maximum(depth, 1.0) * (1.0 - 0.35 * r_norm * r_norm)).astype(np.float32)

        rc = v_rc[idx_v]
        rr, cc = rc[:, 0], rc[:, 1]
        # Keep top_k candidates per coarse cell (ascending-worst slot at index -1)
        better = score > cand_score[rr, cc, -1]
        if better.any():
            rb, cb, sb = rr[better], cc[better], score[better]
            cand_id[rb, cb, -1] = im.image_id
            cand_score[rb, cb, -1] = sb
            # Re-sort only the updated rows descending by score
            ord_k = np.argsort(-cand_score[rb, cb], axis=1)
            cand_score[rb, cb] = np.take_along_axis(cand_score[rb, cb], ord_k, axis=1)
            cand_id[rb, cb] = np.take_along_axis(cand_id[rb, cb], ord_k, axis=1)

        if (k_im + 1) % 100 == 0:
            log(f"  views: {k_im + 1}/{len(images)} cameras scored")

    seen_c = valid_c & (cand_id[:, :, 0] >= 0)
    log(f"  coarse cells seen: {int(seen_c.sum()):,}/{int(valid_c.sum()):,} ({100 * seen_c.sum() / max(1, valid_c.sum()):.1f}%)")

    # Pass 2: Coherent patch assignment
    labels_c = _assign_coherent_labels(
        cand_id, cand_score, valid_c, cover_ratio=cover_ratio, smoothness=smoothness
    )
    used_ids = [int(i) for i in np.unique(labels_c[labels_c >= 0])]
    log(f"Pass 2: coherent mosaic uses {len(used_ids)} photos (from {len(images)} solved)")

    # Pass 3: Global exposure / white-balance gains
    if balance_colour and len(used_ids) > 1:
        gains = _solve_colour_gains(
            rec, image_dir, used_ids, pts_c, cand_id, labels_c, io_workers=io_workers, log=log
        )
    else:
        gains = {i: np.ones(3, dtype=np.float32) for i in used_ids}

    # Upsample labels to full resolution and fill any valid edge pixels from nearest labeled pixel
    labels_full = np.repeat(np.repeat(labels_c, cs, axis=0), cs, axis=1)[:H, :W]
    unlab = valid & (labels_full < 0)
    if unlab.any() and (labels_full >= 0).any():
        dist, idx = distance_transform_edt(labels_full < 0, return_indices=True)
        near_fill = unlab & (dist <= cs * 2)
        labels_full[near_fill] = labels_full[idx[0][near_fill], idx[1][near_fill]]
    labels_full[~valid] = -1

    # Pass 4: Full-resolution 2-band blended rendering (each used photo opened once)
    log(f"Pass 4: rendering {H}x{W} mosaic from {len(used_ids)} photos (2-band blend sigma={s_low:.1f}/{s_high:.1f} px) ...")
    acc_low = np.zeros((H, W, 3), dtype=np.float32)
    w_low = np.zeros((H, W), dtype=np.float32)
    acc_high = np.zeros((H, W, 3), dtype=np.float32)
    w_high = np.zeros((H, W), dtype=np.float32)
    pad = int(np.ceil(2.5 * s_low))
    lock = threading.Lock()
    done_cnt = [0]

    def _render_one(iid: int):
        hard = (labels_full == iid) & valid
        if not hard.any():
            return
        rows = np.where(hard.any(axis=1))[0]
        cols = np.where(hard.any(axis=0))[0]
        r0, r1 = max(0, int(rows[0]) - pad), min(H, int(rows[-1]) + 1 + pad)
        c0, c1 = max(0, int(cols[0]) - pad), min(W, int(cols[-1]) + 1 + pad)

        hard_b = hard[r0:r1, c0:c1]
        valid_b = valid[r0:r1, c0:c1]
        # Blend region: within `pad` pixels of the hard patch
        dist_b = distance_transform_edt(~hard_b)
        blend_b = valid_b & (dist_b <= pad)
        if not blend_b.any():
            return

        im = rec.images[iid]
        cam = rec.cameras[im.camera_id]
        T = im.cam_from_world()
        R, t = T.rotation.matrix(), np.asarray(T.translation)
        c = im.projection_center()

        # Build z-buffer for this camera so blend-border pixels never sample through foreground occluders
        occ_cell = max(8, cam.width // 250)
        near_z = _within(z_pts_all, c)
        near_occ = occ_arr[_within(occ_arr, c)] if occ_arr is not None else None
        zmin = _build_zbuffer(cam, R, t, z_pts_all[near_z], near_occ, occ_cell, max_dist, margin)
        zh, zw = zmin.shape

        b_rc = np.argwhere(blend_b)
        p_b = pts[r0 + b_rc[:, 0], c0 + b_rc[:, 1]]
        n_b = normals[r0 + b_rc[:, 0], c0 + b_rc[:, 1]]
        idx_rel, uv, depth, _ = _project_points(cam, R, t, p_b, margin=margin * 0.5)
        if not len(idx_rel):
            return
        ray = (p_b[idx_rel] - c) / np.maximum(depth[:, None], 1e-6)
        facing = -np.einsum("ij,ij->i", ray, n_b[idx_rel])
        cx = np.clip((uv[:, 0] // occ_cell).astype(np.int32), 0, zw - 1)
        cy = np.clip((uv[:, 1] // occ_cell).astype(np.int32), 0, zh - 1)
        vis = (facing >= min_cos * 0.5) & (depth <= zmin[cy, cx] + occ_tol) & (depth <= max_dist)
        if not vis.any():
            return
        idx_vis = idx_rel[vis]
        uv_vis = uv[vis]

        with Image.open(image_dir / im.name) as f:
            img = np.asarray(f.convert("RGB"))
        if img.shape[1] != cam.width or img.shape[0] != cam.height:
            raise ValueError(f"{im.name}: image is {img.shape[1]}x{img.shape[0]}, camera model {cam.width}x{cam.height}")

        sampled = _bilinear(img, uv_vis).astype(np.float32) * gains[iid][None, :]

        bh, bw = r1 - r0, c1 - c0
        vis_mask = np.zeros((bh, bw), dtype=np.float32)
        rgb_b = np.zeros((bh, bw, 3), dtype=np.float32)
        vr, vc = b_rc[idx_vis, 0], b_rc[idx_vis, 1]
        vis_mask[vr, vc] = 1.0
        rgb_b[vr, vc] = sampled

        # Smooth weights from hard mask, masked to pixels actually visible in this camera
        hard_f = hard_b.astype(np.float32)
        wl = gaussian_filter(hard_f, sigma=s_low) * vis_mask
        wh = gaussian_filter(hard_f, sigma=s_high) * vis_mask

        # Normalized 2-band decomposition (low = wide Gaussian, high = residual detail)
        den = gaussian_filter(vis_mask, sigma=s_low)
        low_b = np.empty_like(rgb_b)
        for ch in range(3):
            low_b[..., ch] = gaussian_filter(rgb_b[..., ch], sigma=s_low) / np.maximum(den, 1e-6)
        high_b = rgb_b - low_b

        with lock:
            acc_low[r0:r1, c0:c1] += low_b * wl[..., None]
            w_low[r0:r1, c0:c1] += wl
            acc_high[r0:r1, c0:c1] += high_b * wh[..., None]
            w_high[r0:r1, c0:c1] += wh
            done_cnt[0] += 1
            if done_cnt[0] % 15 == 0 or done_cnt[0] == len(used_ids):
                log(f"  rendered {done_cnt[0]}/{len(used_ids)} photos")

    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        list(pool.map(_render_one, used_ids))

    seen_full = valid & (w_low > 1e-4) & (w_high > 1e-4)
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    if seen_full.any():
        low_out = acc_low[seen_full] / w_low[seen_full, None]
        high_out = acc_high[seen_full] / w_high[seen_full, None]
        rgba[seen_full, :3] = np.clip(low_out + high_out, 0, 255).astype(np.uint8)
        rgba[seen_full, 3] = 255

    stats = {
        "height": H,
        "width": W,
        "valid_px": int(valid.sum()),
        "coloured_px": int(seen_full.sum()),
        "coverage_pct": round(100.0 * seen_full.sum() / max(1, valid.sum()), 2),
        "used_photos": len(used_ids),
        "total_photos": len(images),
        "coarse_step": cs,
        "gain_min": round(float(min(g.min() for g in gains.values())), 3) if gains else 1.0,
        "gain_max": round(float(max(g.max() for g in gains.values())), 3) if gains else 1.0,
    }
    return rgba, labels_full, stats
