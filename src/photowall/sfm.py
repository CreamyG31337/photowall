"""Solve camera positions/orientations with COLMAP (pycolmap), anchored to the photos' RTK positions.

Everything runs in a LOCAL frame: grid coordinates minus an origin (median camera E/N, Z kept), so the solver
never sees 6-7 digit coordinates. The origin is saved in work/solve.json; target points must be shifted the
same way (see colour.py / cli.py).

1. extract SIFT features (CPU unless pycolmap was built with CUDA)
2. write each photo's RTK position into the database as a CARTESIAN pose prior (local frame)
3. match only photos taken near each other (spatial matching on those priors)
4. incremental mapping with the position priors in the bundle adjustment
5. similarity-align the result to the RTK positions (safety net + residual report)
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pycolmap

from .exif import Shot


@dataclass
class SolveResult:
    work: Path
    origin: tuple[float, float, float]
    n_photos: int
    n_registered: int
    n_points: int
    mean_reproj_px: float
    rtk_residual_median: float | None = None   # camera centre vs RTK position after alignment (m)
    rtk_residual_p90: float | None = None
    rtk_residual_max: float | None = None
    unregistered: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["work"] = str(self.work)
        return d


def umeyama(src: np.ndarray, tgt: np.ndarray):
    """Least-squares similarity tgt = s R src + t (Umeyama 1991). Works for coplanar points (not collinear)."""
    ms, mt = src.mean(0), tgt.mean(0)
    a, b = src - ms, tgt - mt
    U, D, Vt = np.linalg.svd(b.T @ a / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var)
    return s, R, mt - s * R @ ms


def robust_similarity(src: np.ndarray, tgt: np.ndarray, max_error: float = 1.0, trials: int = 500, seed: int = 0):
    """RANSAC over 3-point samples, then Umeyama on the inliers. Returns (s, R, t, inlier mask)."""
    rng = np.random.default_rng(seed)
    n = len(src)
    best = np.ones(n, bool)
    if n > 3:
        best_count = -1
        for _ in range(trials):
            idx = rng.choice(n, 3, replace=False)
            if np.linalg.matrix_rank(src[idx] - src[idx].mean(0), tol=1e-6) < 2:
                continue
            s, R, t = umeyama(src[idx], tgt[idx])
            err = np.linalg.norm((s * (R @ src.T)).T + t - tgt, axis=1)
            inl = err < max_error
            if inl.sum() > best_count:
                best, best_count = inl, inl.sum()
        if best.sum() < 3:
            best = np.ones(n, bool)
    s, R, t = umeyama(src[best], tgt[best])
    return s, R, t, best


def local_positions(shots: list[Shot], origin=None):
    """{name: local xyz} and the origin (median E, N; Z not shifted)."""
    pos = [s for s in shots if s.e is not None and s.z is not None]
    if origin is None:
        origin = (float(np.median([s.e for s in pos])), float(np.median([s.n for s in pos])), 0.0)
    loc = {s.name: np.array([s.e - origin[0], s.n - origin[1], s.z - origin[2]]) for s in pos}
    return loc, tuple(origin)


def _write_priors(db_path: Path, loc: dict, shots: list[Shot], default_std_h: float, default_std_v: float):
    std = {s.name: (s.std_e or default_std_h, s.std_n or default_std_h, s.std_z or default_std_v) for s in shots}
    db = pycolmap.Database.open(str(db_path))
    try:
        db.clear_pose_priors()
        for img in db.read_all_images():
            if img.name not in loc:
                continue
            # RTK std is often a few mm; the camera centre vs antenna and timing add more, so floor it at 5 cm / 10 cm
            sx, sy, sz = std[img.name]
            cov = np.diag([max(sx, default_std_h) ** 2, max(sy, default_std_h) ** 2, max(sz, default_std_v) ** 2])
            prior = pycolmap.PosePrior(position=loc[img.name], position_covariance=cov,
                                       coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN,
                                       corr_data_id=img.data_id)
            db.write_pose_prior(prior)
    finally:
        db.close()


def solve(image_dir, shots: list[Shot], work, *, camera_model: str = "OPENCV", camera_params: str = "",
          max_image_size: int = 3200, max_neighbors: int = 30, max_distance: float = 0.0,
          std_h: float = 0.05, std_v: float = 0.10, num_threads: int = -1, fresh: bool = True,
          log=print) -> SolveResult:
    """Solve the cameras. `shots` must be projected (exif.project). Writes work/database.db, work/sparse/*,
    work/aligned (COLMAP binary model in the local frame) and work/solve.json."""
    image_dir, work = Path(image_dir), Path(work)
    if fresh and work.exists():
        for p in ("database.db", "sparse", "aligned"):
            q = work / p
            if q.is_dir():
                shutil.rmtree(q)
            elif q.exists():
                q.unlink()
    work.mkdir(parents=True, exist_ok=True)
    db_path = work / "database.db"
    loc, origin = local_positions(shots)
    names = [s.name for s in shots if s.name in loc]
    log(f"{len(names)} photos with positions; local origin E {origin[0]:.3f} N {origin[1]:.3f}")

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    if camera_params:
        reader.camera_params = camera_params
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = max_image_size
    ext.num_threads = num_threads
    log("extracting features ...")
    pycolmap.extract_features(str(db_path), str(image_dir), image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext)
    _write_priors(db_path, loc, shots, std_h, std_v)

    pairing = pycolmap.SpatialPairingOptions()
    pairing.max_num_neighbors = max_neighbors
    if max_distance > 0:
        pairing.max_distance = max_distance
    log("matching nearby photos ...")
    pycolmap.match_spatial(str(db_path), pairing_options=pairing)

    opts = pycolmap.IncrementalPipelineOptions()
    opts.use_prior_position = True
    opts.num_threads = num_threads
    if camera_params:
        opts.ba_refine_focal_length = False
        opts.ba_refine_principal_point = False
        opts.ba_refine_extra_params = False
    log("solving cameras ...")
    sparse = work / "sparse"
    sparse.mkdir(exist_ok=True)
    recs = pycolmap.incremental_mapping(str(db_path), str(image_dir), str(sparse), options=opts)
    if not recs:
        raise RuntimeError("COLMAP could not register any photos (too little overlap or texture?)")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())

    reg = [im for im in rec.images.values() if im.has_pose and im.name in loc]
    if len(reg) >= 3:
        # Our own fit: COLMAP's estimate_sim3d rejects camera centres that lie in one plane, which is exactly what
        # passes along a wall face give (and its prior-position BA alignment fails the same way).
        src = np.array([im.projection_center() for im in reg])
        tgt = np.array([loc[im.name] for im in reg])
        s, R, t, _ = robust_similarity(src, tgt, max_error=max(1.0, 10 * max(std_h, std_v)))
        rec.transform(pycolmap.Sim3d(s, pycolmap.Rotation3d(R), t))
    res = np.array([np.linalg.norm(im.projection_center() - loc[im.name]) for im in reg]) if reg else np.array([])
    out = work / "aligned"
    out.mkdir(exist_ok=True)
    rec.write(str(out))
    regnames = {im.name for im in reg}
    result = SolveResult(work=work, origin=origin, n_photos=len(names), n_registered=len(reg),
                         n_points=rec.num_points3D(), mean_reproj_px=float(rec.compute_mean_reprojection_error()),
                         unregistered=[n for n in names if n not in regnames])
    if len(res):
        result.rtk_residual_median = float(np.median(res))
        result.rtk_residual_p90 = float(np.percentile(res, 90))
        result.rtk_residual_max = float(res.max())
    json.dump(result.to_json(), open(work / "solve.json", "w"), indent=1)
    log(f"registered {result.n_registered}/{result.n_photos} photos, {result.n_points} tie points, "
        f"reprojection {result.mean_reproj_px:.2f} px, camera vs RTK median {result.rtk_residual_median} m")
    return result


def load(work):
    """(reconstruction in the local frame, origin, shift) from a solved work folder. shift comes from register.py
    (0 if not registered): local survey point p corresponds to model point p - shift."""
    work = Path(work)
    rec = pycolmap.Reconstruction(str(work / "aligned"))
    meta = json.load(open(work / "solve.json"))
    reg = work / "register.json"
    shift = np.array(json.load(open(reg))["shift"]) if reg.exists() else np.zeros(3)
    return rec, tuple(meta["origin"]), shift


def tie_points(rec, max_error_px: float = 2.0, min_track: int = 3) -> np.ndarray:
    """Well-observed sparse points (local frame), for registration."""
    pts = [p.xyz for p in rec.points3D.values() if p.error <= max_error_px and p.track.length() >= min_track]
    return np.array(pts).reshape(-1, 3)
