"""photowall command line. Run `python -m photowall <step> -h` for each step's options.

    survey    PHOTOS --out DIR --crs EPSG:xxxx      tags -> photos.csv, plan.png, summary.json (minutes, no solving)
    solve     PHOTOS --work DIR --crs EPSG:xxxx     COLMAP camera solve anchored to RTK (hours for 1000s of photos)
    register  WORK REF.las|laz|csv                  fit the solved model to a reference survey (datum offset)
    colour    WORK POINTS.las|laz|csv --out OUT.las paint the points from the photos
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _read_points(path, max_points: int = 0, seed: int = 0):
    """Nx3 grid coordinates (+ RGB uint8 if the file has it) from LAS/LAZ or a P,N,E,Z / N,E,Z / x,y,z CSV."""
    path = Path(path)
    if path.suffix.lower() in (".las", ".laz"):
        import laspy
        las = laspy.read(path)
        xyz = np.c_[las.x, las.y, las.z]
        rgb = None
        if {"red", "green", "blue"} <= set(las.point_format.dimension_names):
            rgb = np.c_[las.red, las.green, las.blue]
            rgb = (rgb / 257 if rgb.max() > 255 else rgb).astype(np.uint8)
    else:
        import csv
        rows = []
        for r in csv.reader(open(path, newline="", errors="replace")):
            v = []
            for c in r:
                try:
                    v.append(float(c))
                except ValueError:
                    pass
            if len(v) >= 3:
                rows.append(v[-3:] if len(v) == 3 else v[1:4])   # x,y,z  or  P,N,E,Z (takes N,E,Z)
        a = np.array(rows)
        if len(r) >= 4:   # survey CSVs are N,E,Z -> x = E, y = N
            a = a[:, [1, 0, 2]]
        xyz, rgb = a, None
    if max_points and len(xyz) > max_points:
        keep = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[keep], None if rgb is None else rgb[keep]
    return xyz, rgb


def _write_las(path, xyz, rgb, crs_wkt=None):
    import laspy
    hdr = laspy.LasHeader(point_format=2, version="1.2")
    hdr.offsets = np.floor(xyz.min(0))
    hdr.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.red, las.green, las.blue = (rgb[:, k].astype(np.uint16) * 257 for k in range(3))
    las.write(path)


def cmd_survey(a):
    from . import exif, survey
    shots = exif.read_shots(a.photos, include_thermal=a.include_thermal)
    exif.project(shots, a.crs, a.src_crs, a.z_shift)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    survey.write_csv(shots, out / "photos.csv")
    s = survey.summary(shots)
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    if any(x.e is not None for x in shots):
        survey.plot_plan(shots, out / "plan.png", title=f"{Path(a.photos).name}: {len(shots)} photos")
    print(json.dumps(s, indent=1))


def cmd_solve(a):
    from . import exif, sfm, survey
    shots = exif.read_shots(a.photos, include_thermal=False)
    if a.only:
        shots = [s for s in shots if Path(s.name).match(a.only)]
    exif.project(shots, a.crs, a.src_crs, a.z_shift)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    survey.write_csv(shots, work / "photos.csv")
    res = sfm.solve(a.photos, shots, work, camera_model=a.camera_model, max_image_size=a.max_image_size,
                    max_neighbors=a.neighbors)
    print(json.dumps(res.to_json(), indent=1))


def cmd_register(a):
    from . import register, sfm
    rec, origin, _ = sfm.load(a.work)
    tp = sfm.tie_points(rec)
    ref, _ = _read_points(a.ref)
    ref = ref - np.array(origin)
    lo, hi = tp.min(0) - a.margin, tp.max(0) + a.margin
    lo[2], hi[2] = -np.inf, np.inf                              # keep all heights: the datum offset is unknown
    ref = ref[np.all((ref >= lo) & (ref <= hi), axis=1)]
    if len(ref) > a.max_ref:
        ref = ref[np.random.default_rng(0).choice(len(ref), a.max_ref, replace=False)]
    print(f"{len(tp)} tie points, {len(ref)} reference points")
    fit = register.fit_translation(tp, ref, z_range=(a.z_min, a.z_max), end=a.tolerance)
    fit["reference"] = str(a.ref)
    json.dump(fit, open(Path(a.work) / "register.json", "w"), indent=1)
    print(json.dumps(fit, indent=1))


def cmd_colour(a):
    from . import colour, sfm
    rec, origin, shift = sfm.load(a.work)
    xyz, rgb0 = _read_points(a.points)
    local = xyz - np.array(origin) - shift          # survey point -> model frame
    centres = np.array([im.projection_center() for im in rec.images.values() if im.has_pose])
    normals = None if a.no_normals else colour.estimate_normals(local, k=16, toward=centres)
    rgb, used = colour.colour_points(rec, a.photos, local, normals, max_dist=a.max_dist)
    unseen = used < 0
    rgb[unseen] = rgb0[unseen] if rgb0 is not None else 128
    _write_las(a.out, xyz, rgb)
    print(f"wrote {a.out}: {np.count_nonzero(~unseen)}/{len(xyz)} points coloured from photos")


def main(argv=None):
    p = argparse.ArgumentParser(prog="photowall", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def crs_args(q):
        q.add_argument("--crs", required=True, help="grid for the outputs, e.g. EPSG:3157 (NAD83(CSRS) / UTM zone 10N)")
        q.add_argument("--src-crs", default="EPSG:4326", help="CRS of the photo tags (default WGS 84 lat/lon)")
        q.add_argument("--z-shift", type=float, default=0.0, help="add to tagged heights (known datum offset)")

    q = sub.add_parser("survey", help="photo positions / directions / RTK quality, no solving")
    q.add_argument("photos"); q.add_argument("--out", required=True)
    q.add_argument("--include-thermal", action="store_true"); crs_args(q)
    q.set_defaults(func=cmd_survey)

    q = sub.add_parser("solve", help="COLMAP camera solve anchored to the RTK positions")
    q.add_argument("photos"); q.add_argument("--work", required=True)
    q.add_argument("--only", default="", help="glob on photo names (relative to PHOTOS), e.g. 'WEST/*'")
    q.add_argument("--camera-model", default="OPENCV")
    q.add_argument("--max-image-size", type=int, default=3200, help="longest side for feature extraction (px)")
    q.add_argument("--neighbors", type=int, default=30, help="match each photo with this many nearest photos")
    crs_args(q); q.set_defaults(func=cmd_solve)

    q = sub.add_parser("register", help="fit the solved model to a reference survey (translation only)")
    q.add_argument("work"); q.add_argument("ref", help="LAS/LAZ or CSV (P,N,E,Z / x,y,z) in the same grid")
    q.add_argument("--z-min", type=float, default=-30.0); q.add_argument("--z-max", type=float, default=30.0)
    q.add_argument("--tolerance", type=float, default=0.3, help="final match radius (m)")
    q.add_argument("--margin", type=float, default=20.0, help="crop the reference to the tie points +- this (m)")
    q.add_argument("--max-ref", type=int, default=2_000_000)
    q.set_defaults(func=cmd_register)

    q = sub.add_parser("colour", help="paint points from the photos")
    q.add_argument("work"); q.add_argument("points"); q.add_argument("--out", required=True)
    q.add_argument("--photos", required=True, help="the PHOTOS folder used for solve")
    q.add_argument("--max-dist", type=float, default=80.0, help="ignore photos further than this from a point (m)")
    q.add_argument("--no-normals", action="store_true", help="don't estimate normals (no facing test)")
    q.set_defaults(func=cmd_colour)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main(sys.argv[1:])
