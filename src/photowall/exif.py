"""Read DJI drone photo tags (EXIF GPS + DJI XMP) into Shot records, and project them to a grid.

DJI writes the RTK position, the gimbal angles and the laser rangefinder (LRF) hit into the XMP packet
(`drone-dji:*`); plain EXIF GPS is the fallback. Heights are whatever the drone was set to (often ellipsoidal):
`project(..., z_shift=)` or `photowall register` deals with the datum.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from PIL import Image

XMP_RE = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.S)
ATTR_RE = re.compile(r'drone-dji:(\w+)="([^"]*)"')
ELEM_RE = re.compile(r"<drone-dji:(\w+)>([^<]*)</drone-dji:\1>")
IMAGE_SUFFIXES = {".jpg", ".jpeg"}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _dms(t, ref):
    d = float(t[0]) + float(t[1]) / 60.0 + float(t[2]) / 3600.0
    return -d if ref in ("S", "W") else d


@dataclass
class Shot:
    path: str
    name: str
    width: int
    height: int
    time: str = ""
    model: str = ""
    source: str = ""            # DJI ImageSource: WideCamera / ZoomCamera / InfraredCamera
    focal_mm: float | None = None
    lat: float | None = None
    lon: float | None = None
    alt: float | None = None    # absolute altitude as tagged (drone's datum)
    rel_alt: float | None = None
    yaw: float | None = None    # gimbal, degrees clockwise from north
    pitch: float | None = None  # gimbal, degrees (-90 = straight down)
    roll: float | None = None
    gps_status: str = ""        # DJI GpsStatus, e.g. RTK
    rtk_flag: int | None = None  # 50 = RTK fixed, 34 = float, 16 = single point
    std_e: float | None = None  # RTK standard deviations (m)
    std_n: float | None = None
    std_z: float | None = None
    lrf_lat: float | None = None
    lrf_lon: float | None = None
    lrf_alt: float | None = None
    lrf_dist: float | None = None
    e: float | None = None      # grid coordinates after project()
    n: float | None = None
    z: float | None = None
    lrf_e: float | None = None
    lrf_n: float | None = None
    lrf_z: float | None = None

    @property
    def has_position(self) -> bool:
        return self.lat is not None and self.lon is not None and self.alt is not None

    @property
    def rtk_fixed(self) -> bool:
        return self.rtk_flag == 50

    @property
    def is_thermal(self) -> bool:
        return "infrared" in self.source.lower() or Path(self.name).stem.upper().endswith("_T")

    def row(self) -> dict:
        return asdict(self)


def read_xmp(path) -> dict[str, str]:
    """drone-dji:* tags of a photo (attribute or element form). Empty dict if there is no XMP packet."""
    with open(path, "rb") as f:
        head = f.read(1 << 20)  # the XMP APP1 segment sits near the start of the file
    m = XMP_RE.search(head)
    if not m:
        return {}
    xmp = m.group(0).decode("utf-8", "replace")
    tags = dict(ATTR_RE.findall(xmp))
    tags.update(ELEM_RE.findall(xmp))
    return tags


def read_shot(path, root=None) -> Shot:
    path = Path(path)
    with Image.open(path) as im:
        w, h = im.size
        ex = im.getexif()
    sub = ex.get_ifd(0x8769)
    gps = ex.get_ifd(0x8825)
    x = read_xmp(path)
    name = path.relative_to(root).as_posix() if root else path.name
    s = Shot(path=str(path), name=name, width=w, height=h,
             time=str(sub.get(0x9003) or ex.get(0x0132) or ""),
             model=str(x.get("DroneModel") or ex.get(0x0110) or "").strip("\x00 "),
             source=x.get("ImageSource", ""), focal_mm=_num(sub.get(0x920A)))
    s.lat, s.lon, s.alt = _num(x.get("GpsLatitude")), _num(x.get("GpsLongitude")), _num(x.get("AbsoluteAltitude"))
    if s.lat is None and 2 in gps and 4 in gps:
        s.lat, s.lon = _dms(gps[2], gps.get(1, "N")), _dms(gps[4], gps.get(3, "E"))
        s.alt = _num(gps.get(6))
    s.rel_alt = _num(x.get("RelativeAltitude"))
    s.yaw, s.pitch, s.roll = (_num(x.get(k)) for k in ("GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree"))
    s.gps_status = x.get("GpsStatus", "")
    flag = _num(x.get("RtkFlag"))
    s.rtk_flag = int(flag) if flag is not None else None
    s.std_e, s.std_n, s.std_z = (_num(x.get(k)) for k in ("RtkStdLon", "RtkStdLat", "RtkStdHgt"))
    s.lrf_lat, s.lrf_lon = _num(x.get("LRFTargetLat")), _num(x.get("LRFTargetLon"))
    s.lrf_alt, s.lrf_dist = _num(x.get("LRFTargetAbsAlt")), _num(x.get("LRFTargetDistance"))
    # no return (out of range, sky): DJI writes distance 0 and target 0,0, or a status other than Normal
    status = x.get("LRFStatus", "Normal")
    if status.lower() != "normal" or not s.lrf_dist or not s.lrf_lat or not s.lrf_lon:
        s.lrf_lat = s.lrf_lon = s.lrf_alt = s.lrf_dist = None
    return s


def find_images(folder) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def read_shots(folder, include_thermal=False) -> list[Shot]:
    """Every JPG under folder (recursive). Thermal frames are left out unless asked for."""
    folder = Path(folder)
    shots = [read_shot(p, folder) for p in find_images(folder)]
    return [s for s in shots if include_thermal or not s.is_thermal]


def project(shots, crs: str, src_crs: str = "EPSG:4326", z_shift: float = 0.0) -> list[Shot]:
    """Fill e/n/z (and the LRF hit) in `crs`. z = tagged altitude + z_shift (datum correction, if known)."""
    from pyproj import Transformer
    t = Transformer.from_crs(src_crs, crs, always_xy=True)
    for s in shots:
        if s.has_position:
            s.e, s.n = t.transform(s.lon, s.lat)
            s.z = s.alt + z_shift
        if s.lrf_lat is not None and s.lrf_lon is not None:
            s.lrf_e, s.lrf_n = t.transform(s.lrf_lon, s.lrf_lat)
            s.lrf_z = None if s.lrf_alt is None else s.lrf_alt + z_shift
    return shots


SHOT_FIELDS = [f.name for f in fields(Shot)]
