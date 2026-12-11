"""DJI tag reading on a made-up photo (XMP packet inserted after SOI, EXIF GPS as fallback)."""
import struct

import numpy as np
from PIL import Image

from photowall import exif, survey

XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/"
 drone-dji:ImageSource="WideCamera" drone-dji:GpsStatus="RTK" drone-dji:RtkFlag="50"
 drone-dji:GpsLatitude="+45.000100000" drone-dji:GpsLongitude="-100.000200000"
 drone-dji:AbsoluteAltitude="+150.250" drone-dji:RelativeAltitude="+12.500"
 drone-dji:GimbalYawDegree="+90.00" drone-dji:GimbalPitchDegree="-45.00" drone-dji:GimbalRollDegree="+0.00"
 drone-dji:RtkStdLon="0.00300" drone-dji:RtkStdLat="0.00200" drone-dji:RtkStdHgt="0.00600"
 drone-dji:LRFTargetLat="45.0001" drone-dji:LRFTargetLon="-99.9998" drone-dji:LRFTargetAbsAlt="135.0"
 drone-dji:LRFTargetDistance="20.0"/></rdf:RDF></x:xmpmeta>"""


def _photo(path, xmp=True, gps=False):
    im = Image.fromarray(np.zeros((40, 60, 3), np.uint8))
    ex = Image.Exif()
    if gps:
        ex.get_ifd(0x8825).update({1: "N", 2: (45.0, 0.0, 0.36), 3: "W", 4: (100.0, 0.0, 0.72), 6: 151.0})
    im.save(path, exif=ex)
    if xmp:
        raw = path.read_bytes()
        payload = b"http://ns.adobe.com/xap/1.0/\x00" + XMP.encode()
        path.write_bytes(raw[:2] + b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload + raw[2:])


def test_reads_dji_xmp(tmp_path):
    _photo(tmp_path / "DJI_0001_V.JPG")
    s = exif.read_shot(tmp_path / "DJI_0001_V.JPG")
    assert (s.width, s.height) == (60, 40)
    assert s.lat == 45.0001 and s.lon == -100.0002 and s.alt == 150.25
    assert s.rtk_fixed and s.gps_status == "RTK" and s.std_z == 0.006
    assert s.yaw == 90.0 and s.pitch == -45.0 and s.lrf_dist == 20.0
    assert not s.is_thermal


def test_lrf_without_return_is_dropped(tmp_path):
    p = tmp_path / "d_V.JPG"
    _photo(p)
    raw = p.read_bytes().replace(b'LRFTargetDistance="20.0"', b'LRFTargetDistance="0.00"')
    p.write_bytes(raw)
    s = exif.read_shot(p)
    assert s.lrf_dist is None and s.lrf_lat is None and s.lat == 45.0001


def test_exif_gps_fallback_and_thermal_filter(tmp_path):
    _photo(tmp_path / "a_V.JPG", xmp=False, gps=True)
    _photo(tmp_path / "b_T.JPG")
    shots = exif.read_shots(tmp_path)
    assert [s.name for s in shots] == ["a_V.JPG"]
    assert abs(shots[0].lat - 45.0001) < 1e-9 and abs(shots[0].lon + 100.0002) < 1e-9


def test_project_and_survey(tmp_path):
    _photo(tmp_path / "c_V.JPG")
    shots = exif.project(exif.read_shots(tmp_path), "EPSG:32614", z_shift=-10.0)
    s = shots[0]
    assert s.z == 140.25 and s.lrf_z == 125.0
    assert abs(s.lrf_e - s.e - 31.5) < 0.1           # 0.0004 deg of longitude at 45N, east of the camera
    summ = survey.summary(shots)
    assert summ["photos"] == 1 and summ["rtk_fixed"] == 1
    survey.write_csv(shots, tmp_path / "photos.csv")
    survey.plot_plan(shots, tmp_path / "plan.png")
    assert (tmp_path / "plan.png").stat().st_size > 1000
