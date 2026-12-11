# photowall

Colour scanned walls (or any set of 3D points) from RTK-tagged drone photos.

Drone flights often come back as photos only: no point cloud. When you already have the geometry (a laser scan, a
design surface, a sparse survey), you don't need a full photogrammetry package: you need to know exactly where
each photo was taken and where it looked, then take each point's colour from the photo that sees it best.
photowall does that with [COLMAP](https://github.com/colmap/colmap) (via `pycolmap`) and a few hundred lines of
numpy.

```
python -m photowall survey   PHOTOS --out survey --crs EPSG:3157        # where/what the photos are (no solving)
python -m photowall solve    PHOTOS --work work  --crs EPSG:3157        # camera solve anchored to the RTK tags
python -m photowall register work reference.laz                          # remove the datum offset
python -m photowall colour   work points.las --photos PHOTOS --out coloured.las
```

## Steps

- **survey**: reads every JPG's tags (DJI XMP: RTK position and std, gimbal yaw/pitch, laser rangefinder hit;
  EXIF GPS as a fallback), projects them, and writes `photos.csv`, `summary.json` and `plan.png` (positions coloured
  by pitch, view-direction arrows, rangefinder hits). Thermal frames are skipped unless `--include-thermal`.
- **solve**: SIFT features, matching only between photos taken near each other, incremental mapping with the RTK
  positions as priors, then a robust similarity fit of the cameras onto the RTK positions. Runs in a local frame
  (grid minus the median camera position; `work/solve.json` has the origin). COLMAP's own similarity estimate
  refuses camera positions that all lie in one plane (passes along a wall face), so photowall fits its own (Umeyama).
- **register**: translation-only fit of the solved tie points onto a reference survey. A coarse search over vertical
  shifts first (datum offsets of 10+ m are common: ellipsoidal vs orthometric heights), then point-to-plane
  refinement that only moves along directions the surfaces constrain (a straight wall and floor say nothing about
  the along-wall position, so the RTK position is kept there). `work/register.json` reports what was solved.
- **colour**: per photo, projects the points, keeps those in frame, in front, not hidden (depth buffer from the points
  themselves) and facing the camera; each point keeps its best photo (frontal, close, near the image centre);
  each chosen photo is then opened once and sampled. Output LAS with RGB; unseen points keep their colour.
- **ortho** (`photowall.ortho` Python API): builds a sharp, coherent, colour-balanced RGBA orthomosaic on any 2D
  surface grid (`height_field`, `surface_normals`, `build_mosaic`). Uses a per-camera z-buffer that can include
  foreground occluders (e.g. opposite wall, bridge), greedy weighted set-cover + Potts ICM patch selection (no
  per-pixel flickering), global pairwise RGB gain balancing, and 2-band Laplacian seam blending (smooth low-frequency
  exposure transition + sharp high-frequency texture transition).

## Notes

- `pycolmap` from PyPI is CPU-only on Windows: fine for camera solving (hours, not days, for a few thousand photos
  at `--max-image-size 3200`) and for colouring.
- Heights in DJI tags are whatever the drone was set to (often ellipsoidal). Pass `--z-shift` if known; otherwise
  `register` finds it.
- Tests (`pytest`) render a synthetic wall + floor from known cameras with a 5 m height error, then check the solve
  (camera vs "RTK" < 5 cm), the registration (offset back within 0.1 m) and the colours (mean error < 12/255).
