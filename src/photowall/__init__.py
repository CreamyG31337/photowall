"""photowall: colour point sets (scanned walls, design faces) from RTK-tagged drone photos.

Steps (each is a module and a `photowall <step>` command):
    exif      read DJI photo tags: RTK position, gimbal angles, laser rangefinder hit
    survey    where the photos were taken and where they looked (CSV + plan PNG), before any processing
    sfm       solve every camera's position/orientation with COLMAP (pycolmap), anchored to the RTK positions
    register  fit the solved model onto a reference survey (point cloud) to remove datum offsets
    colour    paint target points from the photo that sees each point best (occlusion-aware)
    ortho     build a coherent, colour-balanced orthomosaic on a 2D surface grid (2-band seam blend)
"""

__version__ = "0.1.0"
