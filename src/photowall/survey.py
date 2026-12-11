"""Before any processing: where were the photos taken, where did they look, how good is the RTK."""
from __future__ import annotations

import csv
from collections import Counter

import numpy as np

from .exif import SHOT_FIELDS, Shot


def summary(shots: list[Shot]) -> dict:
    pos = [s for s in shots if s.has_position]
    out = {
        "photos": len(shots),
        "with_position": len(pos),
        "rtk_fixed": sum(s.rtk_fixed for s in shots),
        "cameras": dict(Counter(f"{s.model} {s.source} {s.width}x{s.height}".strip() for s in shots)),
        "time_first": min((s.time for s in shots if s.time), default=""),
        "time_last": max((s.time for s in shots if s.time), default=""),
    }

    def rng(vals):
        v = [x for x in vals if x is not None]
        return [round(min(v), 3), round(max(v), 3)] if v else None

    out["alt"] = rng(s.alt for s in pos)
    out["rel_alt"] = rng(s.rel_alt for s in pos)
    out["pitch"] = rng(s.pitch for s in shots)
    out["lrf_dist"] = rng(s.lrf_dist for s in shots)
    for k in ("std_e", "std_n", "std_z"):
        v = [getattr(s, k) for s in shots if getattr(s, k) is not None]
        out[f"median_{k}"] = round(float(np.median(v)), 4) if v else None
    if any(s.e is not None for s in pos):
        out["e"] = rng(s.e for s in pos)
        out["n"] = rng(s.n for s in pos)
    return out


def write_csv(shots: list[Shot], path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHOT_FIELDS)
        w.writeheader()
        for s in shots:
            w.writerow(s.row())


def plot_plan(shots: list[Shot], path, title: str = "", lines=None, arrow: float = 6.0) -> None:
    """Plan of camera positions (colour = gimbal pitch) with view-direction arrows (horizontal part of the view,
    length = arrow x cos(pitch)) and the laser rangefinder hits. `lines`: optional [(xy Nx2 array, label, style)]
    to draw for context (alignment, wall lines, ...), in the same grid as the shots (project() first)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = [x for x in shots if x.e is not None]
    if not s:
        raise ValueError("no projected positions: run exif.project() first")
    e = np.array([x.e for x in s]); n = np.array([x.n for x in s])
    pitch = np.array([np.nan if x.pitch is None else x.pitch for x in s])
    yaw = np.radians([0.0 if x.yaw is None else x.yaw for x in s])
    horiz = np.cos(np.radians(np.nan_to_num(pitch, nan=-90.0)))
    fig, ax = plt.subplots(figsize=(17, 11))
    for xy, label, style in lines or []:
        ax.plot(xy[:, 0], xy[:, 1], style, lw=1.0, label=label)
    sc = ax.scatter(e, n, c=pitch, cmap="viridis", s=14, zorder=3)
    ax.quiver(e, n, arrow * horiz * np.sin(yaw), arrow * horiz * np.cos(yaw), angles="xy", scale_units="xy",
              scale=1, width=0.0012, color="#d1495b", alpha=0.7, zorder=2)
    hits = [(x.lrf_e, x.lrf_n) for x in s if x.lrf_e is not None]
    if hits:
        h = np.array(hits)
        ax.scatter(h[:, 0], h[:, 1], marker="x", s=8, color="#334155", alpha=0.6, label="laser rangefinder hit", zorder=2)
    plt.colorbar(sc, ax=ax, label="gimbal pitch (deg, -90 = straight down)", shrink=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_title(title or f"{len(s)} photos: camera positions and view directions")
    ax.grid(True, lw=0.3, alpha=0.5)
    if lines or hits:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
