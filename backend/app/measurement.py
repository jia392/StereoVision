"""Measure immutable frame XYZ; invalid depth is never interpolated or fabricated."""

import numpy as np


def measure(frame, points, region=None, warning=None):
    """Read XYZ from one frozen frame and reject invalid pixels explicitly.
    """
    xyz = frame["xyz"]
    if xyz is None:
        raise ValueError("Metric measurement requires valid matching calibration")
    h, w = xyz.shape[:2]
    out = []
    for x, y in points:
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Point outside image")
        p = xyz[y, x]
        if not np.isfinite(p).all():
            raise ValueError(f"Invalid depth at ({x},{y})")
        if (
            frame.get("measurement_mask") is not None
            and not frame["measurement_mask"][y, x]
        ):
            raise ValueError(
                f"Depth has no independent measurement support at ({x},{y})"
            )
        out.append(p.tolist())
    # Euclidean distance uses all three metric coordinates, not just forward depth difference.
    result = {
        "points_m": out,
        "distance_m": float(np.linalg.norm(np.array(out[0]) - out[1]))
        if len(out) == 2
        else None,
    }
    if region:
        x1, y1, x2, y2 = region
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Invalid region")
        z = xyz[y1:y2, x1:x2, 2]
        valid = np.isfinite(z)
        if frame.get("measurement_mask") is not None:
            valid &= frame["measurement_mask"][y1:y2, x1:x2]
        # Region statistics include supported observations only; missing pixels are not filled.
        z = z[valid]
        if not len(z):
            raise ValueError("Region contains no valid depth")
        result["region"] = {
            "count": len(z),
            "median_m": float(np.median(z)),
            "nearest_m": float(z.min()),
            "farthest_m": float(z.max()),
        }
    depths = [p[2] for p in out]
    if result.get("region"):
        depths.append(result["region"]["nearest_m"])
    result["warning"] = bool(warning is not None and depths and min(depths) < warning)
    return result
