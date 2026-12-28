"""Prepare display-only samples and compact GPU input without changing stored point clouds."""

import numpy as np


def display_indices(count, limit=0):
    """Return stable, nested random samples without scanline-periodic stride artifacts."""
    if limit < 0:
        raise ValueError("显示点数不能小于零。")
    order = np.random.default_rng(20261229).permutation(count)
    return order[: min(count, limit)] if limit else order


def metadata(points):
    """Return transport metadata without building a large JSON coordinate list."""
    return dict(count=len(points.points), displayed=0, points=[], colors=[])


def preview(points, limit=120000):
    """Keep the JSON preview API compatible while removing fixed-interval sampling."""
    indices = display_indices(len(points.points), limit)
    return dict(
        count=len(points.points),
        displayed=len(indices),
        points=np.asarray(points.points)[indices].round(6).tolist(),
        colors=np.asarray(points.colors)[indices].round(4).tolist(),
    )


def packed(points, limit=0):
    """Pack existing XYZ/RGB as little-endian float32; zero limit includes every stored point."""
    indices = display_indices(len(points.points), limit)
    data = np.empty((len(indices), 6), dtype="<f4")
    data[:, :3] = np.asarray(points.points)[indices]
    data[:, 3:] = np.asarray(points.colors)[indices]
    return data.tobytes(), len(indices), len(points.points)
