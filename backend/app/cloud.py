"""Create RGB point clouds and apply explicit geometric filters using Open3D."""

import numpy as np
from .calibration import rectified_camera_matrix


def o3d():
    """Load Open3D on demand and explain how to install a missing dependency.
    """
    try:
        import open3d as lib
    except ImportError:
        raise ValueError(
            "Open3D is not installed. Run pip install -r backend/requirements.txt"
        )
    return lib


def from_frame(f):
    """Assign rectified-left RGB to valid metric points.
    """
    if f["xyz"] is None:
        raise ValueError("A calibrated depth frame is required")
    lib = o3d()
    p = lib.geometry.PointCloud()
    mask = f["mask"]
    p.points = lib.utility.Vector3dVector(f["xyz"][mask].astype(float))
    # OpenCV stores BGR bytes; Open3D expects normalized RGB in the same order as XYZ samples.
    p.colors = lib.utility.Vector3dVector(f["left"][mask][:, ::-1].astype(float) / 255)
    if len(p.points) < 20:
        raise ValueError("Too few valid points")
    return p


def filter_cloud(
    p, voxel=0.0, outliers=False, z_min=0.0, z_max=1000.0, roi=None, plane=False
):
    """Apply the requested depth crop, plane removal, sampling, and noise cleanup.
    """
    a = np.asarray(p.points)
    mask = (a[:, 2] >= z_min) & (a[:, 2] <= z_max)
    if roi:
        lo = np.array(roi[:3])
        hi = np.array(roi[3:])
        mask &= ((a >= lo) & (a <= hi)).all(axis=1)
    p = p.select_by_index(np.flatnonzero(mask).tolist())
    if plane and len(p.points) > 50:
        _, idx = p.segment_plane(
            distance_threshold=0.005, ransac_n=3, num_iterations=500
        )
        p = p.select_by_index(idx, invert=True)
    if voxel > 0:
        p = p.voxel_down_sample(voxel)
    if outliers and len(p.points) > 30:
        p, _ = p.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if len(p.points) < 20:
        raise ValueError("Filtering left fewer than 20 points")
    return p


def preview(p, limit=120000):
    """Return a bounded browser preview while retaining the complete stored cloud.
    """
    a = np.asarray(p.points)
    c = np.asarray(p.colors)
    # This sampling affects transport and rendering only, not the stored full-resolution cloud.
    indices = np.linspace(0, len(a) - 1, min(len(a), limit), dtype=np.int64)
    return dict(
        count=len(a),
        displayed=len(indices),
        points=a[indices].round(6).tolist(),
        colors=c[indices].round(4).tolist(),
    )


def source_context(calibration, quality):
    """Describe the original camera and source support, without changing cloud geometry.
    """
    if not calibration:
        return {}
    matrix = rectified_camera_matrix(calibration)
    width, height = calibration["image_size"]
    supported = float(quality.get("measurement_valid_ratio", 0))
    estimated = float(quality.get("estimated_ratio", 0))
    dense = supported + estimated
    return dict(
        source_camera=dict(
            width=width,
            height=height,
            fx=float(matrix[0, 0]),
            fy=float(matrix[1, 1]),
            cx=float(matrix[0, 2]),
            cy=float(matrix[1, 2]),
        ),
        source_quality=dict(
            supported_ratio=supported,
            estimated_ratio=estimated,
            dense_ratio=dense,
            source_points=round(dense * width * height),
            supported_points=round(supported * width * height),
            estimated_points=round(estimated * width * height),
        ),
    )
