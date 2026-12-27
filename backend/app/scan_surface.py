"""Validate full-image geometry and fuse only independently corroborated scan surfaces."""

import numpy as np

from .calibration import rectified_camera_matrix
from . import cloud, reconstruction


def observed(frame):
    """Return raw stereo XYZ and its independent measurement support."""
    xyz = reconstruction.motion_geometry(frame)
    return xyz, frame["measurement_mask"] & np.isfinite(xyz).all(axis=2)


def compare(points, transform, target):
    """Project source geometry into an independent target depth image, accounting for occlusion."""
    xyz, mask = observed(target)
    projected = points @ transform[:3, :3].T + transform[:3, 3]
    k = rectified_camera_matrix(target["calibration"])
    z = projected[:, 2]
    safe = np.maximum(z, 1e-6)
    x = np.rint(projected[:, 0] * k[0, 0] / safe + k[0, 2]).astype(int)
    y = np.rint(projected[:, 1] * k[1, 1] / safe + k[1, 2]).astype(int)
    h, w = mask.shape
    inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    indices = np.flatnonzero(inside)
    indices = indices[mask[y[indices], x[indices]]]
    measured = xyz[y[indices], x[indices], 2]
    tolerance = np.minimum(0.03, 0.01 + 0.01 * measured)
    # A nearer target surface occludes the point; it does not prove that the point is wrong.
    visible = z[indices] <= measured + tolerance
    tested = indices[visible]
    residual = np.abs(z[indices] - measured)
    matched = indices[residual <= tolerance]
    cells = set(zip((x[matched] * 4 // w).tolist(), (y[matched] * 4 // h).tolist()))
    return tested, matched, len(cells)


def validate_pair(source, target, transform):
    """Require broad bidirectional support in addition to local feature and ICP checks."""
    metrics = {}
    for name, a, b, pose in (
        ("forward", source, target, transform),
        ("reverse", target, source, np.linalg.inv(transform)),
    ):
        xyz, mask = observed(a)
        points = xyz[mask]
        points = (
            points[np.linspace(0, len(points) - 1, min(len(points), 6000), dtype=int)]
            if len(points)
            else points
        )
        tested, matched, cells = compare(points, pose, b)
        ratio = len(matched) / max(len(tested), 1)
        metrics.update(
            {
                name + "_depth_tests": len(tested),
                name + "_depth_ratio": ratio,
                name + "_coverage_cells": cells,
            }
        )
        if len(tested) < 100 or len(matched) < 100 or ratio < 0.6 or cells < 4:
            raise reconstruction.RegistrationFailure(
                "scan_surface_failed",
                "surface",
                "Broad image depth agreement is insufficient despite local alignment",
                metrics,
            )
    return metrics


def optimize_poses(poses, adjacency, frames, root):
    """Refine the accepted pose graph and retain the original solution if validation worsens."""
    lib = cloud.o3d()
    registration = lib.pipelines.registration
    nodes = sorted(poses)
    mapping = {node: index for index, node in enumerate(nodes)}
    graph = registration.PoseGraph()
    for node in nodes:
        graph.nodes.append(registration.PoseGraphNode(poses[node]))
    for source in nodes:
        for target, (transform, weight, _) in adjacency[source].items():
            if target in mapping and source < target:
                graph.edges.append(
                    registration.PoseGraphEdge(
                        mapping[source],
                        mapping[target],
                        transform,
                        np.eye(6) * min(weight, 1000),
                        uncertain=False,
                    )
                )
    registration.global_optimization(
        graph,
        registration.GlobalOptimizationLevenbergMarquardt(),
        registration.GlobalOptimizationConvergenceCriteria(),
        registration.GlobalOptimizationOption(
            max_correspondence_distance=0.025, reference_node=mapping[root]
        ),
    )
    proposed = {
        node: np.asarray(graph.nodes[mapping[node]].pose).copy() for node in nodes
    }
    try:
        for node in nodes:
            change = np.linalg.inv(poses[node]) @ proposed[node]
            angle = np.arccos(np.clip((np.trace(change[:3, :3]) - 1) / 2, -1, 1))
            if (
                not np.isfinite(change).all()
                or np.linalg.norm(change[:3, 3]) > 0.05
                or angle > np.deg2rad(10)
            ):
                return poses, False
        for source in nodes:
            for target in adjacency[source]:
                if target in mapping and source < target:
                    before = validate_pair(
                        frames(source),
                        frames(target),
                        np.linalg.inv(poses[target]) @ poses[source],
                    )
                    after = validate_pair(
                        frames(source),
                        frames(target),
                        np.linalg.inv(proposed[target]) @ proposed[source],
                    )
                    if any(
                        after[name + "_depth_ratio"]
                        < before[name + "_depth_ratio"] - 0.01
                        or after[name + "_depth_tests"]
                        < before[name + "_depth_tests"] * 0.8
                        for name in ("forward", "reverse")
                    ):
                        return poses, False
    except (ValueError, RuntimeError):
        return poses, False
    return proposed, True


def fuse_supported(inputs, poses, frames, voxel=0.004):
    """Fuse corroborated surfaces with depth-weighted voxel averages, preserving local clouds."""
    all_points, all_colors, all_weights = [], [], []
    statistics = {}
    for node, local in inputs.items():
        points, colors = np.asarray(local.points), np.asarray(local.colors)
        support = np.zeros(len(points), np.int32)
        for other in poses:
            if other == node:
                continue
            _, matched, _ = compare(
                points, np.linalg.inv(poses[other]) @ poses[node], frames(other)
            )
            support[matched] += 1
        valid = support > 0
        statistics[node] = dict(
            input_points=len(points), confirmed_points=int(valid.sum())
        )
        all_points.append(points[valid] @ poses[node][:3, :3].T + poses[node][:3, 3])
        all_colors.append(colors[valid])
        all_weights.append(support[valid] / np.maximum(points[valid, 2] ** 2, 0.01))
    points, colors, weights = (
        np.concatenate(all_points),
        np.concatenate(all_colors),
        np.concatenate(all_weights),
    )
    if len(points) < 100:
        raise reconstruction.RegistrationFailure(
            "scan_surface_failed",
            "surface",
            "Too few cross-view confirmed surface points",
            dict(confirmed_points=len(points)),
        )
    _, inverse = np.unique(
        np.floor(points / voxel).astype(np.int64), axis=0, return_inverse=True
    )
    total = np.bincount(inverse, weights=weights)
    xyz = np.column_stack(
        [
            np.bincount(inverse, weights=points[:, axis] * weights) / total
            for axis in range(3)
        ]
    )
    rgb = np.column_stack(
        [
            np.bincount(inverse, weights=colors[:, axis] * weights) / total
            for axis in range(3)
        ]
    )
    lib = cloud.o3d()
    result = lib.geometry.PointCloud()
    result.points = lib.utility.Vector3dVector(xyz)
    result.colors = lib.utility.Vector3dVector(rgb)
    return result, statistics
