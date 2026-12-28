"""Validate full-image geometry and fuse only independently corroborated scan surfaces."""

import numpy as np

from .calibration import rectified_camera_matrix
from . import cloud, reconstruction

# Fusion preserves raw observations; registration keeps its separate coarse-to-fine clouds.
FUSION_INPUT_VOXEL_M = 0.0
FUSION_VOXEL_M = 0.001


def observed(frame):
    """Return raw stereo XYZ and its independent measurement support."""
    xyz = reconstruction.motion_geometry(frame)
    return xyz, frame["measurement_mask"] & np.isfinite(xyz).all(axis=2)


def compare(points, transform, target, object_region=None):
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
    if object_region is not None:
        # Surface fusion needs object membership as well as independent depth agreement.
        # Pose validation deliberately keeps using the full stationary scene.
        x0, y0, x1, y1 = object_region
        inside &= (
            (x >= int(x0 * w))
            & (x < int(np.ceil(x1 * w)))
            & (y >= int(y0 * h))
            & (y < int(np.ceil(y1 * h)))
        )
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


def validate_pair(source, target, transform, object_balanced=False):
    """Require broad bidirectional support in addition to local feature and ICP checks."""
    metrics = {}
    for name, a, b, pose in (
        ("forward", source, target, transform),
        ("reverse", target, source, np.linalg.inv(transform)),
    ):
        xyz, mask = observed(a)
        if not object_balanced:
            points = xyz[mask]
            if len(points):
                points = points[
                    np.linspace(0, len(points) - 1, min(len(points), 6000), dtype=int)
                ]
        else:
            # Preserve measured object coverage when the surrounding scene dominates the image.
            # Keep the same total sample budget and all existing depth/cell acceptance limits.
            h, w = mask.shape
            x0, y0, x1, y1 = a.get("object_region", [0, 0, 1, 1])
            object_mask = np.zeros_like(mask)
            object_mask[
                int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))
            ] = True
            object_points = xyz[mask & object_mask]
            background_points = xyz[mask & ~object_mask]
            count = min(len(object_points), 3000)
            if len(background_points) < 6000 - count:
                count = min(len(object_points), 6000 - len(background_points))
            rng = np.random.default_rng(29)
            foreground = object_points[
                rng.choice(len(object_points), count, replace=False)
            ]
            background_count = min(len(background_points), 6000 - count)
            background = background_points[
                rng.choice(len(background_points), background_count, replace=False)
            ]
            points = np.concatenate([foreground, background])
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


def optimize_poses(poses, adjacency, frames, root, object_guard=None):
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
                    if object_guard is not None:
                        object_guard.preserves(
                            frames(source),
                            frames(target),
                            np.linalg.inv(poses[target]) @ poses[source],
                            np.linalg.inv(proposed[target]) @ proposed[source],
                        )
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


def object_samples(frame):
    """Split independently measured object pixels into fitting and held-out validation sets."""
    xyz, mask = observed(frame)
    h, w = mask.shape
    x0, y0, x1, y1 = frame.get("object_region", [0, 0, 1, 1])
    rectangle = np.zeros_like(mask)
    rectangle[
        int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))
    ] = True
    rows, cols = np.nonzero(mask & rectangle)
    # Validation pixels never participate in ICP fitting or voxel centroid estimation.
    fitting = (rows + cols) % 2 == 0
    return xyz[rows[fitting], cols[fitting]], xyz[rows[~fitting], cols[~fitting]]


def refine_poses(poses, adjacency, frames, root, object_guard=None):
    """Refine accepted scan poses at smaller scales, retaining only independently validated gains."""
    lib = cloud.o3d()
    registration = lib.pipelines.registration

    def point_cloud(points):
        """Wrap raw metric samples for local registration without changing stored depth."""
        result = lib.geometry.PointCloud()
        result.points = lib.utility.Vector3dVector(points)
        return result

    def residual(source, target, pose):
        """Measure symmetric held-out surface error and overlap at a fixed distance threshold."""
        forward = registration.evaluate_registration(source, target, 0.012, pose)
        reverse = registration.evaluate_registration(
            target, source, 0.012, np.linalg.inv(pose)
        )
        return (forward.inlier_rmse + reverse.inlier_rmse) / 2, min(
            forward.fitness, reverse.fitness
        )

    refined = {node: pose.copy() for node, pose in poses.items()}
    details = []
    for node in sorted(poses):
        if node == root:
            continue
        neighbors = sorted(
            (other for other in adjacency[node] if other in refined),
            key=lambda other: -adjacency[node][other][1],
        )[:1]
        if not neighbors:
            continue
        fit, held = object_samples(frames(node))
        target_fit, target_held = [], []
        for other in neighbors:
            a, b = object_samples(frames(other))
            pose = refined[other]
            target_fit.append(a @ pose[:3, :3].T + pose[:3, 3])
            target_held.append(b @ pose[:3, :3].T + pose[:3, 3])
        target_fit, target_held = (
            np.concatenate(target_fit),
            np.concatenate(target_held),
        )
        if min(len(fit), len(held), len(target_fit), len(target_held)) < 100:
            continue
        source, target = point_cloud(fit), point_cloud(target_fit)
        check_source, check_target = point_cloud(held), point_cloud(target_held)
        initial = refined[node]
        before, overlap = residual(check_source, check_target, initial)
        proposed = initial.copy()
        # Coarse-to-fine matching reduces quantization bias without widening any acceptance limit.
        for voxel, distance in ((0.006, 0.020), (0.003, 0.012), (0.0015, 0.008)):
            result = registration.registration_icp(
                source.voxel_down_sample(voxel),
                target.voxel_down_sample(voxel),
                distance,
                proposed,
                registration.TransformationEstimationPointToPoint(),
                registration.ICPConvergenceCriteria(max_iteration=25),
            )
            proposed = np.asarray(result.transformation)
        after, new_overlap = residual(check_source, check_target, proposed)
        change = proposed @ np.linalg.inv(initial)
        angle = np.arccos(np.clip((np.trace(change[:3, :3]) - 1) / 2, -1, 1))
        # More points alone cannot justify a pose update: unseen samples must fit better.
        if (
            not np.isfinite(proposed).all()
            or np.linalg.norm(change[:3, 3]) > 0.01
            or angle > np.deg2rad(2)
            or overlap < 0.3
            or new_overlap < max(0.3, overlap - 0.005)
            or before - after < max(0.00005, before * 0.02)
        ):
            continue
        try:
            for other in adjacency[node]:
                if other not in refined:
                    continue
                if object_guard is not None:
                    object_guard.preserves(
                        frames(node),
                        frames(other),
                        np.linalg.inv(refined[other]) @ initial,
                        np.linalg.inv(refined[other]) @ proposed,
                    )
                baseline = validate_pair(
                    frames(node), frames(other), np.linalg.inv(refined[other]) @ initial
                )
                updated = validate_pair(
                    frames(node),
                    frames(other),
                    np.linalg.inv(refined[other]) @ proposed,
                )
                if any(
                    updated[name + "_depth_ratio"]
                    < baseline[name + "_depth_ratio"] - 0.01
                    or updated[name + "_depth_tests"]
                    < baseline[name + "_depth_tests"] * 0.8
                    for name in ("forward", "reverse")
                ):
                    raise ValueError("Full-scene validation worsened")
        except (ValueError, RuntimeError):
            continue
        refined[node] = proposed.copy()
        details.append(
            dict(
                node=node,
                before_rmse_m=before,
                after_rmse_m=after,
                before_overlap=overlap,
                after_overlap=new_overlap,
            )
        )
    return refined, details


def object_observations(frame, region, near, far, voxel=FUSION_INPUT_VOXEL_M):
    """Build scan-only geometry from supported raw stereo, leaving the dense frame untouched."""
    xyz, valid = observed(frame)
    # Recovery is scan-local; target confirmation continues to use the original observed() mask.
    valid = valid | (
        frame.get("scan_recovered_mask", np.zeros_like(valid))
        & np.isfinite(xyz).all(axis=2)
    )
    h, w = valid.shape
    x0, y0, x1, y1 = region
    rectangle = np.zeros_like(valid)
    rectangle[
        int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))
    ] = True
    valid = valid & rectangle & (xyz[:, :, 2] >= near) & (xyz[:, :, 2] <= far)
    if np.count_nonzero(valid) < 100:
        raise ValueError(
            "物体选框内可靠原始深度点不足 100 个，不能作为多视角几何输入。"
        )
    lib = cloud.o3d()
    points = lib.geometry.PointCloud()
    points.points = lib.utility.Vector3dVector(xyz[valid].astype(float))
    points.colors = lib.utility.Vector3dVector(
        frame["left"][valid][:, ::-1].astype(float) / 255
    )
    # A zero spacing keeps every reliable observation for scan fusion.
    return points.voxel_down_sample(voxel) if voxel > 0 else points


def surface_matches(points, pose, target):
    """Find object-only raw-depth constraints with a tighter, depth-dependent uncertainty gate."""
    inverse = np.linalg.inv(pose)
    _, matched, _ = compare(
        points, inverse, target, target.get("object_region", [0, 0, 1, 1])
    )
    local = points[matched] @ inverse[:3, :3].T + inverse[:3, 3]
    k = rectified_camera_matrix(target["calibration"])
    x = np.rint(local[:, 0] * k[0, 0] / local[:, 2] + k[0, 2]).astype(int)
    y = np.rint(local[:, 1] * k[1, 1] / local[:, 2] + k[1, 2]).astype(int)
    raw, _ = observed(target)
    depth = raw[y, x, 2]
    calibration = target["calibration"]
    baseline = (
        calibration["baseline_m"]
        if calibration.get("rectified")
        else np.linalg.norm(calibration["T"])
    )
    # Stereo uncertainty grows quadratically with depth; a pose-noise floor avoids false precision.
    variance = 0.0025**2 + (0.5 * depth**2 / (k[0, 0] * baseline)) ** 2
    residual = depth - local[:, 2]
    accepted = np.abs(residual) <= np.clip(2 * np.sqrt(variance), 0.004, 0.012)
    return matched[accepted], residual[accepted], variance[accepted]


def fuse_supported(inputs, poses, frames, voxel=FUSION_VOXEL_M):
    """Fuse independently supported raw geometry without inserting points or smoothing positions."""
    all_points, all_colors, all_weights = [], [], []
    statistics = {}
    for node, local in inputs.items():
        points, colors = np.asarray(local.points), np.asarray(local.colors)
        pose = poses[node]
        world = points @ pose[:3, :3].T + pose[:3, 3]
        support = np.zeros(len(points), np.int32)
        for other, target_pose in poses.items():
            if other != node:
                matched, _, _ = surface_matches(world, target_pose, frames(other))
                support[matched] += 1
        valid = support > 0
        statistics[node] = dict(
            input_points=len(points),
            confirmed_points=int(valid.sum()),
        )
        all_points.append(world[valid])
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
