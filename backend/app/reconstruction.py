"""Estimate camera motion from stereo geometry and fuse views in a shared coordinate frame."""

import copy

import cv2
import numpy as np

from .cloud import o3d, filter_cloud
from .calibration import rectified_camera_matrix, rectification_support


class RegistrationFailure(ValueError):
    """Carry stage-specific metrics to the API and persisted failed-attempt records."""

    def __init__(self, code, stage, message, metrics):
        """Attach the failed registration stage and finite diagnostic metrics to an error.

        Keep a machine-readable code and stage beside the user-facing message.
        Convert non-finite metric values to None before JSON serialization.
        """
        super().__init__(message)
        self.detail = dict(
            code=code,
            stage=stage,
            message=message,
            metrics={
                key: (
                    None
                    if isinstance(value, (float, np.floating))
                    and not np.isfinite(value)
                    else value
                )
                for key, value in metrics.items()
            },
        )


def scan_settings(settings, calibration, near):
    """Cover the requested metric near plane without changing global matching settings.

    Derive the disparity budget from focal length, baseline, and near distance.
    Return a settings copy so scan preparation does not alter live preferences.
    """
    matrix = rectified_camera_matrix(calibration)
    baseline = (
        calibration.get("baseline_m")
        if calibration.get("rectified")
        else np.linalg.norm(calibration["T"])
    )
    offset = (
        calibration["cx"] - calibration["cx_right"]
        if calibration.get("rectified")
        else 0
    )
    # Invert Z=fB/d at the near plane and round the search budget up to an OpenCV-compatible block.
    required = max(
        16,
        int(
            np.ceil(
                (matrix[0, 0] * baseline / near + offset + 8 - settings.min_disparity)
                / 16
            )
        )
        * 16,
    )
    width = calibration["image_size"][0]
    maximum = min(
        512, int((width - settings.min_disparity - settings.block_size - 1) // 16) * 16
    )
    selected = max(settings.num_disparities, required)
    if selected > maximum:
        raise RegistrationFailure(
            "scan_range_unavailable",
            "stereo",
            "Requested near distance exceeds the supported disparity budget",
            dict(
                required_disparities=required, maximum_disparities=maximum, near_m=near
            ),
        )
    return settings.model_copy(update={"num_disparities": selected})


def image_features(image):
    """Retain low-contrast printed detail, then remove repeated orientations at one pixel.

    Input is a rectified BGR image. Return unique SIFT keypoints and their
    descriptors, or None descriptors when the image provides no features.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points, descriptors = cv2.SIFT_create(
        nfeatures=3500, contrastThreshold=0.005
    ).detectAndCompute(gray, None)
    unique = {}
    for index, point in enumerate(points):
        key = tuple(np.rint(point.pt).astype(int))
        if key not in unique or point.response > points[unique[key]].response:
            unique[key] = index
    indices = sorted(unique.values())
    return [points[index] for index in indices], descriptors[
        indices
    ] if descriptors is not None else None


def motion_geometry(frame):
    """Use independent raw stereo geometry for localization, never WLS-inferred surfaces.

    Cache raw-disparity XYZ for localization and apply the saved depth limits.
    Dense WLS geometry remains available separately for object visualization.
    """
    if "raw_disparity" not in frame:
        return frame["xyz"]
    if "_motion_xyz" not in frame:
        frame["_motion_xyz"] = triangulate_pixels(
            frame,
            *np.meshgrid(
                np.arange(frame["left"].shape[1]), np.arange(frame["left"].shape[0])
            ),
            frame["raw_disparity"],
        )
    settings = frame.get("settings", {})
    points = frame["_motion_xyz"]
    valid = (points[:, :, 2] >= settings.get("min_depth", 0.1)) & (
        points[:, :, 2] <= settings.get("max_depth", 12)
    )
    return np.where(valid[:, :, None], points, np.nan)


def triangulate_pixels(frame, x, y, disparity):
    """Triangulate verified rectified correspondences using the calibrated metric baseline.

    Accept scalar or array pixel coordinates and pixel disparities.
    Return rectified left-camera XYZ in metres, with NaN for invalid denominators.
    """
    c = frame["calibration"]
    k = rectified_camera_matrix(c)
    baseline = c["baseline_m"] if c.get("rectified") else np.linalg.norm(c["T"])
    offset = c["cx_right"] - c["cx"] if c.get("rectified") else 0.0
    denominator = np.asarray(disparity, float) + offset
    with np.errstate(divide="ignore", invalid="ignore"):
        z = k[0, 0] * baseline / denominator
        xyz = np.stack(
            ((x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z), axis=-1
        )
    return np.where((denominator > 0)[..., None], xyz, np.nan).astype(np.float32)


def scene_features(frame):
    """Detect full-image features before sampling independent depth support.

    Detect across the full stationary scene before checking each keypoint
    for depth support; object cropping must not limit camera tracking features.
    """
    # Batch jobs reuse observations while keeping only a few complete metric frames in memory.
    if "_scene_features" in frame:
        return frame["_scene_features"]
    points, descriptors = image_features(frame["left"])
    support = frame.get("measurement_mask", frame["mask"]) & np.isfinite(
        motion_geometry(frame)
    ).all(axis=2)
    valid = np.array([support[round(p.pt[1]), round(p.pt[0])] for p in points], bool)
    return points, descriptors, valid


def sparse_stereo_geometry(frame, points, descriptors):
    """Recover additional anchors from actual stereo features, with independent image validation.

    Match actual left/right descriptors under epipolar and disparity bounds.
    Return one XYZ per left keypoint, leaving unsupported entries as NaN.
    """
    xyz = np.full((len(points), 3), np.nan, np.float32)
    if descriptors is None or "right" not in frame:
        return xyz
    right, dr = image_features(frame["right"])
    if dr is None or len(right) < 2 or len(points) < 2:
        return xyz
    left_xy = np.array([p.pt for p in points])
    right_xy = np.array([p.pt for p in right])
    disparity = left_xy[:, 0, None] - right_xy[None, :, 0]
    settings = frame.get("settings", {})
    minimum = settings.get("min_disparity", 0)
    maximum = minimum + settings.get("num_disparities", 96) - 1
    # Rectified correspondences should share a row and lie inside the configured disparity search.
    allowed = (
        (np.abs(left_xy[:, 1, None] - right_xy[None, :, 1]) <= 1.5)
        & (disparity > max(0, minimum))
        & (disparity <= maximum)
    ).astype(np.uint8)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {
        m.queryIdx: m.trainIdx
        for pair in matcher.knnMatch(dr, descriptors, k=2, mask=allowed.T.copy())
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    }
    left_support, right_support = rectification_support(
        frame["calibration"], tuple(frame["calibration"]["image_size"])
    )
    gray_left = cv2.cvtColor(frame["left"], cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(frame["right"], cv2.COLOR_BGR2GRAY)
    for pair in matcher.knnMatch(descriptors, dr, k=2, mask=allowed):
        if len(pair) != 2:
            continue
        m, n = pair
        if (
            m.distance >= 0.75 * n.distance
            or m.distance >= 200
            or reverse.get(m.trainIdx) != m.queryIdx
        ):
            continue
        a, b = left_xy[m.queryIdx], right_xy[m.trainIdx]
        xl, yl = np.rint(a).astype(int)
        xr, yr = np.rint(b).astype(int)
        if not left_support[yl, xl] or not right_support[yr, xr]:
            continue
        l = cv2.getRectSubPix(gray_left, (9, 9), tuple(a.astype(float))).astype(float)
        r = cv2.getRectSubPix(gray_right, (9, 9), tuple(b.astype(float))).astype(float)
        l -= l.mean()
        r -= r.mean()
        correlation = np.sum(l * r) / (np.linalg.norm(l) * np.linalg.norm(r) + 1e-9)
        if min(l.std(), r.std()) < 3 or correlation < 0.8:
            continue
        value = triangulate_pixels(frame, a[0], a[1], a[0] - b[0])
        if np.isfinite(value).all() and settings.get("min_depth", 0.1) <= value[
            2
        ] <= settings.get("max_depth", 12):
            xyz[m.queryIdx] = value
    return xyz


def reference_quality(frame):
    """Measure usable reference anchors before accepting an untrackable first view.

    Summarize feature counts, independent support, and disparity coverage.
    These values explain whether a captured frame can anchor subsequent views.
    """
    points, _, valid = scene_features(frame)
    return dict(
        image_features=len(points),
        reliable_features=int(valid.sum()),
        reliable_depth_ratio=float(frame.get("measurement_mask", frame["mask"]).mean()),
        num_disparities=frame.get("settings", {}).get("num_disparities"),
    )


def estimate_motion(current, previous):
    """Estimate metric 3D-to-2D motion; current depth is independently checked by ICP later.

    Use previous-frame metric anchors and current-frame image observations.
    Return a current-to-previous camera transform and stage metrics; reject
    inconsistent or poorly distributed pose estimates before fusion.
    """
    kp1, d1, valid1 = scene_features(current)
    kp2, d2, valid2 = scene_features(previous)
    metrics = dict(
        current_features=len(kp1),
        previous_features=len(kp2),
        current_reliable_features=int(valid1.sum()),
        previous_reliable_features=int(valid2.sum()),
    )
    if d1 is None or d2 is None or min(len(d1), len(d2)) < 20:
        raise RegistrationFailure(
            "scan_features_low", "features", "Too few distinct image features", metrics
        )
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(d1, d2, k=2)
    ratio = [
        m
        for pair in pairs
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    ]
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(d2, d1)}
    mutual = [m for m in ratio if reverse.get(m.trainIdx) == m.queryIdx]
    sparse = sparse_stereo_geometry(previous, kp2, d2)
    sparse_valid = np.isfinite(sparse).all(axis=1)
    # A previous-view 3D anchor is sufficient for PnP; current depth is checked later by ICP.
    supported = [m for m in mutual if valid2[m.trainIdx] or sparse_valid[m.trainIdx]]
    metrics.update(
        ratio_matches=len(ratio),
        mutual_matches=len(mutual),
        depth_matches=len(supported),
        both_depth_matches=sum(bool(valid1[m.queryIdx]) for m in supported),
        dense_depth_matches=sum(bool(valid2[m.trainIdx]) for m in supported),
        stereo_extra_depth_matches=sum(
            bool(not valid2[m.trainIdx] and sparse_valid[m.trainIdx]) for m in supported
        ),
    )
    if len(mutual) < 15:
        raise RegistrationFailure(
            "scan_matches_low",
            "matching",
            "Fewer than 15 mutual image matches",
            metrics,
        )
    if len(supported) < 15:
        raise RegistrationFailure(
            "scan_depth_low",
            "depth",
            "Fewer than 15 reference matches have independently supported depth",
            metrics,
        )
    source, pixels = [], []
    for m in supported:
        x, y = np.rint(kp2[m.trainIdx].pt).astype(int)
        source.append(
            motion_geometry(previous)[y, x]
            if valid2[m.trainIdx]
            else sparse[m.trainIdx]
        )
        pixels.append(kp1[m.queryIdx].pt)
    source, pixels = np.asarray(source, np.float64), np.asarray(pixels, np.float64)
    return pose_from_correspondences(source, pixels, current["calibration"], metrics)


def pose_from_correspondences(source, pixels, calibration, metrics):
    """Fit and validate metric PnP for both captured pairs and continuous tracks.

    source contains reference-frame XYZ and pixels contains current observations.
    Return current-to-reference pose with unchanged inlier and residual limits.
    """
    source = np.asarray(source, np.float64)
    pixels = np.asarray(pixels, np.float64)
    if len(source) < 15:
        raise RegistrationFailure(
            "scan_depth_low", "depth", "Fewer than 15 metric tracking anchors", metrics
        )
    matrix = rectified_camera_matrix(calibration)
    # Make RANSAC sampling repeatable when inspecting the same saved image pair.
    cv2.setRNGSeed(0)
    try:
        ok, rotation, translation, inliers = cv2.solvePnPRansac(
            source,
            pixels,
            matrix,
            None,
            iterationsCount=600,
            reprojectionError=2.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error as error:
        raise RegistrationFailure(
            "scan_pnp_failed",
            "pnp",
            "PnP solver could not fit the supplied geometry: " + str(error),
            metrics,
        ) from error
    count = 0 if inliers is None else len(inliers)
    metrics.update(pnp_inliers=count, matches=len(source), inliers=count)
    if not ok or count < 15 or count / len(source) < 0.3:
        raise RegistrationFailure(
            "scan_pnp_failed",
            "pnp",
            "Metric pose lacks consistent reprojection support",
            metrics,
        )
    indices = inliers.ravel()
    try:
        rotation, translation = cv2.solvePnPRefineLM(
            source[indices], pixels[indices], matrix, None, rotation, translation
        )
        reprojection = cv2.projectPoints(source, rotation, translation, matrix, None)[
            0
        ].reshape(-1, 2)
    except cv2.error as error:
        raise RegistrationFailure(
            "scan_pnp_failed", "pnp", "Pose refinement failed: " + str(error), metrics
        ) from error
    # Re-evaluate all correspondences after refinement rather than trusting the initial inlier list.
    error = np.linalg.norm(reprojection - pixels, axis=1)
    indices = np.flatnonzero(error <= 2.0)
    metrics.update(
        pnp_inliers=len(indices),
        inliers=len(indices),
        reprojection_rmse_px=float(np.sqrt(np.mean(error[indices] ** 2)))
        if len(indices)
        else None,
    )
    if len(indices) < 15 or len(indices) / len(source) < 0.3:
        raise RegistrationFailure(
            "scan_pnp_failed",
            "pnp",
            "Refined pose failed reprojection validation",
            metrics,
        )
    if (
        np.linalg.svd(source[indices] - source[indices].mean(axis=0), compute_uv=False)[
            1
        ]
        < 0.01
    ):
        raise RegistrationFailure(
            "scan_geometry_low",
            "geometry",
            "Depth anchors are too concentrated to constrain camera motion",
            metrics,
        )
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rotation)[0]
    transform[:3, 3] = translation.ravel()
    positive = (source[indices] @ transform[:3, :3].T + transform[:3, 3])[:, 2] > 0
    if not np.isfinite(transform).all() or positive.mean() < 0.95:
        raise RegistrationFailure(
            "scan_pnp_failed",
            "pnp",
            "Pose places reference points behind the camera",
            metrics,
        )
    # PnP maps reference XYZ into the current camera; stored poses require the inverse direction.
    return np.linalg.inv(transform), metrics


def supported_cloud(frame, voxel=0.006, depth_range=None):
    """Build a reliable scene cloud for motion refinement, separate from object cropping.

    Use independently supported raw geometry for ICP, optionally restricted
    to the task depth interval. Return a downsampled registration cloud.
    """
    lib = o3d()
    valid = frame.get("measurement_mask", frame["mask"]) & np.isfinite(
        motion_geometry(frame)
    ).all(axis=2)
    if depth_range is not None:
        depth = motion_geometry(frame)[:, :, 2]
        valid &= (depth >= depth_range[0]) & (depth <= depth_range[1])
    p = lib.geometry.PointCloud()
    p.points = lib.utility.Vector3dVector(motion_geometry(frame)[valid].astype(float))
    return p.voxel_down_sample(voxel)


def register_view(
    current,
    previous,
    previous_pose,
    depth_range=None,
    tracked_pose=None,
    tracking_report=None,
):
    """Refine feature initialization against the preceding stationary scene and compose poses.

    Initialize with feature-based PnP, refine with scene ICP, then validate
    overlap and correction size. Return current-to-task pose and diagnostics.
    """
    if tracked_pose is None:
        initial, report = estimate_motion(current, previous)
    else:
        # The tracker supplies a validated current-to-task pose for this exact frozen pair.
        initial = np.linalg.inv(np.asarray(previous_pose)) @ np.asarray(tracked_pose)
        report = dict(tracking_report or {})
        report["continuous_tracking"] = True
    # Registration must use the same declared working distances as the scan, not distant background.
    source, target = (
        supported_cloud(current, depth_range=depth_range),
        supported_cloud(previous, depth_range=depth_range),
    )
    if depth_range is not None:
        report.update(icp_near_m=depth_range[0], icp_far_m=depth_range[1])
    if min(len(source.points), len(target.points)) < 100:
        report.update(
            current_scene_points=len(source.points),
            previous_scene_points=len(target.points),
        )
        raise RegistrationFailure(
            "scan_scene_low", "icp", "Fewer than 100 reliable scene points", report
        )
    lib = o3d()
    reg = lib.pipelines.registration.registration_icp(
        source,
        target,
        0.025,
        initial,
        lib.pipelines.registration.TransformationEstimationPointToPoint(),
        lib.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
    )
    report.update(
        fitness=reg.fitness,
        rmse=reg.inlier_rmse,
        current_scene_points=len(source.points),
        previous_scene_points=len(target.points),
    )
    # Large ICP corrections can indicate a different surface rather than a valid local refinement.
    correction = reg.transformation @ np.linalg.inv(initial)
    rotation_error = np.arccos(np.clip((np.trace(correction[:3, :3]) - 1) / 2, -1, 1))
    report.update(
        icp_correction_m=float(np.linalg.norm(correction[:3, 3])),
        icp_correction_deg=float(np.rad2deg(rotation_error)),
    )
    if (
        not np.isfinite(reg.transformation).all()
        or reg.fitness < 0.3
        or reg.inlier_rmse > 0.02
        or np.linalg.norm(correction[:3, 3]) > 0.05
        or rotation_error > np.deg2rad(10)
    ):
        raise RegistrationFailure(
            "scan_icp_failed",
            "icp",
            "ICP overlap, residual, or correction validation failed",
            report,
        )
    report.update(fitness=reg.fitness, rmse=reg.inlier_rmse)
    return np.asarray(previous_pose) @ reg.transformation, report


def register_against_views(
    current, references, depth_range=None, tracked_pose=None, tracking_report=None
):
    """Try several accepted references without lowering any PnP or ICP limits.

    Each reference carries its measured local-to-task pose. Only candidates that
    pass the existing geometric checks can compete; conflicting valid poses fail.
    """
    accepted, failures = [], []
    for reference in references:
        # If a tracked initializer fails, independently verified image matching may recover it.
        initializers = [tracked_pose, None] if tracked_pose is not None else [None]
        for initializer in initializers:
            try:
                pose, report = register_view(
                    current,
                    reference["frame"],
                    reference["pose"],
                    depth_range=depth_range,
                    tracked_pose=initializer,
                    tracking_report=tracking_report
                    if initializer is not None
                    else None,
                )
                report.update(reference_id=reference["id"])
                accepted.append((pose, report))
                break
            except RegistrationFailure as error:
                failures.append(error)
    if not accepted:
        if failures:
            # Preserve the most informative failed geometric check for the diagnostics panel.
            failure = max(
                failures,
                key=lambda item: (
                    item.detail["stage"] == "icp",
                    item.detail["metrics"].get("pnp_inliers", 0),
                ),
            )
            failure.detail["metrics"].update(
                reference_candidates=len(references), reference_matches=0
            )
            raise failure
        raise RegistrationFailure(
            "scan_reference_missing",
            "reference",
            "No saved reference has compatible calibration and disparity coverage",
            dict(reference_candidates=0),
        )
    accepted.sort(
        key=lambda item: (
            -item[1]["fitness"],
            item[1]["rmse"],
            -item[1].get("inliers", 0),
        )
    )
    best_pose, best_report = accepted[0]
    for pose, _ in accepted[1:]:
        relative = np.linalg.inv(best_pose) @ pose
        angle = np.arccos(np.clip((np.trace(relative[:3, :3]) - 1) / 2, -1, 1))
        if np.linalg.norm(relative[:3, 3]) > 0.05 or angle > np.deg2rad(10):
            raise RegistrationFailure(
                "scan_reference_conflict",
                "geometry",
                "Validated reference poses disagree; fusion was not accepted",
                dict(
                    reference_candidates=len(references),
                    reference_matches=len(accepted),
                ),
            )
    best_report.update(
        reference_candidates=len(references), reference_matches=len(accepted)
    )
    return best_pose, best_report


def object_cloud(frame, region, near, far):
    """Extract the user-selected image rectangle in the current camera frame.

    region contains normalized image bounds; near/far are metres.
    Return the cropped colored cloud in its local camera coordinate system.
    """
    lib = o3d()
    h, w = frame["mask"].shape
    x0, y0, x1, y1 = region
    valid = frame["mask"].copy()
    rectangle = np.zeros_like(valid)
    rectangle[
        int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))
    ] = True
    valid &= (
        rectangle & (frame["xyz"][:, :, 2] >= near) & (frame["xyz"][:, :, 2] <= far)
    )
    p = lib.geometry.PointCloud()
    p.points = lib.utility.Vector3dVector(frame["xyz"][valid].astype(float))
    p.colors = lib.utility.Vector3dVector(
        frame["left"][valid][:, ::-1].astype(float) / 255
    )
    if len(p.points) < 100:
        raise ValueError(
            "Target region contains too few depth points; select a textured object and check distance limits"
        )
    return filter_cloud(p, voxel=0.003)


def fuse_views(views, voxel=0.004):
    """Transform object clouds using measured camera poses; never align unrelated surfaces blindly.

    Each entry contains a local cloud and its local-to-task pose.
    Copy before transforming so saved individual views remain unchanged.
    """
    lib = o3d()
    merged = lib.geometry.PointCloud()
    for points, pose in views:
        transformed = copy.deepcopy(points)
        transformed.transform(np.asarray(pose))
        merged += transformed
    return filter_cloud(merged, voxel=voxel, outliers=True)


def mesh(p, depth=8):
    """Estimate oriented normals and attempt Poisson surface reconstruction.

    Input is a fused cloud with enough surface samples for normal estimation.
    Return an inferred triangle mesh cropped to the observed cloud bounds.
    """
    lib = o3d()
    if len(p.points) < 1000:
        raise ValueError("At least 1000 clean fused points required for meshing")
    p.estimate_normals(lib.geometry.KDTreeSearchParamHybrid(radius=0.03, max_nn=30))
    p.orient_normals_consistent_tangent_plane(30)
    m, density = lib.geometry.TriangleMesh.create_from_point_cloud_poisson(
        p, depth=depth
    )
    # Poisson can extrapolate beyond observed surfaces; trim its least supported boundary vertices.
    m.remove_vertices_by_mask(np.asarray(density) < np.quantile(density, 0.03))
    m = m.crop(p.get_axis_aligned_bounding_box())
    m.compute_vertex_normals()
    if not len(m.triangles):
        raise ValueError("Surface reconstruction produced no triangles")
    return m
