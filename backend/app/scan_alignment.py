"""Guard scan-only camera poses with reserved RGB features and raw object geometry."""

import cv2
import numpy as np

from . import cloud, reconstruction, scan_surface
from .calibration import rectified_camera_matrix


def object_indices(frame, points):
    """Select keypoints inside the saved object rectangle, in rectified image coordinates."""
    xy = np.array([p.pt for p in points], dtype=float).reshape(-1, 2)
    h, w = frame["left"].shape[:2]
    x0, y0, x1, y1 = frame.get("object_region", [0, 0, 1, 1])
    return (
        (xy[:, 0] >= x0 * w)
        & (xy[:, 0] < x1 * w)
        & (xy[:, 1] >= y0 * h)
        & (xy[:, 1] < y1 * h)
    )


def reserved(points):
    """Choose reproducible validation cells before estimating a pair's camera motion."""
    xy = np.array([p.pt for p in points], float).reshape(-1, 2)
    cells = np.floor(xy / 16).astype(np.int64)
    return ((cells[:, 0] * 73856093) ^ (cells[:, 1] * 19349663)) % 4 == 0


def training_frame(frame, held_pixels=None):
    """Exclude only this pair's validation observations from PnP and scene ICP."""
    points, descriptors, valid = reconstruction.scene_features(frame)
    if held_pixels is None:
        # Preserve the established fit for pairs with sufficient original evidence.
        held = object_indices(frame, points) & reserved(points)
    else:
        xy = np.array([p.pt for p in points], float).reshape(-1, 2)
        held = np.zeros(len(points), bool)
        for pixel in held_pixels:
            # Multiple nearby keypoints must not reuse an adaptive validation observation.
            held |= np.linalg.norm(xy - pixel, axis=1) <= 3
    keep = np.flatnonzero(~held)
    mask = frame["measurement_mask"].copy()
    for i in np.flatnonzero(held):
        cv2.circle(
            mask.view(np.uint8), tuple(np.rint(points[i].pt).astype(int)), 3, 0, -1
        )
    return dict(
        frame,
        measurement_mask=mask,
        _scene_features=(
            [points[i] for i in keep],
            None if descriptors is None else descriptors[keep],
            valid[keep],
        ),
    )


class ObjectAlignment:
    """Keep a bounded feature-pair cache without retaining full depth frames."""

    def __init__(self):
        """Create a job-local cache and counters for the visible scan diagnostics."""
        self.cache = {}
        self.anchor_cache = {}
        self.object_edges = set()
        self.object_stereo_cache = {}
        self.icp_rejected = 0
        self.icp_accepted = 0

    def partition(
        self, source, target, p, q, d, e, xyz1, xyz2, xy1, xy2, preferred, force=False
    ):
        """Reserve independent anchors before fitting while retaining at least 15 PnP supports."""
        valid = np.isfinite(xyz1).all(axis=1).astype(int) + np.isfinite(xyz2).all(
            axis=1
        )
        if not force and valid[preferred].sum() >= 12:
            return preferred
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        directions = []
        for frame, keys, descriptors in ((source, p, d), (target, q, e)):
            key = frame["_scan_id"]
            if key not in self.anchor_cache:
                dense = reconstruction.scene_features(frame)[2]
                sparse = reconstruction.sparse_stereo_geometry(frame, keys, descriptors)
                self.anchor_cache[key] = dense | np.isfinite(sparse).all(axis=1)
        for da, db, frame in ((d, e, target), (e, d, source)):
            if da is None or db is None or min(len(da), len(db)) < 2:
                directions.append([])
                continue
            reverse = {m.queryIdx: m.trainIdx for m in matcher.match(db, da)}
            directions.append(
                [
                    (m.queryIdx, m.trainIdx)
                    for pair in matcher.knnMatch(da, db, k=2)
                    if len(pair) == 2
                    for m, n in [pair]
                    if m.distance < 0.75 * n.distance
                    and reverse.get(m.trainIdx) == m.queryIdx
                    and self.anchor_cache[frame["_scan_id"]][m.trainIdx]
                ]
            )
        coordinates = [
            np.array([key.pt for key in keys], float).reshape(-1, 2) for keys in (p, q)
        ]

        def enough_training(held):
            """Estimate both directional anchor budgets without evaluating a fitted pose."""
            excluded = []
            for xy, selected in zip(coordinates, (xy1[held], xy2[held])):
                mask = np.zeros(len(xy), bool)
                for pixel in selected:
                    mask |= np.linalg.norm(xy - pixel, axis=1) <= 3
                excluded.append(mask)
            return (
                max(
                    sum(
                        not excluded[a][i] and not excluded[1 - a][j]
                        for i, j in matches
                    )
                    for a, matches in enumerate(directions)
                )
                >= 15
            )

        held = np.zeros(len(xy1), bool)
        pool = list(np.flatnonzero(valid > 0))
        while valid[held].sum() < 12 and pool:
            # Prefer two-sided depth and spatial separation; never select using pose residuals.
            def priority(i):
                """Rank unused measurements by depth support and image-space coverage."""
                spread = min(np.linalg.norm(xy1[held] - xy1[i], axis=1), default=0)
                return valid[i], spread, -i

            index = max(pool, key=priority)
            pool.remove(index)
            trial = held.copy()
            trial[index] = True
            if enough_training(trial):
                held = trial
        return held

    def pairs(self, source, target):
        """Match object appearance independently of the camera pose being checked."""
        key = (source["_scan_id"], target["_scan_id"])
        if key in self.cache:
            return self.cache[key]
        p, d, v = reconstruction.scene_features(source)
        q, e, u = reconstruction.scene_features(target)
        a = np.flatnonzero(object_indices(source, p))
        b = np.flatnonzero(object_indices(target, q))
        matches = []
        if d is not None and e is not None and min(len(a), len(b)) >= 2:
            matcher = cv2.BFMatcher(cv2.NORM_L2)
            backward = {m.queryIdx: m.trainIdx for m in matcher.match(e[b], d[a])}
            matches = [
                (a[m.queryIdx], b[m.trainIdx])
                for pair in matcher.knnMatch(d[a], e[b], k=2)
                if len(pair) == 2
                for m, n in [pair]
                if m.distance < 0.75 * n.distance
                and backward.get(m.trainIdx) == m.queryIdx
            ]
        xy1 = np.array([p[i].pt for i, _ in matches], np.float32).reshape(-1, 2)
        xy2 = np.array([q[j].pt for _, j in matches], np.float32).reshape(-1, 2)
        if len(matches) >= 16:
            cv2.setRNGSeed(0)
            _, inliers = cv2.findFundamentalMat(xy1, xy2, cv2.FM_RANSAC, 1.0, 0.999)
            if inliers is not None and int(inliers.sum()) >= 12:
                selected = inliers.ravel().astype(bool)
                matches = [pair for pair, good in zip(matches, selected) if good]
                xy1, xy2 = xy1[selected], xy2[selected]

        def anchors(frame, xy, flags):
            """Read original raw stereo anchors at exact feature image coordinates."""
            if not len(xy):
                return np.empty((0, 3))
            x, y = np.rint(xy).astype(int).T
            xyz = reconstruction.triangulate_pixels(
                frame, xy[:, 0], xy[:, 1], frame["raw_disparity"][y, x]
            ).astype(float)
            xyz[~flags] = np.nan
            return xyz

        held1, held2 = reserved(p), reserved(q)
        held = np.array([held1[i] or held2[j] for i, j in matches], bool)
        xyz1 = anchors(source, xy1, np.array([v[i] for i, _ in matches], bool))
        xyz2 = anchors(target, xy2, np.array([u[j] for _, j in matches], bool))
        preferred = held
        held = self.partition(
            source, target, p, q, d, e, xyz1, xyz2, xy1, xy2, preferred
        )
        adaptive = not np.array_equal(held, preferred)
        result = dict(
            a=xy1, b=xy2, xyz_a=xyz1, xyz_b=xyz2, held=held, adaptive=adaptive
        )
        self.cache[key] = result
        self.cache[key[::-1]] = dict(
            a=xy2, b=xy1, xyz_a=xyz2, xyz_b=xyz1, held=held, adaptive=adaptive
        )
        return result

    def rgb(self, source, target, pose, held=True):
        """Measure bidirectional RGB error on features excluded from pose fitting."""
        pairs = self.pairs(source, target)
        errors = []
        for xyz, pixels, frame, transform in (
            (pairs["xyz_a"], pairs["b"], target, pose),
            (pairs["xyz_b"], pairs["a"], source, np.linalg.inv(pose)),
        ):
            keep = pairs["held"] if held else ~pairs["held"]
            keep = keep & np.isfinite(xyz).all(axis=1)
            local = xyz[keep] @ transform[:3, :3].T + transform[:3, 3]
            matrix = rectified_camera_matrix(frame["calibration"])
            safe = np.maximum(local[:, 2], 1e-6)
            projection = (
                local[:, :2] * np.array([matrix[0, 0], matrix[1, 1]]) / safe[:, None]
                + matrix[:2, 2]
            )
            delta = np.linalg.norm(projection - pixels[keep], axis=1)
            delta[local[:, 2] <= 0] = 1e6
            errors.extend(delta.tolist())
        if len(errors) < 12:
            raise reconstruction.RegistrationFailure(
                "scan_object_rgb_low",
                "object_alignment",
                "Too few reserved object anchors",
                dict(object_rgb_anchors=len(errors)),
            )
        errors = np.array(errors)
        return dict(
            object_rgb_anchors=len(errors),
            object_rgb_median_px=float(np.median(errors)),
            object_rgb_p90_px=float(np.percentile(errors, 90)),
            object_rgb_inlier_ratio=float((errors <= 2).mean()),
        )

    def geometry(self, source, target, pose):
        """Require raw object depth agreement in both directions, including held-out pixels."""
        result = {}
        for name, a, b, transform in (
            ("object_forward", source, target, pose),
            ("object_reverse", target, source, np.linalg.inv(pose)),
        ):
            _, points = scan_surface.object_samples(a)
            if len(points) > 4000:
                points = points[
                    np.random.default_rng(17).choice(len(points), 4000, replace=False)
                ]
            tested, _, _ = scan_surface.compare(
                points, transform, b, b.get("object_region")
            )
            matched, _, _ = scan_surface.surface_matches(
                points, np.linalg.inv(transform), b
            )
            ratio = len(matched) / max(len(tested), 1)
            result.update(
                {
                    name + "_tested": len(tested),
                    name + "_matched": len(matched),
                    name + "_ratio": ratio,
                }
            )
            if min(len(tested), len(matched)) < 50 or ratio < 0.6:
                raise reconstruction.RegistrationFailure(
                    "scan_object_depth_low",
                    "object_alignment",
                    "Independent object depths disagree",
                    result,
                )
        return result

    def quality(self, source, target, pose, object_balanced=None):
        """Accept a pose only when object RGB and both object and scene depths agree."""
        metrics = self.rgb(source, target, pose)
        if (
            metrics["object_rgb_median_px"] > 1.5
            or metrics["object_rgb_p90_px"] > 4
            or metrics["object_rgb_inlier_ratio"] < 0.6
        ):
            raise reconstruction.RegistrationFailure(
                "scan_object_rgb_failed",
                "object_alignment",
                "Reserved object RGB reprojection failed",
                metrics,
            )
        metrics.update(self.geometry(source, target, pose))
        if object_balanced is None:
            object_balanced = (
                source["_scan_id"],
                target["_scan_id"],
            ) in self.object_edges
        metrics.update(
            scan_surface.validate_pair(
                source, target, pose, object_balanced=object_balanced
            )
        )
        return metrics

    @staticmethod
    def not_worse(before, after):
        """Reject meaningful image drift even if the proposed pose still passes absolute bounds."""
        return (
            after["object_rgb_median_px"]
            <= before["object_rgb_median_px"]
            + max(0.25, 0.2 * before["object_rgb_median_px"])
            and after["object_rgb_p90_px"] <= before["object_rgb_p90_px"] + 0.5
            and after["object_rgb_inlier_ratio"]
            >= before["object_rgb_inlier_ratio"] - 0.05
        )

    def register(self, source, target, depth_range):
        """Keep the established scene initializer for the trusted base graph."""
        return self._register_scene(source, target, depth_range)

    def register_object(self, source, target, depth_range):
        """Propose a raw object-only bridge after the scene graph is established."""
        scene_error = reconstruction.RegistrationFailure(
            "scan_object_anchors_low",
            "object_alignment",
            "Insufficient independent object training anchors",
            {},
        )
        pair = self.pairs(source, target)
        training_xyz = pair["xyz_b"].copy()
        training_allowed = ~pair["held"]
        for field in ("a", "b"):
            for pixel in pair[field][pair["held"]]:
                training_allowed &= np.linalg.norm(pair[field] - pixel, axis=1) > 3
        selected = training_allowed & np.isfinite(training_xyz).all(axis=1)
        if int(selected.sum()) < 15:
            # These are actual left/right feature triangulations already used by scene PnP.
            # They initialize motion only; fusion and validation still use the original raw depth.
            key = target["_scan_id"]
            if key not in self.object_stereo_cache:
                points, descriptors, _ = reconstruction.scene_features(target)
                stereo_xyz = reconstruction.sparse_stereo_geometry(
                    target, points, descriptors
                )
                self.object_stereo_cache[key] = {
                    tuple(point.pt): xyz
                    for point, xyz in zip(points, stereo_xyz)
                    if np.isfinite(xyz).all()
                }
            lookup = self.object_stereo_cache[key]
            for i in np.flatnonzero(
                training_allowed & ~np.isfinite(training_xyz).all(axis=1)
            ):
                if tuple(pair["b"][i]) in lookup:
                    training_xyz[i] = lookup[tuple(pair["b"][i])]
            selected = training_allowed & np.isfinite(training_xyz).all(axis=1)
        if int(selected.sum()) < 15:
            scene_error.detail["metrics"]["object_training_anchors"] = int(
                selected.sum()
            )
            raise scene_error
        pose, report = reconstruction.pose_from_correspondences(
            training_xyz[selected],
            pair["a"][selected],
            source["calibration"],
            dict(object_training_anchors=int(selected.sum())),
        )
        report.update(self.quality(source, target, pose, object_balanced=True))
        checked = cloud.o3d().pipelines.registration.evaluate_registration(
            reconstruction.supported_cloud(source, depth_range=depth_range),
            reconstruction.supported_cloud(target, depth_range=depth_range),
            0.025,
            pose,
        )
        if not np.isfinite(checked.inlier_rmse) or checked.inlier_rmse > 0.02:
            raise reconstruction.RegistrationFailure(
                "scan_icp_failed",
                "object_alignment",
                "Object candidate scene residual failed",
                dict(fitness=float(checked.fitness), rmse=float(checked.inlier_rmse)),
            )
        report.update(
            fitness=float(checked.fitness),
            rmse=float(checked.inlier_rmse),
            object_pnp_candidate=True,
            initializer="object_raw_pnp",
        )
        self.object_edges.update(
            (
                (source["_scan_id"], target["_scan_id"]),
                (target["_scan_id"], source["_scan_id"]),
            )
        )
        return pose, report

    def _register_scene(self, source, target, depth_range):
        """Keep the existing PnP/ICP implementations but independently guard ICP acceptance."""
        pair = self.pairs(source, target)
        a = training_frame(
            source, pair["a"][pair["held"]] if pair["adaptive"] else None
        )
        b = training_frame(
            target, pair["b"][pair["held"]] if pair["adaptive"] else None
        )
        try:
            initial, report = reconstruction.estimate_motion(a, b)
        except reconstruction.RegistrationFailure as error:
            # Count failures occur before RANSAC. Never choose a new split after observing pose error.
            if pair["adaptive"] or error.detail["code"] not in {
                "scan_matches_low",
                "scan_depth_low",
            }:
                raise
            p, d, _ = reconstruction.scene_features(source)
            q, e, _ = reconstruction.scene_features(target)
            pair["held"][:] = self.partition(
                source,
                target,
                p,
                q,
                d,
                e,
                pair["xyz_a"],
                pair["xyz_b"],
                pair["a"],
                pair["b"],
                pair["held"],
                force=True,
            )
            pair["adaptive"] = True
            self.cache[target["_scan_id"], source["_scan_id"]]["adaptive"] = True
            a = training_frame(source, pair["a"][pair["held"]])
            b = training_frame(target, pair["b"][pair["held"]])
            initial, report = reconstruction.estimate_motion(a, b)
        report["validation_partition"] = "adaptive" if pair["adaptive"] else "original"
        baseline = None
        try:
            baseline = self.quality(source, target, initial)
        except reconstruction.RegistrationFailure:
            pass
        try:
            proposed, candidate = reconstruction.register_view(
                a,
                b,
                np.eye(4),
                depth_range=depth_range,
                tracked_pose=initial,
                tracking_report=report,
            )
            candidate.pop("continuous_tracking", None)
            check = self.quality(source, target, proposed)
            if baseline is not None and not self.not_worse(baseline, check):
                raise reconstruction.RegistrationFailure(
                    "scan_object_rgb_failed",
                    "object_alignment",
                    "ICP worsened reserved object alignment",
                    check,
                )
            self.icp_accepted += 1
            candidate.update(check, icp_object_guard_rejected=False)
            if baseline:
                candidate["pre_icp_object_rgb_median_px"] = baseline[
                    "object_rgb_median_px"
                ]
            return proposed, candidate
        except reconstruction.RegistrationFailure as error:
            if baseline is None:
                raise error
            # Object RGB and bidirectional raw-depth checks already validated this PnP pose.
            # Background overlap remains diagnostic; it must not veto that independent evidence.
            source_cloud = reconstruction.supported_cloud(a, depth_range=depth_range)
            target_cloud = reconstruction.supported_cloud(b, depth_range=depth_range)
            checked = cloud.o3d().pipelines.registration.evaluate_registration(
                source_cloud, target_cloud, 0.025, initial
            )
            if (
                not np.isfinite([checked.fitness, checked.inlier_rmse]).all()
                or checked.inlier_rmse > 0.02
            ):
                raise error
            self.icp_rejected += 1
            report.update(
                baseline,
                fitness=float(checked.fitness),
                rmse=float(checked.inlier_rmse),
                icp_object_guard_rejected=True,
                icp_object_guard_reason="ICP 未通过物体独立检查，保留已验证的 PnP 位姿。",
            )
            return initial, report

    def preserves(self, source, target, before_pose, after_pose):
        """Guard later graph and fine-ICP updates with the same reserved observations."""
        after = self.quality(source, target, after_pose)
        before = self.rgb(source, target, before_pose)
        if not self.not_worse(before, after):
            raise reconstruction.RegistrationFailure(
                "scan_object_rgb_failed",
                "object_alignment",
                "Composed pose worsened object alignment",
                after,
            )
        return after

    def joint_layout(self, poses, adjacency, frames, root, fixed_nodes=None):
        """Fit pose-graph RGB/depth constraints jointly, then accept on reserved evidence."""
        nodes = sorted(poses)
        fixed_nodes = set(fixed_nodes or ()) | {root}
        offsets = {
            node: 6 * i
            for i, node in enumerate(n for n in nodes if n not in fixed_nodes)
        }
        size = len(offsets) * 6
        if not size:
            return poses, dict(accepted=False, reason="verified_base_fixed")
        constraints = []
        for a in nodes:
            for b in adjacency[a]:
                if b not in poses or a >= b:
                    continue
                pair = self.pairs(frames(a), frames(b))
                for source, target, xyz, pixels, other in (
                    (a, b, pair["xyz_a"], pair["b"], pair["xyz_b"]),
                    (b, a, pair["xyz_b"], pair["a"], pair["xyz_a"]),
                ):
                    keep = np.flatnonzero(~pair["held"] & np.isfinite(xyz).all(axis=1))
                    if len(keep) > 160:
                        keep = keep[
                            np.random.default_rng(11).choice(
                                len(keep), 160, replace=False
                            )
                        ]
                    if len(keep):
                        constraints.append(
                            (
                                source,
                                target,
                                xyz[keep],
                                pixels[keep],
                                other[keep],
                                rectified_camera_matrix(frames(target)["calibration"]),
                            )
                        )
        if not constraints or size == 0:
            return poses, dict(
                accepted=False, reason="insufficient_training_constraints"
            )

        def skew(values):
            """Return cross-product matrices for vectorized camera-pose Jacobians."""
            values = np.asarray(values)
            result = np.zeros((len(values), 3, 3))
            result[:, 0, 1], result[:, 0, 2] = -values[:, 2], values[:, 1]
            result[:, 1, 0], result[:, 1, 2] = values[:, 2], -values[:, 0]
            result[:, 2, 0], result[:, 2, 1] = -values[:, 1], values[:, 0]
            return result

        def equations(cameras, derivatives):
            """Accumulate robust least-squares blocks for measured RGB and raw-depth anchors."""
            hessian, gradient = np.zeros((size, size)), np.zeros(size)
            cost = 0.0
            for a, b, xyz, pixels, measured, matrix in constraints:
                relative = cameras[b] @ np.linalg.inv(cameras[a])
                local = xyz @ relative[:3, :3].T + relative[:3, 3]
                z = np.maximum(local[:, 2], 1e-6)
                projected = (
                    local[:, :2] * np.array([matrix[0, 0], matrix[1, 1]]) / z[:, None]
                    + matrix[:2, 2]
                )
                jacobian = np.zeros((len(xyz), 2, 3))
                jacobian[:, 0, 0], jacobian[:, 1, 1] = (
                    matrix[0, 0] / z,
                    matrix[1, 1] / z,
                )
                jacobian[:, 0, 2] = -matrix[0, 0] * local[:, 0] / z**2
                jacobian[:, 1, 2] = -matrix[1, 1] * local[:, 1] / z**2
                identity = np.broadcast_to(np.eye(3), (len(xyz), 3, 3))
                source_motion = np.einsum(
                    "ij,njk->nik",
                    relative[:3, :3],
                    np.concatenate([skew(xyz), -identity], axis=2),
                )
                target_motion = np.concatenate([-skew(local), identity], axis=2)
                terms = [
                    (
                        projected - pixels,
                        jacobian @ source_motion,
                        jacobian @ target_motion,
                        1.0,
                    )
                ]
                valid = np.isfinite(measured).all(axis=1)
                if valid.any():
                    terms.append(
                        (
                            (local[valid] - measured[valid]) / 0.003,
                            source_motion[valid] / 0.003,
                            target_motion[valid] / 0.003,
                            0.2,
                        )
                    )
                for residual, ja, jb, strength in terms:
                    length = np.linalg.norm(residual, axis=1)
                    weight = strength * np.minimum(1, 1.5 / np.maximum(length, 1e-9))
                    cost += strength * float(
                        np.where(
                            length <= 1.5, 0.5 * length**2, 1.5 * (length - 0.75)
                        ).sum()
                    )
                    if not derivatives:
                        continue
                    for node, j in ((a, ja), (b, jb)):
                        if node not in offsets:
                            continue
                        s = slice(offsets[node], offsets[node] + 6)
                        hessian[s, s] += np.einsum("nki,nkj,n->ij", j, j, weight)
                        gradient[s] += np.einsum("nki,nk,n->i", j, residual, weight)
                    if a in offsets and b in offsets:
                        sa, sb = (
                            slice(offsets[a], offsets[a] + 6),
                            slice(offsets[b], offsets[b] + 6),
                        )
                        cross = np.einsum("nki,nkj,n->ij", ja, jb, weight)
                        hessian[sa, sb] += cross
                        hessian[sb, sa] += cross.T
            return cost, hessian, gradient

        cameras = {i: np.linalg.inv(p) for i, p in poses.items()}
        initial_cost = equations(cameras, False)[0]
        damping, iterations = 0.001, 0
        for _ in range(18):
            cost, hessian, gradient = equations(cameras, True)
            accepted = False
            for _ in range(5):
                try:
                    delta = np.linalg.solve(
                        hessian + np.diag(np.maximum(np.diag(hessian), 1) * damping),
                        -gradient,
                    )
                except np.linalg.LinAlgError:
                    break
                trial = {i: p.copy() for i, p in cameras.items()}
                for node, start in offsets.items():
                    step = delta[start : start + 6].copy()
                    step[:3] *= min(1, 0.02 / max(np.linalg.norm(step[:3]), 1e-9))
                    step[3:] *= min(1, 0.003 / max(np.linalg.norm(step[3:]), 1e-9))
                    rotation = cv2.Rodrigues(step[:3])[0]
                    trial[node][:3, :3] = rotation @ cameras[node][:3, :3]
                    trial[node][:3, 3] = rotation @ cameras[node][:3, 3] + step[3:]
                if equations(trial, False)[0] < cost:
                    cameras = trial
                    damping = max(damping / 3, 1e-7)
                    accepted = True
                    iterations += 1
                    break
                damping *= 10
            if not accepted or np.linalg.norm(delta) < 1e-6:
                break
        proposed = {i: np.linalg.inv(p) for i, p in cameras.items()}
        for node in fixed_nodes:
            proposed[node] = poses[node].copy()
        full_step = proposed
        # Shorten an unsafe update instead of discarding all useful graph refinement.
        # Every trial uses the same independent RGB, depth, and motion bounds.
        for fraction in (1.0, 0.5, 0.25, 0.125):
            proposed = {}
            for node in poses:
                if node in fixed_nodes:
                    proposed[node] = poses[node].copy()
                    continue
                delta = full_step[node] @ np.linalg.inv(poses[node])
                step = np.eye(4)
                step[:3, :3] = cv2.Rodrigues(
                    cv2.Rodrigues(delta[:3, :3])[0] * fraction
                )[0]
                step[:3, 3] = delta[:3, 3] * fraction
                proposed[node] = step @ poses[node]
            before_rgb, after_rgb = [], []
            try:
                for a in nodes:
                    change = proposed[a] @ np.linalg.inv(poses[a])
                    if np.linalg.norm(change[:3, 3]) > 0.03 or np.arccos(
                        np.clip((np.trace(change[:3, :3]) - 1) / 2, -1, 1)
                    ) > np.deg2rad(5):
                        raise ValueError("Excessive pose change")
                    for b in adjacency[a]:
                        if b not in poses or a >= b:
                            continue
                        initial = np.linalg.inv(poses[b]) @ poses[a]
                        updated = np.linalg.inv(proposed[b]) @ proposed[a]
                        baseline = self.rgb(frames(a), frames(b), initial)
                        check = self.preserves(frames(a), frames(b), initial, updated)
                        before_rgb.append(baseline["object_rgb_median_px"])
                        after_rgb.append(check["object_rgb_median_px"])
                if not after_rgb or np.mean(after_rgb) >= np.mean(before_rgb):
                    raise ValueError("No independent RGB improvement")
            except (ValueError, reconstruction.RegistrationFailure):
                continue
            return proposed, dict(
                accepted=True,
                iterations=iterations,
                training_cost_before=initial_cost,
                training_cost_after=equations(
                    {i: np.linalg.inv(p) for i, p in proposed.items()}, False
                )[0],
                accepted_step_fraction=fraction,
                heldout_median_before_px=float(np.mean(before_rgb)),
                heldout_median_after_px=float(np.mean(after_rgb)),
            )
        return poses, dict(
            accepted=False,
            iterations=iterations,
            training_cost_before=initial_cost,
            training_cost_after=equations(cameras, False)[0],
        )

    def refine_layout(self, poses, adjacency, frames, root, fixed_nodes=None):
        """Refine multi-reference poses using fitting anchors, keeping validation anchors untouched."""
        result = {i: p.copy() for i, p in poses.items()}
        updates = []
        for _ in range(3):
            changed = 0
            for node in sorted(result):
                if node == root or node in (fixed_nodes or ()):
                    continue
                neighbors = [i for i in adjacency[node] if i in result]
                xyz, pixels = [], []
                for other in neighbors:
                    pair = self.pairs(frames(node), frames(other))
                    keep = ~pair["held"] & np.isfinite(pair["xyz_b"]).all(axis=1)
                    xyz.append(
                        pair["xyz_b"][keep] @ result[other][:3, :3].T
                        + result[other][:3, 3]
                    )
                    pixels.append(pair["a"][keep])
                if not xyz or sum(map(len, xyz)) < 20:
                    continue
                try:
                    proposed, _ = reconstruction.pose_from_correspondences(
                        np.concatenate(xyz),
                        np.concatenate(pixels),
                        frames(node)["calibration"],
                        {},
                    )
                    delta = proposed @ np.linalg.inv(result[node])
                    if np.linalg.norm(delta[:3, 3]) > 0.03 or np.arccos(
                        np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1)
                    ) > np.deg2rad(5):
                        continue
                    before, after = [], []
                    for other in neighbors:
                        initial = np.linalg.inv(result[other]) @ result[node]
                        updated = np.linalg.inv(result[other]) @ proposed
                        baseline = self.rgb(frames(node), frames(other), initial)
                        check = self.preserves(
                            frames(node), frames(other), initial, updated
                        )
                        before.append(baseline["object_rgb_median_px"])
                        after.append(check["object_rgb_median_px"])
                    if np.mean(before) - np.mean(after) < 0.03:
                        continue
                except (reconstruction.RegistrationFailure, cv2.error, ValueError):
                    continue
                result[node] = proposed
                changed += 1
                updates.append(
                    dict(
                        node=node,
                        before_median_px=float(np.mean(before)),
                        after_median_px=float(np.mean(after)),
                    )
                )
            if not changed:
                break
        return result, updates

    def final_check(self, poses, adjacency, frames, root):
        """Remove inconsistent edges and keep cameras connected by independently verified paths."""
        result = dict(poses)
        rejected = []
        # Reject inconsistent constraints, not every camera incident to a bad edge.
        # A camera survives only through a connected chain of independently checked edges.
        self.rejected_edges = []
        for source in result:
            for target in list(adjacency[source]):
                if target not in result or source >= target:
                    continue
                try:
                    self.quality(
                        frames(source),
                        frames(target),
                        np.linalg.inv(result[target]) @ result[source],
                    )
                except reconstruction.RegistrationFailure as error:
                    self.rejected_edges.append(
                        dict(source=source, target=target, **error.detail)
                    )
                    del adjacency[source][target]
                    del adjacency[target][source]
        # Every retained view must remain connected to the independently checked root.
        connected, queue = set(), [root]
        while queue:
            node = queue.pop()
            if node in connected or node not in result:
                continue
            connected.add(node)
            queue.extend(
                other
                for other in adjacency[node]
                if other in result and other not in connected
            )
        rejected.extend(i for i in result if i not in connected)
        result = {i: result[i] for i in connected}
        return result, sorted(set(rejected))
