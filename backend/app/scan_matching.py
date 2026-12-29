"""Metric stereo checks for COLMAP correspondences and independent pose acceptance."""

import json
from pathlib import Path

import cv2
import numpy as np


def rigid(source, target):
    """Fit a proper rigid transform, never a scale-changing similarity transform."""
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    rotation = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, b - rotation @ a
    return transform


def project(points, intrinsic):
    """Project positive-depth metric observations into rectified pixel coordinates."""
    fx, fy, cx, cy = intrinsic["params"]
    z = np.maximum(points[:, 2], 1e-6)
    return np.column_stack([points[:, 0] * fx / z + cx, points[:, 1] * fy / z + cy])


def inside(points, region, intrinsic):
    """Select the saved object rectangle without altering source images."""
    x0, y0, x1, y1 = region
    w, h = intrinsic["width"], intrinsic["height"]
    return ((points[:, 0] >= x0 * w) & (points[:, 0] < x1 * w)
            & (points[:, 1] >= y0 * h) & (points[:, 1] < y1 * h))


def stereo_features(db, images, intrinsic, baseline, near, far, regions):
    """Triangulate mutual SIFT matches using the known horizontal stereo geometry."""
    from .storage import read_image
    from .scan_depth import compute

    by_name = {image.name: image for image in images}
    coordinates, pixels = {}, {}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    fx, fy, cx, cy = intrinsic["params"]
    for index in range(len(regions)):
        left, right = [by_name[f"{side}/{index:04d}.png"] for side in ("left", "right")]
        kl, kr = [db.read_keypoints(image.image_id)[:, :2] for image in (left, right)]
        dl, dr = [db.read_descriptors(image.image_id).astype(np.float32) for image in (left, right)]
        xyz_l, xyz_r = np.full((len(kl), 3), np.nan), np.full((len(kr), 3), np.nan)
        if len(dl) < 2 or len(dr) < 2:
            for image, points, xyz in ((left, kl, xyz_l), (right, kr, xyz_r)):
                coordinates[image.image_id], pixels[image.image_id] = xyz, points
            continue
        reverse = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(dr, dl, k=2) if m.distance < .75 * n.distance}
        rgb = [read_image(Path("images", image.name).read_bytes()) for image in (left, right)]
        gray_l, gray_r = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in rgb]
        for m, n in matcher.knnMatch(dl, dr, k=2):
            if m.distance >= .75 * n.distance or reverse.get(m.trainIdx) != m.queryIdx:
                continue
            a, b = kl[m.queryIdx], kr[m.trainIdx]
            disparity = float(a[0] - b[0])
            if abs(float(a[1] - b[1])) > 1.0 or disparity <= 0:
                continue
            z = fx * baseline / disparity
            if not near <= z <= far:
                continue
            # A measured image patch independently checks the descriptor correspondence.
            pa = cv2.getRectSubPix(gray_l, (9, 9), tuple(a)).astype(float)
            pb = cv2.getRectSubPix(gray_r, (9, 9), tuple(b)).astype(float)
            pa -= pa.mean(); pb -= pb.mean()
            norm = np.linalg.norm(pa) * np.linalg.norm(pb)
            if norm < 1 or np.sum(pa * pb) / norm < .8:
                continue
            xyz_l[m.queryIdx] = [(a[0] - cx) * z / fx, (a[1] - cy) * z / fy, z]
            xyz_r[m.trainIdx] = [(b[0] - cx) * z / fx, (b[1] - cy) * z / fy, z]
        for image, uv, xyz in ((left, kl, xyz_l), (right, kr, xyz_r)):
            coordinates[image.image_id], pixels[image.image_id] = xyz, uv
        # Dense stereo is an additional measured source of feature depth, computed
        # before SfM with task limits only. Never sample WLS or a previous result.
        depths, _ = compute(*rgb, [0, 0, 1, 1], intrinsic, baseline, near, far, [])
        for uv, xyz, depth in zip((kl, kr), (xyz_l, xyz_r), depths):
            for number, point in enumerate(uv):
                x, y = np.rint(point).astype(int)
                if not (2 <= x < depth.shape[1] - 2 and 2 <= y < depth.shape[0] - 2):
                    continue
                z = float(depth[y, x])
                patch = depth[y-2:y+3, x-2:x+3]
                valid = patch[patch > 0]
                tolerance = max(.002, z*z/(fx*baseline))
                if z <= 0 or len(valid) < 18 or np.ptp(np.quantile(valid, [.1, .9])) > tolerance:
                    continue
                if np.isfinite(xyz[number]).all() and abs(xyz[number, 2] - z) > tolerance:
                    xyz[number] = np.nan
                elif not np.isfinite(xyz[number]).all():
                    xyz[number] = [(point[0]-cx)*z/fx, (point[1]-cy)*z/fy, z]
    return coordinates, pixels


def estimate(source, target, uv_a, uv_b, intrinsic, baseline, distant):
    """Use metric RANSAC and bidirectional reprojection to reject repeated graphics."""
    count = len(source)
    minimum = 12 if distant else 8
    if count < minimum:
        return None
    rng = np.random.default_rng(0)
    tolerance = np.maximum(.002, np.maximum(source[:, 2], target[:, 2]) ** 2 / (intrinsic["params"][0] * baseline))
    best = np.zeros(count, bool)
    trials = 2000
    for iteration in range(2000):
        if iteration >= trials:
            break
        sample = rng.choice(count, 3, replace=False)
        lengths_a = np.linalg.norm(source[sample] - source[np.roll(sample, 1)], axis=1)
        lengths_b = np.linalg.norm(target[sample] - target[np.roll(sample, 1)], axis=1)
        if np.max(np.abs(lengths_a - lengths_b)) > 2 * np.max(tolerance[sample]):
            continue
        if np.linalg.norm(np.cross(source[sample[1]] - source[sample[0]], source[sample[2]] - source[sample[0]])) < 1e-7:
            continue
        transform = rigid(source[sample], target[sample])
        error = np.linalg.norm(source @ transform[:3, :3].T + transform[:3, 3] - target, axis=1)
        mask = error <= tolerance
        if mask.sum() > best.sum():
            best = mask
            probability = (best.sum() / count) ** 3
            trials = min(trials, max(100, int(np.ceil(np.log(.001) / np.log(max(1e-12, 1-probability))))))
    if best.sum() < minimum:
        return None
    for _ in range(3):
        transform = rigid(source[best], target[best])
        predicted_b = source @ transform[:3, :3].T + transform[:3, 3]
        predicted_a = (target - transform[:3, 3]) @ transform[:3, :3]
        metric = np.linalg.norm(predicted_b - target, axis=1)
        pixel = np.maximum(np.linalg.norm(project(predicted_b, intrinsic) - uv_b, axis=1),
                           np.linalg.norm(project(predicted_a, intrinsic) - uv_a, axis=1))
        best = (metric <= tolerance) & (pixel <= (1.5 if distant else 2.0))
        if best.sum() < minimum:
            return None
    # Two-dimensional spread prevents a short line of lettering from fixing a 3D pose.
    spread = np.linalg.svd(source[best] - source[best].mean(0), compute_uv=False) / np.sqrt(best.sum())
    if spread[1] < .002:
        return None
    return transform, best, metric, pixel


def verify_database(database, intrinsic, baseline, near, far, regions, progress):
    """Replace appearance-only database edges before any SfM model is constructed."""
    import pycolmap as pc

    edges, reports = [], []
    with pc.Database.open(database) as db:
        images = db.read_all_images()
        xyz, uv = stereo_features(db, images, intrinsic, baseline, near, far, regions)
        # Globally exclude these feature observations from all BA input edges.
        # Their stereo depths remain available for an out-of-BA metric audit.
        # SIFT can emit multiple orientations at the same pixel. Reserve spatial
        # cells together so duplicate detections cannot leak back into BA.
        reserved = {key: (((np.floor(uv[key][:, 0]/2).astype(np.int64)*73856093)
                           ^ (np.floor(uv[key][:, 1]/2).astype(np.int64)*19349663)) % 11 == 0)
                    if np.isfinite(points).all(1).sum() >= 60
                    else np.zeros(len(points), bool) for key, points in xyz.items()}
        lookup = {image.name: image for image in images}
        pairs = sorted([(i, j) for i in range(len(regions)) for j in range(i + 1, len(regions))], key=lambda pair: (pair[1] - pair[0], pair[0]))
        for number, (i, j) in enumerate(pairs):
            progress(f"双目度量匹配验证 {number + 1}/{len(pairs)}", number, len(pairs))
            a, b = lookup[f"left/{i:04d}.png"], lookup[f"left/{j:04d}.png"]
            matches = db.read_matches(a.image_id, b.image_id)
            if not len(matches):
                continue
            x, y = xyz[a.image_id][matches[:, 0]], xyz[b.image_id][matches[:, 1]]
            u, v = uv[a.image_id][matches[:, 0]], uv[b.image_id][matches[:, 1]]
            valid = np.isfinite(x).all(1) & np.isfinite(y).all(1)
            valid &= inside(u, regions[i], intrinsic) & inside(v, regions[j], intrinsic)
            selected = matches[valid]
            result = estimate(x[valid], y[valid], u[valid], v[valid], intrinsic, baseline, j - i > 2)
            report = dict(a=i, b=j, stereo_correspondences=len(selected), accepted=result is not None)
            if result is not None:
                transform, mask, metric, pixel = result
                edges.append(dict(a=i, b=j, transform=transform, matches=selected[mask],
                                  source=x[valid][mask], target=y[valid][mask],
                                  uv_a=u[valid][mask], uv_b=v[valid][mask],
                                  holdout=reserved[a.image_id][selected[mask, 0]] | reserved[b.image_id][selected[mask, 1]]))
                report.update(inliers=int(mask.sum()), median_mm=float(np.median(metric[mask]) * 1000),
                              median_px=float(np.median(pixel[mask])), transform=transform.tolist())
            reports.append(report)
        edges = sequence_consistent(edges, reports, intrinsic, baseline)
        Path("metric_matches.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        # No unverified right/right or cross-sensor temporal edge may bypass the check.
        db.clear_two_view_geometries()
        for index in range(len(regions)):
            left, right = [lookup[f"{side}/{index:04d}.png"] for side in ("left", "right")]
            original = db.read_matches(left.image_id, right.image_id)
            a, b = xyz[left.image_id], xyz[right.image_id]
            x, y = a[original[:, 0]], b[original[:, 1]]
            mask = np.isfinite(x).all(1) & np.isfinite(y).all(1)
            mask &= np.linalg.norm(x - (y + [baseline, 0, 0]), axis=1) < .002
            matches = original[mask]
            write_geometry(db, left, right, matches, np.eye(3), np.array([-baseline, 0, 0]), intrinsic, reserved)
        for edge in edges:
            edge["database_matches"] = 0
            for side_a in ("left", "right"):
                for side_b in ("left", "right"):
                    a, b = lookup[f"{side_a}/{edge['a']:04d}.png"], lookup[f"{side_b}/{edge['b']:04d}.png"]
                    sensor_a, sensor_b = np.eye(4), np.eye(4)
                    sensor_a[0, 3] = -baseline if side_a == "right" else 0
                    sensor_b[0, 3] = -baseline if side_b == "right" else 0
                    transform = sensor_b @ edge["transform"] @ np.linalg.inv(sensor_a)
                    matches = db.read_matches(a.image_id, b.image_id)
                    kept = validated_matches(matches, xyz[a.image_id], xyz[b.image_id], uv[a.image_id], uv[b.image_id],
                                             transform, intrinsic, baseline, edge["b"] - edge["a"] > 2)
                    # These correspondences have an independently fitted metric pose;
                    # one-sided depth can verify additional feature observations safely.
                    kept = kept[~reserved[a.image_id][kept[:, 0]] & ~reserved[b.image_id][kept[:, 1]]]
                    write_geometry(db, a, b, kept, transform[:3, :3], transform[:3, 3], intrinsic, reserved)
                    if len(kept) >= 15:
                        edge["database_matches"] += len(kept)
    np.savez_compressed("metric_evidence.npz", **{
        f"{e['a']}_{e['b']}_{key}": e[key] for e in edges for key in ("source", "target", "uv_a", "uv_b", "holdout")})
    return edges


def sequence_consistent(edges, reports, intrinsic, baseline):
    """Build nearby metric links first and check loop closures against that graph."""
    graph, kept = {}, []
    lookup = {(row["a"], row["b"]): row for row in reports}
    # Establish acquisition neighbours first, including smaller real cross-face
    # bridges. Rank distant closures by evidence instead of accepting the first
    # short-gap repeated logo: a well-supported unique front/back closure must
    # precede a weaker ambiguous side-face closure.
    ordered = sorted(edges, key=lambda edge: (
        0 if edge["b"]-edge["a"] <= 2 else 1,
        -len(edge["matches"])/(1+.15*(edge["b"]-edge["a"])),
    ))
    for edge in ordered:
        a, b = edge["a"], edge["b"]
        queue, visited, path = [(a, np.eye(4), 0)], {a}, None
        for node, transform, length in queue:
            if node == b:
                path = transform, length
                break
            for other, step in graph.get(node, []):
                if other not in visited:
                    visited.add(other)
                    queue.append((other, step @ transform, length + 1))
        if path is not None:
            transform, length = path
            x, y = edge["source"], edge["target"]
            discrepancy = np.linalg.norm(x @ transform[:3, :3].T + transform[:3, 3] - y, axis=1)
            sigma = np.maximum(.002, np.maximum(x[:, 2], y[:, 2]) ** 2 / (intrinsic["params"][0]*baseline))
            # Uncertainty grows with path length; a 10 cm false face connection
            # cannot be justified by the millimetre uncertainty of measured links.
            if np.median(discrepancy / sigma) > 3 * np.sqrt(length):
                lookup[(a, b)].update(accepted=False, reason="与优先建立的采集顺序度量路径不一致")
                continue
        kept.append(edge)
        graph.setdefault(a, []).append((b, edge["transform"]))
        graph.setdefault(b, []).append((a, np.linalg.inv(edge["transform"])))
    return kept


def validated_matches(matches, xyz_a, xyz_b, uv_a, uv_b, transform, intrinsic, baseline, distant):
    """Expand a verified edge using depth-backed, bidirectional camera projection."""
    if not len(matches):
        return matches
    x, y = xyz_a[matches[:, 0]], xyz_b[matches[:, 1]]
    u, v = uv_a[matches[:, 0]], uv_b[matches[:, 1]]
    have_a, have_b = np.isfinite(x).all(1), np.isfinite(y).all(1)
    predicted_b = x @ transform[:3, :3].T + transform[:3, 3]
    predicted_a = (y - transform[:3, 3]) @ transform[:3, :3]
    pixel_a = np.linalg.norm(project(predicted_b, intrinsic) - v, axis=1)
    pixel_b = np.linalg.norm(project(predicted_a, intrinsic) - u, axis=1)
    bound = 1.5 if distant else 2.0
    keep = (have_a | have_b) & (~have_a | (pixel_a <= bound)) & (~have_b | (pixel_b <= bound))
    both = have_a & have_b
    tolerance = np.maximum(.002, np.maximum(x[:, 2], y[:, 2]) ** 2 / (intrinsic["params"][0] * baseline))
    keep[both] &= np.linalg.norm(predicted_b[both] - y[both], axis=1) <= tolerance[both]
    return matches[keep]


def write_geometry(db, a, b, matches, rotation, translation, intrinsic, reserved):
    """Store only verified correspondences with their metric relative camera pose."""
    import pycolmap as pc

    matches = matches[~reserved[a.image_id][matches[:, 0]] & ~reserved[b.image_id][matches[:, 1]]]
    if len(matches) < 15:
        return
    geometry = pc.TwoViewGeometry()
    geometry.config = pc.TwoViewGeometryConfiguration.CALIBRATED
    geometry.cam2_from_cam1 = pc.Rigid3d(pc.Rotation3d(rotation), translation)
    t = translation
    skew = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    geometry.E = skew @ rotation
    fx, fy, cx, cy = intrinsic["params"]
    inverse = np.linalg.inv([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    geometry.F = inverse.T @ geometry.E @ inverse
    geometry.inlier_matches = np.asarray(matches, dtype=np.uint32)
    db.write_two_view_geometry(a.image_id, b.image_id, geometry)


def audit(poses, edges, intrinsic, baseline):
    """Require a connected verified pose graph; report redundant edge conflicts."""
    reports, failures = [], []
    for edge in edges:
        names = [f"left/{edge[key]:04d}.png" for key in ("a", "b")]
        if not all(name in poses for name in names) or edge.get("database_matches", 0) < 15:
            continue
        a, b = [np.array(poses[name]["pose"]) for name in names]
        relative = b @ np.linalg.inv(a)
        x, y = edge["source"], edge["target"]
        predicted_b = x @ relative[:3, :3].T + relative[:3, 3]
        predicted_a = (y - relative[:3, 3]) @ relative[:3, :3]
        metric = np.linalg.norm(predicted_b - y, axis=1)
        pixel = np.maximum(np.linalg.norm(project(predicted_b, intrinsic) - edge["uv_b"], axis=1),
                           np.linalg.norm(project(predicted_a, intrinsic) - edge["uv_a"], axis=1))
        tolerance = np.maximum(.002, np.maximum(x[:, 2], y[:, 2]) ** 2 / (intrinsic["params"][0]*baseline))
        held = edge["holdout"]
        selected = held if held.sum() >= 3 else np.ones(len(x), bool)
        good = (metric <= tolerance * 2) & (pixel <= 3)
        passed = float(np.mean(good[selected])) >= .75
        report = dict(a=edge["a"], b=edge["b"], passed=passed, out_of_ba=int(held.sum()),
                      observations=int(selected.sum()), median_mm=float(np.median(metric[selected])*1000),
                      median_px=float(np.median(pixel[selected])), good_ratio=float(np.mean(good[selected])))
        reports.append(report)
        if not passed:
            failures.append(f"{edge['a']+1}→{edge['b']+1} ({report['median_mm']:.1f} mm / {report['median_px']:.1f} px)")
    trajectory = []
    previous = None
    for name in sorted(name for name in poses if name.startswith("left/")):
        pose = np.array(poses[name]["pose"])
        up = pose[:3, :3].T @ np.array([0, -1, 0])
        trajectory.append(dict(image=name, center_m=np.linalg.inv(pose)[:3, 3].tolist(),
                               up=up.tolist(), up_change_deg=None if previous is None else
                               float(np.rad2deg(np.arccos(np.clip(up @ previous, -1, 1))))))
        previous = up
    # Failed redundant edges are warnings only when every registered exposure
    # remains connected through edges that independently passed the same tests.
    nodes = {int(Path(name).stem) for name in poses if name.startswith("left/")}
    graph = {node: set() for node in nodes}
    for row in reports:
        if row["passed"]:
            graph[row["a"]].add(row["b"])
            graph[row["b"]].add(row["a"])
    reached = set()
    queue = [min(nodes)] if nodes else []
    reached.update(queue)
    for node in queue:
        for other in graph[node]:
            if other not in reached:
                reached.add(other)
                queue.append(other)
    connected = bool(reports) and reached == nodes
    Path("global_geometry.json").write_text(json.dumps(dict(passed=connected, edges=reports, trajectory=trajectory,
        warnings=failures, verified_connected_frames=len(reached), registered_frames=len(nodes)), indent=2), encoding="utf-8")
    if not reports:
        raise ValueError("缺少可独立验收的双目视角连接，未执行融合。")
    if not connected:
        raise ValueError("通过几何验收的视角连接图不连通，未执行融合：" + "；".join(failures[:5]))
    return reports


def initialize_rig(database, edges):
    """Initialize only a connected, metric-verified rig component for native SfM/BA."""
    import heapq
    import pycolmap as pc

    graph = {}
    for edge in edges:
        if edge.get("database_matches", 0) < 15:
            continue
        a, b = edge["a"], edge["b"]
        cost = (1+.1*(b-a))/np.sqrt(len(edge["matches"]))
        graph.setdefault(a, []).append((b, edge["transform"], cost))
        graph.setdefault(b, []).append((a, np.linalg.inv(edge["transform"]), cost))
    components, seen = [], set()
    for node in graph:
        if node in seen:
            continue
        group, queue = [], [node]
        seen.add(node)
        for current in queue:
            group.append(current)
            for other, _, _ in graph[current]:
                if other not in seen:
                    seen.add(other); queue.append(other)
        components.append(group)
    if not components:
        raise ValueError("未建立可验证的双目度量连接，不能初始化重建。")
    selected = max(components, key=len)
    root = min(selected)
    poses, costs, queue = {root: np.eye(4)}, {root: 0.}, [(0., root)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost > costs[node]:
            continue
        for other, step, weight in graph[node]:
            if cost + weight < costs.get(other, np.inf):
                costs[other] = cost + weight
                poses[other] = step @ poses[node]
                heapq.heappush(queue, (cost+weight, other))
    model = pc.Reconstruction()
    with pc.Database.open(database) as db:
        images = [image for image in db.read_all_images() if int(Path(image.name).stem) in poses]
        frame_by_image = {data.id: frame.frame_id for frame in db.read_all_frames() for data in frame.data_ids}
        for image in images:
            image.frame_id = frame_by_image[image.image_id]
        frame_ids = {image.frame_id for image in images}
        frames = [frame for frame in db.read_all_frames() if frame.frame_id in frame_ids]
        rig_ids = {frame.rig_id for frame in frames}
        for camera in db.read_all_cameras():
            model.add_camera(camera)
        for rig in db.read_all_rigs():
            if rig.rig_id in rig_ids:
                model.add_rig(rig)
        for frame in frames:
            model.add_frame(frame)
        for image in images:
            image.points2D = pc.Point2DList([pc.Point2D(xy=point) for point in db.read_keypoints(image.image_id)[:, :2]])
            model.add_image(image)
        for image in images:
            if not image.name.startswith("left/"):
                continue
            pose = poses[int(Path(image.name).stem)]
            frame = model.frames[image.frame_id]
            frame.set_cam_from_world(image.camera_id, pc.Rigid3d(pose[:3]))
            model.register_frame(frame.frame_id)
    return model, [dict(images=len(group)*2) for group in components]


def audit_surfaces(frames, edges, intrinsic, baseline):
    """Record bidirectional pre-fusion surface alignment without filtering any points."""
    from .scan_depth import world_points

    lookup = {frame["index"]: frame for frame in frames}
    reports = []
    for edge in edges:
        if edge["a"] not in lookup or edge["b"] not in lookup:
            continue
        directions = []
        for a, b in ((edge["a"], edge["b"]), (edge["b"], edge["a"])):
            source, target = lookup[a], lookup[b]
            _, _, points = world_points(source["depth"][0], intrinsic, source["poses"][0])
            # Bound diagnostic cost only; integration still uses every measured pixel.
            points = points[::max(1, len(points)//3000)]
            pose = target["poses"][0]
            camera = points @ pose[:3, :3].T + pose[:3, 3]
            uv = np.rint(project(camera, intrinsic)).astype(int)
            visible = (camera[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < intrinsic["width"])
            visible &= (uv[:, 1] >= 0) & (uv[:, 1] < intrinsic["height"])
            uv, z = uv[visible], camera[visible, 2]
            measured = target["depth"][0][uv[:, 1], uv[:, 0]]
            tolerance = np.maximum(.002, z*z/(intrinsic["params"][0]*baseline))
            supported = measured > 0
            # A point behind a nearer measured surface is occluded, not misregistered.
            supported &= z <= measured + tolerance
            error = np.abs(z[supported] - measured[supported])
            directions.append(dict(a=a, b=b, compared=len(error),
                                   median_mm=float(np.median(error)*1000) if len(error) else None,
                                   agreement=float(np.mean(error <= tolerance[supported])) if len(error) else None))
        reports.append(dict(a=edge["a"], b=edge["b"], directions=directions))
    Path("surface_alignment.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
