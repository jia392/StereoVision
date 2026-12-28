"""Collect stereo candidates first, then build one strictly verified connected scan."""

import hashlib
import copy
import json
import logging
import shutil
import threading
import time
import traceback
from dataclasses import asdict
from functools import lru_cache
from contextlib import contextmanager

import cv2
import numpy as np

from . import (
    calibration,
    cloud,
    reconstruction,
    scan_surface,
    scan_alignment,
    scan_reliability,
)
from .stereo import MatchSettings, process
from .storage import path, read_image, save_image, uid, write_json


def collection(task):
    """Expose legacy accepted and failed captures as candidates without rewriting images."""
    if "candidates" in task:
        return task
    task = dict(task, candidates=[])
    seen = set()
    entries = [dict(view, legacy=True) for view in task.get("views", [])]
    folder = path("scans/" + task["id"] + "/attempts")
    if folder.is_dir():
        for file in sorted(folder.glob("*.json")):
            entries.append(json.loads(file.read_text(encoding="utf-8")))
    for entry in entries:
        frame_id = entry.get("frame_id")
        if not frame_id or frame_id in seen:
            continue
        seen.add(frame_id)
        task["candidates"].append(
            dict(
                id=entry["id"],
                source_frame_id=frame_id,
                region=entry.get("region", [0, 0, 1, 1]),
                status="pending",
                reason="已有图像，等待统一处理。",
                captured_at=entry.get("created_at", 0),
            )
        )
    return task


def candidate_folder(sid, candidate):
    """Locate original files while preserving legacy frame storage."""
    if candidate.get("source_frame_id"):
        return path("frames/" + candidate["source_frame_id"])
    return path("scans/" + sid + "/candidates/" + candidate["id"])


def candidate_images(sid, candidate):
    """Read the original stereo pair, never decode geometry from a depth preview."""
    folder = candidate_folder(sid, candidate)
    return tuple(
        read_image((folder / name).read_bytes())
        for name in ("raw_left.png", "raw_right.png")
    )


def preview_image(left, right, parameters):
    """Display rectified coordinates when possible; collection itself does not need depth."""
    try:
        return calibration.rectify(left, right, parameters)[0]
    except (ValueError, cv2.error):
        return left


def failure_reason(error):
    """Explain the specific failed registration gate in simple Chinese."""
    detail = error.detail
    metrics = detail["metrics"]
    code = detail["code"]
    if code == "scan_matches_low":
        return (
            f"共同图像匹配不足：{metrics.get('mutual_matches', 0)} 对，至少需要 15 对。"
        )
    if code == "scan_depth_low":
        return (
            f"参考深度支持不足：{metrics.get('depth_matches', 0)} 对，至少需要 15 对。"
        )
    if code == "scan_pnp_failed":
        return f"位姿验证未通过：{metrics.get('pnp_inliers', 0)} 个内点；需要至少 15 个，并通过投影误差检查。"
    return {
        "scan_features_low": "可辨认的图像特征不足，无法可靠匹配。",
        "scan_geometry_low": "定位点过于集中，无法稳定确定相机位置。",
        "scan_scene_low": "可用于点云配准的可靠深度点不足 100 个。",
        "scan_icp_failed": "点云重叠、对齐误差或位姿修正量未通过检查。",
        "scan_surface_failed": "局部对齐通过，但大范围深度一致性或覆盖不足，未加入融合。",
        "scan_reference_conflict": "多个视角给出的位置互相矛盾，未强行融合。",
        "scan_object_rgb_low": "物体内预留的独立图像特征不足，无法可靠检查配准。",
        "scan_object_rgb_failed": "物体图像重投影检查未通过，未强行采用该配准。",
        "scan_object_anchors_low": "独立物体定位锚点不足，未采用该连接候选。",
        "scan_object_depth_low": "物体的双向原始深度一致性不足，未强行融合。",
    }.get(code, "尚未找到可靠的配准关系，请增加相邻视角的重叠。")


def mutual_count(a, b):
    """Rank possible graph edges by descriptor overlap; this does not accept a pose."""
    if a is None or b is None or min(len(a), len(b)) < 2:
        return 0
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = {
        pair[0].queryIdx: pair for pair in matcher.knnMatch(a, b, k=2) if len(pair) == 2
    }
    reverse = {
        pair[0].queryIdx: pair for pair in matcher.knnMatch(b, a, k=2) if len(pair) == 2
    }
    counts = [0, 0]
    for pair in forward.values():
        m, n = pair
        back = reverse.get(m.trainIdx)
        if back is not None and back[0].trainIdx == m.queryIdx:
            counts[0] += int(m.distance < 0.75 * n.distance)
            counts[1] += int(back[0].distance < 0.75 * back[1].distance)
    return max(counts)


def object_descriptors(record, image_size):
    """Keep object matches discoverable when unrelated background features dominate matching."""
    points, descriptors, _ = record["features"]
    if descriptors is None:
        return None
    width, height = image_size
    x0, y0, x1, y1 = record["candidate"]["region"]
    xy = np.array([point.pt for point in points]).reshape(-1, 2)
    selected = (
        (xy[:, 0] >= x0 * width)
        & (xy[:, 0] < x1 * width)
        & (xy[:, 1] >= y0 * height)
        & (xy[:, 1] < y1 * height)
    )
    return descriptors[selected]


def compatible_poses(a, b):
    """Keep the existing five-centimetre/ten-degree consistency bound between references."""
    delta = np.linalg.inv(a) @ b
    angle = np.arccos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1))
    return np.linalg.norm(delta[:3, 3]) <= 0.05 and angle <= np.deg2rad(10)


def connected_groups(adjacency):
    """Find independently connected scan groups without inventing transforms between them."""
    groups, remaining = [], set(adjacency)
    while remaining:
        group, queue = set(), [min(remaining)]
        while queue:
            node = queue.pop()
            if node in group:
                continue
            group.add(node)
            queue.extend(set(adjacency[node]) - group)
        remaining -= group
        groups.append(group)
    return groups


class BatchReconstructor:
    """Serialize batch jobs and publish progress through the task metadata."""

    def __init__(self):
        """Keep one bounded reconstruction job active without taking ownership of the camera."""
        self.lock = threading.Lock()
        self.edits = threading.RLock()
        self.cancel_event = threading.Event()
        self.active = None
        self.latest = None

    def cancel(self):
        """Request a safe stop between processing steps during application shutdown."""
        self.cancel_event.set()

    def checkpoint(self):
        """Stop without deleting source images or publishing an unfinished fused result."""
        if self.cancel_event.is_set():
            raise ValueError("处理已停止，候选原图已保留，可重新统一处理。")

    @contextmanager
    def editing(self, sid):
        """Prevent collection edits from racing with the start of a batch job."""
        with self.edits:
            if self.busy(sid):
                raise ValueError("正在统一处理，请完成后再修改候选图片。")
            yield

    def busy(self, sid):
        """Report whether this task is being changed by the running job."""
        return self.active == sid

    def read(self, sid):
        """Load candidate metadata and identify jobs interrupted by a server restart."""
        with self.edits:
            # Polling uses an immutable in-memory snapshot while a job is writing progress.
            if (
                self.latest
                and self.latest["id"] == sid
                and (
                    self.busy(sid)
                    or self.latest.get("batch", {}).get("state") == "failed"
                )
            ):
                task = copy.deepcopy(self.latest)
            else:
                task = collection(
                    json.loads(
                        path("scans/" + sid + "/scan.json").read_text(encoding="utf-8")
                    )
                )
            if task.get("batch", {}).get("state") == "running" and not self.busy(sid):
                task["batch"] = dict(
                    task["batch"],
                    state="interrupted",
                    message="上次处理已中断，可重新点击统一处理。",
                )
            return task

    def write(self, task):
        """Serialize progress readers/writers and retry transient Windows file-sharing errors."""
        with self.edits:
            self.latest = copy.deepcopy(task)
            for attempt in range(8):
                try:
                    write_json(path("scans/" + task["id"] + "/scan.json"), task)
                    return
                except OSError as error:
                    if (
                        getattr(error, "winerror", None) not in (5, 32, 33)
                        or attempt == 7
                    ):
                        raise
                    # Antivirus tools and unrelated readers may briefly hold the destination open.
                    time.sleep(min(0.025 * 2**attempt, 0.5))

    def progress(self, task, message, done, total):
        """Update a processing stage without exposing partial results as a fused model."""
        task["batch"].update(message=message, done=done, total=total)
        self.write(task)

    def run(self, sid):
        """Prepare all candidates, find reliable connections, select one group, and fuse it."""
        with self.edits:
            if not self.lock.acquire(blocking=False):
                raise ValueError("另一个扫描任务正在处理，请完成后再试。")
            self.cancel_event.clear()
            self.active = sid
        task = None
        try:
            task = self.read(sid)
            if not task["candidates"]:
                raise ValueError("请先采集并保存候选图片。")
            run_id = uid()
            task["batch"] = dict(
                state="running",
                run_id=run_id,
                done=0,
                total=len(task["candidates"]),
                message="正在检查候选图像。",
            )
            task["fused"] = False
            self.write(task)
            result = self._process(task, run_id)
            self.write(result)
            return result
        except Exception as error:
            if task is not None and task.get("batch", {}).get("state") == "running":
                reason = (
                    "进度文件暂时被占用，保存重试仍未成功。"
                    if isinstance(error, OSError)
                    and getattr(error, "winerror", None) in (5, 32, 33)
                    else "处理程序遇到异常。"
                )
                task["batch"].update(
                    state="interrupted" if self.cancel_event.is_set() else "failed",
                    message="处理已停止，候选原图已保留，可重新统一处理。"
                    if self.cancel_event.is_set()
                    else reason + "候选原图已保留，错误详情已记录。",
                    error_type=type(error).__name__,
                    error_message=str(error),
                )
                try:
                    write_json(
                        path(
                            "scans/"
                            + sid
                            + "/runs/"
                            + task["batch"]["run_id"]
                            + "/error.json"
                        ),
                        dict(
                            type=type(error).__name__,
                            message=str(error),
                            traceback=traceback.format_exc(),
                            done=task["batch"].get("done"),
                            total=task["batch"].get("total"),
                        ),
                    )
                except OSError:
                    logging.exception("Could not persist the batch error record")
                try:
                    self.write(task)
                except OSError:
                    # The runtime snapshot still tells polling clients that the job failed.
                    logging.exception("Could not persist the final batch state")
                if not self.cancel_event.is_set():
                    logging.exception("Batch scan processing failed")
                    raise reconstruction.RegistrationFailure(
                        "scan_batch_failed",
                        "batch",
                        task["batch"]["message"],
                        dict(
                            done=task["batch"].get("done", 0),
                            total=task["batch"].get("total", 0),
                        ),
                    ) from error
            raise
        finally:
            self.active = None
            self.lock.release()

    def _prepare(self, task, candidate, run_folder):
        """Use the unchanged stereo pipeline and record independent support for base selection."""
        folder = candidate_folder(task["id"], candidate)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta.get("calibration", task["calibration"]) != task["calibration"]:
            raise ValueError("采集标定与任务不一致，不能混合处理。")
        left, right = candidate_images(task["id"], candidate)
        settings = reconstruction.scan_settings(
            MatchSettings(**meta.get("settings", {})), task["calibration"], task["near"]
        )
        frame = process(left, right, task["calibration"], settings)
        frame.update(calibration=task["calibration"], settings=settings.model_dump())
        sharpness = float(
            cv2.Laplacian(
                cv2.cvtColor(frame["left"], cv2.COLOR_BGR2GRAY), cv2.CV_64F
            ).var()
        )
        if sharpness < 12:
            raise ValueError(
                f"画面模糊或缺少纹理，清晰度为 {sharpness:.1f}；请停稳并改善照明。"
            )
        features = reconstruction.scene_features(frame)
        frame["_scene_features"] = features
        points, descriptors, dense = features
        sparse = reconstruction.sparse_stereo_geometry(frame, points, descriptors)
        anchors = dense | np.isfinite(sparse).all(axis=1)
        # Fusion keeps raw object samples; scene ICP and pose refinement build their own clouds.
        fusion_input = scan_surface.object_observations(
            frame, candidate["region"], task["near"], task["far"]
        )
        scene_count = len(
            reconstruction.supported_cloud(
                frame, depth_range=(task["near"], task["far"])
            ).points
        )
        if scene_count < 100:
            raise ValueError(
                f"可靠配准点只有 {scene_count} 个，至少需要 100 个；请检查深度和拍摄距离。"
            )
        destination = run_folder / candidate["id"]
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination / "metric.npz",
            **{
                k: frame[k]
                for k in (
                    "xyz",
                    "mask",
                    "measurement_mask",
                    "raw_disparity",
                    "lr_error",
                    "wls_confidence",
                )
                if frame.get(k) is not None
            },
        )
        save_image(destination / "left.png", frame["left"])
        save_image(destination / "right.png", frame["right"])
        cloud.o3d().io.write_point_cloud(
            str(destination / "fusion_input.ply"), fusion_input
        )
        quality = dict(
            image_features=len(points),
            reliable_features=int(anchors.sum()),
            reliable_depth_ratio=float(frame["measurement_mask"].mean()),
            scene_points=scene_count,
            object_points=len(fusion_input.points),
            fusion_input_voxel_m=scan_surface.FUSION_INPUT_VOXEL_M,
            sharpness=sharpness,
        )
        candidate.update(
            quality=quality, status="processing", reason="深度已计算，等待配准。"
        )
        return dict(
            candidate=candidate,
            folder=destination,
            features=features,
            settings=settings.model_dump(),
            quality=quality,
        )

    def _process(self, task, run_id):
        """Build a validated overlap graph; disconnected groups never share an invented origin."""
        run_folder = path("scans/" + task["id"] + "/runs/" + run_id)
        records, hashes = [], set()
        for index, candidate in enumerate(task["candidates"]):
            self.checkpoint()
            candidate.pop("quality", None)
            candidate.pop("view_id", None)
            if not candidate.get("region"):
                candidate.update(
                    status="rejected", reason="尚未选取物体范围，请查看图片并补选。"
                )
            else:
                try:
                    raw = candidate_images(task["id"], candidate)
                    digest = hashlib.sha256(
                        raw[0].tobytes() + raw[1].tobytes()
                    ).hexdigest()
                    if digest in hashes:
                        raise ValueError(
                            "与另一候选完全相同，已保留一份，未重复加入融合。"
                        )
                    record = self._prepare(task, candidate, run_folder)
                    hashes.add(digest)
                    records.append(record)
                except (ValueError, RuntimeError, OSError, cv2.error) as error:
                    message = str(error)
                    if "Target region" in message:
                        message = (
                            "物体选框内有效深度点不足 100 个，请调整选框或拍摄距离。"
                        )
                    elif "Calibration resolution" in message:
                        message = "图像分辨率与任务标定不一致。"
                    elif "Image width too small" in message:
                        message = "图像宽度不足以覆盖任务所需的视差范围。"
                    elif "Left/right" in message:
                        message = "左右图像尺寸不一致，不能计算可靠深度。"
                    elif "decode image" in message:
                        message = "原图无法解码，请重新采集。"
                    elif "Filtering left" in message:
                        message = "物体区域有效三维点过少，请调整选框或拍摄距离。"
                    elif isinstance(error, OSError):
                        message = "候选原图缺失或无法读取，请重新采集。"
                    elif isinstance(error, (RuntimeError, cv2.error)):
                        message = "深度或点云计算未完成，请检查图像质量和标定。"
                    candidate.update(status="rejected", reason=message)
            self.progress(
                task,
                f"检查图像 {index + 1}/{len(task['candidates'])}",
                index + 1,
                len(task["candidates"]),
            )

        @lru_cache(maxsize=3)
        def frame(index):
            """Bound full XYZ memory while reusing detected image features across pair checks."""
            record = records[index]
            with np.load(record["folder"] / "metric.npz", allow_pickle=False) as arrays:
                result = {k: arrays[k].copy() for k in arrays.files}
            result.update(
                left=read_image((record["folder"] / "left.png").read_bytes()),
                right=read_image((record["folder"] / "right.png").read_bytes()),
                calibration=task["calibration"],
                settings=record["settings"],
                _scene_features=record["features"],
                object_region=record["candidate"]["region"],
                _scan_id=record["candidate"]["id"],
            )
            return result

        object_guard = scan_alignment.ObjectAlignment()
        object_features = [
            object_descriptors(record, task["calibration"]["image_size"])
            for record in records
        ]
        scores = {}
        for i in range(len(records)):
            self.checkpoint()
            for j in range(i):
                scores[i, j] = mutual_count(
                    records[i]["features"][1], records[j]["features"][1]
                )
                if scores[i, j] < 15:
                    scores[i, j] = max(
                        scores[i, j],
                        mutual_count(object_features[i], object_features[j]),
                    )
            self.progress(
                task, f"寻找重叠视角 {i + 1}/{len(records)}", i + 1, len(records)
            )
        # Search every pair with sufficient image overlap; do not discard a possible bridge by rank.
        # Geometry still has to pass the unchanged PnP and ICP limits in at least one direction.
        pairs = {pair for pair, count in scores.items() if count >= 15}
        adjacency = {i: {} for i in range(len(records))}
        failures = {i: [] for i in range(len(records))}
        for number, (i, j) in enumerate(sorted(pairs, key=lambda pair: -scores[pair])):
            self.checkpoint()
            for source, target in ((i, j), (j, i)):
                try:
                    transform, report = object_guard.register(
                        frame(source),
                        frame(target),
                        (task["near"], task["far"]),
                    )
                    report.update(
                        scan_surface.validate_pair(
                            frame(source), frame(target), transform
                        )
                    )
                    weight = report["fitness"] / max(report["rmse"], 0.001)
                    adjacency[source][target] = (transform, weight, report)
                    adjacency[target][source] = (
                        np.linalg.inv(transform),
                        weight,
                        report,
                    )
                    break
                except reconstruction.RegistrationFailure as error:
                    failures[i].append(error)
                    failures[j].append(error)
            self.progress(
                task, f"验证配准关系 {number + 1}/{len(pairs)}", number + 1, len(pairs)
            )
        frame.cache_clear()
        # Keep the established graph as the base. Extra object hypotheses may only
        # connect separate groups, never add redundant constraints inside a trusted group.
        initial_groups = connected_groups(adjacency)
        base_group = max(
            initial_groups,
            key=lambda g: (
                len(g),
                sum(records[i]["quality"]["reliable_features"] for i in g),
            ),
            default=set(),
        )
        base_degrees = {i: len(adjacency[i]) for i in base_group}
        labels = {i: group for group in initial_groups for i in group}
        bridge_checks = []
        for number, (i, j) in enumerate(sorted(pairs, key=lambda pair: -scores[pair])):
            self.checkpoint()
            if labels[i] is labels[j]:
                continue
            self.progress(
                task,
                f"尝试连接独立视角组 {number + 1}/{len(pairs)}",
                number + 1,
                len(pairs),
            )
            for source, target in ((i, j), (j, i)):
                try:
                    transform, report = object_guard.register_object(
                        frame(source), frame(target), (task["near"], task["far"])
                    )
                    weight = report["fitness"] / max(report["rmse"], 0.001)
                    adjacency[source][target] = (transform, weight, report)
                    adjacency[target][source] = (
                        np.linalg.inv(transform),
                        weight,
                        report,
                    )
                    bridge_checks.append(
                        dict(
                            source=source, target=target, accepted=True, metrics=report
                        )
                    )
                    merged = labels[i] | labels[j]
                    for node in merged:
                        labels[node] = merged
                    break
                except reconstruction.RegistrationFailure as error:
                    failures[i].append(error)
                    failures[j].append(error)
                    bridge_checks.append(
                        dict(
                            source=source,
                            target=target,
                            accepted=False,
                            failure=error.detail,
                        )
                    )
        write_json(run_folder / "object_bridge_checks.json", bridge_checks)
        task["batch"]["object_bridge_attempts"] = len(bridge_checks)
        task["batch"]["object_bridges_accepted"] = sum(
            check["accepted"] for check in bridge_checks
        )
        frame.cache_clear()
        task["batch"]["object_icp_rejected"] = object_guard.icp_rejected
        task["batch"]["object_icp_accepted"] = object_guard.icp_accepted
        # Preserve accepted pair constraints so later checks can be reproduced without re-matching.
        write_json(
            run_folder / "registration_graph.json",
            dict(
                candidates=[record["candidate"]["id"] for record in records],
                edges=[
                    dict(
                        source=i,
                        target=j,
                        transform=edge[0].tolist(),
                        weight=edge[1],
                        report=edge[2],
                    )
                    for i in adjacency
                    for j, edge in adjacency[i].items()
                    if i < j
                ],
            ),
        )
        components = connected_groups(adjacency)
        components.sort(
            key=lambda group: (
                len(group),
                sum(records[i]["quality"]["reliable_features"] for i in group),
            ),
            reverse=True,
        )
        task["batch"]["registration_groups"] = [
            [records[i]["candidate"]["id"] for i in sorted(group)]
            for group in components
        ]
        group = components[0] if components else set()
        roots = [
            i
            for i in (group & base_group or group)
            if records[i]["quality"]["reliable_features"] >= 15
        ]
        poses, reports, conflicts = {}, {}, set()
        fixed_nodes = set()
        if roots:
            index_by_id = {
                record["candidate"]["id"]: i for i, record in enumerate(records)
            }
            saved = {
                index_by_id[view["id"]]: np.array(view["pose"], float)
                for view in task.get("views", [])
                if view["id"] in index_by_id
            }
            saved_root = next(
                (
                    index_by_id[view["id"]]
                    for view in task.get("views", [])
                    if view["id"] in index_by_id and view.get("registration") is None
                ),
                None,
            )
            root = max(
                roots,
                key=lambda i: (
                    base_degrees.get(i, len(adjacency[i])),
                    records[i]["quality"]["reliable_features"],
                ),
            )
            if saved_root in roots:
                root = saved_root
            # Reuse a saved base only after it passes today's independent image/depth
            # checks and retains a verified path to the root. Failed reuse falls back to a fresh fit.
            if root in saved and len(saved) >= 2:
                try:
                    origin = np.linalg.inv(saved[root])
                    normalized = {
                        i: origin @ pose for i, pose in saved.items() if i in group
                    }
                    if any(
                        pose.shape != (4, 4) or not np.isfinite(pose).all()
                        for pose in normalized.values()
                    ):
                        raise ValueError("Invalid saved pose")
                    trial_edges = {
                        i: dict(neighbors) for i, neighbors in adjacency.items()
                    }
                    verified, lost = object_guard.final_check(
                        normalized, trial_edges, frame, root
                    )
                    if (
                        not lost
                        and len(verified) == len(normalized)
                        and len(verified) >= 2
                    ):
                        poses = verified
                        adjacency = trial_edges
                        fixed_nodes = set(verified)
                        for view in task.get("views", []):
                            if index_by_id.get(view["id"]) in poses:
                                reports[index_by_id[view["id"]]] = dict(
                                    view.get("registration") or {},
                                    reused_verified_pose=True,
                                )
                except (
                    ValueError,
                    np.linalg.LinAlgError,
                    reconstruction.RegistrationFailure,
                ):
                    pass
            poses[root] = np.eye(4)
            reports[root] = None
            while True:
                options = [
                    (
                        node in base_group,
                        max(
                            edge[1]
                            for neighbor, edge in adjacency[node].items()
                            if neighbor in poses
                        ),
                        node,
                    )
                    for node in group - set(poses) - conflicts
                    if set(adjacency[node]) & set(poses)
                ]
                if not options:
                    break
                _, _, node = max(options)
                proposals = [
                    (poses[neighbor] @ edge[0], edge[1], edge[2], neighbor)
                    for neighbor, edge in adjacency[node].items()
                    if neighbor in poses
                ]
                proposals.sort(key=lambda item: -item[1])
                if any(
                    not compatible_poses(proposals[0][0], item[0])
                    for item in proposals[1:]
                ):
                    conflicts.add(node)
                    continue
                poses[node] = proposals[0][0]
                reports[node] = dict(
                    proposals[0][2],
                    reference_candidates=len(proposals),
                    reference_matches=len(proposals),
                    reference_id=records[proposals[0][3]]["candidate"]["id"],
                )
        final_rejections = set()
        task["batch"]["verified_base_views"] = len(fixed_nodes)
        if len(poses) >= 2:
            poses, removed = object_guard.final_check(poses, adjacency, frame, root)
            final_rejections.update(removed)
            task["batch"]["rejected_connections"] = list(object_guard.rejected_edges)
            self.progress(task, "正在联合优化相机位置并复查整帧深度。", 0, 1)
            if fixed_nodes:
                optimized = False
            else:
                poses, optimized = scan_surface.optimize_poses(
                    poses, adjacency, frame, root, object_guard=object_guard
                )
            task["batch"]["poses_optimized"] = optimized
            self.progress(task, "正在联合拟合物体图像与原始三维约束。", 0, 1)
            poses, joint = object_guard.joint_layout(
                poses, adjacency, frame, root, fixed_nodes=fixed_nodes
            )
            task["batch"]["object_joint_refinement"] = joint
            self.progress(
                task, "正在用拟合特征细化多参考位姿，并保留独立验收特征。", 0, 1
            )
            poses, object_updates = object_guard.refine_layout(
                poses, adjacency, frame, root, fixed_nodes=fixed_nodes
            )
            task["batch"]["object_pose_refinement"] = object_updates
            self.progress(task, "正在细化物体配准并检查独立表面误差。", 0, 1)
            if fixed_nodes:
                refinement = []
            else:
                poses, refinement = scan_surface.refine_poses(
                    poses, adjacency, frame, root, object_guard=object_guard
                )
            task["batch"]["surface_refinement"] = refinement
            self.progress(task, "正在独立复查最终物体图像与三维几何对齐。", 0, 1)
            poses, removed = object_guard.final_check(poses, adjacency, frame, root)
            final_rejections.update(removed)
            task["batch"]["rejected_connections"].extend(object_guard.rejected_edges)
            task["batch"]["object_final_rejected"] = removed
            task["batch"]["pose_validation_version"] = (
                "object_component_bridge_validation_v4"
            )
            task["batch"]["fusion_input_voxel_m"] = scan_surface.FUSION_INPUT_VOXEL_M
            task["batch"]["fusion_voxel_m"] = scan_surface.FUSION_VOXEL_M
        if len(poses) >= 2 and task.get("reliability_recovery", True):
            self._recover(task, records, poses, frame)
        views, fusion_inputs = [], {}

        for i, record in enumerate(records):
            self.checkpoint()
            candidate = record["candidate"]
            if i in poses:
                view_id = candidate["id"]
                destination = path("scans/" + task["id"] + "/" + view_id + ".ply")
                shutil.copyfile(
                    record["folder"] / "fusion_input.ply",
                    destination.with_suffix(".tmp"),
                )
                destination.with_suffix(".tmp").replace(destination)
                points = cloud.o3d().io.read_point_cloud(str(destination))
                fusion_inputs[i] = points
                candidate.update(
                    status="accepted",
                    reason="已采用：自动选择的基准视角。"
                    if reports[i] is None
                    else "已采用：位姿和点云配准检查通过。",
                    view_id=view_id,
                )
                views.append(
                    dict(
                        id=view_id,
                        candidate_id=view_id,
                        count=len(points.points),
                        pose=poses[i].tolist(),
                        region=candidate["region"],
                        registration=reports[i],
                    )
                )
            else:
                if i in final_rejections:
                    reason = (
                        "最终组合位姿未通过物体独立 RGB 和原始深度检查，未加入融合。"
                    )
                elif i in conflicts:
                    reason = "多个参考视角给出的位置互相矛盾，未强行融合。"
                elif adjacency[i]:
                    size = next(len(group) for group in components if i in group)
                    reason = f"位于独立视角组（共 {size} 张），与主组之间没有通过验证的连接，未强行融合。"
                elif failures[i]:
                    error = max(
                        failures[i],
                        key=lambda item: (
                            item.detail["stage"] == "icp",
                            item.detail["metrics"].get("pnp_inliers", 0),
                        ),
                    )
                    reason = failure_reason(error)
                elif record["quality"]["reliable_features"] < 15:
                    reason = f"独立深度定位点只有 {record['quality']['reliable_features']} 个，不能作为基准，也未找到可用参考连接。"
                else:
                    reason = "未找到足够共同特征，无法与其他候选可靠连接。"
                candidate.update(status="rejected", reason=reason)
        task.update(
            views=views,
            reports=[
                dict(view=index + 1, **view["registration"])
                for index, view in enumerate(views)
                if view["registration"]
            ],
            fused=False,
        )
        if len(fusion_inputs) >= 2:
            self.checkpoint()
            self.progress(task, "正在融合通过检查的视角。", 0, 1)
            try:
                merged, surface_stats = scan_surface.fuse_supported(
                    fusion_inputs, poses, frame
                )
            except reconstruction.RegistrationFailure as error:
                if error.detail["code"] != "scan_surface_failed":
                    raise
                # Insufficient observations are a completed quality decision, not a server error.
                for i in poses:
                    records[i]["candidate"].update(
                        status="rejected",
                        reason="定位可用，但物体范围内跨视角确认的表面不足，未生成融合模型。",
                    )
                    records[i]["candidate"].pop("view_id", None)
                task.update(views=[], reports=[], fused=False)
                task["batch"].update(
                    state="complete",
                    accepted=0,
                    rejected=len(task["candidates"]),
                    done=len(task["candidates"]),
                    total=len(task["candidates"]),
                    message="处理完成：物体表面的跨视角支持不足，未强行生成融合模型。",
                )
                return task
            for i, values in surface_stats.items():
                records[i]["candidate"]["quality"].update(values)
                records[i]["candidate"]["reason"] = (
                    f"已采用：跨视角确认 {values['confirmed_points']}/{values['input_points']} 个原始几何点。"
                )
                recovered = records[i]["candidate"]["quality"].get(
                    "recovered_points", 0
                )
                if recovered:
                    records[i]["candidate"]["reason"] += (
                        f" 独立验证恢复 {recovered} 个原始匹配点。"
                    )
            task["batch"]["confirmed_surface_points"] = len(merged.points)
            task["batch"]["geometry_source"] = (
                "verified_raw_stereo_with_independent_recovery"
                if task["batch"].get("recovery_recovered_points", 0)
                else "verified_raw_stereo"
            )
            self.checkpoint()
            cloud.o3d().io.write_point_cloud(str(run_folder / "fused.ply"), merged)
            shutil.copyfile(
                run_folder / "fused.ply", path("scans/" + task["id"] + "/fused.tmp")
            )
            path("scans/" + task["id"] + "/fused.tmp").replace(
                path("scans/" + task["id"] + "/fused.ply")
            )
            task["fused"] = True
        count = len(views)
        message = f"处理完成：采用 {count}/{len(task['candidates'])} 张，" + (
            "已生成融合点云。"
            if task["fused"]
            else "不足两个可合并视角，未生成融合点云。"
        )
        task["batch"].update(
            state="complete",
            message=message,
            done=len(task["candidates"]),
            total=len(task["candidates"]),
            accepted=count,
            rejected=len(task["candidates"]) - count,
        )
        task.pop("last_attempt", None)
        return task

    def _recover(self, task, records, poses, frame, settings=None):
        """Persist recovery only in the new run; original images and base masks stay unchanged."""
        settings = settings or scan_reliability.RecoverySettings()
        self.progress(
            task, "正在独立验证低置信度原始匹配，保留全局置信度门槛。", 0, len(poses)
        )
        masks, details, evidence = scan_reliability.recover(
            poses,
            frame,
            task["near"],
            task["far"],
            settings,
            self.checkpoint,
            lambda done, total: self.progress(
                task, f"独立验证低置信度原始匹配 {done}/{total}", done, total
            ),
        )
        for node in poses:
            folder = records[node]["folder"]
            with np.load(folder / "metric.npz", allow_pickle=False) as arrays:
                values = {
                    k: arrays[k].copy()
                    for k in arrays.files
                    if k not in ("scan_recovered_mask", "scan_stereo_verified_mask")
                }
            values["scan_recovered_mask"] = masks[node]
            np.savez_compressed(folder / "metric.npz", **values)
            np.savez_compressed(
                folder / "recovery_evidence.npz",
                **evidence[node],
                support_view_indices=np.array(list(poses)),
            )
            records[node]["candidate"]["quality"].update(details[node])
        frame.cache_clear()
        for node in poses:
            candidate = records[node]["candidate"]
            points = scan_surface.object_observations(
                frame(node), candidate["region"], task["near"], task["far"]
            )
            cloud.o3d().io.write_point_cloud(
                str(records[node]["folder"] / "fusion_input.ply"), points
            )
            candidate["quality"]["object_points"] = len(points.points)
        task["batch"].update(
            recovery_settings=asdict(settings),
            recovery_h2_candidates=sum(d["h2_candidates"] for d in details.values()),
            recovery_patch_candidates=sum(
                d.get("unique_patch_passed", 0) for d in details.values()
            ),
            recovery_recovered_points=sum(
                d["recovered_points"] for d in details.values()
            ),
            recovery_confirmation_source="two_original_reliable_views_and_rgb",
        )
        return masks, details, evidence
