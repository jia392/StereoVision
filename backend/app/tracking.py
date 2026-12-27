"""Track metric scene anchors across live previews without changing stereo settings."""

import threading
import time

import cv2
import numpy as np

from . import calibration, reconstruction


class ScanTracker:
    """Own one bounded preview tracker for the active moving-camera scan."""

    def __init__(self, camera):
        """Share camera snapshots while keeping tracking state under a separate lock."""
        self.camera = camera
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker = None
        self.session = None
        self.packet = None
        self.observation = None
        self.preview = None
        self.preview_at = time.monotonic()
        self.state = dict(state="idle", can_capture=False, message="请开启跟踪预览。")

    def stop(self):
        """Stop only tracking; never close the shared physical camera."""
        self.stop_event.set()
        if self.worker:
            self.worker.join(timeout=5)
            if self.worker.is_alive():
                raise ValueError("跟踪正在停止，请稍候再试。")
        self.worker = None
        with self.lock:
            self.session = None
            self.packet = None
            self.observation = None
            self.preview = None
            self.state = dict(state="idle", can_capture=False, message="跟踪已暂停。")

    def start(
        self,
        task,
        reference=None,
        reference_id=None,
        reference_pose=None,
        references=None,
        stereo_settings=None,
    ):
        """Load several accepted maps and allow preview even before localization succeeds."""
        self.stop()
        maps = []
        entries = (
            references
            if references is not None
            else [
                dict(
                    frame=reference,
                    id=reference_id,
                    pose=np.eye(4) if reference_pose is None else reference_pose,
                )
            ]
        )
        for entry in entries:
            if entry.get("frame") is None:
                continue
            try:
                pixels, xyz, descriptors = self._anchors(
                    entry["frame"], task, np.asarray(entry["pose"])
                )
            except (ValueError, cv2.error):
                continue
            maps.append(
                dict(
                    pixels=pixels,
                    xyz=xyz,
                    descriptors=descriptors,
                    gray=cv2.cvtColor(entry["frame"]["left"], cv2.COLOR_BGR2GRAY),
                    pose=np.asarray(entry["pose"]),
                    id=entry["id"],
                    kind="saved",
                )
            )
        active = maps[-1] if maps else None
        with self.lock:
            self.session = dict(
                task=task,
                reference_id=task["views"][-1]["id"] if task.get("views") else None,
                reference_ids=[v["id"] for v in task.get("views", [])],
                maps=maps,
                reference_gray=active["gray"] if active else None,
                pixels=active["pixels"].copy()
                if active
                else np.empty((0, 2), np.float32),
                xyz=active["xyz"].copy() if active else np.empty((0, 3)),
                gray=active["gray"] if active else None,
                last_seq=-1,
                stable_since=None,
                recovery_at=0.0,
                failure_since=None,
                heartbeat=time.monotonic(),
                paused=False,
                added_keyframes=0,
                added_anchors=0,
                keyframe_at=time.monotonic(),
                keyframe_pose=active["pose"] if active else np.eye(4),
                stereo_settings=stereo_settings
                or (reference or {}).get("settings", {}),
            )
            self.state = dict(
                state="starting",
                can_capture=False,
                can_freeze=False,
                message="正在检查多个参考视角；预览出现后可停稳定格检查。",
            )
        self.preview_at = time.monotonic()
        self.observation = None
        self.stop_event.clear()
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _anchors(self, frame, task, pose):
        """Seed SIFT and corner anchors using observed stereo depth, never WLS fill."""
        features, desc, supported = reconstruction.scene_features(frame)
        sparse = reconstruction.sparse_stereo_geometry(frame, features, desc)
        raw = reconstruction.motion_geometry(frame)
        h, w = frame["left"].shape[:2]
        pixels, points, descriptors = [], [], []
        for i, feature in enumerate(features):
            x, y = np.rint(feature.pt).astype(int)
            xyz = raw[y, x] if supported[i] else sparse[i]
            if np.isfinite(xyz).all() and task["near"] <= xyz[2] <= task["far"]:
                pixels.append(feature.pt)
                points.append(xyz)
                descriptors.append(desc[i])
        # Add spatially separated corners, rather than requiring a SIFT descriptor everywhere.
        valid = frame.get("measurement_mask", frame["mask"]) & np.isfinite(raw).all(
            axis=2
        )
        valid &= (raw[:, :, 2] >= task["near"]) & (raw[:, :, 2] <= task["far"])
        occupied = valid.astype(np.uint8) * 255
        for x, y in pixels:
            cv2.circle(occupied, (round(x), round(y)), 5, 0, -1)
        corners = cv2.goodFeaturesToTrack(
            cv2.cvtColor(frame["left"], cv2.COLOR_BGR2GRAY),
            maxCorners=600,
            qualityLevel=0.01,
            minDistance=7,
            mask=occupied,
        )
        if corners is not None:
            for x, y in corners.reshape(-1, 2):
                ix, iy = min(w - 1, round(float(x))), min(h - 1, round(float(y)))
                # Reproject at the actual corner coordinate to avoid rounded-pixel ray errors.
                xyz = reconstruction.triangulate_pixels(
                    frame, x, y, frame["raw_disparity"][iy, ix]
                )
                if np.isfinite(xyz).all() and task["near"] <= xyz[2] <= task["far"]:
                    pixels.append((x, y))
                    points.append(xyz)
        if len(points) < 15:
            raise reconstruction.RegistrationFailure(
                "scan_reference_low",
                "reference",
                "Fewer than 15 observed stereo anchors are inside the scan distance range",
                dict(reliable_features=len(points)),
            )
        points = np.asarray(points, float)
        world = points @ pose[:3, :3].T + pose[:3, 3]
        return (
            np.asarray(pixels, np.float32),
            world,
            np.asarray(descriptors, np.float32) if descriptors else None,
        )

    def _flow(self, gray, session):
        """Track small frame-to-frame motion with bidirectional optical-flow checks."""
        if session["gray"] is None or len(session["pixels"]) < 15:
            raise ValueError("No active flow anchors")
        previous = session["pixels"].reshape(-1, 1, 2).astype(np.float32)
        parameters = dict(
            winSize=(21, 21),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        current, forward, _ = cv2.calcOpticalFlowPyrLK(
            session["gray"], gray, previous, None, **parameters
        )
        if current is None:
            raise ValueError("No optical-flow observations")
        back, backward, _ = cv2.calcOpticalFlowPyrLK(
            gray, session["gray"], current, None, **parameters
        )
        if back is None:
            raise ValueError("No backward optical-flow observations")
        old, new = previous.reshape(-1, 2), current.reshape(-1, 2)
        h, w = gray.shape
        valid = forward.ravel().astype(bool) & backward.ravel().astype(bool)
        valid &= np.linalg.norm(back.reshape(-1, 2) - old, axis=1) <= 1.0
        valid &= (
            (new[:, 0] >= 5)
            & (new[:, 0] < w - 5)
            & (new[:, 1] >= 5)
            & (new[:, 1] < h - 5)
        )
        for i in np.flatnonzero(valid):
            a = cv2.getRectSubPix(session["gray"], (9, 9), tuple(old[i])).astype(float)
            b = cv2.getRectSubPix(gray, (9, 9), tuple(new[i])).astype(float)
            a -= a.mean()
            b -= b.mean()
            if (
                min(a.std(), b.std()) < 3
                or np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9) < 0.8
            ):
                valid[i] = False
        motion = (
            float(np.median(np.linalg.norm(new[valid] - old[valid], axis=1)))
            if valid.any()
            else float("inf")
        )
        return new[valid], session["xyz"][valid], motion

    def _matches(self, descriptors, keyframe):
        """Return mutual descriptor matches without counting one image feature twice."""
        saved = keyframe["descriptors"]
        if (
            descriptors is None
            or saved is None
            or min(len(descriptors), len(saved)) < 2
        ):
            return []
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        reverse = {m.queryIdx: m.trainIdx for m in matcher.match(saved, descriptors)}
        return [
            m
            for pair in matcher.knnMatch(descriptors, saved, k=2)
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < 0.75 * n.distance and reverse.get(m.trainIdx) == m.queryIdx
        ]

    def _recover(self, gray, session):
        """Try independent reference maps and a deduplicated shared metric anchor set."""
        features, descriptors = reconstruction.image_features(
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        )
        if descriptors is None or len(descriptors) < 15:
            raise ValueError("No current descriptors for relocalization")
        candidates, pooled, failure = [], {}, None
        for index, keyframe in enumerate(session["maps"]):
            matches = self._matches(descriptors, keyframe)
            pixels = np.asarray(
                [features[m.queryIdx].pt for m in matches], np.float32
            ).reshape(-1, 2)
            xyz = np.asarray(
                [keyframe["xyz"][m.trainIdx] for m in matches], float
            ).reshape(-1, 3)
            for match in matches:
                old = pooled.get(match.queryIdx)
                if old is None or match.distance < old[0]:
                    pooled[match.queryIdx] = (
                        match.distance,
                        features[match.queryIdx].pt,
                        keyframe["xyz"][match.trainIdx],
                    )
            try:
                pose, report = reconstruction.pose_from_correspondences(
                    xyz,
                    pixels,
                    session["task"]["calibration"],
                    dict(
                        tracked_points=len(pixels),
                        reference_candidates=len(session["maps"]),
                        source_keyframe=index + 1,
                    ),
                )
                candidates.append((pose, report, pixels, xyz))
            except reconstruction.RegistrationFailure as error:
                failure = error
        # Repeated observations of one physical point must not inflate the PnP inlier count.
        unique = {}
        for _, pixel, point in sorted(pooled.values(), key=lambda item: item[0]):
            unique.setdefault(tuple(np.rint(point / 0.005).astype(int)), (pixel, point))
        if len(unique) >= 15:
            pixels = np.asarray([v[0] for v in unique.values()], np.float32)
            xyz = np.asarray([v[1] for v in unique.values()], float)
            try:
                pose, report = reconstruction.pose_from_correspondences(
                    xyz,
                    pixels,
                    session["task"]["calibration"],
                    dict(
                        tracked_points=len(pixels),
                        reference_candidates=len(session["maps"]),
                        source_keyframe=0,
                    ),
                )
                candidates.append((pose, report, pixels, xyz))
            except reconstruction.RegistrationFailure as error:
                failure = error
        if not candidates:
            if failure is not None:
                raise failure
            raise ValueError("No reliable reference matches")
        candidates.sort(
            key=lambda item: (-item[1]["pnp_inliers"], item[1]["reprojection_rmse_px"])
        )
        best = candidates[0]
        for pose, _, _, _ in candidates[1:]:
            difference = np.linalg.inv(best[0]) @ pose
            angle = np.arccos(np.clip((np.trace(difference[:3, :3]) - 1) / 2, -1, 1))
            if np.linalg.norm(difference[:3, 3]) > 0.05 or angle > np.deg2rad(10):
                raise reconstruction.RegistrationFailure(
                    "scan_reference_conflict",
                    "pnp",
                    "Reference maps disagree about camera pose",
                    best[1],
                )
        return best

    def _replenish(self, left, right, pose, metrics, session):
        """Add a keyframe only after stereo observations agree with the existing map."""
        now = time.monotonic()
        if (
            now - session["keyframe_at"] < 1.0
            or metrics["pnp_inliers"] < 30
            or metrics["reprojection_rmse_px"] > 1.0
        ):
            return
        change = np.linalg.inv(session["keyframe_pose"]) @ pose
        angle = np.arccos(np.clip((np.trace(change[:3, :3]) - 1) / 2, -1, 1))
        if np.linalg.norm(change[:3, 3]) < 0.01 and angle < np.deg2rad(4):
            return
        session["keyframe_at"] = now
        # Only sparse measured stereo is needed here; the dense depth/cloud pipeline is untouched.
        frame = dict(
            left=left,
            right=right,
            calibration=session["task"]["calibration"],
            settings=session["stereo_settings"],
        )
        features, descriptors = reconstruction.image_features(left)
        stereo = reconstruction.sparse_stereo_geometry(frame, features, descriptors)
        valid = np.isfinite(stereo).all(axis=1)
        valid &= (stereo[:, 2] >= session["task"]["near"]) & (
            stereo[:, 2] <= session["task"]["far"]
        )
        if int(valid.sum()) < 15:
            return
        pixels = np.asarray([feature.pt for feature in features], np.float32)[valid]
        points = stereo[valid]
        descriptors = descriptors[valid]
        world = points @ pose[:3, :3].T + pose[:3, 3]
        agree = {}
        for keyframe in session["maps"]:
            for match in self._matches(descriptors, keyframe):
                measured, old = world[match.queryIdx], keyframe["xyz"][match.trainIdx]
                if np.linalg.norm(measured - old) <= 0.02:
                    agree.setdefault(tuple(np.rint(old / 0.005).astype(int)), old)
        if len(agree) < 15 or len(agree) / len(points) < 0.3:
            return
        anchors = np.asarray(list(agree.values()))
        if np.linalg.svd(anchors - anchors.mean(axis=0), compute_uv=False)[1] < 0.01:
            return
        gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        session["maps"].append(
            dict(
                pixels=pixels,
                xyz=world,
                descriptors=descriptors,
                gray=gray,
                pose=pose.copy(),
                id=None,
                kind="live",
            )
        )
        while len(session["maps"]) > 8:
            index = next(
                (i for i, item in enumerate(session["maps"]) if item["kind"] == "live"),
                0,
            )
            session["maps"].pop(index)
        session["keyframe_pose"] = pose.copy()
        session["added_keyframes"] += 1
        # Fresh anchors extend the flow tracks only in previously uncovered image locations.
        occupied = np.ones(gray.shape, np.uint8)
        for x, y in session["pixels"]:
            cv2.circle(occupied, (round(float(x)), round(float(y))), 6, 0, -1)
        chosen = [
            i
            for i, (x, y) in enumerate(pixels)
            if occupied[round(float(y)), round(float(x))]
        ][: max(0, 1800 - len(session["pixels"]))]
        if chosen:
            session["pixels"] = np.concatenate((session["pixels"], pixels[chosen]))
            session["xyz"] = np.concatenate((session["xyz"], world[chosen]))
            session["added_anchors"] += len(chosen)

    def _loop(self):
        """Consume fresh camera snapshots at bounded rate and publish truthful readiness."""
        while not self.stop_event.wait(0.07):
            session = self.session
            if session is None or session["paused"]:
                continue
            if time.monotonic() - session["heartbeat"] > 12:
                # A closed browser must not leave a CPU-heavy tracker running indefinitely.
                with self.lock:
                    session["paused"] = True
                    self.state = dict(
                        state="idle",
                        can_capture=False,
                        message="预览已停止，请重新开启跟踪。",
                    )
                continue
            try:
                seq, raw, stamps = self.camera.snapshot()
                if seq == session["last_seq"]:
                    continue
                session["last_seq"] = seq
                if not stamps or time.time() - max(stamps) > 1.5:
                    raise ValueError("Camera acquisition timestamp is stale")
                left, right, _ = calibration.rectify(
                    *raw, session["task"]["calibration"]
                )
                # Even when pose tracking fails, show current images to guide the return movement.
                with self.lock:
                    self.preview = left.copy()
                    self.preview_at = time.monotonic()
                    self.observation = dict(
                        raw=[a.copy() for a in raw],
                        left=left,
                        timestamps=stamps,
                        pose=None,
                        metrics={},
                        at=self.preview_at,
                        sequence=seq,
                    )
                gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
                now = time.monotonic()
                recovered = False
                try:
                    pixels, xyz, motion = self._flow(gray, session)
                    pose, metrics = reconstruction.pose_from_correspondences(
                        xyz,
                        pixels,
                        session["task"]["calibration"],
                        dict(tracked_points=len(pixels)),
                    )
                except (ValueError, cv2.error):
                    if now < session["recovery_at"]:
                        raise ValueError("Waiting for a reliable reference match")
                    session["recovery_at"] = now + 1.0
                    pose, metrics, pixels, xyz = self._recover(gray, session)
                    motion, recovered = float("inf"), True
                # Keep only geometrically validated observations for the next flow step.
                view = np.linalg.inv(pose)
                projected = cv2.projectPoints(
                    xyz,
                    cv2.Rodrigues(view[:3, :3])[0],
                    view[:3, 3],
                    calibration.rectified_camera_matrix(session["task"]["calibration"]),
                    None,
                )[0].reshape(-1, 2)
                valid = np.linalg.norm(projected - pixels, axis=1) <= 2.0
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                baseline_sharpness = float(
                    cv2.Laplacian(session["reference_gray"], cv2.CV_64F).var()
                )
                clear = sharpness >= max(12.0, baseline_sharpness * 0.4)
                if clear and motion <= 1.5 and not recovered:
                    if session["stable_since"] is None:
                        session["stable_since"] = now
                else:
                    session["stable_since"] = None
                stable = (
                    session["stable_since"] is not None
                    and now - session["stable_since"] >= 0.5
                )
                state = "ready" if stable else "moving" if clear else "blurred"
                message = {
                    "ready": "跟踪稳定，可以停稳并定格拍摄。",
                    "moving": "正在跟踪，请慢慢移动；选好角度后停稳片刻。",
                    "blurred": "画面不够清晰，请停稳并改善照明。",
                }[state]
                session.update(
                    gray=gray, pixels=pixels[valid], xyz=xyz[valid], failure_since=None
                )
                try:
                    self._replenish(left, right, pose, metrics, session)
                except (ValueError, cv2.error):
                    # Failed keyframe enrichment never invalidates an already validated pose.
                    pass
                metrics.update(
                    sharpness=sharpness,
                    tracked_points=len(session["pixels"]),
                    keyframes=len(session["maps"]),
                    added_keyframes=session["added_keyframes"],
                    added_anchors=session["added_anchors"],
                )
                with self.lock:
                    if session["paused"]:
                        continue
                    self.packet = dict(
                        raw=[a.copy() for a in raw],
                        left=left,
                        timestamps=stamps,
                        pose=pose,
                        metrics=metrics,
                        at=time.monotonic(),
                        sequence=seq,
                    )
                    if self.observation and self.observation["sequence"] == seq:
                        self.observation = dict(self.packet)
                    self.state = dict(
                        can_freeze=True,
                        state=state,
                        message=message,
                        can_capture=stable,
                        metrics=metrics,
                        sequence=seq,
                        reference_id=session["reference_id"],
                    )
            except (ValueError, cv2.error) as error:
                session["stable_since"] = None
                metrics = (
                    error.detail["metrics"]
                    if isinstance(error, reconstruction.RegistrationFailure)
                    else {}
                )
                if session["failure_since"] is None:
                    session["failure_since"] = time.monotonic()
                duration = time.monotonic() - session["failure_since"]
                with self.lock:
                    if session["paused"]:
                        continue
                    self.state = dict(
                        state="recovering" if duration < 3.0 else "searching",
                        can_capture=False,
                        can_freeze=self.observation is not None,
                        message="定位暂不稳定，请停稳；正在尝试其他参考视角。"
                        if duration < 3.0
                        else "仍在寻找可靠位置。可定格检查，或回到任一成功拍摄角度附近。",
                        metrics=dict(
                            metrics,
                            keyframes=len(session["maps"]),
                            added_keyframes=session["added_keyframes"],
                            added_anchors=session["added_anchors"],
                        ),
                    )

    def status(self, sid):
        """Return fresh quality and preview; never leave a stale green capture indicator."""
        with self.lock:
            if not self.session or self.session["task"]["id"] != sid:
                return dict(
                    state="idle", can_capture=False, message="请开启跟踪预览。"
                ), None
            state = dict(self.state)
            self.session["heartbeat"] = time.monotonic()
            packet = self.packet
            state["can_freeze"] = bool(
                self.observation
                and not self.session["paused"]
                and time.monotonic() - self.observation["at"] <= 1.5
            )
            if not self.session["paused"] and (
                time.monotonic() - self.preview_at > 1.5
                or (
                    state.get("can_capture")
                    and packet
                    and time.monotonic() - packet["at"] > 1.5
                )
            ):
                state.update(
                    state="stale",
                    can_capture=False,
                    can_freeze=False,
                    message="画面更新已中断，请检查摄像头或重新开启预览。",
                )
            state["scan_id"] = sid
            return state, self.preview.copy() if self.preview is not None else None

    def freeze(self, sid):
        """Pin a fresh observation for inspection; never invent a missing camera pose."""
        with self.lock:
            state, _ = self.status(sid)
            if (
                not state.get("can_freeze")
                or not self.observation
                or self.session["paused"]
            ):
                raise ValueError("暂无新鲜预览画面，请开启跟踪预览后再定格。")
            source = self.observation
            if (
                state.get("can_capture")
                and self.packet
                and time.monotonic() - self.packet["at"] <= 1.5
            ):
                # A green capture uses a verified pair, not a newer pair still being processed.
                source = self.packet
            if (
                not source["timestamps"]
                or time.time() - max(source["timestamps"]) > 1.5
            ):
                raise ValueError("画面已过期，请等待新的预览后再定格。")
            packet = dict(source)
            packet["reference_id"] = self.session["reference_id"]
            packet["reference_ids"] = self.session["reference_ids"]
            self.session["paused"] = True
            self.state = dict(
                state="frozen",
                can_capture=False,
                can_freeze=False,
                message="画面已定格，请框选完整物体并保存。",
                metrics=packet["metrics"],
            )
            return packet
