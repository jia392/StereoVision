"""Manage the shared stereo devices and keep only the most recent synchronized software grab."""

import threading
import time
import os
import cv2


class CameraManager:
    def __init__(self):
        """Initialize capture state, synchronization, and the latest-frame buffer.
        """
        self.lock = threading.RLock()
        # A single replaceable buffer prevents stale frames from building up during slow processing.
        self.latest = None
        self.thread = None
        self.stop_event = threading.Event()
        self.paused = False
        self.error = None
        self.fps = 0.0
        self.seq = 0
        self.input_mode = "sbs"
        self.swap = False
        self.frame_size = None

    def start(self, left, right, width, height, fps, input_mode="dual", swap=False):
        """Open both devices once and launch the shared acquisition thread.
        """
        self.stop()
        if input_mode not in ("sbs", "dual"):
            raise ValueError("Unknown camera input mode")
        if input_mode == "dual" and left == right:
            raise ValueError("Choose two different camera devices")
        if not (32 <= width <= 3840 and 32 <= height <= 2160 and 1 <= fps <= 120):
            raise ValueError("Invalid camera settings")
        self.input_mode = input_mode
        self.swap = swap
        self.frame_size = None
        caps = []
        try:
            for idx in [left] if input_mode == "sbs" else [left, right]:
                if input_mode == "sbs":
                    cap = open_readable_camera(idx, width, height, fps)
                    caps.append(cap)
                    continue
                cap = cv2.VideoCapture(
                    idx, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
                )
                caps.append(cap)
                if not cap.isOpened():
                    raise ValueError(f"Camera {idx} unavailable or occupied")
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            for cap in caps:
                cap.release()
            raise
        self.stop_event.clear()
        self.paused = False
        self.error = None
        self.latest = None
        self.thread = threading.Thread(target=self._run, args=(caps, fps), daemon=True)
        self.thread.start()

    def _run(self, caps, fps):
        """Grab both cameras before retrieval to reduce software acquisition skew.
        """
        prev = time.perf_counter()
        try:
            while not self.stop_event.is_set():
                if self.paused:
                    self.stop_event.wait(0.05)
                    continue
                tick = time.perf_counter()
                stamps = []
                frames = []
                if self.input_mode == "sbs":
                    # A combined stream does not need a two-device grab barrier.
                    ok, image = caps[0].read()
                    if not ok or image is None or not image.size:
                        raise RuntimeError(
                            "无法读取双目画面，请关闭其他相机应用并检查 USB 连接及支持的分辨率"
                        )
                    frames.append(image)
                    stamps.append(time.time_ns() / 1e9)
                else:
                    for cap in caps:
                        if not cap.grab():
                            raise RuntimeError("Camera disconnected or grab failed")
                        stamps.append(time.time_ns() / 1e9)
                    for cap in caps:
                        ok, image = cap.retrieve()
                        if not ok or image is None:
                            raise RuntimeError("Camera retrieve failed")
                        frames.append(image)
                if self.input_mode == "sbs":
                    self.frame_size = [frames[0].shape[1], frames[0].shape[0]]
                    frames = split_stereo_frame(frames[0], self.swap)
                    # Both halves share one host capture timestamp, not a measured exposure timestamp.
                    stamps = [stamps[0], stamps[0]]
                else:
                    if frames[0].shape != frames[1].shape:
                        raise ValueError(
                            f"Camera sizes differ: left {frames[0].shape}, right {frames[1].shape}"
                        )
                    if self.swap:
                        frames.reverse()
                        stamps.reverse()
                now = time.perf_counter()
                # Publish sequence, images, and timestamps together as one complete observation.
                with self.lock:
                    self.seq += 1
                    self.fps = 1 / (now - prev)
                    self.latest = (self.seq, frames, stamps)
                prev = now
                self.stop_event.wait(max(0, 1 / fps - (time.perf_counter() - tick)))
        except Exception as e:
            self.error = str(e)
        finally:
            for cap in caps:
                cap.release()

    def snapshot(self):
        """Copy the latest pair so consumers cannot mutate acquisition buffers.
        """
        with self.lock:
            if self.latest is None:
                raise ValueError(self.error or "No camera frame available")
            seq, frames, stamps = self.latest
            return seq, [a.copy() for a in frames], list(stamps)

    def stop(self):
        """Signal the capture worker to stop and release camera resources.
        """
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                raise ValueError(
                    "Camera driver is blocked; restart backend before reopening devices"
                )
        self.thread = None
        self.latest = None
        self.fps = 0

    def status(self):
        """Report capture availability, timing, and connection errors.
        """
        return dict(
            running=bool(self.thread and self.thread.is_alive()),
            paused=self.paused,
            error=self.error,
            capture_fps=self.fps,
            input_mode=self.input_mode,
            frame_size=self.frame_size,
        )


def split_stereo_frame(frame, swap=False):
    """Split one side-by-side frame without resizing or altering calibration geometry.
    """
    if frame is None or frame.ndim != 3 or frame.shape[1] % 2 or frame.shape[1] < 64:
        raise ValueError(
            "Side-by-side input requires an even frame width of at least 64 pixels"
        )
    middle = frame.shape[1] // 2
    pair = [frame[:, :middle].copy(), frame[:, middle:].copy()]
    return pair[::-1] if swap else pair


def open_readable_camera(index, width, height, fps):
    """Verify decoded frames, trying Windows backends and negotiated formats in order.
    """
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY]
    attempts = []
    for backend in backends:
        for profile in ("requested", "mjpg", "native"):
            cap = cv2.VideoCapture(index, backend)
            accepted = False
            try:
                if cap.isOpened():
                    if profile != "native":
                        if profile == "mjpg":
                            cap.set(
                                cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")
                            )
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                        cap.set(cv2.CAP_PROP_FPS, fps)
                    # Allow a short warm-up, but never accept isOpened alone as success.
                    for _ in range(8):
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.size:
                            split_stereo_frame(frame)
                            accepted = True
                            return cap
                        time.sleep(0.04)
                attempts.append(
                    f"backend={backend}, format={profile}: no decoded frame"
                )
            finally:
                if not accepted:
                    cap.release()
    raise ValueError(
        f"设备 {index} 打开或解码失败。请关闭 Windows 相机及其他占用程序，检查 USB 连接；"
        "程序已尝试请求格式、MJPG 和设备默认格式，以及可用的 Windows 读取后端。"
        + " Details: "
        + "; ".join(attempts)
    )
