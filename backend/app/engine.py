"""Coordinate capture and processing with a bounded frame cache and persistent configuration."""

import base64
import json
import threading
import time
from collections import OrderedDict
import cv2
import numpy as np
from .camera import CameraManager
from .stereo import MatchSettings, process, restore_settings
from .storage import uid, path, write_json, save_image
from .calibration import validate


def jpeg(a):
    """Encode an image as a compact JPEG data URL for browser previews.
    """
    return (
        "data:image/jpeg;base64,"
        + base64.b64encode(
            cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
        ).decode()
    )


class Engine:
    def __init__(self):
        """Restore project configuration and start the background processing worker.
        """
        self.camera = CameraManager()
        self.settings = MatchSettings()
        self.calibration = None
        self.lock = threading.RLock()
        # Serializing computation prevents live processing and pinned-frame requests from interleaving.
        self.processing = threading.Lock()
        self.frames = OrderedDict()
        self.pairs = {}
        self.current_pair = None
        self.last_camera_seq = -1
        self.latest_id = None
        self.error = None
        self.live = False
        self.closed = threading.Event()
        self.processing_fps = 0.0
        self.last_done = None
        config = path("config.json")
        if config.is_file():
            try:
                saved = json.loads(config.read_text(encoding="utf-8"))
                saved_settings = saved.get("settings", {})
                # Migrate retired settings to the current matcher defaults while preserving depth limits.
                if saved_settings.get("pipeline") == "validated":
                    saved_settings = {
                        key: saved_settings[key]
                        for key in ("min_depth", "max_depth")
                        if key in saved_settings
                    }
                self.settings = restore_settings(saved_settings)
                if saved.get("calibration"):
                    self.calibration = validate(saved["calibration"])
            except (ValueError, TypeError, KeyError) as e:
                self.error = "Saved configuration could not be loaded: " + str(e)
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def save_config(self):
        """Persist matching settings and calibration under the engine lock.
        """
        with self.lock:
            write_json(
                path("config.json"),
                dict(settings=self.settings.model_dump(), calibration=self.calibration),
            )

    def _loop(self):
        """Process new live camera frames and retain acquisition errors for the UI.
        """
        while not self.closed.wait(0.015):
            if not self.live or self.camera.paused:
                continue
            try:
                seq, images, stamps = self.camera.snapshot()
                if seq == self.last_camera_seq:
                    continue
                self.last_camera_seq = seq
                self.run(*images, source="camera", timestamps=stamps)
            except Exception as e:
                self.error = str(e)
                self.closed.wait(0.15)

    def run(self, l, r, source="offline", timestamps=None, settings_override=None):
        """Serialize processing and retain only a bounded set of complete frames.
        """
        with self.processing:
            if source == "camera" and not self.live and settings_override is None:
                return None
            with self.lock:
                c = self.calibration
                # A pinned scan frame can use a geometry-derived search range without changing live preferences.
                p = settings_override or self.settings
            f = process(l, r, c, p)
            f.update(
                id=uid(),
                source=source,
                timestamps=timestamps or [],
                created_at=time.time(),
                settings=p.model_dump(),
                calibration=c,
            )
            now = time.perf_counter()
            with self.lock:
                self.processing_fps = (
                    1 / (now - self.last_done) if self.last_done else 0.0
                )
                self.last_done = now
                self.frames[f["id"]] = f
                self.latest_id = f["id"]
                self.error = None
                # Bound RAM use: full XYZ and intermediate disparity arrays are much larger than previews.
                while len(self.frames) > 4:
                    self.frames.popitem(last=False)
            return f

    def get(self, fid):
        """Retrieve a processed frame from the bounded in-memory cache.
        """
        with self.lock:
            if fid not in self.frames:
                raise ValueError("Frame expired; freeze the current frame again")
            return self.frames[fid]

    def packet(self, f):
        """Serialize frame previews, timing, and depth quality for the browser.
        """
        return dict(
            id=f["id"],
            source=f["source"],
            width=f["left"].shape[1],
            height=f["left"].shape[0],
            metric=f["depth"] is not None,
            processing_ms=f["processing_ms"],
            processing_fps=self.processing_fps if f["source"] == "camera" else None,
            capture_fps=self.camera.fps if f["source"] == "camera" else None,
            timestamps=f["timestamps"],
            skew_ms=abs(f["timestamps"][0] - f["timestamps"][1]) * 1000
            if len(f["timestamps"]) == 2
            else None,
            valid_ratio=float(f["mask"].mean()),
            depth_range=f["depth_range"],
            quality=f.get("quality", {}),
            images={
                k: jpeg(f[k]) for k in ["left", "right", "disparity_view", "depth_view"]
            },
        )

    def add_pair(self, l, r, name):
        """Store an uploaded stereo pair and register its metadata.
        """
        if l.shape != r.shape:
            raise ValueError("Left and right resolution mismatch")
        pid = uid()
        folder = path("pairs/" + pid)
        folder.mkdir(parents=True)
        save_image(folder / "left.png", l)
        save_image(folder / "right.png", r)
        meta = dict(id=pid, name=name, width=l.shape[1], height=l.shape[0])
        write_json(folder / "meta.json", meta)
        self.pairs[pid] = meta
        return meta

    def load_pair(self, pid):
        """Load the original images of a saved stereo pair.
        """
        folder = path("pairs/" + pid)
        if not all((folder / k).is_file() for k in ["left.png", "right.png"]):
            raise ValueError("Image pair is missing or incomplete; import it again")
        l = cv2.imdecode(np.fromfile(str(folder / "left.png"), np.uint8), 1)
        r = cv2.imdecode(np.fromfile(str(folder / "right.png"), np.uint8), 1)
        if l is None or r is None:
            raise ValueError("Pair not found")
        return l, r

    def save_frame(self, f):
        """Persist source images, metric arrays, and the exact calibration snapshot.
        """
        folder = path("frames/" + f["id"])
        folder.mkdir(parents=True, exist_ok=True)
        for k in [
            "raw_left",
            "raw_right",
            "left",
            "right",
            "disparity_view",
            "depth_view",
        ]:
            save_image(folder / (k + ".png"), f[k])
        arrays = {
            k: f[k]
            for k in [
                "disparity",
                "depth",
                "xyz",
                "mask",
                "measurement_mask",
                "estimated_mask",
                "raw_disparity",
                "wls_disparity",
                "wls_confidence",
                "wls_used",
                "wls_verified",
                "wls_corrected",
                "matching_mask",
                "lr_error",
            ]
            if f.get(k) is not None
        }
        # Store numeric arrays directly; preview colors must never be decoded back into measurements.
        np.savez_compressed(folder / "metric.npz", **arrays)
        write_json(
            folder / "meta.json",
            {
                k: f[k]
                for k in [
                    "id",
                    "source",
                    "timestamps",
                    "created_at",
                    "processing_ms",
                    "quality",
                    "settings",
                    "calibration",
                    "depth_range",
                    "tracking",
                ]
                if k in f
            },
        )
        return dict(folder="frames/" + f["id"])

    def close(self):
        """Stop processing and capture workers during application shutdown.
        """
        self.live = False
        self.closed.set()
        try:
            self.camera.stop()
        finally:
            self.worker.join(timeout=3)
