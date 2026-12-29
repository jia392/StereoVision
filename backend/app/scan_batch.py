"""Collect original stereo images and run one CPU COLMAP/TSDF reconstruction worker."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import cv2
import numpy as np
import psutil

from . import calibration
from .storage import ROOT, path, read_image, uid, write_json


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


class BatchReconstructor:
    """Own job lifecycle and persistence, not camera capture or reconstruction algorithms."""

    def __init__(self):
        self.lock = threading.Lock()
        self.edits = threading.RLock()
        self.cancel_event = threading.Event()
        self.active = None
        self.latest = None
        self.process = None

    def cancel(self):
        """Stop the isolated worker without touching source photos or earlier result files."""
        self.cancel_event.set()
        self.stop_process()

    def stop_process(self):
        """Include the real Python child created by the Windows virtualenv launcher."""
        if self.process is None or self.process.poll() is not None:
            return
        try:
            root = psutil.Process(self.process.pid)
            processes = list(reversed(root.children(recursive=True))) + [root]
            for process in processes:
                try:
                    process.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(processes, timeout=5)
            for process in alive:
                process.kill()
        except psutil.NoSuchProcess:
            pass

    def busy(self, sid):
        """Report whether this task is currently being reconstructed."""
        return self.active == sid

    @contextmanager
    def editing(self, sid):
        """Serialize candidate edits with job startup."""
        with self.edits:
            if self.busy(sid):
                raise ValueError("正在统一处理，请稍后再修改候选图片。")
            yield

    def read(self, sid):
        """Restore saved task metadata and detect an interrupted previous worker."""
        with self.edits:
            if self.latest and self.latest["id"] == sid and self.busy(sid):
                task = copy.deepcopy(self.latest)
            else:
                task = collection(json.loads(path(f"scans/{sid}/scan.json").read_text(encoding="utf-8")))
            if task.get("batch", {}).get("state") == "running" and not self.busy(sid):
                task["batch"].update(state="interrupted", message="上次处理已中断，可重新统一处理。")
            return task

    def write(self, task):
        """Atomically save metadata, retrying Windows transient file sharing conflicts."""
        with self.edits:
            self.latest = copy.deepcopy(task)
            for attempt in range(8):
                try:
                    write_json(path(f"scans/{task['id']}/scan.json"), task)
                    return
                except OSError as error:
                    if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                        raise
                    time.sleep(min(0.025 * 2**attempt, 0.5))

    def run(self, sid):
        """Reconstruct every original pair and publish only a completed, independently saved run."""
        with self.edits:
            if not self.lock.acquire(blocking=False):
                raise ValueError("另一个扫描任务正在处理，请完成后再试。")
            self.active = sid
            self.cancel_event.clear()
        task = None
        try:
            task = self.read(sid)
            if len(task["candidates"]) < 2:
                raise ValueError("至少需要两组原始双目图像。")
            run_id = uid()
            folder = path(f"scans/{sid}/runs/{run_id}")
            folder.mkdir(parents=True)
            write_json(folder / "input_task.json", task)
            inputs = []
            for item in task["candidates"]:
                source = candidate_folder(sid, item)
                metadata_file = source / "meta.json"
                if metadata_file.exists():
                    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                    if metadata.get("calibration", task["calibration"]) != task["calibration"]:
                        raise ValueError("采集图像与任务标定不一致，不能混合重建。")
                inputs.append(dict(id=item["id"], region=item.get("region", [0, 0, 1, 1]),
                                   left=str(source / "raw_left.png"), right=str(source / "raw_right.png")))
                item.update(status="processing", reason="等待 COLMAP 重新定位。")
                item.pop("view_id", None)
                item.pop("quality", None)
            write_json(folder / "input.json", dict(calibration=task["calibration"], near=task["near"],
                                                   far=task["far"], candidates=inputs))
            task.update(fused=False, views=[], algorithm="colmap_rig_tsdf")
            task.pop("result", None)
            task["batch"] = dict(state="running", run_id=run_id, done=0, total=len(inputs),
                                 message="正在准备 COLMAP CPU 重建。")
            self.write(task)
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
            environment["OMP_NUM_THREADS"] = "4"
            environment["OPENBLAS_NUM_THREADS"] = "4"
            peak_rss = 0
            with (folder / "worker.log").open("w", encoding="utf-8") as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "backend.app.scan_pipeline"], cwd=folder,
                    env=environment, stdout=log, stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                previous = None
                while self.process.poll() is None:
                    if self.cancel_event.is_set():
                        self.stop_process()
                        raise ValueError("处理已停止，原始图像及历史结果已保留。")
                    try:
                        root = psutil.Process(self.process.pid)
                        rss = sum(process.memory_info().rss for process in [root, *root.children(recursive=True)])
                        peak_rss = max(peak_rss, rss)
                    except psutil.Error:
                        pass
                    progress_file = folder / "progress.json"
                    if progress_file.exists():
                        try:
                            state = json.loads(progress_file.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            state = None
                        if state is not None and state != previous:
                            task["batch"].update(state)
                            self.write(task)
                            previous = state
                    time.sleep(0.3)
            if self.process.returncode != 0:
                error_file = folder / "error.json"
                message = json.loads(error_file.read_text(encoding="utf-8")).get("message") if error_file.exists() else "原生重建进程退出，请查看 worker.log。"
                raise ValueError(message)
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            result["peak_rss_mb"] = round(peak_rss / 1024**2, 1) if peak_rss else None
            write_json(folder / "result.json", result)
            reports = {item["id"]: item for item in result["candidates"]}
            poses = json.loads((folder / "poses.json").read_text(encoding="utf-8"))["cameras"]
            relative = folder.relative_to(ROOT).as_posix()
            for item in task["candidates"]:
                report = reports[item["id"]]
                item.update(status=report["status"], reason=report["reason"], quality=dict(
                    sfm_observations=report.get("observations", 0),
                    reprojection_median_px=report.get("reprojection_median_px"),
                    input_points=report.get("input_points", 0), confirmed_points=report.get("confirmed_points", 0),
                ))
                if report["status"] == "accepted":
                    item["view_id"] = item["id"]
                    camera_from_world = np.array(poses[f"left/{report['index']:04d}.png"]["pose"])
                    task["views"].append(dict(
                        id=item["id"], candidate_id=item["id"], region=item["region"],
                        file=relative + "/" + report["view_file"], count=report["view_points"],
                        pose=np.linalg.inv(camera_from_world).tolist(), registration=dict(method="COLMAP rig SfM + global BA"),
                    ))
            accepted = sum(item["status"] == "accepted" for item in task["candidates"])
            task["result"] = dict(
                point_cloud=relative + "/cloud.ply", mesh=relative + "/mesh.ply", report=relative + "/result.json",
                point_count=result["point_count"], mesh_vertices=result["mesh_vertices"],
                mesh_triangles=result["mesh_triangles"], algorithm=result["algorithm"],
                registered_pairs=sum(item["registered"] for item in result["candidates"]),
                reprojection_error_px=result["sfm"]["reprojection_after_ba_px"],
                baseline_m=result["sfm"]["baseline_m"], elapsed_s=result["elapsed_s"], peak_rss_mb=result["peak_rss_mb"],
            )
            task["fused"] = True
            task["batch"].update(state="complete", done=len(inputs), total=len(inputs), accepted=accepted,
                                 rejected=len(inputs) - accepted, point_count=result["point_count"],
                                 message=f"重建完成：定位 {task['result']['registered_pairs']}/{len(inputs)} 组，融合 {accepted} 组；点云与网格已独立保存。")
            warnings = result["sfm"].get("metric_warning_edges", 0)
            if warnings:
                task["batch"]["message"] += f"另有 {warnings} 条冗余连接未通过验收，已记录警告。"
            self.write(task)
            return task
        except Exception as error:
            if task is not None:
                task.setdefault("batch", {}).update(
                    state="interrupted" if self.cancel_event.is_set() else "failed",
                    message=str(error) or "重建失败，请查看该次运行日志。",
                )
                self.write(task)
            raise
        finally:
            if self.process is not None and self.process.poll() is None:
                self.stop_process()
                self.process.wait(timeout=5)
            self.process = None
            self.active = None
            self.lock.release()
