"""Expose the shared acquisition and geometry services through REST and WebSocket endpoints."""

from contextlib import asynccontextmanager
import asyncio
import json
import hashlib
import shutil
import time
import cv2
import numpy as np
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    WebSocket,
    Body,
)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
from .engine import Engine, jpeg
from .storage import ROOT, path, uid, write_json, save_image, read_image
from . import calibration, cloud, cloud_display, reconstruction, scan_mesh
from .stereo import MatchSettings
from .measurement import measure
from .tracking import ScanTracker
from .scan_batch import BatchReconstructor, collection, candidate_images, preview_image

engine = Engine()
scan_tracker = ScanTracker(engine.camera)
batch_scans = BatchReconstructor()


@asynccontextmanager
async def lifespan(app):
    """Release acquisition and processing resources when the API shuts down.

    FastAPI enters this context at startup and resumes it at shutdown.
    The shared engine owns and closes its camera and processing threads.
    """
    yield
    batch_scans.cancel()
    try:
        scan_tracker.stop()
    finally:
        engine.close()


app = FastAPI(title="Binocular Stereo Workbench", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(reconstruction.RegistrationFailure)
async def scan_registration_error(request, exc):
    """Return structured registration failures for the scan diagnostics panel.

    Preserve code, stage, and numeric metrics in the HTTP 400 detail object.
    The frontend uses these fields to explain the failed capture step.
    """
    return JSONResponse(status_code=400, content={"detail": exc.detail})


@app.exception_handler(ValueError)
async def invalid(request, exc):
    """Return an actionable client error for invalid inputs or processing state.

    Expose input and state validation errors as HTTP 400 responses.
    The browser translates known messages into its Chinese interface.
    """
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(cv2.error)
async def cv_error(request, exc):
    """Convert OpenCV failures into a readable API error response.

    Include the OpenCV failure context without changing processing state.
    Clients receive the same detail envelope as other recoverable errors.
    """
    return JSONResponse(
        status_code=400, content={"detail": "OpenCV processing failed: " + str(exc)}
    )


@app.exception_handler(RuntimeError)
async def geometry_error(request, exc):
    """Convert geometry processing failures into an API error response.

    Report runtime geometry failures through the common detail envelope.
    This keeps unsuccessful requests distinct from valid reconstruction results.
    """
    return JSONResponse(
        status_code=400, content={"detail": "Processing failed: " + str(exc)}
    )


@app.get("/api/status")
def status():
    """Report camera state, active calibration, and matching settings.

    Read the shared engine and camera without acquiring new images.
    The response is used by both UI refreshes and fresh-frame polling.
    """
    return dict(
        camera=engine.camera.status(),
        live=engine.live,
        error=engine.error,
        frame_id=engine.latest_id,
        calibrated=engine.calibration is not None,
        settings=engine.settings.model_dump(),
    )


@app.post("/api/camera/start")
def start_camera(body: dict = Body(...)):
    """Connect the selected camera and enable live stereo processing.

    Read device and capture format values from the request body.
    Reset the processed sequence marker after opening the capture worker.
    """
    engine.live = False
    engine.camera.start(
        int(body.get("left", 1)),
        int(body.get("right", 1)),
        int(body.get("width", 1280)),
        int(body.get("height", 480)),
        float(body.get("fps", 15)),
        input_mode=body.get("input_mode", "sbs"),
        swap=bool(body.get("swap", False)),
    )
    engine.last_camera_seq = -1
    engine.live = True
    return status()


@app.post("/api/camera/{action}")
def camera_action(action: Literal["pause", "resume", "stop", "freeze", "live"]):
    """Pause, resume, freeze, or stop capture and live processing.

    Capture pause and processing freeze are separate controls. Freezing
    waits for in-flight processing before the browser requests the latest frame.
    """
    if action == "stop":
        engine.live = False
        engine.camera.stop()
    elif action == "pause":
        engine.camera.paused = True
    elif action == "resume":
        engine.camera.paused = False
    elif action == "freeze":
        engine.live = False
        # Drain an in-flight computation before acknowledging a frozen frame.
        with engine.processing:
            pass
    elif action == "live":
        engine.live = True
    return status()


@app.get("/api/camera/probe")
def probe():
    """List available camera indices while capture is stopped.

    Open candidate device indices briefly and release each immediately.
    Probing is rejected while the shared capture worker owns the camera.
    """
    if engine.camera.status()["running"]:
        raise ValueError("Stop capture before probing devices")
    import os

    found = []
    for i in range(6):
        c = cv2.VideoCapture(i, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if c.isOpened():
            found.append({"id": i, "name": f"Camera {i}"})
        c.release()
    return found


@app.put("/api/settings")
def settings(p: MatchSettings):
    """Validate and persist the requested stereo matching settings.

    Pydantic has validated the body before this handler runs.
    Save the configuration; processing uses it on subsequent frame computations.
    """
    engine.settings = p
    engine.save_config()
    return p.model_dump()


@app.post("/api/pairs")
async def upload_pairs(
    left: list[UploadFile] = File(...), right: list[UploadFile] = File(...)
):
    """Import paired left and right images into project storage.

    Require equally sized upload lists and decode each paired image.
    Return identifiers for stored pairs rather than computing depth here.
    """
    if len(left) != len(right) or not left or len(left) > 100:
        raise ValueError("Upload equal lists of 1–100 image pairs")
    result = []
    for l, r in zip(left, right):
        a = await l.read(40_000_001)
        b = await r.read(40_000_001)
        if len(a) > 40_000_000 or len(b) > 40_000_000:
            raise ValueError("Image file exceeds 40 MB")
        result.append(
            engine.add_pair(
                read_image(a), read_image(b), l.filename + " / " + r.filename
            )
        )
    return result


@app.get("/api/pairs")
def pairs():
    """List saved stereo pairs available for offline processing.

    Read persisted pair metadata so imported pairs survive server restarts.
    The response populates the offline source selector.
    """
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in ROOT.glob("pairs/*/meta.json")
    ]


@app.post("/api/pairs/{pid}/process")
def process_pair(pid: str):
    """Compute depth for the selected stored stereo pair.

    Load the requested original pair and run the shared stereo pipeline.
    Return a preview packet referencing the resulting cached metric frame.
    """
    engine.live = False
    f = engine.run(*engine.load_pair(pid))
    engine.current_pair = pid
    return engine.packet(f)


@app.post("/api/pairs/batch/process")
def batch_process(body: dict = Body(...)):
    """Process and save each requested offline stereo pair.

    Use the same processing engine for each selected pair and save results.
    Keep per-pair failures in the response rather than hiding failed inputs.
    """
    engine.live = False
    results = []
    for pid in body.get("ids", []):
        try:
            f = engine.run(*engine.load_pair(pid))
            saved = engine.save_frame(f)
            results.append(dict(pair_id=pid, ok=True, **saved))
        except (ValueError, cv2.error) as e:
            results.append(dict(pair_id=pid, ok=False, error=str(e)))
    return results


@app.get("/api/frames/latest")
def latest():
    """Return the newest processed frame when one is available.

    Return a packet for the current cached frame, or None when no frame exists.
    This endpoint does not trigger capture or recompute depth.
    """
    if not engine.latest_id:
        raise ValueError("No processed frame")
    return engine.packet(engine.get(engine.latest_id))


@app.post("/api/frames/{fid}/save")
def save_frame(fid: str):
    """Persist source images, metric arrays, and the exact calibration snapshot.

    Resolve fid in the bounded frame cache before writing its source and arrays.
    An expired frame must be captured or processed again before saving.
    """
    return engine.save_frame(engine.get(fid))


@app.get("/api/frames/{fid}/rectification")
def compare(fid: str):
    """Return before-and-after rectification previews for a processed frame.

    Use one frame for both original and rectified previews.
    Horizontal guide lines make vertical alignment easier to inspect visually.
    """
    f = engine.get(fid)
    out = {}
    for name, keys in [
        ("before", ["raw_left", "raw_right"]),
        ("after", ["left", "right"]),
    ]:
        a = np.hstack([f[k] for k in keys]).copy()
        for y in range(0, a.shape[0], 32):
            cv2.line(a, (0, y), (a.shape[1], y), (50, 210, 50), 1)
        out[name] = jpeg(a)
    return out


@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    """Observe disconnect events even when no new camera frames are available.

    Run disconnect detection and frame publishing as sibling async tasks.
    Whichever finishes first causes both tasks to be cancelled and awaited.
    """
    await ws.accept()

    async def receive_disconnect():
        """Wait for the browser to close the streaming connection.

        Observe incoming socket events so browser closure ends streaming.
        No camera or matching work is performed by this task.
        """
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return

    async def publish():
        """Send only newly processed frames while the connection remains open.

        Watch frame identifiers and send a packet only after the frame changes.
        Preview serialization is kept separate from background stereo computation.
        """
        last = None
        while not engine.closed.is_set():
            fid = engine.latest_id
            if fid and fid != last:
                try:
                    packet = await asyncio.to_thread(engine.packet, engine.get(fid))
                except ValueError:
                    await asyncio.sleep(0.1)
                    continue
                await asyncio.wait_for(
                    ws.send_json({"type": "frame", "frame": packet}), timeout=3
                )
                last = fid
            await asyncio.wait_for(
                ws.send_json({"type": "status", "status": status()}), timeout=3
            )
            await asyncio.sleep(0.1)

    tasks = [asyncio.create_task(receive_disconnect()), asyncio.create_task(publish())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Await both tasks so cancellation and socket errors never leak callbacks.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@app.get("/api/calibration")
def get_calibration():
    """Return the active calibration and its saved summary.

    Return the active parameter dictionary, or None before calibration.
    The browser uses it to display calibration state and quality values.
    """
    return engine.calibration


@app.post("/api/calibration/import")
def import_calibration(c: dict = Body(...)):
    """Validate imported camera parameters and save them as active calibration.

    Validate dimensions and geometry before replacing the active parameters.
    Persist both configuration and a separate calibration snapshot.
    """
    calibration.validate(c)
    engine.calibration = c
    engine.save_config()
    write_json(path("calibrations/" + uid() + ".json"), c)
    return c


@app.delete("/api/calibration")
def clear_calibration():
    """Remove the active calibration and persist the updated configuration.

    Clear only the active calibration reference in configuration.
    Previously saved frames retain their own calibration metadata.
    """
    engine.calibration = None
    engine.save_config()
    return {"ok": True}


def calibration_images(pid=None):
    """Select offline or captured images for chessboard detection.

    A pair identifier selects uploaded images; otherwise use a camera snapshot.
    Chessboard calibration operates on original views before rectification.
    """
    if pid:
        return engine.load_pair(pid)
    return engine.camera.snapshot()[1]


@app.post("/api/calibration/detect")
def detect(body: dict = Body(...)):
    """Check whether the configured chessboard is visible in both images.

    Read internal corner counts from the body and inspect both views.
    Return detection flags and overlays without adding a calibration sample.
    """
    l, r = calibration_images(body.get("pair_id"))
    cols = int(body.get("cols", 9))
    rows = int(body.get("rows", 6))
    a, al = calibration.corners(l, cols, rows)
    b, ar = calibration.corners(r, cols, rows)
    return dict(
        left_found=a is not None,
        right_found=b is not None,
        left=jpeg(al),
        right=jpeg(ar),
    )


@app.post("/api/calibration/samples")
def sample(body: dict = Body(...)):
    """Save a stereo chessboard observation for calibration.

    Hash the original pair to reject exact duplicates, then require a complete
    board in both images before saving the sample and sharpness metadata.
    """
    l, r = calibration_images(body.get("pair_id"))
    cols = int(body.get("cols", 9))
    rows = int(body.get("rows", 6))
    # Exact duplicate samples add no new board pose and should not inflate calibration coverage.
    digest = hashlib.sha256(l.tobytes() + r.tobytes()).hexdigest()
    if any(
        json.loads(p.read_text(encoding="utf-8")).get("image_hash") == digest
        for p in ROOT.glob("calibration_samples/*/meta.json")
    ):
        raise ValueError(
            "This calibration image pair was already collected; move the board and acquire a new pair"
        )
    a, _ = calibration.corners(l, cols, rows)
    b, _ = calibration.corners(r, cols, rows)
    if a is None or b is None:
        raise ValueError("Both cameras must detect the entire chessboard")
    sid = uid()
    folder = path("calibration_samples/" + sid)
    save_image(folder / "left.png", l)
    save_image(folder / "right.png", r)
    meta = dict(
        id=sid,
        cols=cols,
        rows=rows,
        image_hash=digest,
        sharpness=[float(cv2.Laplacian(x, cv2.CV_64F).var()) for x in [l, r]],
    )
    write_json(folder / "meta.json", meta)
    return meta


@app.get("/api/calibration/samples")
def samples():
    """List saved calibration observations and their previews.

    Read the metadata of collected chessboard pairs from project storage.
    No new observations are captured by this listing request.
    """
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in ROOT.glob("calibration_samples/*/meta.json")
    ]


@app.delete("/api/calibration/samples/{sid}")
def delete_sample(sid: str):
    """Remove the requested saved calibration observation.

    Resolve the sample directory within data before removing its contents.
    Return success only after the selected directory has been removed.
    """
    p = path("calibration_samples/" + sid)
    if not p.is_dir():
        raise ValueError("Sample not found")
    shutil.rmtree(p)
    return {"ok": True}


@app.post("/api/calibration/solve")
def solve(body: dict = Body(...)):
    """Calibrate each camera, then estimate stereo pose with intrinsics fixed.

    Reload collected source pairs using the requested board geometry.
    Record contributing sample IDs and activate the resulting calibration.
    """
    imgs = []
    sample_ids = []
    for p in sorted(ROOT.glob("calibration_samples/*/meta.json")):
        imgs.append(
            tuple(
                read_image((p.parent / k).read_bytes())
                for k in ["left.png", "right.png"]
            )
        )
        sample_ids.append(p.parent.name)
    c = calibration.solve(
        imgs, int(body["cols"]), int(body["rows"]), float(body["square_m"])
    )
    c["sample_ids"] = sample_ids
    return import_calibration(c)


# Browser coordinates are image pixels; metric distances are calculated only on the server.
class Measurement(BaseModel):
    points: list[tuple[int, int]] = Field(default_factory=list, max_length=2)
    region: tuple[int, int, int, int] | None = None
    warning_m: float | None = Field(None, gt=0)


@app.post("/api/frames/{fid}/measure")
def measurement(fid: str, b: Measurement):
    """Measure points or a region in the requested calibrated frame.

    b contains pixel points, an optional rectangle, and a distance warning.
    Return frame_id with measurements so the result remains tied to one frame.
    """
    return {
        "frame_id": fid,
        **measure(engine.get(fid), b.points, b.region, b.warning_m),
    }


@app.post("/api/frames/{fid}/cloud")
def make_cloud(fid: str, include_preview: bool = True):
    """Generate and store a colored point cloud from a processed depth frame.

    Save original and current PLY copies plus source camera metadata.
    Return a bounded preview while preserving the complete cloud for export.
    """
    f = engine.get(fid)
    p = cloud.from_frame(f)
    engine.save_frame(f)
    cid = uid()
    folder = path("clouds/" + cid)
    folder.mkdir(parents=True)
    cloud.o3d().io.write_point_cloud(str(folder / "original.ply"), p)
    cloud.o3d().io.write_point_cloud(str(folder / "current.ply"), p)
    meta = dict(
        id=cid,
        frame_id=fid,
        original_count=len(p.points),
        **cloud.source_context(f["calibration"], f.get("quality", {})),
    )
    write_json(folder / "meta.json", meta)
    return dict(**meta, **(cloud_display.preview(p) if include_preview else cloud_display.metadata(p)))


def load_cloud(cid, original=False):
    """Load the current or original stored point cloud.

    original selects the unfiltered copy; otherwise read current.ply.
    Both paths stay inside the cloud directory under project data.
    """
    p = path("clouds/" + cid + ("/original.ply" if original else "/current.ply"))
    if not p.is_file():
        raise ValueError("Cloud not found")
    return cloud.o3d().io.read_point_cloud(str(p))


def cloud_metadata(cid):
    """Load provenance for new and previously saved clouds without rewriting either.

    Older clouds may obtain missing camera context from their saved frame.
    Reading metadata does not transform points or overwrite historical files.
    """
    meta = json.loads(path("clouds/" + cid + "/meta.json").read_text(encoding="utf-8"))
    frame_meta = path("frames/" + meta["frame_id"] + "/meta.json")
    if "source_camera" not in meta and frame_meta.is_file():
        source = json.loads(frame_meta.read_text(encoding="utf-8"))
        meta.update(
            cloud.source_context(source.get("calibration"), source.get("quality", {}))
        )
    return meta


@app.get("/api/clouds/latest")
def latest_cloud():
    """Open the most recently generated saved cloud without recapturing or recomputing depth."""
    files = list(path("clouds").glob("*/meta.json"))
    if not files:
        raise ValueError("暂无保存的点云，请先生成一次点云。")
    latest = max(files, key=lambda file: file.stat().st_mtime)
    return get_cloud(latest.parent.name, include_preview=False)


@app.get("/api/clouds/{cid}")
def get_cloud(cid: str, include_preview: bool = True):
    """Return a browser preview with source camera and quality metadata.

    Combine the current cloud preview with stored provenance and identifiers.
    The browser receives display samples rather than the entire PLY payload.
    """
    p = load_cloud(cid)
    return dict(**cloud_metadata(cid), **(cloud_display.preview(p) if include_preview else cloud_display.metadata(p)))


@app.get("/api/clouds/{cid}/display")
def cloud_display_data(cid: str, limit: int = 0):
    """Serve existing points in a stable random display order; never write or filter geometry."""
    data, displayed, total = cloud_display.packed(load_cloud(cid), limit)
    return Response(data, media_type="application/octet-stream", headers={
        "X-Point-Count": str(displayed), "X-Total-Points": str(total),
        "X-Point-Layout": "xyz-rgb-float32-le", "Cache-Control": "no-store",
    })


class CloudFilter(BaseModel):
    voxel: float = Field(0, ge=0, le=1)
    outliers: bool = False
    z_min: float = Field(0, ge=0)
    z_max: float = Field(10, gt=0)
    roi: tuple[float, float, float, float, float, float] | None = None
    plane: bool = False


@app.post("/api/clouds/{cid}/filter")
def filter_cloud(cid: str, b: CloudFilter, include_preview: bool = True):
    """Apply explicit user-selected cloud filters and save the processed result.

    Read the current cloud and apply only the options in the filter body.
    Overwrite the current result while retaining original.ply for restoration.
    """
    p = load_cloud(cid)
    before = len(p.points)
    p = cloud.filter_cloud(p, **b.model_dump())
    cloud.o3d().io.write_point_cloud(str(path("clouds/" + cid + "/current.ply")), p)
    return dict(**cloud_metadata(cid), before=before, **(cloud_display.preview(p) if include_preview else cloud_display.metadata(p)))


@app.post("/api/clouds/{cid}/restore")
def restore_cloud(cid: str, include_preview: bool = True):
    """Restore the original cloud before user-selected filtering.

    Replace current.ply with the original saved geometry and return its preview.
    Previously applied crop and cleanup operations are thereby undone.
    """
    p = load_cloud(cid, True)
    cloud.o3d().io.write_point_cloud(str(path("clouds/" + cid + "/current.ply")), p)
    return dict(**cloud_metadata(cid), **(cloud_display.preview(p) if include_preview else cloud_display.metadata(p)))


@app.get("/api/clouds/{cid}/export")
def export_cloud(cid: str):
    """Provide the complete colored cloud as a downloadable PLY file.

    Serve current.ply as a download using its complete stored point set.
    Browser preview sampling does not limit exported point count.
    """
    return FileResponse(path("clouds/" + cid + "/current.ply"), filename=cid + ".ply")


class ScanCreate(BaseModel):
    name: str = Field("Object scan", min_length=1, max_length=100)
    near: float = Field(0.15, gt=0, le=100)
    far: float = Field(2.0, gt=0, le=100)


@app.post("/api/scans")
def create_scan(b: ScanCreate):
    """Create a moving-camera scan with a fixed calibration snapshot.

    Require active metric calibration and snapshot it into the new task.
    The first accepted view will establish the task coordinate system.
    """
    if b.far <= b.near:
        raise ValueError("Scan far distance must exceed near distance")
    if engine.calibration is None:
        raise ValueError("Scanning requires valid matching calibration")
    sid = uid()
    d = dict(
        id=sid,
        mode="moving_camera",
        **b.model_dump(),
        calibration=engine.calibration,
        views=[],
        reports=[],
        fused=False,
        candidates=[],
    )
    write_json(path("scans/" + sid + "/scan.json"), d)
    return d


def scan(sid):
    """Load the metadata of one stored reconstruction task.

    Read scan.json for the requested identifier through the restricted data path.
    It contains accepted views, poses, working distances, and fusion state.
    """
    p = path("scans/" + sid + "/scan.json")
    if not p.is_file():
        raise ValueError("Scan not found")
    return batch_scans.read(sid)


@app.get("/api/scans")
def scans():
    """List stored reconstruction tasks available for restoration.

    Enumerate saved task metadata for the restoration selector.
    Loading this list does not rerun registration or fusion.
    """
    return [scan(p.parent.name) for p in ROOT.glob("scans/*/scan.json")]


@app.get("/api/scans/{sid}/cloud")
def scan_cloud(sid: str, view_id: str | None = None):
    """Return a preview of an accepted view or the fused task cloud.

    Select an accepted local view by ID or the available fused cloud.
    Return JSON preview points while keeping full geometry on disk.
    """
    d = scan(sid)
    if view_id:
        if not any(v["id"] == view_id for v in d["views"]):
            raise ValueError("View not found")
        p = path("scans/" + sid + "/" + view_id + ".ply")
    else:
        if not d["fused"]:
            raise ValueError("No valid fused cloud; select a captured view")
        p = path("scans/" + sid + "/fused.ply")
    return cloud.preview(cloud.o3d().io.read_point_cloud(str(p)))


def invalidate_scan_models(sid, d):
    """Remove derived fusion and mesh results after accepted views change.

    Update derived state whenever the view list changes.
    Delete stale fusion and mesh files so old results cannot appear current.
    """
    d["fused"] = False
    d.pop("texture_model", None)
    d["reports"] = [
        dict(view=i + 1, **v["registration"])
        for i, v in enumerate(d["views"])
        if v.get("registration")
    ]
    for name in ["fused.ply", "mesh.ply"]:
        path("scans/" + sid + "/" + name).unlink(missing_ok=True)


# View rectangles are normalized to [0,1] so browser display scaling does not change selection.
class ViewCreate(BaseModel):
    frame_id: str
    region: tuple[float, float, float, float] = (0, 0, 1, 1)


class CandidateSelection(BaseModel):
    """Store normalized object bounds independently of registration success."""

    region: tuple[float, float, float, float]


def validate_scan_region(region):
    """Reject malformed rectangles before storing or processing a candidate."""
    x0, y0, x1, y1 = region
    if not all(np.isfinite(region)) or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("请在图像内选取物体区域的两个对角。")


def pending_collection(d, message):
    """Mark prior selection results stale after candidate inputs change, keeping original files."""
    d.pop("texture_model", None)
    for item in d["candidates"]:
        if item.get("status") in ("accepted", "rejected", "processing"):
            item.update(status="pending", reason="候选集已更新，等待重新统一处理。")
            item.pop("view_id", None)
    d.update(
        workflow="batch", fused=False, batch=dict(state="pending", message=message)
    )


def scan_candidate_packet(d, item):
    """Return an editable image packet without computing disparity or metric geometry."""
    left, right = candidate_images(d["id"], item)
    display = preview_image(left, right, d["calibration"])
    return dict(
        id=item["id"],
        source="camera",
        width=display.shape[1],
        height=display.shape[0],
        metric=False,
        processing_ms=0,
        processing_fps=None,
        capture_fps=None,
        skew_ms=None,
        valid_ratio=0,
        depth_range=[d["near"], d["far"]],
        images=dict(left=jpeg(display)),
    )


@app.get("/api/scans/{sid}/collection")
def scan_collection(sid: str):
    """Restore candidates, processing progress, and results, including older failed attempts."""
    scan(sid)
    return batch_scans.read(sid)


@app.post("/api/scans/{sid}/preview/start")
def start_collection_preview(sid: str):
    """Resume plain camera preview without requiring tracking or depth quality."""
    require_moving_scan(scan(sid))
    if batch_scans.busy(sid):
        raise ValueError("正在统一处理，请稍后再采集。")
    if not engine.camera.status()["running"]:
        raise ValueError("请先在设备连接页连接双目摄像头。")
    scan_tracker.stop()
    engine.camera.paused = False
    return {"ok": True}


@app.get("/api/scans/{sid}/preview")
def collection_preview(sid: str):
    """Show current image coordinates for capture; do not run the localization pipeline."""
    d = scan(sid)
    sequence, raw, stamps = engine.camera.snapshot()
    if not stamps or time.time() - max(stamps) > 2:
        raise ValueError("预览画面已停止更新，请检查摄像头。")
    image = preview_image(*raw, d["calibration"])
    return dict(
        id=str(sequence),
        source="camera",
        width=image.shape[1],
        height=image.shape[0],
        metric=False,
        processing_ms=0,
        processing_fps=None,
        capture_fps=engine.camera.fps,
        skew_ms=None,
        valid_ratio=0,
        depth_range=[d["near"], d["far"]],
        images=dict(left=jpeg(image)),
    )


@app.post("/api/scans/{sid}/candidates/capture")
def capture_scan_candidate(sid: str):
    """Persist the original stereo pair first, irrespective of localization quality."""
    with batch_scans.editing(sid):
        d = collection(scan(sid))
        require_moving_scan(d)
        if engine.calibration != d["calibration"]:
            raise ValueError("标定已变化，请恢复任务标定或创建新任务。")
        _, raw, stamps = engine.camera.snapshot()
        if not stamps or time.time() - max(stamps) > 2:
            raise ValueError("画面已停止更新，请重新开启预览。")
        cid = uid()
        folder = path("scans/" + sid + "/candidates/" + cid)
        for name, image in zip(("raw_left.png", "raw_right.png"), raw):
            save_image(folder / name, image)
        save_image(folder / "left.png", preview_image(*raw, d["calibration"]))
        write_json(
            folder / "meta.json",
            dict(
                id=cid,
                calibration=d["calibration"],
                settings=engine.settings.model_dump(),
                timestamps=stamps,
            ),
        )
        item = dict(
            id=cid,
            region=[0, 0, 1, 1],
            status="pending",
            reason="原图已保存，默认整幅画面；可查看并修改物体范围。",
            captured_at=time.time(),
        )
        d["candidates"].append(item)
        pending_collection(d, "候选原图已保存，可继续采集后统一处理。")
        batch_scans.write(d)
        return dict(scan=d, candidate=item, frame=scan_candidate_packet(d, item))


@app.get("/api/scans/{sid}/candidates/{cid}")
def get_scan_candidate(sid: str, cid: str):
    """Open a saved candidate so its object rectangle can be added or corrected."""
    d = collection(scan(sid))
    item = next((c for c in d["candidates"] if c["id"] == cid), None)
    if item is None:
        raise ValueError("候选图片不存在。")
    return dict(candidate=item, frame=scan_candidate_packet(d, item))


@app.put("/api/scans/{sid}/candidates/{cid}")
def select_scan_candidate(sid: str, cid: str, body: CandidateSelection):
    """Save an object selection without attempting registration or accepting a scan view."""
    validate_scan_region(body.region)
    with batch_scans.editing(sid):
        d = collection(scan(sid))
        item = next((c for c in d["candidates"] if c["id"] == cid), None)
        if item is None:
            raise ValueError("候选图片不存在。")
        item.update(region=list(body.region), status="pending", reason="等待统一处理。")
        pending_collection(d, "选框已保存，可继续采集后统一处理。")
        batch_scans.write(d)
        return d


@app.delete("/api/scans/{sid}/candidates/{cid}")
def remove_scan_candidate(sid: str, cid: str):
    """Remove a candidate from processing while retaining original source files."""
    with batch_scans.editing(sid):
        d = collection(scan(sid))
        d["candidates"] = [c for c in d["candidates"] if c["id"] != cid]
        pending_collection(d, "候选列表已更新，请重新统一处理。")
        batch_scans.write(d)
        return d


@app.post("/api/scans/{sid}/batch")
def process_scan_collection(sid: str):
    """Run batch selection and strict connected registration, returning only valid geometry."""
    require_moving_scan(scan(sid))
    scan_tracker.stop()
    result = batch_scans.run(sid)
    preview = (
        scan_cloud(sid)
        if result["fused"]
        else scan_cloud(sid, result["views"][0]["id"])
        if result["views"]
        else None
    )
    return dict(scan=result, cloud=preview)


def require_moving_scan(d):
    """Verify that a task supports the current moving-camera workflow.

    Reject tasks stored in the retired object-rotation format.
    Their pose assumptions differ from moving the complete stereo camera.
    """
    if d.get("mode") != "moving_camera":
        raise ValueError(
            "This is a legacy rotation scan; create a new moving-camera task"
        )


def load_scan_frame(frame_id):
    """Restore the exact saved rectified image and metric support for pose estimation.

    Read arrays with pickle disabled and restore the exact rectified images.
    Saved calibration and settings constrain reproducible pose estimation.
    """
    folder = path("frames/" + frame_id)
    if not all(
        (folder / name).is_file() for name in ("metric.npz", "left.png", "meta.json")
    ):
        raise ValueError(
            "Saved scan frame is missing; restore its files or create a new task"
        )
    with np.load(folder / "metric.npz", allow_pickle=False) as arrays:
        frame = {
            key: arrays[key].copy()
            for key in ("xyz", "mask", "measurement_mask", "raw_disparity")
            if key in arrays
        }
    frame["left"] = read_image((folder / "left.png").read_bytes())
    if (folder / "right.png").is_file():
        frame["right"] = read_image((folder / "right.png").read_bytes())
    metadata = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    frame.update(
        calibration=metadata["calibration"], settings=metadata.get("settings", {})
    )
    return frame


@app.post("/api/scans/{sid}/prepare-frame")
def prepare_scan_frame(sid: str, body: dict = Body(...)):
    """Recompute the pinned source pair with a near-plane-compatible search range.

    Use the pinned original pair and task near plane to recompute depth.
    Save the prepared frame and reference quality without accepting a scan view.
    """
    if batch_scans.busy(sid):
        raise ValueError("正在统一处理，请完成后再修改此扫描任务。")
    d = scan(sid)
    require_moving_scan(d)
    original = engine.get(body["frame_id"])
    if original.get("calibration") != d["calibration"]:
        raise ValueError("Scan calibration changed; create a new task")
    settings = reconstruction.scan_settings(
        MatchSettings(**original["settings"]), d["calibration"], d["near"]
    )
    prepared = engine.run(
        original["raw_left"],
        original["raw_right"],
        source=original["source"],
        timestamps=original["timestamps"],
        settings_override=settings,
    )
    prepared["quality"]["scan_reference"] = reconstruction.reference_quality(prepared)
    # Preparation is also evidence: keep the exact pair even when its quality is insufficient.
    engine.save_frame(prepared)
    return engine.packet(prepared)


def scan_references(d):
    """Load a bounded mix of recent and earlier accepted views in the same task frame."""
    views = d["views"]
    chosen = (
        views if len(views) <= 6 else [views[0], views[len(views) // 3], *views[-4:]]
    )
    references, seen = [], set()
    for view in chosen:
        if view["id"] in seen:
            continue
        seen.add(view["id"])
        try:
            frame = load_scan_frame(view["frame_id"])
            required = reconstruction.scan_settings(
                MatchSettings(**frame["settings"]), d["calibration"], d["near"]
            )
            if (
                frame["calibration"] != d["calibration"]
                or frame["settings"].get("num_disparities", 0)
                < required.num_disparities
            ):
                continue
            references.append(dict(id=view["id"], frame=frame, pose=view["pose"]))
        except (ValueError, OSError, KeyError):
            # An unavailable last view must not prevent trying another valid saved reference.
            continue
    return references


@app.post("/api/scans/{sid}/tracking/start")
def start_scan_tracking(sid: str):
    """Start optical-flow tracking anchored to the last accepted metric scan view."""
    if batch_scans.busy(sid):
        raise ValueError("正在统一处理，请完成后再修改此扫描任务。")
    d = scan(sid)
    require_moving_scan(d)
    if engine.calibration != d["calibration"]:
        raise ValueError("扫描标定已变化，请恢复原标定或创建新任务。")
    if not engine.camera.status()["running"]:
        raise ValueError("请先连接摄像头，再开启跟踪预览。")
    engine.camera.paused = False
    settings = reconstruction.scan_settings(
        engine.settings, d["calibration"], d["near"]
    )
    if d["views"]:
        references = scan_references(d)
        scan_tracker.start(
            d, references=references, stereo_settings=settings.model_dump()
        )
    else:
        # The first reference remains temporary until a view passes the normal save checks.
        _, raw, _ = engine.camera.snapshot()
        from .stereo import process

        reference = process(*raw, d["calibration"], settings)
        reference.update(calibration=d["calibration"], settings=settings.model_dump())
        scan_tracker.start(d, reference, stereo_settings=settings.model_dump())
    return {"ok": True}


@app.get("/api/scans/{sid}/tracking")
def scan_tracking_status(sid: str):
    """Return Chinese readiness feedback and the actual tracked left preview."""
    state, image = scan_tracker.status(sid)
    return dict(**state, image=jpeg(image) if image is not None else None)


@app.post("/api/scans/{sid}/tracking/stop")
def stop_scan_tracking(sid: str):
    """Release tracking resources when leaving the scan page without closing capture."""
    state, _ = scan_tracker.status(sid)
    if state.get("scan_id") == sid:
        scan_tracker.stop()
    return {"ok": True}


@app.post("/api/scans/{sid}/tracking/freeze")
def freeze_scan_tracking(sid: str):
    """Compute unchanged scan depth for a pinned pair, with optional verified preview pose."""
    if batch_scans.busy(sid):
        raise ValueError("正在统一处理，请完成后再修改此扫描任务。")
    d = scan(sid)
    require_moving_scan(d)
    if engine.calibration != d["calibration"]:
        raise ValueError("扫描标定已变化，请恢复原标定或创建新任务。")
    pinned = scan_tracker.freeze(sid)
    engine.live = False
    settings = reconstruction.scan_settings(
        engine.settings, d["calibration"], d["near"]
    )
    prepared = engine.run(
        *pinned["raw"],
        source="camera",
        timestamps=pinned["timestamps"],
        settings_override=settings,
    )
    prepared["tracking"] = dict(
        pose=pinned["pose"].tolist() if pinned["pose"] is not None else None,
        metrics=pinned["metrics"],
        reference_id=pinned["reference_id"],
        reference_ids=pinned["reference_ids"],
        scan_id=sid,
        sequence=pinned["sequence"],
    )
    prepared["quality"]["scan_reference"] = reconstruction.reference_quality(prepared)
    engine.save_frame(prepared)
    return engine.packet(prepared)


@app.post("/api/scans/{sid}/views")
def add_view(sid: str, b: ViewCreate):
    """Validate a captured view and record registration failures without accepting it.

    Validate the selected rectangle and calibration before registration.
    Save rejected attempts with their stage and metrics without appending a view.
    """
    if batch_scans.busy(sid):
        raise ValueError("正在统一处理，请完成后再修改此扫描任务。")
    d = scan(sid)
    require_moving_scan(d)
    x0, y0, x1, y1 = b.region
    if not all(np.isfinite(b.region)) or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("Select a valid target rectangle inside the image")
    f = engine.get(b.frame_id)
    if f.get("xyz") is None or f.get("calibration") != d["calibration"]:
        raise ValueError(
            "Scan calibration changed; restore the original calibration or create a new task"
        )
    # Persist before registration; rejected frames are essential for reproducing failures.
    engine.save_frame(f)
    try:
        return commit_scan_view(sid, d, b, f)
    except ValueError as error:
        if isinstance(error, reconstruction.RegistrationFailure):
            failure = error
        else:
            message = str(error)
            code, stage = (
                ("scan_target_failed", "target")
                if "Target region" in message
                else ("scan_input_failed", "input")
            )
            if "exact image pair" in message:
                code, stage = "scan_duplicate", "capture"
            elif "Saved scan frame" in message:
                code, stage = "scan_reference_missing", "reference"
            failure = reconstruction.RegistrationFailure(code, stage, message, {})
        attempt = dict(
            id=uid(),
            frame_id=f["id"],
            reference_frame_id=d["views"][-1]["frame_id"] if d["views"] else None,
            region=list(b.region),
            **failure.detail,
        )
        attempt.update(attempt_id=attempt["id"], created_at=f.get("created_at"))
        failure.detail.update(attempt_id=attempt["id"], frame_id=f["id"])
        write_json(
            path("scans/" + sid + "/attempts/" + attempt["id"] + ".json"), attempt
        )
        d["last_attempt"] = attempt
        write_json(path("scans/" + sid + "/scan.json"), d)
        raise failure


def commit_scan_view(sid, d, b, f):
    """Publish geometry only after the source budget and pose checks pass.

    Validate disparity coverage, duplicate capture, and reference features.
    Only after a valid pose is available are the local cloud and view entry saved.
    """
    tracking = f.get("tracking")
    reference_id = d["views"][-1]["id"] if d["views"] else None
    if tracking:
        wrong_revision = (
            tracking.get("reference_ids") != [v["id"] for v in d["views"]]
            if "reference_ids" in tracking
            else tracking.get("reference_id") != reference_id
        )
        if tracking["scan_id"] != sid or wrong_revision:
            raise ValueError("跟踪基准已变化，请重新开启预览并定格。")
    expected = reconstruction.scan_settings(
        MatchSettings(**f.get("settings", {})), d["calibration"], d["near"]
    )
    if (
        f.get("settings", {}).get("num_disparities", expected.num_disparities)
        < expected.num_disparities
    ):
        raise reconstruction.RegistrationFailure(
            "scan_range_low",
            "stereo",
            "Frozen frame disparity range does not cover the task near distance",
            dict(
                num_disparities=f["settings"]["num_disparities"],
                required_disparities=expected.num_disparities,
            ),
        )
    image_hash = hashlib.sha256(
        f["raw_left"].tobytes() + f["raw_right"].tobytes()
    ).hexdigest()
    if any(v.get("image_hash") == image_hash for v in d["views"]):
        raise ValueError(
            "This exact image pair is already captured; resume preview and move the camera"
        )
    quality = reconstruction.reference_quality(f)
    if quality["reliable_features"] < 15:
        raise reconstruction.RegistrationFailure(
            "scan_reference_low",
            "reference",
            "This frame has fewer than 15 reliable feature anchors",
            quality,
        )
    p = reconstruction.object_cloud(f, b.region, d["near"], d["far"])
    # The first accepted view defines the task frame; later poses map local coordinates into it.
    pose, report = np.eye(4), None
    if d["views"]:
        pose, report = reconstruction.register_against_views(
            f,
            scan_references(d),
            depth_range=(d["near"], d["far"]),
            tracked_pose=tracking.get("pose") if tracking else None,
            tracking_report=tracking.get("metrics") if tracking else None,
        )
    vid = uid()
    cloud.o3d().io.write_point_cloud(str(path("scans/" + sid + "/" + vid + ".ply")), p)
    d["views"].append(
        dict(
            id=vid,
            frame_id=f["id"],
            image_hash=image_hash,
            count=len(p.points),
            pose=pose.tolist(),
            region=list(b.region),
            registration=report,
            reference_quality=quality,
        )
    )
    d.pop("last_attempt", None)
    invalidate_scan_models(sid, d)
    write_json(path("scans/" + sid + "/scan.json"), d)
    return dict(scan=d, cloud=cloud.preview(p))


@app.delete("/api/scans/{sid}/views/{vid}")
def delete_view(sid: str, vid: str):
    """Remove a saved view and invalidate results derived from that view list.

    Remove the view entry and its local PLY, then invalidate derived models.
    Remaining views retain their stored poses in the existing task frame.
    """
    if batch_scans.busy(sid):
        raise ValueError("正在统一处理，请完成后再修改此扫描任务。")
    d = scan(sid)
    d["views"] = [v for v in d["views"] if v["id"] != vid]
    invalidate_scan_models(sid, d)
    path("scans/" + sid + "/" + vid + ".ply").unlink(missing_ok=True)
    write_json(path("scans/" + sid + "/scan.json"), d)
    return d


@app.post("/api/scans/{sid}/fuse")
def fuse(sid: str, b: dict = Body(...)):
    """Align accepted view clouds in the task coordinate system and save the fusion.

    Load accepted local clouds together with their previously validated poses.
    Store the merged cloud and mark any older mesh as stale.
    """
    if batch_scans.busy(sid):
        raise ValueError("正在统一处理，请完成后再修改此扫描任务。")
    d = scan(sid)
    if len(d["views"]) < 2:
        raise ValueError("Capture at least two views")
    require_moving_scan(d)
    voxel = float(b.get("voxel", 0.004))
    if not np.isfinite(voxel) or not 0.0005 <= voxel <= 0.1:
        raise ValueError("Invalid voxel size")
    lib = cloud.o3d()
    views = [
        (
            lib.io.read_point_cloud(str(path("scans/" + sid + "/" + v["id"] + ".ply"))),
            v["pose"],
        )
        for v in d["views"]
    ]
    p = reconstruction.fuse_views(views, voxel)
    reports = [
        dict(view=i + 1, **v["registration"])
        for i, v in enumerate(d["views"])
        if v.get("registration")
    ]
    lib.io.write_point_cloud(str(path("scans/" + sid + "/fused.ply")), p)
    path("scans/" + sid + "/mesh.ply").unlink(missing_ok=True)
    d.update(reports=reports, fused=True)
    d.pop("texture_model", None)
    write_json(path("scans/" + sid + "/scan.json"), d)
    return dict(scan=d, cloud=cloud.preview(p))


@app.post("/api/scans/{sid}/mesh")
def make_mesh(sid: str):
    """Create a separately versioned photo-textured mesh, preserving fused observations."""
    if not batch_scans.lock.acquire(blocking=False):
        raise ValueError("正在处理扫描任务，请完成后再生成纹理模型。")
    try:
        d = scan(sid)
        if not d["fused"]:
            raise ValueError("请先统一处理并检查融合点云，再生成纹理模型。")
        batch_scans.active = sid
        batch_scans.latest = d
        relative = "scans/" + sid + "/models/" + uid()
        info = scan_mesh.build(d, path(relative))
        result = dict(info, preview="/api/files/" + relative + "/model.obj",
                      download="/api/files/" + relative + "/model.zip")
        d["texture_model"] = result
        batch_scans.write(d)
        return result
    finally:
        batch_scans.active = None
        batch_scans.lock.release()


@app.get("/api/files")
def files():
    """List stored project files for inspection and export.

    Enumerate stored project files and their metadata for the data manager.
    All listed paths are relative to the project data directory.
    """
    return [
        {"path": p.relative_to(ROOT).as_posix(), "size": p.stat().st_size}
        for p in sorted(ROOT.rglob("*"))
        if p.is_file() and p.name != ".gitkeep"
    ]


@app.get("/api/files/{name:path}")
def get_file(name: str):
    """Serve a file restricted to the project data directory.

    Resolve the requested relative path within data before serving bytes.
    The file response supports images, metadata, arrays, and PLY downloads.
    """
    p = path(name)
    if not p.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(p, filename=p.name)


@app.delete("/api/files/{name:path}")
def delete_file(name: str):
    """Delete the selected project file through the restricted data path resolver.

    Restrict the deletion target with the same path checks used for reads.
    Return a success response after removing the selected stored file.
    """
    p = path(name)
    if not p.is_file():
        raise ValueError("File not found")
    p.unlink()
    return {"ok": True}


# Serve the built frontend last so API and WebSocket routes take precedence over static files.
dist = ROOT.parent / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
