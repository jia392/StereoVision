"""Validate metric calibration, detect board corners, and cache rectification maps."""

import cv2
import numpy as np
import json
from functools import lru_cache


def validate(c):
    """Validate calibration dimensions, metric units, and camera geometry.
    """
    if c.get("unit") != "m":
        raise ValueError(
            "Calibration unit must be m; convert translation/baseline to metres"
        )
    size = c.get("image_size", [])
    if len(size) != 2 or any(int(x) != x or x < 32 for x in size):
        raise ValueError("image_size must be [width,height]")
    # Already-rectified input supplies pinhole parameters instead of lens distortion models.
    if c.get("rectified"):
        for key in ["fx", "fy", "baseline_m"]:
            if not np.isfinite(c.get(key, 0)) or c.get(key, 0) <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ["cx", "cy", "cx_right"]:
            if not np.isfinite(c.get(key, float("nan"))):
                raise ValueError(f"Missing {key}")
    else:
        for key, shape in [("K1", (3, 3)), ("K2", (3, 3)), ("R", (3, 3)), ("T", (3,))]:
            a = np.asarray(c.get(key), dtype=float)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid {key}: expected {shape}")
        if np.linalg.norm(c["T"]) < 1e-6:
            raise ValueError("Zero stereo baseline")
        for key in ["D1", "D2"]:
            a = np.asarray(c.get(key), dtype=float)
            if a.size not in (4, 5, 8, 12, 14) or not np.isfinite(a).all():
                raise ValueError(f"Invalid {key}")
        for key in ["K1", "K2"]:
            a = np.asarray(c[key])
            if a[0, 0] <= 0 or a[1, 1] <= 0 or not np.allclose(a[2], [0, 0, 1]):
                raise ValueError(f"Invalid pinhole intrinsics: {key}")
        R = np.asarray(c["R"])
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or not np.isclose(
            np.linalg.det(R), 1, atol=1e-3
        ):
            raise ValueError("R must be a proper rotation matrix")
    return c


def rectify(left, right, c):
    """Require matching resolution and rectify into a shared stereo coordinate system.
    """
    h, w = left.shape[:2]
    if list(c["image_size"]) != [w, h]:
        raise ValueError(
            "Calibration resolution does not match input; recalibrate or import matching parameters"
        )
    if c.get("rectified"):
        f, fy, b, cx, cy, cxr = (
            c[k] for k in ["fx", "fy", "baseline_m", "cx", "cy", "cx_right"]
        )
        # Q supports non-square pixels and principal point offset.
        Q = np.array(
            [
                [1, 0, 0, -cx],
                [0, f / fy, 0, -cy * f / fy],
                [0, 0, 0, f],
                [0, 0, 1 / b, (cxr - cx) / b],
            ],
            np.float64,
        )
        return left.copy(), right.copy(), Q
    maps, Q = rectification_maps(json.dumps(c, sort_keys=True), (w, h))
    return (
        cv2.remap(left, *maps[0], cv2.INTER_LINEAR),
        cv2.remap(right, *maps[1], cv2.INTER_LINEAR),
        Q,
    )


@lru_cache(maxsize=4)
def rectification_maps(serialized, size):
    """Cache distortion and rectification maps for a calibration and image size.
    """
    c = json.loads(serialized)
    w, h = size
    args = [np.asarray(c[k], np.float64) for k in ["K1", "D1", "K2", "D2"]]
    R, T = np.asarray(c["R"]), np.asarray(c["T"])
    # Use one shared rectified focal geometry for matching and subsequent metric reprojection.
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        *args, (w, h), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    if abs(P2[0, 3]) < abs(P2[1, 3]):
        raise ValueError("Vertical stereo rigs are not supported by horizontal SGBM")
    out = []
    for K, D, rot, P in [(args[0], args[1], R1, P1), (args[2], args[3], R2, P2)]:
        maps = cv2.initUndistortRectifyMap(K, D, rot, P, (w, h), cv2.CV_32FC1)
        out.append(maps)
    return out, Q


def rectified_camera_matrix(c):
    """Return the pinhole intrinsics of the actual rectified left image, not the raw lens.
    """
    if c.get("rectified"):
        return np.array(
            [[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]], float
        )
    _, q = rectification_maps(json.dumps(c, sort_keys=True), tuple(c["image_size"]))
    return np.array(
        [[q[2, 3], 0, -q[0, 3]], [0, q[2, 3] / q[1, 1], -q[1, 3] / q[1, 1]], [0, 0, 1]],
        float,
    )


def rectification_support(c, size):
    """Return pixels whose interpolation footprints stay inside the physical images.
    """
    w, h = size
    if not c or c.get("rectified"):
        return np.ones((h, w), bool), np.ones((h, w), bool)
    maps, _ = rectification_maps(json.dumps(c, sort_keys=True), size)
    return tuple((mx >= 0) & (my >= 0) & (mx < w - 1) & (my < h - 1) for mx, my in maps)


def corners(image, cols, rows):
    """Detect and refine the internal corners of a calibration chessboard.
    """
    if not 3 <= cols <= 30 or not 3 <= rows <= 30:
        raise ValueError("Board dimensions must be between 3 and 30")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, pts = cv2.findChessboardCorners(
        gray,
        (cols, rows),
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if ok:
        pts = cv2.cornerSubPix(
            gray,
            pts,
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
        )
    else:
        ok, pts = cv2.findChessboardCornersSB(
            gray, (cols, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )
    overlay = image.copy()
    if ok:
        cv2.drawChessboardCorners(overlay, (cols, rows), pts, True)
    return pts if ok else None, overlay


def solve(samples, cols, rows, square):
    """Calibrate each camera, then estimate stereo pose with intrinsics fixed.
    """
    if len(samples) < 6 or not 0 < square < 1:
        raise ValueError(
            "At least 6 valid pairs and square size in metres (0,1) are required"
        )
    size = (samples[0][0].shape[1], samples[0][0].shape[0])
    # The board lies on Z=0; multiplying its grid by square establishes metric scale.
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * square
    objects = []
    lp = []
    rp = []
    for l, r in samples:
        if (l.shape[1], l.shape[0]) != size or l.shape != r.shape:
            raise ValueError("All calibration pairs must have identical resolution")
        a, _ = corners(l, cols, rows)
        b, _ = corners(r, cols, rows)
        if a is None or b is None:
            raise ValueError(
                "A sample no longer matches board settings; delete it or restore board dimensions"
            )
        objects.append(obj)
        lp.append(a)
        rp.append(b)
    # First solve each lens separately, then hold those intrinsics fixed for stereo pose.
    e1, K1, D1, rv1, tv1 = cv2.calibrateCamera(objects, lp, size, None, None)
    e2, K2, D2, rv2, tv2 = cv2.calibrateCamera(objects, rp, size, None, None)
    e, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objects, lp, rp, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC
    )
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, alpha=0)
    values = dict(
        K1=K1,
        K2=K2,
        D1=D1.ravel(),
        D2=D2.ravel(),
        R=R,
        T=T.ravel(),
        E=E,
        F=F,
        Q=Q,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
    )
    # Per-pair pixel residuals help identify observations that fit the calibration poorly.
    per = []
    for i in range(len(objects)):
        a = cv2.projectPoints(obj, rv1[i], tv1[i], K1, D1)[0]
        b = cv2.projectPoints(obj, rv2[i], tv2[i], K2, D2)[0]
        per.append(
            float(
                np.sqrt(
                    (np.square(a - lp[i]).sum() + np.square(b - rp[i]).sum())
                    / (2 * len(obj))
                )
            )
        )
    return dict(
        unit="m",
        image_size=list(size),
        square_m=float(square),
        board_size=[cols, rows],
        rectified=False,
        rms=e,
        mono_rms=[e1, e2],
        per_pair_rms=per,
        **{k: v.tolist() for k, v in values.items()},
    )
