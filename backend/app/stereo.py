"""Compute optimized disparity, metric depth, and measurement reliability."""

import time
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from .calibration import rectify, rectification_support


# One validated parameter model is shared by live, offline, and scan preparation requests.
class MatchSettings(BaseModel):
    algorithm: Literal["SGBM", "BM"] = "SGBM"
    min_disparity: int = Field(0, ge=0, le=256)
    num_disparities: int = Field(96, ge=16, le=512)
    block_size: int = Field(5, ge=5, le=51)
    uniqueness: int = Field(10, ge=0, le=100)
    speckle_window: int = Field(50, ge=0, le=1000)
    speckle_range: int = Field(32, ge=0, le=32)
    sgbm_p1: int | None = Field(None, ge=0, le=1000000)
    sgbm_p2: int | None = Field(None, ge=0, le=1000000)
    wls_preserve_verified: bool = True
    wls_enabled: bool = True
    wls_lambda: float = Field(100, ge=100, le=100000)
    wls_sigma: float = Field(0.6, ge=0.3, le=3)
    wls_confidence: float = Field(128, ge=0, le=255)
    lr_max_diff: float = Field(1.0, ge=0.25, le=3)
    min_depth: float = Field(0.1, gt=0)
    max_depth: float = Field(5, gt=0, le=1000)

    @model_validator(mode="after")
    def check(self):
        """Reject incompatible matching parameters and invalid metric depth limits.

        OpenCV requires a disparity count divisible by 16 and an odd window.
        Validate derived P1/P2 penalties as well as increasing metric depth limits.
        """
        if (
            self.num_disparities % 16
            or self.block_size % 2 != 1
            or self.max_depth <= self.min_depth
        ):
            raise ValueError(
                "Disparities must be divisible by 16, block size odd, and depth range increasing"
            )
        p1 = self.sgbm_p1 if self.sgbm_p1 is not None else 8 * self.block_size**2
        p2 = self.sgbm_p2 if self.sgbm_p2 is not None else 32 * self.block_size**2
        if p2 <= p1:
            raise ValueError("SGBM P2 must exceed P1")
        return self


def restore_settings(values):
    """Update only the former default preset; preserve explicit/custom matching choices.

    Older saved dictionaries may omit explicit SGBM penalties. Preserve
    customized effective values while migrating the former default preset.
    """
    values = dict(values)
    if "sgbm_p1" not in values and "sgbm_p2" not in values:
        old_default = (
            values.get("algorithm", "SGBM") == "SGBM"
            and values.get("block_size", 9) == 9
            and values.get("wls_enabled", True)
            and values.get("wls_lambda", 80000) == 80000
            and values.get("wls_sigma", 1.3) == 1.3
        )
        if old_default:
            values.update(block_size=5, wls_lambda=100, wls_sigma=0.6)
        else:
            # Preserve the effective penalties of previously customized saved settings.
            block = values.get("block_size", 9)
            values.update(sgbm_p1=8 * 3 * block, sgbm_p2=32 * 3 * block)
            values.setdefault("wls_preserve_verified", False)
    return MatchSettings(**values)


def process(left, right, calibration, settings):
    """Rectify a stereo pair, optimize disparity, and reproject calibrated metric geometry.

    Inputs are equal-sized BGR views, optional calibration, and MatchSettings.
    Return pixel disparity, optional metric XYZ, display images, and distinct
    dense reconstruction and independently supported measurement masks.
    """
    start = time.perf_counter()
    if left.shape != right.shape:
        raise ValueError("Left/right images must have identical shape")
    raw_left, raw_right = left, right
    Q = None
    if calibration:
        left, right, Q = rectify(left, right, calibration)
    h, w = left.shape[:2]
    if w <= settings.num_disparities + settings.min_disparity + settings.block_size:
        raise ValueError("Image width too small for disparity search range")
    gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    if settings.algorithm == "SGBM":
        matcher = cv2.StereoSGBM_create(
            settings.min_disparity, settings.num_disparities, settings.block_size
        )
        # Matching uses one grayscale channel; scale default smoothness with window area.
        matcher.setP1(
            settings.sgbm_p1
            if settings.sgbm_p1 is not None
            else 8 * settings.block_size**2
        )
        matcher.setP2(
            settings.sgbm_p2
            if settings.sgbm_p2 is not None
            else 32 * settings.block_size**2
        )
        matcher.setPreFilterCap(63)
        matcher.setMode(cv2.STEREO_SGBM_MODE_SGBM)
    else:
        matcher = cv2.StereoBM_create(settings.num_disparities, settings.block_size)
        matcher.setMinDisparity(settings.min_disparity)
    matcher.setDisp12MaxDiff(1)
    matcher.setUniquenessRatio(settings.uniqueness)
    matcher.setSpeckleWindowSize(settings.speckle_window)
    matcher.setSpeckleRange(settings.speckle_range)
    # OpenCV returns fixed-point disparity in sixteenths of a pixel, including invalid sentinels.
    dl = matcher.compute(gl, gr)
    if not hasattr(cv2, "ximgproc"):
        raise ValueError(
            "Stereo reconstruction requires opencv-contrib-python. Run scripts/setup.ps1."
        )
    reverse = cv2.ximgproc.createRightMatcher(matcher)
    dr = reverse.compute(gr, gl)
    confidence = None
    wls_values = None
    if settings.wls_enabled:
        wls = cv2.ximgproc.createDisparityWLSFilter(matcher)
        wls.setLambda(settings.wls_lambda)
        wls.setSigmaColor(settings.wls_sigma)
        # Preserve subpixel units: CV_16S WLS with gray left guidance, then divide by 16.
        filtered = wls.filter(dl, gl, disparity_map_right=dr)
        wls_values = filtered.astype(np.float32) / 16.0
        confidence = wls.getConfidenceMap().copy()
    else:
        filtered = dl
    disparity = filtered.astype(np.float32) / 16.0
    raw_disparity = dl.astype(np.float32) / 16
    # Independent support is evaluated from raw bidirectional matches, not visual smoothness.
    measurement, lr_error = consistent_pixels(
        raw_disparity,
        dr.astype(np.float32) / 16,
        settings.min_disparity,
        reverse.getMinDisparity(),
        settings.lr_max_diff,
    )
    verified = np.zeros((h, w), bool)
    corrected = np.zeros((h, w), bool)
    if settings.wls_enabled and settings.wls_preserve_verified:
        disparity, verified, corrected = preserve_verified_matches(
            raw_disparity, disparity, measurement, gl, gr, calibration, Q, settings
        )
    # Dense reconstruction may include WLS estimates; measurement support is tracked separately.
    reconstruction = (
        np.isfinite(disparity) & (disparity > 0) & (disparity >= settings.min_disparity)
    )
    ls, rs = rectification_support(calibration, (w, h))
    yy, xx = np.indices((h, w))
    correspondence = xx - disparity
    xr = np.clip(np.rint(correspondence).astype(np.int32), 0, w - 1)
    measurement &= ls & rs[yy, xr] & (correspondence >= 0) & (correspondence < w)
    if confidence is not None:
        measurement &= (confidence >= settings.wls_confidence) | verified
    # Without calibration, disparity previews remain available but metric XYZ is undefined.
    xyz = None
    depth = None
    mask = reconstruction.copy()
    if Q is not None:
        # Q includes focal length, principal-point offset, and baseline in metres.
        xyz = cv2.reprojectImageTo3D(disparity, Q)
        mask &= (
            np.isfinite(xyz).all(axis=2)
            & (xyz[:, :, 2] >= settings.min_depth)
            & (xyz[:, :, 2] <= settings.max_depth)
        )
        # NaN preserves missing geometry explicitly for downstream measurement and export checks.
        xyz[~mask] = np.nan
        depth = xyz[:, :, 2].copy()
    measurement &= mask
    # These eight-bit arrays are display products only; full-precision disparity remains unchanged.
    display = np.zeros((h, w), np.uint8)
    display[reconstruction] = np.clip(
        (disparity[reconstruction] - settings.min_disparity)
        / settings.num_disparities
        * 255,
        0,
        255,
    ).astype(np.uint8)
    color = np.zeros_like(left)
    if depth is not None:
        scaled = np.zeros((h, w), np.uint8)
        scaled[mask] = np.clip(
            (depth[mask] - settings.min_depth)
            / (settings.max_depth - settings.min_depth)
            * 255,
            0,
            255,
        ).astype(np.uint8)
        color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
        color[~mask] = 0
    values = disparity.copy()
    values[~reconstruction] = np.nan
    return dict(
        raw_left=raw_left,
        raw_right=raw_right,
        left=left,
        right=right,
        disparity=values,
        raw_disparity=dl.astype(np.float32) / 16,
        wls_disparity=wls_values,
        wls_confidence=confidence,
        wls_verified=verified,
        wls_corrected=corrected,
        wls_used=reconstruction & ~corrected
        if settings.wls_enabled
        else np.zeros((h, w), bool),
        lr_error=lr_error,
        disparity_view=display,
        depth=depth,
        depth_view=color,
        xyz=xyz,
        mask=mask,
        matching_mask=reconstruction,
        measurement_mask=measurement,
        estimated_mask=mask & ~measurement,
        quality=dict(
            wls=settings.wls_enabled,
            wls_corrected_points=int(corrected.sum()),
            matching_valid_ratio=float(reconstruction.mean()),
            measurement_valid_ratio=float(measurement.mean()),
            estimated_ratio=float((mask & ~measurement).mean()),
        ),
        processing_ms=(time.perf_counter() - start) * 1000,
        depth_range=[settings.min_depth, settings.max_depth],
    )


def consistent_pixels(left, right, left_min, right_min, tolerance):
    """Compare signed disparities at subpixel correspondences, excluding invalid sentinels.

    Sample the signed right disparity at x_right = x_left - d_left.
    Return a consistency mask and absolute disparity-sum error in pixels.
    """
    h, w = left.shape
    y, x = np.indices((h, w))
    coordinate = x - left
    finite = np.isfinite(coordinate)
    safe = np.where(finite, coordinate, 0)
    x0 = np.floor(safe).astype(np.int32)
    x1 = x0 + 1
    inside = finite & (x0 >= 0) & (x1 < w)
    d0 = right[y, np.clip(x0, 0, w - 1)]
    d1 = right[y, np.clip(x1, 0, w - 1)]
    alpha = safe - x0
    # Interpolate at the fractional right-image location instead of rounding subpixel matches.
    corresponding = (1 - alpha) * d0 + alpha * d1
    valid = (
        inside
        & np.isfinite(left)
        & (left >= left_min)
        & (d0 >= right_min)
        & (d1 >= right_min)
        & np.isfinite(corresponding)
    )
    error = np.full(left.shape, np.inf, np.float32)
    error[valid] = np.abs(left[valid] + corresponding[valid])
    return valid & (error <= tolerance), error


def preserve_verified_matches(
    raw, filtered, support, left, right, calibration, q, settings
):
    """Anchor WLS to independently verified observations; never delete estimated cloud points.

    Check raw correspondences with left/right agreement and local image
    correlation. Restore only verified observations changed excessively by WLS;
    return the final disparity, verified mask, and restored-pixel mask.
    """
    h, w = raw.shape
    rows, columns = np.indices(raw.shape, dtype=np.float32)
    counterpart = columns - raw
    warped = cv2.remap(right.astype(np.float32), counterpart, rows, cv2.INTER_LINEAR)
    a = left.astype(np.float32)

    def average(value):
        """Compute a local mean for the photometric verification window.

        The shared 9-by-9 mean is used for local variance and covariance.
        All verification statistics therefore describe the same image footprint.
        """
        return cv2.boxFilter(value, -1, (9, 9), normalize=True)

    ma, mb = average(a), average(warped)
    va = np.maximum(average(a * a) - ma * ma, 0)
    vb = np.maximum(average(warped * warped) - mb * mb, 0)
    # Normalized local correlation checks texture agreement after warping the right view.
    correlation = (average(a * warped) - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-6))
    verified = (
        support
        & (raw > 0)
        & (correlation >= 0.85)
        & (va >= 9)
        & (vb >= 9)
        & (counterpart >= 4)
        & (counterpart < w - 4)
        & (rows >= 4)
        & (rows < h - 4)
    )
    ls, rs = rectification_support(calibration, (w, h))
    xr = np.clip(np.rint(counterpart).astype(int), 0, w - 1)
    verified &= ls & rs[np.arange(h)[:, None], xr]
    if q is not None:
        xyz = cv2.reprojectImageTo3D(raw, q)
        verified &= (
            np.isfinite(xyz).all(axis=2)
            & (xyz[:, :, 2] >= settings.min_depth)
            & (xyz[:, :, 2] <= settings.max_depth)
        )
    corrected = verified & (
        (np.abs(filtered - raw) > settings.lr_max_diff)
        | ~np.isfinite(filtered)
        | (filtered <= 0)
    )
    result = filtered.copy()
    # Restore actual measured disparities at damaged anchors; inferred holes remain explicitly estimated.
    result[corrected] = raw[corrected]
    return result, verified, corrected
