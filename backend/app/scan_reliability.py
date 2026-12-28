"""Recover scan-only raw stereo candidates using independent patch and base-view evidence."""

from dataclasses import dataclass

import cv2
import numpy as np

from . import reconstruction, scan_surface
from .calibration import rectification_support, rectified_camera_matrix


@dataclass(frozen=True)
class RecoverySettings:
    """Keep recovery stricter than a global confidence-threshold reduction."""

    window: int = 21
    minimum_std: float = 3.0
    minimum_ncc: float = 0.92
    uniqueness_margin: float = 0.06
    require_uniqueness: bool = True
    cross_view_ncc: float = 0.85
    minimum_camera_separation_m: float = 0.005


def candidates(frame, near, far):
    """Locate H2 raw matches while retaining all original confidence and LR decisions."""
    result = np.zeros(frame["measurement_mask"].shape, bool)
    if not frame.get("settings", {}).get("wls_enabled", True):
        return result
    if "lr_error" not in frame or "wls_confidence" not in frame:
        return result
    xyz = reconstruction.motion_geometry(frame)
    h, w = result.shape
    x0, y0, x1, y1 = frame.get("object_region", [0, 0, 1, 1])
    result[int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))] = (
        True
    )
    disparity = frame["raw_disparity"]
    yy, xx = np.indices(result.shape)
    right_x = np.rint(xx - disparity).astype(int)
    left_support, right_support = rectification_support(frame["calibration"], (w, h))
    confidence = frame.get("settings", {}).get("wls_confidence", 128)
    result &= (
        ~frame["measurement_mask"]
        & frame["mask"]
        & (disparity > 0)
        & np.isfinite(xyz).all(axis=2)
        & (xyz[:, :, 2] >= near)
        & (xyz[:, :, 2] <= far)
        & (frame["lr_error"] <= frame.get("settings", {}).get("lr_max_diff", 1))
        & (frame["wls_confidence"] < confidence)
        & left_support
        & (right_x >= 0)
        & (right_x < w)
    )
    result &= right_support[yy, np.clip(right_x, 0, w - 1)]
    return result


def select_patch_evidence(payload, settings):
    """Apply recovery options to immutable patch scores for controlled offline comparisons."""
    rows, cols = payload["rows"], payload["cols"]
    accepted = payload["raw_score"] >= settings.minimum_ncc
    raw_passed = int(accepted.sum())
    if settings.require_uniqueness:
        accepted &= (
            payload["raw_score"] - payload["competitor"] >= settings.uniqueness_margin
        )
        accepted &= payload["cycle"]
    return (
        rows[accepted],
        cols[accepted],
        dict(
            h2_candidates=len(rows),
            patch_passed=raw_passed,
            unique_patch_passed=int(accepted.sum()),
        ),
    )


def stereo_evidence(frame, mask, settings):
    """Check actual image patches, alternative disparities, and a reverse best-match cycle."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return np.empty(0, int), np.empty(0, int), dict(h2_candidates=0, patch_passed=0)
    key = (settings.window, settings.minimum_std)
    cache = frame.setdefault("_scan_patch_cache", {})
    previous = cache.get(key)
    if (
        previous is not None
        and np.array_equal(previous["rows"], rows)
        and np.array_equal(previous["cols"], cols)
    ):
        return select_patch_evidence(previous, settings)
    left = cv2.cvtColor(frame["left"], cv2.COLOR_BGR2GRAY).astype(np.float32)
    right = cv2.cvtColor(frame["right"], cv2.COLOR_BGR2GRAY).astype(np.float32)
    radius = settings.window // 2
    shape = (settings.window, settings.window)
    mean_left, mean_right = cv2.blur(left, shape), cv2.blur(right, shape)
    variance_left = np.maximum(cv2.blur(left * left, shape) - mean_left**2, 0)
    variance_right = np.maximum(cv2.blur(right * right, shape) - mean_right**2, 0)
    rounded = np.rint(frame["raw_disparity"][rows, cols]).astype(int)
    raw_score = np.full(len(rows), -1, np.float32)
    competitor = raw_score.copy()
    right_best = np.full(left.shape, -1, np.float32)
    right_disparity = np.full(left.shape, -1, np.int16)
    minimum = max(1, frame["settings"].get("min_disparity", 0))
    maximum = frame["settings"].get("min_disparity", 0) + frame["settings"].get(
        "num_disparities", 96
    )
    for disparity in range(minimum, maximum):
        shifted = np.zeros_like(right)
        shifted[:, disparity:] = right[:, :-disparity]
        mr = np.zeros_like(right)
        vr = np.zeros_like(right)
        mr[:, disparity:] = mean_right[:, :-disparity]
        vr[:, disparity:] = variance_right[:, :-disparity]
        covariance = cv2.blur(left * shifted, shape) - mean_left * mr
        denominator = np.sqrt(variance_left * vr)
        score = covariance / np.maximum(denominator, 1e-6)
        valid = (variance_left >= settings.minimum_std**2) & (
            vr >= settings.minimum_std**2
        )
        valid[:radius] = False
        valid[-radius:] = False
        valid[:, : disparity + radius] = False
        valid[:, -radius:] = False
        score[~valid] = -1
        values = score[rows, cols]
        same = rounded == disparity
        raw_score[same] = values[same]
        away = np.abs(rounded - disparity) > 2
        competitor[away] = np.maximum(competitor[away], values[away])
        # Reverse scores come from the full image, not just the proposed candidate set.
        improved = score[:, disparity:] > right_best[:, :-disparity]
        right_best[:, :-disparity][improved] = score[:, disparity:][improved]
        right_disparity[:, :-disparity][improved] = disparity
    right_x = np.clip(cols - rounded, 0, right.shape[1] - 1)
    payload = dict(
        rows=rows,
        cols=cols,
        raw_score=raw_score,
        competitor=competitor,
        cycle=np.abs(right_disparity[rows, right_x] - rounded) <= 1,
    )
    cache[key] = payload
    return select_patch_evidence(payload, settings)


def photometric_support(source, target, rows, cols, relative, threshold):
    """Warp only observed raw-depth samples to verify a candidate against another RGB image."""
    accepted = np.zeros(len(rows), bool)
    gray = cv2.cvtColor(source["left"], cv2.COLOR_BGR2GRAY).astype(np.float32)
    other = cv2.cvtColor(target["left"], cv2.COLOR_BGR2GRAY).astype(np.float32)
    xyz = reconstruction.motion_geometry(source)
    matrix = rectified_camera_matrix(target["calibration"])
    dy, dx = np.meshgrid(
        np.array([-6, -3, 0, 3, 6]), np.array([-6, -3, 0, 3, 6]), indexing="ij"
    )
    for start in range(0, len(rows), 1024):
        end = min(start + 1024, len(rows))
        y = rows[start:end, None] + dy.ravel()
        x = cols[start:end, None] + dx.ravel()
        h, w = gray.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        samples = xyz[y, x]
        valid = (
            inside
            & np.isfinite(samples).all(axis=2)
            & (source["raw_disparity"][y, x] > 0)
            & (source["lr_error"][y, x] <= 1)
        )
        local = samples @ relative[:3, :3].T + relative[:3, 3]
        z = np.maximum(local[:, :, 2], 1e-6)
        u = (local[:, :, 0] * matrix[0, 0] / z + matrix[0, 2]).astype(np.float32)
        v = (local[:, :, 1] * matrix[1, 1] / z + matrix[1, 2]).astype(np.float32)
        valid &= (
            (local[:, :, 2] > 0)
            & (u >= 0)
            & (u < other.shape[1] - 1)
            & (v >= 0)
            & (v < other.shape[0] - 1)
        )
        sampled = cv2.remap(
            other, np.nan_to_num(u, nan=-1), np.nan_to_num(v, nan=-1), cv2.INTER_LINEAR
        )
        count = np.maximum(valid.sum(axis=1), 1)
        a, b = gray[y, x], sampled
        a = np.where(valid, a - (np.where(valid, a, 0).sum(axis=1) / count)[:, None], 0)
        b = np.where(valid, b - (np.where(valid, b, 0).sum(axis=1) / count)[:, None], 0)
        norm_a, norm_b = np.sum(a * a, axis=1), np.sum(b * b, axis=1)
        ncc = np.sum(a * b, axis=1) / np.sqrt(np.maximum(norm_a * norm_b, 1e-9))
        accepted[start:end] = (
            (count >= 20)
            & (norm_a / count >= 9)
            & (norm_b / count >= 9)
            & (ncc >= threshold)
        )
    return accepted


def approved_by_views(evidence, nodes, poses, separation):
    """Require two distinct original reliable views; recovered points cannot validate each other."""
    accepted = np.zeros(len(evidence), bool)
    for a, source in enumerate(nodes):
        for b, target in enumerate(nodes[:a]):
            if (
                np.linalg.norm(poses[source][:3, 3] - poses[target][:3, 3])
                >= separation
            ):
                accepted |= evidence[:, a] & evidence[:, b]
    return accepted


def recover(poses, frames, near, far, settings=None, checkpoint=None, progress=None):
    """Propose H2 observations only after patch checks and two base-depth/RGB confirmations."""
    settings = settings or RecoverySettings()
    nodes = list(poses)
    masks, details, provenance = {}, {}, {}
    for number, node in enumerate(nodes, 1):
        if checkpoint:
            checkpoint()
        frame = frames(node)
        rows, cols, statistics = stereo_evidence(
            frame, candidates(frame, near, far), settings
        )
        evidence = np.zeros((len(rows), len(nodes)), bool)
        local = reconstruction.motion_geometry(frame)[rows, cols]
        world = local @ poses[node][:3, :3].T + poses[node][:3, 3]
        for column, other in enumerate(nodes):
            if (
                other == node
                or np.linalg.norm(poses[node][:3, 3] - poses[other][:3, 3])
                < settings.minimum_camera_separation_m
            ):
                continue
            target = frames(other)
            ids, _, _ = scan_surface.surface_matches(world, poses[other], target)
            if not len(ids):
                continue
            relative = np.linalg.inv(poses[other]) @ poses[node]
            good = photometric_support(
                frame, target, rows[ids], cols[ids], relative, settings.cross_view_ncc
            )
            evidence[ids[good], column] = True
        approved = approved_by_views(
            evidence, nodes, poses, settings.minimum_camera_separation_m
        )
        mask = np.zeros(frame["measurement_mask"].shape, bool)
        mask[rows[approved], cols[approved]] = True
        masks[node] = mask
        statistics.update(
            recovered_points=int(approved.sum()),
            one_base_view=int(evidence.any(axis=1).sum()),
            two_base_views=int(approved.sum()),
        )
        details[node] = statistics
        provenance[node] = dict(
            rows=rows, cols=cols, evidence=evidence, approved=approved
        )
        if progress:
            progress(number, len(nodes))
    return masks, details, provenance
