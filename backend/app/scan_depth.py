"""Scan-only calibrated stereo observations; never changes the live stereo pipeline."""

import cv2
import numpy as np


def disparity_range(observations, region, intrinsic, baseline, near, far, width):
    """Use object SfM tracks to bound stereo search, retaining the task's metric limits."""
    x0, y0, x1, y1 = region
    rows = np.asarray(observations, dtype=float)
    if len(rows):
        h = intrinsic["height"]
        selected = rows[(rows[:, 0] >= x0 * width) & (rows[:, 0] <= x1 * width)
                        & (rows[:, 1] >= y0 * h) & (rows[:, 1] <= y1 * h), 2]
        selected = selected[(selected >= near) & (selected <= far)]
    else:
        selected = np.empty(0)
    if len(selected) >= 8:
        low, high = np.quantile(selected, [0.02, 0.98])
        near = max(near, float(low * 0.65))
        far = min(far, float(high * 1.4))
    focal = intrinsic["params"][0]
    minimum = max(0, int(np.floor((focal * baseline / far - 8) / 16)) * 16)
    maximum = min(width - 32, int(np.ceil((focal * baseline / near + 8) / 16)) * 16)
    count = max(16, int(np.ceil((maximum - minimum) / 16)) * 16)
    count = min(count, (width - minimum - 16) // 16 * 16)
    if count < 16:
        raise ValueError("当前图像与任务距离无法形成有效的双目视差范围。")
    return minimum, count, near, far


def compute(left, right, region, intrinsic, baseline, near, far, observations):
    """Compute raw SGBM in both directions and retain genuine LR-consistent estimates.

    WLS propagation is not used here. TSDF combines measured depth observations
    later, after independently estimated global camera poses are available.
    """
    h, w = left.shape[:2]
    minimum, count, lo, hi = disparity_range(observations, region, intrinsic, baseline, near, far, w)
    matcher = cv2.StereoSGBM_create(
        minDisparity=minimum, numDisparities=count, blockSize=5,
        P1=8 * 25, P2=32 * 25, disp12MaxDiff=1, preFilterCap=31,
        uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    reverse = cv2.ximgproc.createRightMatcher(matcher)
    gray_l, gray_r = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (left, right))
    dl = matcher.compute(gray_l, gray_r).astype(np.float32) / 16
    dr = reverse.compute(gray_r, gray_l).astype(np.float32) / 16
    yy, xx = np.indices((h, w))
    xr = np.rint(xx - dl).astype(int)
    xl = np.rint(xx - dr).astype(int)
    base_l = (dl > max(minimum, 0)) & (xr >= 0) & (xr < w)
    # OpenCV encodes an invalid right match as (right_min_disparity - 1).
    base_r = (dr > reverse.getMinDisparity() - 1) & (dr < -max(minimum, 0)) & (xl >= 0) & (xl < w)
    valid_l = base_l & base_r[yy, np.clip(xr, 0, w - 1)]
    valid_r = base_r & base_l[yy, np.clip(xl, 0, w - 1)]
    valid_l &= np.abs(dl + dr[yy, np.clip(xr, 0, w - 1)]) <= 1
    valid_r &= np.abs(dr + dl[yy, np.clip(xl, 0, w - 1)]) <= 1
    scale = intrinsic["params"][0] * baseline
    zl = scale / np.maximum(dl, 1e-6)
    zr = scale / np.maximum(-dr, 1e-6)
    valid_l &= (zl >= near) & (zl <= far)
    valid_r &= (zr >= near) & (zr <= far)
    x0, y0, x1, y1 = region
    object_l = (xx >= x0 * w) & (xx < x1 * w) & (yy >= y0 * h) & (yy < y1 * h)
    # Right pixels must project inside the saved left-image selection, not a guessed shifted box.
    object_r = (xl >= x0 * w) & (xl < x1 * w) & (yy >= y0 * h) & (yy < y1 * h)
    depths = [np.where(valid_l & object_l, zl, 0).astype(np.float32),
              np.where(valid_r & object_r, zr, 0).astype(np.float32)]
    return depths, dict(
        min_disparity=minimum, num_disparities=count, search_near_m=lo, search_far_m=hi,
        raw_lr_left=int(valid_l.sum()), raw_lr_right=int(valid_r.sum()),
        object_left=int(np.count_nonzero(depths[0])), object_right=int(np.count_nonzero(depths[1])),
    )


def world_points(depth, intrinsic, pose):
    """Backproject only measured pixels into the metric COLMAP world frame."""
    yy, xx = np.nonzero(depth > 0)
    z = depth[yy, xx]
    fx, fy, cx, cy = intrinsic["params"]
    camera = np.column_stack([(xx - cx) * z / fx, (yy - cy) * z / fy, z])
    return yy, xx, (camera - pose[:3, 3]) @ pose[:3, :3]


def corroborate(depth, pose, references, intrinsic, baseline):
    """Require measured depth support inside another exposure's saved object region."""
    yy, xx, points = world_points(depth, intrinsic, pose)
    support = np.zeros(len(points), dtype=np.uint8)
    fx, fy, cx, cy = intrinsic["params"]
    h, w = depth.shape
    for target_depth, target_pose, region in references:
        projected = points @ target_pose[:3, :3].T + target_pose[:3, 3]
        z = projected[:, 2]
        u = np.rint(projected[:, 0] * fx / np.maximum(z, 1e-6) + cx).astype(int)
        v = np.rint(projected[:, 1] * fy / np.maximum(z, 1e-6) + cy).astype(int)
        inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        indices = np.flatnonzero(inside)
        x0, y0, x1, y1 = region
        # Check the supporting observation's region, rather than imposing a global
        # visual hull: manual rectangles need not contain hidden surfaces in every view.
        selected = (u[indices] >= x0 * w - 4) & (u[indices] < x1 * w + 4)
        selected &= (v[indices] >= y0 * h - 4) & (v[indices] < y1 * h + 4)
        measured = target_depth[v[indices], u[indices]]
        # One disparity pixel bounds stereo uncertainty; a second exposure must agree.
        tolerance = np.maximum(0.002, 1.0 * z[indices] ** 2 / (fx * baseline))
        agreed = selected & (measured > 0) & (np.abs(z[indices] - measured) <= tolerance)
        support[indices[agreed]] += 1
    output = np.zeros_like(depth)
    keep = support >= 1
    output[yy[keep], xx[keep]] = depth[yy[keep], xx[keep]]
    return output, int(keep.sum())
