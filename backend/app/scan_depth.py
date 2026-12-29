"""Scan-only calibrated stereo observations; never changes the live stereo pipeline."""

import cv2
import numpy as np


def disparity_range(observations, region, intrinsic, baseline, near, far, width):
    """Bound scan stereo by verified object tracks, without changing live settings."""
    x0, y0, x1, y1 = region
    rows = np.asarray(observations, dtype=float)
    if len(rows):
        h = intrinsic["height"]
        selected = rows[(rows[:, 0] >= x0 * width) & (rows[:, 0] <= x1 * width)
                        & (rows[:, 1] >= y0 * h) & (rows[:, 1] <= y1 * h), 2]
        physical_near = intrinsic["params"][0]*baseline/(width-32)
        selected = selected[(selected > physical_near) & (selected <= far)]
    else:
        selected = np.empty(0)
    focal = intrinsic["params"][0]
    if len(selected) >= 8:
        low, high = np.quantile(focal*baseline/selected, [.01, .99])
        # An eight-pixel guard covers depth uncertainty without the old 35%
        # near-distance expansion that needlessly removed the left image border.
        minimum = max(0, int(np.floor((low-8)/16))*16)
        maximum = min(width-32, int(np.ceil((high+8)/16))*16)
        # Only a validated object reconstruction can extend the near limit;
        # feature preparation (no SfM tracks) retains the original task limits.
        near = min(near, max(focal*baseline/(width-32), float(focal*baseline/(high+8))))
        far = min(far, float(focal*baseline/max(low-8, 1e-6)))
    else:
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
    valid_l &= (zl >= lo) & (zl <= far)
    valid_r &= (zr >= lo) & (zr <= far)
    x0, y0, x1, y1 = region
    object_l = (xx >= x0 * w) & (xx < x1 * w) & (yy >= y0 * h) & (yy < y1 * h)
    # Right pixels must project inside the saved left-image selection, not a guessed shifted box.
    object_r = (xl >= x0 * w) & (xl < x1 * w) & (yy >= y0 * h) & (yy < y1 * h)
    depths = [np.where(valid_l & object_l, zl, 0).astype(np.float32),
              np.where(valid_r & object_r, zr, 0).astype(np.float32)]
    return depths, dict(
        min_disparity=minimum, num_disparities=count, search_near_m=lo, search_far_m=hi,
        effective_min_depth_m=lo,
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
    """Keep measured depths supported by either eye of another exposure.

    Neighbour evidence must contain at least two consistent samples and pass
    reverse projection. Source depths are retained unchanged, never filled.
    """
    yy, xx, points = world_points(depth, intrinsic, pose)
    keep = np.zeros(len(points), dtype=bool)
    fx, fy, cx, cy = intrinsic["params"]
    h, w = depth.shape
    source_z = depth[yy, xx]
    source_tolerance = np.maximum(.002, source_z**2/(fx*baseline))
    offsets = [(0, 0)] + [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy]
    # Each reference group is one different exposure; the source stereo partner
    # is deliberately excluded by the caller and cannot self-confirm a point.
    for exposure in references:
        for eye, (target_depth, target_pose) in enumerate(exposure):
            active = np.flatnonzero(~keep)
            if not len(active):
                break
            projected = points[active] @ target_pose[:3, :3].T + target_pose[:3, 3]
            z = projected[:, 2]
            uf = projected[:, 0]*fx/np.maximum(z, 1e-6)+cx
            vf = projected[:, 1]*fy/np.maximum(z, 1e-6)+cy
            u, v = np.rint(uf).astype(int), np.rint(vf).astype(int)
            tolerance = np.maximum(.002, z*z/(fx*baseline))
            reverse = pose @ np.linalg.inv(target_pose)
            votes = np.zeros(len(active), np.uint8)
            for dx, dy in offsets:
                x, y = u+dx, v+dy
                valid = (z>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
                valid &= (x-uf)**2+(y-vf)**2 <= 1.25**2
                indices = np.flatnonzero(valid & ~keep[active])
                measured = target_depth[y[indices], x[indices]]
                good = (measured>0)&(np.abs(measured-z[indices])<=tolerance[indices])
                indices, measured = indices[good], measured[good]
                if eye == 0 and dx == 0 and dy == 0:
                    # Preserve the existing left-centre acceptance exactly.
                    # Additional reverse checks apply only to newly admitted evidence.
                    keep[active[indices]] = True
                    continue
                camera = np.column_stack([(x[indices]-cx)*measured/fx, (y[indices]-cy)*measured/fy, measured])
                back = camera @ reverse[:3,:3].T + reverse[:3,3]
                ids = active[indices]
                error = ((back[:,0]*fx/back[:,2]+cx-xx[ids])**2
                         +(back[:,1]*fy/back[:,2]+cy-yy[ids])**2)
                good = (back[:,2]>0)&(error<=1.25**2)&(np.abs(back[:,2]-source_z[ids])<=source_tolerance[ids])
                if dx == 0 and dy == 0:
                    keep[ids[good]] = True
                else:
                    votes[indices[good]] += 1
            keep[active[votes>=2]] = True
        if keep.all():
            break
    output = np.zeros_like(depth)
    output[yy[keep], xx[keep]] = depth[yy[keep], xx[keep]]
    return output, int(keep.sum())
