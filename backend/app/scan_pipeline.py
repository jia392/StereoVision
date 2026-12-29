"""Isolated CPU worker: calibrated rig SfM, stereo depth, and observed-surface TSDF."""

import json
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from .calibration import rectify, rectified_camera_matrix, rectification_support, validate
from .storage import read_image, save_image, write_json
from .scan_sfm import reconstruct
from .scan_depth import compute, corroborate, world_points

VOXEL_M = 0.001
TRUNCATION_VOXELS = 6.0
MINIMUM_WEIGHT = 3.0


def progress(message, done, total):
    """Publish actual stage counts for the parent process and browser polling."""
    # Windows readers or antivirus scanners may briefly hold the old progress file.
    for attempt in range(8):
        try:
            write_json(Path("progress.json"), dict(message=message, done=done, total=total))
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            time.sleep(min(0.025 * 2**attempt, 0.5))


def observed_mesh(volume, point_cloud):
    """Add only small measured TSDF faces next to the existing reliable surface.
    """
    import open3d as o3d

    mesh = volume.extract_triangle_mesh(weight_threshold=MINIMUM_WEIGHT).to_legacy()
    original = len(mesh.triangles)
    candidate = volume.extract_triangle_mesh(weight_threshold=MINIMUM_WEIGHT-1).to_legacy()
    vertices, triangles = np.asarray(candidate.vertices), np.asarray(candidate.triangles)
    if len(triangles):
        samples = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(vertices))
        distance = np.asarray(samples.compute_point_cloud_distance(point_cloud))
        centres = vertices[triangles].mean(axis=1)
        centre_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(centres))
        centre_distance = np.asarray(centre_cloud.compute_point_cloud_distance(point_cloud))
        edges = vertices[triangles] - vertices[np.roll(triangles, 1, axis=1)]
        supported = (distance[triangles] <= 1.5*VOXEL_M).all(axis=1)
        supported &= (centre_distance <= VOXEL_M) & (np.linalg.norm(edges, axis=2).max(axis=1) <= 2*VOXEL_M)
        candidate.triangles = o3d.utility.Vector3iVector(triangles[supported])
        candidate.remove_unreferenced_vertices()
        mesh += candidate
    mesh.remove_duplicated_vertices().remove_degenerate_triangles().remove_duplicated_triangles().remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh, dict(base_triangles=original, added_triangles=len(mesh.triangles)-original,
                      candidate_weight=MINIMUM_WEIGHT-1, vertex_support_radius_m=1.5*VOXEL_M,
                      centre_support_radius_m=VOXEL_M)


def run():
    """Read all original pairs, without importing any earlier poses or point clouds."""
    start = time.perf_counter()
    cv2.setNumThreads(4)
    specification = json.loads(Path("input.json").read_text(encoding="utf-8"))
    calibration = validate(specification["calibration"])
    width, height = calibration["image_size"]
    if calibration.get("rectified"):
        baseline = float(calibration["baseline_m"])
    else:
        baseline = float(np.linalg.norm(calibration["T"]))
    matrix = rectified_camera_matrix(calibration)
    intrinsic = dict(width=width, height=height,
                     params=[matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]])
    valid_left, valid_right = rectification_support(calibration, (width, height))
    candidates = specification["candidates"]
    for index, item in enumerate(candidates):
        progress(f"校正原始双目图像 {index + 1}/{len(candidates)}", index, len(candidates))
        left, right = [read_image(Path(item[key]).read_bytes()) for key in ("left", "right")]
        if left.shape != right.shape or list(left.shape[1::-1]) != [width, height]:
            raise ValueError(f"图片 {index + 1} 与任务标定分辨率不一致。")
        left, right, _ = rectify(left, right, calibration)
        for side, image in (("left", left), ("right", right)):
            save_image(Path(f"images/{side}/{index:04d}.png"), image)
    poses, sfm, metric_evidence = reconstruct(intrinsic, baseline, specification, progress)
    write_json(Path("poses.json"), dict(cameras=poses, sfm=sfm, intrinsic=intrinsic))
    frames = []
    reports = []
    for index, item in enumerate(candidates):
        progress(f"独立双目深度 {index + 1}/{len(candidates)}", index, len(candidates))
        left_name, right_name = f"left/{index:04d}.png", f"right/{index:04d}.png"
        report = dict(id=item["id"], index=index, registered=left_name in poses and right_name in poses)
        if not report["registered"]:
            report.update(status="rejected", reason="COLMAP 未将这一组双目图像定位到主模型；未强行连接独立视角组。")
            reports.append(report)
            continue
        left, right = [read_image(Path("images", name).read_bytes()) for name in (left_name, right_name)]
        depths, depth_info = compute(
            left, right, item["region"], intrinsic, baseline,
            specification["near"], specification["far"], poses[left_name]["depths"],
        )
        depths[0][~valid_left] = 0
        depths[1][~valid_right] = 0
        report.update(
            depth=depth_info, reprojection_median_px=poses[left_name]["reprojection_median_px"],
            observations=poses[left_name]["observations"],
        )
        frames.append(dict(index=index, id=item["id"], region=item["region"], depth=depths, images=[left, right],
                           poses=[np.array(poses[name]["pose"]) for name in (left_name, right_name)], report=report))
        reports.append(report)
    if len(frames) < 2:
        raise ValueError("主模型中不足两组可计算双目深度的图像，不能进行多视角融合。")
    from .scan_matching import audit_surfaces
    progress("检查融合前的双向表面对齐", 0, 1)
    audit_surfaces(frames, metric_evidence, intrinsic, baseline)
    for number, frame in enumerate(frames):
        progress(f"全局位姿下的多视角深度验证 {number + 1}/{len(frames)}", number, len(frames))
        references = [list(zip(other["depth"], other["poses"])) for other in frames if other is not frame]
        frame["confirmed"] = []
        counts = []
        for depth, pose in zip(frame["depth"], frame["poses"]):
            confirmed, count = corroborate(depth, pose, references, intrinsic, baseline)
            frame["confirmed"].append(confirmed)
            counts.append(count)
        frame["report"]["confirmed_points"] = sum(counts)
        frame["report"]["input_points"] = int(sum(np.count_nonzero(depth) for depth in frame["depth"]))
        np.savez_compressed(f"depth_{frame['index']:04d}.npz", left=frame["depth"][0], right=frame["depth"][1],
                            confirmed_left=frame["confirmed"][0], confirmed_right=frame["confirmed"][1])
        if max(counts) < 20:
            frame["report"].update(status="rejected", reason="已成功定位，但物体区域没有获得其他曝光视角支持的可靠双目深度。")
        else:
            frame["report"].update(status="accepted", reason=f"COLMAP 全局定位通过；双目观测中 {sum(counts):,} 点获得其他曝光支持。")
    write_json(Path("observations.json"), reports)
    progress("CPU TSDF 表面融合", 0, len(frames) * 2)
    import open3d as o3d

    volume = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,), (3,)), voxel_size=VOXEL_M,
        block_resolution=16, block_count=2000, device=o3d.core.Device("CPU:0"),
    )
    camera = o3d.core.Tensor(matrix, dtype=o3d.core.float64)
    for index, frame in enumerate(frames):
        for side in range(2):
            measured = frame["confirmed"][side]
            if np.count_nonzero(measured) < 20:
                continue
            depth = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(measured), dtype=o3d.core.float32))
            rgb = cv2.cvtColor(frame["images"][side], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            color = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(rgb), dtype=o3d.core.float32))
            extrinsic = o3d.core.Tensor(frame["poses"][side], dtype=o3d.core.float64)
            blocks = volume.compute_unique_block_coordinates(depth, camera, extrinsic, 1.0, specification["far"], TRUNCATION_VOXELS)
            volume.integrate(blocks, depth, color, camera, extrinsic, 1.0, specification["far"], TRUNCATION_VOXELS)
            progress(f"CPU TSDF 表面融合 {index * 2 + side + 1}/{len(frames) * 2}", index * 2 + side + 1, len(frames) * 2)
    progress("提取有观测支持的点云与 Marching Cubes 网格", 0, 1)
    point_cloud = volume.extract_point_cloud(weight_threshold=MINIMUM_WEIGHT).to_legacy()
    mesh, mesh_support = observed_mesh(volume, point_cloud)
    if not len(point_cloud.points) or not len(mesh.triangles):
        raise ValueError("可靠观测不足以提取 TSDF 表面；没有生成虚构网格。")
    o3d.io.write_point_cloud("cloud.ply", point_cloud)
    o3d.io.write_triangle_mesh("mesh.ply", mesh)
    # Per-view files contain measured points, not fabricated samples from the final mesh.
    for frame in frames:
        yy, xx, coordinates = world_points(frame["confirmed"][0], intrinsic, frame["poses"][0])
        local = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coordinates))
        local.colors = o3d.utility.Vector3dVector(frame["images"][0][yy, xx, ::-1].astype(float) / 255)
        o3d.io.write_point_cloud(f"view_{frame['index']:04d}.ply", local)
        frame["report"]["view_file"] = f"view_{frame['index']:04d}.ply"
        frame["report"]["view_points"] = len(coordinates)
    clusters, sizes, areas = mesh.cluster_connected_triangles()
    boundary = np.asarray(mesh.get_non_manifold_edges(allow_boundary_edges=False))
    result = dict(
        algorithm="COLMAP calibrated rig SfM + global BA + stereo + TSDF / Marching Cubes",
        sfm=sfm, candidates=reports, point_count=len(point_cloud.points),
        mesh_vertices=len(mesh.vertices), mesh_triangles=len(mesh.triangles),
        mesh_support=mesh_support,
        voxel_m=VOXEL_M, truncation_m=VOXEL_M * TRUNCATION_VOXELS, minimum_weight=MINIMUM_WEIGHT,
        metric_extent_m=point_cloud.get_axis_aligned_bounding_box().get_extent().tolist(),
        triangle_components=len(sizes), boundary_edges=len(boundary),
        foreground_support="another exposure's measured depth inside its object selection",
        foreground_margin_px=4,
        elapsed_s=time.perf_counter() - start,
    )
    write_json(Path("result.json"), result)
    progress("重建完成", len(candidates), len(candidates))


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        write_json(Path("error.json"), dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        raise
