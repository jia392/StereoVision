"""Build optional photo-textured scan meshes with Open3D's reconstruction and UV tools."""

import time
import zipfile
import json
from pathlib import Path

import numpy as np

from . import calibration, cloud, reconstruction
from .stereo import MatchSettings, process
from .storage import path, read_image, write_json


def depth_frame(task, view):
    """Read saved raw-stereo geometry; older captures can use the unchanged stereo processor."""
    run = task.get("batch", {}).get("run_id")
    folder = path("scans/" + task["id"] + "/runs/" + str(run) + "/" + view["id"])
    if (folder / "metric.npz").is_file():
        with np.load(folder / "metric.npz", allow_pickle=False) as arrays:
            frame = {key: arrays[key].copy() for key in arrays.files}
        frame["left"] = read_image((folder / "left.png").read_bytes())
    else:
        candidates = {entry["id"]: entry for entry in task.get("candidates", [])}
        candidate = candidates.get(view.get("candidate_id", view["id"]), view)
        source = candidate.get("source_frame_id") or view.get("frame_id")
        folder = (
            path("frames/" + source)
            if source
            else path("scans/" + task["id"] + "/candidates/" + candidate["id"])
        )
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        images = [
            read_image((folder / name).read_bytes())
            for name in ("raw_left.png", "raw_right.png")
        ]
        settings = reconstruction.scan_settings(
            MatchSettings(**meta.get("settings", {})), task["calibration"], task["near"]
        )
        frame = process(*images, task["calibration"], settings)
    frame.update(
        calibration=task["calibration"],
        settings={"min_depth": task["near"], "max_depth": task["far"]},
    )
    return frame


def object_surface(task, points):
    """Reconstruct the dominant observed object without changing the saved fused cloud."""
    lib = cloud.o3d()
    if len(points.points) < 1000:
        raise ValueError("融合点不足 1000 个，暂时无法生成可靠的表面模型。")
    labels = np.asarray(points.cluster_dbscan(eps=0.015, min_points=8))
    valid = labels[labels >= 0]
    if not len(valid):
        raise ValueError("未找到连续的主体点群，请先检查融合点云和物体选框。")
    label = int(np.bincount(valid).argmax())
    selected = points.select_by_index(np.flatnonzero(labels == label).tolist())
    if len(selected.points) < 1000:
        raise ValueError("主体连续点不足 1000 个，请补充重叠视角后再生成模型。")
    # TSDF first consolidates independent depth observations instead of meshing WLS noise directly.
    volume = lib.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.003,
        sdf_trunc=0.012,
        color_type=lib.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    low, high = selected.get_min_bound() - 0.005, selected.get_max_bound() + 0.005
    k = calibration.rectified_camera_matrix(task["calibration"])
    for view in task["views"]:
        frame = depth_frame(task, view)
        xyz = reconstruction.motion_geometry(frame)
        h, w = xyz.shape[:2]
        x0, y0, x1, y1 = view.get("region", [0, 0, 1, 1])
        rectangle = np.zeros((h, w), dtype=bool)
        rectangle[
            int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))
        ] = True
        pose = np.asarray(view["pose"])
        world = xyz @ pose[:3, :3].T + pose[:3, 3]
        valid = frame["measurement_mask"] & rectangle & np.isfinite(xyz).all(axis=2)
        valid &= ((world >= low) & (world <= high)).all(axis=2)
        depth = np.where(valid, xyz[:, :, 2], 0).astype(np.float32)
        color = np.ascontiguousarray(frame["left"][:, :, ::-1])
        rgbd = lib.geometry.RGBDImage.create_from_color_and_depth(
            lib.geometry.Image(color),
            lib.geometry.Image(depth),
            depth_scale=1,
            depth_trunc=task["far"],
            convert_rgb_to_intensity=False,
        )
        intrinsic = lib.camera.PinholeCameraIntrinsic(
            w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        )
        volume.integrate(rgbd, intrinsic, np.linalg.inv(pose))
    measured = volume.extract_triangle_mesh()
    if len(measured.vertices) < 1000:
        raise ValueError("可靠深度的连续表面不足，请补充视角后再生成纹理模型。")
    measured.compute_vertex_normals()
    stable = lib.geometry.PointCloud()
    stable.points, stable.normals = measured.vertices, measured.vertex_normals
    # Poisson completes gaps in the TSDF surface; it is an inferred model, not new measured depth.
    mesh, density = lib.geometry.TriangleMesh.create_from_point_cloud_poisson(
        stable, depth=7, n_threads=2
    )
    # Unsupported extrapolation is removed only from this optional inferred surface.
    mesh.remove_vertices_by_mask(np.asarray(density) < np.quantile(density, 0.03))
    mesh = mesh.crop(measured.get_axis_aligned_bounding_box())
    mesh.remove_duplicated_vertices().remove_duplicated_triangles().remove_degenerate_triangles()
    mesh.remove_non_manifold_edges().remove_unreferenced_vertices()
    if not len(mesh.triangles):
        raise ValueError("未生成有效三角面，请检查主体点云是否覆盖多个表面。")
    # Photo detail lives in the UV atlas, so unnecessary Poisson triangles only slow down unfolding.
    if len(mesh.triangles) > 20000:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=20000)
    # A short Taubin pass reduces sampling noise without the strong shrinkage of Laplacian smoothing.
    mesh = mesh.filter_smooth_taubin(number_of_iterations=2)
    # UVAtlas requires manifold connectivity; Poisson/cropping can leave touching fragments.
    components, counts, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(components) != int(np.argmax(counts)))
    mesh.remove_unreferenced_vertices()
    for _ in range(5):
        bad = np.asarray(mesh.get_non_manifold_vertices(), dtype=int)
        if not len(bad):
            break
        remove = np.zeros(len(mesh.vertices), dtype=bool)
        remove[bad] = True
        mesh.remove_vertices_by_mask(remove)
        mesh.remove_non_manifold_edges().remove_unreferenced_vertices()
    if not mesh.is_vertex_manifold() or not mesh.is_edge_manifold():
        raise ValueError("表面连接仍不稳定，暂时无法展开照片纹理；原点云已保留。")
    mesh.compute_vertex_normals()
    return mesh, len(selected.points)


def calibrated_images(task):
    """Load accepted rectified photos and adjust copied intrinsics for object-only crops."""
    lib = cloud.o3d()
    images, intrinsics, extrinsics = [], [], []
    candidates = {entry["id"]: entry for entry in task.get("candidates", [])}
    for view in task["views"]:
        candidate = candidates.get(view.get("candidate_id", view["id"]), view)
        if candidate.get("source_frame_id") or view.get("frame_id"):
            folder = path(
                "frames/" + (candidate.get("source_frame_id") or view["frame_id"])
            )
        else:
            folder = path("scans/" + task["id"] + "/candidates/" + candidate["id"])
        raw = [
            read_image((folder / name).read_bytes())
            for name in ("raw_left.png", "raw_right.png")
        ]
        left, _, _ = calibration.rectify(*raw, task["calibration"])
        h, w = left.shape[:2]
        x0, y0, x1, y1 = view.get("region", [0, 0, 1, 1])
        x0, y0 = max(0, int(x0 * w)), max(0, int(y0 * h))
        x1, y1 = min(w, int(np.ceil(x1 * w))), min(h, int(np.ceil(y1 * h)))
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        rgb = np.ascontiguousarray(left[y0:y1, x0:x1, ::-1])
        k = calibration.rectified_camera_matrix(task["calibration"]).copy()
        k[0, 2] -= x0
        k[1, 2] -= y0
        images.append(lib.t.geometry.Image(lib.core.Tensor(rgb)))
        intrinsics.append(lib.core.Tensor(k, dtype=lib.core.Dtype.Float64))
        extrinsics.append(
            lib.core.Tensor(np.linalg.inv(view["pose"]), dtype=lib.core.Dtype.Float64)
        )
    if len(images) < 2:
        raise ValueError("至少需要两个有效视角及其原始照片才能生成照片纹理。")
    return images, intrinsics, extrinsics


def build(task, destination, texture_size=1024):
    """Save a separate OBJ/MTL/PNG model and ZIP using the accepted scan poses and original photos."""
    started = time.perf_counter()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    lib = cloud.o3d()
    fused = lib.io.read_point_cloud(str(path("scans/" + task["id"] + "/fused.ply")))
    mesh, selected = object_surface(task, fused)
    tensor_mesh = lib.t.geometry.TriangleMesh.from_legacy(mesh)
    tensor_mesh.compute_uvatlas(
        size=texture_size, gutter=4, parallel_partitions=2, nthreads=2
    )
    images, intrinsics, extrinsics = calibrated_images(task)
    # Open3D handles camera projection, mesh visibility and overlapping photo blending.
    albedo = tensor_mesh.project_images_to_albedo(
        images, intrinsics, extrinsics, texture_size
    )
    pixels = albedo.as_tensor().numpy()
    if pixels.dtype != np.uint8:
        pixels = np.clip(pixels * 255, 0, 255).astype(np.uint8)
    # Open3D projects atlas rows from the top; standard OBJ/Three.js UV sampling starts at the bottom.
    pixels = np.ascontiguousarray(pixels[::-1])
    mesh.triangle_uvs = lib.utility.Vector2dVector(
        tensor_mesh.triangle.texture_uvs.numpy().reshape(-1, 2)
    )
    mesh.triangle_material_ids = lib.utility.IntVector(
        np.zeros(len(mesh.triangles), dtype=np.int32)
    )
    mesh.textures = [lib.geometry.Image(np.ascontiguousarray(pixels))]
    if not lib.io.write_triangle_mesh(
        str(destination / "model.obj"), mesh, write_vertex_colors=False
    ):
        raise ValueError("纹理模型写入失败，原始点云和图像已保留。")
    required = [
        destination / name for name in ("model.obj", "model.mtl", "model_0.png")
    ]
    if not all(file.is_file() for file in required):
        raise ValueError("模型材质或纹理未完整生成，请重新尝试。")
    with zipfile.ZipFile(
        destination / "model.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for file in required:
            archive.write(file, arcname=file.name)
    info = dict(
        vertices=len(mesh.vertices),
        triangles=len(mesh.triangles),
        source_points=len(fused.points),
        depth_views=len(task["views"]),
        surface_method="TSDF + Poisson",
        object_points=selected,
        photos=len(images),
        texture_size=texture_size,
        elapsed_s=round(time.perf_counter() - started, 2),
    )
    write_json(destination / "model.json", info)
    return info
