"""CPU COLMAP rig SfM with calibrated metric scale and global bundle adjustment."""

from pathlib import Path
import numpy as np


def reconstruct(intrinsic, baseline, specification, progress):
    """Estimate every rig exposure together, keeping intrinsics and sensor poses fixed.

    The worker owns its working directory. Relative ASCII paths avoid the native
    Windows COLMAP library's limitation with Unicode absolute filenames.
    """
    import pycolmap as pc

    database = "sfm/database.db"
    images = "images"
    Path("sfm").mkdir(exist_ok=True)
    progress("COLMAP CPU 特征提取", 0, 1)
    extraction = pc.FeatureExtractionOptions(num_threads=4, use_gpu=False, max_image_size=1600)
    pc.extract_features(
        database, images, camera_mode=pc.CameraMode.PER_FOLDER,
        camera_model="PINHOLE", extraction_options=extraction, device=pc.Device.cpu,
    )
    cameras = []
    for side, reference in (("left", True), ("right", False)):
        camera = pc.Camera(
            model="PINHOLE", width=intrinsic["width"], height=intrinsic["height"],
            params=intrinsic["params"],
        )
        config = pc.RigConfigCamera(ref_sensor=reference, image_prefix=side + "/", camera=camera)
        if not reference:
            config.cam_from_rig = pc.Rigid3d(pc.Rotation3d(), [-baseline, 0, 0])
        cameras.append(config)
    with pc.Database.open(database) as db:
        pc.apply_rig_config([pc.RigConfig(cameras=cameras)], db)
    progress("COLMAP CPU 图像匹配与几何验证", 0, 1)
    pc.match_exhaustive(
        database, matching_options=pc.FeatureMatchingOptions(num_threads=4, use_gpu=False),
        device=pc.Device.cpu,
    )
    from .scan_matching import verify_database
    evidence = verify_database(database, intrinsic, baseline, specification["near"], specification["far"],
                               [item["region"] for item in specification["candidates"]], progress)
    progress("COLMAP 固定双目基线定位与全局 BA", 0, 1)
    options = pc.IncrementalPipelineOptions(
        num_threads=4, random_seed=0, ba_refine_focal_length=False,
        ba_refine_principal_point=False, ba_refine_extra_params=False,
        ba_refine_sensor_from_rig=False,
    )
    Path("sfm/sparse").mkdir(exist_ok=True)
    from .scan_matching import initialize_rig
    model, components = initialize_rig(database, evidence)
    Path("sfm/metric_initial").mkdir(exist_ok=True)
    model.write("sfm/metric_initial")
    # Metric stereo has already provided observable rig poses. Initialize native
    # COLMAP triangulation from those poses rather than re-estimating a weak
    # cross-face bridge with appearance-only incremental PnP.
    options.fix_existing_frames = True
    pc.triangulate_points(model, database, images, "sfm/sparse", options=options)
    before = model.compute_mean_reprojection_error()
    adjustment = pc.BundleAdjustmentOptions(
        refine_focal_length=False, refine_principal_point=False, refine_extra_params=False,
        refine_sensor_from_rig=False, use_gpu=False,
    )
    adjustment.solver_options.num_threads = 4
    pc.bundle_adjustment(model, adjustment)
    Path("sfm/refined").mkdir(exist_ok=True)
    model.write("sfm/refined")
    rows = {}
    # Choose the first registered left camera as the metric reference frame.
    # This is a rigid coordinate change, with no alteration of scale or geometry.
    reference = min((im for im in model.images.values() if im.name.startswith("left/")), key=lambda im: im.name)
    reference_pose = np.vstack([reference.cam_from_world().matrix(), [0, 0, 0, 1]])
    world_from_reference = np.linalg.inv(reference_pose)
    for image in model.images.values():
        errors = []
        depths = []
        pose = image.cam_from_world().matrix()
        camera = model.cameras[image.camera_id]
        for observation in image.points2D:
            if not observation.has_point3D():
                continue
            point = model.points3D[observation.point3D_id].xyz
            transformed = pose[:, :3] @ point + pose[:, 3]
            if transformed[2] <= 0:
                continue
            predicted = camera.img_from_cam(transformed)
            errors.append(float(np.linalg.norm(predicted - observation.xy)))
            depths.append([*observation.xy.tolist(), float(transformed[2])])
        rows[image.name] = dict(
            pose=(np.vstack([pose, [0, 0, 0, 1]]) @ world_from_reference).tolist(),
            observations=len(errors), reprojection_median_px=float(np.median(errors)) if errors else None,
            depths=depths,
        )
    stats = dict(
        library="pycolmap " + pc.__version__, cuda=bool(pc.has_cuda),
        registered_images=model.num_reg_images(), sparse_points=model.num_points3D(),
        reprojection_before_ba_px=before,
        reprojection_after_ba_px=model.compute_mean_reprojection_error(),
        components=components,
        intrinsics_fixed=True, sensor_pose_fixed=True, baseline_m=baseline,
        initialization="verified stereo metric graph",
    )
    from .scan_matching import audit
    progress("BA 后独立双目几何验收", 0, 1)
    checks = audit(rows, evidence, intrinsic, baseline)
    stats["metric_verified_edges"] = sum(row["passed"] for row in checks)
    stats["metric_warning_edges"] = sum(not row["passed"] for row in checks)
    stats["out_of_ba_observations"] = sum(row["out_of_ba"] for row in checks if row["passed"])
    return rows, stats, evidence
