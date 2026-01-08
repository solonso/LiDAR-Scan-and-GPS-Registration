import numpy as np
import open3d as o3d
import pandas as pd
from pathlib import Path

import gnss
from dataio import (
    ensure_output_dir,
    list_pcd_files,
    load_fix_dataframe,
    pcd_time_seconds_from_stem,
)
from lidar import (
    ScanResult,
    matrix_to_se2,
    preprocess_scan,
    se2_to_matrix,
)
from plots import plot_metric_series, plot_xy_path, plot_two_paths


def wrap_angle(angle):
    # wrap to [-pi, pi]
    return (angle + np.pi) % (2 * np.pi) - np.pi


class PipelineResult:
    # small holder for pipeline outputs
    def __init__(
        self,
        mode,
        num_scans,
        accepted_icp,
        median_rmse,
        mean_rmse,
        map_points,
        trajectory_xy,
        output_paths=None,
        icp_metrics=None,
    ):
        self.mode = mode
        self.num_scans = num_scans
        self.accepted_icp = accepted_icp
        self.median_rmse = median_rmse
        self.mean_rmse = mean_rmse
        self.map_points = map_points
        self.trajectory_xy = trajectory_xy
        self.output_paths = output_paths if output_paths is not None else {}
        self.icp_metrics = icp_metrics


def _load_gnss_enu(dataset_root, outputs_dir):
    # load cached gnss or compute enu
    gnss_csv = outputs_dir / "gnss_enu.csv"
    if gnss_csv.exists():
        return pd.read_csv(gnss_csv)

    fix_df = load_fix_dataframe(dataset_root / "fix.csv")
    enu_df = gnss.geodetic_to_enu(fix_df)
    gnss.save_gnss_enu(enu_df, gnss_csv)
    return enu_df


def _match_gnss_position(gnss_df, t_query, interpolate):
    # gps position only (x,y)
    times = gnss_df["t"].to_numpy(dtype=np.float64)
    ex = gnss_df["ex"].to_numpy(dtype=np.float64)
    ey = gnss_df["ey"].to_numpy(dtype=np.float64)

    if interpolate:
        x = gnss.interpolate_series(times, ex, np.array([t_query]))[0]
        y = gnss.interpolate_series(times, ey, np.array([t_query]))[0]
        return float(x), float(y)

    idx = gnss.nearest_indices(times, np.array([t_query]))[0]
    return float(ex[idx]), float(ey[idx])


def _match_gnss_pose(gnss_df, t_query, interpolate):
    # legacy: full pose with heading
    times = gnss_df["t"].to_numpy(dtype=np.float64)
    ex = gnss_df["ex"].to_numpy(dtype=np.float64)
    ey = gnss_df["ey"].to_numpy(dtype=np.float64)
    heading = gnss_df["heading"].to_numpy(dtype=np.float64)

    heading_unwrapped = np.unwrap(heading)

    if interpolate:
        x = gnss.interpolate_series(times, ex, np.array([t_query]))[0]
        y = gnss.interpolate_series(times, ey, np.array([t_query]))[0]
        theta_unwrapped = gnss.interpolate_series(
            times, heading_unwrapped, np.array([t_query])
        )[0]
        theta = float(wrap_angle(theta_unwrapped))
        return float(x), float(y), theta

    idx = gnss.nearest_indices(times, np.array([t_query]))[0]
    return float(ex[idx]), float(ey[idx]), float(heading[idx])


def _preprocess_all_scans(pcd_files, voxel_size):
    # preprocess all pcd files
    processed = []
    dropped = 0
    for path in pcd_files:
        scan = preprocess_scan(path, voxel_size=voxel_size)
        if scan is None:
            dropped += 1
            continue
        processed.append(scan)
    return processed, dropped


def _transform_points_numpy(points, mat):
    # apply 4x4 to xyz
    homog = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=points.dtype)], axis=1
    )
    transformed = (mat @ homog.T).T[:, :3]
    return transformed


def _load_scans_and_gps_positions(
    dataset_root,
    outputs_root,
    voxel_size,
    use_interpolation,
):
    # load scans and gps x,y
    gnss_df = _load_gnss_enu(dataset_root, outputs_root)
    pcd_files = list_pcd_files(dataset_root / "pcd")

    entries = []
    dropped = 0

    for path in pcd_files:
        scan = preprocess_scan(path, voxel_size=voxel_size)
        if scan is None:
            dropped += 1
            print("[preprocess] Dropping empty scan {}".format(path.name))
            continue

        scan.time = pcd_time_seconds_from_stem(path.stem)
        pos = _match_gnss_position(gnss_df, scan.time, interpolate=use_interpolation)
        entries.append((scan, pos))

    return gnss_df, entries, dropped


def _load_scans_and_poses(
    dataset_root,
    outputs_root,
    voxel_size,
    use_interpolation,
):
    # legacy: load scans and full pose
    gnss_df = _load_gnss_enu(dataset_root, outputs_root)
    pcd_files = list_pcd_files(dataset_root / "pcd")

    entries = []
    dropped = 0

    for path in pcd_files:
        scan = preprocess_scan(path, voxel_size=voxel_size)
        if scan is None:
            dropped += 1
            print("[preprocess] Dropping empty scan {}".format(path.name))
            continue

        scan.time = pcd_time_seconds_from_stem(path.stem)
        pose = _match_gnss_pose(gnss_df, scan.time, interpolate=use_interpolation)
        entries.append((scan, pose))

    return gnss_df, entries, dropped


def run_gps_only_pipeline(
    dataset_root,
    outputs_dir,
    use_interpolation,
    voxel_size=0.05,
    color=(0.4, 0.6, 0.85),
):
    dataset_root = Path(dataset_root)
    outputs_dir = ensure_output_dir(outputs_dir)

    gnss_df, entries, dropped = _load_scans_and_poses(
        dataset_root,
        outputs_dir,
        voxel_size=voxel_size,
        use_interpolation=use_interpolation,
    )

    matched = 0
    transformed_pcs = []
    trajectory = []

    for scan, pose in entries:
        x, y, theta = pose
        mat = se2_to_matrix(x, y, theta)
        pts = np.asarray(scan.point_cloud.points)
        tpts = _transform_points_numpy(pts, mat)
        transformed_pcs.append(tpts)
        trajectory.append([x, y])
        matched += 1

    if not transformed_pcs:
        raise RuntimeError("No scans available after preprocessing.")

    combined_points = np.vstack(transformed_pcs)
    colors = np.tile(np.array(color, dtype=np.float64), (combined_points.shape[0], 1))

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(combined_points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    xyz_path = outputs_dir / "parkolo1_final_gpsonly.xyz"
    ply_path = outputs_dir / "parkolo1_final_gpsonly.ply"

    o3d.io.write_point_cloud(str(ply_path), cloud, print_progress=False)
    np.savetxt(xyz_path, combined_points, fmt="%.6f")

    traj_xy = np.array(trajectory, dtype=np.float64)

    plot_name = (
        outputs_dir / ("traj_gps_only_interp.png" if use_interpolation else "traj_gps_only_nn.png")
    )
    plot_title = (
        "GPS-only trajectory (interpolated)"
        if use_interpolation
        else "GPS-only trajectory (nearest)"
    )
    plot_xy_path(traj_xy, plot_name, plot_title)

    output_paths = {
        "xyz": xyz_path,
        "ply": ply_path,
        "traj_plot": plot_name,
    }

    print(
        "[gps-only] Matched {} scans, dropped {} during I/O/filtering.".format(
            matched, dropped
        )
    )

    return PipelineResult(
        mode="gps_only_{}".format("interp" if use_interpolation else "nn"),
        num_scans=matched,
        accepted_icp=0,
        median_rmse=None,
        mean_rmse=None,
        map_points=combined_points.shape[0],
        trajectory_xy=traj_xy,
        output_paths=output_paths,
        icp_metrics=None,
    )


def _relative_transform(prev_pose, curr_pose):
    # pose difference
    t_prev = se2_to_matrix(*prev_pose)
    t_curr = se2_to_matrix(*curr_pose)
    delta = np.linalg.inv(t_prev) @ t_curr
    dx, dy, dtheta = matrix_to_se2(delta)
    return se2_to_matrix(dx, dy, dtheta)


def _ensure_planar_transform(mat):
    # keep se2 part only
    dx, dy, dtheta = matrix_to_se2(mat)
    return se2_to_matrix(dx, dy, dtheta)


def _estimate_initial_rotation_from_gps(gps_positions, window=5):
    # estimate first yaw from gps path
    if len(gps_positions) < 2:
        return 0.0

    hd = []
    for i in range(len(gps_positions) - 1):
        dx = gps_positions[i + 1][0] - gps_positions[i][0]
        dy = gps_positions[i + 1][1] - gps_positions[i][1]
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            hd.append(np.arctan2(dy, dx))

    if not hd:
        return 0.0

    hw = np.unwrap(hd)

    if len(hw) >= window:
        recent = hw[-window:]
        cs = np.sum(np.cos(recent))
        ss = np.sum(np.sin(recent))
        smoothed = np.arctan2(ss, cs)
    else:
        cs = np.sum(np.cos(hw))
        ss = np.sum(np.sin(hw))
        smoothed = np.arctan2(ss, cs)

    return float(wrap_angle(smoothed))


def run_gps_position_icp_rotation_pipeline(
    dataset_root,
    outputs_dir,
    use_interpolation,
    voxel_size=0.05,
    max_correspondence_distance=0.5,
    max_iterations=40,
    min_fitness=0.5,
    max_rmse=0.15,
    min_icp_translation=0.01,
    max_icp_rotation=0.5,
    large_rotation_threshold=0.05,
    high_rmse_threshold=0.12,
):
    # gps gives position, icp refines yaw
    from matplotlib import cm

    dataset_root = Path(dataset_root)
    outputs_dir = ensure_output_dir(outputs_dir)

    gnss_df, entries, dropped = _load_scans_and_gps_positions(
        dataset_root,
        outputs_dir,
        voxel_size=voxel_size,
        use_interpolation=use_interpolation,
    )

    if not entries:
        raise RuntimeError("No scans available for ICP pipeline.")

    print("[gps-icp] Loaded {} scans, dropped {} during preprocessing.".format(
        len(entries), dropped
    ))

    color_map = cm.get_cmap("viridis", len(entries))

    transformed_arrays = []
    color_arrays = []
    trajectory_xy = []
    metrics_rows = []
    global_transforms = []
    accepted_icp = 0

    gps_positions = [pos for _, pos in entries]

    first_scan, first_gps = entries[0]
    initial_theta = _estimate_initial_rotation_from_gps(
        gps_positions[:min(10, len(gps_positions))]
    )

    first_pose = (first_gps[0], first_gps[1], initial_theta)
    global_T = se2_to_matrix(*first_pose)
    global_transforms.append(global_T)
    trajectory_xy.append([first_gps[0], first_gps[1]])

    pts0 = np.asarray(first_scan.point_cloud.points)
    transformed_arrays.append(_transform_points_numpy(pts0, global_T))
    c0 = np.tile(np.array(color_map(0)[:3]).reshape(1, 3), (pts0.shape[0], 1))
    color_arrays.append(c0)

    metrics_rows.append(
        {
            "i": 0,
            "fitness": np.nan,
            "rmse": np.nan,
            "accepted": 1,
            "icp_dx": np.nan,
            "icp_dy": np.nan,
            "icp_dtheta": np.nan,
            "gps_x": first_gps[0],
            "gps_y": first_gps[1],
        }
    )

    prev_point_cloud = first_scan.point_cloud
    prev_theta = initial_theta

    for idx in range(1, len(entries)):
        scan, gps_pos = entries[idx]
        gps_x, gps_y = gps_pos

        prev_gps_x, prev_gps_y = gps_positions[idx - 1]
        gps_dx = gps_x - prev_gps_x
        gps_dy = gps_y - prev_gps_y
        gps_dist = np.sqrt(gps_dx ** 2 + gps_dy ** 2)

        init_guess = se2_to_matrix(gps_dx, gps_dy, 0.0)

        try:
            result = o3d.pipelines.registration.registration_icp(
                scan.point_cloud,
                prev_point_cloud,
                max_correspondence_distance,
                init_guess,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    max_iteration=max_iterations
                ),
            )
            delta_mat = _ensure_planar_transform(result.transformation)
            fitness = float(result.fitness)
            rmse = float(result.inlier_rmse)

            icp_dx, icp_dy, icp_dtheta = matrix_to_se2(delta_mat)
            icp_trans = np.sqrt(icp_dx ** 2 + icp_dy ** 2)
            icp_rot_abs = abs(icp_dtheta)

            translation_valid = icp_trans >= min_icp_translation
            rotation_valid = icp_rot_abs <= max_icp_rotation
            fitness_valid = fitness >= min_fitness
            rmse_valid = rmse <= max_rmse

            translation_consistent = (
                abs(icp_trans - gps_dist) < 0.5 or gps_dist < 0.1
            )

            large_rot_high_rmse = (
                icp_rot_abs > large_rotation_threshold
                and rmse > high_rmse_threshold
            )

            accepted = (
                fitness_valid
                and rmse_valid
                and translation_valid
                and rotation_valid
                and translation_consistent
                and not large_rot_high_rmse
            )

        except RuntimeError as e:
            print("[gps-icp] ICP failed at scan {}: {}".format(idx, e))
            icp_dx, icp_dy, icp_dtheta = gps_dx, gps_dy, 0.0
            fitness = float("nan")
            rmse = float("nan")
            accepted = 0

        if accepted:
            accepted_icp += 1
            new_theta = wrap_angle(prev_theta + icp_dtheta)
        else:
            if gps_dist > 0.05:
                gps_heading = np.arctan2(gps_dy, gps_dx)
                new_theta = wrap_angle(0.7 * prev_theta + 0.3 * gps_heading)
            else:
                new_theta = prev_theta

        global_T = se2_to_matrix(gps_x, gps_y, new_theta)
        global_transforms.append(global_T)

        pts = np.asarray(scan.point_cloud.points)
        transformed_arrays.append(_transform_points_numpy(pts, global_T))

        col = np.tile(
            np.array(color_map(idx)[:3]).reshape(1, 3),
            (pts.shape[0], 1),
        )
        color_arrays.append(col)

        prev_point_cloud = scan.point_cloud
        prev_theta = new_theta
        trajectory_xy.append([gps_x, gps_y])

        metrics_rows.append(
            {
                "i": idx,
                "fitness": fitness if accepted else np.nan,
                "rmse": rmse if accepted else np.nan,
                "accepted": int(accepted),
                "icp_dx": icp_dx if accepted else np.nan,
                "icp_dy": icp_dy if accepted else np.nan,
                "icp_dtheta": icp_dtheta if accepted else np.nan,
                "gps_x": gps_x,
                "gps_y": gps_y,
                "gps_distance": gps_dist,
            }
        )

    combined_points = np.vstack(transformed_arrays)
    combined_colors = np.vstack(color_arrays)

    map_cloud = o3d.geometry.PointCloud()
    map_cloud.points = o3d.utility.Vector3dVector(combined_points)
    map_cloud.colors = o3d.utility.Vector3dVector(combined_colors)

    print("[filtering] Initial map points: {}".format(len(map_cloud.points)))

    if len(trajectory_xy) > 1:
        traj_points = np.array(trajectory_xy)
        traj_cloud = o3d.geometry.PointCloud()
        traj_cloud.points = o3d.utility.Vector3dVector(
            np.hstack([traj_points, np.zeros((len(traj_points), 1))])
        )

        dist_traj = np.asarray(map_cloud.compute_point_cloud_distance(traj_cloud))
        far_mask = dist_traj > 0.4
        map_cloud = map_cloud.select_by_index(np.where(far_mask)[0])
        print("[filtering] After trajectory exclusion: {} points".format(
            len(map_cloud.points)
        ))

    map_cloud_filtered, inlier_idx = map_cloud.remove_statistical_outlier(
        nb_neighbors=30,
        std_ratio=1.5,
    )
    print("[filtering] After statistical outlier removal: {} points".format(
        len(map_cloud_filtered.points)
    ))

    map_cloud_filtered, inlier_idx2 = map_cloud_filtered.remove_radius_outlier(
        nb_points=5,
        radius=0.3,
    )
    print("[filtering] After radius outlier removal: {} points".format(
        len(map_cloud_filtered.points)
    ))

    if len(map_cloud_filtered.points) > 50:
        map_cloud_filtered, _ = map_cloud_filtered.remove_statistical_outlier(
            nb_neighbors=20,
            std_ratio=1.2,
        )
        print("[filtering] After final statistical pass: {} points".format(
            len(map_cloud_filtered.points)
        ))

    xyz_path = outputs_dir / "parkolo1_final_gps_icp.xyz"
    ply_path = outputs_dir / "parkolo1_final_gps_icp_colored.ply"
    traj_path = outputs_dir / "parkolo1_trajectory.ply"

    o3d.io.write_point_cloud(str(ply_path), map_cloud_filtered, print_progress=False)

    filtered_points = np.asarray(map_cloud_filtered.points)
    np.savetxt(xyz_path, filtered_points, fmt="%.6f")

    traj_array = np.array(trajectory_xy)
    zeros = np.zeros((len(trajectory_xy), 1))
    traj_pts = np.hstack([traj_array, zeros])

    line_idx = [[i, i + 1] for i in range(len(traj_pts) - 1)]
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(traj_pts)
    line_set.lines = o3d.utility.Vector2iVector(line_idx)
    o3d.io.write_line_set(str(traj_path), line_set)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = outputs_dir / "icp_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    traj_plot_path = outputs_dir / "traj_gps_icp.png"
    plot_xy_path(
        np.array(trajectory_xy),
        traj_plot_path,
        "GPS Position + ICP Rotation trajectory",
    )
    plot_metric_series(metrics_df, "fitness", outputs_dir / "icp_fitness.png", "Fitness")
    plot_metric_series(metrics_df, "rmse", outputs_dir / "icp_rmse.png", "RMSE [m]")

    print(
        "[gps-icp] Processed {} scans (dropped {}). Accepted {} ICP steps out of {}.".format(
            len(entries), dropped, accepted_icp, len(entries) - 1
        )
    )

    accepted_mask = metrics_df["accepted"] == 1
    if accepted_mask.any():
        median_rmse = metrics_df.loc[accepted_mask, "rmse"].median()
        mean_rmse = metrics_df.loc[accepted_mask, "rmse"].mean()
    else:
        median_rmse = float("nan")
        mean_rmse = float("nan")

    print(
        "[gps-icp] Total steps: {}, Accepted: {}, Acceptance rate: {:.1f}%, Median RMSE: {:.4f} m".format(
            len(entries) - 1,
            accepted_icp,
            100.0 * accepted_icp / (len(entries) - 1),
            median_rmse,
        )
    )

    output_paths = {
        "xyz": xyz_path,
        "ply": ply_path,
        "trajectory": traj_path,
        "metrics": metrics_path,
    }

    return PipelineResult(
        mode="gps_position_icp_rotation_{}".format(
            "interp" if use_interpolation else "nn"
        ),
        num_scans=len(entries),
        accepted_icp=accepted_icp,
        median_rmse=median_rmse,
        mean_rmse=mean_rmse,
        map_points=len(filtered_points),
        trajectory_xy=np.array(trajectory_xy),
        output_paths=output_paths,
        icp_metrics=metrics_df,
    )


def run_icp_pipeline(
    dataset_root,
    outputs_dir,
    use_interpolation,
    voxel_size=0.05,
    max_correspondence_distance=0.5,
    max_iterations=40,
    min_fitness=0.35,
    max_rmse=0.25,
):
    # legacy icp-only pipeline
    from matplotlib import cm

    dataset_root = Path(dataset_root)
    outputs_dir = ensure_output_dir(outputs_dir)

    gnss_df, entries, dropped = _load_scans_and_poses(
        dataset_root,
        outputs_dir,
        voxel_size=voxel_size,
        use_interpolation=use_interpolation,
    )

    if not entries:
        raise RuntimeError("No scans available for ICP pipeline.")

    color_map = cm.get_cmap("viridis", len(entries))

    transformed_arrays = []
    color_arrays = []
    trajectory_xy = []
    metrics_rows = []
    global_transforms = []
    accepted_icp = 0

    first_pose = entries[0][1]
    global_T = se2_to_matrix(*first_pose)
    global_transforms.append(global_T)

    metrics_rows.append({"i": 0, "fitness": np.nan, "rmse": np.nan, "accepted": 1})
    trajectory_xy.append([global_T[0, 3], global_T[1, 3]])

    pts0 = np.asarray(entries[0][0].point_cloud.points)
    transformed_arrays.append(_transform_points_numpy(pts0, global_T))
    c0 = np.tile(np.array(color_map(0)[:3]).reshape(1, 3), (pts0.shape[0], 1))
    color_arrays.append(c0)

    prev_point_cloud = entries[0][0].point_cloud
    prev_pose = first_pose

    for idx in range(1, len(entries)):
        scan, pose = entries[idx]
        delta_guess = _relative_transform(prev_pose, pose)

        try:
            result = o3d.pipelines.registration.registration_icp(
                scan.point_cloud,
                prev_point_cloud,
                max_correspondence_distance,
                delta_guess,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    max_iteration=max_iterations
                ),
            )
            delta_mat = _ensure_planar_transform(result.transformation)
            fitness = float(result.fitness)
            rmse = float(result.inlier_rmse)
            accepted = int(fitness >= min_fitness and rmse <= max_rmse)
        except RuntimeError:
            delta_mat = delta_guess
            fitness = float("nan")
            rmse = float("nan")
            accepted = 0

        if not accepted:
            delta_mat = delta_guess
        else:
            accepted_icp += 1

        global_T = global_transforms[-1] @ delta_mat
        global_transforms.append(global_T)

        pts = np.asarray(scan.point_cloud.points)
        transformed_arrays.append(_transform_points_numpy(pts, global_T))
        col = np.tile(
            np.array(color_map(idx)[:3]).reshape(1, 3),
            (pts.shape[0], 1),
        )
        color_arrays.append(col)

        prev_point_cloud = scan.point_cloud
        prev_pose = pose
        trajectory_xy.append([global_T[0, 3], global_T[1, 3]])

        metrics_rows.append(
            {"i": idx, "fitness": fitness, "rmse": rmse, "accepted": accepted}
        )

    combined_points = np.vstack(transformed_arrays)
    combined_colors = np.vstack(color_arrays)

    map_cloud = o3d.geometry.PointCloud()
    map_cloud.points = o3d.utility.Vector3dVector(combined_points)
    map_cloud.colors = o3d.utility.Vector3dVector(combined_colors)

    xyz_path = outputs_dir / "parkolo1_final_icp.xyz"
    ply_path = outputs_dir / "parkolo1_final_icp_colored.ply"
    traj_path = outputs_dir / "parkolo1_trajectory.ply"

    o3d.io.write_point_cloud(str(ply_path), map_cloud, print_progress=False)
    np.savetxt(xyz_path, combined_points, fmt="%.6f")

    traj_array = np.array(trajectory_xy)
    zeros = np.zeros((len(trajectory_xy), 1))
    traj_pts = np.hstack([traj_array, zeros])

    line_idx = [[i, i + 1] for i in range(len(traj_pts) - 1)]
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(traj_pts)
    line_set.lines = o3d.utility.Vector2iVector(line_idx)
    o3d.io.write_line_set(str(traj_path), line_set)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = outputs_dir / "icp_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    traj_plot_path = outputs_dir / "traj_gps_icp.png"
    plot_xy_path(
        np.array(trajectory_xy),
        traj_plot_path,
        "GPS + ICP trajectory",
    )
    plot_metric_series(metrics_df, "fitness", outputs_dir / "icp_fitness.png", "Fitness")
    plot_metric_series(metrics_df, "rmse", outputs_dir / "icp_rmse.png", "RMSE [m]")

    print(
        "[icp] Processed {} scans (dropped {}). Accepted {} ICP steps.".format(
            len(entries), dropped, accepted_icp
        )
    )

    accepted_mask = metrics_df["accepted"] == 1
    if accepted_mask.any():
        median_rmse = metrics_df.loc[accepted_mask, "rmse"].median()
        mean_rmse = metrics_df.loc[accepted_mask, "rmse"].mean()
    else:
        median_rmse = float("nan")
        mean_rmse = float("nan")

    print(
        "[icp] Total steps: {}, Accepted: {}, Median RMSE: {:.4f} m".format(
            len(entries) - 1,
            accepted_icp,
            median_rmse,
        )
    )

    output_paths = {
        "xyz": xyz_path,
        "ply": ply_path,
        "trajectory": traj_path,
        "metrics": metrics_path,
    }

    return PipelineResult(
        mode="icp_{}".format("interp" if use_interpolation else "nn"),
        num_scans=len(entries),
        accepted_icp=accepted_icp,
        median_rmse=median_rmse,
        mean_rmse=mean_rmse,
        map_points=combined_points.shape[0],
        trajectory_xy=np.array(trajectory_xy),
        output_paths=output_paths,
        icp_metrics=metrics_df,
    )
