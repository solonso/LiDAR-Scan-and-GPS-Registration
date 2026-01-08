from pathlib import Path
import argparse

from pipelines import run_gps_position_icp_rotation_pipeline


def parse_args():
    # cli options
    parser = argparse.ArgumentParser(
        description="run GPS position + ICP rotation pipeline"
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("parkolo1"),
        help="dataset directory with fix.csv and pcd/",
    )

    parser.add_argument(
        "--outputs",
        type=Path,
        default=Path("outputs"),
        help="output directory",
    )

    parser.add_argument(
        "--interp_gnss",
        type=int,
        choices=[0, 1],
        default=1,
        help="1 = interpolate GNSS",
    )

    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.05,
        help="voxel size [m]",
    )

    parser.add_argument(
        "--max_correspondence_distance",
        type=float,
        default=0.5,
        help="ICP max correspondence dist [m]",
    )

    parser.add_argument(
        "--max_iterations",
        type=int,
        default=40,
        help="max ICP iters",
    )

    parser.add_argument(
        "--min_fitness",
        type=float,
        default=0.5,
        help="min ICP fitness",
    )

    parser.add_argument(
        "--max_rmse",
        type=float,
        default=0.15,
        help="max ICP RMSE [m]",
    )

    parser.add_argument(
        "--min_icp_translation",
        type=float,
        default=0.01,
        help="min ICP translation [m]",
    )

    parser.add_argument(
        "--max_icp_rotation",
        type=float,
        default=0.5,
        help="max ICP rotation [rad]",
    )

    parser.add_argument(
        "--large_rotation_threshold",
        type=float,
        default=0.04,
        help="large rot threshold [rad]",
    )

    parser.add_argument(
        "--high_rmse_threshold",
        type=float,
        default=0.11,
        help="high rmse threshold [m]",
    )

    return parser.parse_args()


def main():
    # entry
    args = parse_args()

    outputs = args.outputs
    outputs.mkdir(parents=True, exist_ok=True)

    interp = bool(args.interp_gnss)

    result = run_gps_position_icp_rotation_pipeline(
        args.dataset_root,
        outputs,
        use_interpolation=interp,
        voxel_size=args.voxel_size,
        max_correspondence_distance=args.max_correspondence_distance,
        max_iterations=args.max_iterations,
        min_fitness=args.min_fitness,
        max_rmse=args.max_rmse,
        min_icp_translation=args.min_icp_translation,
        max_icp_rotation=args.max_icp_rotation,
        large_rotation_threshold=args.large_rotation_threshold,
        high_rmse_threshold=args.high_rmse_threshold,
    )

    print(
        "[pipeline] mode={} scans={} map_points={}".format(
            result.mode, result.num_scans, result.map_points
        )
    )

    if result.icp_metrics is not None:
        print(
            "[pipeline] accepted_icp={} median_rmse={:.4f} mean_rmse={:.4f}".format(
                result.accepted_icp,
                result.median_rmse,
                result.mean_rmse,
            )
        )


if __name__ == "__main__":
    main()
