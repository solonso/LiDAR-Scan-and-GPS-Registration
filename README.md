# 2D LiDAR Scan Registration

This project merges multiple 2D LiDAR scans into a single point cloud map by combining GPS position data with scan-to-scan alignment using Iterative Closest Point (ICP).

![Trajectory Visualization](outputs/traj.gif)

## The Problem

A vehicle with a 2D LiDAR and GPS sensor moves through an environment, capturing scans at different positions. To create a map, we need to:
1. Know where each scan was taken (position)
2. Know how each scan is oriented (rotation)
3. Transform all scans into one coordinate system
4. Combine them into a single map

GPS gives us position but its heading (rotation) is noisy. ICP can estimate rotation between scans but needs good initial alignment.

## The Solution

**Decouple position and rotation:**
- Use GPS for absolute position (x, y) - it's reliable
- Use ICP for relative rotation between scans - it's more stable than GPS heading
- Filter ICP results carefully to reject bad matches

## How It Works

### Step 1: Load and Prepare Data

**GPS Data (`fix.csv`):**
- Contains latitude, longitude, altitude, and timestamps
- Converted from geographic coordinates (lat/lon) to local East-North-Up (ENU) coordinates
- First GPS point becomes the origin (0, 0, 0)
- All other positions are relative to this origin in meters

**LiDAR Scans (`pcd/*.pcd`):**
- Each file is named with a timestamp (concatenation of seconds and nanoseconds)
- Each scan contains 2D points (x, y, z=0) representing obstacles detected by the LiDAR
- Preprocessed: downsampled (voxel grid), outliers removed, z-coordinates forced to 0

### Step 2: Match Scans to GPS Positions

For each LiDAR scan:
- Extract timestamp from filename
- Find corresponding GPS position at that time
- If interpolation is enabled, estimate GPS position between measurements
- Result: each scan now has an associated GPS position (x, y)

### Step 3: Process Scans Sequentially

For each scan (starting from the second one):

**3a. Get GPS Position**
- Current scan's GPS position: `(gps_x, gps_y)`
- Previous scan's GPS position: `(prev_gps_x, prev_gps_y)`
- GPS movement: `gps_dx = gps_x - prev_gps_x`, `gps_dy = gps_y - prev_gps_y`

**3b. Run ICP Alignment**
- Compare current scan with previous scan
- ICP finds the best rotation and translation to align them
- Returns: rotation angle `dtheta`, translation `(dx, dy)`, and quality metrics

**3c. Filter ICP Results**
ICP result is accepted only if ALL of these are true:
- Fitness >= 0.5 (how well scans match)
- RMSE <= 0.15 m (alignment error)
- Translation >= 0.01 m (meaningful movement detected)
- Rotation <= 0.5 rad (reasonable rotation, ~29°)
- Translation consistent with GPS movement (within 0.5 m)
- NOT (large rotation > 0.03 rad AND high RMSE > 0.10 m) - rejects suspicious cases

**3d. Build Global Pose**
- If ICP accepted:
  - Position: use GPS `(gps_x, gps_y)` (absolute)
  - Rotation: use previous rotation + ICP rotation `theta = prev_theta + dtheta`
- If ICP rejected:
  - Position: use GPS `(gps_x, gps_y)` (absolute)
  - Rotation: estimate from GPS trajectory direction (smoothed)

**3e. Transform Scan to Global Frame**
- Apply rotation and translation to all points in the scan
- Add transformed points to the global map

### Step 4: Filter the Final Map

After all scans are transformed, remove noise:

1. **Trajectory exclusion**: Remove points within 0.4 m of the vehicle path (self-reflections)
2. **Statistical outlier removal**: Remove points that are far from their neighbors (first pass)
3. **Radius outlier removal**: Remove isolated points with few neighbors within 0.3 m
4. **Statistical outlier removal**: Second pass with stricter parameters

### Step 5: Save Results

The pipeline generates the following output files:

- `parkolo1_final_gps_icp.xyz`: Final merged point cloud in plain text format (x y z)
- `parkolo1_final_gps_icp_colored.ply`: Colored point cloud in PLY format
- `parkolo1_trajectory.ply`: Vehicle trajectory visualization
- `icp_metrics.csv`: Detailed metrics for each scan (fitness, RMSE, accepted/rejected)
- `traj_gps_icp.png`: Trajectory plot showing GPS and ICP-corrected paths
- `icp_fitness.png`, `icp_rmse.png`: Quality metrics over time
- `gps_traj.png`, `icp_traj.png`: Combined trajectory visualizations
- `traj.gif`: Animated visualization of metrics and trajectories

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Dependencies

- `numpy`: Numerical operations and array processing
- `pandas`: Data handling and CSV processing
- `open3d`: Point cloud processing and ICP algorithm
- `matplotlib`: Plotting and visualization
- `pyproj`: GPS coordinate conversion (WGS84 to ENU)

## Usage

Run the pipeline with the following command:

```bash
PYTHONPATH=src python src/main.py \
    --dataset-root parkolo1 \
    --outputs outputs \
    --interp_gnss 1 \
    --large_rotation_threshold 0.03 \
    --high_rmse_threshold 0.10
```

### Command-Line Parameters

- `--dataset-root`: Directory containing `fix.csv` and `pcd/` folder
- `--outputs`: Where to save results
- `--interp_gnss`: 1 to interpolate GPS positions, 0 to use nearest
- `--voxel_size`: Point cloud downsampling size in meters (default: 0.05)
- `--min_fitness`: Minimum ICP fitness to accept (default: 0.5)
- `--max_rmse`: Maximum ICP RMSE to accept in meters (default: 0.15)
- `--large_rotation_threshold`: Rotation threshold for filter in radians (default: 0.04)
- `--high_rmse_threshold`: RMSE threshold for filter in meters (default: 0.11)

## Results

Results for the `parkolo1` dataset using thresholds of 0.03 rad / 0.10 m:

- **Total scans processed**: 484
- **ICP steps accepted**: 437 (90.5% acceptance rate)
- **Median RMSE**: 0.0739 m
- **Mean RMSE**: 0.0771 m
- **Final map points**: 66,212

## Project Structure

```
project_root/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── src/                         # Source code
│   ├── main.py                  # Entry point - parses arguments and runs pipeline
│   ├── pipelines.py             # Main pipeline logic (GPS+ICP fusion)
│   ├── dataio.py                # File I/O (load CSV, list PCD files, parse timestamps)
│   ├── gnss.py                  # GPS coordinate conversion (lat/lon → ENU)
│   ├── lidar.py                 # LiDAR scan preprocessing (read PCD, downsample, filter)
│   ├── plots.py                 # Visualization (trajectory plots, metric plots)
│   └── __init__.py              # Package initialization
├── parkolo1/                    # Input dataset
│   ├── fix.csv                  # GPS measurements (latitude, longitude, timestamps)
│   └── pcd/                     # LiDAR scans (484 .pcd files, timestamps in filenames)
│       ├── 1760697799187421577.pcd
│       ├── 1760697799308838558.pcd
│       └── ... (482 more files)
├── outputs/                     # Generated outputs (created when running)
│   ├── parkolo1_final_gps_icp.xyz           # Final merged point cloud (plain text)
│   ├── parkolo1_final_gps_icp_colored.ply  # Colored point cloud (PLY format)
│   ├── parkolo1_trajectory.ply              # Vehicle trajectory visualization
│   ├── traj_gps_icp.png                    # Trajectory plot
│   ├── icp_metrics.csv                     # Detailed ICP metrics per scan
│   ├── icp_fitness.png                     # ICP fitness over time
│   ├── icp_rmse.png                        # ICP RMSE over time
│   ├── gps_traj.png                        # Combined GPS trajectory visualization
│   ├── icp_traj.png                        # Combined ICP trajectory visualization
│   └── traj.gif                            # Animated visualization
└── meshlab_outputs/             # Visualization screenshots from MeshLab
    ├── parkolo1_final_gps_icp_xyz.png      # .xyz map visualization
    ├── parkolo1_traj_final_gps_icp_colored.png  # Colored map with trajectory
    └── gps_only.png                         # GPS-only visualization
```

## Code Structure

The codebase is organized into modular components:

- **`main.py`**: Entry point that parses command-line arguments and orchestrates the pipeline execution
- **`pipelines.py`**: Core algorithm implementing GPS+ICP fusion, result filtering, and map assembly
- **`dataio.py`**: File I/O operations including CSV reading, PCD file listing, and timestamp parsing
- **`gnss.py`**: GPS coordinate conversion from WGS84 (lat/lon) to local ENU (East-North-Up) frame
- **`lidar.py`**: LiDAR scan preprocessing including PCD file reading, voxel downsampling, and outlier removal
- **`plots.py`**: Visualization generation for trajectory plots and ICP quality metrics

## Key Design Decisions

1. **GPS for position, ICP for rotation**: Leverages reliable GPS position data while using ICP to correct noisy GPS heading estimates
2. **Strict ICP filtering**: Multiple validation criteria ensure only high-quality scan alignments are incorporated into the map
3. **Large rotation + high RMSE filter**: Detects and rejects suspicious cases where ICP produces large rotations with poor alignment quality
4. **GPS trajectory fallback**: When ICP alignment fails, rotation is estimated from the GPS movement direction using trajectory smoothing
5. **Multi-stage map filtering**: Sequential filtering stages remove vehicle self-reflections and statistical outliers to produce a clean final map

## Output Files Explained

- **`.xyz` file**: Plain text format with one point per line in the format `x y z`
- **`.ply` file**: Binary PLY format with color information, viewable in MeshLab, CloudCompare, or other point cloud viewers
- **`trajectory.ply`**: Line segments connecting vehicle positions, visualizing the complete path taken during data collection
- **`icp_metrics.csv`**: Tabular data containing for each scan: ICP acceptance status, fitness score, RMSE, and rotation angle
