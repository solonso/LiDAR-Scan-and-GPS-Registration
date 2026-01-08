import math
from pathlib import Path

import numpy as np
import open3d as o3d


class ScanResult:
    # 
    def __init__(self, path, time, point_cloud, num_points):
        self.path = path
        self.time = time
        self.point_cloud = point_cloud
        self.num_points = num_points


def read_pcd(path):
    #read ascii pcd (xyz)
    with path.open("r") as f:
        data_start = None
        for idx, line in enumerate(f):
            t = line.strip().lower()
            if t.startswith("data"):
                data_start = idx + 1   # first line with numbers
                break

    if data_start is None:
        raise ValueError("no DATA header in {}".format(path))

    data = np.loadtxt(path, skiprows=data_start, usecols=(0,1,2))
    data = np.atleast_2d(data)   # handle single row case

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(data[:, :3])
    return pcd


def enforce_planar(pcd):
    # set z = 0
    pts = np.asarray(pcd.points)
    if pts.size == 0:
        return
    pts[:, 2] = 0.0
    pcd.points = o3d.utility.Vector3dVector(pts)


def preprocess_scan(path, voxel_size=0.05, nb_neighbors=20, std_ratio=1.5):
    # main preprocessing
    pcd = read_pcd(path)
    if not pcd.has_points():
        return None

    enforce_planar(pcd)   # keep it 2d only

    # voxel filter
    if voxel_size > 0:
        d = pcd.voxel_down_sample(voxel_size)
        if len(d.points) >= 10:   # avoid empty cloud
            pcd = d

    if not pcd.has_points():
        return None

    # outlier removal
    n = len(pcd.points)
    k = min(nb_neighbors, max(n - 1, 1))   # clamp k
    if k >= 2:
        f, _ = pcd.remove_statistical_outlier(k, std_ratio)
        if f.has_points():
            pcd = f

    if not pcd.has_points():
        return None

    # final result
    return ScanResult(
        path=path,
        time=0.0,          # set externally
        point_cloud=pcd,
        num_points=len(pcd.points),
    )


def se2_to_matrix(x, y, theta):
    # build transform
    ct = math.cos(theta)
    st = math.sin(theta)

    m = np.eye(4, dtype=float)
    m[0,0] = ct
    m[0,1] = -st
    m[1,0] = st
    m[1,1] = ct
    m[0,3] = x
    m[1,3] = y
    return m


def matrix_to_se2(mat):
    # extract x y yaw
    th = math.atan2(mat[1,0], mat[0,0])
    return mat[0,3], mat[1,3], th


def apply_transform(pcd, mat):
    # apply transform to a copy
    newp = o3d.geometry.PointCloud(pcd)
    newp.transform(mat)
    return newp


def stack_point_clouds(pcs, colors=None):
    # merge multiple scans
    out = o3d.geometry.PointCloud()
    if not pcs:
        return out

    pts = [np.asarray(pc.points) for pc in pcs]
    P = np.vstack(pts)
    out.points = o3d.utility.Vector3dVector(P)

    # optional color stack
    if colors is not None:
        out.colors = o3d.utility.Vector3dVector(colors)

    return out