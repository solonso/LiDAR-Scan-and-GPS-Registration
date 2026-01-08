import math
from pathlib import Path

import numpy as np
import pandas as pd
from dataio import ensure_output_dir

try:
    import pyproj
except ImportError as exc:
    raise ImportError("pyproj is required for ENU conversion") from exc


class GnssPose:
    
    def __init__(self, time, ex, ey, heading):
        self.time = time
        self.ex = ex
        self.ey = ey
        self.heading = heading


def _ecef_transformer():
    # geodetic to ecef
    return pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)


def _ecef_to_enu_matrix(lat0, lon0):
    # rotation matrix
    lat = math.radians(lat0)
    lon = math.radians(lon0)

    s_lat = math.sin(lat)
    c_lat = math.cos(lat)
    s_lon = math.sin(lon)
    c_lon = math.cos(lon)

    rot = np.array(
        [
            [-s_lon,          c_lon,          0.0],
            [-s_lat * c_lon, -s_lat * s_lon,  c_lat],
            [c_lat * c_lon,   c_lat * s_lon,  s_lat],
        ],
        dtype=np.float64,
    )
    return rot


def estimate_heading(ex, ey):
    #Estimating heading
    n = len(ex)
    if n == 0:
        return np.array([])

    dx = np.roll(ex, -1) - ex      # forward diff
    dy = np.roll(ey, -1) - ey

    if n > 1:
        dx[-1] = dx[-2]            # last one copied
        dy[-1] = dy[-2]

    h = np.arctan2(dy, dx)
    h = np.unwrap(h)               # remove jumps

    hs = (
        pd.Series(h)
        .rolling(window=5, center=True, min_periods=1)
        .median()
        .to_numpy()
    )  # small smoothing

    hs = ((hs + np.pi) % (2*np.pi)) - np.pi   # wrap back
    return hs


def geodetic_to_enu(df):
    # checking columns
    req = [
        "header_stamp_secs",
        "header_stamp_nsecs",
        "latitude",
        "longitude",
        "altitude",
        "t",
    ]
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError("Missing columns: " + str(miss))

    df = df.sort_values("t", kind="stable").reset_index(drop=True)  # sorted by time

    lat0 = float(df.loc[0, "latitude"])
    lon0 = float(df.loc[0, "longitude"])
    h0   = float(df.loc[0, "altitude"])   # reference

    tr = _ecef_transformer()

    lon = df["longitude"].to_numpy(dtype=np.float64)
    lat = df["latitude"].to_numpy(dtype=np.float64)
    alt = df["altitude"].to_numpy(dtype=np.float64)

    x, y, z = tr.transform(lon, lat, alt)  # to ecef

    x0, y0, z0 = tr.transform(np.array([lon0]), np.array([lat0]), np.array([h0]))

    dx = x - x0[0]
    dy = y - y0[0]
    dz = z - z0[0]     # relative in ecef

    rot = _ecef_to_enu_matrix(lat0, lon0)
    enu = rot @ np.vstack([dx, dy, dz])    # rotated to enu

    ex = enu[0]
    ey = enu[1]
    ez = enu[2]

    head = estimate_heading(ex, ey)

    out = pd.DataFrame(
        {
            "secs": df["header_stamp_secs"].to_numpy(dtype=np.int64),
            "nsecs": df["header_stamp_nsecs"].to_numpy(dtype=np.int64),
            "t": df["t"].to_numpy(dtype=np.float64),
            "lat": lat,
            "lon": lon,
            "alt": alt,
            "ex": ex,
            "ey": ey,
            "ez": ez,
            "heading": head,
        }
    )
    return out


def interpolate_series(times_src, values, times_query):
    # interpolation
    if len(times_src) == 0:
        raise ValueError("Source times empty")

    if np.any(np.diff(times_src) < 0):
        raise ValueError("times_src must be sorted")

    tq = np.clip(times_query, times_src[0], times_src[-1])  # clamped
    return np.interp(tq, times_src, values)


def nearest_indices(times_src, times_query):
    #Nearest neighbor index
    if len(times_src) == 0:
        raise ValueError("Source times empty")

    idx = np.searchsorted(times_src, times_query)
    idx = np.clip(idx, 0, len(times_src) - 1)

    left = np.maximum(idx - 1, 0)
    right = np.minimum(idx, len(times_src) - 1)

    dl = np.abs(times_query - times_src[left])
    dr = np.abs(times_query - times_src[right])

    use_left = dl <= dr
    out = np.where(use_left, left, right)
    return out


def save_gnss_enu(df, path):
    # save csv file
    ensure_output_dir(path.parent)
    df.to_csv(path, index=False)
