from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

REQUIRED_FIX_COLUMNS = [
    "header_stamp_secs",
    "header_stamp_nsecs",
    "latitude",
    "longitude",
    "altitude",
]


def ensure_exists(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required path: {path}")
    return path


def load_fix_dataframe(fix_csv: Path) -> pd.DataFrame:
    fix_csv = ensure_exists(fix_csv)
    df = pd.read_csv(fix_csv)
    missing = [col for col in REQUIRED_FIX_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in {fix_csv}: {', '.join(missing)}"
        )
    df = df.copy()
    df["header_stamp_secs"] = df["header_stamp_secs"].astype(np.int64)
    df["header_stamp_nsecs"] = df["header_stamp_nsecs"].astype(np.int64)
    df = df.sort_values(
        ["header_stamp_secs", "header_stamp_nsecs"], kind="stable"
    ).reset_index(drop=True)
    df["t"] = (
        df["header_stamp_secs"].astype(np.float64)
        + df["header_stamp_nsecs"].astype(np.float64) * 1e-9
    )
    return df


def list_pcd_files(pcd_dir: Path) -> List[Path]:
    pcd_dir = ensure_exists(pcd_dir)
    files = [p for p in pcd_dir.glob("*.pcd") if p.is_file()]
    if not files:
        raise FileNotFoundError(f"No .pcd files found under {pcd_dir}")
    try:
        files.sort(key=lambda p: int(p.stem))
    except ValueError as exc:
        raise ValueError("PCD filenames must be numeric timestamps") from exc
    return files


def split_timestamp_stem(stem: str) -> Tuple[int, int]:
    if not stem.isdigit():
        raise ValueError(f"PCD stem must be numeric, got {stem}")
    if len(stem) < 10:
        raise ValueError(f"PCD stem too short to contain nsecs: {stem}")
    secs = int(stem[:-9])
    nsecs = int(stem[-9:])
    return secs, nsecs


def pcd_time_seconds_from_stem(stem: str) -> float:
    secs, nsecs = split_timestamp_stem(stem)
    return secs + nsecs * 1e-9


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
