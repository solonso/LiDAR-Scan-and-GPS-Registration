from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_xy_path(xy, path, title):
    #xy trajectory
    if xy.size == 0:
        raise ValueError("Cannot plot empty trajectory.")

    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 6))
    plt.plot(xy[:, 0], xy[:, 1], "-o", markersize=1.5, linewidth=1.0)
    plt.xlabel("East [m]")
    plt.ylabel("North [m]")
    plt.title(title)
    plt.axis("equal")
    plt.grid(True, linestyle="--", linewidth=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_two_paths(xy_a, xy_b, path, label_a, label_b, title):
    # compare two paths
    if xy_a.size == 0 or xy_b.size == 0:
        raise ValueError("Trajectories must be non-empty for comparison plots.")

    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 6))
    plt.plot(xy_a[:, 0], xy_a[:, 1], "-", linewidth=1.2, label=label_a)
    plt.plot(xy_b[:, 0], xy_b[:, 1], "-", linewidth=1.2, label=label_b)
    plt.xlabel("East [m]")
    plt.ylabel("North [m]")
    plt.title(title)
    plt.axis("equal")
    plt.grid(True, linestyle="--", linewidth=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_metric_series(metrics, value_column, path, ylabel):
    # metric vs scan index
    if "i" not in metrics.columns or "accepted" not in metrics.columns:
        raise ValueError("metrics must contain 'i' and 'accepted' columns.")

    idx = metrics["i"].to_numpy()
    values = metrics[value_column].to_numpy()
    accepted = metrics["accepted"].to_numpy().astype(bool)

    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.scatter(
        idx[accepted],
        values[accepted],
        c="tab:blue",
        label="accepted",
        s=20,
    )

    if (~accepted).any():
        plt.scatter(
            idx[~accepted],
            values[~accepted],
            c="tab:red",
            label="fallback",
            s=30,
            marker="x",
        )

    plt.xlabel("Scan index")
    plt.ylabel(ylabel)
    plt.title("{} per scan".format(ylabel))
    plt.grid(True, linestyle="--", linewidth=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
