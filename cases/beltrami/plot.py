"""Plot the saved Beltrami runs from their per-time error CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from config import DEFAULT_OUTPUT, FIELDS, LEGACY_TVN_MODE, METHOD_LABELS, MODES



def plot(output):
    runs = {}
    for mode in MODES:
        csv_path = output / mode / "per_time_L2.csv"
        if mode == LEGACY_TVN_MODE and not csv_path.parent.exists():
            continue
        runs[mode] = np.genfromtxt(csv_path, delimiter=",", names=True)
    epochs = {int(run["epoch"][0]) for run in runs.values()}
    if len(epochs) != 1:
        raise ValueError(f"The comparison runs must be at the same epoch: {sorted(epochs)}")
    epoch = epochs.pop()

    figure, axes = plt.subplots(1, 4, figsize=(18, 4.5), layout="constrained")
    summary = []
    for mode, run in runs.items():
        method = METHOD_LABELS.get(mode, mode)
        for axis, metric in zip(axes, FIELDS):
            average = float(run[metric].mean())
            axis.plot(run["t"], run[metric], label=f"{method} | avg={average:.4g}")
            summary.append((mode, epoch, metric, average))
    for axis, metric in zip(axes, FIELDS):
        axis.set(title=metric, xlabel="t / s", ylabel="Per-time relative L2", yscale="log")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    figure.suptitle(f"Beltrami 3D 0–2.5 s: per-time L2 comparison (epoch {epoch})")
    figure.savefig(output / "beltrami_2p5s_per_time_L2_uvwp_compare.png", dpi=300)
    plt.close(figure)

    with (output / "l2_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("preprocess", "epoch", "metric", "mean"))
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    plot(parser.parse_args().output)
