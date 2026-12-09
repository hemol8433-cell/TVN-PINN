"""Normalize observations and sample spatial collocation points at each time."""

import numpy as np
import torch

from config import (
    DT,
    LEGACY_TVN_MODE,
    METHOD_TO_MODE,
    PDE_POINTS,
    SEED,
    SG_POLYORDER,
    SG_WINDOW,
    SPATIAL_BOUNDS,
    TVN_MODES,
)
from exact import TIMES


def savgol_derivative(values, window, polyorder, delta):
    """Savitzky-Golay first derivative with interpolated endpoints.

    Solve the small polynomial least-squares systems directly to avoid loading
    a second OpenMP runtime through SciPy in the PyTorch training process.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or window < 3 or window % 2 != 1 or window > len(values):
        raise ValueError("Need a 2-D array and an odd window of at least 3 samples.")
    if not 1 <= polyorder < window or not np.isfinite(delta) or delta <= 0:
        raise ValueError("Invalid Savitzky-Golay polynomial order or time step.")
    half = window // 2
    scale = max(half, 1)
    weights = {}

    def coefficients(position):
        x = [(j - position) / scale for j in range(window)]
        powers = [[value**degree for degree in range(polyorder + 1)] for value in x]
        size = polyorder + 1
        matrix = [
            [sum(row[a] * row[b] for row in powers) for b in range(size)] for a in range(size)
        ]
        rhs = [float(degree == 1) for degree in range(size)]
        for col in range(size):
            pivot = max(range(col, size), key=lambda row: abs(matrix[row][col]))
            if abs(matrix[pivot][col]) < 1e-14:
                raise ValueError("Singular Savitzky-Golay polynomial fit.")
            matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
            rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
            divisor = matrix[col][col]
            for k in range(col, size):
                matrix[col][k] /= divisor
            rhs[col] /= divisor
            for row in range(size):
                if row == col:
                    continue
                factor = matrix[row][col]
                for k in range(col, size):
                    matrix[row][k] -= factor * matrix[col][k]
                rhs[row] -= factor * rhs[col]
        return np.asarray(
            [sum(row[k] * rhs[k] for k in range(size)) / (delta * scale) for row in powers],
            dtype=np.float64,
        )

    result = np.empty_like(values)
    for i in range(len(values)):
        start = min(max(i - half, 0), len(values) - window)
        position = i - start
        if position not in weights:
            weights[position] = coefficients(position)
        result[i] = np.sum(weights[position][:, None] * values[start : start + window], axis=0)
    return result


def preprocessing(probes, mode):
    """Return the mean, scale and physical time derivatives at each frame."""
    n_times = probes.shape[1]
    mean = np.zeros((n_times, 8), dtype=np.float32)
    scale = np.ones_like(mean)
    dmean = np.zeros((n_times, 3), dtype=np.float32)
    dscale = np.zeros_like(dmean)
    if mode == METHOD_TO_MODE["Baseline"]:
        return mean, scale, dmean, dscale

    flat = probes.reshape(-1, 8)
    if mode == METHOD_TO_MODE["GN"]:
        for column, values in enumerate(flat.T):
            mean[:, column] = np.mean(values)
            scale[:, column] = np.std(values) + 1e-6
        return mean, scale, dmean, dscale

    for frame, values in enumerate(probes.transpose(1, 0, 2)):
        for column, field in enumerate(values.T):
            mean[frame, column] = np.mean(field)
            scale[frame, column] = np.std(field) + 1e-6
    mean[:, 3], scale[:, 3] = 0, 1
    if mode == LEGACY_TVN_MODE:
        mean[:, 3] = np.mean(flat[:, 3])
        scale[:, 3] = np.std(flat[:, 3]) + 1e-6

    dmean = savgol_derivative(mean[:, 4:7], SG_WINDOW, SG_POLYORDER, DT).astype(np.float32)
    dscale = savgol_derivative(scale[:, 4:7], SG_WINDOW, SG_POLYORDER, DT).astype(np.float32)
    return mean, scale, dmean, dscale


def training_data(probes, mean, scale, mode):
    """Prepare shuffled observations and collocation points for one method."""
    observations = (probes - mean) / scale
    if mode in TVN_MODES:
        observations = observations.transpose(1, 0, 2)
    observations = torch.from_numpy(observations.reshape(-1, 8))
    observations = observations[torch.randperm(len(observations))]
    points, frames = collocation_points(mean, scale, mode)
    return observations, points, frames


def collocation_points(mean, scale, mode):
    """Sample the spatial domain by Latin hypercube at every training time."""
    count, remainder = divmod(PDE_POINTS, len(TIMES))
    counts = np.full(len(TIMES), count)
    counts[:remainder] += 1
    frames = np.repeat(np.arange(len(TIMES)), counts)
    # Place one point in each stratum along each spatial axis at every frame.
    # Keep jitter just inside the edges under FP32 coordinate conversion.
    rng = np.random.default_rng(SEED)
    unit_xyz = np.concatenate(
        [
            np.column_stack(
                [(rng.permutation(n) + rng.uniform(1e-4, 1 - 1e-4, n)) / n for _ in range(3)]
            )
            for n in counts
        ]
    )
    lower, upper = SPATIAL_BOUNDS
    if mode in TVN_MODES:
        low = ((lower - mean[:, :3]) / scale[:, :3]).astype(np.float64)[frames]
        high = ((upper - mean[:, :3]) / scale[:, :3]).astype(np.float64)[frames]
        xyz = low + (high - low) * unit_xyz
        t = np.round((TIMES - mean[:, 3]) / scale[:, 3], 6)
    else:
        physical_xyz = (upper - lower) * unit_xyz + lower
        xyz = (physical_xyz - mean[frames, :3]) / scale[frames, :3]
        t = (np.round(TIMES, 6).astype(np.float64) - mean[:, 3]) / scale[:, 3]
    points = torch.from_numpy(np.column_stack((xyz, t[frames])).astype(np.float32))
    frame = torch.from_numpy(frames)
    order = torch.randperm(len(points))
    return points[order], frame[order]
