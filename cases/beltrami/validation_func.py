"""Evaluate the Beltrami solution in physical units at each time."""

import numpy as np
import torch

from config import VALIDATION_GRID_SIZE
from exact import TIMES, beltrami_grid


@torch.inference_mode()
def evaluate(model, mean, scale, device):
    """Evaluate in time blocks and accumulate squared errors in FP64."""
    model.eval()
    squared_error, squared_reference = [], []
    for start in range(0, len(TIMES), 20):
        end = min(start + 20, len(TIMES))
        grid = beltrami_grid(VALIDATION_GRID_SIZE, TIMES[start:end]).transpose(1, 0, 2)
        center = mean[start:end, None, :]
        width = scale[start:end, None, :]
        inputs = (grid[..., :4] - center[..., :4]) / width[..., :4]
        normalized = model(torch.from_numpy(inputs.reshape(-1, 4)).to(device))
        prediction = normalized.cpu().numpy().reshape(grid.shape[:2] + (4,))
        prediction = prediction * width[..., 4:] + center[..., 4:]
        reference = grid[..., 4:].astype(np.float64)
        squared_error.append(np.square(prediction - reference).sum(axis=1))
        squared_reference.append(np.square(reference).sum(axis=1))

    error = np.concatenate(squared_error)
    reference = np.concatenate(squared_reference)
    per_time = np.sqrt(error / (reference + 1e-12))
    global_l2 = np.sqrt(error.sum(axis=0) / (reference.sum(axis=0) + 1e-12))
    return per_time, global_l2
