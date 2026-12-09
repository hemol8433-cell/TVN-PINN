"""Generate coordinates and analytical fields for the 3D Beltrami flow."""

import numpy as np

from config import DT, FINAL_TIME, SPATIAL_BOUNDS


TIMES = np.linspace(0, FINAL_TIME, round(FINAL_TIME / DT) + 1, dtype=np.float32)


def beltrami_grid(points_per_axis, times):
    """Return (x, y, z, t, u, v, w, p) at every grid point and time."""
    axis = np.linspace(*SPATIAL_BOUNDS, num=points_per_axis, dtype=np.float32)
    x, y, z, t = np.meshgrid(axis, axis, axis, times, indexing="ij")
    ex, ey, ez = np.exp(x), np.exp(y), np.exp(z)
    decay = np.exp(-t)
    u = -(ex * np.sin(y + z) + ez * np.cos(x + y)) * decay
    v = -(ey * np.sin(z + x) + ex * np.cos(y + z)) * decay
    w = -(ez * np.sin(x + y) + ey * np.cos(z + x)) * decay
    # Expanded form of p = -0.5 * (u**2 + v**2 + w**2).
    p = (
        -0.5
        * (
            np.exp(2 * x)
            + np.exp(2 * y)
            + np.exp(2 * z)
            + 2 * np.exp(y + z) * np.sin(x + y) * np.cos(z + x)
            + 2 * np.exp(z + x) * np.sin(y + z) * np.cos(x + y)
            + 2 * np.exp(x + y) * np.sin(z + x) * np.cos(y + z)
        )
        * np.exp(-2.0 * t)
    )
    fields = np.stack((x, y, z, t, u, v, w, p), axis=-1)
    return fields.reshape(points_per_axis**3, len(times), 8)
