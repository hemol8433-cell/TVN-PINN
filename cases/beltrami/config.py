"""Paper settings for the 3D Beltrami reconstruction."""

from pathlib import Path


METHOD_TO_MODE = {
    "Baseline": "Original",
    "GN": "Normalization",
    "TVN": "PerTimeNormalization",
}
LEGACY_TVN_MODE = "ImprovedPerTimeNormalization"
TVN_MODES = (METHOD_TO_MODE["TVN"], LEGACY_TVN_MODE)
MODES = (*METHOD_TO_MODE.values(), LEGACY_TVN_MODE)
METHOD_LABELS = {mode: method for method, mode in METHOD_TO_MODE.items()}

SPATIAL_BOUNDS = (-1, 1)
FINAL_TIME = 2.5
DT = 0.002
OBSERVATION_GRID_SIZE = 5
VALIDATION_GRID_SIZE = 20

HIDDEN_LAYERS = 6
HIDDEN_WIDTH = 64
PDE_POINTS = 250_100
PDE_BATCH = 4096
SEED = 42
EPOCHS = 1000
LEARNING_RATE = 1e-5
LR_DECAY = 0.999

SG_WINDOW = 31
SG_POLYORDER = 3

FIELDS = ("L2_u", "L2_v", "L2_w", "L2_p")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "runs_lhs"
