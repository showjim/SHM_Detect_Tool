# -*- coding: utf-8 -*-
"""4-channel physical input builder shared by V2 training and inference (NumPy only)."""

from typing import Optional, Sequence, Tuple
import numpy as np

ARCH_V1 = "alexnet_v1"
ARCH_V2 = "shmoo_strip_net_v2"
LABEL_NAMES = ["Fail", "Pass", "Vol", "Freq", "Marginal", "Hole"]


def build_4ch_array(
    binary_grid: Sequence[Sequence[int]],
    nominal_pos: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Build a (4, H, W) float32 array from a normalized binary grid.

    Channels:
      0: Pass (+1.0) / Fail (-1.0)
      1: Nominal Mask (1.0 at nominal_pos, 0.0 elsewhere)
      2: Normalized X coordinate in [-1.0, 1.0] (left -> right)
      3: Normalized Y coordinate in [-1.0, 1.0] (top -> bottom)
    """
    arr = np.asarray(binary_grid, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D grid, got shape {arr.shape}")
    height, width = arr.shape

    ch_pf = arr * 2.0 - 1.0

    ch_nom = np.zeros((height, width), dtype=np.float32)
    if nominal_pos is None:
        nom_r, nom_c = height // 2, width // 2
    else:
        nom_r = max(0, min(height - 1, int(nominal_pos[0])))
        nom_c = max(0, min(width - 1, int(nominal_pos[1])))
    ch_nom[nom_r, nom_c] = 1.0

    if width == 1:
        x_coords = np.zeros((1, 1), dtype=np.float32)
    else:
        x_coords = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    ch_x = np.broadcast_to(x_coords, (height, width)).copy()

    if height == 1:
        y_coords = np.zeros((1, 1), dtype=np.float32)
    else:
        y_coords = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    ch_y = np.broadcast_to(y_coords, (height, width)).copy()

    return np.stack([ch_pf, ch_nom, ch_x, ch_y], axis=0)
