# -*- coding: utf-8 -*-
"""Neural network package (lazy-loads torch submodules so features/infer_numpy stay torch-free)."""

from shm_detect_tool.net.features import (
    ARCH_V1,
    ARCH_V2,
    LABEL_NAMES,
    build_4ch_array,
)
from shm_detect_tool.net.infer_numpy import (
    NumpyShmooStripNet,
    decode_predictions_np,
    format_shm_labels,
)

__all__ = [
    "ARCH_V1",
    "ARCH_V2",
    "LABEL_NAMES",
    "build_4ch_array",
    "NumpyShmooStripNet",
    "decode_predictions_np",
    "format_shm_labels",
    "ShmooStripNet",
    "load_model_auto",
    "save_v2_checkpoint",
    "export_shmoo_strip_net_npz",
    "export_v2_checkpoint_to_npz",
    "verify_npz_parity",
]


def __getattr__(name: str):
    if name in ("ShmooStripNet", "load_model_auto", "save_v2_checkpoint"):
        from shm_detect_tool.net import shmoo_strip_net as _mod
        return getattr(_mod, name)
    if name in (
        "export_shmoo_strip_net_npz",
        "export_v2_checkpoint_to_npz",
        "verify_npz_parity",
    ):
        from shm_detect_tool.net import export_npz as _mod
        return getattr(_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
