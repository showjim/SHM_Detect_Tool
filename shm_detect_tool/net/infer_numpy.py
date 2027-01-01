# -*- coding: utf-8 -*-
"""Pure-NumPy zero-PyTorch inference engine for fused ShmooStripNet V2 (.npz)."""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from shm_detect_tool.net.features import ARCH_V2, LABEL_NAMES

NPZ_FORMAT_VERSION = 1

REQUIRED_WEIGHT_KEYS: Tuple[str, ...] = (
    "stem_w", "stem_b",
    "b1_c1_w", "b1_c1_b",
    "b1_c2_w", "b1_c2_b",
    "b1_se1_w", "b1_se1_b",
    "b1_se2_w", "b1_se2_b",
    "b2_c1_w", "b2_c1_b",
    "b2_c2_w", "b2_c2_b",
    "b2_se1_w", "b2_se1_b",
    "b2_se2_w", "b2_se2_b",
    "row_w", "row_b",
    "col_w", "col_b",
    "fc_w", "fc_b",
    "head_pf_w", "head_pf_b",
    "head_def_w", "head_def_b",
)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise float32 sigmoid without exp overflow."""
    arr = np.asarray(x, dtype=np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def silu_np(x: np.ndarray) -> np.ndarray:
    """Elementwise SiLU (x * sigmoid(x)) in float32."""
    arr = np.asarray(x, dtype=np.float32)
    return arr * sigmoid_np(arr)


def linear_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Dense layer x @ weight.T + bias."""
    return x @ weight.T + bias


def conv2d_k3_replicate_np(
    x: np.ndarray, weight_mat: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    """3x3 stride-1 padding-1 replicate Conv2d via sliding_window_view + BLAS GEMM.

    Args:
        x: Input array of shape (B, C_in, H, W), float32.
        weight_mat: Pre-transposed weight matrix of shape (C_in * 9, C_out), float32.
        bias: Fused bias vector of shape (C_out,), float32.
    """
    bsz, c_in, height, width = x.shape
    c_out = bias.shape[0]
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    windows = sliding_window_view(padded, (3, 3), axis=(2, 3))
    col = np.ascontiguousarray(
        windows.transpose(0, 2, 3, 1, 4, 5)
    ).reshape(bsz * height * width, c_in * 9)
    out = col @ weight_mat + bias
    return out.reshape(bsz, height, width, c_out).transpose(0, 3, 1, 2)


def conv2d_k1_np(
    x: np.ndarray, weight_mat: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    """1x1 stride-1 Conv2d via BLAS GEMM.

    Args:
        x: Input array of shape (B, C_in, H, W), float32.
        weight_mat: Pre-transposed weight matrix of shape (C_in, C_out), float32.
        bias: Fused bias vector of shape (C_out,), float32.
    """
    bsz, c_in, height, width = x.shape
    c_out = bias.shape[0]
    col = np.ascontiguousarray(x.transpose(0, 2, 3, 1)).reshape(
        bsz * height * width, c_in
    )
    out = col @ weight_mat + bias
    return out.reshape(bsz, height, width, c_out).transpose(0, 3, 1, 2)


def conv1d_k3_replicate_np(
    x: np.ndarray, weight_mat: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    """Length-3 stride-1 padding-1 replicate Conv1d via sliding_window_view + GEMM.

    Args:
        x: Input array of shape (B, C_in, L), float32.
        weight_mat: Pre-transposed weight matrix of shape (C_in * 3, C_out), float32.
        bias: Fused bias vector of shape (C_out,), float32.
    """
    bsz, c_in, length = x.shape
    c_out = bias.shape[0]
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1)), mode="edge")
    windows = sliding_window_view(padded, 3, axis=2)
    col = np.ascontiguousarray(windows.transpose(0, 2, 1, 3)).reshape(
        bsz * length, c_in * 3
    )
    out = col @ weight_mat + bias
    return out.reshape(bsz, length, c_out).transpose(0, 2, 1)


def adaptive_avg_pool1d_exact_np(x: np.ndarray, out_len: int) -> np.ndarray:
    """Exact 1D adaptive avg pool matching shmoo_strip_net.adaptive_avg_pool1d_exact."""
    in_len = x.shape[-1]
    if in_len == out_len:
        return x
    if out_len == 1:
        return x.mean(axis=-1, keepdims=True)
    bins = []
    for i in range(out_len):
        start = (i * in_len) // out_len
        end = max(start + 1, ((i + 1) * in_len + out_len - 1) // out_len)
        bins.append(x[..., start:end].mean(axis=-1, keepdims=True))
    return np.concatenate(bins, axis=-1)


def adaptive_avg_pool2d_exact_np(
    x: np.ndarray, out_hw: Tuple[int, int]
) -> np.ndarray:
    """Exact 2D adaptive avg pool matching shmoo_strip_net.adaptive_avg_pool2d_exact."""
    out_h, out_w = out_hw
    in_h, in_w = x.shape[-2], x.shape[-1]
    if out_h == 1 and out_w == 1:
        return x.mean(axis=(-2, -1), keepdims=True)
    if in_h == out_h and in_w == out_w:
        return x
    rows = []
    for i in range(out_h):
        r0 = (i * in_h) // out_h
        r1 = max(r0 + 1, ((i + 1) * in_h + out_h - 1) // out_h)
        cols = []
        for j in range(out_w):
            c0 = (j * in_w) // out_w
            c1 = max(c0 + 1, ((j + 1) * in_w + out_w - 1) // out_w)
            cols.append(x[..., r0:r1, c0:c1].mean(axis=(-2, -1), keepdims=True))
        rows.append(np.concatenate(cols, axis=-1))
    return np.concatenate(rows, axis=-2)


def adaptive_max_pool2d_exact_np(
    x: np.ndarray, out_hw: Tuple[int, int]
) -> np.ndarray:
    """Exact 2D adaptive max pool matching shmoo_strip_net.adaptive_max_pool2d_exact."""
    out_h, out_w = out_hw
    in_h, in_w = x.shape[-2], x.shape[-1]
    if out_h == 1 and out_w == 1:
        return x.max(axis=(-2, -1), keepdims=True)
    if in_h == out_h and in_w == out_w:
        return x
    rows = []
    for i in range(out_h):
        r0 = (i * in_h) // out_h
        r1 = max(r0 + 1, ((i + 1) * in_h + out_h - 1) // out_h)
        cols = []
        for j in range(out_w):
            c0 = (j * in_w) // out_w
            c1 = max(c0 + 1, ((j + 1) * in_w + out_w - 1) // out_w)
            cols.append(x[..., r0:r1, c0:c1].max(axis=(-2, -1), keepdims=True))
        rows.append(np.concatenate(cols, axis=-1))
    return np.concatenate(rows, axis=-2)


def decode_predictions_np(
    logits: np.ndarray, threshold: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy equivalent of src_pytorch_public.decode_predictions.

    Does NOT mutate input array. Enforces mutually exclusive Fail/Pass via
    argmax on columns [0, 1], and independent sigmoid thresholding on [2..5].
    """
    logits_arr = np.asarray(logits, dtype=np.float32)
    if logits_arr.ndim != 2 or logits_arr.shape[1] != 6:
        raise ValueError(f"Expected (N, 6) logits array, got {logits_arr.shape}")
    probs = sigmoid_np(logits_arr)
    preds = (probs >= threshold).astype(np.float32)
    if len(logits_arr) > 0:
        pf_idx = np.argmax(logits_arr[:, 0:2], axis=1)
        preds[:, 0] = (pf_idx == 0).astype(np.float32)
        preds[:, 1] = (pf_idx == 1).astype(np.float32)
    return preds, probs


def format_shm_labels(
    labels: Sequence[Sequence[float]], prefix: str = "A"
) -> List[str]:
    """Pure-NumPy equivalent of src_pytorch_public.get_custom_shm_labels."""
    result_list: List[str] = []
    for row in labels:
        text = prefix + ": "
        for idx, val in enumerate(row):
            if float(val) == 1.0:
                text = text + "-" + LABEL_NAMES[idx]
        result_list.append(text)
    return result_list


class NumpyShmooStripNet:
    """Pure-NumPy inference engine for fused ShmooStripNet V2 weights."""

    def __init__(
        self,
        weights: Dict[str, np.ndarray],
        in_channels: int = 4,
        label_names: Sequence[str] = LABEL_NAMES,
    ):
        missing = [k for k in REQUIRED_WEIGHT_KEYS if k not in weights]
        if missing:
            raise ValueError(f"Missing required fused NPZ weights: {missing}")

        self.arch = ARCH_V2
        self.in_channels = int(in_channels)
        self.label_names = list(label_names)
        self._w: Dict[str, np.ndarray] = {
            k: np.ascontiguousarray(v, dtype=np.float32)
            for k, v in weights.items()
        }

        if self._w["stem_w"].shape[1] != self.in_channels:
            raise ValueError(
                f"stem_w in_channels ({self._w['stem_w'].shape[1]}) != "
                f"declared in_channels ({self.in_channels})"
            )

        for prefix in ("b1", "b2"):
            has_w = f"{prefix}_skip_w" in self._w
            has_b = f"{prefix}_skip_b" in self._w
            if has_w != has_b:
                raise ValueError(
                    f"Mismatched skip weight/bias pair for {prefix} in NPZ"
                )

        # Pre-transpose conv kernels into contiguous GEMM matrices once at load time.
        self._stem_wm = self._prep_k3_2d(self._w["stem_w"])
        self._b1_c1_wm = self._prep_k3_2d(self._w["b1_c1_w"])
        self._b1_c2_wm = self._prep_k3_2d(self._w["b1_c2_w"])
        self._b1_skip_wm = (
            self._prep_k1_2d(self._w["b1_skip_w"])
            if "b1_skip_w" in self._w else None
        )
        self._b2_c1_wm = self._prep_k3_2d(self._w["b2_c1_w"])
        self._b2_c2_wm = self._prep_k3_2d(self._w["b2_c2_w"])
        self._b2_skip_wm = (
            self._prep_k1_2d(self._w["b2_skip_w"])
            if "b2_skip_w" in self._w else None
        )
        self._row_wm = self._prep_k3_1d(self._w["row_w"])
        self._col_wm = self._prep_k3_1d(self._w["col_w"])

    @staticmethod
    def _prep_k3_2d(w: np.ndarray) -> np.ndarray:
        c_out, c_in, kh, kw = w.shape
        if (kh, kw) != (3, 3):
            raise ValueError(f"Expected 3x3 Conv2d kernel, got {w.shape}")
        return np.ascontiguousarray(w.reshape(c_out, c_in * 9).T, dtype=np.float32)

    @staticmethod
    def _prep_k1_2d(w: np.ndarray) -> np.ndarray:
        c_out, c_in = w.shape[0], w.shape[1]
        return np.ascontiguousarray(w.reshape(c_out, c_in).T, dtype=np.float32)

    @staticmethod
    def _prep_k3_1d(w: np.ndarray) -> np.ndarray:
        c_out, c_in, kl = w.shape
        if kl != 3:
            raise ValueError(f"Expected length-3 Conv1d kernel, got {w.shape}")
        return np.ascontiguousarray(w.reshape(c_out, c_in * 3).T, dtype=np.float32)

    @classmethod
    def from_npz(cls, npz_path: str) -> "NumpyShmooStripNet":
        """Load fused weights from a pickle-free .npz archive."""
        with np.load(npz_path, allow_pickle=False) as data:
            files = set(data.files)
            if "arch" not in files:
                raise ValueError(f"Invalid NPZ model (missing 'arch'): {npz_path}")
            arch = str(data["arch"].item())
            if arch != ARCH_V2:
                raise ValueError(
                    f"Unsupported NPZ model arch {arch!r}; expected {ARCH_V2!r}"
                )
            in_ch = int(data["in_channels"].item()) if "in_channels" in files else 4
            labels = (
                [str(x) for x in data["label_names"].tolist()]
                if "label_names" in files else list(LABEL_NAMES)
            )
            meta_keys = {"arch", "format_version", "in_channels", "label_names"}
            weights = {k: data[k] for k in data.files if k not in meta_keys}
        return cls(weights=weights, in_channels=in_ch, label_names=labels)

    def _res_se_block(
        self,
        x: np.ndarray,
        c1_wm: np.ndarray, c1_b: np.ndarray,
        c2_wm: np.ndarray, c2_b: np.ndarray,
        se1_w: np.ndarray, se1_b: np.ndarray,
        se2_w: np.ndarray, se2_b: np.ndarray,
        skip_wm: Optional[np.ndarray],
        skip_b: Optional[np.ndarray],
    ) -> np.ndarray:
        out = silu_np(conv2d_k3_replicate_np(x, c1_wm, c1_b))
        out = conv2d_k3_replicate_np(out, c2_wm, c2_b)
        se = out.mean(axis=(2, 3))
        se = sigmoid_np(linear_np(silu_np(linear_np(se, se1_w, se1_b)), se2_w, se2_b))
        out = out * se[:, :, None, None]
        skip = (
            conv2d_k1_np(x, skip_wm, skip_b)
            if (skip_wm is not None and skip_b is not None)
            else x
        )
        return silu_np(out + skip)

    def forward_heads(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected (B, {self.in_channels}, H, W) input, got {arr.shape}"
            )
        if arr.shape[2] == 0 or arr.shape[3] == 0:
            raise ValueError(f"Spatial dimensions must be >= 1, got {arr.shape}")
        if arr.shape[0] == 0:
            return (
                np.zeros((0, 1), dtype=np.float32),
                np.zeros((0, 4), dtype=np.float32),
            )

        w = self._w
        h = silu_np(conv2d_k3_replicate_np(arr, self._stem_wm, w["stem_b"]))
        h = self._res_se_block(
            h,
            self._b1_c1_wm, w["b1_c1_b"],
            self._b1_c2_wm, w["b1_c2_b"],
            w["b1_se1_w"], w["b1_se1_b"],
            w["b1_se2_w"], w["b1_se2_b"],
            self._b1_skip_wm, w.get("b1_skip_b"),
        )
        f = self._res_se_block(
            h,
            self._b2_c1_wm, w["b2_c1_b"],
            self._b2_c2_wm, w["b2_c2_b"],
            w["b2_se1_w"], w["b2_se1_b"],
            w["b2_se2_w"], w["b2_se2_b"],
            self._b2_skip_wm, w.get("b2_skip_b"),
        )

        bsz = f.shape[0]
        p2d = [
            adaptive_max_pool2d_exact_np(f, (2, 2)).reshape(bsz, -1),
            adaptive_avg_pool2d_exact_np(f, (2, 2)).reshape(bsz, -1),
            adaptive_max_pool2d_exact_np(f, (1, 1)).reshape(bsz, -1),
            adaptive_avg_pool2d_exact_np(f, (1, 1)).reshape(bsz, -1),
        ]
        row_in = f.mean(axis=3)
        col_in = f.mean(axis=2)
        row_feat = adaptive_avg_pool1d_exact_np(
            silu_np(conv1d_k3_replicate_np(row_in, self._row_wm, w["row_b"])), 4
        ).reshape(bsz, -1)
        col_feat = adaptive_avg_pool1d_exact_np(
            silu_np(conv1d_k3_replicate_np(col_in, self._col_wm, w["col_b"])), 4
        ).reshape(bsz, -1)

        feat = np.concatenate(p2d + [row_feat, col_feat], axis=1)
        hidden = silu_np(linear_np(feat, w["fc_w"], w["fc_b"]))
        pf_logit = linear_np(hidden, w["head_pf_w"], w["head_pf_b"])
        defect_logits = linear_np(hidden, w["head_def_w"], w["head_def_b"])
        return pf_logit.astype(np.float32), defect_logits.astype(np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        pf_logit, defect_logits = self.forward_heads(x)
        return np.concatenate([-pf_logit, pf_logit, defect_logits], axis=1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)
