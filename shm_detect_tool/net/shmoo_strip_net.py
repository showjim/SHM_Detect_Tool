# -*- coding: utf-8 -*-
"""ShmooStripNet V2 architecture, MPS-safe exact adaptive pooling, and V1/V2 loader."""

from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from shm_detect_tool.Source.src_pytorch_public import AlexNet
from shm_detect_tool.net.features import ARCH_V1, ARCH_V2, LABEL_NAMES


def adaptive_avg_pool1d_exact(x: torch.Tensor, out_len: int) -> torch.Tensor:
    """Device-agnostic 1D adaptive avg pool matching PyTorch/NumPy start/end bins."""
    in_len = x.shape[-1]
    if in_len == out_len:
        return x
    if out_len == 1:
        return x.mean(dim=-1, keepdim=True)
    bins = []
    for i in range(out_len):
        start = (i * in_len) // out_len
        end = max(start + 1, ((i + 1) * in_len + out_len - 1) // out_len)
        bins.append(x[..., start:end].mean(dim=-1, keepdim=True))
    return torch.cat(bins, dim=-1)


def adaptive_avg_pool2d_exact(
    x: torch.Tensor, out_hw: Tuple[int, int]
) -> torch.Tensor:
    """Device-agnostic 2D adaptive avg pool (works on MPS for non-divisible sizes)."""
    out_h, out_w = out_hw
    in_h, in_w = x.shape[-2], x.shape[-1]
    if out_h == 1 and out_w == 1:
        return x.mean(dim=(-2, -1), keepdim=True)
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
            cols.append(x[..., r0:r1, c0:c1].mean(dim=(-2, -1), keepdim=True))
        rows.append(torch.cat(cols, dim=-1))
    return torch.cat(rows, dim=-2)


def adaptive_max_pool2d_exact(
    x: torch.Tensor, out_hw: Tuple[int, int]
) -> torch.Tensor:
    """Device-agnostic 2D adaptive max pool (works on MPS for non-divisible sizes)."""
    out_h, out_w = out_hw
    in_h, in_w = x.shape[-2], x.shape[-1]
    if out_h == 1 and out_w == 1:
        return x.amax(dim=(-2, -1), keepdim=True)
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
            cols.append(x[..., r0:r1, c0:c1].amax(dim=(-2, -1), keepdim=True))
        rows.append(torch.cat(cols, dim=-1))
    return torch.cat(rows, dim=-2)


class ResSEBlock(nn.Module):
    """Residual 3x3 replicate-padded block with lightweight Squeeze-and-Excitation."""

    def __init__(self, c_in: int, c_out: int, reduction: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(
            c_in, c_out, kernel_size=3, padding=1,
            padding_mode="replicate", bias=False,
        )
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(
            c_out, c_out, kernel_size=3, padding=1,
            padding_mode="replicate", bias=False,
        )
        self.bn2 = nn.BatchNorm2d(c_out)

        se_hidden = max(4, c_out // reduction)
        self.se_fc1 = nn.Linear(c_out, se_hidden)
        self.se_fc2 = nn.Linear(se_hidden, c_out)

        if c_in == c_out:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, bias=False),
                nn.BatchNorm2d(c_out),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        se = out.mean(dim=(2, 3))
        se = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(se))))
        out = out * se.unsqueeze(-1).unsqueeze(-1)
        return F.silu(out + self.skip(x))


class ShmooStripNet(nn.Module):
    """Domain-specific V2 CNN for arbitrary-size ATE Shmoo plots (~75K params)."""

    def __init__(self, in_channels: int = 4, dropout: float = 0.25):
        super().__init__()
        self.in_channels = in_channels
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels, 24, kernel_size=3, padding=1,
                padding_mode="replicate", bias=False,
            ),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.block1 = ResSEBlock(24, 32)
        self.block2 = ResSEBlock(32, 32)

        self.row_conv = nn.Sequential(
            nn.Conv1d(
                32, 24, kernel_size=3, padding=1,
                padding_mode="replicate", bias=False,
            ),
            nn.BatchNorm1d(24),
            nn.SiLU(),
        )
        self.col_conv = nn.Sequential(
            nn.Conv1d(
                32, 24, kernel_size=3, padding=1,
                padding_mode="replicate", bias=False,
            ),
            nn.BatchNorm1d(24),
            nn.SiLU(),
        )

        self.drop1 = nn.Dropout(dropout)
        self.fc_hidden = nn.Linear(512, 64)
        self.drop2 = nn.Dropout(dropout * 0.8)
        self.head_pf = nn.Linear(64, 1)       # positive => Pass, negative => Fail
        self.head_defects = nn.Linear(64, 4)  # [Vol, Freq, Marginal, Hole]

    def forward_heads(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.block2(self.block1(self.stem(x)))

        p2d = [
            adaptive_max_pool2d_exact(f, (2, 2)).flatten(1),
            adaptive_avg_pool2d_exact(f, (2, 2)).flatten(1),
            adaptive_max_pool2d_exact(f, (1, 1)).flatten(1),
            adaptive_avg_pool2d_exact(f, (1, 1)).flatten(1),
        ]
        row_feat = adaptive_avg_pool1d_exact(self.row_conv(f.mean(dim=3)), 4).flatten(1)
        col_feat = adaptive_avg_pool1d_exact(self.col_conv(f.mean(dim=2)), 4).flatten(1)

        h = torch.cat(p2d + [row_feat, col_feat], dim=1)
        h = self.drop2(F.silu(self.fc_hidden(self.drop1(h))))
        return self.head_pf(h), self.head_defects(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pf_logit, defect_logits = self.forward_heads(x)
        return torch.cat([-pf_logit, pf_logit, defect_logits], dim=1)


def _sanitize_py_scalars(obj: Any) -> Any:
    """Recursively convert NumPy/Torch scalars to plain Python primitives for weights_only=True."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_py_scalars(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_py_scalars(v) for v in obj]
    # NumPy scalars (e.g. np.float64) can subclass Python primitives; check the
    # exact built-in type before falling back to .item() so they cannot leak
    # into a weights_only=True checkpoint.
    if obj is None or type(obj) in (bool, int, float, str):
        return obj
    if hasattr(obj, "item"):
        return _sanitize_py_scalars(obj.item())
    return float(obj)


def save_v2_checkpoint(
    net: ShmooStripNet,
    output_path: str,
    metrics: Optional[dict] = None,
) -> None:
    cpu_state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    payload = {
        "arch": ARCH_V2,
        "version": 2,
        "in_channels": int(net.in_channels),
        "label_names": list(LABEL_NAMES),
        "state_dict": cpu_state,
        "metrics": _sanitize_py_scalars(metrics or {}),
    }
    torch.save(payload, output_path)


def load_model_auto(
    model_path: str, device: torch.device
) -> Tuple[nn.Module, str]:
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and ckpt.get("arch") == ARCH_V2 and "state_dict" in ckpt:
        in_ch = int(ckpt.get("in_channels", 4))
        net = ShmooStripNet(in_channels=in_ch).to(device)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return net, ARCH_V2

    state_dict = ckpt["state_dict"] if (isinstance(ckpt, dict) and "state_dict" in ckpt) else ckpt
    net = AlexNet().to(device)
    net.load_state_dict(state_dict)
    net.eval()
    return net, ARCH_V1
