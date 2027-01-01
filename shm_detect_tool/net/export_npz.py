# -*- coding: utf-8 -*-
"""Conv+BatchNorm folding and pickle-free .npz exporter for ShmooStripNet V2."""

import argparse
import copy
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from shm_detect_tool.net.features import ARCH_V2, LABEL_NAMES, build_4ch_array
from shm_detect_tool.net.infer_numpy import (
    NPZ_FORMAT_VERSION,
    NumpyShmooStripNet,
    decode_predictions_np,
)
from shm_detect_tool.net.shmoo_strip_net import ShmooStripNet, load_model_auto

DEFAULT_PARITY_SIZES: Tuple[Tuple[int, int], ...] = (
    (1, 1),
    (3, 4),
    (5, 5),
    (7, 7),
    (11, 11),
    (15, 15),
    (21, 21),
    (11, 21),
    (31, 15),
)


def fuse_conv_bn(
    conv: nn.Module, bn: nn.Module
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold Conv1d/Conv2d and BatchNorm1d/BatchNorm2d in float64 -> float32 arrays."""
    w = conv.weight.detach().cpu().to(torch.float64)
    if conv.bias is not None:
        b = conv.bias.detach().cpu().to(torch.float64)
    else:
        b = torch.zeros(w.shape[0], dtype=torch.float64)

    gamma = bn.weight.detach().cpu().to(torch.float64)
    beta = bn.bias.detach().cpu().to(torch.float64)
    mean = bn.running_mean.detach().cpu().to(torch.float64)
    var = bn.running_var.detach().cpu().to(torch.float64)

    scale = gamma / torch.sqrt(var + float(bn.eps))
    view_shape = (-1,) + (1,) * (w.ndim - 1)
    w_fused = (w * scale.view(view_shape)).to(torch.float32).numpy()
    b_fused = ((b - mean) * scale + beta).to(torch.float32).numpy()
    return np.ascontiguousarray(w_fused), np.ascontiguousarray(b_fused)


def _linear_arrays(fc: nn.Linear) -> Tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(fc.weight.detach().cpu().to(torch.float32).numpy())
    b = np.ascontiguousarray(fc.bias.detach().cpu().to(torch.float32).numpy())
    return w, b


def fuse_shmoo_strip_net_weights(net: ShmooStripNet) -> Dict[str, np.ndarray]:
    """Extract all fused float32 parameter arrays and metadata for NPZ serialization."""
    was_training = net.training
    net.eval()
    try:
        payload: Dict[str, np.ndarray] = {
            "arch": np.asarray(ARCH_V2),
            "format_version": np.asarray(NPZ_FORMAT_VERSION, dtype=np.int32),
            "in_channels": np.asarray(int(net.in_channels), dtype=np.int32),
            "label_names": np.asarray(list(LABEL_NAMES)),
        }
        payload["stem_w"], payload["stem_b"] = fuse_conv_bn(net.stem[0], net.stem[1])

        for prefix, block in (("b1", net.block1), ("b2", net.block2)):
            payload[f"{prefix}_c1_w"], payload[f"{prefix}_c1_b"] = fuse_conv_bn(
                block.conv1, block.bn1
            )
            payload[f"{prefix}_c2_w"], payload[f"{prefix}_c2_b"] = fuse_conv_bn(
                block.conv2, block.bn2
            )
            payload[f"{prefix}_se1_w"], payload[f"{prefix}_se1_b"] = _linear_arrays(
                block.se_fc1
            )
            payload[f"{prefix}_se2_w"], payload[f"{prefix}_se2_b"] = _linear_arrays(
                block.se_fc2
            )
            if not isinstance(block.skip, nn.Identity):
                payload[f"{prefix}_skip_w"], payload[f"{prefix}_skip_b"] = fuse_conv_bn(
                    block.skip[0], block.skip[1]
                )

        payload["row_w"], payload["row_b"] = fuse_conv_bn(
            net.row_conv[0], net.row_conv[1]
        )
        payload["col_w"], payload["col_b"] = fuse_conv_bn(
            net.col_conv[0], net.col_conv[1]
        )
        payload["fc_w"], payload["fc_b"] = _linear_arrays(net.fc_hidden)
        payload["head_pf_w"], payload["head_pf_b"] = _linear_arrays(net.head_pf)
        payload["head_def_w"], payload["head_def_b"] = _linear_arrays(net.head_defects)
        return payload
    finally:
        net.train(was_training)


def verify_npz_parity(
    net: ShmooStripNet,
    np_engine: NumpyShmooStripNet,
    sizes: Sequence[Tuple[int, int]] = DEFAULT_PARITY_SIZES,
    batch_size: int = 4,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    seed: int = 0,
) -> dict:
    """Verify PyTorch eval() vs pure-NumPy logits and probabilities across sizes.

    The PyTorch reference runs on a temporary CPU FP32 clone so CUDA TF32
    truncation cannot cause spurious failures, and the original ``net`` keeps
    its device and training state untouched.
    """
    ref_net = copy.deepcopy(net).to(device="cpu", dtype=torch.float32)
    ref_net.eval()
    rng = np.random.default_rng(seed)
    max_logit_diff = 0.0
    max_prob_diff = 0.0
    with torch.no_grad():
        for h, w in sizes:
            batches = [
                rng.standard_normal(
                    (batch_size, ref_net.in_channels, h, w)
                ).astype(np.float32)
            ]
            if ref_net.in_channels == 4:
                grids = [
                    rng.integers(0, 2, size=(h, w)) for _ in range(batch_size)
                ]
                batches.append(
                    np.stack([
                        build_4ch_array(g, (h // 2, w // 2)) for g in grids
                    ]).astype(np.float32)
                )
            for arr in batches:
                t_logits = (
                    ref_net(torch.from_numpy(arr))
                    .detach()
                    .cpu()
                    .numpy()
                )
                n_logits = np_engine(arr)
                logit_diff = float(np.max(np.abs(t_logits - n_logits)))
                max_logit_diff = max(max_logit_diff, logit_diff)
                if not np.allclose(t_logits, n_logits, rtol=rtol, atol=atol):
                    raise AssertionError(
                        f"Logit parity failed for shape {(h, w)}: "
                        f"max_abs_diff={logit_diff:.3e} (atol={atol}, rtol={rtol})"
                    )

                _, t_probs = decode_predictions_np(t_logits)
                _, n_probs = decode_predictions_np(n_logits)
                prob_diff = float(np.max(np.abs(t_probs - n_probs)))
                max_prob_diff = max(max_prob_diff, prob_diff)
                if not np.allclose(t_probs, n_probs, rtol=0.0, atol=atol):
                    raise AssertionError(
                        f"Probability parity failed for shape {(h, w)}: "
                        f"max_abs_diff={prob_diff:.3e} (atol={atol})"
                    )

    return {
        "max_logit_abs_diff": max_logit_diff,
        "max_prob_abs_diff": max_prob_diff,
        "checked_sizes": [f"{h}x{w}" for h, w in sizes],
    }


def export_shmoo_strip_net_npz(
    net: ShmooStripNet,
    npz_path: str,
    verify: bool = True,
    atol: float = 1e-5,
) -> dict:
    """Export an in-memory ShmooStripNet to a compressed pickle-free .npz file.

    The file is written to a temporary sibling path, validated, and only then
    atomically moved into place so a failed parity check leaves no bad output.
    """
    out_dir = os.path.dirname(os.path.abspath(npz_path))
    os.makedirs(out_dir, exist_ok=True)
    payload = fuse_shmoo_strip_net_weights(net)
    tmp_path = f"{npz_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(f, **payload)
        np_engine = NumpyShmooStripNet.from_npz(tmp_path)
        if verify:
            stats = verify_npz_parity(net, np_engine, atol=atol, rtol=atol)
        else:
            stats = {
                "max_logit_abs_diff": 0.0,
                "max_prob_abs_diff": 0.0,
                "checked_sizes": [],
            }
        os.replace(tmp_path, npz_path)
        return stats
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def export_v2_checkpoint_to_npz(
    pth_path: str,
    npz_path: Optional[str] = None,
    verify: bool = True,
    atol: float = 1e-5,
) -> Tuple[str, dict]:
    """Load a V2 .pth checkpoint on CPU, fold Conv+BN, save .npz, and verify parity."""
    net, arch = load_model_auto(pth_path, torch.device("cpu"))
    if arch != ARCH_V2 or not isinstance(net, ShmooStripNet):
        raise ValueError(
            f"Only V2 ({ARCH_V2}) checkpoints can be exported to .npz; "
            f"got arch={arch!r} from {pth_path}"
        )
    resolved_npz = npz_path or (os.path.splitext(pth_path)[0] + ".npz")
    stats = export_shmoo_strip_net_npz(
        net, resolved_npz, verify=verify, atol=atol
    )
    return resolved_npz, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fuse ShmooStripNet V2 (.pth) Conv+BN into pure-NumPy (.npz)"
    )
    parser.add_argument("--input", required=True, help="Input V2 .pth checkpoint")
    parser.add_argument(
        "--output", default=None, help="Output .npz path (default: <input_stem>.npz)"
    )
    parser.add_argument(
        "--atol", type=float, default=1e-5, help="Parity check atol (default: 1e-5)"
    )
    args = parser.parse_args()
    out_path, stats = export_v2_checkpoint_to_npz(
        args.input, args.output, verify=True, atol=args.atol
    )
    print(
        f"Exported fused V2 model to {out_path} "
        f"(max_logit_diff={stats['max_logit_abs_diff']:.2e}, "
        f"max_prob_diff={stats['max_prob_abs_diff']:.2e})"
    )


if __name__ == "__main__":
    main()
