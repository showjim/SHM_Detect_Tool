# -*- coding: utf-8 -*-
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from shm_detect_tool.net.features import ARCH_V1, ARCH_V2, build_4ch_array

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_DICT_PATH = REPO_ROOT / "shm_detect_tool" / "state_dict.pth"


def test_net_package_lazy_import_without_torch_eager_load():
    code = (
        "import sys\n"
        "class BlockTorch:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ImportError('torch import blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockTorch())\n"
        "from shm_detect_tool.net.features import build_4ch_array\n"
        "arr = build_4ch_array([[1, 0], [1, 1]], (0, 0))\n"
        "assert arr.shape == (4, 2, 2)\n"
        "assert 'torch' not in sys.modules\n"
        "print('torch-free features import OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "torch-free features import OK" in result.stdout


def test_build_4ch_array_channels_and_nominal_clamping():
    grid = [[1, 0, 1], [0, 1, 0]]
    arr = build_4ch_array(grid, (99, -5))

    assert arr.shape == (4, 2, 3)
    assert arr.dtype == np.float32
    np.testing.assert_array_equal(arr[0], [[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])
    np.testing.assert_array_equal(arr[1], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(arr[2], [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    np.testing.assert_allclose(arr[3], [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])

    with pytest.raises(ValueError):
        build_4ch_array([])


def test_exact_adaptive_pooling_matches_pytorch_reference():
    from shm_detect_tool.net.shmoo_strip_net import (
        adaptive_avg_pool1d_exact,
        adaptive_avg_pool2d_exact,
        adaptive_max_pool2d_exact,
    )

    x1 = torch.arange(11, dtype=torch.float32).reshape(1, 1, 11)
    assert torch.allclose(
        adaptive_avg_pool1d_exact(x1, 4),
        F.adaptive_avg_pool1d(x1, 4),
    )
    assert torch.allclose(
        adaptive_avg_pool1d_exact(x1, 2),
        F.adaptive_avg_pool1d(x1, 2),
    )

    for in_hw, out_hw in [((5, 7), (2, 4)), ((11, 11), (2, 2)),
                          ((15, 21), (4, 4))]:
        x = torch.randn(2, 3, *in_hw)
        expected_avg = F.adaptive_avg_pool2d(x, out_hw)
        expected_max = F.adaptive_max_pool2d(x, out_hw)
        assert torch.allclose(
            adaptive_avg_pool2d_exact(x, out_hw), expected_avg, atol=1e-6)
        assert torch.allclose(
            adaptive_max_pool2d_exact(x, out_hw), expected_max)


def _devices():
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "shape", [(5, 5), (7, 7), (11, 11), (15, 21), (21, 21)])
def test_shmoo_strip_net_variable_sizes_and_mps_safety(device, shape):
    from shm_detect_tool.net.shmoo_strip_net import ShmooStripNet

    torch.manual_seed(0)
    net = ShmooStripNet().to(device)
    net.eval()
    x = torch.randn(2, 4, *shape, device=device)
    with torch.no_grad():
        logits = net(x)

    assert logits.shape == (2, 6)
    assert torch.isfinite(logits).all()
    assert torch.equal(logits[:, 0], -logits[:, 1])


def test_save_and_load_v2_checkpoint_sanitizes_numpy_scalars(tmp_path):
    from shm_detect_tool.net.shmoo_strip_net import (
        ShmooStripNet,
        load_model_auto,
        save_v2_checkpoint,
    )

    net = ShmooStripNet()
    ckpt_path = tmp_path / "v2.pth"
    metrics = {
        "exact": np.float64(0.97),
        "epochs": np.int64(80),
        "nested": {"recall": [np.float32(0.5), np.int64(2)]},
    }
    save_v2_checkpoint(net, str(ckpt_path), metrics=metrics)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert payload["arch"] == ARCH_V2
    assert type(payload["metrics"]["exact"]) is float
    assert type(payload["metrics"]["epochs"]) is int
    assert type(payload["metrics"]["nested"]["recall"][1]) is int

    loaded, arch = load_model_auto(str(ckpt_path), torch.device("cpu"))
    assert arch == ARCH_V2
    assert loaded.in_channels == 4

    v1_net, v1_arch = load_model_auto(
        str(STATE_DICT_PATH), torch.device("cpu"))
    assert v1_arch == ARCH_V1
    with torch.no_grad():
        assert v1_net(torch.randn(2, 1, 11, 11)).shape == (2, 6)


def _make_mixed_plots():
    from shm_detect_tool.models import ShmooPlot

    rng = np.random.default_rng(11)
    specs = [("P0", 7, 9), ("P1", 11, 11), ("P2", 15, 21), ("P3", 7, 9)]
    plots = []
    for name, height, width in specs:
        grid = rng.integers(0, 2, size=(height, width)).tolist()
        nom = (height // 2, width // 2)
        grid[nom[0]][nom[1]] = 1
        plots.append(ShmooPlot(
            instance=name, site="0", binary_grid=grid, nominal_pos=nom))
    return plots


def test_run_batched_inference_supports_both_v1_and_v2():
    from shm_detect_tool import backend
    from shm_detect_tool.ate_rules import normalize_plot_orientation
    from shm_detect_tool.Source import src_pytorch_public as src

    config = {"x_pass_dir": "high", "y_pass_dir": "high"}
    plots = _make_mixed_plots()

    model_v1, arch_v1 = backend._load_model(
        str(STATE_DICT_PATH), torch.device("cpu"))
    assert arch_v1 == ARCH_V1
    # Use a freshly initialized V2 net through the same inference contract.
    from shm_detect_tool.net.shmoo_strip_net import ShmooStripNet
    model_v2 = ShmooStripNet().eval()

    for net, expected_channels, arch in (
            (model_v1, 1, ARCH_V1), (model_v2, 4, ARCH_V2)):
        results = backend.run_batched_inference(plots, config, net)
        assert [r.plot.instance for r in results] == [
            p.instance for p in plots]
        for plot, res in zip(plots, results):
            grid, nom, _, _ = normalize_plot_orientation(plot, config)
            if expected_channels == 4:
                arr = build_4ch_array(grid, nom)
                tensor = torch.from_numpy(arr[None, ...].astype(np.float32))
            else:
                tensor = torch.tensor(
                    grid, dtype=torch.float32)[None, None, ...]
            with torch.no_grad():
                logits = net(tensor)
            preds, probs = src.decode_predictions(logits)
            assert res.cnn_preds == [int(v) for v in preds[0].numpy()]
            assert res.cnn_probs == pytest.approx(
                [float(v) for v in probs[0].numpy()], abs=1e-5)
            assert res.cnn_label == src.get_custom_shm_labels(
                preds.numpy(), "A")[0]


def test_backend_train_model_defaults_to_v1():
    import inspect
    from shm_detect_tool import backend

    sig = inspect.signature(backend.train_model)
    assert sig.parameters["arch"].default == "v1"
