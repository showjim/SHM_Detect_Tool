# -*- coding: utf-8 -*-
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from shm_detect_tool import backend, cli
from shm_detect_tool.net.export_npz import (
    export_shmoo_strip_net_npz,
    export_v2_checkpoint_to_npz,
)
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
from shm_detect_tool.net.shmoo_strip_net import ShmooStripNet, load_model_auto
from shm_detect_tool.net.train_v2 import (
    build_canonical_smoke_cases,
    train_v2_model,
)
from shm_detect_tool.parser import parse_shm_log
from tests.xlsx_reader import read_xlsx

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_PTH = REPO_ROOT / "shm_detect_tool" / "state_dict_v2.pth"
V2_NPZ = REPO_ROOT / "shm_detect_tool" / "state_dict_v2.npz"
V1_PTH = REPO_ROOT / "shm_detect_tool" / "state_dict.pth"
SAMPLE_DIR = REPO_ROOT / "sample"
SAMPLE_S2S_LOG = SAMPLE_DIR / "sample_s2s.txt"
SAMPLE_S2S_CONFIG = SAMPLE_DIR / "SHM_keywords_setting_s2s.json"
SAMPLE_CHAR_LOG = SAMPLE_DIR / "sample_char_studio.txt"
SAMPLE_CHAR_CONFIG = SAMPLE_DIR / "SHM_keywords_setting_char.json"

FOLD_SIZES = [
    (1, 1), (3, 4), (5, 5), (7, 7), (11, 11),
    (15, 15), (21, 21), (11, 21), (31, 15),
]


def _make_random_bn_net(seed: int = 17) -> ShmooStripNet:
    """Build a ShmooStripNet whose BatchNorm layers have non-trivial stats."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1000)
    net = ShmooStripNet()
    with torch.no_grad():
        bn_count = 0
        for module in net.modules():
            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                bn_count += 1
                n = module.num_features
                module.running_mean.copy_(torch.randn(n, generator=gen) * 0.5)
                module.running_var.copy_(torch.rand(n, generator=gen) * 2.3 + 0.2)
                module.weight.copy_(torch.rand(n, generator=gen) * 1.3 + 0.5)
                module.bias.copy_(torch.randn(n, generator=gen) * 0.5)
    assert bn_count == 8
    net.eval()
    return net


def _write_shmoo_csv(path, samples):
    """Write (label, 11x11 symbol grid) samples in the training CSV format."""
    with open(path, "w", encoding="utf-8") as f:
        for label, grid in samples:
            f.write(label + "," * 10 + "\n")
            for row in grid:
                f.write(",".join(row) + "\n")


def _unique_random_grids(n, seed=0):
    rng = np.random.default_rng(seed)
    grids = []
    for _ in range(n):
        grid = [["P" if value else "." for value in rng.integers(0, 2, size=11)]
                for _ in range(11)]
        grids.append(grid)
    return grids


@pytest.mark.parametrize("batch_size", [1, 7])
@pytest.mark.parametrize("size", FOLD_SIZES)
def test_conv_bn_folding_random_bn_stats_multi_size_allclose(
    tmp_path, size, batch_size
):
    height, width = size
    net = _make_random_bn_net(seed=17)
    npz_path = tmp_path / f"fused_{height}x{width}_b{batch_size}.npz"
    export_shmoo_strip_net_npz(net, str(npz_path), verify=False)
    engine = NumpyShmooStripNet.from_npz(str(npz_path))

    rng = np.random.default_rng(100 + height * 31 + width * 7 + batch_size)
    arr = rng.standard_normal(
        (batch_size, 4, height, width)).astype(np.float32)
    with torch.no_grad():
        torch_logits = net(torch.from_numpy(arr)).cpu().numpy()
    numpy_logits = engine(arr)

    assert np.allclose(torch_logits, numpy_logits, atol=1e-5)
    torch_preds, torch_probs = decode_predictions_np(torch_logits)
    numpy_preds, numpy_probs = decode_predictions_np(numpy_logits)
    assert np.array_equal(torch_preds, numpy_preds)
    assert np.allclose(torch_probs, numpy_probs, rtol=0.0, atol=1e-5)
    assert np.array_equal(numpy_logits[:, 0], -numpy_logits[:, 1])


def test_bundled_v2_pth_and_npz_parity_multi_size_smoke_and_sample_logs():
    assert V2_PTH.exists(), "bundled state_dict_v2.pth is missing"
    assert V2_NPZ.exists(), "bundled state_dict_v2.npz is missing"
    with np.load(V2_NPZ, allow_pickle=False) as data:
        assert data["arch"].item() == ARCH_V2
        assert int(data["format_version"].item()) == 1
        assert int(data["in_channels"].item()) == 4
        assert data["label_names"].tolist() == LABEL_NAMES

    torch_net, arch = load_model_auto(str(V2_PTH), torch.device("cpu"))
    assert arch == ARCH_V2
    np_engine = NumpyShmooStripNet.from_npz(str(V2_NPZ))

    sizes = [
        (5, 5), (7, 7), (9, 9), (11, 11), (15, 15),
        (21, 21), (11, 15), (15, 11), (11, 21), (31, 15),
    ]
    rng = np.random.default_rng(2026)
    for height, width in sizes:
        grids = [rng.integers(0, 2, size=(height, width)) for _ in range(4)]
        arr = np.stack([
            build_4ch_array(g, (height // 2, width // 2)) for g in grids
        ]).astype(np.float32)
        with torch.no_grad():
            torch_logits = torch_net(torch.from_numpy(arr)).cpu().numpy()
        numpy_logits = np_engine(arr)
        assert np.allclose(torch_logits, numpy_logits, atol=1e-5), (height, width)
        torch_preds, torch_probs = decode_predictions_np(torch_logits)
        numpy_preds, numpy_probs = decode_predictions_np(numpy_logits)
        assert np.array_equal(torch_preds, numpy_preds), (height, width)
        assert np.allclose(torch_probs, numpy_probs, rtol=0.0, atol=1e-5)

    # Six canonical zero-ambiguity ATE smoke images: 6/6 correct.
    smoke = build_canonical_smoke_cases()
    assert len(smoke) == 6
    by_shape = {}
    for name, grid, nom, y in smoke:
        by_shape.setdefault(grid.shape, []).append((name, grid, nom, y))
    smoke_ok = 0
    for items in by_shape.values():
        arr = np.stack([
            build_4ch_array(grid, nom) for _, grid, nom, _ in items
        ]).astype(np.float32)
        with torch.no_grad():
            t_preds, _ = decode_predictions_np(
                torch_net(torch.from_numpy(arr)).cpu().numpy())
        n_preds, _ = decode_predictions_np(np_engine(arr))
        assert np.array_equal(t_preds, n_preds)
        for k, (_, _, _, y) in enumerate(items):
            assert np.array_equal(n_preds[k], y.astype(np.float32))
            smoke_ok += 1
    assert smoke_ok == 6

    # Synthetic sample logs: 6 S2S + 4 CHAR Studio = 10 plots must match 100%.
    cases = [
        (SAMPLE_S2S_LOG, SAMPLE_S2S_CONFIG, 6),
        (SAMPLE_CHAR_LOG, SAMPLE_CHAR_CONFIG, 4),
    ]
    total = 0
    for log_path, cfg_path, expected in cases:
        with open(cfg_path, encoding="utf-8") as f:
            config = json.load(f)
        plots, _ = parse_shm_log(
            str(log_path), config, logger=lambda *a, **k: None)
        assert len(plots) == expected
        torch_results = backend.run_batched_inference(plots, config, torch_net)
        numpy_results = backend.run_batched_inference(plots, config, np_engine)
        assert len(torch_results) == len(numpy_results) == expected
        for tr, nr in zip(torch_results, numpy_results):
            assert tr.cnn_preds == nr.cnn_preds
            assert tr.cnn_label == nr.cnn_label
            assert tr.decision == nr.decision
            assert tr.decision_reason == nr.decision_reason
            assert np.allclose(
                tr.cnn_probs, nr.cnn_probs, rtol=0.0, atol=1e-5)
        total += expected
    assert total == 10


def test_export_npz_failure_is_atomic_and_cleans_tmp_file(tmp_path):
    net = _make_random_bn_net(seed=17)
    npz_path = tmp_path / "fused_fail.npz"

    with pytest.raises(AssertionError):
        export_shmoo_strip_net_npz(
            net, str(npz_path), verify=True, atol=0.0)

    assert not npz_path.exists()
    assert list(tmp_path.glob("fused_fail.npz.tmp.*")) == []


def test_decode_predictions_np_and_format_labels_edge_cases():
    from shm_detect_tool.Source import src_pytorch_public as src

    cases = np.array([
        [-0.148, -0.031, -3.41, -2.243, 0.659, -2.167],
        [0.0, 0.0, 0.1, -0.1, 0.1, -0.1],
        [-500.0, 500.0, -500.0, 500.0, -500.0, 500.0],
    ], dtype=np.float32)
    original = cases.copy()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        preds_np, probs_np = decode_predictions_np(cases)
    assert caught == [], [str(w.message) for w in caught]
    np.testing.assert_array_equal(cases, original)

    tensor = torch.from_numpy(cases.copy())
    original_tensor = tensor.clone()
    preds_t, probs_t = src.decode_predictions(tensor)
    assert torch.equal(tensor, original_tensor)

    np.testing.assert_array_equal(preds_np, preds_t.numpy())
    assert preds_np[0].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert preds_np[1].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    assert preds_np[2].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    assert np.all(np.isfinite(probs_np))
    assert np.all((probs_np >= 0.0) & (probs_np <= 1.0))
    np.testing.assert_allclose(
        probs_np, probs_t.numpy(), rtol=0.0, atol=1e-6)

    labels_np = format_shm_labels(preds_np, "A")
    labels_t = src.get_custom_shm_labels(preds_t.numpy(), "A")
    assert labels_np == labels_t
    assert labels_np[0] == "A: -Pass-Marginal"


def test_npz_security_and_invalid_checkpoint_errors(tmp_path):
    no_arch = tmp_path / "no_arch.npz"
    with open(no_arch, "wb") as f:
        np.savez_compressed(f, foo=np.asarray(1))
    with pytest.raises(ValueError, match="missing 'arch'"):
        NumpyShmooStripNet.from_npz(str(no_arch))

    forged = tmp_path / "forged_arch.npz"
    with open(forged, "wb") as f:
        np.savez_compressed(f, arch=np.asarray(ARCH_V1))
    with pytest.raises(ValueError, match="Unsupported NPZ model arch"):
        NumpyShmooStripNet.from_npz(str(forged))

    missing = tmp_path / "missing_weights.npz"
    with open(missing, "wb") as f:
        np.savez_compressed(
            f,
            arch=np.asarray(ARCH_V2),
            format_version=np.asarray(1, dtype=np.int32),
            in_channels=np.asarray(4, dtype=np.int32),
            label_names=np.asarray(LABEL_NAMES),
        )
    with pytest.raises(ValueError, match="Missing required fused NPZ weights"):
        NumpyShmooStripNet.from_npz(str(missing))

    pickled = tmp_path / "pickled_payload.npz"
    with open(pickled, "wb") as f:
        np.savez_compressed(
            f,
            arch=np.asarray(ARCH_V2),
            evil=np.array([{"x": 1}], dtype=object),
        )
    with pytest.raises(ValueError):
        NumpyShmooStripNet.from_npz(str(pickled))

    out_npz = tmp_path / "v1_export.npz"
    with pytest.raises(ValueError, match="Only V2"):
        export_v2_checkpoint_to_npz(str(V1_PTH), str(out_npz))
    assert not out_npz.exists()

    # Optional residual skip connections must come as a complete weight/bias pair.
    with np.load(V2_NPZ, allow_pickle=False) as data:
        meta_keys = {"arch", "format_version", "in_channels", "label_names"}
        base_weights = {
            k: data[k] for k in data.files if k not in meta_keys
        }
    half_skip = dict(base_weights)
    half_skip.pop("b1_skip_b", None)
    assert "b1_skip_w" in half_skip
    with pytest.raises(ValueError, match="Mismatched skip weight/bias pair for b1"):
        NumpyShmooStripNet(weights=half_skip)
    half_skip_bias = dict(base_weights)
    half_skip_bias["b2_skip_w"] = np.zeros((4, 4), dtype=np.float32)
    assert "b2_skip_b" not in half_skip_bias
    with pytest.raises(ValueError, match="Mismatched skip weight/bias pair for b2"):
        NumpyShmooStripNet(weights=half_skip_bias)


def test_train_v2_auto_exports_companion_npz_and_cli_export(
    tmp_path, monkeypatch, capsys
):
    grids = _unique_random_grids(16, seed=11)
    labels = ["Pass" if i % 2 == 0 else "Fail-Hole" for i in range(16)]
    dataset_path = tmp_path / "small.csv"
    _write_shmoo_csv(dataset_path, list(zip(labels, grids)))

    pth_path = tmp_path / "auto_v2.pth"
    npz_path = tmp_path / "auto_v2.npz"
    net, _ = train_v2_model(
        str(dataset_path),
        str(pth_path),
        epochs=2,
        batch_size=8,
        val_ratio=0.25,
        anchor_per_type=1,
        logger=lambda *a, **k: None,
    )
    assert isinstance(net, ShmooStripNet)
    assert pth_path.exists()
    assert npz_path.exists()

    loaded_net, arch = load_model_auto(str(pth_path), torch.device("cpu"))
    assert arch == ARCH_V2
    engine = NumpyShmooStripNet.from_npz(str(npz_path))
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((3, 4, 11, 11)).astype(np.float32)
    with torch.no_grad():
        torch_logits = loaded_net(torch.from_numpy(arr)).cpu().numpy()
    numpy_logits = engine(arr)
    assert np.allclose(torch_logits, numpy_logits, atol=1e-5)

    # Passing an .npz output path writes both siblings with the same stem.
    stem_npz = tmp_path / "stem_out.npz"
    train_v2_model(
        str(dataset_path),
        str(stem_npz),
        epochs=1,
        batch_size=8,
        val_ratio=0.25,
        anchor_per_type=1,
        logger=lambda *a, **k: None,
    )
    assert stem_npz.exists()
    assert (tmp_path / "stem_out.pth").exists()

    # CLI export subcommand.
    custom_npz = tmp_path / "custom_export.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "shm-detect", "export",
            "--input", str(pth_path),
            "--output", str(custom_npz),
        ],
    )
    cli.main()
    assert custom_npz.exists()
    custom_engine = NumpyShmooStripNet.from_npz(str(custom_npz))
    assert custom_engine(arr).shape == (3, 6)
    out = capsys.readouterr().out
    assert "Exported fused V2 model" in out


def test_zero_torch_subprocess_full_pipeline_and_actionable_errors(tmp_path):
    log_backend = tmp_path / "s2s_backend.txt"
    log_cli = tmp_path / "s2s_cli.txt"
    log_backend.write_bytes(SAMPLE_S2S_LOG.read_bytes())
    log_cli.write_bytes(SAMPLE_S2S_LOG.read_bytes())
    config_path = tmp_path / "s2s_config.json"
    config_path.write_bytes(SAMPLE_S2S_CONFIG.read_bytes())

    corr_log = tmp_path / "corr_log.txt"
    corr_lines = []
    for site in (0, 1):
        corr_lines.extend([
            "_SHM:Item_A",
            f"Site: {site}",
            "Pat_Name: demo.pat",
            "Tcoef(%)",
            "\t1.0\tP\tP\tP",
            "\t0.5\tP\t.\tP",
            "\t\t0.1\t0.2\t0.3\t:Vcoef(%)",
            "",
        ])
    corr_log.write_text("\n".join(corr_lines) + "\n", encoding="utf-8")

    out_pth = tmp_path / "should_not_exist.pth"
    out_npz = tmp_path / "should_not_exist.npz"

    code = f"""
import contextlib
import glob
import io
import json
import os
import sys

BLOCKED = {{
    'torch',
    'torch' + 'vision',
    'PyQt' + '5',
    'qt' + 'awesome',
    'matplotlib',
    'open' + 'pyxl',
    'scip' + 'y',
    'pandas',
}}


class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise ImportError(f'{{fullname}} blocked in zero-torch verification')
        return None


sys.meta_path.insert(0, Blocker())

import shm_detect_tool
from shm_detect_tool import backend, cli, net
assert 'torch' not in sys.modules
assert cli.DEFAULT_MODEL.endswith('state_dict_v2.npz'), cli.DEFAULT_MODEL

from tests.xlsx_reader import read_xlsx

LOG_BACKEND = {str(log_backend)!r}
LOG_CLI = {str(log_cli)!r}
CORR_LOG = {str(corr_log)!r}
CONFIG_PATH = {str(config_path)!r}
V2_PTH = {str(V2_PTH)!r}
OUT_PTH = {str(out_pth)!r}
OUT_NPZ = {str(out_npz)!r}

with open(CONFIG_PATH, encoding='utf-8') as f:
    config = json.load(f)

# 1) backend.analyse_shmoo with the default NPZ model.
report1 = backend.analyse_shmoo(
    LOG_BACKEND, config, logger=lambda *a, **k: None)
assert report1 == LOG_BACKEND + '_report.xlsx', report1
assert os.path.exists(report1)
names1, sheets1 = read_xlsx(report1)
assert names1 == ['Summary', 'SHM Result'], names1
assert sheets1['Summary'][(2, 1)] == 'Total Shmoos'
assert sheets1['Summary'][(2, 2)] == 6
assert sheets1['Summary'][(11, 1)] == 'Instance'
assert sheets1['SHM Result'][(1, 1)] == 'Instance'
assert len(sheets1['SHM Result']) > 6

# 2) CLI analyse end-to-end.
sys.argv = [
    'shm-detect', 'analyse',
    '--file', LOG_CLI,
    '--config', CONFIG_PATH,
]
cli.main()
report2 = LOG_CLI + '_report.xlsx'
assert os.path.exists(report2)
names2, sheets2 = read_xlsx(report2)
assert names2 == ['Summary', 'SHM Result'], names2
assert sheets2['Summary'][(2, 2)] == 6
assert sheets2['SHM Result'][(1, 1)] == 'Instance'

# 3) CLI correlate end-to-end (report is written to cwd).
sys.argv = [
    'shm-detect', 'correlate',
    '--files', CORR_LOG,
    '--config', CONFIG_PATH,
]
cli.main()
corr_reports = sorted(glob.glob(os.path.join(os.getcwd(), 'shmplot_*.xlsx')))
assert corr_reports, 'no correlation report generated'
c_names, c_sheets = read_xlsx(corr_reports[-1])
assert c_names == ['Correlation Summary', 'Sheet'], c_names
assert c_sheets['Correlation Summary'][(1, 1)] == 'Rank'
assert c_sheets['Correlation Summary'][(2, 2)] == '_SHM:Item_A'
assert len(c_sheets['Correlation Summary']) > 6
assert c_sheets['Sheet'][(1, 1)] == CORR_LOG
assert c_sheets['Sheet'][(2, 1)] == '_SHM:Item_A'
assert len(c_sheets['Sheet']) > 20

# 4) Actionable ImportErrors without torch.
try:
    backend.load_inference_model(V2_PTH)
    raise AssertionError('expected ImportError for .pth without torch')
except ImportError as exc:
    assert 'shm-detect-tool[train]' in str(exc), str(exc)

try:
    backend.train_model(
        dataset_path='custom_SHM_data.csv', output_path=OUT_PTH, epochs=1)
    raise AssertionError('expected ImportError for train_model without torch')
except ImportError as exc:
    assert 'shm-detect-tool[train]' in str(exc), str(exc)

for argv in (
    ['shm-detect', 'analyse', '--file', LOG_BACKEND, '--config', CONFIG_PATH, '--model', V2_PTH],
    ['shm-detect', 'export', '--input', V2_PTH, '--output', OUT_NPZ],
    ['shm-detect', 'train', '--dataset', 'custom_SHM_data.csv', '--output', OUT_PTH, '--epochs', '1'],
):
    buf = io.StringIO()
    sys.argv = argv
    try:
        with contextlib.redirect_stderr(buf):
            cli.main()
        raise AssertionError('expected SystemExit for ' + ' '.join(argv))
    except SystemExit as exc:
        assert exc.code == 1, exc.code
    assert 'shm-detect-tool[train]' in buf.getvalue(), buf.getvalue()

assert not os.path.exists(OUT_PTH)
assert not os.path.exists(OUT_NPZ)
assert 'torch' not in sys.modules
print('ZERO_TORCH_E2E_OK')
"""
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "ZERO_TORCH_E2E_OK" in result.stdout
