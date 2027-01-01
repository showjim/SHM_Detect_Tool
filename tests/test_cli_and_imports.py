# -*- coding: utf-8 -*-
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import shm_detect_tool
from shm_detect_tool import backend as shm_backend
from tests.xlsx_reader import read_xlsx

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "shm_detect_tool" / "state_dict.pth"


def _run_python(code):
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_version_exposed():
    assert isinstance(shm_detect_tool.__version__, str)
    assert shm_detect_tool.__version__


def test_webapp_import_and_model_load_without_torch_or_qt():
    result = _run_python(
        "import sys\n"
        "BLOCKED = {'PyQt' + '5', 'qt' + 'awesome', 'torch'}\n"
        "class Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'{fullname} blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import SHM_Detect_Tool_webapp as webapp\n"
        "from shm_detect_tool.net.infer_numpy import NumpyShmooStripNet\n"
        "assert webapp.DEFAULT_MODEL.endswith('state_dict_v2.npz'), webapp.DEFAULT_MODEL\n"
        "model = webapp.load_cached_model(webapp.DEFAULT_MODEL)\n"
        "assert isinstance(model, NumpyShmooStripNet), type(model)\n"
        "assert 'torch' not in sys.modules\n"
        "print('webapp torch-free import+load OK')\n"
    )
    assert result.returncode == 0, result.stderr
    assert "webapp torch-free import+load OK" in result.stdout


def test_backend_import_without_optional_heavy_deps():
    result = _run_python(
        "import sys\n"
        "BLOCKED = {\n"
        "    'PyQt' + '5', 'qt' + 'awesome', 'torch', 'torch' + 'vision', 'matplotlib',\n"
        "    'open' + 'pyxl', 'scip' + 'y', 'pandas',\n"
        "}\n"
        "class Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'{fullname} blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import shm_detect_tool\n"
        "from shm_detect_tool import backend, cli, models, parser, ate_rules, report, net\n"
        "from shm_detect_tool.Source import CharDataCorrelation\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'pandas' not in sys.modules\n"
        "assert cli.DEFAULT_MODEL.endswith('state_dict_v2.npz'), cli.DEFAULT_MODEL\n"
        "print('Clean core import OK, version =', shm_detect_tool.__version__)\n"
    )
    assert result.returncode == 0, result.stderr
    assert "Clean core import OK" in result.stdout


def test_cli_gui_subcommand_dispatches(monkeypatch):
    from shm_detect_tool import cli
    from shm_detect_tool import gui as gui_module

    calls = []
    monkeypatch.setattr(gui_module, "main", lambda: calls.append("gui"))
    monkeypatch.setattr(sys, "argv", ["shm-detect", "gui"])
    cli.main()
    assert calls == ["gui"]


def test_cli_train_resolves_arch_defaults(monkeypatch):
    from shm_detect_tool import cli

    calls = []

    def fake_train_model(**kwargs):
        calls.append(kwargs)
        return None, None

    monkeypatch.setattr(cli.shm_backend, "train_model", fake_train_model)

    monkeypatch.setattr(sys, "argv", ["shm-detect", "train", "--arch", "v2"])
    cli.main()
    assert calls[-1]["epochs"] == 80
    assert calls[-1]["lr"] == 2e-3
    assert calls[-1]["batch_size"] == 64
    assert calls[-1]["output_path"] == "./state_dict_v2.pth"

    monkeypatch.setattr(sys, "argv", ["shm-detect", "train", "--arch", "v1"])
    cli.main()
    assert calls[-1]["epochs"] == 60
    assert calls[-1]["lr"] == 0.0014
    assert calls[-1]["batch_size"] == 100
    assert calls[-1]["output_path"] == "./state_dict.pth"

    monkeypatch.setattr(
        sys, "argv",
        ["shm-detect", "train", "--arch", "v2", "--epochs", "7"])
    cli.main()
    assert calls[-1]["epochs"] == 7


def test_cli_train_plot_out_saves_png(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    import numpy as np
    from shm_detect_tool import cli

    rng = np.random.default_rng(13)
    grids = []
    for _ in range(16):
        grids.append([
            ["P" if value else "." for value in rng.integers(0, 2, size=11)]
            for _ in range(11)
        ])
    labels = ["Pass" if i % 2 == 0 else "Fail-Hole" for i in range(16)]
    dataset = tmp_path / "small.csv"
    with open(dataset, "w", encoding="utf-8") as fh:
        for label, grid in zip(labels, grids):
            fh.write(label + "," * 10 + "\n")
            for row in grid:
                fh.write(",".join(row) + "\n")
    output = tmp_path / "trained.pth"
    plot_out = tmp_path / "summary.png"

    monkeypatch.setattr(sys, "argv", [
        "shm-detect", "train",
        "--dataset", str(dataset),
        "--arch", "v2",
        "--epochs", "1",
        "--batch-size", "8",
        "--output", str(output),
        "--plot-out", str(plot_out),
    ])
    cli.main()

    assert output.exists()
    assert plot_out.exists()
    data = plot_out.read_bytes()
    assert len(data) > 1000
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_analyse_end_to_end(tmp_path):
    config = {
        "keyword_site": "Site: ",
        "keyword_item": "_SHM:",
        "keyword_start": "Tcoef(%)",
        "keyword_end": "Vcoef(%)",
        "keyword_pass": "P|\\*",
        "keyword_fail": "\\.|#",
        "keyword_y_axis_pos": "left",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    lines = [
        "Example_SHM:",
        "Site: 0",
        "Pat_Name: demo.pat",
        "Tcoef(%)",
    ]
    for i in range(11):
        symbols = ["P"] * 11
        if i == 0:
            symbols[-1] = "."
        lines.append("\t%.1f\t%s" % (1.0 - i * 0.05, "\t".join(symbols)))
    lines.append(
        "\t\t" + "\t".join("%.2f" % (0.1 * (c + 1)) for c in range(11))
        + "\t:Vcoef(%)"
    )
    log_path = tmp_path / "shmoo_log.txt"
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report_path = shm_backend.analyse_shmoo(
        log_path=str(log_path),
        config=json.loads(config_path.read_text(encoding="utf-8")),
        model_path=str(DEFAULT_MODEL),
        cleanup_csv=True,
        logger=lambda *a, **k: None,
    )

    assert report_path == str(log_path) + "_report.xlsx"
    assert os.path.exists(report_path)
    sheet_names, _ = read_xlsx(report_path)
    assert sheet_names == ["Summary", "SHM Result"]
    assert not os.path.exists(str(log_path) + "_tmp_file.csv")
    assert not list(tmp_path.glob("*_tmp_file.csv"))
