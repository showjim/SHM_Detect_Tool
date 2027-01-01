# -*- coding: utf-8 -*-
"""Headless-friendly tests for the zero-dependency tkinter/ttk desktop GUI."""

import builtins
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from shm_detect_tool import backend as shm_backend
from shm_detect_tool.gui import (
    DEFAULT_CONFIG_PATH,
    RecordingDialogAdapter,
    ShmDetectApp,
    ensure_tkinter,
    load_json_config,
    validate_analyse_inputs,
    validate_convert_inputs,
    validate_correlate_inputs,
    validate_export_inputs,
    validate_train_inputs,
)
from tests.xlsx_reader import read_xlsx

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_CONFIG = {
    "keyword_site": "Site: ",
    "keyword_item": "_SHM:",
    "keyword_start": "Tcoef(%)",
    "keyword_end": "Vcoef(%)",
    "keyword_pass": "P|\\*",
    "keyword_fail": "\\.|#",
    "keyword_y_axis_pos": "left",
}


def _write_config(tmp_path: Path, config=None) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config or BASE_CONFIG), encoding="utf-8")
    return path


def _write_analyse_log(
    tmp_path: Path,
    name: str = "shmoo_log.txt",
    instance: str = "Example_SHM:",
    site: int = 0,
) -> Path:
    lines = [instance, f"Site: {site}", "Pat_Name: demo.pat", "Tcoef(%)"]
    for i in range(11):
        symbols = ["P"] * 11
        if i == 0:
            symbols[-1] = "."
        lines.append("\t%.1f\t%s" % (1.0 - i * 0.05, "\t".join(symbols)))
    lines.append(
        "\t\t" + "\t".join("%.2f" % (0.1 * (c + 1)) for c in range(11))
        + "\t:Vcoef(%)"
    )
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_corr_log(
    tmp_path: Path,
    name: str,
    sites=(0, 1),
) -> Path:
    lines = []
    for site in sites:
        lines.extend([
            "_SHM:Item_A",
            f"Site: {site}",
            "Pat_Name: demo.pat",
            "Tcoef(%)",
            "\t1.0\tP\tP\tP",
            "\t0.5\tP\t.\tP",
            "\t\t0.1\t0.2\t0.3\t:Vcoef(%)",
            "",
        ])
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _unique_random_grids(n: int, seed: int = 0, size: int = 11):
    import numpy as np

    rng = np.random.default_rng(seed)
    grids = []
    for _ in range(n):
        grid = [
            ["P" if value else "." for value in rng.integers(0, 2, size=size)]
            for _ in range(size)
        ]
        grids.append(grid)
    return grids


def _write_training_csv(path: Path, samples) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for label, grid in samples:
            fh.write(label + "," * (len(grid[0]) - 1) + "\n")
            for row in grid:
                fh.write(",".join(row) + "\n")


@pytest.fixture
def tk_app():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display not available: {exc}")
    root.withdraw()
    dialog = RecordingDialogAdapter()
    app = ShmDetectApp(root, dialog_handler=dialog)
    try:
        yield app, dialog
    finally:
        app.on_close()


# ---------------------------------------------------------------------------
# Pure-Python validation helpers (run without _tkinter or $DISPLAY)
# ---------------------------------------------------------------------------

def test_load_json_config_valid_default_missing_and_invalid(tmp_path):
    default_cfg = load_json_config("")
    assert isinstance(default_cfg, dict) and default_cfg
    assert load_json_config("   ") == default_cfg
    assert load_json_config(None) == default_cfg
    assert DEFAULT_CONFIG_PATH.endswith("SHM_keywords_setting.json")

    cfg_path = _write_config(tmp_path)
    assert load_json_config(str(cfg_path)) == BASE_CONFIG

    with pytest.raises(FileNotFoundError):
        load_json_config(str(tmp_path / "missing.json"))

    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON config"):
        load_json_config(str(bad))

    array_json = tmp_path / "array.json"
    array_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_json_config(str(array_json))


def test_validate_analyse_inputs_normalizes_valid_values(tmp_path):
    cfg_path = _write_config(tmp_path)
    log_path = _write_analyse_log(tmp_path)

    log, config, model, gap, threshold = validate_analyse_inputs(
        f"  {log_path}  ", str(cfg_path), "", " 25 ", " 0.8 ",
    )
    assert log == str(log_path)
    assert config == BASE_CONFIG
    assert model == shm_backend.resolve_default_model_path()
    assert os.path.isfile(model)
    assert gap == "25"
    assert threshold == pytest.approx(0.8)

    explicit_model = tmp_path / "model.npz"
    explicit_model.write_bytes(b"placeholder")
    log2, _, model2, gap2, threshold2 = validate_analyse_inputs(
        str(log_path), str(cfg_path), f" {explicit_model} ", "Disable", "1",
    )
    assert log2 == str(log_path)
    assert model2 == str(explicit_model)
    assert gap2 == "Disable"
    assert threshold2 == 1.0

    _, _, _, gap3, _ = validate_analyse_inputs(
        str(log_path), str(cfg_path), str(explicit_model), "15", "0.5",
    )
    assert gap3 == "15"


def test_validate_analyse_inputs_rejects_missing_or_invalid_inputs(tmp_path):
    cfg_path = _write_config(tmp_path)
    log_path = _write_analyse_log(tmp_path)

    with pytest.raises(ValueError):
        validate_analyse_inputs("", str(cfg_path), "", "Disable", "0.75")
    with pytest.raises(FileNotFoundError):
        validate_analyse_inputs(
            str(tmp_path / "missing.txt"), str(cfg_path), "", "Disable", "0.75"
        )
    with pytest.raises(FileNotFoundError):
        validate_analyse_inputs(
            str(log_path), str(cfg_path), str(tmp_path / "missing.npz"),
            "Disable", "0.75",
        )
    with pytest.raises(FileNotFoundError):
        validate_analyse_inputs(
            str(log_path), str(tmp_path / "missing.json"), "", "Disable", "0.75"
        )


@pytest.mark.parametrize("bad_gap", ["10", "disable", "", "30", "25.0"])
def test_validate_analyse_inputs_rejects_bad_gap(tmp_path, bad_gap):
    cfg_path = _write_config(tmp_path)
    log_path = _write_analyse_log(tmp_path)
    with pytest.raises(ValueError):
        validate_analyse_inputs(
            str(log_path), str(cfg_path), "", bad_gap, "0.75"
        )


@pytest.mark.parametrize(
    "bad_threshold", ["0", "0.0", "-0.5", "1.5", "abc", "", "nan", "inf"]
)
def test_validate_analyse_inputs_rejects_bad_threshold(tmp_path, bad_threshold):
    cfg_path = _write_config(tmp_path)
    log_path = _write_analyse_log(tmp_path)
    with pytest.raises(ValueError):
        validate_analyse_inputs(
            str(log_path), str(cfg_path), "", "Disable", bad_threshold
        )


def test_validate_correlate_inputs_normalizes_and_rejects_bad_values(tmp_path):
    cfg_path = _write_config(tmp_path)
    f1 = _write_corr_log(tmp_path, "corr1.txt", sites=(0,))
    f2 = _write_corr_log(tmp_path, "corr2.txt", sites=(1,))

    files, config, sites, gap = validate_correlate_inputs(
        [str(f1), str(f2)], str(cfg_path), " 0;1 ", " 25 ",
    )
    assert files == [str(f1), str(f2)]
    assert config == BASE_CONFIG
    assert sites == "0;1"
    assert gap == 25

    with pytest.raises(ValueError):
        validate_correlate_inputs([], str(cfg_path), "", "25")
    with pytest.raises(ValueError):
        validate_correlate_inputs(["   "], str(cfg_path), "", "25")
    with pytest.raises(FileNotFoundError):
        validate_correlate_inputs(
            [str(tmp_path / "missing.txt")], str(cfg_path), "", "25"
        )
    non_txt = tmp_path / "not_a_txt.log"
    non_txt.write_text("placeholder", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_correlate_inputs([str(non_txt)], str(cfg_path), "", "25")
    with pytest.raises(FileNotFoundError):
        validate_correlate_inputs(
            [str(f1)], str(tmp_path / "missing.json"), "", "25"
        )


@pytest.mark.parametrize("bad_gap", ["0", "-1", "abc", "", "2.5"])
def test_validate_correlate_inputs_rejects_bad_gap(tmp_path, bad_gap):
    cfg_path = _write_config(tmp_path)
    f1 = _write_corr_log(tmp_path, "corr.txt", sites=(0,))
    with pytest.raises(ValueError):
        validate_correlate_inputs([str(f1)], str(cfg_path), "", bad_gap)


def test_validate_convert_train_and_export_inputs(tmp_path):
    cfg_path = _write_config(tmp_path)
    log_path = _write_analyse_log(tmp_path)

    assert validate_convert_inputs(str(log_path), str(cfg_path)) == (
        str(log_path), BASE_CONFIG
    )
    with pytest.raises(ValueError):
        validate_convert_inputs("", str(cfg_path))
    with pytest.raises(FileNotFoundError):
        validate_convert_inputs(str(tmp_path / "missing.txt"), str(cfg_path))
    with pytest.raises(FileNotFoundError):
        validate_convert_inputs(
            str(log_path), str(tmp_path / "missing.json")
        )

    dataset = tmp_path / "dataset.csv"
    dataset.write_text("Pass,,\n", encoding="utf-8")
    assert validate_train_inputs(str(dataset), "", "v2", "80") == (
        str(dataset), "./state_dict_v2.pth", "v2", 80
    )
    assert validate_train_inputs(str(dataset), "   ", "v1", " 60 ") == (
        str(dataset), "./state_dict.pth", "v1", 60
    )
    assert validate_train_inputs(str(dataset), "custom.pth", "v2", "1") == (
        str(dataset), "custom.pth", "v2", 1
    )
    with pytest.raises(ValueError):
        validate_train_inputs("", "", "v2", "80")
    with pytest.raises(ValueError):
        validate_train_inputs("   ", "", "v2", "80")
    with pytest.raises(FileNotFoundError):
        validate_train_inputs(
            str(tmp_path / "missing.csv"), "", "v2", "80"
        )
    with pytest.raises(ValueError):
        validate_train_inputs(str(dataset), "", "v3", "80")
    with pytest.raises(ValueError):
        validate_train_inputs(str(dataset), "", "V2", "80")
    with pytest.raises(ValueError):
        validate_train_inputs(str(dataset), "", "v2", "0")
    with pytest.raises(ValueError):
        validate_train_inputs(str(dataset), "", "v2", "-3")
    with pytest.raises(ValueError):
        validate_train_inputs(str(dataset), "", "v2", "abc")

    dummy_pth = tmp_path / "model.pth"
    dummy_pth.write_bytes(b"checkpoint")
    assert validate_export_inputs(str(dummy_pth), "") == (
        str(dummy_pth), None
    )
    assert validate_export_inputs(str(dummy_pth), "   ") == (
        str(dummy_pth), None
    )
    out_npz = str(tmp_path / "out.npz")
    assert validate_export_inputs(str(dummy_pth), out_npz) == (
        str(dummy_pth), out_npz
    )
    with pytest.raises(ValueError):
        validate_export_inputs("", "")
    with pytest.raises(FileNotFoundError):
        validate_export_inputs(str(tmp_path / "missing.pth"), "")


def test_recording_dialog_adapter_records_all_levels():
    dialog = RecordingDialogAdapter()
    dialog.info("Info Title", "Info message")
    dialog.warning("Warn Title", "Warn message")
    dialog.error("Err Title", "Err message")
    assert dialog.records == [
        ("info", "Info Title", "Info message"),
        ("warning", "Warn Title", "Warn message"),
        ("error", "Err Title", "Err message"),
    ]


def test_ensure_tkinter_reports_actionable_install_hint(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "tkinter" or name.startswith("tkinter."):
            raise ImportError("No module named '_tkinter'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(RuntimeError) as exc_info:
        ensure_tkinter()
    message = str(exc_info.value)
    assert "tkinter" in message
    assert "apt-get install python3-tk" in message
    assert "brew install python-tk" in message


def test_ensure_tkinter_returns_stdlib_modules():
    pytest.importorskip("tkinter")
    tk, ttk, filedialog, messagebox, scrolledtext = ensure_tkinter()
    assert tk.__name__ == "tkinter"
    assert ttk.__name__ == "tkinter.ttk"
    assert filedialog is not None
    assert messagebox is not None
    assert scrolledtext is not None


# ---------------------------------------------------------------------------
# Hidden-window threaded Tkinter workflows
# ---------------------------------------------------------------------------

def test_shm_detect_app_defaults_and_arch_toggle(tk_app):
    app, _dialog = tk_app
    assert app.config_path_var.get() == DEFAULT_CONFIG_PATH
    assert app.analyse_log_var.get() == ""
    assert app.analyse_model_var.get() == shm_backend.resolve_default_model_path()
    assert app.analyse_gap_var.get() == "Disable"
    assert app.review_threshold_var.get() == "0.75"
    assert app.preview_plot_var.get() is False
    assert app.last_report_var.get() == ""
    assert app.corr_files == []
    assert app.corr_sites_var.get() == ""
    assert app.corr_gap_var.get() == "25"
    assert app.convert_log_var.get() == ""
    assert app.train_dataset_var.get() == "custom_SHM_data.csv"
    assert app.train_arch_var.get() == "v2"
    assert app.train_epochs_var.get() == "80"
    assert app.train_output_var.get() == "./state_dict_v2.pth"
    assert bool(app.train_preview_var.get()) is (
        importlib.util.find_spec("matplotlib") is not None
    )
    assert app.export_input_var.get() == ""
    assert app.export_output_var.get() == ""
    assert app.is_busy is False
    assert app.status_var.get() == "Ready"
    assert len(app._action_buttons) == 5
    assert all(str(btn.cget("state")) == "normal" for btn in app._action_buttons)

    # Switching architectures rewrites untouched arch-default fields only.
    app.train_arch_var.set("v1")
    assert app.train_epochs_var.get() == "60"
    assert app.train_output_var.get() == "./state_dict.pth"

    app.train_epochs_var.set("5")
    app.train_output_var.set("custom.pth")
    app.train_arch_var.set("v2")
    assert app.train_epochs_var.get() == "5"
    assert app.train_output_var.get() == "custom.pth"

    app.train_epochs_var.set("80")
    app.train_output_var.set("./state_dict_v2.pth")
    app.train_arch_var.set("v1")
    assert app.train_epochs_var.get() == "60"
    assert app.train_output_var.get() == "./state_dict.pth"
    app.train_arch_var.set("v2")
    assert app.train_epochs_var.get() == "80"
    assert app.train_output_var.get() == "./state_dict_v2.pth"


def test_app_on_close_cancels_after_callback():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display not available: {exc}")
    root.withdraw()
    app = ShmDetectApp(root, dialog_handler=RecordingDialogAdapter())
    assert app._after_id is not None
    app.on_close()
    assert app._after_id is None


def test_gui_validation_error_reports_dialog_without_starting_task(tk_app):
    app, dialog = tk_app
    app.analyse_log_var.set("")
    assert app.run_analyse() is False
    assert app.is_busy is False
    assert len(dialog.records) == 1
    kind, _title, message = dialog.records[0]
    assert kind == "error"
    assert "log" in message.lower()


def test_gui_analyse_tab_threaded_e2e_generates_xlsx(tk_app, tmp_path):
    app, dialog = tk_app
    cfg_path = _write_config(tmp_path)
    log_path = _write_analyse_log(tmp_path)

    app.analyse_log_var.set(str(log_path))
    app.config_path_var.set(str(cfg_path))
    app.analyse_model_var.set(str(REPO_ROOT / "shm_detect_tool" / "state_dict_v2.npz"))

    assert app.run_analyse() is True
    assert app.is_busy is True
    assert all(
        str(btn.cget("state")) == "disabled" for btn in app._action_buttons
    )
    # Busy lock: a second launch while running must be rejected cleanly.
    assert app.run_analyse() is False

    app.wait_idle(timeout=30.0)

    assert app.is_busy is False
    report_path = app.last_report_var.get()
    assert report_path == str(log_path) + "_report.xlsx"
    assert os.path.exists(report_path)
    sheet_names, sheets = read_xlsx(report_path)
    assert sheet_names == ["Summary", "SHM Result"]
    assert sheets["Summary"][(2, 1)] == "Total Shmoos"
    assert sheets["Summary"][(2, 2)] == 1
    assert "Finish analysis!" in app.get_log_text()
    assert dialog.records == []
    assert all(
        str(btn.cget("state")) == "normal" for btn in app._action_buttons
    )
    assert app.status_var.get().startswith("Done")


def test_gui_analyse_missing_matplotlib_warns_and_still_generates_report(
    tk_app, tmp_path, monkeypatch
):
    app, dialog = tk_app
    cfg_path = _write_config(tmp_path)
    log_path = _write_analyse_log(tmp_path)

    app.analyse_log_var.set(str(log_path))
    app.config_path_var.set(str(cfg_path))
    app.analyse_model_var.set(str(REPO_ROOT / "shm_detect_tool" / "state_dict_v2.npz"))
    app.preview_plot_var.set(True)

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "matplotlib":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    assert app.run_analyse() is True
    app.wait_idle(timeout=30.0)

    warnings = [rec for rec in dialog.records if rec[0] == "warning"]
    assert len(warnings) == 1
    kind, title, message = warnings[0]
    assert kind == "warning"
    assert title == "Matplotlib Not Installed"
    assert "shm-detect-tool[viz]" in message
    assert not any(rec[0] == "error" for rec in dialog.records)

    report_path = app.last_report_var.get()
    assert report_path == str(log_path) + "_report.xlsx"
    assert os.path.exists(report_path)
    sheet_names, _sheets = read_xlsx(report_path)
    assert sheet_names == ["Summary", "SHM Result"]
    assert "Finish analysis!" in app.get_log_text()
    assert all(
        str(btn.cget("state")) == "normal" for btn in app._action_buttons
    )


def test_gui_correlate_and_convert_csv_threaded_e2e(tk_app, tmp_path):
    app, dialog = tk_app
    cfg_path = _write_config(tmp_path)
    corr1 = _write_corr_log(tmp_path, "corr1.txt", sites=(0,))
    corr2 = _write_corr_log(tmp_path, "corr2.txt", sites=(1,))
    analyse_log = _write_analyse_log(tmp_path)

    app.config_path_var.set(str(cfg_path))
    app.corr_files = [str(corr1), str(corr2)]
    app._refresh_corr_listbox()
    assert app.corr_listbox.size() == 2

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert app.run_correlate() is True
        app.wait_idle(timeout=30.0)
    finally:
        os.chdir(old_cwd)

    corr_report = app.last_report_var.get()
    assert corr_report and os.path.exists(corr_report)
    assert os.path.dirname(corr_report) == str(tmp_path)
    sheet_names, _sheets = read_xlsx(corr_report)
    assert sheet_names == ["Correlation Summary", "Sheet"]

    app.convert_log_var.set(str(analyse_log))
    assert app.run_convert() is True
    app.wait_idle(timeout=30.0)

    csv_path = str(analyse_log) + "_tmp_file.csv"
    assert os.path.exists(csv_path)
    assert "CSV written:" in app.get_log_text()
    assert dialog.records == []
    assert all(
        str(btn.cget("state")) == "normal" for btn in app._action_buttons
    )


def test_gui_train_and_export_graceful_warning_without_torch(
    tk_app, tmp_path, monkeypatch
):
    app, dialog = tk_app
    dataset = tmp_path / "dataset.csv"
    dataset.write_text("Pass,,\n", encoding="utf-8")
    output_pth = tmp_path / "should_not_exist.pth"
    dummy_pth = tmp_path / "dummy_v2.pth"
    dummy_pth.write_bytes(b"checkpoint")

    def fake_require_torch(feature_name):
        raise ImportError(
            f"{feature_name} requires PyTorch. "
            "Install optional training support with: "
            "pip install 'shm-detect-tool[train]'"
        )

    monkeypatch.setattr(shm_backend, "_require_torch", fake_require_torch)

    app.train_dataset_var.set(str(dataset))
    app.train_output_var.set(str(output_pth))
    assert app.run_train() is True
    assert app.is_busy is True
    app.wait_idle(timeout=30.0)

    assert app.is_busy is False
    assert not output_pth.exists()
    assert all(
        str(btn.cget("state")) == "normal" for btn in app._action_buttons
    )

    app.export_input_var.set(str(dummy_pth))
    app.export_output_var.set("")
    assert app.run_export() is True
    app.wait_idle(timeout=30.0)

    assert app.is_busy is False
    assert not (tmp_path / "dummy_v2.npz").exists()
    assert all(
        str(btn.cget("state")) == "normal" for btn in app._action_buttons
    )

    warnings = [rec for rec in dialog.records if rec[0] == "warning"]
    assert len(warnings) == 2
    assert all("shm-detect-tool[train]" in rec[2] for rec in warnings)
    assert not any(rec[0] == "error" for rec in dialog.records)


def test_collect_validation_preview_sorts_mismatches_first():
    import numpy as np

    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader, TensorDataset
    from shm_detect_tool import backend

    class _FixedLogitsNet(torch.nn.Module):
        def __init__(self, logits):
            super().__init__()
            self._logits = logits

        def forward(self, x):
            return self._logits[: len(x)]

    height, width = 5, 5
    grids = []
    x_list = []
    for i in range(4):
        grid = np.zeros((height, width), dtype=np.float32)
        grid[0:2, :] = 1.0
        if i == 3:
            grid[0, 0] = 0.0
        grids.append(grid)
        ch0 = grid * 2.0 - 1.0
        ch1 = np.zeros((height, width), dtype=np.float32)
        ch1[1 if i == 3 else 2, 2] = 1.0
        ch2 = np.linspace(-1, 1, width, dtype=np.float32)[None, :].repeat(
            height, 0
        )
        ch3 = np.linspace(-1, 1, height, dtype=np.float32)[:, None].repeat(
            width, 1
        )
        x_list.append(np.stack([ch0, ch1, ch2, ch3], axis=0))
    X = torch.tensor(np.stack(x_list), dtype=torch.float32)
    Y = torch.tensor([
        [0, 1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
    ], dtype=torch.float32)
    logits = torch.zeros((4, 6), dtype=torch.float32)
    logits[0] = torch.tensor([-4, 4, -4, -4, -4, -4], dtype=torch.float32)
    logits[1] = torch.tensor([4, -4, -4, -4, -4, -4], dtype=torch.float32)
    logits[2] = torch.tensor([4, -4, -4, -4, -4, -4], dtype=torch.float32)
    logits[3] = torch.tensor([-4, 4, 4, -4, -4, -4], dtype=torch.float32)

    v2_loader = DataLoader(TensorDataset(X, Y), batch_size=4)
    items = backend.collect_validation_preview(
        _FixedLogitsNet(logits), v2_loader, max_items=25
    )
    assert [item["matched"] for item in items] == [False, False, True, True]
    assert items[0]["expected"] == "E: -Pass"
    assert items[0]["actual"] == "A: -Fail"
    assert items[1]["expected"] == "E: -Pass"
    assert items[1]["actual"] == "A: -Pass-Vol"
    np.testing.assert_array_equal(items[0]["grid"], grids[1].astype(int))
    np.testing.assert_array_equal(items[1]["grid"], grids[3].astype(int))
    assert items[0]["nominal_pos"] == (2, 2)
    assert items[1]["nominal_pos"] == (1, 2)
    limited = backend.collect_validation_preview(
        _FixedLogitsNet(logits), v2_loader, max_items=1
    )
    assert len(limited) == 1 and limited[0]["matched"] is False

    summarized, total_count, total_mismatches = (
        backend.summarize_validation_preview(
            _FixedLogitsNet(logits), v2_loader, max_items=1
        )
    )
    assert len(summarized) == 1
    assert total_count == 4
    assert total_mismatches == 2

    X_v1 = torch.tensor(np.stack(grids), dtype=torch.float32).unsqueeze(1)
    v1_loader = DataLoader(TensorDataset(X_v1, Y), batch_size=4)
    items_v1 = backend.collect_validation_preview(
        _FixedLogitsNet(logits), v1_loader, max_items=25
    )
    assert [item["matched"] for item in items_v1] == [
        False, False, True, True
    ]
    np.testing.assert_array_equal(items_v1[0]["grid"], grids[1].astype(int))
    assert "nominal_pos" not in items_v1[0]


def test_gui_preview_wm_delete_releases_window_and_state(tk_app):
    pytest.importorskip("matplotlib")
    app, _dialog = tk_app
    items = [{
        "binary_grid": [[1, 1], [1, 0]],
        "expected": "E: -Pass",
        "actual": "A: -Pass",
        "matched": True,
        "nominal_pos": (0, 0),
    }]
    app._open_validation_grid_preview(items, val_total=1, val_mismatches=0)
    state = app._validation_grid_state
    assert state is not None
    top = state["top"]
    canvas = state["canvas"]
    fig = state["fig"]
    assert len(app._preview_windows) == 1

    handler = top.protocol("WM_DELETE_WINDOW")
    assert handler
    app.root.tk.call(handler)

    assert app._validation_grid_state is None
    assert app._preview_windows == []
    assert canvas.figure is None
    assert fig.canvas is None
    try:
        exists = bool(top.winfo_exists())
    except Exception:
        exists = False
    assert exists is False


def test_gui_new_validation_preview_releases_previous_window(tk_app):
    pytest.importorskip("matplotlib")
    app, _dialog = tk_app
    items = [{
        "binary_grid": [[1, 1], [1, 0]],
        "expected": "E: -Pass",
        "actual": "A: -Pass",
        "matched": True,
        "nominal_pos": (0, 0),
    }]
    app._open_validation_grid_preview(items, val_total=1, val_mismatches=0)
    first_top = app._validation_grid_state["top"]
    first_canvas = app._validation_grid_state["canvas"]

    app._open_validation_grid_preview(items, val_total=1, val_mismatches=0)

    assert len(app._preview_windows) == 1
    assert app._validation_grid_state is not None
    assert app._validation_grid_state["top"] is not first_top
    assert first_canvas.figure is None
    try:
        exists = bool(first_top.winfo_exists())
    except Exception:
        exists = False
    assert exists is False


def test_live_train_monitor_ignores_updates_after_finish(tk_app):
    pytest.importorskip("matplotlib")
    app, _dialog = tk_app
    app._init_live_train_monitor("v2", 2)
    state = app._live_train_state
    assert state is not None
    state["finished"] = True

    app._update_live_train_monitor({
        "epoch": 1,
        "epochs": 2,
        "loss": 0.5,
        "val_exact": 0.5,
        "val_pf": 0.5,
        "val_ms_exact": 0.5,
    })

    assert state["history"] == []


def test_gui_train_live_curve_and_validation_grid_e2e(tk_app, tmp_path):
    pytest.importorskip("torch")
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib not installed")
    app, dialog = tk_app
    grids = _unique_random_grids(16, seed=7)
    labels = ["Pass" if i % 2 == 0 else "Fail-Hole" for i in range(16)]
    dataset_path = tmp_path / "small_train.csv"
    _write_training_csv(dataset_path, list(zip(labels, grids)))
    output_path = tmp_path / "gui_trained.pth"

    app.train_dataset_var.set(str(dataset_path))
    app.train_output_var.set(str(output_path))
    app.train_arch_var.set("v2")
    app.train_epochs_var.set("2")
    app.train_preview_var.set(True)

    assert app.run_train() is True
    assert app.is_busy is True
    assert app._live_train_state is not None
    live_top = app._live_train_state["top"]
    assert str(live_top.state()) == "withdrawn"

    app.wait_idle(timeout=60.0)

    assert app.is_busy is False
    assert dialog.records == []
    assert output_path.exists()
    state = app._live_train_state
    assert state is not None
    assert len(state["history"]) == 2
    assert [item["epoch"] for item in state["history"]] == [1, 2]
    assert len(state["ax_loss"].lines[0].get_xdata()) == 2
    assert len(state["ax_acc"].lines) >= 3

    grid_state = app._validation_grid_state
    assert grid_state is not None
    assert 1 <= len(grid_state["items"]) <= 25
    assert len(grid_state["axes"]) == 25
    grid_top = grid_state["top"]
    assert str(grid_top.state()) == "withdrawn"
    assert grid_top.title().startswith(
        "Validation Shmoo Preview — Matched"
    )
    assert len(app._preview_windows) == 2
    tops = [entry[0] for entry in app._preview_windows]
    assert live_top in tops and grid_top in tops

    app.on_close()
    assert app._after_id is None
    assert app._preview_windows == []
    for top in (live_top, grid_top):
        try:
            exists = bool(top.winfo_exists())
        except Exception:
            exists = False
        assert exists is False


def test_zero_heavy_deps_subprocess_gui_and_launcher_import():
    code = (
        "import sys\n"
        "BLOCKED = {\n"
        "    'torch', 'torch' + 'vision', 'PyQt' + '5', 'qt' + 'awesome',\n"
        "    'matplotlib', 'open' + 'pyxl', 'scip' + 'y', 'pandas',\n"
        "}\n"
        "class Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'{fullname} blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import SHM_Detect_Tool\n"
        "import shm_detect_tool.gui as gui\n"
        "assert gui.ShmDetectApp is SHM_Detect_Tool.Application\n"
        "assert 'tkinter' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'matplotlib' not in sys.modules\n"
        "assert 'pandas' not in sys.modules\n"
        "print('ZERO_HEAVY_DEPS_GUI_IMPORT_OK')\n"
    )
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "ZERO_HEAVY_DEPS_GUI_IMPORT_OK" in result.stdout
