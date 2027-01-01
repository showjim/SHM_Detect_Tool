# -*- coding: utf-8 -*-
from pathlib import Path

import pytest
import torch

from shm_detect_tool import backend
from shm_detect_tool.ate_rules import normalize_plot_orientation
from shm_detect_tool.models import AnalysisResult, AteMetrics, ShmooPlot
from shm_detect_tool.report import (
    format_report_note,
    generate_analysis_report_xlsx,
)
from shm_detect_tool.Source import src_pytorch_public as src
from tests.xlsx_reader import read_xlsx

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_DICT_PATH = REPO_ROOT / "shm_detect_tool" / "state_dict.pth"


def _load_net():
    net = src.AlexNet()
    net.load_state_dict(
        torch.load(STATE_DICT_PATH, map_location="cpu", weights_only=True))
    net.eval()
    return net


def _make_plot(instance, height, width, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 2, size=(height, width)).tolist()
    grid[height // 2][width // 2] = 1
    return ShmooPlot(
        instance=instance,
        site="0",
        binary_grid=grid,
        nominal_pos=(height // 2, width // 2),
    )


def test_run_batched_inference_mixed_shapes_preserves_order():
    net = _load_net()
    plots = [
        _make_plot("P0", 11, 11, 0),
        _make_plot("P1", 7, 9, 1),
        _make_plot("P2", 11, 11, 2),
        _make_plot("P3", 7, 9, 3),
        _make_plot("P4", 7, 9, 4),
    ]
    config = {"x_pass_dir": "high", "y_pass_dir": "high"}

    results = backend.run_batched_inference(plots, config, net)

    assert len(results) == len(plots)
    assert [res.plot.instance for res in results] == [
        plot.instance for plot in plots
    ]
    for plot, res in zip(plots, results):
        grid, _, _, _ = normalize_plot_orientation(plot, config)
        tensor = torch.tensor(grid, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logits = net(tensor)
        preds, probs = src.decode_predictions(logits)
        assert res.cnn_preds == [int(v) for v in preds[0].numpy()]
        assert res.cnn_probs == pytest.approx(
            [float(v) for v in probs[0].numpy()], abs=1e-5)
        assert res.cnn_label == src.get_custom_shm_labels(
            preds.numpy(), 'A')[0]
        assert res.decision in ("Pass", "Fail", "Review")
        assert 0.0 <= res.confidence <= 1.0


def _make_result(instance, site, decision, confidence, hole_count=0,
                 error_count=0, x_low_margin=0.2, y_margin=0.2,
                 has_high_v_wall=False, decision_reason="test"):
    raw_grid = [["P", "."], ["P", "P"]]
    if hole_count:
        raw_grid = [["P", "."], [".", "P"]]
    binary_grid = [
        [1 if symbol in ("P", "*") else 0 for symbol in row]
        for row in raw_grid
    ]
    plot = ShmooPlot(
        instance=instance,
        site=site,
        device_id="40",
        x_label="Vcoef",
        y_label="Tcoef(%)",
        x_raw=["0.8", "1.2"],
        y_raw=["1.0", "0.5"],
        x_values=[0.8, 1.2],
        y_values=[1.0, 0.5],
        raw_grid=raw_grid,
        binary_grid=binary_grid,
        nominal_pos=(1, 1),
        nominal_source="center",
    )
    metrics = AteMetrics(
        nominal_pass=True,
        pass_ratio=1.0,
        hole_count=hole_count,
        interior_hole_count=hole_count,
        hole_cells=hole_count,
        has_high_v_wall=has_high_v_wall,
        error_count=error_count,
        x_min_pass=0.8 if x_low_margin is not None else None,
        x_max_pass=1.2,
        x_low_margin_steps=2 if x_low_margin is not None else 0,
        x_low_margin=x_low_margin,
        x_low_margin_pct=25.0 if x_low_margin is not None else None,
        x_high_margin_steps=0,
        y_limit_pass=0.8 if y_margin is not None else None,
        y_margin_steps=2 if y_margin is not None else 0,
        y_margin=y_margin,
        y_margin_pct=25.0 if y_margin is not None else None,
    )
    return AnalysisResult(
        plot=plot,
        cnn_preds=[0, 1, 0, 0, 0, 0],
        cnn_probs=[0.1, confidence, 0.5, 0.5, 0.5, 0.5],
        cnn_label="A: -Pass",
        decision=decision,
        confidence=confidence,
        decision_reason=decision_reason,
        metrics=metrics,
    )


def test_format_report_note_filters_routine_rows_and_keeps_guard_reasons():
    routine_pass = _make_result(
        "P", "0", "Pass", 0.95, decision_reason="CNN Pass")
    routine_fail = _make_result(
        "F", "0", "Fail", 0.90, decision_reason="CNN Fail")
    wall_fail = _make_result(
        "W", "0", "Fail", 0.90, has_high_v_wall=True,
        decision_reason="CNN Fail")
    low_conf = _make_result(
        "R", "0", "Review", 0.60, decision_reason="Low confidence (<0.75)")
    nominal_fail = _make_result(
        "N", "0", "Fail", 0.99, decision_reason="Nominal Fail")
    error_review = _make_result(
        "E", "0", "Review", 0.90, error_count=1,
        decision_reason="Tester Error/Alarm present")
    wall_plus_reason = _make_result(
        "WP", "0", "Review", 0.90, has_high_v_wall=True,
        decision_reason="Low confidence (<0.75)")

    assert format_report_note(routine_pass) == ""
    assert format_report_note(routine_fail) == ""
    assert format_report_note(wall_fail) == ""
    assert format_report_note(low_conf) == "Low confidence (<0.75)"
    assert format_report_note(nominal_fail) == "Nominal Fail"
    assert format_report_note(error_review) == "Tester Error/Alarm present"
    assert format_report_note(wall_plus_reason) == "Low confidence (<0.75)"


def test_report_excel_note_column_uses_clean_notes(tmp_path):
    results = [
        _make_result(
            "Item_Pass", "0", "Pass", 0.95, decision_reason="CNN Pass"),
        _make_result(
            "Item_Wall", "0", "Fail", 0.88, has_high_v_wall=True,
            decision_reason="CNN Fail"),
        _make_result(
            "Item_Review", "0", "Review", 0.60,
            decision_reason="Low confidence (<0.75)"),
    ]
    report_path = generate_analysis_report_xlsx(
        results, str(tmp_path / "notes"), "Disable", ["0"],
        lambda *a, **k: None)

    _names, sheets = read_xlsx(report_path)
    summary = sheets["Summary"]
    assert summary[(11, 7)] == "Note"
    assert summary[(12, 1)] == "Item_Review"
    assert summary.get((12, 7), "") == "Low confidence (<0.75)"
    assert summary[(13, 1)] == "Item_Wall"
    assert summary.get((13, 7), "") == ""
    assert summary[(14, 1)] == "Item_Pass"
    assert summary.get((14, 7), "") == ""

    detail = sheets["SHM Result"]
    assert detail[(1, 7)] == "Note"


def test_generate_analysis_report_xlsx_summary_and_detail(tmp_path):
    results = [
        _make_result("Item_A", "0", "Pass", 0.95),
        _make_result("Item_B", "0", "Review", 0.70, hole_count=1,
                     error_count=1, x_low_margin=None, y_margin=None),
        _make_result("Item_C", "1", "Fail", 0.88,
                     x_low_margin=0.1, y_margin=0.1),
    ]
    noop = lambda *a, **k: None
    report_path = generate_analysis_report_xlsx(
        results, str(tmp_path / "analysis"), "Disable", ["0", "1"], noop)
    assert report_path == str(tmp_path / "analysis_report.xlsx")

    names, sheets = read_xlsx(report_path)
    assert names == ["Summary", "SHM Result"]
    summary = sheets["Summary"]
    assert summary[(1, 1)] == "Metric"
    assert summary[(2, 1)] == "Total Shmoos"
    assert summary[(2, 2)] == 3
    assert summary[(3, 1)] == "Pass"
    assert summary[(3, 2)] == 1
    assert summary[(4, 1)] == "Fail"
    assert summary[(4, 2)] == 1
    assert summary[(5, 1)] == "Review"
    assert summary[(5, 2)] == 1
    assert summary[(6, 1)] == "Shmoos with Holes"
    assert summary[(6, 2)] == 1
    assert summary[(6, 3)] == pytest.approx(1.0 / 3.0)
    assert summary[(7, 1)] == "Shmoos with Errors"
    assert summary[(7, 2)] == 1
    assert summary[(7, 3)] == pytest.approx(1.0 / 3.0)
    assert summary[(8, 1)] == "Total Holes"
    assert summary[(8, 2)] == 1
    assert summary[(9, 1)] == "Total Errors"
    assert summary[(9, 2)] == 1

    expected_headers = [
        "Instance", "Site", "Device", "Decision", "Confidence", "CNN Label",
        "Note", "Vmin", "Vmax", "V_Margin", "Y_Limit", "Y_Margin",
        "Holes", "Errors",
    ]
    assert [summary[(11, c)] for c in range(1, 15)] == expected_headers
    # Sorted by decision rank: Review -> Fail -> Pass.
    assert summary[(12, 1)] == "Item_B"
    assert summary[(12, 4)] == "Review"
    assert summary[(12, 5)] == pytest.approx(0.70)
    assert summary[(12, 13)] == 1
    assert summary[(12, 14)] == 1
    assert summary[(13, 1)] == "Item_C"
    assert summary[(13, 4)] == "Fail"
    assert summary[(13, 8)] == pytest.approx(0.8)
    assert summary[(13, 10)] == pytest.approx(0.1)
    assert summary[(13, 11)] == pytest.approx(0.8)
    assert summary[(13, 12)] == pytest.approx(0.1)
    assert summary[(14, 1)] == "Item_A"
    assert summary[(14, 4)] == "Pass"

    detail = sheets["SHM Result"]
    assert detail[(1, 1)] == "Instance"
    assert detail[(2, 1)] == "Item_A"
    assert detail[(2, 4)] == "Pass"
    # First plot detailed rows: y_raw + grid rows, then y_label + x_raw.
    assert detail[(3, 1)] == "1.0"
    assert detail[(3, 2)] == "P"
    assert detail[(3, 3)] == "."
    assert detail[(4, 1)] == "0.5"
    assert detail[(5, 1)] == "Tcoef(%)"
    assert detail[(5, 2)] == "0.8"
    assert detail[(5, 3)] == "1.2"
    detail_values = set(detail.values())
    assert "Item_B" in detail_values
    assert "Item_C" in detail_values

    # Parallel-gap mode lays sites out in side-by-side column blocks.
    parallel_path = generate_analysis_report_xlsx(
        results, str(tmp_path / "analysis_parallel"), "15", ["0", "1"], noop)
    p_names, p_sheets = read_xlsx(parallel_path)
    assert p_names == ["Summary", "SHM Result"]
    p_detail = p_sheets["SHM Result"]
    assert p_detail[(1, 1)] == "Instance"
    assert p_detail[(1, 16)] == "Instance"
    assert p_detail[(2, 1)] == "Item_A"
    assert p_detail[(2, 16)] == "Item_C"

    # Empty sites_list falls back to ordered unique sites from results.
    fallback_path = generate_analysis_report_xlsx(
        results, str(tmp_path / "analysis_fallback"), "15", None, noop)
    f_names, f_sheets = read_xlsx(fallback_path)
    assert f_names == ["Summary", "SHM Result"]
    f_detail = f_sheets["SHM Result"]
    assert f_detail[(2, 1)] == "Item_A"
    assert f_detail[(2, 16)] == "Item_C"
