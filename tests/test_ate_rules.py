# -*- coding: utf-8 -*-
import json
from pathlib import Path

import pytest

from shm_detect_tool import backend
from shm_detect_tool.ate_rules import (
    compute_ate_metrics,
    normalize_plot_orientation,
    reconcile_decision,
)
from shm_detect_tool.models import AteMetrics, ShmooPlot
from shm_detect_tool.parser import parse_shm_log


def _canonical_grid():
    # Top-right (0, 2) is Pass; bottom-left (2, 0) is Fail.
    return [
        [0, 1, 1],
        [0, 0, 1],
        [0, 0, 0],
    ]


def _flip_grid(grid, flip_x, flip_y):
    out = [list(reversed(row)) if flip_x else list(row) for row in grid]
    if flip_y:
        out = list(reversed(out))
    return out


@pytest.mark.parametrize("x_pass_dir", ["high", "low"])
@pytest.mark.parametrize("y_pass_dir", ["high", "low"])
@pytest.mark.parametrize("x_inc", [True, False])
@pytest.mark.parametrize("y_dec", [True, False])
def test_normalize_orientation_four_combinations(
        x_pass_dir, y_pass_dir, x_inc, y_dec):
    canonical = _canonical_grid()
    canonical_nominal = (0, 1)
    height, width = 3, 3

    expected_flip_x = (not x_inc) if x_pass_dir == "high" else x_inc
    expected_flip_y = (not y_dec) if y_pass_dir == "high" else y_dec
    input_grid = _flip_grid(canonical, expected_flip_x, expected_flip_y)
    nom_r, nom_c = canonical_nominal
    input_nominal = (
        (height - 1 - nom_r) if expected_flip_y else nom_r,
        (width - 1 - nom_c) if expected_flip_x else nom_c,
    )
    x_values = [0.0, 1.0, 2.0] if x_inc else [2.0, 1.0, 0.0]
    y_values = [2.0, 1.0, 0.0] if y_dec else [0.0, 1.0, 2.0]
    plot = ShmooPlot(
        instance="norm",
        site="0",
        binary_grid=input_grid,
        x_values=x_values,
        y_values=y_values,
        nominal_pos=input_nominal,
    )

    grid, nominal, flip_x, flip_y = normalize_plot_orientation(
        plot, {"x_pass_dir": x_pass_dir, "y_pass_dir": y_pass_dir})

    assert grid == canonical
    assert nominal == canonical_nominal
    assert flip_x == expected_flip_x
    assert flip_y == expected_flip_y


def test_normalize_orientation_fallback_without_axis_values():
    plot = ShmooPlot(
        instance="fallback",
        site="0",
        binary_grid=[[1, 0], [0, 0]],
        nominal_pos=(0, 0),
    )
    grid, nominal, flip_x, flip_y = normalize_plot_orientation(
        plot, {"x_pass_dir": "low", "y_pass_dir": "low"})
    assert flip_x is True
    assert flip_y is True
    assert grid == [[0, 0], [0, 1]]
    assert nominal == (1, 1)


def _make_grid(size=7):
    return [[1] * size for _ in range(size)]


def test_compute_ate_metrics_hole_and_high_v_wall():
    # Interior isolated zero -> interior hole.
    grid = _make_grid(7)
    grid[2][2] = 0
    plot = ShmooPlot(instance="hole", site="0", binary_grid=grid,
                     nominal_pos=(3, 3))
    metrics = compute_ate_metrics(plot, {})
    assert metrics.nominal_pass is True
    assert metrics.hole_count == 1
    assert metrics.interior_hole_count == 1
    assert metrics.hole_cells == 1
    assert metrics.has_high_v_wall is False

    # Top-edge safety-region isolated zero -> non-interior hole.
    grid_top = _make_grid(7)
    grid_top[0][2] = 0
    plot_top = ShmooPlot(instance="top", site="0", binary_grid=grid_top,
                         nominal_pos=(3, 3))
    metrics_top = compute_ate_metrics(plot_top, {})
    assert metrics_top.hole_count == 1
    assert metrics_top.interior_hole_count == 0
    assert metrics_top.has_high_v_wall is False

    # Five-row fail wall on right boundary -> High-V Wall, not a hole.
    grid_wall = _make_grid(7)
    for r in range(1, 6):
        grid_wall[r][6] = 0
    plot_wall = ShmooPlot(instance="wall", site="0", binary_grid=grid_wall,
                          nominal_pos=(3, 3))
    metrics_wall = compute_ate_metrics(plot_wall, {})
    assert metrics_wall.has_high_v_wall is True
    assert metrics_wall.hole_count == 0
    assert metrics_wall.hole_cells == 0


def test_compute_ate_metrics_quantitative_margins():
    grid = [
        [0, 0, 1, 1, 1],
        [0, 0, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    plot = ShmooPlot(
        instance="margins",
        site="0",
        binary_grid=grid,
        nominal_pos=(2, 2),
        x_values=[0.8, 0.9, 1.0, 1.1, 1.2],
        y_values=[1.2, 1.1, 1.0, 0.9, 0.8],
    )
    metrics = compute_ate_metrics(plot, {})
    assert metrics.nominal_pass is True
    assert metrics.pass_ratio == pytest.approx(21.0 / 25.0)
    assert metrics.hole_count == 0
    assert metrics.has_high_v_wall is False
    assert metrics.x_min_pass == pytest.approx(0.8)
    assert metrics.x_max_pass == pytest.approx(1.2)
    assert metrics.x_low_margin_steps == 2
    assert metrics.x_high_margin_steps == 2
    assert metrics.x_low_margin == pytest.approx(0.2)
    assert metrics.x_low_margin_pct == pytest.approx(20.0)
    assert metrics.y_limit_pass == pytest.approx(0.8)
    assert metrics.y_margin_steps == 2
    assert metrics.y_margin == pytest.approx(0.2)
    assert metrics.y_margin_pct == pytest.approx(20.0)

    # Only the nominal cell passes -> both X and Y margins are marginal.
    marginal_grid = [[0] * 5 for _ in range(5)]
    marginal_grid[2][2] = 1
    marginal_plot = ShmooPlot(
        instance="marginal",
        site="0",
        binary_grid=marginal_grid,
        nominal_pos=(2, 2),
        x_values=[0.8, 0.9, 1.0, 1.1, 1.2],
        y_values=[1.2, 1.1, 1.0, 0.9, 0.8],
    )
    marginal = compute_ate_metrics(marginal_plot, {})
    assert marginal.x_low_margin_steps == 0
    assert marginal.x_low_margin == pytest.approx(0.0)
    assert marginal.x_low_margin_pct == pytest.approx(0.0)
    assert marginal.y_margin_steps == 0
    assert marginal.y_margin == pytest.approx(0.0)
    assert marginal.has_high_v_wall is False


def test_compute_ate_metrics_margin_no_float_noise():
    plot = ShmooPlot(
        instance="noise",
        site="0",
        binary_grid=[[1, 1], [1, 1]],
        nominal_pos=(0, 1),
        x_values=[0.92, 1.0],
        y_values=[1.0, 0.9],
    )
    metrics = compute_ate_metrics(plot, {})
    assert metrics.x_low_margin == 0.08
    assert str(metrics.x_low_margin) == "0.08"
    assert metrics.x_low_margin_pct == 8.0
    assert metrics.y_margin == 0.1
    assert str(metrics.y_margin) == "0.1"
    assert metrics.y_margin_pct == 10.0


def _metrics(**overrides):
    defaults = dict(
        nominal_pass=True,
        pass_ratio=1.0,
        hole_count=0,
        interior_hole_count=0,
        hole_cells=0,
        has_high_v_wall=False,
        error_count=0,
        x_low_margin_steps=2,
        y_margin_steps=2,
    )
    defaults.update(overrides)
    return AteMetrics(**defaults)


def test_compute_ate_metrics_right_wall_extends_to_bottom():
    grid = _make_grid(7)
    for r in range(7):
        grid[r][6] = 0
    plot = ShmooPlot(instance="full-wall", site="0", binary_grid=grid,
                     nominal_pos=(3, 3))

    metrics = compute_ate_metrics(plot, {})

    assert metrics.nominal_pass is True
    assert metrics.has_high_v_wall is True
    assert metrics.hole_count == 0


def test_compute_ate_metrics_all_fail_and_short_wall_not_high_v():
    all_fail = [[0] * 7 for _ in range(7)]
    plot_fail = ShmooPlot(instance="all-fail", site="0",
                          binary_grid=all_fail, nominal_pos=(3, 3))
    metrics_fail = compute_ate_metrics(plot_fail, {})
    assert metrics_fail.pass_ratio == 0.0
    assert metrics_fail.has_high_v_wall is False

    short_wall = _make_grid(7)
    for r in range(2):
        short_wall[r][6] = 0
    plot_short = ShmooPlot(instance="short-wall", site="0",
                           binary_grid=short_wall, nominal_pos=(3, 3))
    metrics_short = compute_ate_metrics(plot_short, {})
    assert metrics_short.has_high_v_wall is False


def test_compute_ate_metrics_accepts_jagged_binary_grid_and_clamps_nominal():
    plot = ShmooPlot(
        instance="jagged",
        site="0",
        binary_grid=[[1, 1, 1], [1], [1, 0]],
        nominal_pos=(9, 9),
    )

    grid, nominal, flip_x, flip_y = normalize_plot_orientation(plot, {})
    assert grid == [[1, 1, 1], [1, 0, 0], [1, 0, 0]]
    assert nominal == (2, 2)
    assert (flip_x, flip_y) == (False, False)

    metrics = compute_ate_metrics(plot, {})
    assert metrics.nominal_pass is False
    assert metrics.pass_ratio == pytest.approx(5.0 / 9.0)


def test_reconcile_decision_all_branches():
    pass_preds = [0, 1, 0, 0, 0, 0]
    fail_preds = [1, 0, 0, 0, 0, 0]
    pass_probs = [0.1, 0.9, 0.5, 0.5, 0.5, 0.5]
    fail_probs = [0.85, 0.15, 0.5, 0.5, 0.5, 0.5]

    # 1. Nominal Fail overrides a CNN Pass.
    decision, conf, reason = reconcile_decision(
        pass_preds, pass_probs, _metrics(nominal_pass=False))
    assert (decision, conf, reason) == ("Fail", pytest.approx(0.9), "Nominal Fail")

    # 2. Tester Error/Alarm with CNN Pass -> Review; with CNN Fail -> Fail.
    decision, conf, reason = reconcile_decision(
        pass_preds, pass_probs, _metrics(error_count=1))
    assert (decision, conf, reason) == (
        "Review", pytest.approx(0.9), "Tester Error/Alarm present")

    decision, conf, reason = reconcile_decision(
        fail_preds, fail_probs, _metrics(error_count=1))
    assert (decision, conf, reason) == (
        "Fail", pytest.approx(0.85), "CNN Fail")

    # 3. Low confidence -> Review for both CNN Pass and CNN Fail.
    decision, conf, reason = reconcile_decision(
        pass_preds, [0.2, 0.6, 0.5, 0.5, 0.5, 0.5], _metrics())
    assert (decision, conf, reason) == (
        "Review", pytest.approx(0.6), "Low confidence (<0.75)")

    decision, conf, reason = reconcile_decision(
        fail_preds, [0.6, 0.4, 0.5, 0.5, 0.5, 0.5], _metrics())
    assert (decision, conf, reason) == (
        "Review", pytest.approx(0.6), "Low confidence (<0.75)")

    decision, conf, reason = reconcile_decision(
        pass_preds, [0.2, 0.6, 0.5, 0.5, 0.5, 0.5], _metrics(),
        review_threshold=0.8)
    assert (decision, conf, reason) == (
        "Review", pytest.approx(0.6), "Low confidence (<0.80)")

    # 4. Plain CNN decisions.
    decision, conf, reason = reconcile_decision(
        pass_preds, pass_probs, _metrics())
    assert (decision, conf, reason) == ("Pass", pytest.approx(0.9), "CNN Pass")

    decision, conf, reason = reconcile_decision(
        fail_preds, fail_probs, _metrics())
    assert (decision, conf, reason) == ("Fail", pytest.approx(0.85), "CNN Fail")

    # Geometry heuristics no longer override CNN.
    decision, conf, reason = reconcile_decision(
        pass_preds, pass_probs, _metrics(hole_count=1))
    assert (decision, conf, reason) == ("Pass", pytest.approx(0.9), "CNN Pass")

    decision, conf, reason = reconcile_decision(
        pass_preds, pass_probs, _metrics(has_high_v_wall=True))
    assert (decision, conf, reason) == ("Pass", pytest.approx(0.9), "CNN Pass")

    decision, conf, reason = reconcile_decision(
        fail_preds, fail_probs,
        _metrics(x_low_margin_steps=2, y_margin_steps=2))
    assert (decision, conf, reason) == ("Fail", pytest.approx(0.85), "CNN Fail")


def test_pipeline_matches_pure_cnn_except_guards():
    repo_root = Path(__file__).resolve().parents[1]
    samples = [
        (repo_root / "sample" / "sample_s2s.txt",
         repo_root / "sample" / "SHM_keywords_setting_s2s.json"),
        (repo_root / "sample" / "sample_char_studio.txt",
         repo_root / "sample" / "SHM_keywords_setting_char.json"),
    ]
    for log_path, cfg_path in samples:
        assert log_path.exists(), f"missing sample log: {log_path}"
        assert cfg_path.exists(), f"missing sample config: {cfg_path}"

    net, _ = backend.load_inference_model()
    for log_path, cfg_path in samples:
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        plots, _ = parse_shm_log(str(log_path), config, logger=lambda *a: None)
        assert len(plots) > 0
        results = backend.run_batched_inference(plots, config, net)
        for res in results:
            if (res.metrics.nominal_pass
                    and res.metrics.error_count == 0
                    and res.confidence >= 0.75):
                expected = "Pass" if res.cnn_preds[1] == 1 else "Fail"
                assert res.decision == expected
