# -*- coding: utf-8 -*-
"""ATE geometry metrics and CNN-first decision logic."""

from collections import deque
from typing import List, Optional, Tuple

from shm_detect_tool.models import AteMetrics, ShmooPlot


def normalize_plot_orientation(
    plot: ShmooPlot, config: dict
) -> Tuple[List[List[int]], Tuple[int, int], bool, bool]:
    """Normalize binary grid so Pass is high-X/top-Y and Fail is low-X/bottom-Y.

    Standard layout returned:
      - columns left -> right: Fail side -> Pass side
      - rows top -> bottom: Pass side -> Fail side
      - top-right (0, W-1) is a Pass-dominant corner
      - bottom-left (H-1, 0) is a Fail-dominant corner

    Returns:
        (normalized_grid, normalized_nominal_pos, flip_x, flip_y)
    """
    x_pass_dir = str(config.get("x_pass_dir", "high")).lower()
    y_pass_dir = str(config.get("y_pass_dir", "high")).lower()

    raw_grid = plot.binary_grid or []
    height = len(raw_grid)
    width = max((len(row) for row in raw_grid), default=0)

    if height == 0 or width == 0:
        return ([], (0, 0), False, False)

    grid_in = [list(row) for row in raw_grid]
    for row in grid_in:
        if len(row) < width:
            row.extend([0] * (width - len(row)))

    x_vals = plot.x_values
    if (len(x_vals) == width
            and all(v is not None for v in x_vals)
            and x_vals[0] != x_vals[-1]):
        x_inc = x_vals[-1] > x_vals[0]
        if x_pass_dir == "high":
            flip_x = not x_inc
        else:
            flip_x = x_inc
    else:
        flip_x = (x_pass_dir == "low")

    y_vals = plot.y_values
    if (len(y_vals) == height
            and all(v is not None for v in y_vals)
            and y_vals[0] != y_vals[-1]):
        y_dec = y_vals[0] > y_vals[-1]
        if y_pass_dir == "high":
            flip_y = not y_dec
        else:
            flip_y = y_dec
    else:
        flip_y = (y_pass_dir == "low")

    if flip_x:
        grid = [list(reversed(row)) for row in grid_in]
    else:
        grid = [list(row) for row in grid_in]
    if flip_y:
        grid = list(reversed(grid))

    nom_r, nom_c = plot.nominal_pos
    nom_r = max(0, min(height - 1, int(nom_r)))
    nom_c = max(0, min(width - 1, int(nom_c)))
    norm_r = (height - 1 - nom_r) if flip_y else nom_r
    norm_c = (width - 1 - nom_c) if flip_x else nom_c
    return (grid, (norm_r, norm_c), flip_x, flip_y)


def _axis_val(values: List[Optional[float]], idx: int) -> Optional[float]:
    if idx < 0 or idx >= len(values):
        return None
    return values[idx]


def _clean_float(value: float) -> float:
    """Remove binary floating-point tail noise while preserving small scales."""
    return float(f"{value:.12g}")


def compute_ate_metrics(plot: ShmooPlot, config: dict) -> AteMetrics:
    """Compute deterministic geometry metrics from a shmoo plot."""
    grid, (nom_r, nom_c), flip_x, flip_y = normalize_plot_orientation(plot, config)
    height = len(grid)
    width = len(grid[0]) if height > 0 else 0

    if height == 0 or width == 0:
        return AteMetrics(
            nominal_pass=False,
            pass_ratio=0.0,
            hole_count=0,
            interior_hole_count=0,
            hole_cells=0,
            has_high_v_wall=False,
            error_count=0,
        )

    nominal_pass = bool(grid[nom_r][nom_c] == 1)
    pass_ratio = sum(sum(row) for row in grid) / float(height * width)
    visited = [[False] * width for _ in range(height)]
    hole_count = 0
    interior_hole_count = 0
    hole_cells = 0
    # informational only; used to exclude walls from hole_count, not used in decisions
    has_high_v_wall = False

    for start_r in range(height):
        for start_c in range(width):
            if grid[start_r][start_c] != 0 or visited[start_r][start_c]:
                continue
            comp: List[Tuple[int, int]] = []
            queue = deque([(start_r, start_c)])
            visited[start_r][start_c] = True
            while queue:
                r, c = queue.popleft()
                comp.append((r, c))
                if r > 0 and grid[r - 1][c] == 0 and not visited[r - 1][c]:
                    visited[r - 1][c] = True
                    queue.append((r - 1, c))
                if r + 1 < height and grid[r + 1][c] == 0 and not visited[r + 1][c]:
                    visited[r + 1][c] = True
                    queue.append((r + 1, c))
                if c > 0 and grid[r][c - 1] == 0 and not visited[r][c - 1]:
                    visited[r][c - 1] = True
                    queue.append((r, c - 1))
                if c + 1 < width and grid[r][c + 1] == 0 and not visited[r][c + 1]:
                    visited[r][c + 1] = True
                    queue.append((r, c + 1))

            if any(c == 0 or r == height - 1 for r, c in comp):
                # Main fail region touching the fail-side boundaries.
                continue
            rows_in_comp = {r for r, _ in comp}
            if (any(c == width - 1 for _, c in comp)
                    and len(rows_in_comp) >= 3
                    and min(rows_in_comp) <= nom_r):
                has_high_v_wall = True
            else:
                hole_count += 1
                hole_cells += len(comp)
                if all(0 < r < height - 1 and 0 < c < width - 1 for r, c in comp):
                    interior_hole_count += 1

    # A vertical fail wall on the right edge that reaches the bottom boundary is
    # skipped by the connected-component loop above. Detect it directly in the
    # top safety region only when the adjacent upper region still contains real
    # Pass cells (avoid flagging sparse near-All-Fail grids).
    if pass_ratio > 0.0:
        top_limit = min(nom_r, height - 1)
        right_top_fails = sum(
            1 for r in range(top_limit + 1)
            if grid[r][width - 1] == 0)
        upper_passes_left_of_edge = sum(
            1 for r in range(top_limit + 1)
            for c in range(width - 1)
            if grid[r][c] == 1)
        if right_top_fails >= 3 and upper_passes_left_of_edge >= 3:
            has_high_v_wall = True

    x_min_pass: Optional[float] = None
    x_max_pass: Optional[float] = None
    x_low_margin_steps = 0
    x_low_margin: Optional[float] = None
    x_low_margin_pct: Optional[float] = None
    x_high_margin_steps = 0
    y_limit_pass: Optional[float] = None
    y_margin_steps = 0
    y_margin: Optional[float] = None
    y_margin_pct: Optional[float] = None

    if nominal_pass:
        def orig_c(c: int) -> int:
            return (width - 1 - c) if flip_x else c

        def orig_r(r: int) -> int:
            return (height - 1 - r) if flip_y else r

        low_c = nom_c
        while low_c - 1 >= 0 and grid[nom_r][low_c - 1] == 1:
            low_c -= 1
        x_low_margin_steps = nom_c - low_c
        x_min_pass = _axis_val(plot.x_values, orig_c(low_c))
        x_nom = _axis_val(plot.x_values, orig_c(nom_c))
        if x_nom is not None and x_min_pass is not None:
            x_low_margin = _clean_float(abs(x_nom - x_min_pass))
            if x_nom != 0:
                x_low_margin_pct = _clean_float(
                    x_low_margin / abs(x_nom) * 100.0)
            else:
                x_low_margin_pct = None

        high_c = nom_c
        while high_c + 1 < width and grid[nom_r][high_c + 1] == 1:
            high_c += 1
        x_high_margin_steps = high_c - nom_c
        x_max_pass = _axis_val(plot.x_values, orig_c(high_c))

        lim_r = nom_r
        while lim_r + 1 < height and grid[lim_r + 1][nom_c] == 1:
            lim_r += 1
        y_margin_steps = lim_r - nom_r
        y_limit_pass = _axis_val(plot.y_values, orig_r(lim_r))
        y_nom = _axis_val(plot.y_values, orig_r(nom_r))
        if y_nom is not None and y_limit_pass is not None:
            y_margin = _clean_float(abs(y_nom - y_limit_pass))
            if y_nom != 0:
                y_margin_pct = _clean_float(
                    y_margin / abs(y_nom) * 100.0)
            else:
                y_margin_pct = None

    return AteMetrics(
        nominal_pass=nominal_pass,
        pass_ratio=pass_ratio,
        hole_count=hole_count,
        interior_hole_count=interior_hole_count,
        hole_cells=hole_cells,
        has_high_v_wall=has_high_v_wall,
        error_count=plot.error_count,
        x_min_pass=x_min_pass,
        x_max_pass=x_max_pass,
        x_low_margin_steps=x_low_margin_steps,
        x_low_margin=x_low_margin,
        x_low_margin_pct=x_low_margin_pct,
        x_high_margin_steps=x_high_margin_steps,
        y_limit_pass=y_limit_pass,
        y_margin_steps=y_margin_steps,
        y_margin=y_margin,
        y_margin_pct=y_margin_pct,
    )


def reconcile_decision(
    cnn_preds: List[int],
    cnn_probs: List[float],
    metrics: AteMetrics,
    review_threshold: float = 0.75,
) -> Tuple[str, float, str]:
    """Combine CNN prediction with fact-only ATE guards."""
    pred_pass = (int(cnn_preds[1]) == 1)
    confidence = float(cnn_probs[1] if pred_pass else cnn_probs[0])

    # 1. Hard fact: the nominal operating point itself failed.
    if not metrics.nominal_pass:
        return ("Fail", confidence, "Nominal Fail")
    # 2. Hard fact: tester error/alarm present while CNN predicts Pass.
    if metrics.error_count > 0 and pred_pass:
        return ("Review", confidence, "Tester Error/Alarm present")
    # 3. CNN confidence too low.
    if confidence < review_threshold:
        return ("Review", confidence, f"Low confidence (<{review_threshold:.2f})")
    # 4. Plain CNN decision.
    if pred_pass:
        return ("Pass", confidence, "CNN Pass")
    return ("Fail", confidence, "CNN Fail")
