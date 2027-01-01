# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ShmooPlot:
    instance: str
    site: str
    device_id: Optional[str] = None
    x_label: str = ""
    y_label: str = ""
    x_raw: List[str] = field(default_factory=list)
    y_raw: List[str] = field(default_factory=list)
    x_values: List[Optional[float]] = field(default_factory=list)
    y_values: List[Optional[float]] = field(default_factory=list)
    raw_grid: List[List[str]] = field(default_factory=list)     # 'P', '*', '.', '#', 'E'
    binary_grid: List[List[int]] = field(default_factory=list)  # 1=Pass, 0=Fail/Error
    nominal_pos: Tuple[int, int] = (0, 0)
    nominal_source: str = "center"  # "marker" | "axis_spec" | "center"
    error_positions: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def shape(self) -> Tuple[int, int]:
        if not self.binary_grid:
            return (0, 0)
        return (len(self.binary_grid), len(self.binary_grid[0]))

    @property
    def error_count(self) -> int:
        return len(self.error_positions)

    @property
    def title(self) -> str:
        return f"{self.instance}:{self.site}"


@dataclass
class AteMetrics:
    nominal_pass: bool
    pass_ratio: float
    hole_count: int
    interior_hole_count: int
    hole_cells: int
    has_high_v_wall: bool
    error_count: int
    x_min_pass: Optional[float] = None
    x_max_pass: Optional[float] = None
    x_low_margin_steps: int = 0
    x_low_margin: Optional[float] = None
    x_low_margin_pct: Optional[float] = None
    x_high_margin_steps: int = 0
    y_limit_pass: Optional[float] = None
    y_margin_steps: int = 0
    y_margin: Optional[float] = None
    y_margin_pct: Optional[float] = None


@dataclass
class AnalysisResult:
    plot: ShmooPlot
    cnn_preds: List[int]
    cnn_probs: List[float]
    cnn_label: str
    decision: str          # "Pass" | "Fail" | "Review"
    confidence: float
    decision_reason: str
    metrics: AteMetrics
