# -*- coding: utf-8 -*-
"""XlsxWriter-based dual-sheet analysis report generation."""

from typing import Callable, List, Optional

import xlsxwriter

from shm_detect_tool.models import AnalysisResult

_SUMMARY_HEADERS = [
    "Instance", "Site", "Device", "Decision", "Confidence", "CNN Label",
    "Note", "Vmin", "Vmax", "V_Margin", "Y_Limit", "Y_Margin",
    "Holes", "Errors",
]

_RESULT_HEADERS = [
    "Instance", "Site", "Device", "Decision", "Confidence", "CNN Label",
    "Note", "Vmin", "V_Margin", "Y_Limit", "Y_Margin", "Holes",
    "Errors",
]

_DECISION_COLORS = {
    "Pass": "#C6EFCE",
    "Fail": "#FFC7CE",
    "Review": "#FFEB9C",
}

_DECISION_RANK = {"Review": 0, "Fail": 1, "Pass": 2}


def _write_cell(worksheet, row: int, col: int, value, fmt=None):
    if value is None:
        return
    if isinstance(value, bool):
        worksheet.write_boolean(row, col, value, fmt)
    elif isinstance(value, (int, float)):
        worksheet.write_number(row, col, value, fmt)
    else:
        worksheet.write_string(row, col, str(value), fmt)


def _margin_sort_key(value: Optional[float]):
    if value is None:
        return (0, 0.0)
    return (1, float(value))


def _sorted_results(results: List[AnalysisResult]) -> List[AnalysisResult]:
    return sorted(
        results,
        key=lambda res: (
            _DECISION_RANK.get(res.decision, 3),
            _margin_sort_key(res.metrics.x_low_margin),
            _margin_sort_key(res.metrics.y_margin),
        ),
    )


def format_report_note(res: AnalysisResult) -> str:
    """Note is empty on routine CNN rows; otherwise show the guard that fired."""
    reason = (res.decision_reason or "").strip()
    return "" if reason in ("", "CNN Pass", "CNN Fail") else reason


def _write_summary_sheet(worksheet, workbook, results: List[AnalysisResult]):
    header_fmt = workbook.add_format({"bold": True})
    label_fmt = workbook.add_format({"bold": True})
    pct_fmt = workbook.add_format({"num_format": "0.0%"})
    decision_fmts = {
        name: workbook.add_format({"bg_color": color})
        for name, color in _DECISION_COLORS.items()
    }

    total = len(results)
    pass_count = sum(1 for r in results if r.decision == "Pass")
    fail_count = sum(1 for r in results if r.decision == "Fail")
    review_count = sum(1 for r in results if r.decision == "Review")
    shmoos_with_holes = sum(1 for r in results if r.metrics.hole_count > 0)
    shmoos_with_errors = sum(1 for r in results if r.metrics.error_count > 0)
    total_holes = sum(r.metrics.hole_count for r in results)
    total_errors = sum(r.metrics.error_count for r in results)

    def ratio(count: int) -> float:
        return (count / float(total)) if total else 0.0

    worksheet.write_row(0, 0, ["Metric", "Count", "Share"], header_fmt)
    summary_rows = [
        ("Total Shmoos", total, None),
        ("Pass", pass_count, ratio(pass_count)),
        ("Fail", fail_count, ratio(fail_count)),
        ("Review", review_count, ratio(review_count)),
        ("Shmoos with Holes", shmoos_with_holes, ratio(shmoos_with_holes)),
        ("Shmoos with Errors", shmoos_with_errors, ratio(shmoos_with_errors)),
        ("Total Holes", total_holes, None),
        ("Total Errors", total_errors, None),
    ]
    for offset, (label, count, share) in enumerate(summary_rows, start=1):
        worksheet.write_string(offset, 0, label, label_fmt)
        worksheet.write_number(offset, 1, count)
        if share is not None:
            worksheet.write_number(offset, 2, share, pct_fmt)

    header_row = 10
    worksheet.write_row(header_row, 0, _SUMMARY_HEADERS, header_fmt)
    worksheet.freeze_panes(header_row + 1, 0)

    widths = [30, 10, 12, 12, 12, 16, 28, 10, 10, 12, 10, 12, 8, 8]
    for col_idx, width in enumerate(widths):
        worksheet.set_column(col_idx, col_idx, width)

    row = header_row + 1
    for res in _sorted_results(results):
        plot = res.plot
        metrics = res.metrics
        values = [
            plot.instance,
            plot.site,
            plot.device_id or "",
            res.decision,
            res.confidence,
            res.cnn_label,
            format_report_note(res),
            metrics.x_min_pass,
            metrics.x_max_pass,
            metrics.x_low_margin,
            metrics.y_limit_pass,
            metrics.y_margin,
            metrics.hole_count,
            metrics.error_count,
        ]
        for col_idx, value in enumerate(values):
            if col_idx == 3:
                fmt = decision_fmts.get(str(value))
                worksheet.write_string(row, col_idx, str(value), fmt)
            elif col_idx == 4:
                worksheet.write_number(row, col_idx, float(value), pct_fmt)
            else:
                _write_cell(worksheet, row, col_idx, value)
        row += 1


def _write_result_rows(worksheet, workbook, results: List[AnalysisResult],
                       start_row: int, base_col: int) -> int:
    decision_fmts = {
        name: workbook.add_format({"bg_color": color})
        for name, color in _DECISION_COLORS.items()
    }
    grid_pass_fmt = workbook.add_format({"bg_color": "#008000"})
    grid_fail_fmt = workbook.add_format({"bg_color": "#FF0000"})
    grid_error_fmt = workbook.add_format({"bg_color": "#FFA500"})
    pct_fmt = workbook.add_format({"num_format": "0.0%"})

    row = start_row
    block_first_detail_row = None
    block_last_detail_row = None
    block_max_detail_cols = 0
    for res in results:
        plot = res.plot
        metrics = res.metrics
        main_values = [
            plot.instance,
            plot.site,
            plot.device_id or "",
            res.decision,
            round(res.confidence, 4),
            res.cnn_label,
            format_report_note(res),
            metrics.x_min_pass,
            metrics.x_low_margin,
            metrics.y_limit_pass,
            metrics.y_margin,
            metrics.hole_count,
            metrics.error_count,
        ]
        for col_offset, value in enumerate(main_values):
            if col_offset == 3:
                fmt = decision_fmts.get(str(value))
                worksheet.write_string(row, base_col + col_offset, str(value), fmt)
            elif col_offset == 4:
                worksheet.write_number(
                    row, base_col + col_offset, float(value), pct_fmt)
            else:
                _write_cell(worksheet, row, base_col + col_offset, value)
        worksheet.set_row(row, None, None, {"collapsed": True})
        row += 1

        detail_first_row = row
        result_max_cols = 0
        for r_idx, raw_row in enumerate(plot.raw_grid):
            y_text = plot.y_raw[r_idx] if r_idx < len(plot.y_raw) else ""
            values = [y_text] + list(raw_row)
            worksheet.set_row(row, None, None, {"level": 1, "hidden": True})
            for col_offset, value in enumerate(values):
                worksheet.write_string(row, base_col + col_offset, str(value))
            result_max_cols = max(result_max_cols, len(values))
            row += 1

        axis_values = [plot.y_label] + list(plot.x_raw)
        worksheet.set_row(row, None, None, {"level": 1, "hidden": True})
        for col_offset, value in enumerate(axis_values):
            worksheet.write_string(row, base_col + col_offset, str(value))
        result_max_cols = max(result_max_cols, len(axis_values))
        detail_last_row = row
        row += 1

        if block_first_detail_row is None:
            block_first_detail_row = detail_first_row
        block_last_detail_row = detail_last_row
        block_max_detail_cols = max(block_max_detail_cols, result_max_cols)

    if (block_first_detail_row is not None
            and block_last_detail_row is not None
            and block_last_detail_row >= block_first_detail_row
            and block_max_detail_cols > 1):
        first_col = base_col + 1
        last_col = base_col + block_max_detail_cols - 1
        for symbol in ("P", "*"):
            worksheet.conditional_format(
                block_first_detail_row, first_col,
                block_last_detail_row, last_col,
                {"type": "cell", "criteria": "equal to",
                 "value": f'"{symbol}"', "format": grid_pass_fmt})
        for symbol in (".", "#"):
            worksheet.conditional_format(
                block_first_detail_row, first_col,
                block_last_detail_row, last_col,
                {"type": "cell", "criteria": "equal to",
                 "value": f'"{symbol}"', "format": grid_fail_fmt})
        worksheet.conditional_format(
            block_first_detail_row, first_col,
            block_last_detail_row, last_col,
            {"type": "cell", "criteria": "equal to",
             "value": '"E"', "format": grid_error_fmt})
    return row


def _write_result_header(worksheet, row: int, base_col: int, fmt):
    worksheet.write_row(row, base_col, _RESULT_HEADERS, fmt)


def generate_analysis_report_xlsx(
    results: List[AnalysisResult],
    filename: str,
    parallel_gap: str = "Disable",
    sites_list: Optional[List[str]] = None,
    logger: Callable = print,
) -> str:
    """Write the dual-sheet Phase 2 analysis report.

    Sheet 1 "Summary" contains aggregate counts and a prioritized detail
    table sorted by decision severity and quantitative margins.
    Sheet 2 "SHM Result" contains collapsible per-shmoo grids, optionally
    laid out side-by-side per site when parallel_gap is enabled.
    """
    report_name = filename + "_report.xlsx"
    try:
        workbook = xlsxwriter.Workbook(report_name)
        summary_ws = workbook.add_worksheet("Summary")
        result_ws = workbook.add_worksheet("SHM Result")
        result_ws.outline_settings(True, False, True, False)
        header_fmt = workbook.add_format({"bold": True})

        _write_summary_sheet(summary_ws, workbook, results)

        parallel_enabled = str(parallel_gap) != "Disable"
        if parallel_enabled:
            effective_sites: List[str] = [str(s) for s in (sites_list or [])]
            if not effective_sites:
                seen = set()
                for res in results:
                    site = str(res.plot.site)
                    if site not in seen:
                        seen.add(site)
                        effective_sites.append(site)
            if not effective_sites:
                effective_sites = [""]
            interval_columns = int(parallel_gap)
            for site_idx, site in enumerate(effective_sites):
                base_col = site_idx * interval_columns
                _write_result_header(result_ws, 0, base_col, header_fmt)
                site_results = [
                    res for res in results if str(res.plot.site) == site
                ]
                _write_result_rows(
                    result_ws, workbook, site_results, 1, base_col)
        else:
            _write_result_header(result_ws, 0, 0, header_fmt)
            _write_result_rows(result_ws, workbook, results, 1, 0)

        workbook.close()
        logger("Xlsx file is written!")
    except xlsxwriter.exceptions.FileCreateError:
        logger("Please close " + report_name.split("/")[-1])

    return report_name
