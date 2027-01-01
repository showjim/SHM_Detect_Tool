# -*- coding=utf-8 -*-
import os
import re
import time
from typing import List, Optional, Tuple

import xlsxwriter

from shm_detect_tool.parser import parse_engineering_value


def getKeyWordFromSettingFile(config_details):
    TER_keyword = {'Platform': '', 'Item': '', 'SiteNum': '', 'PatName': '', 'PlotStart': '', 'PlotEnd': '',
                   'RowOffset': '', 'PassSymbol': '', 'FailSymbol': ''}
    TER_keyword['Platform'] = 'TER'
    TER_keyword['Item'] = config_details["keyword_item"]
    TER_keyword['SiteNum'] = config_details["keyword_site"]
    TER_keyword['PlotStart'] = config_details["keyword_start"]
    TER_keyword['PlotEnd'] = config_details["keyword_end"]
    TER_keyword['RowOffset'] = '1'
    TER_keyword['PassSymbol'] = config_details["keyword_pass"]
    TER_keyword['FailSymbol'] = config_details["keyword_fail"]
    return TER_keyword


def _extract_x_values_from_end_line(line_clean: str) -> List[Optional[float]]:
    tokens = line_clean.split()
    while tokens and parse_engineering_value(tokens[-1]) is None:
        tokens.pop()
    if not tokens:
        return []
    return [parse_engineering_value(token) for token in tokens]


def parse_correlation_log(each_file: str, each_site: str,
                          dict_keyword: dict) -> List[dict]:
    """Parse one CHAR log for a single site into structured shmoo blocks.

    Every returned dict has keys: file, site, item_info, rows, x_values.
    Phase 1 fixes are preserved (CR/LF stripping, empty PatName guard,
    newline-free cells, skipping blank plot lines).
    """
    records: List[dict] = []
    flag = 0
    startPlot = 0
    site_flag = 0
    each_item_info: List[str] = []
    each_plot: List[str] = []
    tmp_pattern_info = ""
    target_site_line = f"{dict_keyword['SiteNum']}{each_site}".strip()
    pat_name = dict_keyword.get('PatName', '')

    with open(each_file, 'r', encoding='utf-8') as file:
        for line in file:
            line_clean = line.rstrip('\r\n')
            if 'VBT error' in line:
                continue
            if re.match(dict_keyword['Item'], line) is not None:
                each_item_info.append(line_clean)
                flag = 1
                tmp_pattern_info = ""
            if (dict_keyword['SiteNum'] in line_clean
                    and line_clean.strip() != target_site_line and flag == 1):
                each_item_info = []
                site_flag = 0
            if line_clean.strip() == target_site_line and flag == 1:
                each_item_info.append(line_clean)
                site_flag = 1
                continue
            if pat_name and pat_name in line_clean and flag == 1 and startPlot == 0:
                tmp_pattern_info = line_clean
            if (line.strip().startswith(dict_keyword['PlotStart'])
                    and flag == 1 and site_flag == 1):
                startPlot = 1
                if tmp_pattern_info:
                    each_item_info.append(tmp_pattern_info)
            if startPlot == 1 and flag == 1 and site_flag == 1:
                if line_clean.strip():
                    each_plot.append(line_clean)
            if (dict_keyword['PlotEnd'] in line and flag == 1
                    and startPlot == 1 and site_flag == 1):
                plot_rows: List[List[str]] = []
                for each_plot_line in each_plot:
                    tmpstr = each_plot_line.split()
                    if dict_keyword['PlotEnd'] not in each_plot_line:
                        for i in range(1, len(tmpstr)):
                            tmp = tmpstr[i]
                            if re.match(dict_keyword['PassSymbol'], tmp) is not None:
                                tmpstr[i] = 'P'
                            if re.match(dict_keyword['FailSymbol'], tmp) is not None:
                                tmpstr[i] = '.'
                    plot_rows.append(tmpstr)
                records.append({
                    "file": each_file,
                    "site": str(each_site),
                    "item_info": list(each_item_info),
                    "rows": plot_rows,
                    "x_values": _extract_x_values_from_end_line(line_clean),
                })
                startPlot = 0
                flag = 0
                site_flag = 0
                each_item_info = []
                each_plot = []
                tmp_pattern_info = ""
    return records


def _extract_grid(record: dict) -> List[List[str]]:
    grid: List[List[str]] = []
    for row in record.get("rows", []):
        if len(row) >= 2 and all(cell in ('P', '.') for cell in row[1:]):
            grid.append(list(row[1:]))
    return grid


def _pass_rate(grid: List[List[str]]) -> float:
    total = 0
    passed = 0
    for row in grid:
        for cell in row:
            if cell in ('P', '.'):
                total += 1
                if cell == 'P':
                    passed += 1
    if total == 0:
        return 0.0
    return passed / float(total) * 100.0


def _first_pass_col(row: List[str]) -> Optional[int]:
    for col_idx, cell in enumerate(row):
        if cell == 'P':
            return col_idx
    return None


def _extract_vmin(record: dict, grid: List[List[str]]) -> Optional[float]:
    x_values = record.get("x_values") or []
    if not grid or not x_values:
        return None
    mid = len(grid) // 2
    col = _first_pass_col(grid[mid])
    if col is None:
        min_col: Optional[int] = None
        for row in grid:
            row_col = _first_pass_col(row)
            if row_col is not None and (min_col is None or row_col < min_col):
                min_col = row_col
        col = min_col
    if col is None or col >= len(x_values):
        return None
    return x_values[col]


def compute_correlation_summary(
    site_streams: List[Tuple[str, str, List[dict]]]
) -> List[dict]:
    """Compute per-item cross-site quantitative correlation summary."""
    max_items = max((len(recs) for _, _, recs in site_streams), default=0)
    summaries: List[dict] = []
    for idx in range(max_items):
        present = []
        for file_path, site_id, records in site_streams:
            if idx < len(records):
                present.append((file_path, str(site_id), records[idx]))
        if not present:
            continue

        item_name = ""
        for _, _, record in present:
            info = record.get("item_info") or []
            if info and str(info[0]).strip():
                item_name = str(info[0]).strip()
                break
        if not item_name:
            item_name = f"Item_{idx + 1}"

        symbol_sets: dict = {}
        site_parts: List[str] = []
        vmins: List[float] = []
        for _, site_id, record in present:
            grid = _extract_grid(record)
            for r_idx, row in enumerate(grid):
                for c_idx, cell in enumerate(row):
                    if cell in ('P', '.'):
                        symbol_sets.setdefault((r_idx, c_idx), set()).add(cell)
            rate = _pass_rate(grid)
            site_parts.append(f"S{site_id}:{rate:.1f}%")
            vmin = _extract_vmin(record, grid)
            if vmin is not None:
                vmins.append(vmin)

        hamming_diff = sum(
            1 for symbols in symbol_sets.values()
            if 'P' in symbols and '.' in symbols)
        if len(vmins) >= 2:
            delta_vmin: Optional[float] = max(vmins) - min(vmins)
        else:
            delta_vmin = None

        summaries.append({
            "item_name": item_name,
            "sites_compared": len(present),
            "hamming_diff": hamming_diff,
            "delta_vmin": delta_vmin,
            "site_summary": " | ".join(site_parts),
        })

    summaries.sort(
        key=lambda item: (
            item["hamming_diff"],
            item["delta_vmin"] if item["delta_vmin"] is not None else -1.0,
        ),
        reverse=True,
    )
    return summaries


def _write_correlation_summary_sheet(workbook, summary: List[dict]):
    worksheet = workbook.add_worksheet('Correlation Summary')
    header_fmt = workbook.add_format({'bold': True})
    highlight_fmt = workbook.add_format({'bg_color': '#FFEB9C'})
    headers = ['Rank', 'Item', 'Sites Compared', 'Hamming Diff Cells',
               'Delta Vmin', 'Per-Site Pass Rate']
    worksheet.write_row(0, 0, headers, header_fmt)
    for idx, item in enumerate(summary):
        row = idx + 1
        fmt = highlight_fmt if item["hamming_diff"] > 0 else None
        values = [
            idx + 1,
            item["item_name"],
            item["sites_compared"],
            item["hamming_diff"],
            item["delta_vmin"],
            item["site_summary"],
        ]
        for col_idx, value in enumerate(values):
            if value is None:
                continue
            if isinstance(value, bool):
                worksheet.write_boolean(row, col_idx, value, fmt)
            elif isinstance(value, (int, float)):
                worksheet.write_number(row, col_idx, value, fmt)
            else:
                worksheet.write_string(row, col_idx, str(value), fmt)
    worksheet.freeze_panes(1, 0)
    for col_idx, width in enumerate([6, 30, 15, 18, 12, 36]):
        worksheet.set_column(col_idx, col_idx, width)


def _write_correlation_detail_sheet(workbook,
                                    site_streams: List[Tuple[str, str, List[dict]]],
                                    totalsiteCnt: int,
                                    interval_columns: int,
                                    row_offset: int = 1):
    worksheet = workbook.add_worksheet('Sheet')
    pass_fmt = workbook.add_format({'bg_color': '#00EE00'})
    fail_fmt = workbook.add_format({'bg_color': '#DC143C'})
    yellow_fmt = workbook.add_format({'bg_color': '#FFFF00'})
    overlay_col_start = totalsiteCnt * interval_columns
    overlay_cells: dict = {}
    overlay_info: dict = {}

    for siteCnt, (each_file, each_site, records) in enumerate(site_streams, start=1):
        base_col = (siteCnt - 1) * interval_columns
        worksheet.write_string(0, base_col, each_file)
        row = 1
        for record in records:
            for info_line in record["item_info"]:
                worksheet.write_string(row, base_col, info_line)
                info_key = (row, overlay_col_start)
                overlay_info[info_key] = overlay_info.get(info_key, "") + info_line
                row += 1
            for tokens in record["rows"]:
                for token_idx, token in enumerate(tokens):
                    col = base_col + token_idx
                    if token == 'P':
                        worksheet.write_string(row, col, token, pass_fmt)
                    elif token == '.':
                        worksheet.write_string(row, col, token, fail_fmt)
                    else:
                        worksheet.write_string(row, col, token)

                    overlay_col = overlay_col_start + token_idx
                    key = (row, overlay_col)
                    overlay_cells[key] = overlay_cells.get(key, "") + token
                row += 1
            row += row_offset

    for (row, col), combined in sorted(overlay_info.items()):
        worksheet.write_string(row, col, combined)
    for (row, col), combined in sorted(overlay_cells.items()):
        if 'P' in combined and '.' in combined:
            worksheet.write_string(row, col, combined, yellow_fmt)
        else:
            worksheet.write_string(row, col, combined)
    return worksheet


def getDatalogInfo(TER_keyword, file_paths: str, site_lbl: str,
                   interval_columns: int,
                   output_dir: Optional[str] = None) -> str:
    totalsiteCnt = 0
    str_sites = []
    site_lbl_list = site_lbl.split(';')

    TER_files = [p.strip() for p in file_paths.split(';') if p.strip()]
    while len(site_lbl_list) < len(TER_files):
        site_lbl_list.append('')
    for i in range(len(TER_files)):
        select_sites = site_lbl_list[i]
        if select_sites == "":
            select_sites = getAllSiteNums(TER_files[i], TER_keyword)
        site_items = [s.strip() for s in select_sites.split(',') if s.strip()]
        totalsiteCnt = totalsiteCnt + len(site_items)
        str_sites.append(site_items)

    print("totalsiteCnt= " + str(totalsiteCnt))

    site_streams: List[Tuple[str, str, List[dict]]] = []
    for each_file, sites_TER in zip(TER_files, str_sites):
        for each_site in sites_TER:
            records = parse_correlation_log(each_file, each_site, TER_keyword)
            site_streams.append((each_file, str(each_site), records))

    summary = compute_correlation_summary(site_streams)

    time_flag = time.strftime('%Y_%m_%d_%H_%M_%S', time.localtime(time.time()))
    out_dir = output_dir or os.getcwd()
    report_file = os.path.join(out_dir, f'shmplot_{time_flag}.xlsx')

    workbook = xlsxwriter.Workbook(report_file)
    _write_correlation_summary_sheet(workbook, summary)
    try:
        row_offset = int(TER_keyword.get('RowOffset', '1'))
    except (TypeError, ValueError):
        row_offset = 1
    _write_correlation_detail_sheet(
        workbook, site_streams, totalsiteCnt, interval_columns, row_offset)
    workbook.close()
    return report_file


def getAllSiteNums(each_file, TER_keyword):
    site_kw = TER_keyword['SiteNum']
    if not site_kw:
        return ''
    site_info = set()
    with open(each_file, 'r', encoding='utf-8') as file:
        for each_line in file:
            if site_kw in each_line:
                idx = each_line.find(site_kw)
                after = each_line[idx + len(site_kw):]
                match = re.search(r'\d+', after)
                if match:
                    site_info.add(int(match.group()))
    return ','.join(str(x) for x in sorted(site_info))


if __name__ == '__main__':
    import json
    with open(r'SHM_keywords_setting.json') as config_file:
        config_details = json.load(config_file)
    TER_keyword = getKeyWordFromSettingFile(config_details)
    print("CharDataCorrelation module loaded. Use getDatalogInfo() to run.")
