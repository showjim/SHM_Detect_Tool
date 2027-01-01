# -*- coding: utf-8 -*-
import os

import pytest

from shm_detect_tool.Source.CharDataCorrelation import (
    compute_correlation_summary,
    getAllSiteNums,
    getDatalogInfo,
    parse_correlation_log,
)
from tests.xlsx_reader import read_xlsx

TER_KEYWORD = {
    "Platform": "TER",
    "Item": "<",
    "SiteNum": "Site: ",
    "PatName": "",
    "PlotStart": "Tcoef(%)",
    "PlotEnd": "Vcoef(%)",
    "RowOffset": "1",
    "PassSymbol": "P",
    "FailSymbol": "\\.",
}


def _write_correlation_log(path, sites, newline="\r\n"):
    lines = []
    for site in sites:
        lines.extend([
            "<Item_Block>",
            f"Site: {site}",
            "Pat_Name: demo.pat",
            "Tcoef(%)",
            "\t1.0\tP\t.\tP",
            "\t0.5\t.\tP\tP",
            "\t\t0.1\t0.2\t0.3\t:Vcoef(%)",
            "",
        ])
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(newline.join(lines) + newline)


def _write_items_log(path, site, items):
    lines = []
    for item_name, grid in items:
        lines.extend([
            f"<{item_name}>",
            f"Site: {site}",
            "Pat_Name: demo.pat",
            "Tcoef(%)",
        ])
        y_value = 1.0
        for row in grid:
            lines.append("\t%.1f\t%s" % (y_value, "\t".join(row)))
            y_value -= 0.1
        lines.append("\t\t0.1\t0.2\t0.3\t:Vcoef(%)")
        lines.append("")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\r\n".join(lines) + "\r\n")


def test_get_all_site_nums_crlf_and_trailing_text(tmp_path):
    log_path = tmp_path / "sites.txt"
    with open(log_path, "w", encoding="utf-8", newline="") as f:
        f.write("Site 2 Pattern...\r\n")
        f.write("Site 0\r\n")
        f.write("Site 2 Pattern(s)\r\n")

    assert getAllSiteNums(str(log_path), {"SiteNum": "Site"}) == "0,2"


def test_get_datalog_info_multi_file_distinct_sites(tmp_path):
    file1 = tmp_path / "file1.txt"
    file2 = tmp_path / "file2.txt"
    _write_correlation_log(file1, [0, 1])
    _write_correlation_log(file2, [2, 3])

    report_file = getDatalogInfo(
        TER_KEYWORD,
        f"{file1};{file2}",
        "",
        25,
        output_dir=str(tmp_path),
    )

    assert os.path.exists(report_file)
    assert os.path.dirname(report_file) == str(tmp_path)

    sheet_names, sheets = read_xlsx(report_file)
    assert sheet_names == ["Correlation Summary", "Sheet"]
    sheet = sheets["Sheet"]
    headers = [
        sheet.get((1, 1)),
        sheet.get((1, 26)),
        sheet.get((1, 51)),
        sheet.get((1, 76)),
    ]
    assert headers == [str(file1), str(file1), str(file2), str(file2)]


def test_parse_correlation_log_empty_patname_no_spurious_line(tmp_path):
    log_path = tmp_path / "patname.txt"
    with open(log_path, "w", encoding="utf-8", newline="") as f:
        f.write("<Item_Block>\r\n")
        f.write("Site: 0\r\n")
        f.write("random unrelated text\r\n")
        f.write("Tcoef(%)\r\n")
        f.write("P . P\r\n")
        f.write("Vcoef(%)\r\n")

    records = parse_correlation_log(str(log_path), "0", TER_KEYWORD)
    assert len(records) == 1
    record = records[0]
    assert record["file"] == str(log_path)
    assert record["site"] == "0"
    assert record["x_values"] == []
    assert any("<Item_Block>" in value for value in record["item_info"])
    assert any("Site: 0" in value for value in record["item_info"])
    assert not any(
        "random unrelated text" in value for value in record["item_info"])
    assert all(
        "\r" not in value and "\n" not in value
        for value in record["item_info"])
    flat_cells = [cell for row in record["rows"] for cell in row]
    assert "P" in flat_cells and "." in flat_cells
    assert all(
        "\r" not in cell and "\n" not in cell for cell in flat_cells)


def test_correlation_summary_sheet_and_hamming_sort(tmp_path):
    file1 = tmp_path / "f1.txt"
    file2 = tmp_path / "f2.txt"
    _write_items_log(file1, 0, [
        ("Item_Common", [["P", "P", "P"], ["P", "P", "P"]]),
        ("Item_Diff", [["P", "P", "P"], ["P", ".", "P"]]),
    ])
    _write_items_log(file2, 1, [
        ("Item_Common", [["P", "P", "P"], ["P", "P", "P"]]),
        ("Item_Diff", [[".", ".", "."], ["P", ".", "P"]]),
    ])

    records0 = parse_correlation_log(str(file1), "0", TER_KEYWORD)
    records1 = parse_correlation_log(str(file2), "1", TER_KEYWORD)
    assert len(records0) == 2
    assert records0[0]["x_values"] == pytest.approx([0.1, 0.2, 0.3])
    summaries = compute_correlation_summary([
        (str(file1), "0", records0),
        (str(file2), "1", records1),
    ])
    assert [item["hamming_diff"] for item in summaries] == [3, 0]

    report_file = getDatalogInfo(
        TER_KEYWORD,
        f"{file1};{file2}",
        "",
        25,
        output_dir=str(tmp_path),
    )
    sheet_names, sheets = read_xlsx(report_file)
    assert sheet_names == ["Correlation Summary", "Sheet"]
    summary_sheet = sheets["Correlation Summary"]
    assert [summary_sheet[(1, col)] for col in range(1, 7)] == [
        "Rank", "Item", "Sites Compared", "Hamming Diff Cells",
        "Delta Vmin", "Per-Site Pass Rate",
    ]
    assert summary_sheet[(2, 2)] == "<Item_Diff>"
    assert summary_sheet[(2, 4)] == 3
    assert summary_sheet[(3, 2)] == "<Item_Common>"
    assert summary_sheet[(3, 4)] == 0
    hamming_values = [summary_sheet[(2, 4)], summary_sheet[(3, 4)]]
    assert hamming_values == sorted(hamming_values, reverse=True)
    assert summary_sheet[(2, 6)] == "S0:83.3% | S1:33.3%"
    assert summary_sheet[(3, 6)] == "S0:100.0% | S1:100.0%"


def test_detail_sheet_overlay_combines_sites(tmp_path):
    file1 = tmp_path / "ov1.txt"
    file2 = tmp_path / "ov2.txt"
    _write_items_log(file1, 0, [("Item_One", [["P", "P"]])])
    _write_items_log(file2, 1, [("Item_One", [[".", "P"]])])

    report_file = getDatalogInfo(
        TER_KEYWORD,
        f"{file1};{file2}",
        "0;1",
        10,
        output_dir=str(tmp_path),
    )
    _, sheets = read_xlsx(report_file)
    sheet = sheets["Sheet"]
    # Overlay starts at totalsiteCnt * interval_columns = 2 * 10 (1-index col 21).
    assert sheet[(5, 21)] == "1.01.0"
    assert sheet[(5, 22)] == "P."
