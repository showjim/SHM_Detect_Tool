# -*- coding: utf-8 -*-
import json
from pathlib import Path

import pytest

from shm_detect_tool.parser import parse_engineering_value, parse_shm_log

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample"

LEFT_CONFIG = {
    "keyword_site": "Site: ",
    "keyword_item": "<",
    "keyword_start": "Tcoef(%)",
    "keyword_end": "Vcoef(%)",
    "keyword_pass": "P|\\*",
    "keyword_fail": "\\.|#",
    "keyword_y_axis_pos": "left",
}

RIGHT_CONFIG = {
    "keyword_site": "Site",
    "keyword_item": "<",
    "keyword_start": "Tcoef(AC Spec)",
    "keyword_end": "X Axis: Vcoef(DC Spec)",
    "keyword_pass": "\\+",
    "keyword_fail": "-|E",
    "keyword_y_axis_pos": "right",
}


def _write_log(path, lines):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("900.000 m", 0.9),
        ("800.000m", 0.8),
        ("001.200", 1.2),
        ("1.500", 1.5),
        ("25.5 ns", 25.5e-9),
        ("100 MHz", 100e6),
        ("1.1 V", 1.1),
        ("001.040", 1.04),
        ("N/A", None),
    ],
)
def test_parse_engineering_value(text, expected):
    result = parse_engineering_value(text)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_parse_engineering_value_no_float_noise():
    value_700 = parse_engineering_value("700.000 m")
    assert value_700 == 0.7
    assert str(value_700) == "0.7"
    value_ns = parse_engineering_value("25.5 ns")
    assert value_ns == 2.55e-8
    assert str(value_ns) == "2.55e-08"


def test_parse_shm_log_handles_invalid_utf8_bytes(tmp_path):
    log_path = tmp_path / "bad_bytes.txt"
    payload = "\n".join([
        "<Item_BadBytes>",
        "Site: 0",
        "Tcoef(%)",
        "\t1.0\tP\t.",
        "\t\t0.1\t0.5\t:Vcoef(%)",
    ]).encode("utf-8")
    log_path.write_bytes(b"\xff\xfe invalid header\n" + payload + b"\n")

    plots, _ = parse_shm_log(
        str(log_path), LEFT_CONFIG, logger=lambda *a, **k: None)

    assert len(plots) == 1
    assert plots[0].raw_grid == [["P", "."]]


def test_parse_shm_log_right_axis_site_peek_does_not_swallow_start_line(tmp_path):
    log_path = tmp_path / "peek_guard.txt"
    _write_log(
        log_path,
        [
            "<Item_Guard>",
            "Site",
            "Y Axis: Tcoef(AC Spec)",
            "     +++  1.500",
            "     +--  1.000",
            "     ---  0.500",
            "     011",
            "     ...",
            "     505",
            "     X Axis: Vcoef(DC Spec)",
        ],
    )
    plots, _ = parse_shm_log(
        str(log_path), RIGHT_CONFIG, logger=lambda *a, **k: None)
    assert len(plots) == 1
    assert plots[0].site == ""
    assert plots[0].shape == (3, 3)
    assert plots[0].x_values == pytest.approx([0.5, 1.0, 1.5])


def test_parse_shm_log_preserves_duplicates_and_device_id(tmp_path):
    log_path = tmp_path / "dup.txt"
    _write_log(
        log_path,
        [
            "Device#: 40",
            "<Item_Dup>",
            "Site: 0",
            "Tcoef(%)",
            "\t1.0\tP\tP",
            "\t0.5\tP\t.",
            "\t\t0.1\t0.5\t:Vcoef(%)",
            "<Item_Dup>",
            "Site: 0",
            "Tcoef(%)",
            "\t1.0\tP\t.",
            "\t0.5\t.\tP",
            "\t\t0.1\t0.5\t:Vcoef(%)",
        ],
    )

    plots, sites = parse_shm_log(str(log_path), LEFT_CONFIG, logger=lambda *a, **k: None)

    assert len(plots) == 2
    assert [plot.instance for plot in plots] == ["<Item_Dup>", "<Item_Dup>"]
    assert [plot.site for plot in plots] == ["0", "0"]
    assert all(plot.device_id == "40" for plot in plots)
    assert plots[0].raw_grid != plots[1].raw_grid
    assert sites == ["0"]


def test_parse_shm_log_error_symbol_isolation_and_nominal(tmp_path):
    left_log = tmp_path / "left.txt"
    _write_log(
        left_log,
        [
            "<Item_Left>",
            "Site: 0",
            "Tcoef(%)",
            "\t1.0\tP\tE\tP\tP",
            "\t0.5\tP\tA\t.\t*",
            "\t\t0.1\t0.5\t0.9\t1.3\t:Vcoef(%)",
        ],
    )
    left_plots, _ = parse_shm_log(
        str(left_log), LEFT_CONFIG, logger=lambda *a, **k: None)
    assert len(left_plots) == 1
    left = left_plots[0]
    assert left.raw_grid == [["P", "E", "P", "P"], ["P", "E", ".", "*"]]
    assert left.binary_grid == [[1, 0, 1, 1], [1, 0, 0, 1]]
    assert left.error_positions == [(0, 1), (1, 1)]
    assert left.error_count == 2
    assert left.nominal_pos == (1, 3)
    assert left.nominal_source == "marker"

    right_log = tmp_path / "right.txt"
    _write_log(
        right_log,
        [
            "<Item_Right>",
            "Site           Pattern(s)          X Pin(s)       Slow Axis Value",
            "0              demo *              N/A",
            "     ",
            "                  Y Axis: Tcoef(AC Spec)",
            "     +++  1.500",
            "     ++-  1.000",
            "     -++  500.000 m",
            "     011",
            "     ...",
            "     505",
            "     X Axis: Vcoef(DC Spec)",
        ],
    )
    right_plots, _ = parse_shm_log(
        str(right_log), RIGHT_CONFIG, logger=lambda *a, **k: None)
    assert len(right_plots) == 1
    right = right_plots[0]
    assert right.raw_grid == [["P", "P", "P"], ["P", "P", "."], [".", "P", "P"]]
    assert right.binary_grid == [[1, 1, 1], [1, 1, 0], [0, 1, 1]]
    assert right.x_values == pytest.approx([0.5, 1.0, 1.5])
    assert right.y_values == pytest.approx([1.5, 1.0, 0.5])
    assert right.nominal_pos == (1, 1)
    assert right.nominal_source == "axis_spec"

    center_log = tmp_path / "center.txt"
    _write_log(
        center_log,
        [
            "<Item_Center>",
            "Site: 0",
            "Tcoef(%)",
            "\t5.0\tP\tP",
            "\t4.0\tP\t.",
            "\t\t10.0\t20.0\t:Vcoef(%)",
        ],
    )
    center_plots, _ = parse_shm_log(
        str(center_log), LEFT_CONFIG, logger=lambda *a, **k: None)
    assert len(center_plots) == 1
    center = center_plots[0]
    assert center.nominal_pos == (1, 1)
    assert center.nominal_source == "center"


def test_parse_char_studio_sample_recovers_all_shmoos():
    with open(SAMPLE_DIR / "SHM_keywords_setting_char.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    plots, _ = parse_shm_log(
        str(SAMPLE_DIR / "sample_char_studio.txt"),
        config,
        logger=lambda *a, **k: None,
    )
    assert len(plots) == 4
    first = plots[0]
    assert first.x_values[0] == pytest.approx(0.8)
    assert first.y_values[6] == pytest.approx(0.9)
    assert first.nominal_pos == (5, 5)


def test_resolve_nominal_prioritises_unique_star_over_single_hash(tmp_path):
    log_path = tmp_path / "star_over_hash.txt"
    _write_log(log_path, [
        "<Item_StarHash>",
        "Site: 0",
        "Tcoef(%)",
        "\t3.0\t#\tP\tP",
        "\t2.0\tP\tP\tP",
        "\t1.0\tP\tP\t*",
        "\t\t0.1\t0.5\t0.9\t:Vcoef(%)",
    ])
    plots, _ = parse_shm_log(
        str(log_path), LEFT_CONFIG, logger=lambda *a, **k: None)
    assert len(plots) == 1
    assert plots[0].nominal_pos == (2, 2)
    assert plots[0].nominal_source == "marker"


def test_resolve_nominal_accepts_unique_hash_as_nominal_fail(tmp_path):
    log_path = tmp_path / "nominal_fail_hash.txt"
    _write_log(log_path, [
        "<Item_NominalFail>",
        "Site: 0",
        "Tcoef(%)",
        "\t1.0\tP\tP\tP",
        "\t0.5\tP\tP\t#",
        "\t\t0.1\t0.5\t0.9\t:Vcoef(%)",
    ])
    plots, _ = parse_shm_log(
        str(log_path), LEFT_CONFIG, logger=lambda *a, **k: None)
    assert len(plots) == 1
    assert plots[0].nominal_pos == (1, 2)
    assert plots[0].nominal_source == "marker"


def test_resolve_nominal_ignores_multiple_hash_batch_shading(tmp_path):
    log_path = tmp_path / "hash_shading.txt"
    _write_log(log_path, [
        "<Item_HashShading>",
        "Site: 0",
        "Tcoef(%)",
        "\t3.0\t#\tP\t#",
        "\t2.0\tP\tP\tP",
        "\t1.0\t#\tP\tP",
        "\t\t0.1\t0.5\t0.9\t:Vcoef(%)",
    ])
    plots, _ = parse_shm_log(
        str(log_path), LEFT_CONFIG, logger=lambda *a, **k: None)
    assert len(plots) == 1
    assert plots[0].nominal_pos == (1, 1)
    assert plots[0].nominal_source == "center"

    axis_cfg = dict(LEFT_CONFIG, nominal_x=0.9, nominal_y=2.0)
    axis_plots, _ = parse_shm_log(
        str(log_path), axis_cfg, logger=lambda *a, **k: None)
    assert len(axis_plots) == 1
    assert axis_plots[0].nominal_pos == (1, 2)
    assert axis_plots[0].nominal_source == "axis_spec"


def test_pass_regex_a_not_swallowed_by_default_error_pattern(tmp_path):
    log_path = tmp_path / "pass_A.txt"
    _write_log(log_path, [
        "<Item_PassA>",
        "Site: 0",
        "Tcoef(%)",
        "\t1.0\tA\t.",
        "\t\t0.1\t0.5\t:Vcoef(%)",
    ])
    cfg = dict(LEFT_CONFIG, keyword_pass="A")
    plots, _ = parse_shm_log(
        str(log_path), cfg, logger=lambda *a, **k: None)
    assert len(plots) == 1
    assert plots[0].raw_grid == [["P", "."]]
    assert plots[0].binary_grid == [[1, 0]]
    assert plots[0].error_positions == []

    explicit_cfg = dict(cfg, keyword_error="A")
    explicit_plots, _ = parse_shm_log(
        str(log_path), explicit_cfg, logger=lambda *a, **k: None)
    assert len(explicit_plots) == 1
    assert explicit_plots[0].raw_grid == [["E", "."]]
    assert explicit_plots[0].error_positions == [(0, 0)]


def test_left_unknown_body_symbols_do_not_truncate_grid(tmp_path):
    log_path = tmp_path / "left_unknown.txt"
    _write_log(log_path, [
        "<Item_UnknownLeft>",
        "Site: 0",
        "Tcoef(%)",
        "\t4.0\tP\tP\tP",
        "\t3.0\tP\t_\tP",
        "\t2.0\t_\t_\t_",
        "\t1.0\t.\t.\t.",
        "\t\t0.1\t0.5\t0.9\t:Vcoef(%)",
    ])
    logs = []
    plots, _ = parse_shm_log(str(log_path), LEFT_CONFIG, logger=logs.append)
    assert len(plots) == 1
    plot = plots[0]
    assert plot.raw_grid == [
        ["P", "P", "P"],
        ["P", "E", "P"],
        ["E", "E", "E"],
        [".", ".", "."],
    ]
    assert plot.error_positions == [(1, 1), (2, 0), (2, 1), (2, 2)]
    assert plot.error_count == 4
    assert any("unrecognised" in message and "_" in message for message in logs)


def test_right_unknown_body_symbols_do_not_truncate_grid(tmp_path):
    log_path = tmp_path / "right_unknown.txt"
    _write_log(log_path, [
        "<Item_UnknownRight>",
        "Site           Pattern(s)          X Pin(s)       Slow Axis Value",
        "0              demo *              N/A",
        "     ",
        "                  Y Axis: Tcoef(AC Spec)",
        "     +++  1.500",
        "     ++~  1.000",
        "     ---  0.500",
        "     011",
        "     ...",
        "     505",
        "     X Axis: Vcoef(DC Spec)",
    ])
    logs = []
    plots, _ = parse_shm_log(str(log_path), RIGHT_CONFIG, logger=logs.append)
    assert len(plots) == 1
    plot = plots[0]
    assert plot.raw_grid == [
        ["P", "P", "P"],
        ["P", "P", "E"],
        [".", ".", "."],
    ]
    assert plot.error_positions == [(1, 2)]
    assert plot.error_count == 1
    assert any("unrecognised" in message and "~" in message for message in logs)


def test_jagged_grid_rows_padded_with_error_cells(tmp_path):
    log_path = tmp_path / "jagged.txt"
    _write_log(log_path, [
        "<Item_Jagged>",
        "Site: 0",
        "Tcoef(%)",
        "\t3.0\tP\tP\tP",
        "\t2.0\tP\t.",
        "\t1.0\tP",
        "\t\t0.1\t0.5\t0.9\t:Vcoef(%)",
    ])
    logs = []
    plots, _ = parse_shm_log(str(log_path), LEFT_CONFIG, logger=logs.append)
    assert len(plots) == 1
    plot = plots[0]
    assert plot.raw_grid == [
        ["P", "P", "P"],
        ["P", ".", "E"],
        ["P", "E", "E"],
    ]
    assert plot.binary_grid == [
        [1, 1, 1],
        [1, 0, 0],
        [1, 0, 0],
    ]
    assert plot.error_positions == [(1, 2), (2, 1), (2, 2)]
    assert plot.error_count == 3
    assert any("jagged" in message for message in logs)
