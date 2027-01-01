# -*- coding: utf-8 -*-
import json
import os
import shutil
from pathlib import Path

import pytest

from shm_detect_tool import backend

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "sample"

LEFT_CONFIG = {
    "keyword_site": "Site: ",
    "keyword_item": "_SHM:",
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


def _write_log(path, lines, newline):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(newline.join(lines) + newline)


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["LF", "CRLF"])
def test_read_shm_log_left_axis_lf_and_crlf(tmp_path, newline):
    log_path = tmp_path / "left_axis.txt"
    _write_log(
        log_path,
        [
            "Example_SHM:",
            "Site: 0",
            "Pat_Name: demo.pat",
            "Tcoef(%)",
            "\t1.0\tP\t*\t.\t#",
            "\t0.5\tP\t.\tP\t*",
            "\t\t0.1\t0.2\t0.3\t0.4\t:Vcoef(%)",
        ],
        newline,
    )

    csv_path, sites = backend.read_shm_log(
        str(log_path), LEFT_CONFIG, logger=lambda *a, **k: None)

    assert os.path.exists(csv_path)
    assert sites == ["0"]

    bodies, titles, _ = backend.read_shmoo_csv(csv_path)
    assert len(bodies) == 1
    assert len(bodies[0]) == 2
    assert all(len(row) == 4 for row in bodies[0])
    assert bodies[0][0] == ["P", "*", ".", "."]
    assert bodies[0][1] == ["P", ".", "P", "P"]


def test_read_shm_log_right_axis_vertical_x_transpose(tmp_path):
    log_path = tmp_path / "right_axis.txt"
    _write_log(
        log_path,
        [
            "<FUNC_demo_1>",
            "Site           Pattern(s)          X Pin(s)       Slow Axis Value",
            "0              demo_pattern *      N/A",
            "     ",
            "                  Y Axis: Tcoef(AC Spec)",
            "     +++++++++++  1.500",
            "     ++++++++++-  1.400",
            "     0000",
            "     ....",
            "     1234",
            "     X Axis: Vcoef(DC Spec)",
        ],
        "\r\n",
    )

    csv_path, _ = backend.read_shm_log(
        str(log_path), RIGHT_CONFIG, logger=lambda *a, **k: None)

    bodies, titles, z = backend.read_shmoo_csv(csv_path)
    assert len(bodies) == 1
    assert len(bodies[0]) == 2
    assert all(len(row) == 11 for row in bodies[0])
    assert bodies[0][0] == ["P"] * 11
    assert bodies[0][1] == ["P"] * 10 + ["."]
    # Vertical X-axis digits must be transposed into horizontal values.
    assert ["Tcoef(AC Spec)", "0.1", "0.2", "0.3", "0.4"] in z[titles[0]]


def test_sample_logs_integration(tmp_path):
    cases = [
        ("sample_s2s.txt", "SHM_keywords_setting_s2s.json", 6),
        ("sample_char_studio.txt", "SHM_keywords_setting_char.json", 4),
    ]
    for log_name, config_name, expected_count in cases:
        dst_log = tmp_path / log_name
        shutil.copyfile(SAMPLE_DIR / log_name, dst_log)
        with open(SAMPLE_DIR / config_name, "r", encoding="utf-8") as f:
            config = json.load(f)

        csv_path, _ = backend.read_shm_log(
            str(dst_log), config, logger=lambda *a, **k: None)
        bodies, titles, _ = backend.read_shmoo_csv(csv_path)

        assert len(bodies) == expected_count
        assert all(len(body) > 0 for body in bodies)
