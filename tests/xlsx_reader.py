# -*- coding: utf-8 -*-
"""Minimal stdlib-only XLSX reader for pytest assertions (no third-party deps)."""

import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pkg": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def _col_to_index(col_str: str) -> int:
    idx = 0
    for ch in col_str:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx


def _parse_ref(ref: str) -> Tuple[int, int]:
    m = re.match(r"^([A-Za-z]+)(\d+)$", ref)
    if not m:
        return (0, 0)
    return (int(m.group(2)), _col_to_index(m.group(1)))


def read_xlsx(path: str) -> Tuple[List[str], Dict[str, Dict[Tuple[int, int], object]]]:
    """Return (sheet_names, {sheet_name: {(row_1idx, col_1idx): value}})."""
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root.findall("main:si", _NS):
                text = "".join(t.text or "" for t in si.findall(".//main:t", _NS))
                shared_strings.append(text)

        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target: Dict[str, str] = {}
        for rel in rels_root.findall("pkg:Relationship", _NS):
            rid_to_target[rel.attrib["Id"]] = rel.attrib["Target"]

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheet_names: List[str] = []
        sheets: Dict[str, Dict[Tuple[int, int], object]] = {}
        for sheet_el in wb_root.findall(".//main:sheets/main:sheet", _NS):
            name = sheet_el.attrib["name"]
            rid = sheet_el.attrib[f"{{{_NS['rel']}}}id"]
            target = rid_to_target[rid].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            sheet_names.append(name)

            cells: Dict[Tuple[int, int], object] = {}
            ws_root = ET.fromstring(zf.read(target))
            for c_el in ws_root.findall(".//main:sheetData/main:row/main:c", _NS):
                r_idx, c_idx = _parse_ref(c_el.attrib.get("r", ""))
                c_type = c_el.attrib.get("t", "")
                val: Optional[object] = None
                if c_type == "s":
                    v_el = c_el.find("main:v", _NS)
                    if v_el is not None and v_el.text is not None:
                        val = shared_strings[int(v_el.text)]
                elif c_type == "inlineStr":
                    val = "".join(t.text or "" for t in c_el.findall(".//main:t", _NS))
                elif c_type == "b":
                    v_el = c_el.find("main:v", _NS)
                    val = bool(int(v_el.text)) if v_el is not None and v_el.text else False
                else:
                    v_el = c_el.find("main:v", _NS)
                    if v_el is not None and v_el.text is not None:
                        if c_type == "str":
                            val = v_el.text
                        else:
                            raw = v_el.text
                            try:
                                num = float(raw)
                                val = int(num) if num.is_integer() and "." not in raw and "e" not in raw.lower() else num
                            except ValueError:
                                val = raw
                if val is not None:
                    cells[(r_idx, c_idx)] = val
            sheets[name] = cells

    return sheet_names, sheets
