# -*- coding: utf-8 -*-
"""Engineering-unit parser and pure in-memory shmoo log parser."""

import re
from typing import Dict, List, Optional, Tuple

from shm_detect_tool.models import ShmooPlot

_SI_SCALE = {
    "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6,
    "m": 1e-3, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9,
}

_ENGINEERING_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*([pnuµmkKMG])?(?:[Hh][Zz]|[VvAaSsWw%]|[Oo][Hh][Mm])?\s*$"
)

_DEVICE_RE = re.compile(
    r"(?:Device#|DEVICE_NUMBER)\s*[:#]?\s*(\S+)", re.IGNORECASE
)


def parse_engineering_value(text: str) -> Optional[float]:
    """Parse an engineering-notation value into a plain float.

    Examples: "001.040" -> 1.04, "900.000 m" -> 0.9,
    "800.000m" -> 0.8, "25.5 ns" -> 25.5e-9, "100 MHz" -> 1e8.
    Returns None when the text is not a recognised numeric value.
    """
    if not isinstance(text, str):
        return None
    match = _ENGINEERING_RE.match(text)
    if match is None:
        return None
    value = float(match.group(1))
    prefix = match.group(2)
    if prefix is not None:
        value *= _SI_SCALE[prefix]
    # Keep ~12 significant digits to remove IEEE-754 representation noise
    # without truncating small ns/ps-scale values to zero.
    return float(f"{value:.12g}")


def _classify_cell(ch: str, pass_re: re.Pattern, fail_re: re.Pattern,
                   error_re: Optional[re.Pattern],
                   explicit_error: bool = False) -> Optional[Tuple[str, int, bool]]:
    """Classify one shmoo grid symbol.

    Returns (display_symbol, binary_val, is_error), or None when the symbol
    is not recognised. An explicitly configured keyword_error takes priority
    over everything; the default [EA] alarm regex is checked after pass/fail
    so a user-configured pass symbol such as "A" is not swallowed by it.
    """
    if (explicit_error and error_re is not None
            and error_re.fullmatch(ch) is not None):
        return ("E", 0, True)
    if pass_re.fullmatch(ch) is not None:
        return ("*" if ch == "*" else "P", 1, False)
    if ((not explicit_error) and error_re is not None
            and error_re.fullmatch(ch) is not None):
        return ("E", 0, True)
    if fail_re.fullmatch(ch) is not None:
        return ("#" if ch == "#" else ".", 0, False)
    if ch == "*":
        return ("*", 1, False)
    if ch == "#":
        return ("#", 0, False)
    return None


def _try_left_body_row(tokens: List[str], pass_re: re.Pattern,
                       fail_re: re.Pattern, error_re: Optional[re.Pattern],
                       explicit_error: bool = False
                       ) -> Optional[Tuple[str, List[str]]]:
    if len(tokens) < 2:
        return None
    if parse_engineering_value(tokens[0]) is None:
        return None
    cells = None
    if all(len(t) == 1 and _classify_cell(
            t, pass_re, fail_re, error_re, explicit_error) is not None
           for t in tokens[1:]):
        cells = tokens[1:]
    elif (len(tokens) == 2 and len(tokens[1]) >= 2 and
          all(_classify_cell(c, pass_re, fail_re, error_re, explicit_error)
              is not None
              for c in tokens[1])):
        cells = list(tokens[1])
    if cells is None:
        return None
    return tokens[0], cells


def _try_right_body_row(tokens: List[str], pass_re: re.Pattern,
                        fail_re: re.Pattern, error_re: Optional[re.Pattern],
                        explicit_error: bool = False
                        ) -> Optional[Tuple[str, List[str]]]:
    if len(tokens) < 2 or len(tokens[0]) < 2:
        return None
    if not all(_classify_cell(c, pass_re, fail_re, error_re, explicit_error)
               is not None
               for c in tokens[0]):
        return None
    y_text = " ".join(tokens[1:])
    if parse_engineering_value(y_text) is None:
        return None
    return y_text, list(tokens[0])


def _try_left_tolerant_body_row(
    tokens: List[str],
    pass_re: re.Pattern,
    fail_re: re.Pattern,
    error_re: Optional[re.Pattern],
    explicit_error: bool,
    body_started: bool,
    line_clean: str,
    keyword_item: str = "",
    keyword_site: str = "",
    keyword_start: str = "",
    keyword_end: str = "",
) -> Optional[Tuple[str, List[str]]]:
    """Recognise a left-axis body row containing unknown symbols (e.g. '_')."""
    if len(tokens) < 2 or parse_engineering_value(tokens[0]) is None:
        return None
    if keyword_end and keyword_end in line_clean:
        return None
    if keyword_item and keyword_item in line_clean:
        return None
    if keyword_site and keyword_site in line_clean:
        return None
    if keyword_start and keyword_start in line_clean:
        return None
    if any(tok.startswith(":") for tok in tokens):
        return None

    def _recognised(ch: str) -> bool:
        return _classify_cell(
            ch, pass_re, fail_re, error_re, explicit_error) is not None

    if all(len(t) == 1 for t in tokens[1:]):
        cells = tokens[1:]
        if any(_recognised(t) for t in cells) or (
                body_started and not all(t.isdigit() for t in cells)):
            return tokens[0], cells
        return None
    if (len(tokens) == 2 and len(tokens[1]) >= 2
            and parse_engineering_value(tokens[1]) is None):
        cells = list(tokens[1])
        if any(_recognised(c) for c in cells) or body_started:
            return tokens[0], cells
        return None
    return None


def _try_right_tolerant_body_row(
    tokens: List[str],
    pass_re: re.Pattern,
    fail_re: re.Pattern,
    error_re: Optional[re.Pattern],
    explicit_error: bool,
    body_started: bool,
    line_clean: str,
    keyword_item: str = "",
    keyword_site: str = "",
    keyword_start: str = "",
    keyword_end: str = "",
) -> Optional[Tuple[str, List[str]]]:
    """Recognise a right-axis body row containing unknown symbols."""
    if len(tokens) < 2 or len(tokens[0]) < 2:
        return None
    y_text = " ".join(tokens[1:])
    if parse_engineering_value(y_text) is None:
        return None
    if parse_engineering_value(tokens[0]) is not None:
        return None
    if keyword_end and keyword_end in line_clean:
        return None
    if "Axis" in line_clean:
        return None
    if keyword_item and keyword_item in line_clean:
        return None
    if keyword_site and keyword_site in line_clean:
        return None
    if keyword_start and keyword_start in line_clean:
        return None
    cells = list(tokens[0])
    recognised = any(
        _classify_cell(c, pass_re, fail_re, error_re, explicit_error)
        is not None
        for c in cells
    )
    if not recognised and not body_started:
        return None
    return y_text, cells


def _extract_y_label(line_clean: str, keyword_start: str) -> str:
    if "Y Axis:" in line_clean:
        return line_clean.split("Y Axis:", 1)[1].strip()
    stripped = line_clean.strip()
    if stripped.startswith(":"):
        return stripped[1:].strip()
    return stripped or keyword_start


def _extract_x_label(line_clean: str, keyword_end: str) -> str:
    if "X Axis:" in line_clean:
        return line_clean.split("X Axis:", 1)[1].strip()
    for token in line_clean.split():
        if token.startswith(":"):
            return token[1:].strip()
    return keyword_end.replace("X Axis:", "").strip()


def _decode_cells(
    cells: List[str],
    pass_re: re.Pattern,
    fail_re: re.Pattern,
    error_re: Optional[re.Pattern],
    explicit_error: bool = False,
    allow_unknown_as_error: bool = True,
    logger=None,
    instance: str = "",
    unknown_symbols: Optional[set] = None,
) -> Tuple[List[str], List[int], List[int]]:
    display: List[str] = []
    binary: List[int] = []
    error_cols: List[int] = []
    local_unknown = set()
    for col_idx, ch in enumerate(cells):
        classified = _classify_cell(
            ch, pass_re, fail_re, error_re, explicit_error)
        if classified is None:
            if not allow_unknown_as_error:
                raise ValueError("Unrecognised cell symbol: %r" % (ch,))
            local_unknown.add(ch)
            classified = ("E", 0, True)
        symbol, bit, is_error = classified
        display.append(symbol)
        binary.append(bit)
        if is_error:
            error_cols.append(col_idx)
    if local_unknown:
        if unknown_symbols is not None:
            unknown_symbols.update(local_unknown)
        elif logger is not None:
            logger(
                f"Warning: unrecognised shmoo symbol(s) {local_unknown} "
                f"in {instance} treated as Error"
            )
    return display, binary, error_cols


def _transpose_vertical_axis(raw_axis_rows: List[str]) -> List[str]:
    rows = [r for r in raw_axis_rows if r.strip()]
    if not rows:
        return []
    min_indent = min(len(r) - len(r.lstrip(" ")) for r in rows)
    trimmed = [r[min_indent:] for r in rows]
    num_cols = max(len(r) for r in trimmed)
    x_raw: List[str] = []
    for col_idx in range(num_cols):
        value = ""
        for row in trimmed:
            if col_idx < len(row) and row[col_idx] != " ":
                value += row[col_idx]
        x_raw.append(value)
    return x_raw


def _resolve_nominal_pos(raw_grid: List[List[str]],
                         x_values: List[Optional[float]],
                         y_values: List[Optional[float]],
                         config: dict) -> Tuple[Tuple[int, int], str]:
    height = len(raw_grid)
    width = max((len(row) for row in raw_grid), default=0)
    if height == 0 or width == 0:
        return ((0, 0), "center")

    stars: List[Tuple[int, int]] = []
    hashes: List[Tuple[int, int]] = []
    for r, row in enumerate(raw_grid):
        for c, sym in enumerate(row):
            if sym == "*":
                stars.append((r, c))
            elif sym == "#":
                hashes.append((r, c))
    if len(stars) == 1:
        return (stars[0], "marker")
    if len(stars) == 0 and len(hashes) == 1:
        return (hashes[0], "marker")
    # Multiple '*' or '#' symbols are ordinary batch shading, not a marker.

    target_x: float = 1.0
    target_y: float = 1.0
    has_cfg = ("nominal_x" in config) or ("nominal_y" in config)
    if "nominal_x" in config:
        try:
            target_x = float(config["nominal_x"])
        except (TypeError, ValueError):
            target_x = 1.0
    if "nominal_y" in config:
        try:
            target_y = float(config["nominal_y"])
        except (TypeError, ValueError):
            target_y = 1.0

    x_valid = [v for v in x_values if v is not None]
    y_valid = [v for v in y_values if v is not None]
    spans_one = (
        bool(x_valid) and bool(y_valid)
        and min(x_valid) <= 1.0 <= max(x_valid)
        and min(y_valid) <= 1.0 <= max(y_valid)
    )

    if has_cfg or spans_one:
        col = width // 2
        best: Optional[float] = None
        for i in range(min(len(x_values), width)):
            value = x_values[i]
            if value is None:
                continue
            distance = abs(value - target_x)
            if best is None or distance < best:
                best = distance
                col = i
        row = height // 2
        best = None
        for i in range(min(len(y_values), height)):
            value = y_values[i]
            if value is None:
                continue
            distance = abs(value - target_y)
            if best is None or distance < best:
                best = distance
                row = i
        return ((row, col), "axis_spec")

    return ((height // 2, width // 2), "center")


def _filter_left_x_tokens(tokens: List[str], keyword_end: str) -> List[str]:
    filtered = list(tokens)
    while filtered:
        token = filtered[-1]
        if token.startswith(":"):
            filtered.pop()
            continue
        if keyword_end and keyword_end in token and parse_engineering_value(token) is None:
            filtered.pop()
            continue
        if parse_engineering_value(token) is None:
            filtered.pop()
            continue
        break
    return filtered


def parse_shm_log(filename: str, config: dict,
                  logger=print) -> Tuple[List[ShmooPlot], List[str]]:
    """Parse a shmoo log file into ShmooPlot objects (no temporary CSV).

    Returns:
        Tuple of (plots, sites_list), where sites_list is the numerically
        sorted list of unique site numbers found in parsed shmoo blocks.
    """
    keyword_site = config["keyword_site"]
    keyword_item = config["keyword_item"]
    keyword_start = config["keyword_start"]
    keyword_end = config["keyword_end"]
    keyword_pass = config["keyword_pass"]
    keyword_fail = config["keyword_fail"]
    y_axis_pos = str(config.get("keyword_y_axis_pos", "left")).lower()
    explicit_error = (
        ("keyword_error" in config) and bool(config.get("keyword_error")))
    error_pattern = config.get("keyword_error", r"[EA]")

    pass_re = re.compile(keyword_pass)
    fail_re = re.compile(keyword_fail)
    error_re = re.compile(error_pattern) if error_pattern else None

    plots: List[ShmooPlot] = []
    site_numbers = set()
    current_device_id: Optional[str] = None
    cur_instance = ""
    cur_site = ""
    new_shm_flag = False
    new_site_flag = False

    with open(filename, "r", encoding="utf-8", errors="replace") as buffer:
        lines = buffer.readlines()

    idx = 0
    total_lines = len(lines)

    while idx < total_lines:
        line = lines[idx]
        idx += 1
        line_clean = line.rstrip("\r\n")

        device_match = _DEVICE_RE.search(line_clean)
        if device_match is not None:
            current_device_id = device_match.group(1)

        if keyword_item and keyword_item in line_clean:
            cur_instance = line_clean.strip()
            if cur_instance.endswith(":"):
                cur_instance = cur_instance[:-1].strip()
            new_shm_flag = True
            new_site_flag = False

        if keyword_site and keyword_site in line_clean and new_shm_flag:
            kw_pos = line_clean.find(keyword_site)
            after = line_clean[kw_pos + len(keyword_site):]
            site_match = re.search(r"\d+", after)
            if site_match is None:
                site_match = re.search(r"\d+", line_clean)
            if site_match is not None:
                cur_site = site_match.group()
            else:
                cur_site = ""
                if y_axis_pos == "right" and idx < total_lines:
                    next_line = lines[idx].rstrip("\r\n")
                    next_match = re.search(r"\d+", next_line)
                    next_is_header = (
                        (keyword_item and keyword_item in next_line)
                        or (keyword_start and keyword_start in next_line)
                    )
                    if next_match is not None and not next_is_header:
                        cur_site = next_match.group()
                        idx += 1
                if cur_site == "":
                    logger("Warning: no site index found!")
            new_site_flag = True
            continue

        if (keyword_start and keyword_start in line_clean
                and new_shm_flag and new_site_flag):
            y_label = _extract_y_label(line_clean, keyword_start)
            raw_grid: List[List[str]] = []
            binary_grid: List[List[int]] = []
            y_raw: List[str] = []
            error_positions: List[Tuple[int, int]] = []
            unknown_symbols: set = set()
            x_raw: List[str] = []
            body_started = False
            end_line = ""

            if y_axis_pos == "right":
                while idx < total_lines:
                    next_clean = lines[idx].rstrip("\r\n")
                    tokens = next_clean.split()
                    parsed = _try_right_body_row(
                        tokens, pass_re, fail_re, error_re, explicit_error)
                    if parsed is None:
                        parsed = _try_right_tolerant_body_row(
                            tokens, pass_re, fail_re, error_re,
                            explicit_error, body_started, next_clean,
                            keyword_item=keyword_item,
                            keyword_site=keyword_site,
                            keyword_start=keyword_start,
                            keyword_end=keyword_end,
                        )
                    if parsed is not None:
                        body_started = True
                        idx += 1
                        y_text, cells = parsed
                        display, binary, error_cols = _decode_cells(
                            cells, pass_re, fail_re, error_re,
                            explicit_error=explicit_error,
                            allow_unknown_as_error=True,
                            unknown_symbols=unknown_symbols)
                        row_idx = len(raw_grid)
                        raw_grid.append(display)
                        binary_grid.append(binary)
                        y_raw.append(y_text)
                        for col_idx in error_cols:
                            error_positions.append((row_idx, col_idx))
                        continue
                    if not body_started and not next_clean.strip():
                        idx += 1
                        continue
                    break

                if body_started:
                    axis_rows: List[str] = []
                    while idx < total_lines:
                        next_clean = lines[idx].rstrip("\r\n")
                        if not next_clean.strip():
                            idx += 1
                            if axis_rows:
                                break
                            continue
                        if (keyword_item and keyword_item in next_clean) or (
                                keyword_start and keyword_start in next_clean) or (
                                keyword_site and keyword_site in next_clean):
                            break
                        if "Axis" in next_clean or (
                                keyword_end and keyword_end in next_clean):
                            end_line = next_clean
                            idx += 1
                            break
                        axis_rows.append(next_clean)
                        idx += 1
                    x_raw = _transpose_vertical_axis(axis_rows)
            else:
                while idx < total_lines:
                    next_clean = lines[idx].rstrip("\r\n")
                    tokens = next_clean.split()
                    parsed = _try_left_body_row(
                        tokens, pass_re, fail_re, error_re, explicit_error)
                    if parsed is None:
                        parsed = _try_left_tolerant_body_row(
                            tokens, pass_re, fail_re, error_re,
                            explicit_error, body_started, next_clean,
                            keyword_item=keyword_item,
                            keyword_site=keyword_site,
                            keyword_start=keyword_start,
                            keyword_end=keyword_end,
                        )
                    if parsed is not None:
                        body_started = True
                        idx += 1
                        y_text, cells = parsed
                        display, binary, error_cols = _decode_cells(
                            cells, pass_re, fail_re, error_re,
                            explicit_error=explicit_error,
                            allow_unknown_as_error=True,
                            unknown_symbols=unknown_symbols)
                        row_idx = len(raw_grid)
                        raw_grid.append(display)
                        binary_grid.append(binary)
                        y_raw.append(y_text)
                        for col_idx in error_cols:
                            error_positions.append((row_idx, col_idx))
                        continue
                    if not body_started:
                        if not next_clean.strip():
                            idx += 1
                            continue
                        break
                    if not next_clean.strip():
                        idx += 1
                        break
                    if (keyword_item and keyword_item in next_clean) or (
                            keyword_start and keyword_start in next_clean) or (
                            keyword_site and keyword_site in next_clean):
                        break
                    end_line = next_clean
                    x_raw = _filter_left_x_tokens(tokens, keyword_end)
                    idx += 1
                    break

            if body_started:
                if unknown_symbols:
                    logger(
                        f"Warning: unrecognised shmoo symbol(s) "
                        f"{unknown_symbols} in {cur_instance} treated as Error")
                row_widths = [len(row) for row in raw_grid]
                if row_widths:
                    max_w = max(row_widths)
                    min_w = min(row_widths)
                    if min_w < max_w:
                        logger(
                            f"Warning: jagged shmoo grid in {cur_instance} "
                            f"site {cur_site} (widths {min_w}..{max_w}); "
                            f"padding missing cells as Error")
                        for r_idx, row in enumerate(raw_grid):
                            if len(row) < max_w:
                                for col_idx in range(len(row), max_w):
                                    raw_grid[r_idx].append("E")
                                    binary_grid[r_idx].append(0)
                                    error_positions.append((r_idx, col_idx))
                x_values = [parse_engineering_value(v) for v in x_raw]
                y_values = [parse_engineering_value(v) for v in y_raw]
                nominal_pos, nominal_source = _resolve_nominal_pos(
                    raw_grid, x_values, y_values, config)
                x_label = _extract_x_label(end_line, keyword_end)
                plot = ShmooPlot(
                    instance=cur_instance,
                    site=cur_site,
                    device_id=current_device_id,
                    x_label=x_label,
                    y_label=y_label,
                    x_raw=x_raw,
                    y_raw=y_raw,
                    x_values=x_values,
                    y_values=y_values,
                    raw_grid=raw_grid,
                    binary_grid=binary_grid,
                    nominal_pos=nominal_pos,
                    nominal_source=nominal_source,
                    error_positions=error_positions,
                )
                plots.append(plot)
                if cur_site:
                    try:
                        site_numbers.add(int(cur_site))
                    except ValueError:
                        pass

            # Keep the current item context: some logs repeat a shmoo block
            # (same item/site) after its legend footer without a new item line.
            new_site_flag = False
            continue

    sites_list = [str(x) for x in sorted(site_numbers)]
    return plots, sites_list


def _csv_symbol(symbol: str) -> str:
    """Map raw grid symbols to the legacy CSV symbol subset."""
    if symbol in ("P", "*"):
        return symbol
    return "."


def export_plots_to_csv(plots: List[ShmooPlot], csv_path: str) -> str:
    """Write parsed plots to a legacy-compatible intermediate CSV file.

    The output remains readable by backend.read_shmoo_csv() and contains
    one header line per plot followed by its body and axis rows.
    """
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        for plot in plots:
            f.write(f"{plot.instance}:{plot.site}" + "," * 100 + "\n")
            for row_idx, raw_row in enumerate(plot.raw_grid):
                y_text = plot.y_raw[row_idx] if row_idx < len(plot.y_raw) else ""
                cells = [_csv_symbol(sym) for sym in raw_row]
                # Preserve the legacy CSV behaviour where the trailing symbol
                # was normalised through the pass regex (e.g. '*' -> 'P').
                if cells and cells[-1] == "*":
                    cells[-1] = "P"
                f.write(",".join([y_text] + cells) + "\n")
            axis_row = [plot.y_label] + list(plot.x_raw)
            f.write(",".join(axis_row) + "\n")
    return csv_path
