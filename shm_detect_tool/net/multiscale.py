# -*- coding: utf-8 -*-
"""Label-preserving multi-scale resampling and canonical ATE anchors.

The helpers here operate on normalized binary grids (1=Pass, 0=Fail) and are
pure NumPy so they can be shared with the Phase 3b NumPy-only inference path.
"""

from collections import defaultdict, deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

MULTISCALE_SIZES: List[Tuple[int, int]] = [
    (5, 5), (7, 7), (9, 9), (15, 15), (21, 21),
    (11, 15), (15, 11), (11, 21),
]

BucketEntry = Tuple[np.ndarray, Tuple[int, int], np.ndarray]
Buckets = Dict[Tuple[int, int], List[BucketEntry]]


def _normalize_sizes(sizes: Optional[Iterable[Tuple[int, int]]]) -> List[Tuple[int, int]]:
    if sizes is None:
        return list(MULTISCALE_SIZES)
    out: List[Tuple[int, int]] = []
    for size in sizes:
        pair = (int(size[0]), int(size[1]))
        if pair not in out:
            out.append(pair)
    return out


def _as_binary_array(grid: Sequence[Sequence[int]]) -> np.ndarray:
    arr = np.asarray(grid)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D grid, got shape {arr.shape}")
    return (arr > 0).astype(np.uint8)


def _source_indices(length: int, target_length: int) -> np.ndarray:
    if target_length < 1:
        raise ValueError(f"Target length must be positive, got {target_length}")
    return np.round(np.linspace(0, length - 1, target_length)).astype(int)


def _zero_components(grid: np.ndarray) -> List[List[Tuple[int, int]]]:
    """Return 4-connected zero components in deterministic row-major order."""
    height, width = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    components: List[List[Tuple[int, int]]] = []
    for start_r in range(height):
        for start_c in range(width):
            if grid[start_r, start_c] != 0 or visited[start_r, start_c]:
                continue
            visited[start_r, start_c] = True
            queue = deque([(start_r, start_c)])
            comp: List[Tuple[int, int]] = []
            while queue:
                r, c = queue.popleft()
                comp.append((r, c))
                for nr, nc in ((r - 1, c), (r + 1, c),
                               (r, c - 1), (r, c + 1)):
                    if (0 <= nr < height and 0 <= nc < width
                            and grid[nr, nc] == 0 and not visited[nr, nc]):
                        visited[nr, nc] = True
                        queue.append((nr, nc))
            components.append(comp)
    return components


def _isolated_zero_cells(grid: np.ndarray) -> List[Tuple[int, int]]:
    """Zero cells in components that do not touch the left or bottom borders."""
    height = grid.shape[0]
    cells: List[Tuple[int, int]] = []
    for comp in _zero_components(grid):
        if any(c == 0 or r == height - 1 for r, c in comp):
            continue
        cells.extend(comp)
    return cells


def _single_cell_interior_holes(grid: np.ndarray) -> List[Tuple[int, int]]:
    height, width = grid.shape
    holes: List[Tuple[int, int]] = []
    for comp in _zero_components(grid):
        if len(comp) != 1:
            continue
        r, c = comp[0]
        if 0 < r < height - 1 and 0 < c < width - 1:
            holes.append((r, c))
    return holes


def _project_index(index: int, source_len: int, target_len: int) -> int:
    if target_len <= 1 or source_len <= 1:
        return 0
    return int(round(index * (target_len - 1) / max(1, source_len - 1)))


def resize_grid_nearest(
    binary_grid: Sequence[Sequence[int]],
    nominal_pos: Tuple[int, int],
    target_h: int,
    target_w: int,
    preserve_holes: bool = False,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Nearest-neighbour resize plus nominal mapping and optional hole fidelity."""
    arr = _as_binary_array(binary_grid)
    height, width = arr.shape
    target_h = int(target_h)
    target_w = int(target_w)
    if target_h < 1 or target_w < 1:
        raise ValueError("Target dimensions must be positive")

    nom_r = max(0, min(height - 1, int(nominal_pos[0])))
    nom_c = max(0, min(width - 1, int(nominal_pos[1])))

    rows = _source_indices(height, target_h)
    cols = _source_indices(width, target_w)
    resized = arr[np.ix_(rows, cols)].copy()

    nr_new = int(np.argmin(np.abs(rows - nom_r)))
    nc_new = int(np.argmin(np.abs(cols - nom_c)))

    if preserve_holes:
        for hr, hc in _isolated_zero_cells(arr):
            pr = _project_index(hr, height, target_h)
            pc = _project_index(hc, width, target_w)
            if (pr, pc) == (nr_new, nc_new):
                continue
            resized[pr, pc] = 0

    return resized, (nr_new, nc_new)


def _pass_margins(grid: np.ndarray, nominal_pos: Tuple[int, int]) -> Tuple[int, int]:
    """Return (left, down) contiguous Pass margins from the nominal cell."""
    height, width = grid.shape
    r, c = nominal_pos
    if grid[r, c] != 1:
        return 0, 0

    left = 0
    cc = c - 1
    while cc >= 0 and grid[r, cc] == 1:
        left += 1
        cc -= 1

    down = 0
    rr = r + 1
    while rr < height and grid[rr, c] == 1:
        down += 1
        rr += 1
    return left, down


def _passes_scaling_filters(
    orig_grid: np.ndarray,
    orig_nom: Tuple[int, int],
    new_grid: np.ndarray,
    new_nom: Tuple[int, int],
    y: np.ndarray,
) -> bool:
    # 1. Nominal pass/fail state must never flip.
    if int(new_grid[new_nom]) != int(orig_grid[orig_nom]):
        return False
    # 2. A Fail sample must not become an All-Pass image.
    if y[0] == 1 and bool(new_grid.all()):
        return False
    # 3. Pure Pass samples must not degrade into the Pass-Marginal margin band.
    if y[1] == 1 and y[4] == 0:
        orig_left, orig_down = _pass_margins(orig_grid, orig_nom)
        new_left, new_down = _pass_margins(new_grid, new_nom)
        if (orig_left >= 2 and new_left <= 1) or (orig_down >= 2 and new_down <= 1):
            return False
        if (orig_left >= 1 and new_left == 0) or (orig_down >= 1 and new_down == 0):
            return False
    return True


def _single_pixel_hole_variant(
    orig_grid: np.ndarray,
    target_h: int,
    target_w: int,
    resized: np.ndarray,
    new_nom: Tuple[int, int],
    single_holes: List[Tuple[int, int]],
) -> np.ndarray:
    """Restore nearest-upscaled 1x1 holes to their centre single pixel."""
    height, width = orig_grid.shape
    rows = _source_indices(height, target_h)
    cols = _source_indices(width, target_w)
    out = resized.copy()
    for hr, hc in single_holes:
        mapped_rows = np.where(rows == hr)[0]
        mapped_cols = np.where(cols == hc)[0]
        if mapped_rows.size == 0 or mapped_cols.size == 0:
            continue
        center_r = int(mapped_rows[len(mapped_rows) // 2])
        center_c = int(mapped_cols[len(mapped_cols) // 2])
        if (center_r, center_c) == new_nom:
            continue
        r0, r1 = int(mapped_rows[0]), int(mapped_rows[-1]) + 1
        c0, c1 = int(mapped_cols[0]), int(mapped_cols[-1]) + 1
        out[r0:r1, c0:c1] = 1
        out[center_r, center_c] = 0
    return out


def _filter_collisions(entries: List[BucketEntry]) -> List[BucketEntry]:
    labels_by_key = defaultdict(set)
    for grid, nom, y in entries:
        labels_by_key[(grid.tobytes(), nom)].add(tuple(int(v) for v in y))
    return [
        (grid, nom, y)
        for grid, nom, y in entries
        if len(labels_by_key[(grid.tobytes(), nom)]) == 1
    ]


def _build_buckets(
    grids: Sequence[Sequence[Sequence[int]]],
    noms: Sequence[Tuple[int, int]],
    Y: np.ndarray,
    sizes: Optional[Iterable[Tuple[int, int]]],
    rng: Optional[np.random.Generator],
    include_hole_variants: bool,
) -> Buckets:
    if not (len(grids) == len(noms) == len(Y)):
        raise ValueError("grids, noms, and Y must have the same length")
    size_list = _normalize_sizes(sizes)
    raw: Buckets = {size: [] for size in size_list}
    y_matrix = np.asarray(Y, dtype=np.float32)
    if y_matrix.ndim != 2 or y_matrix.shape[1] != 6:
        raise ValueError(f"Expected Y shape (N, 6), got {y_matrix.shape}")

    for grid_in, nom_in, y in zip(grids, noms, y_matrix):
        arr = _as_binary_array(grid_in)
        nom = (int(nom_in[0]), int(nom_in[1]))
        if not (0 <= nom[0] < arr.shape[0] and 0 <= nom[1] < arr.shape[1]):
            raise ValueError(f"Nominal position {nom} out of bounds for {arr.shape}")
        y_copy = np.asarray(y, dtype=np.float32).copy()
        has_hole_label = int(y_copy[5]) == 1
        single_holes = _single_cell_interior_holes(arr) if has_hole_label else []

        for target_h, target_w in size_list:
            resized, new_nom = resize_grid_nearest(
                arr, nom, target_h, target_w, preserve_holes=has_hole_label)
            if not _passes_scaling_filters(arr, nom, resized, new_nom, y_copy):
                continue
            raw[(target_h, target_w)].append((resized, new_nom, y_copy))

            if include_hole_variants and target_h >= 15 and single_holes:
                variant = _single_pixel_hole_variant(
                    arr, target_h, target_w, resized, new_nom, single_holes)
                if (not np.array_equal(variant, resized)
                        and _passes_scaling_filters(
                            arr, nom, variant, new_nom, y_copy)):
                    raw[(target_h, target_w)].append(
                        (variant, new_nom, y_copy))

    buckets: Buckets = {}
    for size in size_list:
        entries = _filter_collisions(raw[size])
        if rng is not None and entries:
            order = rng.permutation(len(entries))
            entries = [entries[i] for i in order]
        buckets[size] = entries
    return buckets


def build_multiscale_fold_buckets(
    grids: Sequence[Sequence[Sequence[int]]],
    noms: Sequence[Tuple[int, int]],
    Y: np.ndarray,
    sizes: Optional[Iterable[Tuple[int, int]]] = None,
    rng: Optional[np.random.Generator] = None,
) -> Buckets:
    """Rescale one training fold into label-consistent size buckets."""
    return _build_buckets(
        grids, noms, Y, sizes, rng, include_hole_variants=True)


def build_rescaled_eval_buckets(
    grids: Sequence[Sequence[Sequence[int]]],
    noms: Sequence[Tuple[int, int]],
    Y: np.ndarray,
    sizes: Optional[Iterable[Tuple[int, int]]] = None,
) -> Buckets:
    """Rescale a validation fold with the same filters but no augmentation."""
    return _build_buckets(
        grids, noms, Y, sizes, None, include_hole_variants=False)


def _safe_nominal_positions(height: int, width: int) -> List[Tuple[int, int]]:
    center_r, center_c = height // 2, width // 2
    min_r, max_r = (1, height - 2) if height >= 3 else (0, height - 1)
    min_c, max_c = (1, width - 2) if width >= 3 else (0, width - 1)
    offsets = [
        (0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1),
        (2, 0), (0, 2), (-2, 0), (0, -2),
        (2, 2), (-2, 2), (2, -2), (-2, -2),
        (1, 0), (-1, 0), (0, 1), (0, -1),
    ]
    positions: List[Tuple[int, int]] = []
    for dr, dc in offsets:
        pos = (
            min(max(center_r + dr, min_r), max_r),
            min(max(center_c + dc, min_c), max_c),
        )
        if pos not in positions:
            positions.append(pos)
    return positions


def _choose_holes(
    candidates: List[Tuple[int, int]],
    count: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    if count <= 1 or len(candidates) < 2:
        if not candidates:
            return []
        return [candidates[int(rng.integers(0, len(candidates)))]]
    for _ in range(100):
        indices = rng.choice(len(candidates), size=count, replace=False)
        chosen = [candidates[int(i)] for i in indices]
        if all(
            max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1
            for i, a in enumerate(chosen)
            for b in chosen[i + 1:]
        ):
            return chosen
    fallback = [candidates[0]]
    for cell in candidates[1:]:
        if all(max(abs(cell[0] - other[0]), abs(cell[1] - other[1])) > 1
               for other in fallback):
            fallback.append(cell)
            if len(fallback) == count:
                return fallback
    return fallback[:1]


def generate_canonical_anchors(
    sizes: Optional[Iterable[Tuple[int, int]]],
    per_type: int,
    rng: Optional[np.random.Generator] = None,
) -> Buckets:
    """Generate All-Pass, All-Fail, and isolated 1x1 Hole anchors per size."""
    size_list = _normalize_sizes(sizes)
    if rng is None:
        rng = np.random.default_rng(0)
    per_type = max(0, int(per_type))
    y_pass = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)
    y_fail = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
    y_hole = np.array([1, 0, 0, 0, 0, 1], dtype=np.float32)

    buckets: Buckets = {}
    for height, width in size_list:
        entries: List[BucketEntry] = []
        positions = _safe_nominal_positions(height, width)
        interior = [
            (r, c)
            for r in range(1, height - 1)
            for c in range(1, width - 1)
        ]
        entry_offsets = positions[1:]
        for i in range(per_type):
            # Cover the centered nominal (dominant in real data) on half the
            # anchors and safe +/-1..2 offsets on the other half.
            if i % 2 == 0 or not entry_offsets:
                nom = positions[0]
            else:
                nom = entry_offsets[((i - 1) // 2) % len(entry_offsets)]

            all_pass = np.ones((height, width), dtype=np.uint8)
            entries.append((all_pass, nom, y_pass.copy()))

            all_fail = np.zeros((height, width), dtype=np.uint8)
            entries.append((all_fail, nom, y_fail.copy()))

            candidates = [(r, c) for r, c in interior if (r, c) != nom]
            n_holes = 2 if (i % 2 == 1 and len(candidates) >= 2) else 1
            holes = _choose_holes(candidates, n_holes, rng)
            hole_grid = np.ones((height, width), dtype=np.uint8)
            for r, c in holes:
                hole_grid[r, c] = 0
            entries.append((hole_grid, nom, y_hole.copy()))
        buckets[(height, width)] = entries
    return buckets
