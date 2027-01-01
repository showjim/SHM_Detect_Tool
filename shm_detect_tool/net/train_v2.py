# -*- coding: utf-8 -*-
"""V2 training pipeline: real CSV loader, multi-scale augmentation, and 5-fold CV."""

import argparse
import csv
import os
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from shm_detect_tool.Source.src_pytorch_public import decode_predictions
from shm_detect_tool.net.features import LABEL_NAMES, build_4ch_array
from shm_detect_tool.net.multiscale import (
    MULTISCALE_SIZES,
    build_multiscale_fold_buckets,
    build_rescaled_eval_buckets,
    generate_canonical_anchors,
)
from shm_detect_tool.net.shmoo_strip_net import (
    ShmooStripNet,
    save_v2_checkpoint,
)

CV_EVAL_SIZES: List[Tuple[int, int]] = [
    (5, 5), (7, 7), (15, 15), (21, 21), (11, 21),
]
AUX_LOSS_WEIGHT = 0.4
_SYMBOL_TO_BIT = {"P": 1, "p": 1, "*": 1, ".": 0, "#": 0}
_LABEL_INDEX = {name: idx for idx, name in enumerate(LABEL_NAMES)}


# ---------------------------------------------------------------------------
# Dataset loading and splits
# ---------------------------------------------------------------------------

def _parse_label(label: str) -> np.ndarray:
    y = np.zeros(6, dtype=np.float32)
    parts = [part.strip() for part in label.strip().split("-") if part.strip()]
    if not parts:
        raise ValueError(f"Empty label in dataset: {label!r}")
    for part in parts:
        if part not in _LABEL_INDEX:
            raise ValueError(f"Unknown label token {part!r} in {label!r}")
        y[_LABEL_INDEX[part]] = 1.0
    return y


def load_real_shmoo_raw(
    csv_path: str,
    deduplicate: bool = True,
    filter_random_noise: bool = False,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]], np.ndarray, dict]:
    """Load the 11x11 labelled CSV while preserving real */# nominal markers."""
    raw_grids: List[np.ndarray] = []
    raw_noms: List[Tuple[int, int]] = []
    raw_y: List[np.ndarray] = []
    raw_markerless: List[bool] = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.reader(f)
                if any(cell.strip() for cell in row)]
    if len(rows) % 12 != 0:
        raise ValueError(
            f"Expected 12 CSV rows per sample (label + 11 grid rows), "
            f"got {len(rows)} rows")

    for offset in range(0, len(rows), 12):
        label = rows[offset][0].strip()
        y = _parse_label(label)
        grid_rows = rows[offset + 1:offset + 12]
        height = len(grid_rows)
        width = len(grid_rows[0])
        binary = np.zeros((height, width), dtype=np.uint8)
        marker: Optional[Tuple[int, int]] = None
        for r, row in enumerate(grid_rows):
            if len(row) < width:
                raise ValueError(
                    f"Short grid row at sample {offset // 12}, row {r}")
            for c in range(width):
                symbol = row[c].strip()
                if symbol not in _SYMBOL_TO_BIT:
                    raise ValueError(
                        f"Unknown grid symbol {symbol!r} at sample "
                        f"{offset // 12}, cell ({r}, {c})")
                binary[r, c] = _SYMBOL_TO_BIT[symbol]
                if marker is None and symbol in ("*", "#"):
                    marker = (r, c)
        nom = marker if marker is not None else (height // 2, width // 2)
        raw_grids.append(binary)
        raw_noms.append(nom)
        raw_y.append(y)
        raw_markerless.append(marker is None)

    raw_count = len(raw_grids)
    grids: List[np.ndarray] = []
    noms: List[Tuple[int, int]] = []
    ys: List[np.ndarray] = []
    seen = set()
    duplicate_count = 0
    markerless_count = 0
    random_noise_count = 0
    for grid, nom, y, markerless in zip(
            raw_grids, raw_noms, raw_y, raw_markerless):
        if deduplicate:
            key = grid.tobytes()
            if key in seen:
                duplicate_count += 1
                continue
            seen.add(key)
        if markerless:
            markerless_count += 1
            if filter_random_noise:
                random_noise_count += 1
                continue
        grids.append(grid)
        noms.append(nom)
        ys.append(y)

    Y = np.stack(ys).astype(np.float32) if ys else np.zeros((0, 6), dtype=np.float32)
    label_counts: Dict[str, int] = defaultdict(int)
    for y in ys:
        active_labels = []
        for i, name in enumerate(LABEL_NAMES):
            if y[i] == 1:
                active_labels.append(name)
        label_counts["-".join(active_labels)] += 1
    stats = {
        "raw_count": raw_count,
        "deduplicated_count": raw_count if not deduplicate else raw_count - duplicate_count,
        "duplicate_count": duplicate_count,
        "markerless_count": markerless_count,
        "random_noise_count": random_noise_count,
        "kept_count": len(grids),
        "label_counts": dict(label_counts),
    }
    return grids, noms, Y, stats


def _label_groups(Y: np.ndarray) -> Dict[Tuple[int, ...], List[int]]:
    groups: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for idx, row in enumerate(np.asarray(Y)):
        groups[tuple(int(v) for v in row)].append(idx)
    return groups


def stratified_kfold_indices(
    Y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Strict stratified K-fold assignment with zero train/val overlap."""
    Y = np.asarray(Y)
    n_samples = len(Y)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if n_samples < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} folds with only {n_samples} samples")

    rng = np.random.default_rng(seed)
    fold_members: List[List[int]] = [[] for _ in range(n_splits)]
    fold_sizes = [0] * n_splits
    groups = _label_groups(Y)
    group_items = []
    for key, indices in groups.items():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        group_items.append((len(shuffled), key, shuffled))
    group_items.sort(key=lambda item: (-item[0], item[1]))

    for _, _, shuffled in group_items:
        fold_order = sorted(range(n_splits), key=lambda k: (fold_sizes[k], k))
        for j, sample_idx in enumerate(shuffled):
            fold = fold_order[j % n_splits]
            fold_members[fold].append(sample_idx)
            fold_sizes[fold] += 1

    all_indices = set(range(n_samples))
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for val_members in fold_members:
        val_idx = np.array(sorted(val_members), dtype=int)
        train_idx = np.array(
            sorted(all_indices - set(val_members)), dtype=int)
        folds.append((train_idx, val_idx))
    return folds


def stratified_train_val_split(
    Y: np.ndarray,
    val_ratio: float = 0.18,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified train/val split for a single V2 training run."""
    Y = np.asarray(Y)
    n_samples = len(Y)
    if n_samples == 0:
        raise ValueError("Empty dataset")
    if n_samples == 1:
        return np.array([0], dtype=int), np.array([], dtype=int)

    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []
    for indices in _label_groups(Y).values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        if len(shuffled) >= 2:
            n_val = max(1, int(round(len(shuffled) * val_ratio)))
            n_val = min(n_val, len(shuffled) - 1)
            val_indices.extend(shuffled[:n_val])
            train_indices.extend(shuffled[n_val:])
        else:
            train_indices.extend(shuffled)

    if not val_indices:
        val_indices.append(train_indices.pop())
    return (
        np.array(sorted(train_indices), dtype=int),
        np.array(sorted(val_indices), dtype=int),
    )


# ---------------------------------------------------------------------------
# Canonical smoke cases and evaluation helpers
# ---------------------------------------------------------------------------

def build_canonical_smoke_cases() -> List[Tuple[str, np.ndarray, Tuple[int, int], np.ndarray]]:
    """Six zero-ambiguity ATE smoke images used by CV and final acceptance."""
    specs = [
        ("5x5 All-Pass", 5, 5, "pass"),
        ("21x21 All-Pass", 21, 21, "pass"),
        ("5x5 1-Hole", 5, 5, "hole"),
        ("11x11 1-Hole", 11, 11, "hole"),
        ("21x21 1-Hole", 21, 21, "hole"),
        ("11x11 All-Fail", 11, 11, "fail"),
    ]
    cases = []
    for name, height, width, kind in specs:
        nom = (height // 2, width // 2)
        if kind == "pass":
            grid = np.ones((height, width), dtype=np.uint8)
            y = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)
        elif kind == "fail":
            grid = np.zeros((height, width), dtype=np.uint8)
            y = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
        else:
            grid = np.ones((height, width), dtype=np.uint8)
            grid[height // 2 - 1, width // 2 - 1] = 0
            y = np.array([1, 0, 0, 0, 0, 1], dtype=np.float32)
        cases.append((name, grid, nom, y))
    return cases


def _encode_real(
    grids: Sequence[np.ndarray],
    noms: Sequence[Tuple[int, int]],
    Y: np.ndarray,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if len(grids) == 0:
        return None
    X = np.stack([
        build_4ch_array(grid, nom) for grid, nom in zip(grids, noms)
    ]).astype(np.float32)
    Y_arr = np.asarray(Y, dtype=np.float32).copy()
    return torch.from_numpy(X), torch.from_numpy(Y_arr)


def _encode_entries(entries) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not entries:
        return None
    X = np.stack([
        build_4ch_array(grid, nom) for grid, nom, _ in entries
    ]).astype(np.float32)
    Y = np.stack([y for _, _, y in entries]).astype(np.float32)
    return torch.from_numpy(X), torch.from_numpy(Y)


def _predict_arrays(
    net: torch.nn.Module,
    X: torch.Tensor,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    if X is None or len(X) == 0:
        return (np.zeros((0, 6), dtype=np.float32),
                np.zeros((0, 6), dtype=np.float32))
    device = next(net.parameters()).device
    net.eval()
    preds_chunks = []
    probs_chunks = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            batch = X[start:start + batch_size].to(device)
            logits = net(batch)
            preds, probs = decode_predictions(logits)
            preds_chunks.append(preds.detach().cpu().numpy())
            probs_chunks.append(probs.detach().cpu().numpy())
    return np.concatenate(preds_chunks), np.concatenate(probs_chunks)


def _metrics_from_preds(preds: np.ndarray, y_true: np.ndarray) -> dict:
    preds = np.asarray(preds, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float32)
    n = len(y_true)
    if n == 0:
        return {"n": 0, "exact_match": 0.0, "pf_accuracy": 0.0}
    exact = np.all(preds == y_true, axis=1)
    pf_ok = (
        (preds[:, 0] == y_true[:, 0])
        & (preds[:, 1] == y_true[:, 1])
    )
    return {
        "n": int(n),
        "exact_match": float(np.mean(exact)),
        "pf_accuracy": float(np.mean(pf_ok)),
    }


def _size_label(size: Tuple[int, int]) -> str:
    return f"{size[0]}x{size[1]}"


def _evaluate_validation(
    net: torch.nn.Module,
    val_real: Optional[Tuple[torch.Tensor, torch.Tensor]],
    val_buckets: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]],
    batch_size: int = 256,
) -> dict:
    if val_real is not None:
        preds, _ = _predict_arrays(net, val_real[0], batch_size=batch_size)
        real_metrics = _metrics_from_preds(preds, val_real[1].numpy())
    else:
        real_metrics = {"n": 0, "exact_match": 0.0, "pf_accuracy": 0.0}

    per_size = {}
    total_n = 0
    total_exact = 0.0
    total_pf = 0.0
    for size, (X, Y) in val_buckets.items():
        preds, _ = _predict_arrays(net, X, batch_size=batch_size)
        m = _metrics_from_preds(preds, Y.numpy())
        per_size[_size_label(size)] = m
        total_n += m["n"]
        total_exact += m["exact_match"] * m["n"]
        total_pf += m["pf_accuracy"] * m["n"]

    if total_n > 0:
        ms_exact = total_exact / total_n
        ms_pf = total_pf / total_n
    else:
        ms_exact = 0.0
        ms_pf = 0.0
    return {
        "val_exact": float(real_metrics["exact_match"]),
        "val_pf": float(real_metrics["pf_accuracy"]),
        "val_multiscale_exact": float(ms_exact),
        "val_multiscale_pf": float(ms_pf),
        "val_multiscale_n": int(total_n),
        "val_multiscale_per_size": per_size,
    }


def _evaluate_smoke_cases(net: torch.nn.Module) -> Dict[str, bool]:
    cases = build_canonical_smoke_cases()
    by_shape = defaultdict(list)
    for name, grid, nom, y in cases:
        by_shape[grid.shape].append((name, grid, nom, y))
    result = {}
    for items in by_shape.values():
        X = np.stack([
            build_4ch_array(grid, nom) for _, grid, nom, _ in items
        ]).astype(np.float32)
        preds, _ = _predict_arrays(net, torch.from_numpy(X), batch_size=len(items))
        for k, (name, _, _, y) in enumerate(items):
            result[name] = bool(np.array_equal(preds[k], y))
    return result


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------

def _build_training_groups(
    train_grids: Sequence[np.ndarray],
    train_noms: Sequence[Tuple[int, int]],
    Y_train: np.ndarray,
    seed: int,
    anchor_per_type: int,
):
    """Build real-original, multiscale, and canonical-anchor tensor groups."""
    real_groups = []
    by_shape = defaultdict(lambda: ([], [], []))
    for grid, nom, y in zip(train_grids, train_noms, np.asarray(Y_train)):
        arr = np.asarray(grid)
        by_shape[arr.shape][0].append(arr)
        by_shape[arr.shape][1].append(nom)
        by_shape[arr.shape][2].append(y)
    for grids_s, noms_s, ys_s in by_shape.values():
        encoded = _encode_real(grids_s, noms_s, np.stack(ys_s))
        if encoded is not None:
            real_groups.append(encoded)

    ms_buckets = build_multiscale_fold_buckets(
        train_grids, train_noms, Y_train, MULTISCALE_SIZES,
        np.random.default_rng(seed),
    )
    anchors = generate_canonical_anchors(
        MULTISCALE_SIZES, anchor_per_type, np.random.default_rng(seed + 1))
    multiscale_groups = []
    anchor_groups = []
    for size in MULTISCALE_SIZES:
        encoded = _encode_entries(list(ms_buckets.get(size, [])))
        if encoded is not None:
            multiscale_groups.append(encoded)
        encoded = _encode_entries(list(anchors.get(size, [])))
        if encoded is not None:
            anchor_groups.append(encoded)
    return (real_groups, multiscale_groups, anchor_groups,
            ms_buckets, anchors)


def _train_key_label_map(ms_buckets: dict, anchors: dict) -> dict:
    """Map (grid bytes, nominal) -> label vectors for all training sources."""
    key_maps = {}
    for size in set(ms_buckets) | set(anchors):
        labels_by_key = defaultdict(set)
        for source in (ms_buckets.get(size, []), anchors.get(size, [])):
            for grid, nom, y in source:
                labels_by_key[(grid.tobytes(), nom)].add(
                    tuple(int(v) for v in y))
        key_maps[size] = labels_by_key
    return key_maps


def _filter_eval_collisions(eval_buckets: dict, train_key_map: dict):
    """Drop validation entries whose scaled key already appears in training."""
    filtered = {}
    excluded = {}
    for size, entries in eval_buckets.items():
        train_labels = train_key_map.get(size, {})
        kept = []
        n_excluded = 0
        for grid, nom, y in entries:
            labels = train_labels.get((grid.tobytes(), nom))
            if labels:
                n_excluded += 1
                continue
            kept.append((grid, nom, y))
        filtered[size] = kept
        excluded[_size_label(size)] = n_excluded
    return filtered, excluded


def _build_filtered_eval_buckets(
    train_grids: Sequence[np.ndarray],
    train_noms: Sequence[Tuple[int, int]],
    Y_train: np.ndarray,
    val_grids: Sequence[np.ndarray],
    val_noms: Sequence[Tuple[int, int]],
    Y_val: np.ndarray,
    seed: int,
    anchor_per_type: int,
    sizes=CV_EVAL_SIZES,
):
    ms_buckets = build_multiscale_fold_buckets(
        train_grids, train_noms, Y_train, MULTISCALE_SIZES,
        np.random.default_rng(seed),
    )
    anchors = generate_canonical_anchors(
        MULTISCALE_SIZES, anchor_per_type, np.random.default_rng(seed + 1))
    train_key_map = _train_key_label_map(ms_buckets, anchors)
    raw = build_rescaled_eval_buckets(val_grids, val_noms, Y_val, sizes)
    return _filter_eval_collisions(raw, train_key_map)


def _make_batches(groups, batch_size: int, rng: np.random.Generator):
    batches = []
    for group_idx, (X, _) in enumerate(groups):
        n = len(X)
        if n == 0:
            continue
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = torch.as_tensor(perm[start:start + batch_size], dtype=torch.long)
            batches.append((group_idx, idx))
    return batches


def _resolve_device(device) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def fit_shmoo_strip_net(
    train_grids: Sequence[np.ndarray],
    train_noms: Sequence[Tuple[int, int]],
    Y_train: np.ndarray,
    val_grids: Sequence[np.ndarray],
    val_noms: Sequence[Tuple[int, int]],
    Y_val: np.ndarray,
    epochs: int = 80,
    lr: float = 2e-3,
    batch_size: int = 64,
    seed: int = 42,
    anchor_per_type: int = 12,
    aux_loss_weight: float = AUX_LOSS_WEIGHT,
    device=None,
    logger: Callable = print,
    epoch_callback: Optional[Callable[[dict], None]] = None,
) -> Tuple[ShmooStripNet, dict]:
    """Train ShmooStripNet on one real fold plus train-fold-only aux samples."""
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if len(train_grids) == 0:
        raise ValueError("Training fold is empty")

    target_device = _resolve_device(device)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    Y_train_arr = np.asarray(Y_train, dtype=np.float32)
    Y_val_arr = np.asarray(Y_val, dtype=np.float32)
    pos = Y_train_arr.sum(axis=0)
    neg = len(Y_train_arr) - pos
    pw = np.clip(
        np.sqrt(neg / np.maximum(pos, 1.0)), 1.0, 3.0
    ).astype(np.float32)
    pw_pf = torch.tensor(pw[1:2], dtype=torch.float32, device=target_device)
    pw_def = torch.tensor(pw[2:6], dtype=torch.float32, device=target_device)

    (real_groups, ms_groups, anchor_groups,
     ms_buckets, anchors) = _build_training_groups(
        list(train_grids), list(train_noms), Y_train_arr,
        seed=seed, anchor_per_type=anchor_per_type,
    )
    if not real_groups:
        raise ValueError("No training groups could be built")

    val_real = _encode_real(list(val_grids), list(val_noms), Y_val_arr)
    eval_buckets_raw = build_rescaled_eval_buckets(
        list(val_grids), list(val_noms), Y_val_arr, CV_EVAL_SIZES)
    eval_buckets_raw, excluded_collisions = _filter_eval_collisions(
        eval_buckets_raw, _train_key_label_map(ms_buckets, anchors))
    val_buckets = {}
    for size, entries in eval_buckets_raw.items():
        encoded = _encode_entries(entries)
        if encoded is not None:
            val_buckets[size] = encoded

    net = ShmooStripNet().to(target_device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs))
    shuffle_rng = np.random.default_rng(seed + 101)

    best_score = None
    best_state = None
    best_epoch = 0
    best_metrics = {}

    smoke_best_score = None
    smoke_best_state = None
    smoke_best_epoch = 0
    smoke_best_metrics = {}

    prev_threads = torch.get_num_threads()
    if target_device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        for epoch in range(epochs):
            net.train()
            orig_batches = _make_batches(real_groups, batch_size, shuffle_rng)
            ms_batches = _make_batches(ms_groups, batch_size, shuffle_rng)
            anchor_batches = _make_batches(
                anchor_groups, batch_size, shuffle_rng)

            # Keep every real 11x11 batch and every canonical anchor batch.
            # Sample 2x as many multiscale batches (bounded by the pool) for
            # cross-size coverage, and place anchor updates at the end of each
            # epoch so canonical zero-ambiguity cases are retained.
            if ms_batches:
                n_pick = min(len(ms_batches), max(1, 2 * len(orig_batches)))
                ms_order = shuffle_rng.permutation(len(ms_batches))[:n_pick]
                selected_ms = [ms_batches[int(i)] for i in ms_order]
            else:
                selected_ms = []

            head_batches = [
                (real_groups, gi, idx, 1.0) for gi, idx in orig_batches
            ]
            head_batches += [
                (ms_groups, gi, idx, float(aux_loss_weight))
                for gi, idx in selected_ms
            ]
            head_order = shuffle_rng.permutation(len(head_batches))
            epoch_batches = [head_batches[int(i)] for i in head_order]
            anchor_order = shuffle_rng.permutation(len(anchor_batches))
            epoch_batches += [
                (anchor_groups, anchor_batches[int(i)][0],
                 anchor_batches[int(i)][1], float(aux_loss_weight))
                for i in anchor_order
            ]

            total_loss = 0.0
            seen = 0
            for source, group_idx, idx, weight in epoch_batches:
                X, Y = source[group_idx]
                xb = X.index_select(0, idx).to(target_device)
                yb = Y.index_select(0, idx).to(target_device)
                logits = net(xb)

                pf_logit = logits[:, 1:2]
                defect_logits = logits[:, 2:6]
                target_pass = yb[:, 1:2]
                loss_pf = F.binary_cross_entropy_with_logits(
                    pf_logit, target_pass, pos_weight=pw_pf,
                    reduction="none")
                loss_def = F.binary_cross_entropy_with_logits(
                    defect_logits, yb[:, 2:6], pos_weight=pw_def,
                    reduction="none")
                per_sample = loss_pf.mean(dim=1) + loss_def.mean(dim=1)
                loss = (per_sample * weight).mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

                total_loss += float(loss.item()) * len(idx)
                seen += len(idx)

            scheduler.step()
            train_loss = total_loss / seen if seen > 0 else 0.0
            val_metrics = _evaluate_validation(net, val_real, val_buckets)
            score = (
                round(val_metrics["val_exact"], 4),
                round(val_metrics["val_pf"], 4),
                round(val_metrics["val_multiscale_exact"], 4),
            )
            epoch_smoke = _evaluate_smoke_cases(net)
            epoch_smoke_all = all(epoch_smoke.values())
            improved = False
            if best_score is None or score > best_score:
                best_score = score
                best_epoch = epoch + 1
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in net.state_dict().items()
                }
                best_metrics = dict(val_metrics)
                improved = True
            if epoch_smoke_all and (
                    smoke_best_score is None or score > smoke_best_score):
                smoke_best_score = score
                smoke_best_epoch = epoch + 1
                smoke_best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in net.state_dict().items()
                }
                smoke_best_metrics = dict(val_metrics)
                improved = True
            logger(
                "epoch %d/%d loss %.4f val_exact %.4f val_pf %.4f "
                "val_ms_exact %.4f smoke %d/6 %s"
                % (
                    epoch + 1, epochs, train_loss,
                    val_metrics["val_exact"], val_metrics["val_pf"],
                    val_metrics["val_multiscale_exact"],
                    sum(1 for passed in epoch_smoke.values() if passed),
                    "(best)" if improved else "",
                )
            )
            if epoch_callback is not None:
                epoch_callback({
                    "arch": "v2",
                    "epoch": int(epoch + 1),
                    "epochs": int(epochs),
                    "loss": float(train_loss),
                    "val_exact": float(val_metrics["val_exact"]),
                    "val_pf": float(val_metrics["val_pf"]),
                    "val_ms_exact": float(
                        val_metrics["val_multiscale_exact"]),
                    "is_best": bool(improved),
                })
    finally:
        if target_device.type == "cpu":
            torch.set_num_threads(prev_threads)

    # The canonical smoke cases are a hard acceptance gate; prefer a
    # smoke-complete checkpoint when its validation tuple is within 2% exact /
    # 1% P-F of the plan-tuple best. Otherwise fall back to the plan tuple.
    selected_by_smoke_gate = False
    if smoke_best_state is not None and best_score is not None:
        if (smoke_best_score[0] >= best_score[0] - 0.02
                and smoke_best_score[1] >= best_score[1] - 0.01):
            best_score = smoke_best_score
            best_epoch = smoke_best_epoch
            best_state = smoke_best_state
            best_metrics = smoke_best_metrics
            selected_by_smoke_gate = True

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    smoke = _evaluate_smoke_cases(net)
    metrics = dict(best_metrics)
    metrics.update({
        "best_epoch": int(best_epoch),
        "epochs": int(epochs),
        "best_score": list(best_score) if best_score is not None else [],
        "pos_weight": [float(v) for v in pw],
        "parameter_count": int(sum(p.numel() for p in net.parameters())),
        "smoke": smoke,
        "smoke_passed": int(sum(1 for passed in smoke.values() if passed)),
        "selected_by_smoke_gate": bool(selected_by_smoke_gate),
        "val_excluded_collisions": dict(excluded_collisions),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "anchor_per_type": int(anchor_per_type),
        "aux_loss_weight": float(aux_loss_weight),
    })
    logger(
        "best epoch %d: val_exact %.4f val_pf %.4f val_ms_exact %.4f smoke %d/6"
        % (
            best_epoch, metrics.get("val_exact", 0.0),
            metrics.get("val_pf", 0.0),
            metrics.get("val_multiscale_exact", 0.0),
            metrics["smoke_passed"],
        )
    )
    return net, metrics


def train_v2_model(
    dataset_path: str,
    output_path: str,
    epochs: int = 80,
    lr: float = 2e-3,
    batch_size: int = 64,
    seed: int = 42,
    val_ratio: float = 0.18,
    anchor_per_type: int = 12,
    logger: Callable = print,
    export_npz: bool = True,
    epoch_callback: Optional[Callable[[dict], None]] = None,
) -> Tuple[ShmooStripNet, dict]:
    """Train one V2 model on a stratified split and save a sanitized checkpoint.

    When ``export_npz`` is True, also folds Conv+BatchNorm into a pickle-free
    companion ``.npz`` (next to the ``.pth``) and verifies numeric parity.
    """
    logger(f"Loading real dataset from {dataset_path}")
    grids, noms, Y, stats = load_real_shmoo_raw(dataset_path)
    train_idx, val_idx = stratified_train_val_split(
        Y, val_ratio=val_ratio, seed=seed)
    if len(val_idx) == 0:
        raise ValueError("Validation split is empty; provide more samples")
    logger(
        "Loaded %d deduplicated real samples (train=%d, val=%d)"
        % (len(grids), len(train_idx), len(val_idx))
    )

    train_grids = [grids[i] for i in train_idx]
    train_noms = [noms[i] for i in train_idx]
    val_grids = [grids[i] for i in val_idx]
    val_noms = [noms[i] for i in val_idx]

    net, metrics = fit_shmoo_strip_net(
        train_grids, train_noms, Y[train_idx],
        val_grids, val_noms, Y[val_idx],
        epochs=epochs, lr=lr, batch_size=batch_size,
        seed=seed, anchor_per_type=anchor_per_type,
        logger=logger,
        epoch_callback=epoch_callback,
    )
    metrics.update({
        "dataset_stats": stats,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "seed": int(seed),
        "val_ratio": float(val_ratio),
    })
    if output_path.lower().endswith(".npz"):
        npz_path = output_path
        pth_path = os.path.splitext(output_path)[0] + ".pth"
    else:
        pth_path = output_path
        npz_path = os.path.splitext(output_path)[0] + ".npz"

    output_dir = os.path.dirname(os.path.abspath(pth_path))
    os.makedirs(output_dir, exist_ok=True)
    save_v2_checkpoint(net, pth_path, metrics=metrics)
    logger(f"Model saved to {pth_path}")
    if export_npz:
        from shm_detect_tool.net.export_npz import export_shmoo_strip_net_npz
        stats = export_shmoo_strip_net_npz(net, npz_path)
        logger(
            "Fused NumPy model saved to %s "
            "(max_logit_diff=%.2e, max_prob_diff=%.2e)"
            % (
                npz_path,
                stats.get("max_logit_abs_diff", 0.0),
                stats.get("max_prob_abs_diff", 0.0),
            )
        )
    return net, metrics


# ---------------------------------------------------------------------------
# 5-fold out-of-fold evaluation
# ---------------------------------------------------------------------------

def _per_class_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    report = {}
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    for j, name in enumerate(LABEL_NAMES):
        true_pos = y_true[:, j] == 1
        pred_pos = y_pred[:, j] == 1
        tp = int(np.sum(true_pos & pred_pos))
        fp = int(np.sum((~true_pos) & pred_pos))
        fn = int(np.sum(true_pos & (~pred_pos)))
        support = int(np.sum(true_pos))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        report[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": support,
        }
    return report


def evaluate_5fold_cv(
    dataset_path: str,
    epochs: int = 80,
    lr: float = 2e-3,
    batch_size: int = 64,
    seed: int = 42,
    anchor_per_type: int = 12,
    logger: Callable = print,
) -> dict:
    """Strict 5-fold OOF benchmark plus real-validation cross-size testing."""
    grids, noms, Y, stats = load_real_shmoo_raw(dataset_path)
    n_samples = len(grids)
    logger(
        "Loaded %d deduplicated real samples for 5-fold CV (raw=%d, dup=%d)"
        % (n_samples, stats["raw_count"], stats["duplicate_count"])
    )
    folds = stratified_kfold_indices(Y, n_splits=5, seed=seed)

    oof_preds = np.full((n_samples, 6), -1.0, dtype=np.float32)
    cross_true: Dict[Tuple[int, int], List[np.ndarray]] = defaultdict(list)
    cross_pred: Dict[Tuple[int, int], List[np.ndarray]] = defaultdict(list)
    excluded_by_size: Dict[str, int] = defaultdict(int)
    smoke_per_fold: List[Dict[str, bool]] = []
    fold_reports = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        fold_seed = seed + fold_idx
        logger(
            f"\n--- Fold {fold_idx + 1}/5: train={len(train_idx)} "
            f"val={len(val_idx)} seed={fold_seed} ---"
        )
        train_grids = [grids[i] for i in train_idx]
        train_noms = [noms[i] for i in train_idx]
        val_grids = [grids[i] for i in val_idx]
        val_noms = [noms[i] for i in val_idx]

        net, fit_metrics = fit_shmoo_strip_net(
            train_grids, train_noms, Y[train_idx],
            val_grids, val_noms, Y[val_idx],
            epochs=epochs, lr=lr, batch_size=batch_size,
            seed=fold_seed, anchor_per_type=anchor_per_type,
            logger=logger,
        )

        val_real = _encode_real(val_grids, val_noms, Y[val_idx])
        if val_real is not None:
            preds, _ = _predict_arrays(net, val_real[0])
            oof_preds[val_idx] = preds

        eval_buckets, fold_excluded = _build_filtered_eval_buckets(
            train_grids, train_noms, Y[train_idx],
            val_grids, val_noms, Y[val_idx],
            seed=fold_seed, anchor_per_type=anchor_per_type,
            sizes=CV_EVAL_SIZES,
        )
        for label, count in fold_excluded.items():
            excluded_by_size[label] += int(count)
        for size, entries in eval_buckets.items():
            encoded = _encode_entries(entries)
            if encoded is None:
                continue
            preds, _ = _predict_arrays(net, encoded[0])
            cross_true[size].append(encoded[1].numpy())
            cross_pred[size].append(preds)

        smoke = _evaluate_smoke_cases(net)
        smoke_per_fold.append(smoke)
        fold_reports.append({
            "fold": fold_idx + 1,
            "train_size": int(len(train_idx)),
            "val_size": int(len(val_idx)),
            "seed": int(fold_seed),
            "best_epoch": int(fit_metrics["best_epoch"]),
            "val_exact": float(fit_metrics["val_exact"]),
            "val_pf": float(fit_metrics["val_pf"]),
            "val_multiscale_exact": float(fit_metrics["val_multiscale_exact"]),
            "smoke_passed": int(fit_metrics["smoke_passed"]),
            "selected_by_smoke_gate": bool(
                fit_metrics.get("selected_by_smoke_gate", False)),
            "excluded_collisions": dict(fold_excluded),
        })

    if np.any(oof_preds < 0):
        raise RuntimeError("OOF predictions do not cover all real samples")
    oof_metrics = _metrics_from_preds(oof_preds, Y)
    oof_metrics["per_class"] = _per_class_report(Y, oof_preds)

    cross_size = {}
    all_true = []
    all_pred = []
    for size in CV_EVAL_SIZES:
        if cross_true[size]:
            y_t = np.concatenate(cross_true[size], axis=0)
            y_p = np.concatenate(cross_pred[size], axis=0)
            m = _metrics_from_preds(y_p, y_t)
            all_true.append(y_t)
            all_pred.append(y_p)
        else:
            m = {"n": 0, "exact_match": 0.0, "pf_accuracy": 0.0}
        cross_size[_size_label(size)] = m

    if all_true:
        overall = _metrics_from_preds(
            np.concatenate(all_pred, axis=0),
            np.concatenate(all_true, axis=0),
        )
    else:
        overall = {"n": 0, "exact_match": 0.0, "pf_accuracy": 0.0}

    smoke_names = [case[0] for case in build_canonical_smoke_cases()]
    smoke_summary = {
        name: {
            "pass_count": int(sum(1 for fold in smoke_per_fold if fold[name])),
            "all_folds": bool(all(fold[name] for fold in smoke_per_fold)),
        }
        for name in smoke_names
    }
    smoke_all_folds_6of6 = bool(
        all(all(fold[name] for name in smoke_names) for fold in smoke_per_fold)
    )

    thresholds = {
        "oof_exact_ge_95": oof_metrics["exact_match"] >= 0.95,
        "oof_pf_ge_985": oof_metrics["pf_accuracy"] >= 0.985,
        "cross_size_pf_ge_96": overall["pf_accuracy"] >= 0.96,
        "smoke_all_folds_6of6": smoke_all_folds_6of6,
    }

    result = {
        "dataset_stats": stats,
        "oof": oof_metrics,
        "cross_size": {
            "sizes": cross_size,
            "overall": overall,
            "excluded_collisions": dict(excluded_by_size),
        },
        "smoke": {
            "cases": smoke_summary,
            "per_fold": smoke_per_fold,
            "all_folds_6of6": smoke_all_folds_6of6,
        },
        "folds": fold_reports,
        "thresholds": thresholds,
    }

    logger("\n=== Real 11x11 5-Fold OOF ===")
    logger(
        "Exact Match: %.2f%%  P/F Acc: %.2f%%  (n=%d)"
        % (
            oof_metrics["exact_match"] * 100.0,
            oof_metrics["pf_accuracy"] * 100.0,
            oof_metrics["n"],
        )
    )
    for name in LABEL_NAMES:
        c = oof_metrics["per_class"][name]
        logger(
            "  %-8s P=%.4f R=%.4f F1=%.4f (support=%d)"
            % (name, c["precision"], c["recall"], c["f1"], c["support"])
        )
    logger("\n=== Real-val rescaled cross-size OOF ===")
    for label, m in cross_size.items():
        logger(
            "  %-6s Exact=%.2f%%  P/F=%.2f%%  (n=%d)"
            % (label, m["exact_match"] * 100.0,
               m["pf_accuracy"] * 100.0, m["n"])
        )
    logger(
        "  Overall Exact=%.2f%%  P/F=%.2f%%  (n=%d)"
        % (overall["exact_match"] * 100.0,
           overall["pf_accuracy"] * 100.0, overall["n"])
    )
    if excluded_by_size:
        logger(
            "  Excluded cross-split collision entries: "
            + ", ".join(
                f"{label}={count}"
                for label, count in sorted(excluded_by_size.items())
            )
        )
    logger("\n=== Canonical zero-ambiguity smoke cases ===")
    for name in smoke_names:
        c = smoke_summary[name]
        logger(
            "  %-16s pass %d/5%s"
            % (name, c["pass_count"], "  [ALL FOLDS]" if c["all_folds"] else "")
        )
    logger(
        "Threshold checks: " + ", ".join(
            f"{key}={'PASS' if value else 'FAIL'}"
            for key, value in thresholds.items()
        )
    )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shm_detect_tool.net.train_v2",
        description="Train or 5-fold benchmark ShmooStripNet V2",
    )
    parser.add_argument("--benchmark-cv", action="store_true",
                        help="Run strict 5-fold OOF and cross-size benchmark")
    parser.add_argument("--dataset", default="custom_SHM_data.csv",
                        help="Path to labelled shmoo CSV")
    parser.add_argument("--output", default=None,
                        help="Output checkpoint when not using --benchmark-cv")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--anchor-per-type", type=int, default=12)
    args = parser.parse_args(argv)

    if args.benchmark_cv:
        evaluate_5fold_cv(
            args.dataset,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            seed=args.seed,
            anchor_per_type=args.anchor_per_type,
        )
        return 0

    output = args.output or "state_dict_v2.pth"
    train_v2_model(
        args.dataset,
        output,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        anchor_per_type=args.anchor_per_type,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
