# -*- coding: utf-8 -*-
"""
SHM Detect Tool — Shared Backend Module

Consolidates deep learning, log parsing, and report generation logic
that was previously duplicated between the GUI and webapp interfaces.
All three interfaces (GUI, webapp, CLI) delegate to this module.
"""

import csv
import os
import re
import sys
import json
import numpy as np
import xlsxwriter
from typing import Any, Callable, List, Optional, Tuple

from shm_detect_tool.Source.CharDataCorrelation import (
    getKeyWordFromSettingFile,
    getDatalogInfo,
)
from shm_detect_tool.models import AnalysisResult, ShmooPlot
from shm_detect_tool.parser import parse_shm_log, export_plots_to_csv
from shm_detect_tool.ate_rules import (
    normalize_plot_orientation,
    compute_ate_metrics,
    reconcile_decision,
)
from shm_detect_tool.net.features import ARCH_V2, build_4ch_array
from shm_detect_tool.net.infer_numpy import (
    NumpyShmooStripNet,
    decode_predictions_np,
    format_shm_labels,
)
from shm_detect_tool.report import generate_analysis_report_xlsx

_BUNDLE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ_MODEL = os.path.join(_BUNDLE_DIR, "state_dict_v2.npz")
DEFAULT_V2_PTH_MODEL = os.path.join(_BUNDLE_DIR, "state_dict_v2.pth")
DEFAULT_V1_PTH_MODEL = os.path.join(_BUNDLE_DIR, "state_dict.pth")


def resolve_default_model_path() -> str:
    for candidate in (
        DEFAULT_NPZ_MODEL,
        DEFAULT_V2_PTH_MODEL,
        DEFAULT_V1_PTH_MODEL,
    ):
        if os.path.exists(candidate):
            return candidate
    return "./state_dict.pth"


def _require_torch(feature_name: str) -> Any:
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ImportError(
            f"{feature_name} requires PyTorch. "
            "Install optional training support with: "
            "pip install 'shm-detect-tool[train]'"
        ) from exc


def _load_alexnet(model_path: str, device: Any = None) -> Any:
    torch = _require_torch(f"Loading PyTorch checkpoint '{model_path}'")
    from shm_detect_tool.Source import src_pytorch_public as src
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = src.AlexNet().to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    net.load_state_dict(state_dict)
    net.eval()
    return net


def _load_model(model_path: str, device: Any = None) -> Tuple[Any, str]:
    """Load a V1 AlexNet or V2 ShmooStripNet checkpoint via metadata auto-detect."""
    torch = _require_torch(f"Loading PyTorch checkpoint '{model_path}'")
    from shm_detect_tool.net import load_model_auto
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_model_auto(model_path, device)


def load_inference_model(model_path: Optional[str] = None) -> Tuple[Any, str]:
    """Load default/inferred model: .npz stays torch-free, .pth lazily uses PyTorch."""
    resolved = model_path or resolve_default_model_path()
    if resolved.lower().endswith(".npz"):
        return NumpyShmooStripNet.from_npz(resolved), ARCH_V2
    torch = _require_torch(f"Loading PyTorch checkpoint '{resolved}'")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _load_model(resolved, device)


# ---------------------------------------------------------------------------
# Log Parsing
# ---------------------------------------------------------------------------

def get_all_site_nums(each_file: str, site_keyword: str) -> List[str]:
    """Extract all unique site numbers from a shmoo log file.

    Args:
        each_file: Path to the shmoo log file.
        site_keyword: Keyword that precedes site numbers (e.g. 'Site: ').

    Returns:
        List of site number strings, e.g. ['0', '1', '2'].
    """
    site_info = []
    with open(each_file, 'r', encoding='utf-8') as f:
        for each_line in f:
            if site_keyword != "" and site_keyword in each_line:
                # Extract number after keyword position (robust for all formats)
                idx = each_line.find(site_keyword)
                after = each_line[idx + len(site_keyword):]
                match = re.search(r'\d+', after)
                if match:
                    site_info.append(int(match.group()))

    return [str(x) for x in sorted(set(site_info))]


def read_shm_log(filename: str, config: dict,
                 logger: Callable = print) -> Tuple[str, List[str]]:
    """Parse a shmoo log (.txt) with config (.json) → intermediate CSV.

    Args:
        filename: Path to the shmoo log file.
        config: Parsed JSON config dictionary.
        logger: Logging function (default: print).

    Returns:
        Tuple of (csv_path, sites_list).

    Raises:
        Exception on parse errors (caller handles UI).
    """
    plots, sites_list = parse_shm_log(filename, config, logger=logger)
    csv_path = filename + '_tmp_file.csv'
    export_plots_to_csv(plots, csv_path)
    return csv_path, sites_list


# ---------------------------------------------------------------------------
# CSV Parsing
# ---------------------------------------------------------------------------

def read_shmoo_csv(csv_file: str) -> Tuple[list, list, dict]:
    """Parse an intermediate shmoo CSV file.

    Returns:
        Tuple of (shmoo_body_list, shmoo_title_list, shmoo_dict).
    """
    tmpX = []
    tmpY = []
    tmpZ = []
    X = []
    Y = []
    Z = {}
    with open(csv_file, "r", encoding="utf-8-sig", newline="") as f:
        for raw_row in csv.reader(f):
            cells = [c for c in raw_row if c != ""]
            if not cells:
                continue
            if ":" in cells[0]:
                if len(tmpX) > 0:
                    X.append(tmpX)
                    Y.append(tmpY)
                    Z[tmpY] = tmpZ
                tmpY = cells[0]
                tmpX = []
                tmpZ = []
            elif ("P" not in cells) and ("." not in cells):
                tmpZ.append(cells)
            else:
                tmpX.append(cells[1:])
                tmpZ.append(cells)
    # Only append the final accumulated entry if it has shmoo body data.
    # A keyword_start that contains ':' (e.g. "Y Axis: ...") is mis-detected as
    # a title row, leaving an empty tmpX at end-of-file which would crash
    # CsvDataset_Test_Serial with an empty numpy array.
    if len(tmpX) > 0:
        X.append(tmpX)
        Y.append(tmpY)
        Z[tmpY] = tmpZ
    return X, Y, Z


# ---------------------------------------------------------------------------
# Tensor Conversion
# ---------------------------------------------------------------------------

def convert_shm_to_tensor(csv_file: str, batch_cnt: int,
                          shmoo_body=None, shmoo_title=None,
                          mode: str = 'P'):
    """Convert shmoo data to PyTorch tensors for inference.

    Args:
        csv_file: Path to intermediate CSV (used when mode='P').
        batch_cnt: Batch size. Use -1 for full dataset.
        shmoo_body: Shmoo body data (used when mode='S').
        shmoo_title: Shmoo title data (used when mode='S').
        mode: 'P' for file-based, 'S' for serial/in-memory.

    Returns:
        Tuple of (test_iter, raw_dict).
    """
    torch = _require_torch("Tensor conversion (convert_shm_to_tensor)")
    from shm_detect_tool.Source import src_pytorch_public as src
    if sys.platform.startswith('win'):
        num_workers = 0
    else:
        num_workers = 0
    if shmoo_body is None:
        shmoo_body = []
    if shmoo_title is None:
        shmoo_title = []
    if mode == 'P':
        dataset = src.CsvDataset_Test(csv_file)
    else:
        dataset = src.CsvDataset_Test_Serial(shmoo_body, shmoo_title)
    if batch_cnt < 0:
        batch_size = len(dataset)
    else:
        batch_size = batch_cnt
    test_iter = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return test_iter, dataset.raw_dict


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------

def generate_shm_report_xlsx(titles: list, shms: dict, filename: str,
                             parallel_gap: str = 'Disable',
                             sites_list: Optional[List[str]] = None,
                             logger: Callable = print) -> str:
    """Generate an XLSX report from shmoo analysis results.

    Args:
        titles: List of title strings (instance:site:result).
        shms: Dict mapping title → list of shmoo data rows.
        filename: Base filename for the report.
        parallel_gap: 'Disable', '15', or '25' — column gap for parallel plot.
        sites_list: List of site numbers (required when parallel_gap is enabled).
        logger: Logging function.

    Returns:
        Path to the generated XLSX report.
    """
    report_name = filename + '_report.xlsx'
    try:
        workbook = xlsxwriter.Workbook(report_name)
        worksheet = workbook.add_worksheet('SHM Result')

        format_2XXX = workbook.add_format({'bg_color': '#FF0000'})
        format_7XXX = workbook.add_format({'bg_color': '#008000'})

        worksheet.outline_settings(True, False, True, False)

        if parallel_gap != "Disable" and sites_list is not None:
            interval_columns = int(parallel_gap)
            siteCnt = 0
            for selected_site in sites_list:
                siteCnt = siteCnt + 1
                iColumn = (siteCnt - 1) * interval_columns
                worksheet.write_row(0, iColumn,
                                    ['Instance', '', '', '', '', 'Site Index',
                                     'Result Symbol', 'Result'])
                row = 1
                col = 0
                for title, shm in zip(titles, shms):
                    info_line = title.split(':')
                    if info_line[2] != selected_site:
                        continue
                    info_line[1:1] = [''] * 3
                    worksheet.write_row(row, iColumn, info_line)
                    worksheet.set_row(row, None, None, {'collapsed': True})
                    row += 1
                    for i in range(len(shms[shm])):
                        worksheet.write_row(row, iColumn, shms[shm][i])
                        worksheet.set_row(row, None, None,
                                          {'level': 1, 'hidden': True})
                        row += 1
                        col = max(col, len(shms[shm][i]))

                if row > 1:
                    worksheet.conditional_format(
                        0, iColumn, row, col + iColumn,
                        {'type': 'cell', 'criteria': 'equal to',
                         'value': '"."', 'format': format_2XXX})
                    worksheet.conditional_format(
                        0, iColumn, row, col + iColumn,
                        {'type': 'cell', 'criteria': 'equal to',
                         'value': '"P"', 'format': format_7XXX})
        else:
            worksheet.write_row(0, 0,
                                ['Instance', '', '', '', '', 'Site Index',
                                 'Result Symbol', 'Result'])
            row = 1
            col = 0
            for title, shm in zip(titles, shms):
                info_line = title.split(':')
                info_line[1:1] = [''] * 3
                worksheet.write_row(row, 0, info_line)
                worksheet.set_row(row, None, None, {'collapsed': True})
                row += 1
                for i in range(len(shms[shm])):
                    worksheet.write_row(row, 0, shms[shm][i])
                    worksheet.set_row(row, None, None,
                                      {'level': 1, 'hidden': True})
                    row += 1
                    col = max(col, len(shms[shm][i]))

            worksheet.conditional_format(
                0, 0, row, col,
                {'type': 'cell', 'criteria': 'equal to',
                 'value': '"."', 'format': format_2XXX})
            worksheet.conditional_format(
                0, 0, row, col,
                {'type': 'cell', 'criteria': 'equal to',
                 'value': '"P"', 'format': format_7XXX})

        workbook.close()
        logger('Xlsx file is written!')

    except xlsxwriter.exceptions.FileCreateError:
        logger("Please close " + report_name.split('/')[-1])

    return report_name


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(dataset_path: str = 'custom_SHM_data.csv',
                output_path: str = './state_dict.pth',
                epochs: int = 60, lr: float = 0.0014,
                batch_size: int = 100,
                logger: Callable = print,
                seed: int = 42,
                plot: bool = False,
                val_ratio: float = 0.18,
                arch: str = "v1",
                anchor_per_type: int = 12,
                epoch_callback: Optional[Callable[[dict], None]] = None):
    """Train AlexNet (V1) or ShmooStripNet (V2) on a labeled shmoo CSV dataset.

    Args:
        dataset_path: Path to the training CSV file.
        output_path: Path to save the trained model weights.
        epochs: Number of training epochs.
        lr: Learning rate.
        batch_size: Training batch size.
        logger: Logging function.
        seed: Random seed for reproducibility.
        plot: Whether to draw live training plots (V1 only; requires matplotlib).
        val_ratio: Validation split ratio per label group.
        arch: "v1" (default, backward compatible) or "v2".
        anchor_per_type: Canonical anchor count per type per size (V2 only).
        epoch_callback: Optional callback receiving one pure-data metrics dict
            after each completed epoch (used by GUI/CLI visualization).

    Returns:
        Tuple of (trained_net, test_iter) for optional visualization. For V2,
        test_iter is a DataLoader yielding (X_val_4ch, Y_val).
    """
    torch = _require_torch("Model training")
    from shm_detect_tool.Source import src_pytorch_public as src
    if arch not in ("v1", "v2"):
        raise ValueError(f"Unsupported architecture: {arch!r}")
    if arch == "v2":
        from shm_detect_tool.net.train_v2 import (
            load_real_shmoo_raw,
            stratified_train_val_split,
            train_v2_model,
        )

        net, metrics = train_v2_model(
            dataset_path=dataset_path,
            output_path=output_path,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            seed=seed,
            val_ratio=val_ratio,
            anchor_per_type=anchor_per_type,
            logger=logger,
            epoch_callback=epoch_callback,
        )
        logger(
            "V2 training complete: val_exact %.4f, val_pf %.4f, "
            "smoke %d/6"
            % (
                metrics.get("val_exact", 0.0),
                metrics.get("val_pf", 0.0),
                metrics.get("smoke_passed", 0),
            )
        )

        grids, noms, Y, _ = load_real_shmoo_raw(dataset_path)
        _, val_idx = stratified_train_val_split(
            Y, val_ratio=val_ratio, seed=seed)
        X_val = np.stack([
            build_4ch_array(grids[i], noms[i]) for i in val_idx
        ]).astype(np.float32)
        Y_val = Y[val_idx].astype(np.float32)
        val_dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X_val), torch.from_numpy(Y_val))
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=max(1, min(batch_size, len(val_idx))),
            shuffle=False,
            num_workers=0,
        )
        return net, val_loader

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger(f"Using device: {device}")

    net = src.AlexNet()
    net = net.to(device)

    pytorch_total_params = sum(p.numel() for p in net.parameters())
    logger(f'neural network architecture has {pytorch_total_params} parameters.')
    pytorch_total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    logger(f'neural network architecture has {pytorch_total_params} trainable parameters.')

    net.train()
    train_iter, test_iter = src.load_custom_shm_data(
        batch_size, dataset_path, val_ratio=val_ratio, seed=seed)

    loss = torch.nn.MultiLabelSoftMarginLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=0.0004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs))

    src.train_network(net, train_iter, test_iter, loss, epochs,
                      batch_size, None, lr, optimizer,
                      plot=plot, scheduler=scheduler, restore_best=True,
                      logger=logger, epoch_callback=epoch_callback)

    cpu_state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save(cpu_state, output_path)
    logger(f"Model saved to {output_path}")

    return net, test_iter


def summarize_validation_preview(
    net: Any,
    val_loader: Any,
    max_items: int = 25,
) -> Tuple[List[dict], int, int]:
    """Collect validation predictions plus exact total/mismatch counts.

    Works with both V2 ``(B, 4, H, W)`` loaders and V1 ``(B, 1, H, W)``
    loaders. Each returned dictionary contains the restored binary grid,
    optional V2 nominal position, expected ``E:`` label, actual ``A:``
    label, and a ``matched`` flag. Mismatched samples are ordered first
    by original dataset index.

    Returns ``(items, total_val_count, total_val_mismatches)`` where the
    counts always cover the full validation loader even when ``items`` is
    truncated to ``max_items``.
    """
    torch = _require_torch("Validation preview")
    try:
        device = next(net.parameters()).device
    except (StopIteration, AttributeError):
        device = torch.device("cpu")

    net.eval()
    entries: List[dict] = []
    original_index = 0
    total_val_count = 0
    total_val_mismatches = 0
    with torch.no_grad():
        for batch in val_loader:
            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                continue
            X, Y = batch[0], batch[1]
            if not hasattr(X, "detach"):
                X = torch.as_tensor(X)
            if not hasattr(Y, "detach"):
                Y = torch.as_tensor(Y)
            X_cpu = X.detach().cpu()
            Y_cpu = Y.detach().cpu()

            logits = net(X_cpu.to(device))
            logits_np = logits.detach().cpu().numpy()
            if logits_np.ndim == 1:
                logits_np = logits_np.reshape(1, -1)
            preds_np, _probs_np = decode_predictions_np(logits_np)

            y_np = Y_cpu.numpy().astype(np.float32, copy=False)
            if y_np.ndim == 1:
                y_np = y_np.reshape(1, -1)
            expected = format_shm_labels(y_np, "E")
            actual = format_shm_labels(preds_np, "A")

            x_np = X_cpu.numpy()
            if x_np.ndim == 4 and x_np.shape[1] >= 4:
                binary = (x_np[:, 0] > 0.0).astype(int)
                nom_masks = x_np[:, 1] > 0.5
                has_nominal = True
            else:
                binary = (x_np[:, 0] > 0.5).astype(int)
                nom_masks = None
                has_nominal = False

            batch_len = int(binary.shape[0])
            total_val_count += batch_len
            for b in range(batch_len):
                pred_row = np.asarray(preds_np[b], dtype=np.float32)
                true_row = np.asarray(y_np[b], dtype=np.float32)
                matched = bool(np.array_equal(pred_row, true_row))
                if not matched:
                    total_val_mismatches += 1
                grid_list = binary[b].tolist()
                entry = {
                    "_order": original_index + b,
                    "binary_grid": grid_list,
                    "grid": grid_list,
                    "expected": str(expected[b]) if b < len(expected) else "",
                    "actual": str(actual[b]) if b < len(actual) else "",
                    "matched": matched,
                }
                if has_nominal and nom_masks is not None:
                    coords = np.argwhere(nom_masks[b])
                    if coords.size:
                        nominal_pos = (int(coords[0][0]), int(coords[0][1]))
                    else:
                        height, width = binary[b].shape
                        nominal_pos = (int(height // 2), int(width // 2))
                    entry["nominal_pos"] = nominal_pos
                entries.append(entry)
            original_index += batch_len

    entries.sort(key=lambda item: (bool(item["matched"]), int(item["_order"])))
    limit = int(max_items)
    selected = entries[:limit] if limit > 0 else []
    for item in selected:
        item.pop("_order", None)
    return selected, total_val_count, total_val_mismatches


def collect_validation_preview(
    net: Any,
    val_loader: Any,
    max_items: int = 25,
) -> List[dict]:
    """Collect validation predictions with mismatches sorted first.

    Works with both V2 ``(B, 4, H, W)`` loaders and V1 ``(B, 1, H, W)``
    loaders. Each returned dictionary contains the restored binary grid,
    optional V2 nominal position, expected ``E:`` label, actual ``A:``
    label, and a ``matched`` flag. Mismatched samples are ordered first
    by original dataset index so no misclassified sample is hidden behind
    a truncation cutoff when fewer than ``max_items`` errors exist.
    """
    if max_items <= 0:
        return []
    return summarize_validation_preview(
        net, val_loader, max_items=max_items)[0]


# ---------------------------------------------------------------------------
# Inference (Analyse Shmoo)
# ---------------------------------------------------------------------------

def run_batched_inference(plots: List[ShmooPlot], config: dict,
                          net: Any,
                          review_threshold: float = 0.75) -> List[AnalysisResult]:
    """Run batched CNN inference over normalized plots and apply ATE rules.

    Plots are bucketed by normalized grid shape so each forward pass only
    contains same-shaped tensors. Results are returned in the original order.
    Supports the torch-free :class:`NumpyShmooStripNet` engine and PyTorch
    V1/V2 modules (lazily importing torch only for the latter).
    """
    if not plots:
        return []
    is_numpy = isinstance(net, NumpyShmooStripNet)
    if is_numpy:
        device = None
        is_v2 = True
    else:
        torch = _require_torch("PyTorch model inference")
        device = next(net.parameters()).device
        net.eval()
        is_v2 = getattr(net, "in_channels", 1) == 4

    normalized: List[List[List[int]]] = []
    normalized_noms: List[Tuple[int, int]] = []
    buckets: dict = {}
    for idx, plot in enumerate(plots):
        grid, nom, _, _ = normalize_plot_orientation(plot, config)
        normalized.append(grid)
        normalized_noms.append(nom)
        shape = (len(grid), len(grid[0]) if grid else 0)
        buckets.setdefault(shape, []).append(idx)

    results: List[Optional[AnalysisResult]] = [None] * len(plots)
    for shape, indices in buckets.items():
        height, width = shape
        if height == 0 or width == 0:
            for idx in indices:
                plot = plots[idx]
                metrics = compute_ate_metrics(plot, config)
                pred_row = [0, 0, 0, 0, 0, 0]
                prob_row = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
                cnn_label = format_shm_labels(
                    np.array([pred_row], dtype=float), 'A')[0]
                decision, confidence, reason = reconcile_decision(
                    pred_row, prob_row, metrics,
                    review_threshold=review_threshold)
                results[idx] = AnalysisResult(
                    plot=plot,
                    cnn_preds=pred_row,
                    cnn_probs=prob_row,
                    cnn_label=cnn_label,
                    decision=decision,
                    confidence=confidence,
                    decision_reason=reason,
                    metrics=metrics,
                )
            continue

        if is_v2:
            batch_np = np.stack([
                build_4ch_array(normalized[i], normalized_noms[i])
                for i in indices
            ]).astype(np.float32)
        else:
            batch_np = np.asarray(
                [normalized[i] for i in indices], dtype=np.float32)

        if is_numpy:
            logits_np = net(batch_np)
        else:
            if is_v2:
                batch = torch.from_numpy(batch_np).to(device)
            else:
                batch = torch.from_numpy(batch_np).unsqueeze(1).to(device)
            with torch.no_grad():
                logits = net(batch)
            logits_np = logits.detach().cpu().numpy()

        preds_np, probs_np = decode_predictions_np(logits_np)
        for k, idx in enumerate(indices):
            plot = plots[idx]
            cnn_label = format_shm_labels(preds_np[k:k + 1], 'A')[0]
            metrics = compute_ate_metrics(plot, config)
            pred_row = [int(v) for v in preds_np[k]]
            prob_row = [float(v) for v in probs_np[k]]
            decision, confidence, reason = reconcile_decision(
                pred_row, prob_row, metrics,
                review_threshold=review_threshold)
            results[idx] = AnalysisResult(
                plot=plot,
                cnn_preds=pred_row,
                cnn_probs=prob_row,
                cnn_label=cnn_label,
                decision=decision,
                confidence=confidence,
                decision_reason=reason,
                metrics=metrics,
            )
    return [res for res in results if res is not None]


def analyse_shmoo(log_path: str, config: dict,
                  model_path: Optional[str] = None,
                  parallel_gap: str = 'Disable',
                  logger: Callable = print,
                  cleanup_csv: bool = False,
                  model: Optional[Any] = None,
                  review_threshold: float = 0.75) -> str:
    """Full shmoo analysis pipeline: txt+json → xlsx report.

    Args:
        log_path: Path to the shmoo log file (.txt).
        config: Parsed JSON config dictionary.
        model_path: Path to the trained model weights. When omitted, the
            bundled state_dict_v2.npz is preferred (pure-NumPy, no torch);
            an explicit .pth path lazily uses PyTorch.
        parallel_gap: 'Disable', '15', or '25'.
        logger: Logging function.
        cleanup_csv: Retained for backward compatibility (no intermediate CSV
            is written by the in-memory pipeline).
        model: Optional pre-loaded model to reuse for inference.
        review_threshold: Confidence threshold below which predictions are
            escalated to Review.

    Returns:
        Path to the generated XLSX report.
    """
    plots, sites_list = parse_shm_log(log_path, config, logger=logger)
    logger(f"Parsed {len(plots)} shmoo plot(s).")

    if model is not None:
        net = model
    else:
        resolved_model = model_path or resolve_default_model_path()
        net, arch = load_inference_model(resolved_model)
        logger(f"Loaded {arch} model from {resolved_model}")

    results = run_batched_inference(
        plots, config, net, review_threshold=review_threshold)

    report_path = generate_analysis_report_xlsx(
        results, log_path, parallel_gap, sites_list, logger)

    logger("Finish analysis!")
    return report_path


# ---------------------------------------------------------------------------
# Eval (GUI-only caller)
# ---------------------------------------------------------------------------

# Hook class, to extract output of each layer
class LayerActivations:
    features = None

    def __init__(self, model, layer_num, backward=False):
        if not backward:
            self.hook = model[layer_num][1].register_forward_hook(self.hook_fn)
        else:
            self.hook = model[layer_num][1].register_backward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        self.features = output

    def remove(self):
        self.hook.remove()


def eval_model(csv_file: str, model_path: str = './state_dict.pth',
               shmoo_index: int = 5, channel_index: int = 0,
               logger: Callable = print):
    """Load model, run inference on one shmoo, extract layer activations.

    Used by GUI for CNN layer feature visualization.

    Args:
        csv_file: Path to intermediate shmoo CSV.
        model_path: Path to model weights.
        shmoo_index: Index of the shmoo to evaluate.
        channel_index: CNN layer index to extract activations from.
        logger: Logging function.

    Returns:
        Tuple of (activations_tensor, channel_count_list).
    """
    torch = _require_torch("Model evaluation")
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    net = _load_alexnet(model_path, device)

    shmoo_body, shmoo_title, shmoo_dict = read_shmoo_csv(csv_file)
    test_iter, raw_dict = convert_shm_to_tensor(
        csv_file, -1, shmoo_body[shmoo_index],
        shmoo_title[shmoo_index], 'S')

    channel_count_list = [32, 16, 8, 4]

    conv_out = LayerActivations(list(net._modules.items()), channel_index)
    img, y = next(iter(test_iter))
    img = img.to(device)
    o = net(img)
    conv_out.remove()
    act = conv_out.features

    return act, channel_count_list


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def correlate_char_logs(file_paths: List[str], config: dict,
                        site_labels: str = '', gap: int = 25,
                        logger: Callable = print,
                        output_dir: Optional[str] = None) -> str:
    """Generate site-to-site CHAR log comparison XLSX report.

    Args:
        file_paths: List of shmoo log file paths.
        config: Parsed JSON config dictionary.
        site_labels: Semicolon-separated site labels per file (e.g. '0,1;0,2').
        gap: Column gap between sites in XLSX.
        logger: Logging function.
        output_dir: Optional directory for the generated report.

    Returns:
        Path to the generated correlation XLSX report.
    """
    TER_keyword = getKeyWordFromSettingFile(config)
    joined_paths = ";".join(file_paths)
    report_path = getDatalogInfo(
        TER_keyword, joined_paths, site_labels, gap, output_dir=output_dir)
    logger(f"Correlation report generated: {report_path}")
    return report_path
