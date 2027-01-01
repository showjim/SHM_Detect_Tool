# -*- coding: utf-8 -*-
"""
SHM Detect Tool — Command Line Interface

Usage:
    shm-detect train    --dataset custom_SHM_data.csv --output state_dict_v2.pth
    shm-detect analyse  --file shmoo.txt --config config.json
    shm-detect correlate --files f1.txt f2.txt --config config.json
    shm-detect export   --input state_dict_v2.pth --output state_dict_v2.npz
    shm-detect gui
"""

import argparse
import importlib.util
import json
import sys
import os

from shm_detect_tool import __version__
from shm_detect_tool import backend as shm_backend

# Bundled default paths
BUNDLE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_NPZ = os.path.join(BUNDLE_DIR, 'state_dict_v2.npz')
DEFAULT_MODEL_V2 = os.path.join(BUNDLE_DIR, 'state_dict_v2.pth')
DEFAULT_MODEL_V1 = os.path.join(BUNDLE_DIR, 'state_dict.pth')
DEFAULT_MODEL = (
    DEFAULT_MODEL_NPZ if os.path.exists(DEFAULT_MODEL_NPZ)
    else DEFAULT_MODEL_V2 if os.path.exists(DEFAULT_MODEL_V2)
    else DEFAULT_MODEL_V1
)
DEFAULT_CONFIG = os.path.join(BUNDLE_DIR, 'SHM_keywords_setting.json')


def _populate_training_summary_figure(
    fig,
    history,
    val_items,
    arch: str,
    val_total=None,
    val_mismatches=None,
):
    """Draw loss/accuracy curves (top) and E: vs A: Shmoo grid (bottom)."""
    import numpy as np
    from matplotlib.colors import ListedColormap

    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.8], hspace=0.32)
    top = outer[0].subgridspec(1, 2, wspace=0.22)
    ax_loss = fig.add_subplot(top[0, 0])
    ax_acc = fig.add_subplot(top[0, 1])
    ax_loss.set_title("Train Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.02)
    ax_acc.grid(True, alpha=0.3)

    history = list(history or [])
    if history:
        epochs_x = [
            int(h.get("epoch", idx + 1)) for idx, h in enumerate(history)
        ]
        ax_loss.plot(
            epochs_x,
            [float(h.get("loss", 0.0)) for h in history],
            marker="o",
            color="#2563eb",
            label="Train Loss",
        )
        ax_acc.plot(
            epochs_x,
            [float(h.get("val_exact", 0.0)) for h in history],
            marker="o",
            color="#16a34a",
            label="Val Exact",
        )
        ax_acc.plot(
            epochs_x,
            [float(h.get("val_pf", 0.0)) for h in history],
            marker="s",
            color="#2563eb",
            label="Val P/F",
        )
        if str(arch).lower() == "v2":
            ax_acc.plot(
                epochs_x,
                [float(h.get("val_ms_exact", 0.0)) for h in history],
                marker="^",
                color="#d97706",
                label="Val Multi-Scale Exact",
            )
        else:
            ax_acc.plot(
                epochs_x,
                [float(h.get("train_exact", 0.0)) for h in history],
                marker="^",
                color="#d97706",
                label="Train Exact",
            )
        best_item = None
        for item in history:
            if item.get("is_best"):
                best_item = item
        if best_item is None:
            best_item = max(
                history,
                key=lambda h: (
                    float(h.get("val_exact", 0.0)),
                    float(h.get("val_pf", 0.0)),
                ),
            )
        best_epoch = int(best_item.get("epoch", 0))
        ax_acc.plot(
            [best_epoch],
            [float(best_item.get("val_exact", 0.0))],
            marker="*",
            markersize=14,
            color="#eab308",
            markeredgecolor="#111827",
            linestyle="none",
            label=f"Best epoch {best_epoch}",
        )
        ax_loss.legend(loc="best", fontsize=8)
        ax_acc.legend(loc="best", fontsize=8)

    selected = list(val_items or [])[:25]
    bottom = outer[1].subgridspec(5, 5, wspace=0.18, hspace=0.48)
    cmap = ListedColormap(["#e74c3c", "#2ecc71"])
    for idx in range(25):
        ax = fig.add_subplot(bottom[idx // 5, idx % 5])
        if idx >= len(selected):
            ax.set_visible(False)
            continue
        item = selected[idx]
        grid = np.asarray(
            item.get("binary_grid", item.get("grid", [])), dtype=float
        )
        if grid.size and grid.ndim == 2:
            ax.imshow(
                grid,
                cmap=cmap,
                vmin=0,
                vmax=1,
                aspect="auto",
                interpolation="nearest",
            )
        matched = bool(item.get("matched", True))
        color = "#1e293b" if matched else "#c0392b"
        ax.set_title(
            f"{item.get('expected', '')}\n{item.get('actual', '')}",
            fontsize=7,
            color=color,
            fontweight="normal" if matched else "bold",
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.0 if not matched else 0.6)
        nominal_pos = item.get("nominal_pos")
        if nominal_pos is not None and grid.size and grid.ndim == 2:
            try:
                nom_r, nom_c = int(nominal_pos[0]), int(nominal_pos[1])
                if (0 <= nom_r < grid.shape[0]
                        and 0 <= nom_c < grid.shape[1]):
                    ax.plot(
                        [nom_c],
                        [nom_r],
                        marker="*",
                        markersize=7,
                        color="white",
                        markeredgecolor="black",
                        markeredgewidth=0.6,
                        linestyle="none",
                        zorder=5,
                    )
            except (TypeError, ValueError, IndexError):
                pass
        ax.set_xticks([])
        ax.set_yticks([])

    shown = len(selected)
    matched_shown = sum(
        1 for item in selected if bool(item.get("matched", True))
    )
    if isinstance(val_total, int) and val_total > 0:
        total_for_title = val_total
        mismatch_for_title = (
            val_mismatches
            if isinstance(val_mismatches, int)
            else shown - matched_shown
        )
        matched_for_title = max(0, total_for_title - mismatch_for_title)
    else:
        total_for_title = shown
        mismatch_for_title = (
            val_mismatches
            if isinstance(val_mismatches, int)
            else shown - matched_shown
        )
        matched_for_title = matched_shown
    fig.suptitle(
        f"Training Summary ({str(arch).upper()}) — "
        f"Matched {matched_for_title}/{total_for_title} "
        f"(Mismatches: {mismatch_for_title} shown first)",
        fontsize=13,
        y=0.985,
    )
    try:
        fig.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.03)
    except Exception:
        pass


def _render_training_summary(
    history,
    val_items,
    arch: str,
    output_path=None,
    show: bool = False,
    val_total=None,
    val_mismatches=None,
):
    """Render/save the CLI training summary (headless-safe when not showing)."""
    if show:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(15.0, 14.0))
        _populate_training_summary_figure(
            fig,
            history,
            val_items,
            arch,
            val_total=val_total,
            val_mismatches=val_mismatches,
        )
        if output_path:
            out_dir = os.path.dirname(os.path.abspath(output_path))
            os.makedirs(out_dir, exist_ok=True)
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
            print(f"Training summary plot saved to {output_path}")
        plt.show()
        return

    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(15.0, 14.0), dpi=200)
    FigureCanvasAgg(fig)
    _populate_training_summary_figure(
        fig,
        history,
        val_items,
        arch,
        val_total=val_total,
        val_mismatches=val_mismatches,
    )
    if output_path:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        print(f"Training summary plot saved to {output_path}")
    try:
        fig.clear()
    except Exception:
        pass


def cmd_train(args):
    """Handle the 'train' subcommand."""
    try:
        epochs = args.epochs
        if epochs is None:
            epochs = 80 if args.arch == "v2" else 60
        lr = args.lr
        if lr is None:
            lr = 2e-3 if args.arch == "v2" else 0.0014
        batch_size = args.batch_size
        if batch_size is None:
            batch_size = 64 if args.arch == "v2" else 100
        output_path = args.output
        if output_path is None:
            output_path = (
                './state_dict_v2.pth' if args.arch == 'v2'
                else './state_dict.pth'
            )
        plot_out = getattr(args, "plot_out", None)
        show_plot = bool(getattr(args, "plot", False))
        want_plot = bool(show_plot or plot_out)
        if want_plot:
            try:
                has_matplotlib = (
                    importlib.util.find_spec("matplotlib") is not None
                )
            except Exception:
                has_matplotlib = False
            if not has_matplotlib:
                print(
                    "Error: training visualization requires matplotlib. "
                    "Install optional visualization support with: "
                    "pip install 'shm-detect-tool[viz]'",
                    file=sys.stderr,
                )
                sys.exit(1)
        print(
            f"Training with dataset: {args.dataset} "
            f"(arch={args.arch}, epochs={epochs}, lr={lr}, "
            f"batch_size={batch_size})"
        )
        plot_history = []
        train_kwargs = {
            "dataset_path": args.dataset,
            "output_path": output_path,
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "arch": args.arch,
        }
        if want_plot:
            train_kwargs["epoch_callback"] = plot_history.append
        net, test_iter = shm_backend.train_model(**train_kwargs)
        if want_plot:
            if net is not None and test_iter is not None:
                (
                    val_items,
                    total_val,
                    n_mismatch,
                ) = shm_backend.summarize_validation_preview(
                    net, test_iter, max_items=25
                )
            else:
                val_items = []
                total_val = 0
                n_mismatch = 0
            _render_training_summary(
                plot_history,
                val_items,
                args.arch,
                output_path=plot_out,
                show=show_plot,
                val_total=total_val,
                val_mismatches=n_mismatch,
            )
        print(f"Training complete. Model saved to: {output_path}")
    except FileNotFoundError as e:
        print(f"Error: training dataset not found — {e}", file=sys.stderr)
        sys.exit(1)
    except ImportError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error during training: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_analyse(args):
    """Handle the 'analyse' subcommand."""
    try:
        with open(args.config, 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"Error: config file not found — {args.config}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in config file — {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Analysing shmoo log: {args.file}")
    print(f"Using config: {args.config}")
    print(f"Using model: {args.model}")
    if args.gap != 'Disable':
        print(f"Parallel plot gap: {args.gap}")

    try:
        report_path = shm_backend.analyse_shmoo(
            log_path=args.file,
            config=config,
            model_path=args.model,
            parallel_gap=args.gap,
            cleanup_csv=True,
            review_threshold=args.review_threshold,
        )
        print(f"Report generated: {report_path}")
    except FileNotFoundError as e:
        print(f"Error: file not found — {e}", file=sys.stderr)
        sys.exit(1)
    except ImportError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error during analysis: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_correlate(args):
    """Handle the 'correlate' subcommand."""
    try:
        with open(args.config, 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"Error: config file not found — {args.config}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in config file — {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Correlating files: {args.files}")
    print(f"Sites: {args.sites if args.sites else '(all)'}")
    print(f"Column gap: {args.gap}")

    try:
        report_path = shm_backend.correlate_char_logs(
            file_paths=args.files,
            config=config,
            site_labels=args.sites,
            gap=args.gap,
        )
        print(f"Correlation report generated: {report_path}")
    except Exception as e:
        print(f"Error during correlation: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_export(args):
    """Handle the 'export' subcommand (Conv+BN fold V2 .pth -> .npz)."""
    try:
        shm_backend._require_torch("NPZ model export")
        from shm_detect_tool.net.export_npz import export_v2_checkpoint_to_npz
        out_path, stats = export_v2_checkpoint_to_npz(
            args.input,
            args.output,
            verify=True,
            atol=args.atol,
        )
        print(
            f"Exported fused V2 model to {out_path} "
            f"(max_logit_diff={stats['max_logit_abs_diff']:.2e}, "
            f"max_prob_diff={stats['max_prob_abs_diff']:.2e})"
        )
    except ImportError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"Error: checkpoint not found — {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error during export: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_gui(args):
    """Handle the 'gui' subcommand (launch stdlib tkinter desktop app)."""
    try:
        from shm_detect_tool.gui import main as gui_main
        gui_main()
    except Exception as e:
        print(f"Error launching GUI: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        prog='shm-detect',
        description='SHM Detect Tool — Shmoo log analysis CLI',
    )
    parser.add_argument("--version", "-V", action="version",
                        version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    subparsers.required = True

    # --- train ---
    p_train = subparsers.add_parser('train', help='Train the CNN model')
    p_train.add_argument('--dataset', default='custom_SHM_data.csv',
                         help='Path to training CSV dataset (default: custom_SHM_data.csv)')
    p_train.add_argument('--output', default=None,
                         help='Output model path (default: ./state_dict_{v2|v1}.pth)')
    p_train.add_argument('--epochs', type=int, default=None,
                         help='Number of training epochs (default: 80 for v2, 60 for v1)')
    p_train.add_argument('--lr', type=float, default=None,
                         help='Learning rate (default: 2e-3 for v2, 0.0014 for v1)')
    p_train.add_argument('--batch-size', type=int, default=None,
                         help='Batch size (default: 64 for v2, 100 for v1)')
    p_train.add_argument('--arch', choices=['v2', 'v1'], default='v2',
                         help='Model architecture (default: v2)')
    p_train.add_argument('--plot', action='store_true',
                         help='Show training curves and validation Shmoo grid after training (requires [viz])')
    p_train.add_argument('--plot-out', default=None, metavar='PATH',
                         help='Save training summary and validation Shmoo grid to a high-resolution PNG/PDF (requires [viz])')
    p_train.set_defaults(func=cmd_train)

    # --- analyse ---
    p_analyse = subparsers.add_parser('analyse', help='Analyse shmoo log and generate XLSX report')
    p_analyse.add_argument('--file', required=True,
                           help='Path to shmoo log file (.txt)')
    p_analyse.add_argument('--config', default=DEFAULT_CONFIG,
                           help='Path to JSON config file (default: bundled S2S config)')
    p_analyse.add_argument('--model', default=DEFAULT_MODEL,
                           help='Path to model weights (default: bundled model)')
    p_analyse.add_argument('--gap', default='Disable',
                           choices=['Disable', '15', '25'],
                           help='Parallel plot column gap (default: Disable)')
    p_analyse.add_argument('--review-threshold', type=float, default=0.75,
                           help='Confidence threshold below which predictions are flagged as Review (default: 0.75)')
    p_analyse.set_defaults(func=cmd_analyse)

    # --- correlate ---
    p_corr = subparsers.add_parser('correlate', help='Generate CHAR log correlation report')
    p_corr.add_argument('--files', nargs='+', required=True,
                        help='Shmoo log files to correlate')
    p_corr.add_argument('--config', default=DEFAULT_CONFIG,
                        help='Path to JSON config file (default: bundled S2S config)')
    p_corr.add_argument('--sites', default='',
                        help='Site labels per file, semicolon-separated (e.g. "0,1;0,2")')
    p_corr.add_argument('--gap', type=int, default=25,
                        help='Column gap between sites in XLSX (default: 25)')
    p_corr.set_defaults(func=cmd_correlate)

    # --- export ---
    p_export = subparsers.add_parser(
        'export',
        help='Fold a V2 .pth checkpoint (Conv+BN) into a pure-NumPy .npz')
    p_export.add_argument('--input', required=True,
                          help='Input V2 .pth checkpoint')
    p_export.add_argument('--output', default=None,
                          help='Output .npz path (default: <input_stem>.npz)')
    p_export.add_argument('--atol', type=float, default=1e-5,
                          help='Parity check atol (default: 1e-5)')
    p_export.set_defaults(func=cmd_export)

    # --- gui ---
    p_gui = subparsers.add_parser(
        'gui',
        help='Launch the lightweight tkinter/ttk desktop GUI',
    )
    p_gui.set_defaults(func=cmd_gui)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
