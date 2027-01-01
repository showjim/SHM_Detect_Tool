# -*- coding: utf-8 -*-
"""Zero-dependency, multithreaded desktop GUI for SHM Detect Tool.

Built entirely on Python's standard-library ``tkinter`` / ``ttk`` widgets.
Long-running work (log parsing, inference, correlation, training, import and
export) runs on background daemon threads; worker threads never touch Tk
widgets directly and only communicate with the UI thread through a thread-safe
``queue.Queue`` consumed by a periodic ``root.after`` poller.

The module deliberately avoids importing ``tkinter`` at import time so that
pure input-validation helpers remain usable (and testable) in headless
environments without ``_tkinter`` or a display server. Optional visualization
(``matplotlib``) is lazily imported on the main thread only when the user
requests a Shmoo matrix preview.
"""

import importlib.util
import json
import os
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from shm_detect_tool import __version__
from shm_detect_tool import backend as shm_backend
from shm_detect_tool.parser import parse_shm_log

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "SHM_keywords_setting.json"
)


# ---------------------------------------------------------------------------
# Pure-Python input validation (no tkinter / DISPLAY dependency)
# ---------------------------------------------------------------------------

def load_json_config(config_path: str) -> dict:
    """Load a JSON keyword config, falling back to the bundled default."""
    path = (config_path or "").strip() or DEFAULT_CONFIG_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(f"JSON config file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON config: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid JSON config: expected a JSON object in {path}"
        )
    return data


def validate_analyse_inputs(
    log_path: str,
    config_path: str,
    model_path: str,
    gap: str,
    review_threshold_raw: str,
) -> Tuple[str, dict, str, str, float]:
    """Validate inputs for the Analyse Shmoo tab."""
    resolved_log = (log_path or "").strip()
    if not resolved_log:
        raise ValueError("Please select a shmoo log file (.txt).")
    if not os.path.isfile(resolved_log):
        raise FileNotFoundError(f"Shmoo log file not found: {resolved_log}")

    config = load_json_config(config_path)

    resolved_model = (
        (model_path or "").strip() or shm_backend.resolve_default_model_path()
    )
    if not os.path.isfile(resolved_model):
        raise FileNotFoundError(f"Model file not found: {resolved_model}")

    resolved_gap = str(gap).strip() if gap is not None else ""
    if resolved_gap not in ("Disable", "15", "25"):
        raise ValueError("Parallel gap must be one of: Disable, 15, 25.")

    raw_threshold = "" if review_threshold_raw is None else str(review_threshold_raw).strip()
    try:
        threshold = float(raw_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Review threshold must be a number in (0, 1]: {review_threshold_raw!r}"
        ) from exc
    if not (0.0 < threshold <= 1.0):
        raise ValueError(
            f"Review threshold must be in (0, 1]: {threshold}"
        )

    return resolved_log, config, resolved_model, resolved_gap, threshold


def validate_correlate_inputs(
    file_paths: Sequence[str],
    config_path: str,
    site_labels: str,
    gap_raw: str,
) -> Tuple[List[str], dict, str, int]:
    """Validate inputs for the CHAR Correlation tab."""
    if isinstance(file_paths, str):
        raw_paths: Sequence[str] = [file_paths]
    else:
        raw_paths = list(file_paths or [])
    resolved_files = [str(p).strip() for p in raw_paths if str(p).strip()]
    if not resolved_files:
        raise ValueError(
            "Please add at least one .txt shmoo log file to correlate."
        )
    for path in resolved_files:
        if not path.lower().endswith(".txt"):
            raise ValueError(f"CHAR correlation requires .txt log files: {path}")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Shmoo log file not found: {path}")

    config = load_json_config(config_path)

    resolved_sites = (site_labels or "").strip()

    raw_gap = "" if gap_raw is None else str(gap_raw).strip()
    try:
        resolved_gap = int(raw_gap)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Column gap must be a positive integer: {gap_raw!r}"
        ) from exc
    if resolved_gap <= 0:
        raise ValueError(
            f"Column gap must be a positive integer: {resolved_gap}"
        )

    return resolved_files, config, resolved_sites, resolved_gap


def validate_convert_inputs(log_path: str, config_path: str) -> Tuple[str, dict]:
    """Validate inputs for the Convert Shmoo to CSV utility."""
    resolved_log = (log_path or "").strip()
    if not resolved_log:
        raise ValueError("Please select a shmoo log file (.txt).")
    if not os.path.isfile(resolved_log):
        raise FileNotFoundError(f"Shmoo log file not found: {resolved_log}")
    config = load_json_config(config_path)
    return resolved_log, config


def validate_train_inputs(
    dataset_path: str,
    output_path: str,
    arch: str,
    epochs_raw: str,
) -> Tuple[str, str, str, int]:
    """Validate inputs for the Train Model utility."""
    resolved_dataset = (dataset_path or "").strip()
    if not resolved_dataset:
        raise ValueError("Please select a training dataset CSV file.")
    if not os.path.isfile(resolved_dataset):
        raise FileNotFoundError(
            f"Training dataset not found: {resolved_dataset}"
        )

    resolved_arch = (arch or "").strip()
    if resolved_arch not in ("v2", "v1"):
        raise ValueError("Architecture must be 'v2' or 'v1'.")

    raw_epochs = "" if epochs_raw is None else str(epochs_raw).strip()
    try:
        epochs = int(raw_epochs)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Epochs must be an integer >= 1: {epochs_raw!r}"
        ) from exc
    if epochs < 1:
        raise ValueError(f"Epochs must be an integer >= 1: {epochs}")

    resolved_output = (output_path or "").strip()
    if not resolved_output:
        resolved_output = (
            "./state_dict_v2.pth" if resolved_arch == "v2" else "./state_dict.pth"
        )

    return resolved_dataset, resolved_output, resolved_arch, epochs


def validate_export_inputs(
    input_pth: str,
    output_npz: str,
) -> Tuple[str, Optional[str]]:
    """Validate inputs for the V2 .pth -> .npz export utility."""
    resolved_input = (input_pth or "").strip()
    if not resolved_input:
        raise ValueError("Please select a V2 .pth checkpoint to export.")
    if not os.path.isfile(resolved_input):
        raise FileNotFoundError(f"Input checkpoint not found: {resolved_input}")
    resolved_output = (output_npz or "").strip() or None
    return resolved_input, resolved_output


# ---------------------------------------------------------------------------
# Dialog adapters (injectable to keep automated tests non-blocking)
# ---------------------------------------------------------------------------

class DialogAdapter:
    def info(self, title: str, message: str) -> None: ...
    def warning(self, title: str, message: str) -> None: ...
    def error(self, title: str, message: str) -> None: ...


class TkMessageBoxAdapter(DialogAdapter):
    def info(self, title: str, message: str) -> None:
        from tkinter import messagebox
        messagebox.showinfo(title, message)

    def warning(self, title: str, message: str) -> None:
        from tkinter import messagebox
        messagebox.showwarning(title, message)

    def error(self, title: str, message: str) -> None:
        from tkinter import messagebox
        messagebox.showerror(title, message)


class RecordingDialogAdapter(DialogAdapter):
    """Non-blocking dialog recorder used by automated pytest suites."""

    def __init__(self) -> None:
        self.records: List[Tuple[str, str, str]] = []

    def info(self, title: str, message: str) -> None:
        self.records.append(("info", title, message))

    def warning(self, title: str, message: str) -> None:
        self.records.append(("warning", title, message))

    def error(self, title: str, message: str) -> None:
        self.records.append(("error", title, message))


# ---------------------------------------------------------------------------
# Optional tkinter loading
# ---------------------------------------------------------------------------

def ensure_tkinter():
    """Import tkinter modules or raise an actionable RuntimeError."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk
        return tk, ttk, filedialog, messagebox, scrolledtext
    except ImportError as exc:
        raise RuntimeError(
            "Desktop GUI requires Python's built-in 'tkinter' module. "
            "On Debian/Ubuntu: sudo apt-get install python3-tk | "
            "On Fedora/RHEL: sudo dnf install python3-tkinter | "
            "On macOS (Homebrew): brew install python-tk"
        ) from exc


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class ShmDetectApp:
    """Multithreaded tkinter/ttk desktop application for SHM Detect Tool."""

    def __init__(self, root: Any, dialog_handler: Optional[DialogAdapter] = None):
        self._tk, self._ttk, self._filedialog, self._messagebox, self._scrolledtext = (
            ensure_tkinter()
        )
        tk = self._tk
        ttk = self._ttk

        self.root = root
        self.dialog: DialogAdapter = (
            dialog_handler if dialog_handler is not None else TkMessageBoxAdapter()
        )
        self.root.title(f"SHM Detect Tool v{__version__}")
        try:
            self.root.geometry("1020x760")
            self.root.minsize(860, 620)
        except Exception:
            pass
        try:
            self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        except Exception:
            pass

        # --- Shared configuration and state ---------------------------------
        self.config_path_var = tk.StringVar(master=self.root, value=DEFAULT_CONFIG_PATH)

        # Tab 1: Analyse Shmoo
        self.analyse_log_var = tk.StringVar(master=self.root, value="")
        self.analyse_model_var = tk.StringVar(
            master=self.root, value=shm_backend.resolve_default_model_path()
        )
        self.analyse_gap_var = tk.StringVar(master=self.root, value="Disable")
        self.review_threshold_var = tk.StringVar(master=self.root, value="0.75")
        self.preview_plot_var = tk.BooleanVar(master=self.root, value=False)
        self.last_report_var = tk.StringVar(master=self.root, value="")

        # Tab 2: CHAR Correlation
        self.corr_files: List[str] = []
        self.corr_sites_var = tk.StringVar(master=self.root, value="")
        self.corr_gap_var = tk.StringVar(master=self.root, value="25")

        # Tab 3: Utilities & Training
        self.convert_log_var = tk.StringVar(master=self.root, value="")

        self.train_dataset_var = tk.StringVar(
            master=self.root, value="custom_SHM_data.csv"
        )
        self.train_arch_var = tk.StringVar(master=self.root, value="v2")
        self.train_epochs_var = tk.StringVar(master=self.root, value="80")
        self.train_output_var = tk.StringVar(
            master=self.root, value="./state_dict_v2.pth"
        )
        self._last_arch = "v2"
        self.train_arch_var.trace_add("write", self._on_train_arch_changed)
        try:
            _has_matplotlib = (
                importlib.util.find_spec("matplotlib") is not None
            )
        except Exception:
            _has_matplotlib = False
        self.train_preview_var = tk.BooleanVar(
            master=self.root, value=_has_matplotlib
        )

        self.export_input_var = tk.StringVar(master=self.root, value="")
        self.export_output_var = tk.StringVar(master=self.root, value="")

        # Busy state / progress / queue
        self.is_busy: bool = False
        self.status_var = tk.StringVar(master=self.root, value="Ready")
        self._action_buttons: List[Any] = []
        self._msg_queue: queue.Queue = queue.Queue()
        self._after_id: Optional[str] = None
        self._task_started_at: float = 0.0
        self._current_task: str = ""
        self._preview_windows: List[Any] = []
        self._live_train_state: Optional[dict] = None
        self._validation_grid_state: Optional[dict] = None

        self._build_ui()
        self._after_id = self.root.after(50, self._poll_queue)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        tk = self._tk
        ttk = self._ttk

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=3)
        main.rowconfigure(4, weight=1)

        # Global JSON config selector
        config_frame = ttk.Frame(main)
        config_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        config_frame.columnconfigure(1, weight=1)
        ttk.Label(config_frame, text="JSON Config:").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        ttk.Entry(config_frame, textvariable=self.config_path_var).grid(
            row=0, column=1, sticky="ew"
        )
        ttk.Button(
            config_frame,
            text="Browse...",
            command=lambda: self._browse_file(
                self.config_path_var,
                "Select JSON Keywords Config",
                [("JSON config", "*.json"), ("All files", "*.*")],
            ),
        ).grid(row=0, column=2, padx=(6, 0))

        # Notebook with three workflow tabs
        self.notebook = ttk.Notebook(main)
        self.notebook.grid(row=1, column=0, sticky="nsew")

        self.analyse_tab = ttk.Frame(self.notebook, padding=12)
        self.corr_tab = ttk.Frame(self.notebook, padding=12)
        self.util_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.analyse_tab, text="Analyse Shmoo")
        self.notebook.add(self.corr_tab, text="CHAR Correlation")
        self.notebook.add(self.util_tab, text="Utilities & Training")

        self._build_analyse_tab()
        self._build_correlate_tab()
        self._build_utilities_tab()

        # Progress + status bar
        status_frame = ttk.Frame(main)
        status_frame.grid(row=2, column=0, sticky="ew", pady=(8, 4))
        status_frame.columnconfigure(1, weight=1)
        self.progressbar = ttk.Progressbar(
            status_frame, mode="indeterminate", length=200
        )
        self.progressbar.grid(row=0, column=0, padx=(0, 10))
        ttk.Label(status_frame, textvariable=self.status_var, anchor="w").grid(
            row=0, column=1, sticky="ew"
        )

        ttk.Label(main, text="Activity Log").grid(
            row=3, column=0, sticky="w", pady=(2, 2)
        )
        self.log_text = self._scrolledtext.ScrolledText(
            main, height=10, state="disabled", wrap="word"
        )
        self.log_text.grid(row=4, column=0, sticky="nsew")

    def _build_analyse_tab(self) -> None:
        ttk = self._ttk
        tab = self.analyse_tab
        tab.columnconfigure(1, weight=1)

        ttk.Label(tab, text="Shmoo Log (.txt):").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(tab, textvariable=self.analyse_log_var).grid(
            row=0, column=1, sticky="ew", pady=4
        )
        ttk.Button(
            tab,
            text="Browse...",
            command=lambda: self._browse_file(
                self.analyse_log_var,
                "Select Shmoo Log File",
                [("Shmoo log", "*.txt"), ("All files", "*.*")],
            ),
        ).grid(row=0, column=2, padx=(8, 0), pady=4)

        ttk.Label(tab, text="Model Weights:").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(tab, textvariable=self.analyse_model_var).grid(
            row=1, column=1, sticky="ew", pady=4
        )
        ttk.Button(
            tab,
            text="Browse...",
            command=lambda: self._browse_file(
                self.analyse_model_var,
                "Select Model Weights",
                [("Model weights", "*.npz *.pth"), ("All files", "*.*")],
            ),
        ).grid(row=1, column=2, padx=(8, 0), pady=4)

        options = ttk.Frame(tab)
        options.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 6))
        ttk.Label(options, text="Parallel Gap:").pack(side="left")
        ttk.Combobox(
            options,
            textvariable=self.analyse_gap_var,
            values=("Disable", "15", "25"),
            state="readonly",
            width=8,
        ).pack(side="left", padx=(4, 14))
        ttk.Label(options, text="Review Threshold (0-1):").pack(side="left")
        ttk.Entry(
            options, textvariable=self.review_threshold_var, width=7
        ).pack(side="left", padx=(4, 14))
        ttk.Checkbutton(
            options,
            text="Preview Shmoo matrices (matplotlib)",
            variable=self.preview_plot_var,
        ).pack(side="left")

        self.analyse_button = ttk.Button(
            tab, text="Analyse Shmoo Log", command=self.run_analyse
        )
        self.analyse_button.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 8))
        self._action_buttons.append(self.analyse_button)

        ttk.Label(tab, text="Last Report:").grid(
            row=4, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(
            tab, textvariable=self.last_report_var, state="readonly"
        ).grid(row=4, column=1, columnspan=2, sticky="ew", pady=4)

    def _build_correlate_tab(self) -> None:
        tk = self._tk
        ttk = self._ttk
        tab = self.corr_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        ttk.Label(tab, text="CHAR Log Files (.txt):").grid(
            row=0, column=0, sticky="w", pady=(0, 4)
        )

        list_frame = ttk.Frame(tab)
        list_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 8))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        self.corr_listbox = tk.Listbox(
            list_frame, height=6, selectmode="extended", exportselection=False
        )
        self.corr_listbox.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(
            list_frame, orient="vertical", command=self.corr_listbox.yview
        )
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.corr_listbox.configure(yscrollcommand=scrollbar.set)

        list_buttons = ttk.Frame(tab)
        list_buttons.grid(row=2, column=0, sticky="w", pady=(0, 8))
        ttk.Button(
            list_buttons, text="Add Files...", command=self._add_corr_files
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            list_buttons, text="Remove Selected", command=self._remove_corr_files
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            list_buttons, text="Clear", command=self._clear_corr_files
        ).pack(side="left")

        options = ttk.Frame(tab)
        options.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        options.columnconfigure(1, weight=1)
        ttk.Label(options, text="Site Labels (e.g. 0,1;0,2):").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        ttk.Entry(options, textvariable=self.corr_sites_var).grid(
            row=0, column=1, sticky="ew", padx=(0, 14)
        )
        ttk.Label(options, text="Column Gap:").grid(row=0, column=2, sticky="w")
        ttk.Entry(options, textvariable=self.corr_gap_var, width=7).grid(
            row=0, column=3, padx=(6, 0)
        )

        self.correlate_button = ttk.Button(
            tab, text="Correlate CHAR Logs", command=self.run_correlate
        )
        self.correlate_button.grid(row=4, column=0, sticky="w", pady=(4, 0))
        self._action_buttons.append(self.correlate_button)

    def _build_utilities_tab(self) -> None:
        ttk = self._ttk
        tab = self.util_tab
        tab.columnconfigure(0, weight=1)

        # Group A: Convert Shmoo to CSV
        conv_frame = ttk.LabelFrame(tab, text="Convert Shmoo to CSV", padding=10)
        conv_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        conv_frame.columnconfigure(1, weight=1)
        ttk.Label(conv_frame, text="Shmoo Log (.txt):").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=3
        )
        ttk.Entry(conv_frame, textvariable=self.convert_log_var).grid(
            row=0, column=1, sticky="ew", pady=3
        )
        ttk.Button(
            conv_frame,
            text="Browse...",
            command=lambda: self._browse_file(
                self.convert_log_var,
                "Select Shmoo Log File",
                [("Shmoo log", "*.txt"), ("All files", "*.*")],
            ),
        ).grid(row=0, column=2, padx=(8, 0), pady=3)
        self.convert_button = ttk.Button(
            conv_frame, text="Convert to CSV", command=self.run_convert
        )
        self.convert_button.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self._action_buttons.append(self.convert_button)

        # Group B: Train Model
        train_frame = ttk.LabelFrame(
            tab, text="Train Model ([train] optional)", padding=10
        )
        train_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        train_frame.columnconfigure(1, weight=1)
        ttk.Label(train_frame, text="Dataset CSV:").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=3
        )
        ttk.Entry(train_frame, textvariable=self.train_dataset_var).grid(
            row=0, column=1, sticky="ew", pady=3
        )
        ttk.Button(
            train_frame,
            text="Browse...",
            command=lambda: self._browse_file(
                self.train_dataset_var,
                "Select Training Dataset CSV",
                [("CSV dataset", "*.csv"), ("All files", "*.*")],
            ),
        ).grid(row=0, column=2, padx=(8, 0), pady=3)

        train_opts = ttk.Frame(train_frame)
        train_opts.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        train_opts.columnconfigure(5, weight=1)
        ttk.Label(train_opts, text="Architecture:").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Combobox(
            train_opts,
            textvariable=self.train_arch_var,
            values=("v2", "v1"),
            state="readonly",
            width=6,
        ).grid(row=0, column=1, padx=(4, 14), sticky="w")
        ttk.Label(train_opts, text="Epochs:").grid(row=0, column=2, sticky="w")
        ttk.Entry(train_opts, textvariable=self.train_epochs_var, width=7).grid(
            row=0, column=3, padx=(4, 14), sticky="w"
        )
        ttk.Label(train_opts, text="Output Path:").grid(
            row=0, column=4, sticky="w"
        )
        ttk.Entry(train_opts, textvariable=self.train_output_var).grid(
            row=0, column=5, padx=(4, 0), sticky="ew"
        )

        self.train_preview_check = ttk.Checkbutton(
            train_frame,
            text="Live accuracy/loss curve & validation Shmoo grid (matplotlib)",
            variable=self.train_preview_var,
        )
        self.train_preview_check.grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(6, 0)
        )
        self.train_button = ttk.Button(
            train_frame, text="Train Model", command=self.run_train
        )
        self.train_button.grid(row=3, column=0, sticky="w", pady=(8, 0))
        self._action_buttons.append(self.train_button)

        # Group C: Export V2 checkpoint to NPZ
        export_frame = ttk.LabelFrame(
            tab, text="Export V2 Checkpoint (.pth -> .npz, [train] optional)",
            padding=10,
        )
        export_frame.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        export_frame.columnconfigure(1, weight=1)
        ttk.Label(export_frame, text="Input .pth:").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=3
        )
        ttk.Entry(export_frame, textvariable=self.export_input_var).grid(
            row=0, column=1, sticky="ew", pady=3
        )
        ttk.Button(
            export_frame,
            text="Browse...",
            command=lambda: self._browse_file(
                self.export_input_var,
                "Select V2 .pth Checkpoint",
                [("PyTorch checkpoint", "*.pth"), ("All files", "*.*")],
            ),
        ).grid(row=0, column=2, padx=(8, 0), pady=3)

        ttk.Label(export_frame, text="Output .npz (optional):").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=3
        )
        ttk.Entry(export_frame, textvariable=self.export_output_var).grid(
            row=1, column=1, sticky="ew", pady=3
        )
        ttk.Button(
            export_frame,
            text="Save As...",
            command=self._browse_export_output,
        ).grid(row=1, column=2, padx=(8, 0), pady=3)
        self.export_button = ttk.Button(
            export_frame, text="Export NPZ", command=self.run_export
        )
        self.export_button.grid(row=2, column=0, sticky="w", pady=(6, 0))
        self._action_buttons.append(self.export_button)

    # ------------------------------------------------------------------
    # Small UI helpers (main thread only)
    # ------------------------------------------------------------------

    def _on_train_arch_changed(self, *_args: Any) -> None:
        arch = self.train_arch_var.get()
        if arch == self._last_arch:
            return
        old_epochs = "80" if self._last_arch == "v2" else "60"
        old_output = (
            "./state_dict_v2.pth" if self._last_arch == "v2" else "./state_dict.pth"
        )
        new_epochs = "80" if arch == "v2" else "60"
        new_output = (
            "./state_dict_v2.pth" if arch == "v2" else "./state_dict.pth"
        )
        if self.train_epochs_var.get() == old_epochs:
            self.train_epochs_var.set(new_epochs)
        if self.train_output_var.get() == old_output:
            self.train_output_var.set(new_output)
        self._last_arch = arch

    def _browse_file(
        self,
        target_var: Any,
        title: str,
        filetypes: List[Tuple[str, str]],
    ) -> None:
        path = self._filedialog.askopenfilename(title=title, filetypes=filetypes)
        if path:
            target_var.set(path)

    def _browse_export_output(self) -> None:
        path = self._filedialog.asksaveasfilename(
            title="Select Output .npz Path",
            defaultextension=".npz",
            filetypes=[("NumPy NPZ", "*.npz"), ("All files", "*.*")],
        )
        if path:
            self.export_output_var.set(path)

    def _add_corr_files(self) -> None:
        paths = self._filedialog.askopenfilenames(
            title="Select CHAR Log Files",
            filetypes=[("Shmoo log", "*.txt"), ("All files", "*.*")],
        )
        for path in paths:
            if path and path not in self.corr_files:
                self.corr_files.append(path)
        self._refresh_corr_listbox()

    def _remove_corr_files(self) -> None:
        selected = set(self.corr_listbox.curselection())
        self.corr_files = [
            path for idx, path in enumerate(self.corr_files) if idx not in selected
        ]
        self._refresh_corr_listbox()

    def _clear_corr_files(self) -> None:
        self.corr_files = []
        self._refresh_corr_listbox()

    def _refresh_corr_listbox(self) -> None:
        self.corr_listbox.delete(0, "end")
        for path in self.corr_files:
            self.corr_listbox.insert("end", path)

    def _guard_preview_window(self, top: Any) -> None:
        """Keep preview Toplevels hidden when tests use a withdrawn root."""
        try:
            if str(self.root.state()) == "withdrawn":
                top.withdraw()
        except Exception:
            pass

    def _dispose_preview_entry(self, entry: Any) -> None:
        """Destroy a preview Toplevel and release canvas figure cycles on main thread."""
        if isinstance(entry, tuple):
            top = entry[0] if len(entry) > 0 else None
            canvas = entry[1] if len(entry) > 1 else None
            fig = entry[2] if len(entry) > 2 else None
        else:
            top, canvas, fig = entry, None, None
        if top is not None:
            try:
                top.destroy()
            except Exception:
                pass
        if canvas is not None:
            try:
                canvas.figure = None
            except Exception:
                pass
            try:
                canvas._tkphoto = None
            except Exception:
                pass
        if fig is not None:
            try:
                fig.canvas = None
            except Exception:
                pass

    def _register_preview_window(
        self,
        top: Any,
        canvas: Any,
        fig: Any,
        on_closed: Optional[Callable[[], None]] = None,
    ) -> None:
        """Track a preview Toplevel and dispose it as soon as it is closed."""
        entry = (top, canvas, fig)
        self._preview_windows.append(entry)

        def _handle_close() -> None:
            self._dispose_preview_entry(entry)
            self._preview_windows = [
                candidate for candidate in self._preview_windows
                if candidate is not entry
            ]
            if on_closed is not None:
                on_closed()

        try:
            top.protocol("WM_DELETE_WINDOW", _handle_close)
        except Exception:
            pass

    def _set_action_buttons_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for button in self._action_buttons:
            try:
                button.configure(state=state)
            except Exception:
                pass

    def _append_log(self, message: str) -> None:
        line = message if message.endswith("\n") else message + "\n"
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def get_log_text(self) -> str:
        return self.log_text.get("1.0", "end-1c")

    # ------------------------------------------------------------------
    # Background task orchestration (queue <-> main thread)
    # ------------------------------------------------------------------

    def _start_task(
        self,
        task_name: str,
        worker_fn: Callable[[Callable[[str], None]], dict],
    ) -> bool:
        if self.is_busy:
            return False

        self.is_busy = True
        self._current_task = task_name
        self._task_started_at = time.monotonic()
        self._set_action_buttons_enabled(False)
        try:
            self.progressbar.start(12)
        except Exception:
            pass
        self.status_var.set(f"Running: {task_name}...")
        self._append_log(
            f"[{time.strftime('%H:%M:%S')}] Starting: {task_name}"
        )

        msg_queue = self._msg_queue

        def _runner() -> None:
            log_cb = lambda msg: msg_queue.put(("log", str(msg)))
            try:
                payload = worker_fn(log_cb)
                if payload is None:
                    payload = {}
                msg_queue.put(("done", payload))
            except ImportError as exc:
                msg_queue.put((
                    "error",
                    ("Optional Dependency Required", str(exc), True),
                ))
            except Exception as exc:
                msg_queue.put((
                    "error",
                    (f"{task_name} Failed", str(exc), False),
                ))

        threading.Thread(
            target=_runner, daemon=True, name=f"shm-detect-{task_name}"
        ).start()
        return True

    def _finish_task(self) -> None:
        try:
            self.progressbar.stop()
        except Exception:
            pass
        self._set_action_buttons_enabled(True)
        self.is_busy = False

    def _window_alive(self) -> bool:
        try:
            return bool(self.root.winfo_exists())
        except Exception:
            return False

    def _poll_queue(self) -> None:
        try:
            while True:
                try:
                    kind, payload = self._msg_queue.get_nowait()
                except queue.Empty:
                    break

                if kind == "log":
                    self._append_log(str(payload))
                elif kind == "train_epoch":
                    self._update_live_train_monitor(payload)
                elif kind == "done":
                    self._finish_task()
                    if (self._current_task == "Train Model"
                            and self._live_train_state is not None):
                        self._live_train_state["finished"] = True
                    elapsed = max(0.0, time.monotonic() - self._task_started_at)
                    data = payload if isinstance(payload, dict) else {}
                    report_path = data.get("report_path")
                    if report_path:
                        self.last_report_var.set(str(report_path))
                    self.status_var.set(
                        f"Done: {self._current_task} ({elapsed:.2f}s)"
                    )
                    self._append_log(
                        f"[{time.strftime('%H:%M:%S')}] Completed: "
                        f"{self._current_task} in {elapsed:.2f}s"
                    )
                    preview_results = data.get("preview_results")
                    if preview_results:
                        try:
                            self._open_matplotlib_preview(preview_results)
                        except Exception as exc:
                            self.dialog.warning(
                                "Preview Unavailable",
                                f"Could not render matplotlib preview: {exc}",
                            )
                    validation_preview = data.get("val_preview")
                    if validation_preview:
                        try:
                            self._open_validation_grid_preview(
                                validation_preview,
                                val_total=data.get("val_total"),
                                val_mismatches=data.get("val_mismatches"),
                            )
                        except Exception as exc:
                            self.dialog.warning(
                                "Preview Unavailable",
                                "Could not render validation Shmoo grid: "
                                f"{exc}",
                            )
                elif kind == "error":
                    try:
                        title, message, is_warning = payload
                    except Exception:
                        title, message, is_warning = (
                            "Task Failed",
                            str(payload),
                            False,
                        )
                    self._finish_task()
                    if self._current_task == "Train Model":
                        self._close_live_train_monitor()
                    self.status_var.set("Error")
                    self._append_log(
                        f"[{time.strftime('%H:%M:%S')}] {title}: {message}"
                    )
                    if is_warning:
                        self.dialog.warning(str(title), str(message))
                    else:
                        self.dialog.error(str(title), str(message))
        finally:
            if self._window_alive():
                if self._after_id is not None:
                    try:
                        self.root.after_cancel(self._after_id)
                    except Exception:
                        pass
                try:
                    self._after_id = self.root.after(50, self._poll_queue)
                except Exception:
                    self._after_id = None

    # ------------------------------------------------------------------
    # Optional matplotlib preview (main thread only)
    # ------------------------------------------------------------------

    def _open_matplotlib_preview(self, results: Sequence[Any]) -> None:
        import numpy as np
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.colors import ListedColormap

        selected = list(results)[:20]
        if not selected:
            return

        tk = self._tk
        top = tk.Toplevel(self.root)
        self._guard_preview_window(top)
        top.title("Shmoo Matrix Preview")
        top.geometry("1200x760")

        cols = 5
        rows = max(1, (len(selected) + cols - 1) // cols)
        fig = Figure(figsize=(2.6 * cols, 2.4 * rows), dpi=100)
        cmap = ListedColormap(["#e74c3c", "#2ecc71"])
        for idx, res in enumerate(selected, start=1):
            ax = fig.add_subplot(rows, cols, idx)
            grid = np.asarray(res.plot.binary_grid, dtype=float)
            if grid.size:
                ax.imshow(
                    grid,
                    cmap=cmap,
                    vmin=0,
                    vmax=1,
                    aspect="auto",
                    interpolation="nearest",
                )
            ax.set_title(
                f"{res.plot.instance[:18]}\n"
                f"S{res.plot.site}: {res.decision} "
                f"({res.cnn_label.replace('A: ', '')})",
                fontsize=8,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        try:
            fig.tight_layout()
        except Exception:
            pass

        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._register_preview_window(top, canvas, fig)

    # ------------------------------------------------------------------
    # Training monitor and validation Shmoo preview (main thread only)
    # ------------------------------------------------------------------

    def _close_live_train_monitor(self) -> None:
        state = self._live_train_state
        self._live_train_state = None
        if not state:
            return
        top = state.get("top")
        if top is not None:
            entry = None
            for candidate in self._preview_windows:
                candidate_top = (
                    candidate[0] if isinstance(candidate, tuple) else candidate
                )
                if candidate_top is top:
                    entry = candidate
                    break
            if entry is not None:
                self._dispose_preview_entry(entry)
                self._preview_windows = [
                    candidate for candidate in self._preview_windows
                    if candidate is not entry
                ]
            else:
                try:
                    top.destroy()
                except Exception:
                    pass

    def _close_validation_grid_preview(self) -> None:
        state = self._validation_grid_state
        self._validation_grid_state = None
        if not state:
            return
        top = state.get("top")
        if top is None:
            return
        entry = None
        for candidate in self._preview_windows:
            candidate_top = (
                candidate[0] if isinstance(candidate, tuple) else candidate
            )
            if candidate_top is top:
                entry = candidate
                break
        if entry is not None:
            self._dispose_preview_entry(entry)
            self._preview_windows = [
                candidate for candidate in self._preview_windows
                if candidate is not entry
            ]
        else:
            try:
                top.destroy()
            except Exception:
                pass

    def _init_live_train_monitor(self, arch: str, epochs: int) -> None:
        """Create the 1x2 live Loss/Accuracy monitor window on the main thread."""
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        self._close_live_train_monitor()
        tk = self._tk
        top = tk.Toplevel(self.root)
        self._guard_preview_window(top)
        top.title(
            f"Live Training Monitor — {str(arch).upper()} "
            f"({int(epochs)} epochs)"
        )
        top.geometry("1120x460")

        fig = Figure(figsize=(11.2, 4.4), dpi=100)
        ax_loss = fig.add_subplot(1, 2, 1)
        ax_acc = fig.add_subplot(1, 2, 2)
        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._live_train_state = {
            "top": top,
            "fig": fig,
            "canvas": canvas,
            "ax_loss": ax_loss,
            "ax_acc": ax_acc,
            "arch": str(arch),
            "epochs": int(epochs),
            "history": [],
            "best_epoch": None,
            "best_val_exact": None,
            "finished": False,
        }

        def _clear_live_state() -> None:
            current = self._live_train_state
            if current is not None and current.get("top") is top:
                self._live_train_state = None

        self._register_preview_window(
            top, canvas, fig, on_closed=_clear_live_state)
        self._render_live_train_monitor(draw=False)
        canvas.draw()

    def _render_live_train_monitor(self, draw: bool = True) -> None:
        state = self._live_train_state
        if not state:
            return
        top = state.get("top")
        try:
            if top is not None and not top.winfo_exists():
                return
        except Exception:
            return

        history = state["history"]
        ax_loss = state["ax_loss"]
        ax_acc = state["ax_acc"]
        ax_loss.clear()
        ax_acc.clear()
        ax_loss.set_title("Train Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, alpha=0.3)
        ax_acc.set_title("Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0.0, 1.02)
        ax_acc.grid(True, alpha=0.3)

        if history:
            epochs_x = [int(h["epoch"]) for h in history]
            ax_loss.plot(
                epochs_x,
                [float(h["loss"]) for h in history],
                marker="o",
                color="#2563eb",
                label="Train Loss",
            )
            ax_acc.plot(
                epochs_x,
                [float(h["val_exact"]) for h in history],
                marker="o",
                color="#16a34a",
                label="Val Exact",
            )
            ax_acc.plot(
                epochs_x,
                [float(h["val_pf"]) for h in history],
                marker="s",
                color="#2563eb",
                label="Val P/F",
            )
            if str(state.get("arch", "v2")).lower() == "v2":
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
            best_epoch = state.get("best_epoch")
            best_val = state.get("best_val_exact")
            if best_epoch is not None and best_val is not None:
                ax_acc.plot(
                    [int(best_epoch)],
                    [float(best_val)],
                    marker="*",
                    markersize=14,
                    color="#eab308",
                    markeredgecolor="#111827",
                    linestyle="none",
                    label=f"Best epoch {int(best_epoch)}",
                )
            ax_loss.legend(loc="best", fontsize=8)
            ax_acc.legend(loc="best", fontsize=8)
            last_epoch = epochs_x[-1]
            total_epochs = int(
                history[-1].get("epochs", state.get("epochs", last_epoch))
            )
            ax_loss.set_title(
                f"Train Loss (Epoch {last_epoch}/{total_epochs})"
            )
            ax_acc.set_title(
                f"Accuracy (Epoch {last_epoch}/{total_epochs})"
            )
        try:
            state["fig"].tight_layout()
        except Exception:
            pass
        if draw:
            try:
                state["canvas"].draw_idle()
            except Exception:
                pass

    def _update_live_train_monitor(self, info: Any) -> None:
        state = self._live_train_state
        if state is None or not isinstance(info, dict):
            return
        if state.get("finished"):
            return
        history = state["history"]
        default_epoch = len(history) + 1
        try:
            epoch = int(info.get("epoch", default_epoch))
            epochs_total = int(
                info.get("epochs", state.get("epochs", epoch))
            )
            loss = float(info.get("loss", 0.0))
            val_exact = float(info.get("val_exact", 0.0))
            val_pf = float(info.get("val_pf", 0.0))
            val_ms_exact = float(info.get("val_ms_exact", 0.0))
            train_exact = float(info.get("train_exact", 0.0))
            is_best = bool(info.get("is_best", False))
        except (TypeError, ValueError):
            return
        record = {
            "arch": str(info.get("arch", state.get("arch", ""))),
            "epoch": epoch,
            "epochs": epochs_total,
            "loss": loss,
            "val_exact": val_exact,
            "val_pf": val_pf,
            "val_ms_exact": val_ms_exact,
            "train_exact": train_exact,
            "is_best": is_best,
        }
        history.append(record)
        if is_best:
            state["best_epoch"] = epoch
            state["best_val_exact"] = val_exact
        self._render_live_train_monitor()

    def _open_validation_grid_preview(
        self,
        items: Sequence[Any],
        val_total: Optional[int] = None,
        val_mismatches: Optional[int] = None,
    ) -> None:
        """Render a 5x5 red/green validation grid with E: vs A: titles."""
        import numpy as np
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.colors import ListedColormap

        selected = list(items)[:25]
        if not selected:
            return
        self._close_validation_grid_preview()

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

        tk = self._tk
        top = tk.Toplevel(self.root)
        self._guard_preview_window(top)
        top.title(
            "Validation Shmoo Preview — "
            f"Matched {matched_for_title}/{total_for_title} "
            f"(Mismatches: {mismatch_for_title} shown first)"
        )
        top.geometry("1400x1250")

        fig = Figure(figsize=(14.0, 12.5), dpi=100)
        cmap = ListedColormap(["#e74c3c", "#2ecc71"])
        axes = []
        for idx in range(25):
            ax = fig.add_subplot(5, 5, idx + 1)
            axes.append(ax)
            if idx >= shown:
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
                fontsize=8,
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
                            markersize=9,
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
        try:
            fig.tight_layout()
        except Exception:
            pass

        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._validation_grid_state = {
            "top": top,
            "fig": fig,
            "canvas": canvas,
            "items": selected,
            "axes": axes,
            "matched": matched_for_title,
            "total": total_for_title,
            "mismatches": mismatch_for_title,
        }

        def _clear_validation_state() -> None:
            current = self._validation_grid_state
            if current is not None and current.get("top") is top:
                self._validation_grid_state = None

        self._register_preview_window(
            top, canvas, fig, on_closed=_clear_validation_state)

    # ------------------------------------------------------------------
    # Actions (invoked from UI buttons and automated tests alike)
    # ------------------------------------------------------------------

    def run_analyse(self) -> bool:
        if self.is_busy:
            return False
        try:
            log_path, config, model_path, gap, threshold = (
                validate_analyse_inputs(
                    self.analyse_log_var.get(),
                    self.config_path_var.get(),
                    self.analyse_model_var.get(),
                    self.analyse_gap_var.get(),
                    self.review_threshold_var.get(),
                )
            )
        except Exception as exc:
            self.dialog.error("Invalid Input", str(exc))
            return False

        preview_requested = bool(self.preview_plot_var.get())
        if preview_requested:
            try:
                has_matplotlib = (
                    importlib.util.find_spec("matplotlib") is not None
                )
            except Exception:
                has_matplotlib = False
            if not has_matplotlib:
                self.dialog.warning(
                    "Matplotlib Not Installed",
                    "Install optional visualization support via: "
                    "pip install 'shm-detect-tool[viz]'. "
                    "Continuing with XLSX report generation only.",
                )
                preview_requested = False

        def worker(log_cb: Callable[[str], None]) -> dict:
            if preview_requested:
                plots, sites_list = parse_shm_log(
                    log_path, config, logger=log_cb
                )
                log_cb(f"Parsed {len(plots)} shmoo plot(s).")
                net, arch = shm_backend.load_inference_model(model_path)
                log_cb(f"Loaded {arch} model from {model_path}")
                results = shm_backend.run_batched_inference(
                    plots, config, net, review_threshold=threshold
                )
                report_path = shm_backend.generate_analysis_report_xlsx(
                    results, log_path, gap, sites_list, log_cb
                )
                log_cb("Finish analysis!")
                return {
                    "report_path": report_path,
                    "preview_results": results,
                }
            report_path = shm_backend.analyse_shmoo(
                log_path=log_path,
                config=config,
                model_path=model_path,
                parallel_gap=gap,
                logger=log_cb,
                cleanup_csv=True,
                review_threshold=threshold,
            )
            return {"report_path": report_path}

        return self._start_task("Analyse Shmoo", worker)

    def run_correlate(self) -> bool:
        if self.is_busy:
            return False
        try:
            files, config, sites, gap = validate_correlate_inputs(
                list(self.corr_files),
                self.config_path_var.get(),
                self.corr_sites_var.get(),
                self.corr_gap_var.get(),
            )
        except Exception as exc:
            self.dialog.error("Invalid Input", str(exc))
            return False

        def worker(log_cb: Callable[[str], None]) -> dict:
            report_path = shm_backend.correlate_char_logs(
                file_paths=files,
                config=config,
                site_labels=sites,
                gap=gap,
                logger=log_cb,
            )
            return {"report_path": report_path}

        return self._start_task("CHAR Correlation", worker)

    def run_convert(self) -> bool:
        if self.is_busy:
            return False
        try:
            log_path, config = validate_convert_inputs(
                self.convert_log_var.get(),
                self.config_path_var.get(),
            )
        except Exception as exc:
            self.dialog.error("Invalid Input", str(exc))
            return False

        def worker(log_cb: Callable[[str], None]) -> dict:
            csv_path, _ = shm_backend.read_shm_log(
                log_path, config, logger=log_cb
            )
            log_cb(f"CSV written: {csv_path}")
            return {"csv_path": csv_path}

        return self._start_task("Convert to CSV", worker)

    def run_train(self) -> bool:
        if self.is_busy:
            return False
        try:
            dataset_path, output_path, arch, epochs = validate_train_inputs(
                self.train_dataset_var.get(),
                self.train_output_var.get(),
                self.train_arch_var.get(),
                self.train_epochs_var.get(),
            )
        except Exception as exc:
            self.dialog.error("Invalid Input", str(exc))
            return False

        preview_requested = bool(self.train_preview_var.get())
        if preview_requested:
            try:
                has_matplotlib = (
                    importlib.util.find_spec("matplotlib") is not None
                )
            except Exception:
                has_matplotlib = False
            if not has_matplotlib:
                self.dialog.warning(
                    "Matplotlib Not Installed",
                    "Install optional visualization support via: "
                    "pip install 'shm-detect-tool[viz]'. "
                    "Continuing training without plots.",
                )
                preview_requested = False
            else:
                try:
                    self._init_live_train_monitor(arch, epochs)
                except Exception as exc:
                    self.dialog.warning(
                        "Preview Unavailable",
                        "Could not initialize live training monitor: "
                        f"{exc}",
                    )
                    self._close_live_train_monitor()
                    preview_requested = False

        msg_queue = self._msg_queue

        def worker(log_cb: Callable[[str], None]) -> dict:
            log_cb(
                f"Training {arch} model on {dataset_path} "
                f"for {epochs} epoch(s)..."
            )
            train_kwargs: Dict[str, Any] = {
                "dataset_path": dataset_path,
                "output_path": output_path,
                "epochs": epochs,
                "arch": arch,
                "logger": log_cb,
            }
            if preview_requested:
                def epoch_cb(info: dict) -> None:
                    msg_queue.put(("train_epoch", info))

                train_kwargs["epoch_callback"] = epoch_cb
            net, val_loader = shm_backend.train_model(**train_kwargs)
            log_cb(f"Model saved to {output_path}")
            payload: Dict[str, Any] = {"model_path": output_path}
            if preview_requested and net is not None and val_loader is not None:
                val_items, total_val, n_mismatch = (
                    shm_backend.summarize_validation_preview(
                        net, val_loader, max_items=25
                    )
                )
                payload.update({
                    "val_preview": val_items,
                    "val_total": int(total_val),
                    "val_mismatches": int(n_mismatch),
                })
            return payload

        return self._start_task("Train Model", worker)

    def run_export(self) -> bool:
        if self.is_busy:
            return False
        try:
            input_pth, output_npz = validate_export_inputs(
                self.export_input_var.get(),
                self.export_output_var.get(),
            )
        except Exception as exc:
            self.dialog.error("Invalid Input", str(exc))
            return False

        def worker(log_cb: Callable[[str], None]) -> dict:
            shm_backend._require_torch("NPZ model export")
            from shm_detect_tool.net.export_npz import (
                export_v2_checkpoint_to_npz,
            )
            out_path, stats = export_v2_checkpoint_to_npz(
                input_pth, output_npz, verify=True
            )
            max_logit = stats.get("max_logit_abs_diff", 0.0)
            max_prob = stats.get("max_prob_abs_diff", 0.0)
            log_cb(
                f"Exported fused V2 model to {out_path} "
                f"(max_logit_diff={max_logit:.2e}, "
                f"max_prob_diff={max_prob:.2e})"
            )
            return {"npz_path": out_path}

        return self._start_task("Export NPZ", worker)

    # ------------------------------------------------------------------
    # Automated-test synchronization and teardown
    # ------------------------------------------------------------------

    def wait_idle(self, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        while self.is_busy:
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for GUI background task")
            self._poll_queue()
            # Drain idle redraw work only. A full root.update() can spin in
            # Tk's Cocoa redraw loop when several hidden Tk roots are created
            # in one process (e.g. multiple pytest cases on macOS).
            self.root.update_idletasks()
            time.sleep(0.01)
        self._poll_queue()
        self.root.update_idletasks()

    def on_close(self) -> None:
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        for entry in list(self._preview_windows):
            self._dispose_preview_entry(entry)
        self._preview_windows.clear()
        try:
            self.root.destroy()
        except Exception:
            pass


def main() -> None:
    """Launch the zero-dependency tkinter/ttk desktop application."""
    tk, _ttk, _filedialog, _messagebox, _scrolledtext = ensure_tkinter()
    root = tk.Tk()
    ShmDetectApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
