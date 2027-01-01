# SHM Detect Tool — CLI Usage Guide

## Overview

`shm-detect` is a command-line interface for the SHM Detect Tool.  
It provides five subcommands for shmoo log analysis workflows:

| Command | Description |
|---------|-------------|
| `analyse` | Analyse shmoo logs and generate XLSX reports (pure-NumPy default inference) |
| `correlate` | Compare CHAR logs across sites with overlay reports |
| `train` | Train a V2 `ShmooStripNet` (or legacy V1 AlexNet) model from a labeled dataset |
| `export` | Fold Conv+BatchNorm of a V2 `.pth` checkpoint into a pickle-free `.npz` |
| `gui` | Launch the zero-dependency `tkinter`/`ttk` desktop GUI |

---

## Prerequisites

- Python 3.11+
- Activate the virtual environment:
  ```bash
  source .venv/bin/activate
  ```
- Standard installation (`pip install shm-detect-tool`) installs only **`numpy` + `XlsxWriter`**.  
  `analyse` and `correlate` work out of the box using the bundled pure-NumPy model
  `shm_detect_tool/state_dict_v2.npz` (no PyTorch required).
- `train` and `export`, or `analyse --model <checkpoint>.pth`, require the optional
  training extra:
  ```bash
  pip install "shm-detect-tool[train]"
  ```
- `analyse` and `correlate` read a JSON config file (`SHM_keywords_setting.json`). The
  bundled default config is used when `--config` is omitted; pass `--config` to use a
  custom format.
- `gui` launches the desktop app built on Python's standard-library `tkinter`/`ttk`.
  Windows and macOS Python builds include Tk; on minimal Debian/Ubuntu systems install
  it with `sudo apt-get install python3-tk`.

---

## Quick Start

```bash
# Show top-level help
shm-detect --help

# Analyse a shmoo log (most common use case; uses state_dict_v2.npz, zero PyTorch)
shm-detect analyse --file shmoo.txt --config SHM_keywords_setting.json

# Train a new V2 model (writes both .pth and a verified companion .npz)
shm-detect train --dataset custom_SHM_data.csv --arch v2 --output state_dict_v2.pth

# Fold an existing V2 .pth checkpoint into a pure-NumPy .npz
shm-detect export --input state_dict_v2.pth --output state_dict_v2.npz

# Compare multiple CHAR logs
shm-detect correlate --files file1.txt file2.txt --config SHM_keywords_setting.json

# Launch the lightweight desktop GUI
shm-detect gui
```

---

## Commands

### 1. `train` — Train the CNN Model

Train a new `ShmooStripNet` (V2, default) or legacy AlexNet (V1) model using a labeled
shmoo dataset. Requires `pip install "shm-detect-tool[train]"`.

```bash
shm-detect train [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--dataset` | `custom_SHM_data.csv` | Path to the training CSV dataset |
| `--output` | `./state_dict_v2.pth` (v2) / `./state_dict.pth` (v1) | Output path for the trained model weights |
| `--epochs` | `80` (v2) / `60` (v1) | Number of training epochs |
| `--lr` | `0.002` (v2) / `0.0014` (v1) | Learning rate |
| `--batch-size` | `64` (v2) / `100` (v1) | Training batch size |
| `--arch` | `v2` | Model architecture: `v2` (`ShmooStripNet`) or `v1` (legacy AlexNet) |
| `--plot` | `False` | After training, show the Loss/Accuracy curves and validation `E: vs A:` Shmoo grid (requires `[viz]`) |
| `--plot-out` | *(none)* | Save the training summary + validation Shmoo grid to a high-resolution PNG/PDF (headless-safe; requires `[viz]`) |

**Examples:**

```bash
# Train V2 with defaults (80 epochs) — writes state_dict_v2.pth and state_dict_v2.npz
shm-detect train --arch v2

# Quick smoke test (2 epochs)
shm-detect train --arch v2 --epochs 2 --output ./test_v2.pth

# Legacy V1 training (still supported; backend.train_model defaults to v1)
shm-detect train --arch v1 --epochs 60 --output ./state_dict.pth

# Show training curves + validation Shmoo grid after training (requires [viz])
shm-detect train --arch v2 --plot

# Save a high-resolution training summary figure without a display (requires [viz])
shm-detect train --arch v2 --epochs 1 --plot-out training_summary.png
```

**Output:**
- V2 training saves the `.pth` checkpoint **and** automatically folds Conv+BatchNorm
  into a companion `.npz` next to it (e.g. `--output model.pth` → `model.npz`; if
  `--output model.npz` is given, the checkpoint is saved to `model.pth` and the fused
  weights to `model.npz`). The exporter verifies PyTorch vs pure-NumPy logits/probabilities
  across multiple input sizes before finishing.
- Passing `--output` with a `.npz` suffix is supported for V2 and places the `.pth`
  next to it using the same stem.
- `--plot` / `--plot-out` require the optional visualization extra
  (`pip install "shm-detect-tool[viz]"`). When `matplotlib` is missing, the command
  prints an actionable install hint and exits with code 1. `--plot-out` uses the
  non-interactive Agg backend, so it works on headless SSH/CI machines.

---

### 2. `analyse` — Analyse Shmoo Log

Parse a shmoo log file (`.txt`) with a JSON config, run CNN inference, and generate an XLSX report with pass/fail highlighting.

```bash
shm-detect analyse --file <LOG_FILE> --config <CONFIG_FILE> [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--file` | *(required)* | Path to the shmoo log file (`.txt`) |
| `--config` | bundled `SHM_keywords_setting.json` | Path to JSON config file |
| `--model` | bundled `state_dict_v2.npz` | Path to the model weights (`.npz` recommended; `.pth` requires `[train]`) |
| `--gap` | `Disable` | Parallel plot column gap: `Disable`, `15`, or `25` |
| `--review-threshold` | `0.75` | Confidence threshold below which predictions are flagged as `Review` |

**Model selection:**
- By default, `analyse` loads the bundled `shm_detect_tool/state_dict_v2.npz` with the
  pure-NumPy engine — **no PyTorch import** occurs.
- `--model path/to/model.npz` loads any fused V2 `.npz` directly.
- `--model path/to/checkpoint.pth` (V1 or V2) lazily uses PyTorch. If PyTorch is not
  installed, the CLI exits with an actionable message pointing to
  `pip install "shm-detect-tool[train]"`.

**Examples:**

```bash
# Basic analysis (default bundled NPZ model)
shm-detect analyse --file sample/sample_s2s.txt --config sample/SHM_keywords_setting_s2s.json

# Use a custom fused NPZ model
shm-detect analyse --file shmoo.txt --config config.json --model custom_v2.npz

# Use a PyTorch .pth checkpoint (requires [train])
shm-detect analyse --file shmoo.txt --config config.json --model custom_model.pth

# Enable parallel plot (multi-site side-by-side with 25-column gap)
shm-detect analyse --file shmoo.txt --config config.json --gap 25
```

**Output:** An XLSX report named `<log_file>_report.xlsx` (e.g., `shmoo.txt_report.xlsx`).  
No intermediate CSV file is written by the in-memory pipeline.

**About Parallel Plot (`--gap`):**  
When the shmoo log contains multiple test sites, the `--gap` option arranges results side-by-side in the XLSX with the specified column gap between sites. This makes it easy to visually compare pass/fail patterns across sites.

- `Disable` — default, sites are listed sequentially  
- `15` — 15 columns gap between sites  
- `25` — 25 columns gap between sites  

---

### 3. `correlate` — Compare CHAR Logs

Generate a site-to-site comparison and overlay report from multiple CHAR log files.

```bash
shm-detect correlate --files <FILE1> <FILE2> ... --config <CONFIG_FILE> [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--files` | *(required)* | One or more shmoo log files to compare |
| `--config` | bundled `SHM_keywords_setting.json` | Path to JSON config file |
| `--sites` | `""` (all sites) | Site labels per file, semicolon-separated |
| `--gap` | `25` | Column gap between sites in the XLSX |

**Examples:**

```bash
# Compare two log files (all sites)
shm-detect correlate --files file1.txt file2.txt --config SHM_keywords_setting.json

# Specify which sites to compare
shm-detect correlate --files file1.txt file2.txt --config config.json --sites "0,1;0,2"

# Custom column gap
shm-detect correlate --files f1.txt f2.txt f3.txt --config config.json --gap 30
```

**Output:** A correlation XLSX report with site-by-site comparison.

---

### 4. `export` — Fold V2 Checkpoint to `.npz`

Fold all `Conv2d+BatchNorm2d` and `Conv1d+BatchNorm1d` layers of a V2 `ShmooStripNet`
checkpoint in `float64` precision, convert fused weights to `float32`, and write a
pickle-free compressed `.npz` archive (`allow_pickle=False`). Requires
`pip install "shm-detect-tool[train]"`.

```bash
shm-detect export --input <V2_PTH> [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--input` | *(required)* | Input V2 `.pth` checkpoint |
| `--output` | `<input_stem>.npz` | Output `.npz` path |
| `--atol` | `1e-5` | Absolute tolerance for the PyTorch vs NumPy parity check |

**Examples:**

```bash
# Export side-by-side with the input checkpoint
shm-detect export --input state_dict_v2.pth

# Export to a custom path
shm-detect export --input my_v2.pth --output my_v2.npz

# Equivalent module invocation
python -m shm_detect_tool.net.export_npz --input state_dict_v2.pth --output state_dict_v2.npz
```

**Output:** A compressed, pickle-free `.npz` file containing fused weights and fixed-width
Unicode metadata (`arch`, `format_version`, `in_channels`, `label_names`). Before
finishing, the command verifies that PyTorch `eval()` logits match the pure-NumPy engine
(`np.allclose(rtol=1e-5, atol=1e-5)`) and prints the max logit/probability differences.

---

### 5. `gui` — Launch Desktop GUI

Launch the multithreaded `tkinter`/`ttk` desktop application. It requires no third-party
GUI toolkit; the bundled pure-NumPy `.npz` model is used by default for analysis.

```bash
shm-detect gui
```

The equivalent `shm-detect-gui` script is registered as a GUI entry point
(`[project.gui-scripts]`), and `python SHM_Detect_Tool.py` works from a source checkout.
The window provides three tabs:

- **Analyse Shmoo** — select a `.txt` log + JSON config, run V2 pure-NumPy batch inference, and write the dual-sheet `_report.xlsx` (optional `matplotlib` matrix preview via `[viz]`/`[gui]`);
- **CHAR Correlation** — compare multiple `.txt` CHAR logs across sites and files;
- **Utilities & Training** — convert Shmoo to CSV, train V2/V1 models, or fold a V2 `.pth` checkpoint into `.npz` (training/export require `[train]`).

On minimal Debian/Ubuntu systems, install Tk first: `sudo apt-get install python3-tk`.

---

## JSON Config File

The JSON config file defines how to parse the shmoo log. Both `analyse` and `correlate` commands require this file.

### Example: a user-defined Format (Left Y-Axis)

```json
{
  "keyword_site": "Site: ",
  "keyword_item": "_SHM:",
  "keyword_start": "Tcoef(%)",
  "keyword_end": "Vcoef(%)",
  "keyword_pass": "P|\\*",
  "keyword_fail": "\\.|#",
  "keyword_y_axis_pos": "left"
}
```

### Example: Teradyne CHAR Studio Enhanced Format (Right Y-Axis)

```json
{
  "keyword_site": "Site",
  "keyword_item": "<",
  "keyword_start": "Tcoef(AC Spec)",
  "keyword_end": "X Axis: Vcoef(DC Spec)",
  "keyword_pass": "\\+",
  "keyword_fail": "-|E",
  "keyword_y_axis_pos": "right"
}
```

### Config Fields

| Field | Description |
|-------|-------------|
| `keyword_site` | Keyword to identify site information lines |
| `keyword_item` | Keyword to identify test instance/item lines |
| `keyword_start` | Keyword to identify the Y-axis start (shmoo body begins after this) |
| `keyword_end` | Keyword for X-axis end marker |
| `keyword_pass` | Regex pattern for pass symbols (e.g., `\\+`, `P\|\\*`) |
| `keyword_fail` | Regex pattern for fail symbols (e.g., `\\-`, `\\.\|#`) |
| `keyword_y_axis_pos` | Y-axis position: `"left"` or `"right"` |

> **Note:** For CHAR studio logs with vertical X-axis labels (right Y-axis format), the tool automatically transposes the vertical digits into proper axis values.

---

## Typical Workflow

```
1. Prepare config     →  Create or select a JSON config file matching your log format
2. Analyse shmoo      →  shm-detect analyse --file shmoo.txt --config config.json
3. Review report      →  Open the generated _report.xlsx in Excel
4. (Optional) Compare →  shm-detect correlate --files f1.txt f2.txt --config config.json
5. (Optional, [train]) Retrain → shm-detect train --arch v2 --output state_dict_v2.pth
                                  (auto-exports state_dict_v2.npz for zero-torch deployment)
6. (Optional, [train]) Export  → shm-detect export --input custom_v2.pth --output custom_v2.npz
```
