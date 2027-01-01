# SHM Detect Tool — Shmoo Log Analysis with CNN

**Automatically classify shmoo plot pass/fail patterns with pure-NumPy CNN inference**

[![PyPI Version](https://img.shields.io/pypi/v/shm-detect-tool.svg)](https://pypi.org/project/shm-detect-tool/)
[![Python Versions](https://img.shields.io/pypi/pyversions/shm-detect-tool.svg)](https://pypi.org/project/shm-detect-tool/)
[![License](https://img.shields.io/pypi/l/shm-detect-tool.svg)](https://github.com/showjim/SHM_Detect_Tool/blob/master/LICENSE)
[![PyPI Downloads](https://img.shields.io/pypi/dm/shm-detect-tool.svg)](https://pypi.org/project/shm-detect-tool/)

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
  - [CLI Usage](#cli-usage)
  - [GUI Usage](#gui-usage)
  - [Web App Usage](#web-app-usage)
- [JSON Configuration](#json-configuration)
- [Screenshots](#screenshots)
- [License](#license)

---

## Overview

The **SHM Detect Tool** uses a CNN (Convolutional Neural Network) to automatically analyse shmoo plot datalogs from ATE (Automated Test Equipment). It parses raw shmoo text logs, converts them into multi-channel tensors, and classifies each plot's pass/fail pattern — replacing tedious manual inspection with fast, repeatable AI-based detection.

The default V2 model (`ShmooStripNet`) is bundled as a pickle-free Conv+BatchNorm-folded `.npz` weight pack (`state_dict_v2.npz`) and runs on a **pure-NumPy** inference engine. Standard installation therefore needs only **`numpy` + `XlsxWriter`** — no PyTorch, no network access, no large binaries, and no third-party GUI toolkit on the ATE machine. The desktop GUI is built on Python's built-in `tkinter`/`ttk`. PyTorch remains optional and is used only for training and exporting new checkpoints (`pip install "shm-detect-tool[train]"`).

### Background

- **Challenge**: Engineers spend significant time visually inspecting shmoo plots to identify pass/fail patterns, margins, and anomalies across multiple test sites and conditions.
- **Solution**: SHM Detect Tool automates this process by training a CNN (`ShmooStripNet` V2, with legacy AlexNet V1 support) to classify shmoo patterns, generating structured XLSX reports with pass/fail highlighting and site-to-site correlation.

---

## Features

- **CNN-Based Shmoo Classification** — `ShmooStripNet` V2 architecture with pure-NumPy, zero-PyTorch inference for arbitrary grid sizes
- **Conv+BN Fused `.npz` Weights** — pickle-free compressed weights (`state_dict_v2.npz`) loaded with `allow_pickle=False`
- **Shmoo Log Parsing** — convert raw text shmoo logs to structured CSV with configurable keyword patterns
- **XLSX Report Generation** — automated reports with pass/fail highlighting per shmoo plot
- **Site-to-Site Correlation** — compare shmoo results across multiple test sites with overlay reports
- **Parallel Plot Support** — side-by-side multi-site shmoo comparison in XLSX
- **CLI Interface** — scriptable commands for analysis, correlation, training, and `.npz` export
- **GUI Interface** — zero-extra-dependency multithreaded desktop application built on Python's standard-library `tkinter`/`ttk`
- **Web App Interface** — Streamlit-based web UI for browser-based analysis
- **Configurable Parsing** — JSON config files to support different shmoo log formats (S2S, CHAR Studio, etc.)

---

## Installation

### Requirements

- Python 3.11 – 3.14
- Windows, macOS, or Linux

### Install from PyPI (Recommended)

```bash
# Core installation: CLI + desktop GUI (tkinter/ttk) + pure-NumPy V2 inference + reports
# Only numpy + XlsxWriter — no PyTorch, no third-party GUI toolkit
pip install shm-detect-tool

# Optional: retrain models or export new .pth checkpoints to .npz
pip install "shm-detect-tool[train]"

# Optional extras
pip install "shm-detect-tool[webapp]"   # Streamlit web app
pip install "shm-detect-tool[viz]"      # Optional matplotlib Shmoo matrix preview in the desktop GUI
pip install "shm-detect-tool[gui]"      # Backward-compatible alias for [viz]
```

The package ships with `shm_detect_tool/state_dict_v2.npz` as the default model; `shm-detect analyse` loads it with zero PyTorch imports. If you explicitly pass a `.pth` checkpoint (`--model model.pth`) and PyTorch is not installed, the tool prints an actionable hint to install `shm-detect-tool[train]` (or use a `.npz` model instead).

After installation, both the `shm-detect` command (CLI) and `shm-detect-gui` (desktop GUI) are immediately available:

```bash
shm-detect --version
shm-detect --help
shm-detect-gui
```

### Install from Source

```bash
git clone https://github.com/showjim/SHM_Detect_Tool.git
cd SHM_Detect_Tool
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -e ".[train,webapp]"
```

---

## Usage

### CLI Usage

```bash
# Analyse a shmoo log and generate an XLSX report (default: bundled state_dict_v2.npz, no PyTorch)
shm-detect analyse --file shmoo.txt --config SHM_keywords_setting.json

# Train a new V2 model (requires [train]); also saves a verified companion .npz
shm-detect train --dataset custom_SHM_data.csv --arch v2 --output state_dict_v2.pth

# Fold an existing V2 .pth checkpoint (Conv+BN) into a pure-NumPy .npz (requires [train])
shm-detect export --input state_dict_v2.pth --output state_dict_v2.npz

# Compare shmoo results across multiple log files
shm-detect correlate --files file1.txt file2.txt --config SHM_keywords_setting.json

# Show version
shm-detect -V
```

See [doc/CLI_USAGE.md](doc/CLI_USAGE.md) for the full CLI reference including all options and examples.

### GUI Usage

The desktop app is built entirely on Python's standard-library `tkinter`/`ttk` (zero third-party GUI dependencies). All parsing, inference, correlation and training run on background threads and stream through a thread-safe queue, so the window never freezes during long tasks.

Launch the desktop application with any of:

```bash
shm-detect-gui              # installed GUI script
shm-detect gui              # via the main CLI
python SHM_Detect_Tool.py   # from a source checkout
```

On minimal Linux systems without Tk installed, add it first (`sudo apt-get install python3-tk` on Debian/Ubuntu, `sudo dnf install python3-tkinter` on Fedora, or `brew install python-tk` on macOS).

#### Workflow

1. **Analyse Shmoo** — choose a raw `.txt` shmoo log and JSON config, keep the bundled `state_dict_v2.npz` pure-NumPy model (or pick another `.npz`/`.pth` checkpoint), optionally enable the `matplotlib` matrix preview (`[viz]`/`[gui]` extra), and run inference. Output: a dual-sheet `_report.xlsx` with `Summary` (quantitative margins, `Note` guards, decisions) and `SHM Result`.
2. **CHAR Correlation** — add multiple `.txt` CHAR logs, optionally specify per-file site labels and column gap, and generate the site-to-site correlation XLSX report.
3. **Utilities & Training** — convert a Shmoo `.txt` to CSV with zero extra dependencies; train V2/V1 models or fold a V2 `.pth` checkpoint into a pure-NumPy `.npz` (both require the optional `[train]` extra, and the GUI shows a clear install hint if PyTorch is missing).

### Web App Usage

Launch the Streamlit-based web interface:

```bash
streamlit run SHM_Detect_Tool_webapp.py
```

---

## JSON Configuration

The tool uses a JSON config file to define parsing rules for different shmoo log formats (CHAR Studio, customised, etc.). Each format has unique keywords for identifying site info, test items, axis boundaries, and pass/fail symbols.

### Config Fields

| Field | Description |
|-------|-------------|
| `keyword_site` | Keyword that identifies site information lines in the log |
| `keyword_item` | Keyword that identifies test instance or item lines |
| `keyword_start` | Keyword marking the Y-axis label start (shmoo body begins after this line) |
| `keyword_end` | Keyword marking the X-axis end boundary |
| `keyword_pass` | Regex pattern matching pass symbols (e.g., `P`, `*`, `+`) |
| `keyword_fail` | Regex pattern matching fail symbols (e.g., `.`, `#`, `-`, `E`) |
| `keyword_y_axis_pos` | Y-axis label position: `"left"` (customised) or `"right"` (CHAR Studio) |

The package ships with a default CHAR Studio config:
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

See [doc/CLI_USAGE.md](doc/CLI_USAGE.md) for complete examples, regex notes, and format-specific details.

---

## Screenshots

![SHM Detect Tool](/img/Picture1.png)

---

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).

---

<div align="center">

**Built for the semiconductor ATE community**

</div>