# -*- coding: utf-8 -*-
"""SHM Detect Tool — Desktop GUI Launcher (stdlib tkinter/ttk, zero third-party GUI dependencies)."""

from shm_detect_tool import __version__ as _raw_version
from shm_detect_tool.gui import ShmDetectApp as Application, main

__version__ = f"SHM Detect Tool v{_raw_version}"
__author__ = "zhouchao486@gmail.com"


if __name__ == "__main__":
    main()
