# -*- coding: utf-8 -*-
from importlib.metadata import version as _pkg_version


def get_version() -> str:
    try:
        return _pkg_version("shm-detect-tool")
    except Exception:
        return "1.0.0"


__version__ = get_version()
